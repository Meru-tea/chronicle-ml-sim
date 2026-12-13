#!/usr/bin/env python3
"""后处理四时代 v1 bundle：剧本感知 kNN + isotonic 风险/stacking 校准 + 剧本窗口回测。

不重训基模型、不改特征 schema。流程对每个时代：

1. 用训练脚本自身的 ``knn_reference_rows(train_frame, frame)`` 重建参考切片，
   保证至少覆盖剧本窗口（era1 用 -500/-400 世纪分箱，era4 用 1995–2005）；
2. 以训练段 ``GroupKFold(5)`` 折外概率拟合 ``IsotonicRegression``，写入
   ``bundle["war_risk_calibrator"]``，并记录测试段校准前后的 Brier/ECE；
3. 以**外层 GroupKFold(5)** 折外 stacking 概率（每折 clone 已部署的 stacking
   Pipeline 重新拟合）拟合 ``IsotonicRegression``，写入
   ``bundle["stacking_calibrator"]``，同样记录测试段校准前后的 Brier/ECE；
4. 在剧本窗口（era1 用最近世纪分箱）上计算 hindcast 指标。

``bundle.joblib`` / ``metrics.json`` 原子替换；``generated_at`` 沿用原值且不含
运行时时间，因此重复运行产物哈希稳定。

运行：
    .venv/Scripts/python.exe ml_pipeline/refresh_bundles.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

N_CV_FOLDS = 5
ECE_BINS = 10
KNN_K = 3

ERA_SPECS: dict[int, dict[str, str]] = {
    1: {
        "module": "ml_pipeline.train_era1_ancient",
        "key": "group_id",
        "name": "polity_name",
    },
    2: {
        "module": "ml_pipeline.train_era2_renaissance",
        "key": "country_code",
        "name": "country_name",
    },
    3: {
        "module": "ml_pipeline.train_era3_imperial",
        "key": "country_code",
        "name": "country_name",
    },
    4: {
        "module": "ml_pipeline.train_era4_modern",
        "key": "country_code",
        "name": "country_name",
    },
}


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _positive_proba(model: Any, X: np.ndarray) -> np.ndarray:
    proba = np.asarray(model.predict_proba(X), dtype=float)
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 in classes:
        return proba[:, classes.index(1)]
    return proba[:, -1]


def _ece(y_true: np.ndarray, probability: np.ndarray, bins: int = ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (probability >= low) & (probability <= high)
        else:
            mask = (probability >= low) & (probability < high)
        count = int(mask.sum())
        if count == 0:
            continue
        total += (count / len(y_true)) * abs(
            float(y_true[mask].mean()) - float(probability[mask].mean())
        )
    return float(total)


def _group_oof_proba(
    model: Any, X: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    oof = np.full(len(y), float(np.mean(y)), dtype=float)
    for train_index, test_index in GroupKFold(n_splits=N_CV_FOLDS).split(
        X, y, groups
    ):
        if len(np.unique(y[train_index])) > 1:
            fold = clone(model).fit(X[train_index], y[train_index])
            oof[test_index] = _positive_proba(fold, X[test_index])
        else:
            oof[test_index] = float(y[train_index].mean())
    return oof


def _group_cv_pairs(
    n_samples: int, y: np.ndarray, groups: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """在子集上构造显式 GroupKFold 索引；每折训练段都要求两类齐全。"""
    n_groups = len(np.unique(groups))
    for splits in range(min(N_CV_FOLDS, n_groups), 1, -1):
        try:
            pairs = list(
                GroupKFold(n_splits=splits).split(np.zeros(n_samples), y, groups)
            )
        except ValueError:
            continue
        if all(len(np.unique(y[train])) > 1 for train, _ in pairs):
            return pairs
    return None


def _stacking_cv_for_subset(
    stack: Any, n_samples: int, y: np.ndarray, groups: np.ndarray
) -> Any | None:
    """复用原内部 CV；行号绑定的 cv=list 在子集上失效时按子集重建。"""
    cv = getattr(stack, "cv", None)
    if isinstance(cv, (int, np.integer)):
        return int(cv) if int(cv) >= 2 else None
    if not isinstance(cv, (list, tuple)):
        return cv
    try:
        pairs = [(np.asarray(train), np.asarray(test)) for train, test in cv]
    except (TypeError, ValueError):
        return cv
    valid = all(
        len(train) > 0
        and len(test) > 0
        and int(train.max()) < n_samples
        and int(test.max()) < n_samples
        and len(np.unique(y[train])) > 1
        for train, test in pairs
    )
    return cv if valid else _group_cv_pairs(n_samples, y, groups)


def _stacking_oof_proba(
    model: Any, X: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray | None, str | None]:
    """外层 GroupKFold(5) 折外 stacking 概率（每折整条 Pipeline 重新拟合）。"""
    if len(np.unique(y)) < 2:
        return None, "训练段只有单一类别"
    oof = np.full(len(y), float(np.mean(y)), dtype=float)
    fitted = 0
    for train_index, valid_index in GroupKFold(n_splits=N_CV_FOLDS).split(
        X, y, groups
    ):
        y_fold = y[train_index]
        if len(np.unique(y_fold)) < 2:
            continue
        fold = clone(model)
        stack = getattr(fold, "named_steps", {}).get("stack")
        if stack is not None:
            cv = _stacking_cv_for_subset(
                stack, len(train_index), y_fold, groups[train_index]
            )
            if cv is None:
                return None, "外层折子集无法构造内部 GroupKFold"
            stack.set_params(cv=cv)
        try:
            fold.fit(X[train_index], y_fold)
        except Exception as exc:  # pragma: no cover - 防御训练失败
            return None, f"外层折拟合失败：{exc}"
        oof[valid_index] = _positive_proba(fold, X[valid_index])
        fitted += 1
    if fitted != N_CV_FOLDS:
        return None, f"有效外层折不足（{fitted}/{N_CV_FOLDS}）"
    return oof, None


def _calibrated(calibrator: IsotonicRegression, probability: np.ndarray) -> np.ndarray:
    return np.clip(
        np.ravel(calibrator.predict(probability.reshape(-1, 1))), 0.0, 1.0
    )


def _round_nested(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _round_nested(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_nested(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6)
    return value


# ---------------------------------------------------------------------------
# 后处理块
# ---------------------------------------------------------------------------
def _require_scaler(bundle: dict[str, Any]) -> Any:
    """取 bundle 的标准化器；缺失时显式报错，避免静默用错预处理口径。"""
    scaler = bundle.get("scaler")
    if scaler is None or not hasattr(scaler, "transform"):
        raise RuntimeError("bundle 缺少可用 scaler，无法与推理侧 _scaled 对齐")
    return scaler


def _fill_with_scaler_mean(scaler: Any, raw: Any) -> Any:
    """用 scaler 的 ``mean_`` 填补 NaN（等价于标准化后的 0 = 训练中位/均值）。

    推理侧 ``ModelGateway._scaled`` 只做 ``scaler.transform``，没有 imputer；
    但历史参考切片存在缺失特征。为了让训练侧矩阵与推理侧共用同一个 scaler，
    这里只用 scaler 自身统计量做中性填补，而不再借用另一条 Pipeline 的 imputer。
    """
    values = np.asarray(raw, dtype=float)
    if not np.isnan(values).any():
        return values
    means = np.ravel(getattr(scaler, "mean_", []))
    if means.size == values.shape[1]:
        values = np.where(np.isnan(values), means, values)
    else:  # pragma: no cover - 非 StandardScaler 的防御分支
        values = np.nan_to_num(values, nan=0.0)
    return values


def _scaled_reference_matrix(
    bundle: dict[str, Any], reference_frame: Any, feature_names: list[str]
) -> tuple[Any, Any]:
    scaler = _require_scaler(bundle)
    raw = _fill_with_scaler_mean(
        scaler, reference_frame[feature_names].to_numpy(dtype=float)
    )
    return raw, scaler.transform(raw)


def _refresh_knn(
    module: Any,
    bundle: dict[str, Any],
    metrics: dict[str, Any],
    frame: Any,
    train_frame: Any,
    key: str,
    name: str,
) -> dict[str, Any]:
    reference_frame = module.knn_reference_rows(train_frame, frame).reset_index(
        drop=True
    )
    if reference_frame.empty:
        raise RuntimeError(f"{module.ERA_ID}: kNN 参考切片为空")

    # 与推理侧 ModelGateway._scaled 严格对齐：只用 bundle["scaler"]，
    # 不再借用 war_risk_model 的 imputer+scaler Pipeline（可能与其不同源）。
    reference_raw, reference_matrix = _scaled_reference_matrix(
        bundle, reference_frame, list(module.FEATURE_NAMES)
    )
    bundle["knn_model"] = NearestNeighbors(
        n_neighbors=min(KNN_K, len(reference_frame)), metric="euclidean"
    ).fit(reference_matrix)

    name_fn = getattr(module, name, None)
    reference = [
        {
            "country": name_fn(row) if name_fn else str(row[key]),
            "year": int(row["year"]),
            "label": module.reference_label(row),
            "features": {
                feature: round(float(value), 4)
                for feature, value in zip(module.FEATURE_NAMES, reference_raw[position])
            },
        }
        for position, (_, row) in enumerate(reference_frame.iterrows())
    ]
    bundle["knn_reference"] = reference

    knn_metrics = metrics.setdefault("models", {}).setdefault("knn_model", {}).setdefault(
        "metrics", {}
    )
    knn_metrics["reference_rows"] = int(len(reference))
    knn_metrics["metric"] = "euclidean"
    knn_metrics["k"] = min(KNN_K, len(reference_frame))
    knn_metrics["reference_year_range"] = [
        int(reference_frame["year"].min()),
        int(reference_frame["year"].max()),
    ]
    knn_metrics["scenario_window"] = [
        int(module.SCENARIO_KNN_WINDOW[0]),
        int(module.SCENARIO_KNN_WINDOW[1]),
    ]
    knn_metrics["scenario_overlap"] = bool(
        reference_frame["year"].between(*module.SCENARIO_KNN_WINDOW).any()
    )
    return {
        "reference_rows": len(reference),
        "reference_year_range": knn_metrics["reference_year_range"],
        "scenario_window": knn_metrics["scenario_window"],
        "scenario_overlap": knn_metrics["scenario_overlap"],
    }


V2_BUNDLE_FILENAME = "bundle_v2.joblib"
V3_BUNDLE_FILENAME = "bundle_v3.joblib"

#: v3 bundle 相对 v1 的专属字段；同步基模型时必须原样保留。
V3_PRESERVE_KEYS = (
    "model_bundle",
    "feature_schema_version",
    "war_outcome_model",
    "war_outcome_method",
    "war_outcome_trusted",
    "lanchester_calibration",
    "ncp_weights",
    "combat_scaling",
    "combat_feature_names",
    "combat_feature_quantiles",
)


def _default_value(name: str, defaults: dict[str, float]) -> float:
    return float(defaults.get(name, 0.0))


def _refresh_v2_bundle(
    era: int,
    module: Any,
    frame: Any,
    v1_bundle: dict[str, Any],
) -> dict[str, Any] | None:
    """同步刷新 ``bundle_v2.joblib`` 的校准器与 kNN 切片（不改 v2 基模型）。

    v2 的特征集比 v1 多 4 个玩法特征，因此不能用 v1 的 scaler/参考矩阵：
    以 ``train_v2.add_v2_features`` 的同一派生口径重建参考帧，再用 **v2 自己的**
    ``bundle["scaler"]`` 变换，与推理侧 ``_scaled`` 完全一致。
    """
    path = ROOT / "models" / f"era{era}" / V2_BUNDLE_FILENAME
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        return None
    try:
        from ml_pipeline import train_v2
    except Exception:  # pragma: no cover - pandas 缺失时跳过 v2 同步
        return None
    spec = train_v2.ERAS.get(module.ERA_ID)
    scaler = _require_scaler(bundle)
    if spec is None or not isinstance(scaler, StandardScaler):
        return None
    try:
        frame_v2 = train_v2.add_v2_features(spec, frame)
        splits = module.split_years(frame_v2)
        train_frame = frame_v2[frame_v2["year"].isin(splits["train"])]
        reference_frame = module.knn_reference_rows(train_frame, frame_v2).reset_index(
            drop=True
        )
        feature_names = [str(name) for name in bundle.get("feature_names") or []]
        reference_raw, reference_matrix = _scaled_reference_matrix(
            bundle, reference_frame, feature_names
        )
    except Exception:
        return None
    bundle["knn_model"] = NearestNeighbors(
        n_neighbors=min(KNN_K, len(reference_frame)), metric="euclidean"
    ).fit(reference_matrix)
    name_fn = getattr(module, ERA_SPECS[era]["name"], None)
    key = ERA_SPECS[era]["key"]
    bundle["knn_reference"] = [
        {
            "country": name_fn(row) if name_fn else str(row[key]),
            "year": int(row["year"]),
            "label": module.reference_label(row),
            "features": {
                feature: round(float(value), 4)
                for feature, value in zip(feature_names, reference_raw[position])
            },
        }
        for position, (_, row) in enumerate(reference_frame.iterrows())
    ]
    for calibrator_key in ("war_risk_calibrator", "stacking_calibrator"):
        bundle.pop(calibrator_key, None)
        if v1_bundle.get(calibrator_key) is not None:
            bundle[calibrator_key] = v1_bundle[calibrator_key]
    _atomic_dump(bundle, path)
    return {
        "bundle": str(path.relative_to(ROOT)).replace("\\", "/"),
        "knn_rows": len(bundle["knn_reference"]),
        "reference_year_range": [
            int(reference_frame["year"].min()),
            int(reference_frame["year"].max()),
        ],
        "calibrators": [
            key
            for key in ("war_risk_calibrator", "stacking_calibrator")
            if bundle.get(key) is not None
        ],
    }


def _refresh_v3_bundle(
    era: int, v1_bundle: dict[str, Any]
) -> dict[str, Any] | None:
    """用刷新后的 v1 基模型同步 ``bundle_v3.joblib``，保留 v3 专属战争结果模型。

    v3 payload 本就是「v1 基模型 + war_outcome 覆盖」，因此刷新 v1 的
    cabinet/macro/cart/lda/kmeans/gmm/knn/scaler 后必须把同一批基模型同步进 v3，
    否则同一进程内 v1 与 v3 的可解释性产物会分叉。
    """
    path = ROOT / "models" / f"era{era}" / V3_BUNDLE_FILENAME
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        return None
    preserved = {key: bundle.get(key) for key in V3_PRESERVE_KEYS if key in bundle}
    merged = dict(v1_bundle)
    merged.update(preserved)
    # v1 的 feature_names 必须与 v3 的战争模型列约定一致
    if list(bundle.get("feature_names") or []) != list(merged.get("feature_names") or []):
        merged["feature_names"] = list(bundle.get("feature_names") or [])
    _atomic_dump(merged, path)
    return {
        "bundle": str(path.relative_to(ROOT)).replace("\\", "/"),
        "war_outcome_method": merged.get("war_outcome_method"),
        "preserved": sorted(preserved),
        "knn_rows": len(list(merged.get("knn_reference") or [])),
        "calibrators": [
            key
            for key in ("war_risk_calibrator", "stacking_calibrator")
            if merged.get(key) is not None
        ],
    }


def _war_risk_arrays(
    module: Any, frame: Any, splits: dict[str, np.ndarray], key: str
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_frame = frame[frame["year"].isin(splits["train"])]
    test_frame = frame[frame["year"].isin(splits["test"])]

    train_mask = train_frame["war_label"].notna().to_numpy()
    X_train = train_frame.loc[train_mask, module.FEATURE_NAMES].to_numpy(dtype=float)
    y_train = train_frame.loc[train_mask, "war_label"].astype(int).to_numpy()
    groups = train_frame.loc[train_mask, key].to_numpy()

    test_mask = test_frame["war_label"].notna().to_numpy()
    X_test = test_frame.loc[test_mask, module.FEATURE_NAMES].to_numpy(dtype=float)
    y_test = test_frame.loc[test_mask, "war_label"].astype(int).to_numpy()
    return train_frame, X_train, y_train, groups, X_test, y_test


def _fit_calibration(
    bundle: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[IsotonicRegression, dict[str, Any]]:
    model = bundle["war_risk_model"]
    oof = _group_oof_proba(model, X_train, y_train, groups)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof, y_train)

    before = _positive_proba(model, X_test)
    after = _calibrated(calibrator, before)
    war_risk = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "brier_before": round(float(brier_score_loss(y_test, before)), 6),
        "brier_after": round(float(brier_score_loss(y_test, after)), 6),
        "ece_before": round(_ece(y_test, before), 6),
        "ece_after": round(_ece(y_test, after), 6),
    }
    return calibrator, war_risk


def _fit_stacking_calibration(
    bundle: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[IsotonicRegression | None, dict[str, Any]]:
    model = bundle.get("stacking_model")
    fit_split = "outer GroupKFold OOF"
    if model is None:
        return None, {"status": "n/a", "reason": "bundle 无 stacking_model"}
    if len(y_test) == 0:
        return None, {"status": "n/a", "reason": "测试段无标签"}
    try:
        before = _positive_proba(model, X_test)
    except Exception as exc:  # pragma: no cover - 防御损坏 bundle
        return None, {"status": "n/a", "reason": f"stacking predict_proba 失败：{exc}"}

    summary: dict[str, Any] = {
        "fit_split": fit_split,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "brier_before": round(float(brier_score_loss(y_test, before)), 6),
        "ece_before": round(_ece(y_test, before), 6),
    }
    oof, reason = _stacking_oof_proba(model, X_train, y_train, groups)
    if oof is None:
        summary.update({"status": "n/a", "reason": reason})
        return None, summary

    calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof, y_train)
    after = _calibrated(calibrator, before)
    summary.update(
        {
            "status": "isotonic",
            "brier_after": round(float(brier_score_loss(y_test, after)), 6),
            "ece_after": round(_ece(y_test, after), 6),
        }
    )
    return calibrator, summary


def _scenario_evaluation(
    era: int,
    module: Any,
    bundle: dict[str, Any],
    calibrator: IsotonicRegression,
    frame: Any,
) -> dict[str, Any]:
    window = (
        tuple(module.SCENARIO_KNN_WINDOW)
        if era == 1
        else tuple(module.SCENARIO_WINDOW)
    )
    scenario = frame[frame["year"].between(*window)]
    scenario = scenario[scenario["war_label"].notna()]
    if scenario.empty:
        return {
            "window": [int(window[0]), int(window[1])],
            "n": 0,
            "positives": 0,
            "roc_auc": None,
            "pr_auc": None,
            "brier": None,
            "ece": None,
            "kind": "hindcast",
            "caveat": "scenario 窗口没有有标签观测行",
        }

    X = scenario[module.FEATURE_NAMES].to_numpy(dtype=float)
    y = scenario["war_label"].astype(int).to_numpy()
    raw = _positive_proba(bundle["war_risk_model"], X)
    probability = _calibrated(calibrator, raw)
    unique = np.unique(y)
    result = {
        "window": [int(window[0]), int(window[1])],
        "n": int(len(y)),
        "positives": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, probability)), 6)
        if len(unique) > 1
        else None,
        "pr_auc": round(float(average_precision_score(y, probability)), 6)
        if len(unique) > 1
        else None,
        "brier": round(float(brier_score_loss(y, probability)), 6),
        "ece": round(_ece(y, probability), 6),
        "kind": "hindcast",
        "caveat": "scenario years fall in train/val for the shipped bundle",
        "probability_source": "war_risk_calibrator",
    }
    if era == 1:
        result["note"] = (
            "精确剧本 -431..-403 无观测行；回测使用最近世纪分箱 -500/-400，"
            "其年份落在 val 段。"
        )
    return result


# ---------------------------------------------------------------------------
# 原子写入与校验
# ---------------------------------------------------------------------------
def _atomic_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(payload, tmp, compress=3)
    os.replace(tmp, path)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(_round_nested(payload), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def refresh_era(era: int) -> dict[str, Any]:
    spec = ERA_SPECS[era]
    module = importlib.import_module(spec["module"])
    output_dir = ROOT / "models" / f"era{era}"
    bundle_path = output_dir / "bundle.joblib"
    metrics_path = output_dir / "metrics.json"

    bundle = joblib.load(bundle_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    panel = module.load_panel()
    frame = module.add_targets(module.build_features(panel))
    splits = module.split_years(frame)

    train_frame, X_train, y_train, groups, X_test, y_test = _war_risk_arrays(
        module, frame, splits, spec["key"]
    )
    knn_summary = _refresh_knn(
        module, bundle, metrics, frame, train_frame, spec["key"], spec["name"]
    )
    calibrator, war_risk_calibration = _fit_calibration(
        bundle, X_train, y_train, groups, X_test, y_test
    )
    bundle["war_risk_calibrator"] = calibrator

    stacking_calibrator, stacking_calibration = _fit_stacking_calibration(
        bundle, X_train, y_train, groups, X_test, y_test
    )
    bundle.pop("stacking_calibrator", None)
    if stacking_calibrator is not None:
        bundle["stacking_calibrator"] = stacking_calibrator

    metrics["calibration"] = {
        "method": "isotonic",
        "fit_split": "train_groupkfold_oof",
        "war_risk": war_risk_calibration,
        "stacking": stacking_calibration,
    }
    metrics["scenario_evaluation"] = _scenario_evaluation(
        era, module, bundle, calibrator, frame
    )
    metrics["refresh"] = {
        "script": "ml_pipeline/refresh_bundles.py",
        "base_retrain": False,
        "knn": "scenario_aware",
        "calibration": "isotonic_war_risk+stacking",
    }

    _atomic_dump(bundle, bundle_path)
    _atomic_write_json(metrics, metrics_path)
    # v1 刷新完成后，把同源校准器 / kNN 切片 / 基模型同步进 v2 与 v3 bundle，
    # 保证三个家族在同一回合看到一致的可解释性与概率标定。
    v2_summary = _refresh_v2_bundle(era, module, frame, bundle)
    v3_summary = _refresh_v3_bundle(era, bundle)
    return {
        "era": module.ERA_ID,
        "knn": knn_summary,
        "calibration": war_risk_calibration,
        "stacking_calibration": stacking_calibration,
        "scenario": metrics["scenario_evaluation"],
        "v2_sync": v2_summary,
        "v3_sync": v3_summary,
        "bundle_sha256": _sha256(bundle_path),
        "metrics_sha256": _sha256(metrics_path),
    }


def main() -> int:
    summaries = [refresh_era(era) for era in sorted(ERA_SPECS)]
    print("bundle 后处理完成（未重训基模型）")
    for summary in summaries:
        knn = summary["knn"]
        calibration = summary["calibration"]
        scenario = summary["scenario"]
        print(
            f"  {summary['era']}: kNN {knn['reference_rows']} 行 "
            f"{knn['reference_year_range'][0]}..{knn['reference_year_range'][1]} "
            f"scenario_overlap={knn['scenario_overlap']}"
        )
        print(
            f"         war_risk Brier {calibration['brier_before']} → "
            f"{calibration['brier_after']}，ECE {calibration['ece_before']} → "
            f"{calibration['ece_after']}"
        )
        stacking = summary["stacking_calibration"]
        if stacking.get("status") == "isotonic":
            print(
                f"         stacking Brier {stacking['brier_before']} → "
                f"{stacking['brier_after']}，ECE {stacking['ece_before']} → "
                f"{stacking['ece_after']}"
            )
        else:
            print(
                f"         stacking 校准 n/a：{stacking.get('reason')}；"
                f"原始 Brier={stacking.get('brier_before')} "
                f"ECE={stacking.get('ece_before')}"
            )
        print(
            f"         scenario {scenario['window'][0]}..{scenario['window'][1]} "
            f"n={scenario['n']} AUC={scenario['roc_auc']} "
            f"Brier={scenario['brier']}"
        )
        print(f"         bundle sha256={summary['bundle_sha256'][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
