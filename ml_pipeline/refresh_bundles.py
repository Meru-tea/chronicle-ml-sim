#!/usr/bin/env python3
"""后处理四时代 v1 bundle：剧本感知 kNN + isotonic 风险校准 + 剧本窗口回测。

不重训基模型、不改特征 schema。流程对每个时代：

1. 用训练脚本自身的 ``knn_reference_rows(train_frame, frame)`` 重建参考切片，
   保证至少覆盖剧本窗口（era1 用 -500/-400 世纪分箱，era4 用 1995–2005）；
2. 以训练段 ``GroupKFold(5)`` 折外概率拟合 ``IsotonicRegression``，写入
   ``bundle["war_risk_calibrator"]``，并记录测试段校准前后的 Brier/ECE；
3. 在剧本窗口（era1 用最近世纪分箱）上计算 hindcast 指标。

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

    prep = bundle["war_risk_model"].named_steps["prep"]
    reference_raw = prep.named_steps["imputer"].transform(
        reference_frame[module.FEATURE_NAMES].to_numpy(dtype=float)
    )
    reference_matrix = prep.named_steps["scaler"].transform(reference_raw)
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


def _stacking_test_metrics(
    bundle: dict[str, Any], X_test: np.ndarray, y_test: np.ndarray
) -> dict[str, Any]:
    model = bundle.get("stacking_model")
    if model is None or len(y_test) == 0:
        return {"status": "skipped", "reason": "bundle 无 stacking_model 或测试段无标签"}
    try:
        probability = _positive_proba(model, X_test)
    except Exception as exc:  # pragma: no cover - 防御损坏 bundle
        return {"status": "skipped", "reason": f"stacking predict_proba 失败：{exc}"}
    return {
        "status": "raw_only",
        "reason": (
            "bundle 的 StackingClassifier 把 GroupKFold(5) 折外索引存成 cv=list"
            "（绑定完整训练集行号），无法在 GroupKFold 外层折的子集上复用；"
            "重建集成不属于后校准，故不拟合 stacking_calibrator。"
        ),
        "n_test": int(len(y_test)),
        "brier_before": round(float(brier_score_loss(y_test, probability)), 6),
        "ece_before": round(_ece(y_test, probability), 6),
    }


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

    metrics["calibration"] = {
        "method": "isotonic",
        "fit_split": "train_groupkfold_oof",
        "war_risk": war_risk_calibration,
        "stacking": _stacking_test_metrics(bundle, X_test, y_test),
    }
    metrics["scenario_evaluation"] = _scenario_evaluation(
        era, module, bundle, calibrator, frame
    )
    metrics["refresh"] = {
        "script": "ml_pipeline/refresh_bundles.py",
        "base_retrain": False,
        "knn": "scenario_aware",
        "calibration": "isotonic_war_risk",
    }

    _atomic_dump(bundle, bundle_path)
    _atomic_write_json(metrics, metrics_path)
    return {
        "era": module.ERA_ID,
        "knn": knn_summary,
        "calibration": war_risk_calibration,
        "scenario": metrics["scenario_evaluation"],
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
        print(
            f"         scenario {scenario['window'][0]}..{scenario['window'][1]} "
            f"n={scenario['n']} AUC={scenario['roc_auc']} "
            f"Brier={scenario['brier']}"
        )
        print(f"         bundle sha256={summary['bundle_sha256'][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
