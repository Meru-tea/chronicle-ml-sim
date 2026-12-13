#!/usr/bin/env python3
"""可复现的模型审计：只读取已有 bundle / 数据 / 配置，不重训、不联网。

运行：
    .venv/Scripts/python.exe ml_pipeline/audit_models.py

输出：
    reports/model_cards.json
    reports/MODEL_AUDIT.md

审计口径：
* 特征、目标、时序切分直接 import ``ml_pipeline.train_era{1..4}_*`` 重建；
* war_risk / macro / war_outcome 概率来自 ``models/eraN/bundle.joblib``；
* 默认开局 OOD 通过 ``backend.inference.ModelGateway._feature_dict`` 构造；
* 所有浮点结果在 JSON 中保留 6 位小数，报告表格保留 4 位小数。
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    r2_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRIC_KEYS = ("economy", "military", "society", "diplomacy")

ERA_SPECS: dict[int, dict[str, str]] = {
    1: {"module": "train_era1_ancient", "era_id": "era1_ancient"},
    2: {"module": "train_era2_renaissance", "era_id": "era2_renaissance"},
    3: {"module": "train_era3_imperial", "era_id": "era3_imperial"},
    4: {"module": "train_era4_modern", "era_id": "era4_modern"},
}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round(value: Any, digits: int = 6) -> float | None:
    number = _finite(value)
    return None if number is None else round(number, digits)


def _fmt(value: Any, digits: int = 4) -> str:
    number = _finite(value)
    if number is None:
        return "n/a"
    return f"{number:,.{digits}f}"


def _pct(value: Any, digits: int = 1) -> str:
    number = _finite(value)
    if number is None:
        return "n/a"
    return f"{number * 100:.{digits}f}%"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _positive_proba(model: Any, X: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """取正类概率；兼容 classes_ 顺序不是 [0, 1] 的模型。"""
    if X.size == 0:
        return None, "空特征矩阵"
    try:
        proba = np.asarray(model.predict_proba(X), dtype=float)
    except Exception as exc:  # pragma: no cover - 防御损坏 bundle
        return None, f"predict_proba 失败：{exc}"
    classes = list(getattr(model, "classes_", [0, 1]))
    if proba.ndim != 2 or proba.shape[1] != len(classes):
        return None, "predict_proba 输出维度与 classes_ 不一致"
    if 1 in classes:
        return proba[:, classes.index(1)], None
    if len(classes) == 1:
        return np.full(len(proba), float(classes[0])), None
    return proba[:, -1], None


def _ece(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float | None:
    if len(y_true) == 0:
        return None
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
        confidence = float(probability[mask].mean())
        accuracy = float(y_true[mask].mean())
        total += (count / len(y_true)) * abs(accuracy - confidence)
    return float(total)


def _split_mask(frame: Any, years: np.ndarray) -> np.ndarray:
    return frame["year"].isin(years).to_numpy()


def cutoff_backtest(
    frame: Any,
    feature_names: list[str],
    cutoff_year: int,
    test_start: int,
    test_end: int,
    *,
    bin_approximation: bool = False,
) -> dict[str, Any]:
    """固定逻辑回归的 rolling-origin 截止点回测（不调参、不看测试段）。

    训练集 = ``war_label`` 非空且 ``year < cutoff_year``；测试集 = 剧本窗口内
    ``war_label`` 非空的样本。返回 n / 正例 / ROC-AUC / PR-AUC / Brier / ECE(10)；
    样本 <10 或训练/测试只有单一类别时给出 ``status='n/a'`` 及原因。
    """
    labels = frame["war_label"]
    train_mask = (frame["year"] < cutoff_year) & labels.notna()
    test_mask = (
        (frame["year"] >= test_start)
        & (frame["year"] <= test_end)
        & labels.notna()
    )
    train = frame.loc[train_mask]
    test = frame.loc[test_mask]

    y_train = train["war_label"].astype(int).to_numpy()
    y_test = test["war_label"].astype(int).to_numpy()
    result: dict[str, Any] = {
        "method": "fixed LogisticRegression(C=0.3, class_weight='balanced')",
        "cutoff_year": int(cutoff_year),
        "window": [int(test_start), int(test_end)],
        "bin_approximation": bool(bin_approximation),
        "train_n": int(len(train)),
        "train_positives": int((y_train == 1).sum()),
        "n": int(len(test)),
        "positives": int((y_test == 1).sum()),
    }
    if bin_approximation:
        result["bin_approximation_note"] = (
            "era1 面板为世纪分箱，剧本窗口内无观测行；训练截止 year<-500、"
            "测试取 -500/-400 两个世纪分箱，并非精确 -431/-403。"
        )

    if len(train) == 0:
        result.update({"status": "n/a", "reason": "截止点之前没有有标签训练样本"})
        return result
    if len(np.unique(y_train)) < 2:
        result.update({"status": "n/a", "reason": "训练段只有单一类别"})
        return result
    if len(test) < 10:
        result.update({"status": "n/a", "reason": f"测试样本过少（n={len(test)} < 10）"})
        return result
    if len(np.unique(y_test)) < 2:
        result.update({"status": "n/a", "reason": "测试段只有单一类别"})
        return result

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.3,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    try:
        model.fit(
            train[feature_names].to_numpy(dtype=float),
            y_train,
        )
        probability, error = _positive_proba(
            model, test[feature_names].to_numpy(dtype=float)
        )
    except Exception as exc:  # pragma: no cover - 防御损坏数据
        result.update({"status": "n/a", "reason": f"拟合/推理失败：{exc}"})
        return result
    if probability is None:
        result.update({"status": "n/a", "reason": str(error)})
        return result

    result.update(
        {
            "status": "ok",
            "roc_auc": _round(roc_auc_score(y_test, probability)),
            "pr_auc": _round(average_precision_score(y_test, probability)),
            "brier": _round(brier_score_loss(y_test, probability)),
            "ece_10bin": _round(_ece(y_test, probability)),
        }
    )
    return result


def _split_stats(sub: Any) -> dict[str, Any]:
    labels = sub["war_label"] if "war_label" in sub.columns else None
    labeled = labels.notna() if labels is not None else None
    positives = int(((labels == 1) & labeled).sum()) if labels is not None else None
    return {
        "rows": int(len(sub)),
        "year_min": int(sub["year"].min()) if len(sub) else None,
        "year_max": int(sub["year"].max()) if len(sub) else None,
        "labeled": int(labeled.sum()) if labeled is not None else None,
        "positives": positives,
    }


# ---------------------------------------------------------------------------
# 各审计块
# ---------------------------------------------------------------------------
def _audit_war_risk(
    bundle: dict[str, Any],
    sub: Any,
    feature_names: list[str],
    metrics: dict[str, Any] | None,
    na: list[dict[str, str]],
) -> dict[str, Any]:
    labels = sub["war_label"]
    mask = labels.notna().to_numpy()
    y = labels.loc[mask].astype(int).to_numpy()
    if len(y) == 0:
        na.append({"field": "war_risk", "reason": "测试段没有有标签样本"})
        return {"n": 0, "status": "n/a"}

    X = sub.loc[mask, feature_names].to_numpy(dtype=float)
    probability, error = _positive_proba(bundle.get("war_risk_model"), X)
    if probability is None:
        na.append({"field": "war_risk", "reason": str(error)})
        return {"n": int(len(y)), "status": "n/a", "reason": error}

    positive_rate = float(y.mean())
    majority = max(positive_rate, 1.0 - positive_rate)
    predicted = (probability >= 0.5).astype(int)
    unique = np.unique(y)

    result: dict[str, Any] = {
        "n": int(len(y)),
        "positive_rate": _round(positive_rate),
        "accuracy": _round(accuracy_score(y, predicted)),
        "majority_baseline": _round(majority),
        "beats_majority_baseline": bool(accuracy_score(y, predicted) > majority),
        "roc_auc": _round(roc_auc_score(y, probability)) if len(unique) > 1 else None,
        "pr_auc": _round(average_precision_score(y, probability)) if len(unique) > 1 else None,
        "brier": _round(brier_score_loss(y, probability)),
        "ece_10bin": _round(_ece(y, probability)),
        "threshold": 0.5,
        "probability_min": _round(probability.min()),
        "probability_max": _round(probability.max()),
        "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "minority_positive": bool(positive_rate < 0.5),
    }
    if result["roc_auc"] is None:
        na.append({"field": "war_risk.roc_auc", "reason": "测试段只有单一类别"})

    reported = (
        ((metrics or {}).get("models", {}).get("war_risk_model", {}) or {})
        .get("metrics", {})
        .get("test", {})
    )
    result["metrics_json_test"] = {
        key: reported.get(key)
        for key in ("n", "positive_rate", "accuracy", "roc_auc", "pr_auc")
        if key in reported
    }
    if reported:
        result["matches_metrics_json"] = all(
            abs(float(result[key]) - float(reported[key])) <= 5e-4
            for key in ("positive_rate", "accuracy", "roc_auc", "pr_auc")
            if result.get(key) is not None and key in reported
        )
        if result.get("n") is not None and "n" in reported:
            result["matches_metrics_json"] = bool(
                result["matches_metrics_json"] and int(result["n"]) == int(reported["n"])
            )
    return result


def _audit_war_outcome(
    module: Any,
    bundle: dict[str, Any],
    frame: Any,
    splits: dict[str, np.ndarray],
    metrics: dict[str, Any] | None,
    na: list[dict[str, str]],
) -> dict[str, Any]:
    try:
        pairs = module.outcome_pairs(frame)
    except Exception as exc:
        na.append({"field": "war_outcome", "reason": f"outcome_pairs 失败：{exc}"})
        return {"status": "n/a", "reason": str(exc)}

    test_pairs = pairs[pairs["year"].isin(splits["test"])] if len(pairs) else pairs
    label_semantics = (
        (metrics or {}).get("war_outcome_model_v3", {}).get("label_semantics", {}) or {}
    )
    authentic = label_semantics.get("authentic_war_label")
    label_description = (
        label_semantics.get("note")
        or "metrics.json 未提供标签语义说明"
    )

    result: dict[str, Any] = {
        "n": int(len(test_pairs)),
        "authentic_war_label": authentic,
        "label_description": label_description,
        "label_column": label_semantics.get("column", "war_win"),
    }
    if len(test_pairs) == 0:
        na.append({"field": "war_outcome", "reason": "测试段没有战局配对样本"})
        result["status"] = "n/a"
        return result

    y = test_pairs["win"].astype(int).to_numpy()
    X = test_pairs[["strength_diff", "strength_ratio"]].to_numpy(dtype=float)
    probability, error = _positive_proba(bundle.get("war_outcome_model"), X)
    if probability is None:
        na.append({"field": "war_outcome", "reason": str(error)})
        result["status"] = "n/a"
        result["reason"] = error
        return result

    unique = np.unique(y)
    result.update(
        {
            "positive_rate": _round(float(y.mean())),
            "roc_auc": _round(roc_auc_score(y, probability)) if len(unique) > 1 else None,
            "pr_auc": _round(average_precision_score(y, probability)) if len(unique) > 1 else None,
            "accuracy": _round(accuracy_score(y, (probability >= 0.5).astype(int))),
            "degenerate": bool(len(y) < 30),
            "small_sample_note": (
                "测试配对样本 <30，AUC 不具统计意义" if len(y) < 30 else None
            ),
        }
    )
    if result["roc_auc"] is None:
        na.append({"field": "war_outcome.roc_auc", "reason": "测试段只有单一类别"})

    reported = (
        ((metrics or {}).get("models", {}).get("war_outcome_model", {}) or {})
        .get("metrics", {})
        .get("test", {})
    )
    result["metrics_json_test"] = {
        key: reported.get(key) for key in ("n", "roc_auc", "pr_auc") if key in reported
    }
    if reported:
        result["matches_metrics_json"] = all(
            abs(float(result[key]) - float(reported[key])) <= 5e-4
            for key in ("roc_auc", "pr_auc")
            if result.get(key) is not None and key in reported
        ) and int(result["n"]) == int(reported.get("n", -1))
    return result


def _audit_macro(
    bundle: dict[str, Any],
    sub: Any,
    feature_names: list[str],
    metrics: dict[str, Any] | None,
    na: list[dict[str, str]],
) -> dict[str, Any]:
    models = bundle.get("macro_regressor") or {}
    reported_all = (
        ((metrics or {}).get("models", {}).get("macro_regressor", {}) or {})
        .get("metrics", {})
        .get("test", {})
    )
    output: dict[str, Any] = {}
    for metric in METRIC_KEYS:
        column = f"delta_{metric}"
        entry: dict[str, Any] = {"target": column}
        if column not in sub.columns:
            entry.update({"n": 0, "test_r2": None, "status": "n/a", "reason": "缺少目标列"})
            na.append({"field": f"macro.{metric}", "reason": "缺少目标列"})
            output[metric] = entry
            continue
        mask = sub[column].notna().to_numpy()
        y = sub.loc[mask, column].to_numpy(dtype=float)
        entry["n"] = int(len(y))
        if len(y) < 2 or metric not in models:
            entry.update({"test_r2": None, "status": "n/a", "reason": "样本不足或 bundle 无该回归器"})
            na.append({"field": f"macro.{metric}", "reason": entry["reason"]})
            output[metric] = entry
            continue
        X = sub.loc[mask, feature_names].to_numpy(dtype=float)
        try:
            prediction = models[metric].predict(X)
            value = float(r2_score(y, prediction))
        except Exception as exc:
            entry.update({"test_r2": None, "status": "n/a", "reason": f"predict 失败：{exc}"})
            na.append({"field": f"macro.{metric}", "reason": entry["reason"]})
            output[metric] = entry
            continue
        entry["test_r2"] = _round(value)
        entry["negative"] = bool(value < 0)
        entry["reported_r2"] = _round((reported_all.get(metric, {}) or {}).get("test", {}).get("r2"))
        entry["matches_metrics_json"] = (
            entry["reported_r2"] is not None
            and abs(value - entry["reported_r2"]) <= 5e-4
        )
        output[metric] = entry
    return output


def _tree_estimator(model: Any) -> Any | None:
    if hasattr(model, "tree_"):
        return model
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "tree_"):
                return step
    return None


def _audit_cart(
    bundle: dict[str, Any],
    frame: Any,
    train_sub: Any,
    test_sub: Any,
    feature_names: list[str],
    na: list[dict[str, str]],
) -> dict[str, Any]:
    tree = _tree_estimator(bundle.get("cart_model"))
    if tree is None:
        na.append({"field": "cart", "reason": "bundle 无可用的 CART 树"})
        return {"status": "n/a", "reason": "bundle 无可用的 CART 树"}

    # CART 训练时喂的是「预处理后」特征：与推理侧 ModelGateway._scaled 严格对齐，
    # 优先使用 bundle["scaler"] 单独变换，不能借用可能多一步 imputer 的 Pipeline。
    scaler = bundle.get("scaler")
    prep = None
    if scaler is None or not hasattr(scaler, "transform"):
        war_model = bundle.get("war_risk_model")
        if hasattr(war_model, "named_steps") and "prep" in war_model.named_steps:
            prep = war_model.named_steps["prep"]
        if prep is None:
            prep = getattr(bundle.get("stacking_model"), "named_steps", {}).get("prep")

    def _transform(raw: Any) -> Any:
        if scaler is not None and hasattr(scaler, "transform"):
            values = np.asarray(raw, dtype=float)
            if np.isnan(values).any():
                means = np.ravel(getattr(scaler, "mean_", []))
                if means.size == values.shape[1]:
                    values = np.where(np.isnan(values), means, values)
                else:  # pragma: no cover - 非 StandardScaler 的防御分支
                    values = np.nan_to_num(values, nan=0.0)
            return scaler.transform(values)
        return prep.transform(raw) if prep is not None else raw

    train_mask = train_sub["war_label"].notna().to_numpy()
    y = train_sub.loc[train_mask, "war_label"].astype(int).to_numpy()
    X_raw = train_sub.loc[train_mask, feature_names].to_numpy(dtype=float)
    try:
        X = _transform(X_raw)
    except Exception as exc:
        na.append({"field": "cart", "reason": f"preprocessor.transform 失败：{exc}"})
        return {"status": "n/a", "reason": str(exc)}

    classes = [int(value) for value in getattr(tree, "classes_", [0, 1])]
    counts = np.array([int((y == value).sum()) for value in classes], dtype=float)
    n_classes = len(classes)

    class_weight = getattr(tree, "class_weight", None)
    if class_weight == "balanced":
        # sklearn 的 balanced 权重 = n / (n_classes * n_c)
        weights = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1.0)), 0.0)
    elif isinstance(class_weight, dict):
        weights = np.array([float(class_weight.get(value, 1.0)) for value in classes])
    else:
        weights = np.ones(n_classes, dtype=float)

    nodes = tree.apply(X)
    leaves = [
        node
        for node in range(tree.tree_.node_count)
        if tree.tree_.children_left[node] == tree.tree_.children_right[node]
    ]

    flips: list[dict[str, Any]] = []
    used_leaves = 0
    for node in leaves:
        sample_count = int((nodes == node).sum())
        if sample_count == 0:
            continue
        used_leaves += 1
        value = np.ravel(tree.tree_.value[node]).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where(weights > 0, value / weights, 0.0)
        weighted_class = int(np.argmax(value)) if len(value) else 0
        raw_class = int(np.argmax(raw)) if len(raw) else 0
        if weighted_class != raw_class:
            flips.append(
                {
                    "node": int(node),
                    "train_samples": sample_count,
                    "weighted_argmax": classes[weighted_class] if weighted_class < len(classes) else weighted_class,
                    "raw_argmax": classes[raw_class] if raw_class < len(classes) else raw_class,
                    "weighted_value": _round(value.max()),
                    "raw_recovered": [_round(item) for item in raw],
                }
            )

    # 测试段：CART 实际给出的叶节点类别 vs 还原原始比例后的类别。
    test_mask = test_sub["war_label"].notna().to_numpy()
    X_test_raw = test_sub.loc[test_mask, feature_names].to_numpy(dtype=float)
    test_rows = 0
    test_flipped = 0
    if len(X_test_raw) and (scaler is not None or prep is not None):
        try:
            test_nodes = tree.apply(_transform(X_test_raw))
            test_rows = int(len(test_nodes))
            for node in np.unique(test_nodes):
                node = int(node)
                if tree.tree_.children_left[node] != tree.tree_.children_right[node]:
                    continue
                value = np.ravel(tree.tree_.value[node]).astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw = np.where(weights > 0, value / weights, 0.0)
                if np.argmax(value) != np.argmax(raw):
                    test_flipped += int((test_nodes == node).sum())
        except Exception:
            test_rows = 0
            test_flipped = 0

    return {
        "leaves": int(tree.get_n_leaves()),
        "depth": int(tree.get_depth()),
        "node_count": int(tree.tree_.node_count),
        "used_leaves": used_leaves,
        "flip_leaves": len(flips),
        "flip_leaf_share": _round(len(flips) / used_leaves) if used_leaves else None,
        "flips": flips,
        "test_rows_evaluated": test_rows,
        "test_rows_flipped": test_flipped,
        "test_flip_share": _round(test_flipped / test_rows) if test_rows else None,
        "runtime_label": "np.argmax(tree.value)：class_weight='balanced' 后的加权多数",
        "recovered_label": "tree.value / class_weight 还原的原始样本比例多数",
        "class_counts_train": {str(value): int(count) for value, count in zip(classes, counts)},
    }


def _audit_knn(
    bundle: dict[str, Any],
    scenario_start: int | None,
    scenario_end: int | None,
    na: list[dict[str, str]],
) -> dict[str, Any]:
    references = bundle.get("knn_reference") or []
    years = [
        int(item["year"])
        for item in references
        if isinstance(item, dict) and item.get("year") is not None
    ]
    if not references:
        na.append({"field": "knn", "reason": "bundle 无 knn_reference"})
        return {"references": 0, "status": "n/a", "reason": "bundle 无 knn_reference"}

    year_min = min(years) if years else None
    year_max = max(years) if years else None
    overlap = None
    if years and scenario_start is not None and scenario_end is not None:
        overlap = not (year_max < scenario_start or year_min > scenario_end)
    return {
        "references": int(len(references)),
        "year_min": year_min,
        "year_max": year_max,
        "scenario_start": scenario_start,
        "scenario_end": scenario_end,
        "overlaps_scenario": overlap,
        "reference_rows_from_metrics": (
            None
        ),
    }


def _audit_ood(
    era_id: str,
    config: dict[str, Any],
    metrics: dict[str, Any] | None,
    na: list[dict[str, str]],
) -> dict[str, Any]:
    model_bundle = (metrics or {}).get("models", {}).get("knn_model", {}).get("metrics", {})
    try:
        from backend.inference import ModelGateway
    except Exception as exc:
        na.append({"field": "ood", "reason": f"无法导入 ModelGateway：{exc}"})
        return {"status": "n/a", "reason": str(exc)}

    # 审计固定看默认 v1 bundle，避免环境变量把报告切到 v2/v3。
    saved = os.environ.pop("CHRONICLE_MODEL_BUNDLE", None)
    try:
        cfg = dict(config)
        cfg["model_bundle"] = "v1"
        gateway = ModelGateway(era_id, cfg, models_root=ROOT / "models")
        if gateway.fallback_mode or not gateway.bundle:
            na.append({"field": "ood", "reason": "bundle 不可用，ModelGateway 进入 fallback"})
            return {"status": "n/a", "reason": "bundle 不可用，ModelGateway 进入 fallback"}

        state = dict(cfg.get("initial_state") or {})
        sliders = {
            str(item["key"]): float(item.get("default", 0.0))
            for item in cfg.get("sliders", [])
        }
        neighbors = [
            {
                "relation": float(item.get("initial_relation", 0.0)),
                "cinc": float(item.get("cinc", 0.05)),
            }
            for item in cfg.get("neighbors", [])
        ]

        try:
            feature_dict = gateway._feature_dict(state, sliders, neighbors)
        except Exception as exc:
            na.append({"field": "ood", "reason": f"ModelGateway._feature_dict 不可用：{exc}"})
            return {"status": "n/a", "reason": f"私有 API 变更：{exc}"}

        names = [str(name) for name in (gateway.bundle.get("feature_names") or [])]
        scaler = gateway.bundle.get("scaler")
        if not names or scaler is None or not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
            na.append({"field": "ood", "reason": "bundle 缺少 feature_names 或已 fit 的 scaler"})
            return {"status": "n/a", "reason": "bundle 缺少 feature_names 或已 fit 的 scaler"}

        vector = np.array([float(feature_dict.get(name, 0.0)) for name in names], dtype=float)
        mean = np.asarray(scaler.mean_, dtype=float)
        scale = np.asarray(scaler.scale_, dtype=float)
        if mean.shape[0] != len(names) or scale.shape[0] != len(names):
            na.append({"field": "ood", "reason": "scaler 维度与 feature_names 不一致"})
            return {"status": "n/a", "reason": "scaler 维度与 feature_names 不一致"}
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(scale > 0, (vector - mean) / scale, np.nan)

        rows = []
        for name, value, mu, sigma, z_value in zip(names, vector, mean, scale, z):
            rows.append(
                {
                    "feature": name,
                    "value": _round(value),
                    "train_mean": _round(mu),
                    "train_std": _round(sigma),
                    "z": _round(z_value),
                }
            )
        finite_rows = [row for row in rows if row["z"] is not None]
        finite_rows.sort(key=lambda row: (-abs(row["z"]), row["feature"]))
        missing = [row["feature"] for row in rows if row["z"] is None]

        default_state = {
            "initial_state": {key: float(value) for key, value in state.items()},
            "sliders": sliders,
            "neighbors": neighbors,
        }
        result = {
            "feature_count": len(names),
            "max_abs_z": _round(max((abs(row["z"]) for row in finite_rows), default=None)),
            "top3": finite_rows[:3],
            "missing_features": missing,
            "default_state": default_state,
            "bundle": gateway.model_bundle,
            "reference_count_hint": model_bundle.get("reference_rows"),
        }
        if missing:
            na.append({"field": "ood", "reason": f"以下特征无法计算 z：{', '.join(missing)}"})
        return result
    finally:
        if saved is not None:
            os.environ["CHRONICLE_MODEL_BUNDLE"] = saved


def _scenario_splits(
    scenario_start: int | None,
    scenario_end: int | None,
    split_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if scenario_start is None or scenario_end is None:
        return {"start_year": scenario_start, "end_year": scenario_end, "splits": [], "primary": None}
    overlaps = []
    primary = None
    for name, stats in split_stats.items():
        year_min, year_max = stats.get("year_min"), stats.get("year_max")
        if year_min is None or year_max is None:
            continue
        if not (scenario_end < year_min or scenario_start > year_max):
            overlaps.append(name)
        if primary is None and year_min <= scenario_start <= year_max:
            primary = name
    return {
        "start_year": scenario_start,
        "end_year": scenario_end,
        "splits": overlaps,
        "primary": primary,
    }


# ---------------------------------------------------------------------------
# 单时代审计
# ---------------------------------------------------------------------------
def audit_era(era: int) -> dict[str, Any]:
    spec = ERA_SPECS[era]
    era_id = spec["era_id"]
    out: dict[str, Any] = {"era": f"era{era}", "era_id": era_id, "na": []}
    na: list[dict[str, str]] = out["na"]

    module_path = f"ml_pipeline.{spec['module']}"
    try:
        module = importlib.import_module(module_path)
    except Exception as exc:
        na.append({"field": "module", "reason": f"导入 {module_path} 失败：{exc}"})
        out["status"] = "n/a"
        return out

    data_path = ROOT / "data" / "processed" / f"era{era}.csv"
    bundle_path = ROOT / "models" / f"era{era}" / "bundle.joblib"
    metrics_path = ROOT / "models" / f"era{era}" / "metrics.json"
    config_path = ROOT / "backend" / "era_configs" / f"era{era}.json"

    metrics = _read_json(metrics_path)
    config = _read_json(config_path) or {}
    out["inputs"] = {
        "data": str(data_path.relative_to(ROOT)) if data_path.exists() else None,
        "bundle": str(bundle_path.relative_to(ROOT)) if bundle_path.exists() else None,
        "metrics": str(metrics_path.relative_to(ROOT)) if metrics_path.exists() else None,
        "config": str(config_path.relative_to(ROOT)) if config_path.exists() else None,
    }

    if not data_path.exists():
        na.append({"field": "dataset", "reason": "数据文件缺失"})
        out["status"] = "n/a"
        return out
    if not bundle_path.exists():
        na.append({"field": "bundle", "reason": "bundle.joblib 缺失，war_risk/macro/cart/ood 不可计算"})
    else:
        try:
            out["bundle"] = joblib.load(bundle_path)
        except Exception as exc:
            na.append({"field": "bundle", "reason": f"joblib.load 失败：{exc}"})

    try:
        panel = module.load_panel()
        frame = module.add_targets(module.build_features(panel))
        splits = module.split_years(frame)
    except Exception as exc:
        na.append({"field": "dataset", "reason": f"重建特征/切分失败：{exc}"})
        out["status"] = "n/a"
        return out

    feature_names = [str(name) for name in getattr(module, "FEATURE_NAMES", [])]
    id_column = "polity_id" if "polity_id" in panel.columns else "country_code"
    out["dataset"] = {
        "rows": int(len(panel)),
        "countries": int(panel[id_column].nunique()),
        "country_column": id_column,
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "war_label": "war_label",
        "war_label_positives": int((frame["war_label"] == 1).sum()),
        "war_label_labeled": int(frame["war_label"].notna().sum()),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "metrics_json_summary": (metrics or {}).get("dataset_summary"),
    }

    masks = {name: _split_mask(frame, splits[name]) for name in ("train", "val", "test")}
    split_stats: dict[str, dict[str, Any]] = {}
    for name, mask in masks.items():
        split_stats[name] = _split_stats(frame[mask])
    out["splits"] = split_stats

    meta = config.get("era_meta") or {}
    scenario_start = meta.get("start_year")
    scenario_end = meta.get("end_year")
    out["scenario"] = {
        "title": meta.get("title"),
        "subtitle": meta.get("subtitle"),
        **_scenario_splits(scenario_start, scenario_end, split_stats),
    }

    # rolling-origin 截止点回测（固定基线；与 shipped bundle 无关）
    bin_approximation = era == 1
    cutoff_year = int(scenario_start) if scenario_start is not None else None
    test_start = int(scenario_start) if scenario_start is not None else None
    test_end = int(scenario_end) if scenario_end is not None else None
    if bin_approximation:
        # era1 面板为世纪分箱，-431..-403 无观测行；退化为 -500/-400 分箱。
        cutoff_year, test_start, test_end = -500, -500, -400
    if cutoff_year is None or test_start is None or test_end is None:
        out["scenario_cutoff_backtest"] = {
            "status": "n/a",
            "reason": "era_config 缺少剧本窗口 start_year/end_year",
        }
    else:
        out["scenario_cutoff_backtest"] = cutoff_backtest(
            frame,
            feature_names,
            cutoff_year,
            test_start,
            test_end,
            bin_approximation=bin_approximation,
        )

    if "bundle" not in out:
        return out
    bundle = out.pop("bundle")

    # war_risk
    out["war_risk"] = _audit_war_risk(bundle, frame[masks["test"]], feature_names, metrics, na)

    # war_outcome
    out["war_outcome"] = _audit_war_outcome(module, bundle, frame, splits, metrics, na)

    # macro
    out["macro_regressor"] = _audit_macro(bundle, frame[masks["test"]], feature_names, metrics, na)

    # CART（训练段用于重建叶节点原始比例，测试段用于翻转统计）
    out["cart"] = _audit_cart(
        bundle,
        frame,
        frame[masks["train"]],
        frame[masks["test"]],
        feature_names,
        na,
    )

    # kNN
    knn = _audit_knn(bundle, scenario_start, scenario_end, na)
    metrics_knn = (
        ((metrics or {}).get("models", {}).get("knn_model", {}) or {}).get("metrics", {})
    )
    knn["reference_rows_from_metrics"] = metrics_knn.get("reference_rows")
    knn["reference_year_range"] = metrics_knn.get("reference_year_range")
    knn["metrics_scenario_window"] = metrics_knn.get("scenario_window")
    knn["metrics_scenario_overlap"] = metrics_knn.get("scenario_overlap")
    out["knn"] = knn

    # 后处理：isotonic 校准与剧本窗口 hindcast（直接读 metrics.json）
    calibration = (metrics or {}).get("calibration") or {}
    out["calibration"] = {
        **calibration,
        "war_risk_calibrator_in_bundle": bundle.get("war_risk_calibrator") is not None,
        "stacking_calibrator_in_bundle": bundle.get("stacking_calibrator") is not None,
    }
    out["scenario_evaluation"] = (metrics or {}).get("scenario_evaluation") or {
        "window": [scenario_start, scenario_end],
        "n": 0,
        "kind": "hindcast",
        "reason": "metrics.json 无 scenario_evaluation",
    }

    # OOD 默认开局
    out["ood"] = _audit_ood(era_id, config, metrics, na)

    if metrics is not None:
        for field, key in (
            ("war_risk", "war_risk_model"),
            ("war_outcome", "war_outcome_model"),
            ("cart", "cart_model"),
        ):
            if field not in out:
                continue
            reported = (metrics.get("models", {}).get(key, {}) or {}).get("metrics", {})
            if field in ("war_risk", "war_outcome"):
                reported = reported.get("test", {})
            out[field].setdefault("metrics_json_values", reported)
    return out


# ---------------------------------------------------------------------------
# Markdown 报告
# ---------------------------------------------------------------------------
def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _era_label(era: dict[str, Any]) -> str:
    title = (era.get("scenario") or {}).get("title") or ""
    return f"{era['era']}{(' ' + title) if title else ''}"


def build_markdown(cards: dict[str, Any]) -> str:
    eras: dict[str, dict[str, Any]] = cards["eras"]
    ordered = [eras[f"era{index}"] for index in range(1, 5)]

    lines: list[str] = []
    lines.append("# 模型审计报告（自动生成）")
    lines.append("")
    lines.append(
        "本报告由 `ml_pipeline/audit_models.py` 生成；只读取已训练 bundle、`metrics.json`、"
        "`data/processed/eraN.csv` 与 `backend/era_configs/eraN.json`，**不重训、不联网**。"
        "所有 war_risk / macro / war_outcome 数值均使用 `models/eraN/bundle.joblib` 重新推理，"
        "并与 `metrics.json` 的训练测试段记录交叉核对。"
    )
    lines.append("")
    lines.append("```bash")
    lines.append(".venv/Scripts/python.exe ml_pipeline/audit_models.py")
    lines.append("```")
    lines.append("")

    # ---------------------------------------------------------------- overview
    lines.append("## 1. 数据与切分")
    rows = []
    for era in ordered:
        ds = era.get("dataset") or {}
        scenario = era.get("scenario") or {}
        rows.append(
            [
                _era_label(era),
                str(ds.get("rows", "n/a")),
                str(ds.get("countries", "n/a")),
                f"{ds.get('year_min', 'n/a')}–{ds.get('year_max', 'n/a')}",
                f"{scenario.get('start_year', 'n/a')}–{scenario.get('end_year', 'n/a')}",
                ", ".join(scenario.get("splits") or []) or "n/a",
                str(scenario.get("primary") or "n/a"),
            ]
        )
    lines.append(
        _table(
            ["时代", "样本行", "国家/政体", "数据年份", "剧本窗口", "落入切分", "主切分"],
            rows,
        )
    )
    lines.append("")

    rows = []
    for era in ordered:
        splits = era.get("splits") or {}
        for name in ("train", "val", "test"):
            stats = splits.get(name) or {}
            rows.append(
                [
                    era["era"],
                    name,
                    f"{stats.get('year_min', 'n/a')}–{stats.get('year_max', 'n/a')}",
                    str(stats.get("rows", "n/a")),
                    str(stats.get("positives", "n/a")),
                ]
            )
    lines.append(_table(["时代", "切分", "年份", "行数", "war_label 正例"], rows))
    lines.append("")

    # ---------------------------------------------------------------- war risk
    lines.append("## 2. war_risk（测试段，概率来自真实 bundle）")
    rows = []
    for era in ordered:
        war = era.get("war_risk") or {}
        rows.append(
            [
                era["era"],
                str(war.get("n", "n/a")),
                _pct(war.get("positive_rate")),
                _fmt(war.get("accuracy")),
                _fmt(war.get("majority_baseline")),
                _fmt(war.get("roc_auc")),
                _fmt(war.get("pr_auc")),
                _fmt(war.get("brier")),
                _fmt(war.get("ece_10bin")),
                _fmt((war.get("metrics_json_test") or {}).get("roc_auc")),
            ]
        )
    lines.append(
        _table(
            [
                "时代",
                "n",
                "正例率",
                "准确率",
                "多数类基线",
                "ROC-AUC",
                "PR-AUC",
                "Brier",
                "ECE(10)",
                "metrics.json AUC",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "> 本节是 bundle 内 `war_risk_model` 的原始概率（未过 isotonic 校准器）；"
        "校准前后对照见第 7 节。多数类基线 = `max(pos_rate, 1-pos_rate)`；"
        "ECE 为 10 个等宽概率桶的加权 |准确率−置信度|。"
        "准确率低于多数类基线意味着 0.5 阈值在不平衡测试段上不如“全猜多数类”。"
    )
    lines.append("")

    # ---------------------------------------------------------------- war outcome
    lines.append("## 3. war_outcome（测试段）")
    rows = []
    for era in ordered:
        outcome = era.get("war_outcome") or {}
        label = "真实战争胜负" if outcome.get("authentic_war_label") else "宏观代理（非战争胜负）"
        rows.append(
            [
                era["era"],
                str(outcome.get("n", "n/a")),
                _fmt(outcome.get("roc_auc")),
                _fmt(outcome.get("pr_auc")),
                label,
                "是" if outcome.get("degenerate") else "否",
            ]
        )
    lines.append(
        _table(["时代", "n", "ROC-AUC", "PR-AUC", "标签性质", "小样本退化"], rows)
    )
    lines.append("")
    for era in ordered:
        outcome = era.get("war_outcome") or {}
        note = outcome.get("label_description")
        if note:
            lines.append(f"- **{era['era']}**：{note}")
    lines.append("")

    # ---------------------------------------------------------------- macro
    lines.append("## 4. macro_regressor（测试段 R²）")
    rows = []
    for era in ordered:
        macro = era.get("macro_regressor") or {}
        row = [era["era"]]
        for metric in METRIC_KEYS:
            entry = macro.get(metric) or {}
            value = entry.get("test_r2")
            text = _fmt(value)
            if entry.get("negative"):
                text = f"{text} ⚠"
            row.append(text)
        rows.append(row)
    lines.append(_table(["时代", "economy", "military", "society", "diplomacy"], rows))
    lines.append("")
    lines.append("> `⚠` 表示 R² < 0：模型在测试段不如直接预测均值。")
    lines.append("")

    # ---------------------------------------------------------------- cart
    lines.append("## 5. CART 叶节点：运行时加权 argmax vs 还原原始比例")
    rows = []
    for era in ordered:
        cart = era.get("cart") or {}
        rows.append(
            [
                era["era"],
                str(cart.get("leaves", "n/a")),
                str(cart.get("depth", "n/a")),
                str(cart.get("used_leaves", "n/a")),
                str(cart.get("flip_leaves", "n/a")),
                _fmt(cart.get("flip_leaf_share")),
                f"{cart.get('test_rows_flipped', 'n/a')}/{cart.get('test_rows_evaluated', 'n/a')}",
                _fmt(cart.get("test_flip_share")),
            ]
        )
    lines.append(
        _table(
            [
                "时代",
                "叶数",
                "深度",
                "有训练样本叶",
                "翻转叶",
                "翻转叶占比",
                "测试翻转行",
                "测试翻转率",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "> 运行时 `_cart_verdict` 取 `np.argmax(tree_.value[node])`；`class_weight='balanced'` "
        "使叶节点值为加权比例。把 `tree_.value` 除以各类权重可还原原始样本比例，"
        "两者 argmax 不同即为“翻转叶”。"
    )
    lines.append("")

    # ---------------------------------------------------------------- knn
    lines.append("## 6. kNN 参考切片覆盖")
    rows = []
    for era in ordered:
        knn = era.get("knn") or {}
        window = knn.get("metrics_scenario_window") or [
            knn.get("scenario_start"),
            knn.get("scenario_end"),
        ]
        overlap = knn.get("metrics_scenario_overlap")
        rows.append(
            [
                era["era"],
                str(knn.get("references", "n/a")),
                f"{knn.get('year_min', 'n/a')}–{knn.get('year_max', 'n/a')}",
                f"{window[0]}–{window[1]}",
                "是" if overlap else ("否" if overlap is False else "n/a"),
            ]
        )
    lines.append(_table(["时代", "参考条数", "参考年份", "kNN 剧本窗口", "窗口内有参考行"], rows))
    lines.append("")
    lines.append(
        "> era1 面板在 -431..-403 没有观测行，kNN 用最近世纪分箱 -500/-400；"
        "era4 取 1995–2005，覆盖剧本 1997–2006 的前段。"
    )
    lines.append("")

    # ---------------------------------------------------------------- calibration
    lines.append("## 7. post-hoc isotonic 校准（GroupKFold OOF 拟合）")
    rows = []
    for era in ordered:
        calibration = era.get("calibration") or {}
        war = calibration.get("war_risk") or {}
        rows.append(
            [
                era["era"],
                str(calibration.get("method", "n/a")),
                _fmt(war.get("brier_before")),
                _fmt(war.get("brier_after")),
                _fmt(war.get("ece_before")),
                _fmt(war.get("ece_after")),
                "是" if calibration.get("war_risk_calibrator_in_bundle") else "否",
            ]
        )
    lines.append(
        _table(
            ["时代", "方法", "Brier 前", "Brier 后", "ECE 前", "ECE 后", "bundle 含校准器"],
            rows,
        )
    )
    lines.append("")
    lines.append("**stacking 熔炼概率（外层 GroupKFold OOF 拟合）**")
    lines.append("")
    rows = []
    for era in ordered:
        calibration = era.get("calibration") or {}
        stacking = calibration.get("stacking") or {}
        status = stacking.get("status", "n/a")
        rows.append(
            [
                era["era"],
                status,
                str(stacking.get("n_train", "n/a")),
                str(stacking.get("n_test", "n/a")),
                _fmt(stacking.get("brier_before")),
                _fmt(stacking.get("brier_after")),
                _fmt(stacking.get("ece_before")),
                _fmt(stacking.get("ece_after")),
                "是" if calibration.get("stacking_calibrator_in_bundle") else "否",
                stacking.get("reason") or "",
            ]
        )
    lines.append(
        _table(
            [
                "时代",
                "状态",
                "OOF n",
                "测试 n",
                "Brier 前",
                "Brier 后",
                "ECE 前",
                "ECE 后",
                "bundle 含校准器",
                "备注",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "> war_risk 校准器用训练段 `GroupKFold(5)` 折外概率拟合。stacking 校准器用"
        "**外层 `GroupKFold(5)`**：每折 clone 已部署的 stacking Pipeline，在折内训练集上"
        "重新拟合（内部 `cv=list` 绑定完整训练集行号，子集上失效时按子集重建 GroupKFold），"
        "再预测折外概率，最后在全部 OOF 概率上拟合 isotonic。测试段只用于前后对照，"
        "不参与拟合。**校准只改变概率刻度，不改变排序，因此不提升 AUC。**"
    )
    lines.append("")

    # ---------------------------------------------------------------- scenario hindcast
    lines.append("## 8. 剧本窗口回测（hindcast，非样本外）")
    rows = []
    for era in ordered:
        scenario = era.get("scenario_evaluation") or {}
        window = scenario.get("window") or [None, None]
        rows.append(
            [
                era["era"],
                f"{window[0]}–{window[1]}",
                str(scenario.get("n", "n/a")),
                str(scenario.get("positives", "n/a")),
                _fmt(scenario.get("roc_auc")),
                _fmt(scenario.get("pr_auc")),
                _fmt(scenario.get("brier")),
                _fmt(scenario.get("ece")),
            ]
        )
    lines.append(
        _table(
            ["时代", "窗口", "n", "正例", "ROC-AUC", "PR-AUC", "Brier", "ECE"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "> `kind=hindcast`：剧本年份落在 shipped bundle 的训练/验证段，"
        "指标不是样本外泛化，只能说明模型在剧本窗口内的排序与校准表现。"
    )
    lines.append("")

    # ---------------------------------------------------------------- cutoff backtest
    lines.append("## 9. 截止点回测（rolling-origin cutoff baseline）")
    rows = []
    for era in ordered:
        cutoff = era.get("scenario_cutoff_backtest") or {}
        window = cutoff.get("window") or [None, None]
        cutoff_year = cutoff.get("cutoff_year")
        note = cutoff.get("reason") or (
            "世纪分箱近似" if cutoff.get("bin_approximation") else ""
        )
        rows.append(
            [
                era["era"],
                f"year < {cutoff_year}" if cutoff_year is not None else "n/a",
                f"{window[0]}–{window[1]}",
                str(cutoff.get("train_n", "n/a")),
                str(cutoff.get("n", "n/a")),
                str(cutoff.get("positives", "n/a")),
                _fmt(cutoff.get("roc_auc")),
                _fmt(cutoff.get("pr_auc")),
                _fmt(cutoff.get("brier")),
                _fmt(cutoff.get("ece_10bin")),
                note or "",
            ]
        )
    lines.append(
        _table(
            [
                "时代",
                "训练截止",
                "测试窗口",
                "训练 n",
                "测试 n",
                "正例",
                "ROC-AUC",
                "PR-AUC",
                "Brier",
                "ECE(10)",
                "备注",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "> 口径：每个时代只在 `year < 截止年` 的有标签样本上拟合 **固定** "
        "`SimpleImputer(median) → StandardScaler → LogisticRegression(C=0.3, "
        "max_iter=2000, class_weight='balanced', random_state=42)`，然后一次性在剧本窗口"
        "（`war_label` 非空）上评估；**不调参、不使用测试段**。"
        "这是同特征集上的 OOS 风格固定基线，**不是** shipped bundle 的表现。"
        "era1 面板为世纪分箱，-431..-403 无观测行，故训练截止取 -500、测试取 -500/-400 "
        "两个分箱，属显式近似。"
    )
    lines.append("")

    # ---------------------------------------------------------------- ood
    lines.append("## 10. 默认开局 OOD（对 bundle scaler 的 z 分数）")
    rows = []
    for era in ordered:
        ood = era.get("ood") or {}
        top = ood.get("top3") or []
        top_text = "；".join(
            f"{item.get('feature')}: {_fmt(item.get('z'), 2)}" for item in top
        ) or "n/a"
        rows.append(
            [
                era["era"],
                _fmt(ood.get("max_abs_z"), 2),
                top_text,
                str(ood.get("feature_count", "n/a")),
            ]
        )
    lines.append(_table(["时代", "max\\|z\\|", "Top-3 特征 (z)", "特征数"], rows))
    lines.append("")
    lines.append(
        "> 默认开局状态取 `era_config.initial_state` + 各 slider 的 `default` + `neighbors[].initial_relation/cinc`；"
        "特征向量由 `ModelGateway._feature_dict` 构造，z 使用 bundle 内已 fit 的 `StandardScaler`。"
    )
    lines.append("")

    # ---------------------------------------------------------------- findings
    lines.append("## 11. 主要发现")
    findings: list[str] = []
    for era in ordered:
        war = era.get("war_risk") or {}
        if war.get("roc_auc") is not None:
            text = (
                f"- **{era['era']} war_risk**：测试 n={war.get('n')}，AUC={_fmt(war.get('roc_auc'))}，"
                f"PR-AUC={_fmt(war.get('pr_auc'))}，准确率={_fmt(war.get('accuracy'))}，"
                f"多数类基线={_fmt(war.get('majority_baseline'))}，Brier={_fmt(war.get('brier'))}，"
                f"ECE={_fmt(war.get('ece_10bin'))}。"
            )
            if not war.get("beats_majority_baseline"):
                text += " **准确率低于多数类基线。**"
            findings.append(text)

    outcome = (eras.get("era1") or {}).get("war_outcome") or {}
    if outcome.get("roc_auc") is not None:
        findings.append(
            f"- **era1 war_outcome**：测试 n={outcome.get('n')}，AUC={_fmt(outcome.get('roc_auc'))}，"
            "低于 0.5 的随机水平；且 `war_win` 是「有外部战争且下一世纪疆域扩大」的战争结果代理，"
            "不是战争爆发/战役胜负。"
        )
    outcome2 = (eras.get("era2") or {}).get("war_outcome") or {}
    if outcome2.get("n") is not None:
        findings.append(
            f"- **era2 war_outcome**：测试 n={outcome2.get('n')}（镜像样本），AUC={_fmt(outcome2.get('roc_auc'))}；"
            "两条样本的 AUC 没有统计意义。"
        )

    for era in ordered:
        cart = era.get("cart") or {}
        if cart.get("flip_leaves") is not None:
            findings.append(
                f"- **{era['era']} CART**：{cart.get('leaves')} 个叶节点中 {cart.get('flip_leaves')} 个"
                f"（{_pct(cart.get('flip_leaf_share'))}）在还原 `class_weight='balanced'` 后类别翻转；"
                f"测试段 {cart.get('test_rows_flipped')}/{cart.get('test_rows_evaluated')} 行受影响。"
            )

    for era in ordered:
        knn = era.get("knn") or {}
        if knn.get("metrics_scenario_overlap") is False:
            findings.append(
                f"- **{era['era']} kNN**：参考切片 {knn.get('year_min')}–{knn.get('year_max')}，"
                f"剧本窗口内没有参考行。"
            )
        else:
            findings.append(
                f"- **{era['era']} kNN**：参考切片 {knn.get('year_min')}–{knn.get('year_max')}，"
                f"窗口 {knn.get('metrics_scenario_window')} 内已包含参考行。"
            )

    for era in ordered:
        calibration = era.get("calibration") or {}
        war = calibration.get("war_risk") or {}
        if war.get("brier_after") is not None:
            findings.append(
                f"- **{era['era']} isotonic 校准**：测试 Brier {_fmt(war.get('brier_before'))} → "
                f"{_fmt(war.get('brier_after'))}，ECE {_fmt(war.get('ece_before'))} → "
                f"{_fmt(war.get('ece_after'))}；校准器 fit 于训练段 OOF。"
            )

    for era in ordered:
        calibration = era.get("calibration") or {}
        stacking = calibration.get("stacking") or {}
        if stacking.get("status") == "isotonic":
            findings.append(
                f"- **{era['era']} stacking isotonic 校准**：测试 Brier "
                f"{_fmt(stacking.get('brier_before'))} → {_fmt(stacking.get('brier_after'))}，"
                f"ECE {_fmt(stacking.get('ece_before'))} → {_fmt(stacking.get('ece_after'))}；"
                "校准器 fit 于外层 GroupKFold(5) OOF，测试段不参与拟合。"
            )
        else:
            findings.append(
                f"- **{era['era']} stacking 校准**：n/a（{stacking.get('reason', '未知原因')}），"
                f"仅报告原始测试 Brier={_fmt(stacking.get('brier_before'))}、"
                f"ECE={_fmt(stacking.get('ece_before'))}。"
            )

    for era in ordered:
        scenario = era.get("scenario_evaluation") or {}
        window = scenario.get("window") or [None, None]
        if scenario.get("n"):
            findings.append(
                f"- **{era['era']} 剧本窗口 hindcast**：{window[0]}–{window[1]}，"
                f"n={scenario.get('n')}，AUC={_fmt(scenario.get('roc_auc'))}，"
                f"PR-AUC={_fmt(scenario.get('pr_auc'))}，Brier={_fmt(scenario.get('brier'))}；"
                "该窗口落在训练/验证段，不是样本外。"
            )

    for era in ordered:
        cutoff = era.get("scenario_cutoff_backtest") or {}
        window = cutoff.get("window") or [None, None]
        if cutoff.get("status") == "ok":
            extra = "（era1 为 -500/-400 世纪分箱近似）" if cutoff.get("bin_approximation") else ""
            findings.append(
                f"- **{era['era']} 截止点回测**：训练 year<{cutoff.get('cutoff_year')}，"
                f"测试 {window[0]}–{window[1]}（n={cutoff.get('n')}，正例={cutoff.get('positives')}），"
                f"AUC={_fmt(cutoff.get('roc_auc'))}，PR-AUC={_fmt(cutoff.get('pr_auc'))}，"
                f"Brier={_fmt(cutoff.get('brier'))}，ECE={_fmt(cutoff.get('ece_10bin'))}{extra}；"
                "这是固定逻辑回归基线的 OOS 风格结果，不是 shipped bundle。"
            )
        else:
            findings.append(
                f"- **{era['era']} 截止点回测**：n/a（{cutoff.get('reason', '未知原因')}）。"
            )

    for era in ordered:
        macro = era.get("macro_regressor") or {}
        negative = [metric for metric in METRIC_KEYS if (macro.get(metric) or {}).get("negative")]
        if negative:
            values = "、".join(
                f"{metric} {_fmt((macro.get(metric) or {}).get('test_r2'))}" for metric in negative
            )
            findings.append(f"- **{era['era']} macro**：R²<0 的指标为 {values}。")

    lines.extend(findings)
    lines.append("")

    # ---------------------------------------------------------------- honest
    lines.append("## 12. 答辩可用的诚实表述")
    lines.append("")
    lines.append(
        "1. “`war_risk` 是**危机/崩溃风险**的弱到中等判别器；四时代测试 AUC 分别为 "
        + "、".join(
            f"{era['era']} {_fmt((era.get('war_risk') or {}).get('roc_auc'))}"
            for era in ordered
        )
        + "。我们没有把它包装成高精度战争预测器。”"
    )
    lines.append(
        "2. “四时代测试集多数类基线准确率为 "
        + "、".join(
            f"{era['era']} {_fmt((era.get('war_risk') or {}).get('majority_baseline'))}"
            for era in ordered
        )
        + "；在 era2/era3/era4 上 0.5 阈值的准确率低于该基线。"
        "后续已在训练段 OOF 概率上拟合 isotonic 校准器，测试段 Brier/ECE 均下降，"
        "但 0.5 仍不是玩法阈值——运行时用 0.68/0.62 经校准器映射。”"
    )
    lines.append(
        "3. “只有 era3 的 `war_outcome` 使用 COW/MID 真实战争胜负标签；"
        "era1/era2 的 `war_win` 是「有外部战争且下一世纪疆域扩大」的战争结果代理，"
        "era4 的 `war_win` 是宏观健康度代理，因此界面上不应把后三者的输出解读为‘战争胜率’。”"
    )
    lines.append(
        "4. “era1 的 `war_outcome` 测试 AUC 为 "
        f"{_fmt((eras.get('era1', {}).get('war_outcome') or {}).get('roc_auc'))}，低于随机；"
        "era2 只有 2 条测试镜像样本。这两个结果都不能作为模型有效的证据。”"
    )
    lines.append(
        "5. “CART 判词展示的是加权叶节点 argmax；"
        "在还原 `class_weight='balanced'` 的原始样本比例后，多个叶节点的类别会翻转，"
        "因此它更适合作为‘规则解释’而非‘概率校准输出’。”"
    )
    lines.append(
        "6. “`macro_regressor` 的部分指标测试 R² 为负，"
        "说明该回归器在这些指标上不如直接预测训练均值；我们保留它是为了展示可解释的基线，"
        "而不是宣称它可以精确推演下一回合。”"
    )
    lines.append(
        "7. “kNN 面板是历史切片检索；四时代参考切片已保证剧本窗口内有参考行"
        "（era1 用 -500/-400 世纪分箱，era4 用 1995–2005），"
        "但检索结果仍只是最近邻示例，不构成因果证据。”"
    )
    cutoff_text = "、".join(
        f"{era['era']} {_fmt((era.get('scenario_cutoff_backtest') or {}).get('roc_auc'))}"
        for era in ordered
    )
    lines.append(
        "8. “为量化样本外表现，我们另做了固定逻辑回归的截止点回测：训练只使用剧本开始前的数据，"
        f"测试段一次性评估。四时代 ROC-AUC 分别为 {cutoff_text}。"
        "这是同特征集上的 OOS 风格固定基线，不是 shipped bundle 的表现；"
        "era1 因世纪分箱只能用 -500/-400 近似，且 era1/era3 的正例偏少，结论应谨慎。”"
    )
    lines.append("")

    # ---------------------------------------------------------------- retrain
    lines.append("## 13. 需要重训才能修")
    lines.append("")
    lines.append(
        "1. **era1 / era2 war_outcome**：era1 测试 AUC "
        f"{_fmt((eras.get('era1', {}).get('war_outcome') or {}).get('roc_auc'))}（低于 0.5），"
        f"era2 测试 n={ (eras.get('era2', {}).get('war_outcome') or {}).get('n') }。"
        "需要引入真实战争胜负标签（COW/MID）重训，或移除该模型的胜率输出。"
    )
    lines.append(
        "2. **era1 基模型覆盖**：kNN 参考切片已补到 "
        f"{(eras.get('era1', {}).get('knn') or {}).get('year_min')}–{(eras.get('era1', {}).get('knn') or {}).get('year_max')}"
        "（含 -500/-400 世纪分箱），但 era1 war_risk 训练段仍止于 -1100；"
        "要让模型真正见过剧本附近的世纪，需要重训并显式把 -500 前后样本纳入训练段。"
    )
    lines.append(
        "3. **校准与阈值**：isotonic 校准器（`war_risk_calibrator`、`stacking_calibrator`）"
        "只后处理现有概率，分别用训练段 GroupKFold OOF 与外层 GroupKFold OOF 拟合，"
        "测试段只做诊断；校准不提升 AUC，也不能替代基模型重训。"
        "运行时 0.68/0.62 被映射到校准空间后，玩法平衡仍需单独回归验证。"
    )
    lines.append(
        "4. **MID 同源相关（残余）**：era3 的 `relation_avg/relation_min` 由 `mid_hostility` 构造，"
        "`war_onset_next` 又来自同一张 MID 开战记录；且剧本 1905–1918 完全落在训练段 1870–1918 内。"
        "已修复的是未来信息泄漏：`mid_hostility` 由“争端最终 hostlev 铺满全部年份”改为 0/1 "
        "“争端正进行”指示，缺失值改为同国前向填充（不再线性插值），危机/LDA 标签不再读取最终敌对烈度，"
        "并按因果面板重训 era3。剩余风险是 MID 与目标同源、以及剧本窗口仍为样本内 hindcast，"
        "要彻底消除需外样本评估或改用滞后 MID 特征。"
    )
    lines.append(
        "5. **macro_regressor**：负 R² 指标需要重新设计目标/特征或更换模型族；"
        "monotonic/线性外推不能靠调阈值修复。"
    )
    lines.append(
        "6. **CART 展示口径**：若要让判词与原始多数类一致，需要在训练时去掉 `class_weight='balanced'` "
        "或改为在叶节点显式保存原始类别比例，然后重训 CART。"
    )
    lines.append("")

    # ---------------------------------------------------------------- n/a
    lines.append("## 14. n/a 字段与原因")
    na_rows = []
    for era in ordered:
        for item in era.get("na") or []:
            na_rows.append([era["era"], item.get("field", "n/a"), item.get("reason", "n/a")])
    if na_rows:
        lines.append(_table(["时代", "字段", "原因"], na_rows))
    else:
        lines.append("无：所有要求的指标均已成功计算。")
    lines.append("")

    # ---------------------------------------------------------------- appendix
    lines.append("## 15. 与 metrics.json 的一致性")
    lines.append(
        "`war_risk`、`war_outcome`、`macro_regressor` 的测试段数值均与 "
        "`models/eraN/metrics.json` 中的训练记录逐项比对；差异阈值 5e-4。"
    )
    lines.append("")
    rows = []
    for era in ordered:
        war = era.get("war_risk") or {}
        outcome = era.get("war_outcome") or {}
        macro = era.get("macro_regressor") or {}
        macro_ok = all(
            (macro.get(metric) or {}).get("matches_metrics_json") is not False
            for metric in METRIC_KEYS
        )
        rows.append(
            [
                era["era"],
                "是" if war.get("matches_metrics_json") else "否",
                "是" if outcome.get("matches_metrics_json") else "否",
                "是" if macro_ok else "否",
            ]
        )
    lines.append(_table(["时代", "war_risk", "war_outcome", "macro"], rows))
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> int:
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    eras: dict[str, Any] = {}
    for era_index in sorted(ERA_SPECS):
        try:
            eras[f"era{era_index}"] = audit_era(era_index)
        except Exception as exc:  # 单时代失败不阻断其他时代
            eras[f"era{era_index}"] = {
                "era": f"era{era_index}",
                "era_id": ERA_SPECS[era_index]["era_id"],
                "status": "n/a",
                "na": [{"field": "audit", "reason": f"审计异常：{exc}"}],
            }

    cards = {
        "schema_version": 1,
        "description": "Chronicle-ML-Sim 只读模型审计；不重训、不联网。",
        "command": ".venv/Scripts/python.exe ml_pipeline/audit_models.py",
        "eras": eras,
    }
    cards_path = reports_dir / "model_cards.json"
    cards_path.write_text(
        json.dumps(cards, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    markdown_path = reports_dir / "MODEL_AUDIT.md"
    markdown_path.write_text(build_markdown(cards), encoding="utf-8")

    print("模型审计完成（未重训、未联网）")
    for name, era in eras.items():
        war = era.get("war_risk") or {}
        outcome = era.get("war_outcome") or {}
        cart = era.get("cart") or {}
        knn = era.get("knn") or {}
        ood = era.get("ood") or {}
        print(
            f"  {name}: war_risk AUC={_fmt(war.get('roc_auc'))} "
            f"acc={_fmt(war.get('accuracy'))} base={_fmt(war.get('majority_baseline'))} "
            f"ECE={_fmt(war.get('ece_10bin'))}"
        )
        print(
            f"         war_outcome n={outcome.get('n')} AUC={_fmt(outcome.get('roc_auc'))} "
            f"CART flips={cart.get('flip_leaves')}/{cart.get('leaves')} "
            f"kNN overlap={knn.get('overlaps_scenario')} max|z|={_fmt(ood.get('max_abs_z'), 2)}"
        )
        calibration = (era.get("calibration") or {}).get("war_risk") or {}
        scenario = era.get("scenario_evaluation") or {}
        cutoff = era.get("scenario_cutoff_backtest") or {}
        print(
            f"         calibrated Brier={_fmt(calibration.get('brier_after'))} "
            f"ECE={_fmt(calibration.get('ece_after'))} "
            f"scenario n={scenario.get('n')} AUC={_fmt(scenario.get('roc_auc'))}"
        )
        print(
            f"         cutoff n={cutoff.get('n')} pos={cutoff.get('positives')} "
            f"AUC={_fmt(cutoff.get('roc_auc'))} Brier={_fmt(cutoff.get('brier'))} "
            f"ECE={_fmt(cutoff.get('ece_10bin'))}"
            + ("" if cutoff.get("status") == "ok" else f" ({cutoff.get('reason')})")
        )
    print(f"输出：{cards_path}")
    print(f"输出：{markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
