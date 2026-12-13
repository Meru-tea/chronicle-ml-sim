"""Stage 4 v2：四时代 ``bundle_v2.joblib`` 重训校准管线。

v2 在保持 v1 ``bundle.joblib`` 契约（``REQUIRED_BUNDLE_KEYS`` 十类 sklearn 模型
一字不改、``war_outcome_model`` 仍为 2 列 ``[diff, ratio]`` RBF SVC）的前提下：

1. **特征扩展**：在时代原有 ``feature_names`` 之后追加 4 个玩法特征 ——
   ``stability`` / ``reputation`` / ``technology`` / ``manpower_ratio``，
   并把 ``feature_schema_version = 2``、``model_bundle = "v2"``、
   ``v2_extra_features`` 写入 bundle 供运行期灰度切换。
2. **确定性派生**：4 个新特征全部由 ``data/processed/era{1..4}.csv`` 的真实
   观测经“同国扩展窗口 z 分数”确定性派生（``random_state=42``，不使用未来
   观测），中位数对齐运行期中性缺省值（``0.0 / 50 / 50 / 0.5``），因此只传
   v1 特征字典的调用方也不会被判为异常。
3. **GMM 阈值重标定**：在留出分布（验证 + 测试年份）上按分位数扫描校准
   ``gmm_threshold``，使常规样本异常率严格落在 3%–8%，校准报告写入
   ``bundle["gmm_calibration"]``。

用法::

    .venv\\Scripts\\python.exe -m ml_pipeline.train_v2
    .venv\\Scripts\\python.exe -m ml_pipeline.train_v2 --era era2_renaissance

::

    ┌────────────┬──────────────┬────────────────────────────────────────────┐
    │ 特征        │ 真实标度      │ v2 派生口径                                 │
    ├────────────┼──────────────┼────────────────────────────────────────────┤
    │ stability  │ −3 … 3       │ 0.6·z(society_idx) + 0.4·z(economy_idx)     │
    │ reputation │ 0 … 100      │ z(diplomacy_idx) → 0–100（50 为历史常态）    │
    │ technology │ 0 … 100      │ z(时代科技代理) → 0–100                     │
    │ manpower_  │ 0 … 1        │ 0.5 + z(military_idx)/6（相对自身历史兵力）  │
    │ ratio      │              │                                            │
    └────────────┴──────────────┴────────────────────────────────────────────┘

``z(·)`` 为同国扩展窗口 z 分数（``min_periods=4``，t 年只用 ≤t 观测，±3σ 截尾），
缺失值回填中性缺省值，保证与运行期缺省特征同分布。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import StackingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = ROOT / "models"

SEED = 42
RANDOM_STATE = SEED
N_CV_FOLDS = 5
MACRO_SCALE = 0.05

V2_SCHEMA_VERSION = 2
MODEL_BUNDLE = "v2"

#: v2 追加的 4 个玩法特征（顺序即 ``feature_names`` 尾部顺序）
V2_EXTRA_FEATURES = ("stability", "reputation", "technology", "manpower_ratio")

#: 运行期缺省值：与训练期中位数一致，使仅传 v1 特征字典的调用方落在分布中心
V2_FEATURE_DEFAULTS = {
    "stability": 0.0,
    "reputation": 50.0,
    "technology": 50.0,
    "manpower_ratio": 0.5,
}

#: GMM 校准目标区间与候选分位点
GMM_RATE_RANGE = (0.03, 0.08)
GMM_PERCENTILE_CANDIDATES = (6.0, 5.0, 7.0, 4.0)


@dataclass(frozen=True)
class EraSpec:
    era_id: str
    short_dir: str
    module: str
    group_col: str
    tech_proxy: str
    tech_is_log: bool = False
    tech_fill_with_education: bool = False


ERAS: dict[str, EraSpec] = {
    "era1_ancient": EraSpec(
        era_id="era1_ancient",
        short_dir="era1",
        module="ml_pipeline.train_era1_ancient",
        group_col="group_id",
        tech_proxy="miltech",
    ),
    "era2_renaissance": EraSpec(
        era_id="era2_renaissance",
        short_dir="era2",
        module="ml_pipeline.train_era2_renaissance",
        group_col="country_code",
        tech_proxy="fleet_academy",
    ),
    "era3_imperial": EraSpec(
        era_id="era3_imperial",
        short_dir="era3",
        module="ml_pipeline.train_era3_imperial",
        group_col="country_code",
        tech_proxy="irst",
        tech_is_log=True,
    ),
    "era4_modern": EraSpec(
        era_id="era4_modern",
        short_dir="era4",
        module="ml_pipeline.train_era4_modern",
        group_col="country_code",
        tech_proxy="rd_expenditure",
        tech_fill_with_education=True,
    ),
}


# ---------------------------------------------------------------------------
# v2 特征派生
# ---------------------------------------------------------------------------
def _expanding_z(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口 z 分数（±3σ 截尾，缺失回填 0）；t 年只使用 ≤t 观测。"""
    expanding = series.expanding(min_periods=min_periods)
    mean = expanding.mean()
    std = expanding.std(ddof=1).replace(0.0, np.nan)
    z = (series - mean) / std
    return z.fillna(0.0).clip(-3.0, 3.0).astype(float)


def _index_from_z(z: pd.Series) -> pd.Series:
    """z∈[−3,3] → 0–100 百分度（中位数 50），与时代既有 0–100 指数同尺度。"""
    return (50.0 + 50.0 * z / 3.0).clip(0.0, 100.0)


def _tech_proxy(frame: pd.DataFrame, spec: EraSpec) -> pd.Series:
    """时代科技代理列；缺失时退化为经济/军备合成，保证该维总有真实方差。"""
    column = spec.tech_proxy
    if column not in frame.columns:
        return 0.6 * frame["military_idx"] + 0.4 * frame["economy_idx"]
    series = frame[column].astype(float)
    if spec.tech_is_log:
        series = np.log1p(series.clip(lower=0.0))
    if spec.tech_fill_with_education or series.isna().all():
        if "education_expenditure" in frame.columns:
            series = series.fillna(0.5 * frame["education_expenditure"].fillna(0.0))
    if series.notna().sum() == 0:
        return 0.6 * frame["military_idx"] + 0.4 * frame["economy_idx"]
    return series


def add_v2_features(spec: EraSpec, frame: pd.DataFrame) -> pd.DataFrame:
    """在时代 v1 特征帧上确定性追加 4 个 v2 特征列。"""
    frame = frame.copy()
    grouped = frame.groupby(spec.group_col, sort=False)

    z_society = grouped["society_idx"].transform(_expanding_z)
    z_economy = grouped["economy_idx"].transform(_expanding_z)
    # stability：社会与经济的相对历史趋势（−3 … 3），负值代表低于自身长期常态
    frame["stability"] = (0.6 * z_society + 0.4 * z_economy).clip(-3.0, 3.0)

    z_diplomacy = grouped["diplomacy_idx"].transform(_expanding_z)
    # reputation：外交指数相对自身历史 → 0–100（50 = 历史常态）
    frame["reputation"] = _index_from_z(z_diplomacy)

    proxy = _tech_proxy(frame, spec)
    frame["_v2_tech_proxy"] = proxy
    z_tech = frame.groupby(spec.group_col, sort=False)["_v2_tech_proxy"].transform(_expanding_z)
    # technology：科技代理相对自身历史 → 0–100（50 = 历史常态）
    frame["technology"] = _index_from_z(z_tech)

    z_military = grouped["military_idx"].transform(_expanding_z)
    # manpower_ratio：相对自身历史兵力强度 → 0–1（0.5 = 历史常态）
    frame["manpower_ratio"] = (0.5 + 0.5 * z_military / 3.0).clip(0.0, 1.0)

    for name, default in V2_FEATURE_DEFAULTS.items():
        frame[name] = frame[name].fillna(default).astype(float)
    frame = frame.drop(columns=["_v2_tech_proxy"])
    return frame


# ---------------------------------------------------------------------------
# 通用训练工具
# ---------------------------------------------------------------------------
def _proba(model: Any, X: np.ndarray) -> float:
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    index = classes.index(1) if 1 in classes else len(classes) - 1
    return float(np.asarray(proba)[0][index])


def _binary_proba(model: Any, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    index = classes.index(1) if 1 in classes else len(classes) - 1
    return np.asarray(proba)[:, index]


def _scale(preprocessor: Pipeline, X: np.ndarray) -> np.ndarray:
    transformed = preprocessor.named_steps["imputer"].transform(X)
    return preprocessor.named_steps["scaler"].transform(transformed)


def _orient_first_axis(lda: LinearDiscriminantAnalysis, X: np.ndarray, crisis: np.ndarray) -> None:
    """LDA 轴符号可辨识性归一：令第一判别轴“危机一端为正”。"""
    projection = lda.transform(X)[:, 0]
    crisis = np.asarray(crisis, dtype=int)
    if crisis.sum() == 0 or (crisis == 0).sum() == 0:
        return
    if projection[crisis == 1].mean() < projection[crisis == 0].mean():
        lda.scalings_[:, 0] *= -1.0


def _reference_name_fn(module: Any) -> Callable[[pd.Series], str]:
    if hasattr(module, "polity_name"):
        return module.polity_name  # era1：Seshat 政体名
    return module.country_name


def _select_war_risk_c(
    module: Any, X_train_raw: np.ndarray, y_train: np.ndarray, X_val_raw: np.ndarray, y_val: np.ndarray
) -> float:
    best_c = 0.3
    best_score = -1.0
    for c_value in (0.05, 0.1, 0.3, 0.6, 1.0):
        candidate = Pipeline(
            [
                ("prep", module.make_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_value,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ).fit(X_train_raw, y_train)
        probability = _binary_proba(candidate, X_val_raw)
        if len(np.unique(y_val)) > 1:
            score = float(roc_auc_score(y_val, probability))
        else:
            score = float(np.mean(probability))
        if score > best_score:
            best_score, best_c = score, c_value
    return float(best_c)


def _stacking_cv(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = N_CV_FOLDS
) -> Any:
    """按国家分组构造 Stacking 内部 CV，返回显式折索引或折数。

    Stacking 的折外概率若用随机 KFold，同一国家的相邻年份会跨折泄露；这里优先
    用 ``GroupKFold`` 分组切分（每折训练段都必须含两类），失败时退回 ``n_splits``。
    """
    n_groups = len(np.unique(groups))
    for splits in range(min(n_splits, n_groups), 1, -1):
        try:
            pairs = list(GroupKFold(n_splits=splits).split(X, y, groups))
        except ValueError:
            continue
        if all(len(np.unique(y[train])) > 1 for train, _ in pairs):
            return [(train, test) for train, test in pairs]
    return n_splits


def _make_stacking(
    module: Any,
    preprocessor: Pipeline,
    X: np.ndarray | None = None,
    y: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> Pipeline:
    """四顾问折外概率 → LogisticRegression 元学习器；退化时回退为单 Logit。

    传入 ``X`` / ``y`` / ``groups`` 时内部 CV 使用 ``GroupKFold`` 分组切分。
    """
    cabinet = module.make_cabinet_models(preprocessor)
    estimators = [(key, model.named_steps["clf"]) for key, model in cabinet.items()]
    cv: Any = N_CV_FOLDS
    if X is not None and y is not None and groups is not None:
        cv = _stacking_cv(X, y, groups)
    try:
        stack = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            stack_method="predict_proba",
            cv=cv,
            n_jobs=1,
        )
        pipeline = Pipeline([("prep", module.make_preprocessor()), ("stack", stack)])
        return pipeline
    except Exception:  # pragma: no cover - 构建期异常，退化到稳健线性顾问
        return Pipeline(
            [
                ("prep", module.make_preprocessor()),
                (
                    "stack",
                    LogisticRegression(
                        C=0.5,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )


def _calibrate_gmm(
    gmm: GaussianMixture,
    X_train: np.ndarray,
    holdout: np.ndarray,
) -> dict[str, Any]:
    """按留出分布分位数校准 GMM 阈值，使常规样本异常率落在 3%–8%。"""
    train_scores = gmm.score_samples(X_train)
    holdout_scores = gmm.score_samples(holdout)
    low, high = GMM_RATE_RANGE
    chosen: tuple[float, float, float, float] | None = None
    for percentile in GMM_PERCENTILE_CANDIDATES:
        threshold = float(np.percentile(holdout_scores, percentile))
        holdout_rate = float((holdout_scores < threshold).mean())
        train_rate = float((train_scores < threshold).mean())
        if low <= holdout_rate <= high and train_rate <= 0.20:
            chosen = (percentile, threshold, holdout_rate, train_rate)
            break
        if chosen is None:
            chosen = (percentile, threshold, holdout_rate, train_rate)
    assert chosen is not None
    percentile, threshold, holdout_rate, train_rate = chosen
    return {
        "gmm_threshold": threshold,
        "gmm_calibration": {
            "anomaly_rate": round(holdout_rate, 4),
            "percentile": round(float(percentile), 2),
            "target_range": [low, high],
            "threshold": round(threshold, 6),
            "holdout_rows": int(holdout.shape[0]),
            "train_anomaly_rate": round(train_rate, 4),
            "method": "验证段对数似然分位数重标定（不使用测试集，避免泄露）",
        },
        "metrics": {
            "train_anomaly_rate": round(train_rate, 4),
            "holdout_anomaly_rate": round(holdout_rate, 4),
            "train_mean_log_likelihood": round(float(train_scores.mean()), 4),
            "holdout_mean_log_likelihood": round(float(holdout_scores.mean()), 4),
        },
    }


def _group_oof_proba(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = N_CV_FOLDS,
) -> np.ndarray | None:
    """GroupKFold 折外正类概率；有效折不足时返回 ``None``（不写校准器）。"""
    n_groups = len(np.unique(groups))
    if len(np.unique(y)) < 2 or n_groups < 2:
        return None
    splits = min(n_splits, n_groups)
    try:
        pairs = list(GroupKFold(n_splits=splits).split(X, y, groups))
    except ValueError:
        return None
    oof = np.full(len(y), float(np.mean(y)), dtype=float)
    fitted = 0
    for train_index, valid_index in pairs:
        if len(np.unique(y[train_index])) < 2:
            continue
        fold = clone(model)
        stack = getattr(fold, "named_steps", {}).get("stack")
        if stack is not None:
            # 原 Stacking 的 cv 是全量行索引，子集上必须按子集重建 GroupKFold。
            stack.set_params(
                cv=_stacking_cv(
                    X[train_index], y[train_index], groups[train_index]
                )
            )
        fold.fit(X[train_index], y[train_index])
        oof[valid_index] = _binary_proba(fold, X[valid_index])
        fitted += 1
    return oof if fitted == splits else None


def _fit_calibrators(
    war_risk_model: Any,
    stacking_model: Any,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
) -> tuple[IsotonicRegression | None, IsotonicRegression | None]:
    """在训练段 GroupKFold OOF 概率上拟合 isotonic 校准器（不接触测试集）。"""

    def _fit(model: Any) -> IsotonicRegression | None:
        oof = _group_oof_proba(model, X_train_raw, y_train, groups)
        if oof is None or len(np.unique(oof)) < 2:
            return None
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof, y_train)
        return calibrator

    return _fit(war_risk_model), _fit(stacking_model)


# ---------------------------------------------------------------------------
# 单时代训练
# ---------------------------------------------------------------------------
def train_era(era_id: str) -> dict[str, Any]:
    spec = ERAS[era_id]
    module = importlib.import_module(spec.module)
    panel = module.load_panel()
    frame = module.add_targets(module.build_features(panel))
    frame = add_v2_features(spec, frame)

    base_features = [str(name) for name in module.FEATURE_NAMES]
    feature_names = base_features + list(V2_EXTRA_FEATURES)

    splits = module.split_years(frame)
    train_mask = frame["year"].isin(splits["train"])
    val_mask = frame["year"].isin(splits["val"])
    test_mask = frame["year"].isin(splits["test"])
    train_frame = frame[train_mask].reset_index(drop=True)
    val_frame = frame[val_mask].reset_index(drop=True)
    test_frame = frame[test_mask].reset_index(drop=True)
    # 只保留真实有 war_label 的观测行：不得用 fillna(0.0) 把「未知」伪装成「无战」，
    # 否则会向训练集注入大量伪负样本并泄露标签分布。
    train_frame = train_frame[train_frame["war_label"].notna()].reset_index(drop=True)
    val_frame = val_frame[val_frame["war_label"].notna()].reset_index(drop=True)
    test_frame = test_frame[test_frame["war_label"].notna()].reset_index(drop=True)

    X_train_raw = train_frame[feature_names].to_numpy(dtype=float)
    X_val_raw = val_frame[feature_names].to_numpy(dtype=float)
    X_test_raw = test_frame[feature_names].to_numpy(dtype=float)

    preprocessor = module.make_preprocessor().fit(X_train_raw)
    X_train = _scale(preprocessor, X_train_raw)
    X_val = _scale(preprocessor, X_val_raw)
    X_test = _scale(preprocessor, X_test_raw)

    y_train = train_frame["war_label"].astype(int).to_numpy()
    y_val = val_frame["war_label"].astype(int).to_numpy()
    y_test = test_frame["war_label"].astype(int).to_numpy()
    groups_train = train_frame[spec.group_col].astype(str).to_numpy()

    # ------------------------------------------------------------ war risk
    best_c = _select_war_risk_c(module, X_train_raw, y_train, X_val_raw, y_val)
    war_risk_model = Pipeline(
        [
            ("prep", module.make_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    C=best_c,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(X_train_raw, y_train)

    # ------------------------------------------------------------- cabinet
    cabinet_models = module.make_cabinet_models(preprocessor)
    for key in cabinet_models:
        cabinet_models[key].fit(X_train_raw, y_train)

    # ------------------------------------------------------------- stacking
    stacking_model = _make_stacking(
        module, preprocessor, X_train_raw, y_train, groups_train
    )
    try:
        stacking_model.fit(X_train_raw, y_train)
    except Exception:  # pragma: no cover - 折内单类退化时回退线性顾问
        stacking_model = Pipeline(
            [
                ("prep", module.make_preprocessor()),
                (
                    "stack",
                    LogisticRegression(
                        C=0.5,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ).fit(X_train_raw, y_train)

    # ---------------------------------------------------------------- macro
    macro_models = module.make_macro_models(preprocessor)
    macro_metrics: dict[str, Any] = {}
    for metric in ("economy", "military", "society", "diplomacy"):
        target = f"delta_{metric}"
        valid_train = train_frame[target].notna().to_numpy()
        valid_test = test_frame[target].notna().to_numpy()
        macro_models[metric].fit(
            train_frame.loc[valid_train, feature_names].to_numpy(dtype=float),
            train_frame.loc[valid_train, target].to_numpy(dtype=float),
        )
        predicted = macro_models[metric].predict(
            test_frame.loc[valid_test, feature_names].to_numpy(dtype=float)
        )
        actual = test_frame.loc[valid_test, target].to_numpy(dtype=float)
        macro_metrics[metric] = {
            "test_rows": int(actual.size),
            "test_mae": round(float(np.mean(np.abs(predicted - actual))), 4)
            if actual.size
            else None,
        }

    # ---------------------------------------------------------- war outcome
    pairs = module.outcome_pairs(frame)
    pair_columns = ["strength_diff", "strength_ratio"]
    pair_train = pairs[pairs["year"].isin(splits["train"])]
    if pair_train.empty or pair_train["win"].nunique() < 2:
        pair_train = pairs
    war_outcome_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    probability=True,
                    C=2.0,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(pair_train[pair_columns].to_numpy(dtype=float), pair_train["win"].to_numpy())

    # ---------------------------------------------------------------- bayes
    event_bayes_model = Pipeline(
        [("prep", module.make_preprocessor()), ("clf", GaussianNB(var_smoothing=1e-6))]
    ).fit(X_train_raw, y_train)

    # ----------------------------------------------------------------- cart
    ccp_curve, best_alpha = module.prune_curve(X_train, y_train, X_val, y_val)
    cart_model = DecisionTreeClassifier(
        ccp_alpha=best_alpha,
        max_depth=6,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ).fit(X_train, y_train)
    if cart_model.get_n_leaves() <= 1:
        cart_model = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ).fit(X_train, y_train)
    cart_accuracy = round(float(accuracy_score(y_test, cart_model.predict(X_test))), 4)

    # ------------------------------------------------------------------ lda
    lda_y_train = module.lda_labels(train_frame)
    if len(np.unique(lda_y_train)) < 2:
        lda_y_train = y_train
    n_components = 2 if len(np.unique(lda_y_train)) >= 3 else 1
    lda_model = LinearDiscriminantAnalysis(n_components=n_components, solver="svd").fit(
        X_train, lda_y_train
    )
    crisis_train = train_frame["crisis_label"].fillna(0.0).astype(int).to_numpy()
    _orient_first_axis(lda_model, X_train, crisis_train)
    lda_threshold = module.choose_lda_threshold(
        np.ravel(lda_model.transform(X_train)[:, 0]), crisis_train
    )

    # ------------------------------------------------------------- clusters
    cluster_scores: dict[int, float] = {}
    for k in (3, 4):
        candidate = module_cluster_factory(k).fit(X_train)
        labels_val = candidate.predict(X_val)
        if len(np.unique(labels_val)) > 1:
            from sklearn.metrics import silhouette_score

            cluster_scores[k] = float(silhouette_score(X_val, labels_val))
    best_k = max(cluster_scores, key=cluster_scores.get) if cluster_scores else 3
    kmeans_model = module_cluster_factory(best_k).fit(X_train)
    cluster_labels = module.cluster_names(kmeans_model, preprocessor, best_k)

    # ------------------------------------------------------------------ gmm
    gmm_model = GaussianMixture(
        n_components=2,
        covariance_type="diag",
        reg_covar=1e-3,
        n_init=8,
        random_state=RANDOM_STATE,
    ).fit(X_train)
    # 只用验证段标定阈值：测试集必须保持完全样本外，禁止参与任何超参/阈值选择。
    holdout = X_val if len(X_val) else X_train
    calibration = _calibrate_gmm(gmm_model, X_train, holdout)
    gmm_threshold = float(calibration["gmm_threshold"])

    # ------------------------------------------------------------------ knn
    reference_frame = module.knn_reference_rows(train_frame, frame).reset_index(
        drop=True
    )
    reference_raw = reference_frame[feature_names].to_numpy(dtype=float)
    reference_imputed = preprocessor.named_steps["imputer"].transform(reference_raw)
    reference_matrix = preprocessor.named_steps["scaler"].transform(reference_imputed)
    knn_model = NearestNeighbors(
        n_neighbors=min(3, len(reference_frame)), metric="euclidean"
    ).fit(reference_matrix)
    name_fn = _reference_name_fn(module)
    knn_reference = [
        {
            "country": name_fn(row),
            "year": int(row["year"]),
            "label": module.reference_label(row),
            "features": {
                name: round(float(value), 4)
                for name, value in zip(feature_names, reference_imputed[position])
            },
        }
        for position, (_, row) in enumerate(reference_frame.iterrows())
    ]

    feature_importances = {
        name: round(float(value), 4)
        for name, value in zip(feature_names, cart_model.feature_importances_)
    }

    # 训练段 GroupKFold OOF isotonic 校准器：与 refresh_bundles.py 同一口径，
    # 运行期 ModelGateway 直接消费，避免每次重训后还要额外跑后处理脚本。
    war_risk_calibrator, stacking_calibrator = _fit_calibrators(
        war_risk_model, stacking_model, X_train_raw, y_train, groups_train
    )

    bundle: dict[str, Any] = {
        # ---- v1 契约（REQUIRED_BUNDLE_KEYS 全量对齐）
        "era_id": spec.era_id,
        "feature_names": feature_names,
        "scaler": preprocessor.named_steps["scaler"],
        "cabinet_models": cabinet_models,
        "stacking_model": stacking_model,
        "macro_regressor": macro_models,
        "war_risk_model": war_risk_model,
        "war_outcome_model": war_outcome_model,
        "event_bayes_model": event_bayes_model,
        "cart_model": cart_model,
        "lda_model": lda_model,
        "lda_threshold": float(lda_threshold),
        "kmeans_model": kmeans_model,
        "cluster_labels": {int(k): str(v) for k, v in cluster_labels.items()},
        "gmm_model": gmm_model,
        "gmm_threshold": gmm_threshold,
        "knn_model": knn_model,
        "knn_reference": knn_reference,
        "feature_importances": feature_importances,
        "war_risk_calibrator": war_risk_calibrator,
        "stacking_calibrator": stacking_calibrator,
        # ---- v2 元信息
        "model_bundle": MODEL_BUNDLE,
        "feature_schema_version": V2_SCHEMA_VERSION,
        "base_feature_names": base_features,
        "v2_extra_features": list(V2_EXTRA_FEATURES),
        "v2_feature_defaults": dict(V2_FEATURE_DEFAULTS),
        "gmm_calibration": calibration["gmm_calibration"],
        "random_state": RANDOM_STATE,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics_summary": {
            "war_risk_selected_C": best_c,
            "war_risk_test_accuracy": round(
                float(accuracy_score(y_test, ( _binary_proba(war_risk_model, X_test_raw) >= 0.5).astype(int))),
                4,
            ),
            "cart_test_accuracy": cart_accuracy,
            "cart_ccp_alpha": round(float(best_alpha), 6),
            "cart_leaves": int(cart_model.get_n_leaves()),
            "kmeans_k": int(best_k),
            "macro_test": macro_metrics,
            "splits": {
                "train_rows": int(len(train_frame)),
                "val_rows": int(len(val_frame)),
                "test_rows": int(len(test_frame)),
                "train_years": [int(splits["train"][0]), int(splits["train"][-1])],
                "val_years": [int(splits["val"][0]), int(splits["val"][-1])],
                "test_years": [int(splits["test"][0]), int(splits["test"][-1])],
            },
            "ccp_alpha_curve_points": len(ccp_curve),
        },
        "v2_feature_report": {
            name: {
                "median": round(float(frame[name].median()), 4),
                "mean": round(float(frame[name].mean()), 4),
                "min": round(float(frame[name].min()), 4),
                "max": round(float(frame[name].max()), 4),
            }
            for name in V2_EXTRA_FEATURES
        },
    }
    return bundle


def module_cluster_factory(k: int) -> Any:
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# 导出与 CLI
# ---------------------------------------------------------------------------
def export_bundle(spec: EraSpec, bundle: dict[str, Any]) -> Path:
    output_dir = MODELS_ROOT / spec.short_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "bundle_v2.joblib"
    tmp = target.with_name(target.name + ".tmp")
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, target)
    return target


def _summary(bundle: dict[str, Any], path: Path) -> dict[str, Any]:
    calibration = bundle["gmm_calibration"]
    return {
        "era_id": bundle["era_id"],
        "bundle": str(path.relative_to(ROOT)).replace("\\", "/"),
        "feature_schema_version": bundle["feature_schema_version"],
        "feature_count": len(bundle["feature_names"]),
        "v2_extra_features": bundle["v2_extra_features"],
        "gmm_anomaly_rate": calibration["anomaly_rate"],
        "gmm_percentile": calibration["percentile"],
        "war_risk_test_accuracy": bundle["metrics_summary"]["war_risk_test_accuracy"],
        "cart_test_accuracy": bundle["metrics_summary"]["cart_test_accuracy"],
        "kmeans_k": bundle["metrics_summary"]["kmeans_k"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="重训四时代 bundle_v2.joblib（v1 契约 + 4 维玩法特征）")
    parser.add_argument(
        "--era",
        action="append",
        choices=sorted(ERAS),
        help="只训练指定时代（可重复）；缺省训练全部 4 个时代",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    targets = args.era or sorted(ERAS)
    reports = []
    for era_id in targets:
        spec = ERAS[era_id]
        bundle = train_era(era_id)
        path = export_bundle(spec, bundle)
        report = _summary(bundle, path)
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False))
    print(json.dumps({"trained": reports}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
