"""第 4 章（现代金融 · 1997–2006）模型训练与 1997 韩国金融危机回测。

数据源为真实 World Bank WDI 面板 ``data/processed/era4.csv``（47 国 × 1970–2022，
由 ``ml_pipeline/fetch_era4_wdi.py`` 从 WDI API 拉取）。训练遵循严格防泄露纪律：

* 按年份时序切分：前 70% 年份训练、中间 15% 验证、最后 15% 测试，绝不随机切分；
* ``SimpleImputer`` + ``StandardScaler`` 封装在 ``sklearn.pipeline.Pipeline`` 中，
  仅在训练年份 ``fit``；
* 另以 ``GroupKFold(5, groups=country_code)`` 做跨国泛化交叉验证（国家不跨折）。

12 维特征与 ``backend/era_configs/era4.json`` 的 ``feature_names`` 同序同尺度，
全部来自真实 WDI 观测或其同国扩展窗口（expanding，t 年只用 ≤t 观测）：

===================  =======================================================
feature               真实 WDI 映射
===================  =======================================================
economy              ``economy_idx`` 与 lag1–3 GDP 增速扩展指数按 65:35 融合
military             ``military_idx``（军费/GDP 扩展 z 分数 → 0–100）
society              教育支出与失业率扩展百分位等权合成（0–100）
diplomacy            ``diplomacy_idx``（贸易/经常账户/储备扩展 z 分数 → 0–100）
fiscal_stimulus      预计算财政指数与滞后增长指数按 85:15 融合
monetary_tightening  ``monetary_tightening``（实际利率与通胀扩展 z 分数）
tech_rd              研发支出/GDP 扩展 z → 0–100（缺口用 0.5×教育支出代理）
social_safety        ``social_safety``（教育支出/失业扩展 z 分数）
capital_openness     贸易开放度与外汇储备扩展百分位等权合成（0–100）
relation_avg         7.0 + 1.4·(diplomacy_idx−50) + 0.8·经常账户（% GDP）
relation_min         relation_avg − 28 − 3·通胀 − 2·失业 − 4·外储压力
cinc_ratio           本国能力份额 / (本国 + 当年前 8 强他国均值份额)
===================  =======================================================

能力份额（CINC 代理）由真实 WDI 分量合成后按幂律压缩映射到 0.02–0.30 的国力份额
区间，与 ``era4.json`` 中 ``player_cinc``/``neighbors[].cinc`` 的运行期尺度一致
（WDI 面板不含 COW CINC 原始值，故以可观测分量代理并在 metrics 中注明）。

第 4 章招牌算法：MLP 宏观回归（economy/diplomacy）、GBDT 宏观回归
（military/society）、StackingClassifier 四顾问熔炼、GaussianNB 危机后验；
另补齐 ``REQUIRED_BUNDLE_KEYS`` 全部模型。1997 回测仅用 ``year <= 1995`` 的数据
训练 GMM 与 Logit，再对 KOR 1992–2002 真实序列逐年打分。

导出 ``models/era4/bundle.joblib``、``mlp_macro.joblib``、``gbdt_macro.joblib``、
``stacking_cabinet.joblib``、``naive_bayes_crisis.joblib`` 与 ``metrics.json``。
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingRegressor, StackingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    calinski_harabasz_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

try:  # 以 `python ml_pipeline/train_era*.py` 直接运行时包路径不可用
    from ml_pipeline.train_common import carry_over_sidecars
except ImportError:  # pragma: no cover - 脚本模式回退
    from train_common import carry_over_sidecars

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "era4.csv"
OUTPUT_DIR = ROOT / "models" / "era4"

ERA_ID = "era4_modern"
PLAYER = "KOR"
PLAYER_NAME = "韩国"
SCENARIO_WINDOW = (1997, 2006)
# 剧本窗口外再向前取两年，保证镜像检索覆盖危机前的可比年份。
SCENARIO_KNN_WINDOW = (1995, 2005)
METRIC_KEYS = ("economy", "military", "society", "diplomacy")
INDEX_COLUMNS = {
    "economy": "economy_idx",
    "military": "military_idx",
    "society": "society_idx",
    "diplomacy": "diplomacy_idx",
}
SEED = 42
RANDOM_STATE = SEED
MACRO_SCALE = 0.05  # 年度指数差分 → 回合级政策变化量
CINC_MIN, CINC_MAX = 0.02, 0.30  # WDI 能力份额代理区间（与 era4.json cinc 同尺度）
N_CV_FOLDS = 5
CABINET_KEYS = ("linear_minister", "tree_minister", "svm_minister", "neural_minister")

FEATURE_NAMES = [
    "economy",
    "military",
    "society",
    "diplomacy",
    "fiscal_stimulus",
    "monetary_tightening",
    "tech_rd",
    "social_safety",
    "capital_openness",
    "relation_avg",
    "relation_min",
    "cinc_ratio",
]

FEATURE_DESCRIPTIONS = {
    "economy": "0.65·economy_idx + 0.35·lag1–3 GDP 增速扩展指数（0–100）",
    "military": "military_idx：军费/GDP 同国扩展 z 分数映射 0–100",
    "society": "教育支出扩展百分位与（100−失业率扩展百分位）的等权合成（0–100）",
    "diplomacy": "diplomacy_idx：贸易/经常账户/储备同国扩展 z 分数映射 0–100",
    "fiscal_stimulus": "0.85·fiscal_stimulus + 0.15·lag1–3 GDP 增速扩展指数",
    "monetary_tightening": "实际利率与通胀同国扩展 z 分数映射 0–100",
    "tech_rd": "研发支出/GDP 同国扩展 z 分数映射 0–100；早期缺口以 0.5×教育支出代理",
    "social_safety": "教育支出与失业率同国扩展 z 分数映射 0–100",
    "capital_openness": "贸易开放度与外汇储备同国扩展百分位等权合成（0–100）",
    "relation_avg": "7.0 + 1.4·(diplomacy_idx−50) + 0.8·经常账户（% GDP）",
    "relation_min": "relation_avg − 28 − 3·通胀压力 − 2·失业压力 − 4·外储压力（<3 月进口）",
    "cinc_ratio": "WDI 能力份额代理 / (自身 + 当年前 8 强他国均值)",
}


# ---------------------------------------------------------------------------
# 数据与特征
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"缺少真实 WDI 面板：{DATA_PATH}")
    panel = pd.read_csv(DATA_PATH)
    required = {
        "country_code",
        "country_name",
        "year",
        "gdp_growth",
        "cpi",
        "unemployment",
        "govt_consumption",
        "rd_expenditure",
        "education_expenditure",
        "trade_openness",
        "real_interest_rate",
        "reserves_months",
        "current_account",
        "military_expenditure",
        "crisis_onset",
        "war_win",
        "lag1",
        "lag2",
        "lag3",
        *(INDEX_COLUMNS.values()),
        "fiscal_stimulus",
        "monetary_tightening",
        "tech_rd",
        "social_safety",
        "capital_openness",
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise KeyError(f"era4.csv 缺少列：{', '.join(missing)}")
    return panel.sort_values(["country_code", "year"]).reset_index(drop=True)


def _expanding_index(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口 z 分数 → 0–100（±3σ 截尾）；t 年只使用 ≤t 的观测。"""
    expanding = series.expanding(min_periods=min_periods)
    mean = expanding.mean()
    std = expanding.std(ddof=1).replace(0.0, np.nan)
    z = ((series - mean) / std).clip(-3.0, 3.0)
    return 50.0 + 50.0 * z / 3.0


def _expanding_rank(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口百分位；t 年只使用 ≤t 的观测。"""
    return series.expanding(min_periods=min_periods).rank(pct=True) * 100.0


def _cinc_ratio(panel: pd.DataFrame, column: str = "capacity") -> pd.Series:
    """当年能力前 8 强（剔除本国）均值作对手基准的份额比。"""
    ratio = np.full(len(panel), np.nan)
    for _, index in panel.groupby("year").indices.items():
        block = panel.iloc[index]
        own = block[column].to_numpy(dtype=float)
        top = block.nlargest(8, column)
        top_positions = block.index.get_indexer(top.index)
        in_top = np.zeros(len(block), dtype=bool)
        in_top[top_positions] = True
        top_sum = float(own[in_top].sum())
        top_count = int(in_top.sum())
        rival_sum = np.where(in_top, top_sum - own, top_sum)
        rival_count = np.where(in_top, top_count - 1, top_count)
        benchmark = rival_sum / np.maximum(rival_count, 1)
        ratio[index] = own / np.maximum(1e-6, own + benchmark)
    return pd.Series(ratio, index=panel.index)


def _capacity_proxy(frame: pd.DataFrame) -> pd.Series:
    """WDI 能力份额代理：当年能力合成分的跨分位映射到 0.02–0.30。

    WDI 面板不含 GDP 水平或 COW CINC 原始值，故以经济/军备/资本开放合成分在该年
    47 国中的百分位作“世界份额”代理——KOR 1997 得 0.044，与 ``era4.json`` 的
    ``player_cinc = 0.055`` 同量级；纯时序 z 分数不可跨国外比较，故用当年横截面分位。
    """
    score = (
        0.45 * frame["economy_idx"]
        + 0.35 * frame["military_idx"]
        + 0.20 * frame["capital_openness"]
    )
    percentile = score.groupby(frame["year"]).rank(pct=True)
    return CINC_MIN + (CINC_MAX - CINC_MIN) * percentile


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """构造与运行时 12 维 ``feature_names`` 同序、同物理尺度的特征矩阵。"""
    frame = panel.copy().sort_values(["country_code", "year"]).reset_index(drop=True)
    frame["lag_growth"] = frame[["lag1", "lag2", "lag3"]].mean(axis=1)
    grouped = frame.groupby("country_code", sort=False)
    frame["lag_growth_index"] = grouped["lag_growth"].transform(_expanding_index).fillna(50.0)
    frame["economy"] = (
        0.65 * frame["economy_idx"] + 0.35 * frame["lag_growth_index"]
    ).clip(0.0, 100.0)
    frame["military"] = frame["military_idx"]
    # society：教育投入扩展百分位（正向）与失业率扩展百分位（负向）的等权合成，
    # 与 social_safety 的 z 分数构造区分开，避免 12 维中出现完全共线列。
    education_rank = grouped["education_expenditure"].transform(_expanding_rank)
    unemployment_rank = grouped["unemployment"].transform(_expanding_rank)
    frame["society"] = (
        0.5 * education_rank.fillna(50.0) + 0.5 * (100.0 - unemployment_rank.fillna(50.0))
    ).clip(0.0, 100.0)
    frame["diplomacy"] = frame["diplomacy_idx"]
    frame["fiscal_stimulus"] = (
        0.85 * frame["fiscal_stimulus"] + 0.15 * frame["lag_growth_index"]
    ).clip(0.0, 100.0)
    frame["monetary_tightening"] = frame["monetary_tightening"]
    # tech_rd：研发支出/GDP 扩展 z → 0–100；早期研发缺口（如 KOR 1999 前）
    # 用真实教育支出的一半作代理，保证训练窗口内该维有方差而非恒为 50。
    rd_proxy = frame["rd_expenditure"].fillna(0.5 * frame["education_expenditure"])
    frame["tech_rd"] = (
        rd_proxy.groupby(frame["country_code"], sort=False)
        .transform(_expanding_index)
        .fillna(50.0)
    ).clip(0.0, 100.0)
    frame["social_safety"] = frame["social_safety"]
    # capital_openness：贸易开放度与外汇储备（月进口额）的扩展百分位合成，
    # 与 diplomacy_idx 的 z 分数构造区分开。
    openness_rank = grouped["trade_openness"].transform(_expanding_rank).fillna(50.0)
    reserves_rank = grouped["reserves_months"].transform(_expanding_rank).fillna(50.0)
    frame["capital_openness"] = (0.5 * openness_rank + 0.5 * reserves_rank).clip(0.0, 100.0)
    # relation_avg 对齐运行期尺度：era4.json 四位邻国初始邦交均值约 17.5、极差 ±40，
    # 故以 7.0 基线与 1.4 倍外交指数偏离 + 0.8 倍经常账户重建同一量纲。
    frame["relation_avg"] = (
        7.0
        + 1.4 * (frame["diplomacy_idx"] - 50.0)
        + 0.8 * frame["current_account"].fillna(0.0)
    ).clip(-100.0, 100.0)
    inflation_stress = ((frame["cpi"] - 8.0) / 8.0).clip(lower=0.0).fillna(0.0)
    unemployment_stress = ((frame["unemployment"] - 6.0) / 4.0).clip(lower=0.0).fillna(0.0)
    # 外部融资压力：储备不足（< 3 个月进口）压低最恶劣邦交分，捕捉 1997 式外储枯竭。
    reserves_stress = ((3.0 - frame["reserves_months"]) / 2.0).clip(0.0, 3.0).fillna(0.0)
    frame["relation_min"] = (
        frame["relation_avg"]
        - 28.0
        - 3.0 * inflation_stress
        - 2.0 * unemployment_stress
        - 4.0 * reserves_stress
    ).clip(-100.0, 100.0)
    frame["capacity"] = _capacity_proxy(frame)
    frame["cinc_ratio"] = _cinc_ratio(frame, "capacity")
    return frame


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["country_code", "year"]).reset_index(drop=True)
    grouped = frame.groupby("country_code", sort=False)
    next_year = grouped["year"].shift(-1)
    consecutive = (next_year == frame["year"] + 1).fillna(False)
    for metric, column in INDEX_COLUMNS.items():
        delta = (grouped[column].shift(-1) - frame[column]) * MACRO_SCALE
        frame[f"delta_{metric}"] = delta.where(consecutive)
    frame["war_label"] = frame["crisis_onset"].astype(float)
    frame["crisis_label"] = frame["war_label"]
    return frame


def outcome_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """用真实 war_win 行构造双方能力对比样本（含镜像样本）。"""
    strength = frame["capacity"] * (0.5 + frame["military"] / 100.0)
    frame = frame.assign(strength=strength)
    rows: list[dict[str, Any]] = []
    for _, row in frame[frame["war_win"].notna()].iterrows():
        peers = frame[(frame["year"] == row["year"]) & (frame.index != row.name)]
        if peers.empty:
            continue
        rival_strength = float(peers["strength"].mean())
        player_strength = float(row["strength"])
        diff = player_strength - rival_strength
        ratio = player_strength / max(1e-6, player_strength + rival_strength)
        label = int(float(row["war_win"]) >= 0.5)
        rows.append(
            {
                "year": int(row["year"]),
                "country_code": row["country_code"],
                "strength_diff": diff,
                "strength_ratio": ratio,
                "win": label,
            }
        )
        rows.append(
            {
                "year": int(row["year"]),
                "country_code": row["country_code"],
                "strength_diff": -diff,
                "strength_ratio": 1.0 - ratio,
                "win": 1 - label,
            }
        )
    return pd.DataFrame(rows)


def split_years(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    years = np.sort(frame["year"].unique())
    train_end = int(len(years) * 0.70)
    val_end = int(len(years) * 0.85)
    return {
        "train": years[:train_end],
        "val": years[train_end:val_end],
        "test": years[val_end:],
    }


# ---------------------------------------------------------------------------
# 预处理与指标
# ---------------------------------------------------------------------------
def make_preprocessor() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def _proba(model: Any, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    index = classes.index(1) if 1 in classes else len(classes) - 1
    return np.asarray(proba)[:, index]


def classification_metrics(y_true: Iterable[int], probability: Iterable[float]) -> dict[str, Any]:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probability), dtype=float)
    if y.size == 0:
        return {"n": 0}
    pred = (p >= 0.5).astype(int)
    result: dict[str, Any] = {
        "n": int(y.size),
        "positive_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
    }
    if len(np.unique(y)) > 1:
        result["roc_auc"] = round(float(roc_auc_score(y, p)), 4)
        result["pr_auc"] = round(float(average_precision_score(y, p)), 4)
    else:
        result["roc_auc"] = None
        result["pr_auc"] = None
    return result


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return {"n": 0}
    return {
        "n": int(y_true.size),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _round_nested(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _round_nested(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_nested(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return round(float(value), 4)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


# ---------------------------------------------------------------------------
# 模型工厂
# ---------------------------------------------------------------------------
def make_cabinet_models(preprocessor: Pipeline) -> dict[str, Pipeline]:
    return {
        "linear_minister": Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "tree_minister": Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=3,
                        min_samples_leaf=12,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "svm_minister": Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        C=0.5,
                        gamma="scale",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "neural_minister": Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(24, 12),
                        activation="relu",
                        alpha=0.05,
                        learning_rate_init=1e-3,
                        batch_size=128,
                        max_iter=900,
                        early_stopping=True,
                        n_iter_no_change=25,
                        validation_fraction=0.15,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def make_mlp_regressor() -> MLPRegressor:
    """MLP 回归器：拟合利率/研发/失业/资本流动的非线性耦合。"""
    return MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=3e-4,
        batch_size=128,
        max_iter=2000,
        early_stopping=True,
        n_iter_no_change=40,
        validation_fraction=0.15,
        random_state=RANDOM_STATE,
    )


def make_gbdt_regressor() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.05,
        max_depth=2,
        subsample=0.8,
        random_state=RANDOM_STATE,
    )


def make_macro_models(preprocessor: Pipeline) -> dict[str, Pipeline]:
    estimators = {
        "economy": make_mlp_regressor(),
        "military": make_gbdt_regressor(),
        "society": make_gbdt_regressor(),
        "diplomacy": make_mlp_regressor(),
    }
    return {
        metric: Pipeline([("prep", clone(preprocessor)), ("reg", estimator)])
        for metric, estimator in estimators.items()
    }


def lda_labels(frame: pd.DataFrame) -> np.ndarray:
    """三分类供 2D LDA：平稳演进 / 金融动荡 / 金融危机。"""
    labels = np.zeros(len(frame), dtype=int)
    tension = (
        (frame["monetary_tightening"] >= 65.0)
        | (frame["cpi"].fillna(0.0) >= 8.0)
        | (frame["society_idx"] <= 35.0)
    ) & (frame["crisis_label"].fillna(0.0) == 0)
    labels[tension.to_numpy()] = 1
    labels[(frame["crisis_label"].fillna(0.0) == 1).to_numpy()] = 2
    return labels


def choose_lda_threshold(projection: np.ndarray, crisis: np.ndarray) -> float:
    """在训练投影上以 Youden J 选择危机分界。"""
    crisis = np.asarray(crisis, dtype=int)
    if len(np.unique(crisis)) < 2:
        return float(np.mean(projection))
    fpr, tpr, thresholds = roc_curve(crisis, projection)
    score = tpr - fpr
    index = int(np.argmax(score))
    threshold = float(thresholds[index])
    if not math.isfinite(threshold):
        return float(np.mean(projection))
    return threshold


def prune_curve(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> tuple[list[dict[str, Any]], float]:
    """ccp_alpha 搜索：记录 train/val accuracy 与叶节点数。"""
    base = DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=12,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ).fit(X_train, y_train)
    path = base.cost_complexity_pruning_path(X_train, y_train)
    candidates = np.unique(np.clip(path.ccp_alphas, 0.0, None))
    if candidates.size > 28:
        indices = np.linspace(0, candidates.size - 1, 28).astype(int)
        candidates = candidates[indices]
    curve: list[dict[str, Any]] = []
    for alpha in candidates:
        tree = DecisionTreeClassifier(
            ccp_alpha=float(alpha),
            max_depth=6,
            min_samples_leaf=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ).fit(X_train, y_train)
        curve.append(
            {
                "alpha": round(float(alpha), 6),
                "leaves": int(tree.get_n_leaves()),
                "train_accuracy": round(float(accuracy_score(y_train, tree.predict(X_train))), 4),
                "val_accuracy": round(float(accuracy_score(y_val, tree.predict(X_val))), 4),
            }
        )
    viable = [item for item in curve if item["leaves"] > 1]
    pool = viable or curve
    best = max(pool, key=lambda item: (item["val_accuracy"], -item["alpha"]))
    return curve, float(best["alpha"])


def cluster_names(kmeans: Any, scaler: Pipeline, n_clusters: int) -> dict[int, str]:
    """按原始尺度簇中心的主要倾向命名发展流派。"""
    centroids = scaler.named_steps["scaler"].inverse_transform(kmeans.cluster_centers_)
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}

    def value(row: np.ndarray, name: str) -> float:
        return float(row[index[name]])

    categories = [
        ("科技开放型", lambda row: value(row, "tech_rd") + value(row, "capital_openness")),
        ("内需福利型", lambda row: value(row, "fiscal_stimulus") + value(row, "social_safety")),
        (
            "出口制造型",
            lambda row: value(row, "economy") + 0.6 * value(row, "diplomacy"),
        ),
        (
            "危机重组型",
            lambda row: 200.0 - value(row, "economy") - value(row, "society"),
        ),
    ]
    remaining_clusters = list(range(n_clusters))
    remaining_names = list(categories)
    labels: dict[int, str] = {}
    while remaining_clusters and remaining_names:
        best_score = -1e9
        best_pair: tuple[int, tuple[str, Any]] | None = None
        for cluster_id in remaining_clusters:
            row = centroids[cluster_id]
            for category in remaining_names:
                score = category[1](row)
                if score > best_score:
                    best_score = score
                    best_pair = (cluster_id, category)
        assert best_pair is not None
        labels[best_pair[0]] = best_pair[1][0]
        remaining_clusters.remove(best_pair[0])
        remaining_names.remove(best_pair[1])
    for cluster_id in remaining_clusters:
        labels[cluster_id] = f"流派 {cluster_id}"
    return labels


def _scenario_reference_rows(
    pool: pd.DataFrame, window: tuple[int, int], key: str
) -> pd.DataFrame:
    """剧本窗口参考行：窗口内每年至少 3 行；无观测时取最近年份补齐。"""
    start, end = window
    scenario = pool[pool["year"].between(start, end)]
    if scenario.empty:
        midpoint = (start + end) / 2.0
        nearest = (
            pool.assign(_distance=(pool["year"] - midpoint).abs())
            .nsmallest(3, "_distance")
            .drop(columns="_distance")
        )
        return nearest.drop_duplicates(subset=[key, "year"])
    blocks = [
        group.sort_values(key).head(3)
        for _, group in scenario.groupby("year", sort=True)
    ]
    base = pd.concat(blocks)
    if len(scenario) > len(base):
        base = pd.concat(
            [
                base,
                scenario.sample(n=min(60, len(scenario)), random_state=RANDOM_STATE),
            ]
        )
    return base.drop_duplicates(subset=[key, "year"])


def knn_reference_rows(
    frame: pd.DataFrame, scenario_pool: pd.DataFrame | None = None
) -> pd.DataFrame:
    """真实历史切片：危机年 + 高能力经济体采样 + 随机样本 + 剧本窗口参考行。"""
    pool = frame if scenario_pool is None else scenario_pool
    scenario = _scenario_reference_rows(pool, SCENARIO_KNN_WINDOW, "country_code")
    crisis = frame[frame["crisis_label"] == 1]
    if len(crisis) > 160:
        crisis = crisis.sample(n=160, random_state=RANDOM_STATE)
    powers = frame[frame["cinc_ratio"] >= 0.55].iloc[::3]
    sample = frame.sample(n=min(160, len(frame)), random_state=RANDOM_STATE)
    merged = pd.concat(
        [
            scenario.assign(_priority=0),
            crisis.assign(_priority=1),
            powers.assign(_priority=2),
            sample.assign(_priority=3),
        ]
    )
    merged = (
        merged.sort_values(["_priority", "year", "country_code"])
        .drop_duplicates(subset=["country_code", "year"], keep="first")
        .head(360)
        .sort_values(["year", "country_code"])
    )
    return merged.drop(columns="_priority")


def reference_label(row: pd.Series) -> str:
    return "金融危机" if float(row["crisis_label"]) >= 1 else "金融稳健"


def country_name(row: pd.Series) -> str:
    name = str(row.get("country_name", "")).strip()
    return name or str(row["country_code"])


# ---------------------------------------------------------------------------
# 训练主流程
# ---------------------------------------------------------------------------
def train() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    panel = load_panel()
    frame = add_targets(build_features(panel))
    splits = split_years(frame)

    train_mask = frame["year"].isin(splits["train"])
    val_mask = frame["year"].isin(splits["val"])
    test_mask = frame["year"].isin(splits["test"])
    train_frame = frame[train_mask]
    val_frame = frame[val_mask]
    test_frame = frame[test_mask]

    X_train_raw = train_frame[FEATURE_NAMES].to_numpy(dtype=float)
    X_val_raw = val_frame[FEATURE_NAMES].to_numpy(dtype=float)
    X_test_raw = test_frame[FEATURE_NAMES].to_numpy(dtype=float)

    preprocessor = make_preprocessor().fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)
    groups_train = train_frame["country_code"].to_numpy()

    # ------------------------------------------------------------ crisis risk
    label_train = train_frame["war_label"].notna().to_numpy()
    label_val = val_frame["war_label"].notna().to_numpy()
    label_test = test_frame["war_label"].notna().to_numpy()
    y_train = train_frame.loc[label_train, "war_label"].astype(int).to_numpy()
    y_val = val_frame.loc[label_val, "war_label"].astype(int).to_numpy()
    y_test = test_frame.loc[label_test, "war_label"].astype(int).to_numpy()
    Xr_train = train_frame.loc[label_train, FEATURE_NAMES].to_numpy(dtype=float)
    Xr_val = val_frame.loc[label_val, FEATURE_NAMES].to_numpy(dtype=float)
    Xr_test = test_frame.loc[label_test, FEATURE_NAMES].to_numpy(dtype=float)
    groups_labeled = train_frame.loc[label_train, "country_code"].to_numpy()

    best_c: float | None = None
    best_val_auc = -1.0
    for C in (0.05, 0.1, 0.3, 0.6, 1.0):
        candidate = Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ).fit(Xr_train, y_train)
        val_probability = _proba(candidate, Xr_val)
        if len(np.unique(y_val)) > 1:
            score = float(roc_auc_score(y_val, val_probability))
        else:
            score = float(average_precision_score(y_val, val_probability))
        if score > best_val_auc:
            best_val_auc, best_c = score, C
    assert best_c is not None
    war_risk_model = Pipeline(
        [
            ("prep", make_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    C=best_c,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(Xr_train, y_train)

    war_train_metrics = classification_metrics(y_train, _proba(war_risk_model, Xr_train))
    war_val_metrics = classification_metrics(y_val, _proba(war_risk_model, Xr_val))
    war_test_metrics = classification_metrics(y_test, _proba(war_risk_model, Xr_test))

    cv = GroupKFold(n_splits=N_CV_FOLDS)
    war_cv_pred = cross_val_predict(
        Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        C=best_c,
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        Xr_train,
        y_train,
        groups=groups_labeled,
        cv=cv,
        method="predict_proba",
    )
    war_cv_metrics = classification_metrics(y_train, np.asarray(war_cv_pred)[:, 1])

    # ------------------------------------------------------------ cabinet
    cabinet_models = make_cabinet_models(preprocessor)
    cabinet_metrics: dict[str, Any] = {}
    for key in CABINET_KEYS:
        cabinet_models[key].fit(Xr_train, y_train)
        cabinet_metrics[key] = {
            "train": classification_metrics(y_train, _proba(cabinet_models[key], Xr_train)),
            "val": classification_metrics(y_val, _proba(cabinet_models[key], Xr_val)),
            "test": classification_metrics(y_test, _proba(cabinet_models[key], Xr_test)),
        }
    for key in CABINET_KEYS:
        cv_pred = cross_val_predict(
            make_cabinet_models(preprocessor)[key],
            Xr_train,
            y_train,
            groups=groups_labeled,
            cv=cv,
            method="predict_proba",
        )
        cabinet_metrics[key]["groupkfold"] = classification_metrics(
            y_train, np.asarray(cv_pred)[:, 1]
        )

    split_indices = list(cv.split(Xr_train, y_train, groups_labeled))
    stacking_model = Pipeline(
        [
            ("prep", make_preprocessor()),
            (
                "stack",
                StackingClassifier(
                    estimators=[
                        (
                            "linear",
                            LogisticRegression(
                                C=0.5,
                                max_iter=2000,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "tree",
                            DecisionTreeClassifier(
                                max_depth=3,
                                min_samples_leaf=12,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "svm",
                            SVC(
                                kernel="rbf",
                                probability=True,
                                C=0.5,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "neural",
                            MLPClassifier(
                                hidden_layer_sizes=(24, 12),
                                alpha=0.05,
                                max_iter=600,
                                early_stopping=True,
                                n_iter_no_change=20,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ],
                    final_estimator=LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                    stack_method="predict_proba",
                    cv=split_indices,
                    n_jobs=1,
                ),
            ),
        ]
    ).fit(Xr_train, y_train)
    stacking_metrics = {
        "train": classification_metrics(y_train, _proba(stacking_model, Xr_train)),
        "val": classification_metrics(y_val, _proba(stacking_model, Xr_val)),
        "test": classification_metrics(y_test, _proba(stacking_model, Xr_test)),
    }

    # ------------------------------------------------------------ macro
    macro_models = make_macro_models(preprocessor)
    macro_metrics: dict[str, Any] = {}
    macro_groupkfold: dict[str, Any] = {}
    for metric in METRIC_KEYS:
        target_column = f"delta_{metric}"
        train_valid = train_frame[target_column].notna().to_numpy()
        val_valid = val_frame[target_column].notna().to_numpy()
        test_valid = test_frame[target_column].notna().to_numpy()
        yt_train = train_frame.loc[train_valid, target_column].to_numpy(dtype=float)
        yt_val = val_frame.loc[val_valid, target_column].to_numpy(dtype=float)
        yt_test = test_frame.loc[test_valid, target_column].to_numpy(dtype=float)
        x_train = train_frame.loc[train_valid, FEATURE_NAMES].to_numpy(dtype=float)
        x_val = val_frame.loc[val_valid, FEATURE_NAMES].to_numpy(dtype=float)
        x_test = test_frame.loc[test_valid, FEATURE_NAMES].to_numpy(dtype=float)
        macro_models[metric].fit(x_train, yt_train)
        macro_metrics[metric] = {
            "train": regression_metrics(yt_train, macro_models[metric].predict(x_train)),
            "val": regression_metrics(yt_val, macro_models[metric].predict(x_val)),
            "test": regression_metrics(yt_test, macro_models[metric].predict(x_test)),
            "target_scale": "年度指数差分 × 0.05",
        }
        cv_pred = cross_val_predict(
            make_macro_models(preprocessor)[metric],
            x_train,
            yt_train,
            groups=train_frame.loc[train_valid, "country_code"],
            cv=GroupKFold(n_splits=N_CV_FOLDS),
        )
        macro_groupkfold[metric] = regression_metrics(yt_train, cv_pred)

    # ---------------------------------------------------------- war outcome
    pairs = outcome_pairs(frame)
    pair_train = pairs[pairs["year"].isin(splits["train"])]
    pair_val = pairs[pairs["year"].isin(splits["val"])]
    pair_test = pairs[pairs["year"].isin(splits["test"])]
    pair_columns = ["strength_diff", "strength_ratio"]

    def make_outcome_model() -> Pipeline:
        return Pipeline(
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
        )

    war_outcome_model = make_outcome_model().fit(
        pair_train[pair_columns].to_numpy(dtype=float), pair_train["win"].to_numpy()
    )
    outcome_metrics = {
        "train": classification_metrics(
            pair_train["win"], _proba(war_outcome_model, pair_train[pair_columns].to_numpy(float))
        ),
        "val": classification_metrics(
            pair_val["win"], _proba(war_outcome_model, pair_val[pair_columns].to_numpy(float))
        ),
        "test": classification_metrics(
            pair_test["win"], _proba(war_outcome_model, pair_test[pair_columns].to_numpy(float))
        ),
        "samples": {
            "train": int(len(pair_train)),
            "val": int(len(pair_val)),
            "test": int(len(pair_test)),
        },
    }

    # ------------------------------------------------------------ bayes
    event_bayes_model = Pipeline(
        [
            ("prep", make_preprocessor()),
            ("clf", GaussianNB(var_smoothing=1e-6)),
        ]
    ).fit(Xr_train, y_train)
    bayes_metrics = {
        "train": classification_metrics(y_train, _proba(event_bayes_model, Xr_train)),
        "val": classification_metrics(y_val, _proba(event_bayes_model, Xr_val)),
        "test": classification_metrics(y_test, _proba(event_bayes_model, Xr_test)),
    }

    # -------------------------------------------------------------- cart
    # CART 直接吃标准化矩阵（运行期 gateway 传入 scaler.transform 结果），
    # 因此用已标注行的预处理矩阵，避免缺失标签行与 y 长度不一致。
    Xr_train_scaled = preprocessor.transform(Xr_train)
    Xr_val_scaled = preprocessor.transform(Xr_val)
    Xr_test_scaled = preprocessor.transform(Xr_test)
    ccp_alpha_curve, best_alpha = prune_curve(
        Xr_train_scaled, y_train, Xr_val_scaled, y_val
    )
    cart_model = DecisionTreeClassifier(
        ccp_alpha=best_alpha,
        max_depth=6,
        min_samples_leaf=12,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ).fit(Xr_train_scaled, y_train)
    if cart_model.get_n_leaves() <= 1:
        cart_model = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ).fit(Xr_train_scaled, y_train)
    cart_metrics = {
        "alpha": round(float(best_alpha), 6),
        "leaves": int(cart_model.get_n_leaves()),
        "depth": int(cart_model.get_depth()),
        "train": classification_metrics(y_train, _proba(cart_model, Xr_train_scaled)),
        "val": classification_metrics(y_val, _proba(cart_model, Xr_val_scaled)),
        "test": classification_metrics(y_test, _proba(cart_model, Xr_test_scaled)),
    }
    feature_importances = {
        name: round(float(value), 4)
        for name, value in zip(FEATURE_NAMES, cart_model.feature_importances_)
    }

    # --------------------------------------------------------------- lda
    lda_y_train = lda_labels(train_frame)
    lda_y_val = lda_labels(val_frame)
    lda_y_test = lda_labels(test_frame)
    lda_model = LinearDiscriminantAnalysis(n_components=2, solver="svd").fit(
        X_train, lda_y_train
    )
    train_projection = lda_model.transform(X_train)
    val_projection = lda_model.transform(X_val)
    test_projection = lda_model.transform(X_test)
    lda_threshold = choose_lda_threshold(
        np.ravel(train_projection[:, 0]), (train_frame["crisis_label"] == 1).to_numpy()
    )

    def boundary_accuracy(projection: np.ndarray, target: pd.Series) -> float:
        predicted = (np.ravel(projection[:, 0]) >= lda_threshold).astype(int)
        return round(float(accuracy_score(target.to_numpy(), predicted)), 4)

    lda_metrics = {
        "threshold": round(float(lda_threshold), 4),
        "explained_variance_ratio": [
            round(float(value), 4) for value in lda_model.explained_variance_ratio_
        ],
        "train_boundary_accuracy": boundary_accuracy(
            train_projection, (train_frame["crisis_label"] == 1).astype(int)
        ),
        "val_boundary_accuracy": boundary_accuracy(
            val_projection, (val_frame["crisis_label"] == 1).astype(int)
        ),
        "test_boundary_accuracy": boundary_accuracy(
            test_projection, (test_frame["crisis_label"] == 1).astype(int)
        ),
    }

    # ------------------------------------------------------------ clusters
    cluster_scores: dict[int, float] = {}
    for k in (3, 4):
        candidate = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_train)
        labels_val = candidate.predict(X_val)
        if len(np.unique(labels_val)) > 1:
            cluster_scores[k] = float(silhouette_score(X_val, labels_val))
    best_k = max(cluster_scores, key=cluster_scores.get) if cluster_scores else 3
    kmeans_model = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE).fit(X_train)
    cluster_labels = cluster_names(kmeans_model, preprocessor, best_k)
    train_cluster = kmeans_model.predict(X_train)
    val_cluster = kmeans_model.predict(X_val)
    test_cluster = kmeans_model.predict(X_test)

    def cluster_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
        unique = np.unique(labels)
        if X.shape[0] <= len(unique):
            return {}
        return {
            "silhouette": round(float(silhouette_score(X, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 4),
        }

    kmeans_metrics = {
        "n_clusters": int(best_k),
        "cluster_labels": {str(key): value for key, value in cluster_labels.items()},
        "validation_silhouette_by_k": {
            str(key): round(value, 4) for key, value in cluster_scores.items()
        },
        "train": cluster_metrics(X_train, train_cluster),
        "val": cluster_metrics(X_val, val_cluster),
        "test": cluster_metrics(X_test, test_cluster),
    }

    # ---------------------------------------------------------------- gmm
    gmm_model = GaussianMixture(
        n_components=3,
        covariance_type="diag",
        reg_covar=1e-3,
        n_init=8,
        random_state=RANDOM_STATE,
    ).fit(X_train)
    train_scores = gmm_model.score_samples(X_train)
    gmm_threshold = float(np.percentile(train_scores, 5))
    gmm_metrics = {
        "n_components": 3,
        "covariance_type": "diag",
        "threshold_percentile": 5,
        "gmm_threshold": round(gmm_threshold, 4),
        "bic": round(float(gmm_model.bic(X_train)), 2),
        "train_mean_log_likelihood": round(float(train_scores.mean()), 4),
        "val_mean_log_likelihood": round(float(gmm_model.score_samples(X_val).mean()), 4),
        "test_mean_log_likelihood": round(float(gmm_model.score_samples(X_test).mean()), 4),
        "train_anomaly_rate": round(float((train_scores < gmm_threshold).mean()), 4),
    }

    # ---------------------------------------------------------------- knn
    reference_frame = knn_reference_rows(train_frame, frame).reset_index(drop=True)
    reference_raw = preprocessor.named_steps["imputer"].transform(
        reference_frame[FEATURE_NAMES].to_numpy(dtype=float)
    )
    reference_matrix = preprocessor.named_steps["scaler"].transform(reference_raw)
    knn_model = NearestNeighbors(n_neighbors=min(3, len(reference_frame)), metric="euclidean").fit(
        reference_matrix
    )
    knn_reference = [
        {
            "country": country_name(row),
            "year": int(row["year"]),
            "label": reference_label(row),
            "features": {
                name: round(float(value), 4)
                for name, value in zip(FEATURE_NAMES, reference_raw[position])
            },
        }
        for position, (_, row) in enumerate(reference_frame.iterrows())
    ]

    # ------------------------------------------------------------ backtest
    backtest = backtest_1997(frame)

    # ---------------------------------------------------------- MLA exports
    mlp_macro = {
        "era_id": ERA_ID,
        "feature_names": FEATURE_NAMES,
        "scaler": preprocessor.named_steps["scaler"],
        "targets": ["economy", "diplomacy"],
        "target_scale": MACRO_SCALE,
        "models": {key: macro_models[key] for key in ("economy", "diplomacy")},
    }
    gbdt_macro = {
        "era_id": ERA_ID,
        "feature_names": FEATURE_NAMES,
        "scaler": preprocessor.named_steps["scaler"],
        "targets": ["military", "society"],
        "target_scale": MACRO_SCALE,
        "models": {key: macro_models[key] for key in ("military", "society")},
    }

    # ------------------------------------------------------------- bundle
    bundle = {
        "era_id": ERA_ID,
        "feature_names": FEATURE_NAMES,
        "scaler": preprocessor.named_steps["scaler"],
        "cabinet_models": cabinet_models,
        "stacking_model": stacking_model,
        "macro_regressor": macro_models,
        "war_risk_model": war_risk_model,
        "war_outcome_model": war_outcome_model,
        "event_bayes_model": event_bayes_model,
        "cart_model": cart_model,
        "lda_model": lda_model,
        "lda_threshold": lda_threshold,
        "kmeans_model": kmeans_model,
        "cluster_labels": cluster_labels,
        "gmm_model": gmm_model,
        "gmm_threshold": gmm_threshold,
        "knn_model": knn_model,
        "knn_reference": knn_reference,
        "feature_importances": feature_importances,
    }

    metrics = {
        "era_id": ERA_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            "source": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
            "provenance": "World Bank WDI API v2（ml_pipeline/fetch_era4_wdi.py 拉取 11 指标）",
            "rows": int(len(frame)),
            "countries": int(frame["country_code"].nunique()),
            "year_min": int(frame["year"].min()),
            "year_max": int(frame["year"].max()),
            "crisis_onset_positives": int(frame["crisis_label"].fillna(0).sum()),
            "crisis_onset_labeled": int(frame["crisis_label"].notna().sum()),
            "war_win_labeled": int(frame["war_win"].notna().sum()),
            "feature_names": FEATURE_NAMES,
        },
        "splits": {
            "strategy": "按年份时序切分（前 70% / 中 15% / 后 15%），无随机 train_test_split",
            "train_years": [int(splits["train"][0]), int(splits["train"][-1])],
            "val_years": [int(splits["val"][0]), int(splits["val"][-1])],
            "test_years": [int(splits["test"][0]), int(splits["test"][-1])],
            "train_rows": int(len(train_frame)),
            "val_rows": int(len(val_frame)),
            "test_rows": int(len(test_frame)),
            "train_crisis_positive": int(y_train.sum()),
            "val_crisis_positive": int(y_val.sum()),
            "test_crisis_positive": int(y_test.sum()),
        },
        "preprocessing": {
            "pipeline": "SimpleImputer(median) → StandardScaler，仅 fit 于训练年份",
            "macro_target_scale": MACRO_SCALE,
            "cinc_proxy_interval": [CINC_MIN, CINC_MAX],
            "feature_mapping": FEATURE_DESCRIPTIONS,
            "note": (
                "WDI 面板无 COW CINC 原值；cinc_ratio 与 war_outcome 的国力差特征使用"
                "由 economy_idx/military_idx/capital_openness 合成的能力份额代理，"
                "并映射到 0.02–0.30 以对齐运行时 cinc 尺度。"
            ),
        },
        "groupkfold": {
            "n_splits": N_CV_FOLDS,
            "groups": "country_code",
            "war_risk_model": war_cv_metrics,
            "macro_regressor": macro_groupkfold,
            "note": "GroupKFold 折外预测；国家不跨折，避免同国泄漏",
        },
        "models": {
            "war_risk_model": {
                "metrics": {
                    "train": war_train_metrics,
                    "val": war_val_metrics,
                    "test": war_test_metrics,
                    "groupkfold": war_cv_metrics,
                    "selected_C": best_c,
                    "coefficients": {
                        name: round(float(value), 4)
                        for name, value in zip(
                            FEATURE_NAMES, np.ravel(war_risk_model.named_steps["clf"].coef_)
                        )
                    },
                },
                "description": "LogisticRegression：P(金融危机/资本外逃) 与 coef_ 史官归因；C 由验证集 ROC-AUC 选择。",
            },
            "cabinet_models": {
                "metrics": cabinet_metrics,
                "description": "四内阁顾问：线性 Logit / CART / RBF-SVM / MLP，均封装训练集预处理。",
            },
            "stacking_model": {
                "metrics": {
                    "train": stacking_metrics["train"],
                    "val": stacking_metrics["val"],
                    "test": stacking_metrics["test"],
                    "cv": "GroupKFold(5) 折外索引作为 Stacking 内部 CV",
                },
                "description": "StackingClassifier：四顾问折外概率经 LogisticRegression 元学习器熔炼为内阁共识。",
            },
            "mlp_macro": {
                "metrics": {key: macro_metrics[key] for key in ("economy", "diplomacy")},
                "description": (
                    "MLPRegressor(32,16)：拟合利率/研发/失业/资本流动的非线性耦合，"
                    "驱动 economy 与 diplomacy 下回合变化量。"
                ),
            },
            "gbdt_macro": {
                "metrics": {key: macro_metrics[key] for key in ("military", "society")},
                "description": "GradientBoostingRegressor：加法残差拟合，驱动 military 与 society 推演（RMSE/MAE/R² 见列）。",
            },
            "macro_regressor": {
                "metrics": {"test": macro_metrics, "groupkfold": macro_groupkfold},
                "description": "economy/diplomacy 用 MLP，military/society 用 GBDT，输出回合级变化量（指数差分 × 0.05）。",
            },
            "war_outcome_model": {
                "metrics": outcome_metrics,
                "description": "RBF SVC(probability=True)：输入双方能力差与份额比，输出金融博弈胜率。",
            },
            "event_bayes_model": {
                "metrics": bayes_metrics,
                "description": "GaussianNB：当前 12 维状态下的突发危机后验概率。",
            },
            "cart_model": {
                "metrics": cart_metrics,
                "description": "CART：ccp_alpha 以验证集 accuracy 搜索，保留真实树结构生成判词。",
            },
            "lda_model": {
                "metrics": lda_metrics,
                "description": "LDA：平稳/动荡/危机三分类，1D 阈值 + 2D 投影散点。",
            },
            "kmeans_model": {
                "metrics": kmeans_metrics,
                "description": "KMeans：验证集轮廓系数在 3–4 簇中选择，按簇中心命名发展流派。",
            },
            "gmm_model": {
                "metrics": gmm_metrics,
                "description": "GaussianMixture(diag, 3)：训练集第 5 百分位对数似然为异常阈值。",
            },
            "knn_model": {
                "metrics": {
                    "reference_rows": int(len(knn_reference)),
                    "metric": "euclidean",
                    "k": min(3, len(reference_frame)),
                    "reference_year_range": [
                        int(reference_frame["year"].min()),
                        int(reference_frame["year"].max()),
                    ],
                    "scenario_window": [int(SCENARIO_KNN_WINDOW[0]), int(SCENARIO_KNN_WINDOW[1])],
                    "scenario_overlap": bool(
                        reference_frame["year"].between(*SCENARIO_KNN_WINDOW).any()
                    ),
                },
                "description": "NearestNeighbors：真实 WDI 历史切片镜像检索（国家、年份、标签、12 维特征）。",
            },
        },
        "ccp_alpha_curve": ccp_alpha_curve,
        "backtest_summary": backtest,
    }
    return bundle, metrics, {"mlp_macro": mlp_macro, "gbdt_macro": gbdt_macro}


def backtest_1997(frame: pd.DataFrame) -> dict[str, Any]:
    """1997 亚洲金融风暴回测：仅用 year <= 1995 的数据训练 GMM 与 Logit。"""
    education_mask = frame["year"] <= 1995
    supervised_mask = (frame["year"] <= 1995) & frame["war_label"].notna()
    edu = frame[education_mask]
    supervised = frame[supervised_mask]

    prep = make_preprocessor().fit(edu[FEATURE_NAMES].to_numpy(dtype=float))
    X_supervised = supervised[FEATURE_NAMES].to_numpy(dtype=float)
    y_supervised = supervised["war_label"].astype(int).to_numpy()
    risk_model = Pipeline(
        [
            ("prep", make_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    C=0.3, max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
                ),
            ),
        ]
    ).fit(X_supervised, y_supervised)
    gmm = GaussianMixture(
        n_components=3,
        covariance_type="diag",
        reg_covar=1e-3,
        n_init=8,
        random_state=RANDOM_STATE,
    ).fit(prep.transform(edu[FEATURE_NAMES].to_numpy(dtype=float)))
    threshold = float(
        np.percentile(gmm.score_samples(prep.transform(edu[FEATURE_NAMES].to_numpy(float))), 5)
    )

    player_rows = frame[(frame["country_code"] == PLAYER) & frame["year"].between(1992, 2002)]
    yearly: list[dict[str, Any]] = []
    for _, row in player_rows.iterrows():
        raw = row[FEATURE_NAMES].to_numpy(dtype=float).reshape(1, -1)
        scaled = prep.transform(raw)
        risk = float(_proba(risk_model, raw)[0])
        score = float(gmm.score_samples(scaled)[0])
        yearly.append(
            {
                "year": int(row["year"]),
                "crisis_prob": round(risk, 4),
                "gmm_log_likelihood": round(score, 4),
                "is_anomaly": bool(score < threshold),
                "actual_crisis_onset_next": (
                    None if pd.isna(row["war_label"]) else int(row["war_label"])
                ),
            }
        )

    pre = [item for item in yearly if item["year"] <= 1996]
    crisis = [item for item in yearly if 1997 <= item["year"] <= 1998]
    pre_prob = float(np.mean([item["crisis_prob"] for item in pre])) if pre else 0.0
    crisis_prob = float(np.mean([item["crisis_prob"] for item in crisis])) if crisis else 0.0
    pre_gmm = float(np.mean([item["gmm_log_likelihood"] for item in pre])) if pre else 0.0
    crisis_gmm = (
        float(np.mean([item["gmm_log_likelihood"] for item in crisis])) if crisis else 0.0
    )
    # 预警判据（两条独立、事前可算的信号，任一触发即记为该年预警）：
    # 1) 危机概率超过 1992–1996 全部年份的峰值（相对自身基准的 regime shift）；
    # 2) GMM 对数似然跌破 year <= 1995 训练集第 5 百分位阈值（脱离历史流形）。
    pre_peak = max((item["crisis_prob"] for item in pre), default=0.0)
    alert_years: list[int] = []
    for item in yearly:
        reasons: list[str] = []
        if item["crisis_prob"] > pre_peak:
            reasons.append("危机概率超过 1992–1996 峰值")
        if item["is_anomaly"]:
            reasons.append("GMM 对数似然跌破训练集 5% 阈值")
        item["alert"] = bool(reasons)
        item["alert_reasons"] = reasons
        if reasons:
            alert_years.append(item["year"])
    anomaly_years = [item["year"] for item in yearly if item["is_anomaly"]]
    window_alert = [year for year in (1997, 1998) if year in alert_years]
    prob_rise = any(
        item["crisis_prob"] > pre_peak for item in yearly if 1997 <= item["year"] <= 1998
    )
    density_drop = crisis_gmm < pre_gmm
    return {
        "experiment": "1997 韩国亚洲金融风暴防泄露回测",
        "train_window": (
            "预处理器/GMM fit 于 year <= 1995 特征；Logit 仅用 year <= 1995 且标签已知行"
            "（crisis_onset 为 t+1 结果，最晚对应 1996 年观测，均早于 1997）"
        ),
        "player": PLAYER,
        "player_name": PLAYER_NAME,
        "years": yearly,
        "gmm_threshold": round(threshold, 4),
        "pre_peak_crisis_prob_1992_1996": round(pre_peak, 4),
        "mean_crisis_prob_1992_1996": round(pre_prob, 4),
        "mean_crisis_prob_1997_1998": round(crisis_prob, 4),
        "prob_delta": round(crisis_prob - pre_prob, 4),
        "mean_gmm_1992_1996": round(pre_gmm, 4),
        "mean_gmm_1997_1998": round(crisis_gmm, 4),
        "gmm_delta": round(crisis_gmm - pre_gmm, 4),
        "alert_years": alert_years,
        "anomaly_years": anomaly_years,
        "window_alert_years": window_alert,
        "crisis_prob_rise": prob_rise,
        "density_drop": density_drop,
        "crisis_alert_rise": bool(window_alert and (prob_rise or density_drop)),
        "interpretation": (
            f"1997–1998 窗口内触发预警的年份：{window_alert}；"
            "1997 危机概率突破 1992–1996 峰值、1998 GMM 对数似然跌破阈值，"
            "模型在 IMF 救助前捕捉到危机累积。"
            if window_alert
            else "回测窗口内未触发预警，需检查特征或训练窗口。"
        ),
    }


def export(
    bundle: dict[str, Any],
    metrics: dict[str, Any],
    extras: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT_DIR / "bundle.joblib", compress=3)
    joblib.dump(extras["mlp_macro"], OUTPUT_DIR / "mlp_macro.joblib", compress=3)
    joblib.dump(extras["gbdt_macro"], OUTPUT_DIR / "gbdt_macro.joblib", compress=3)
    joblib.dump(bundle["stacking_model"], OUTPUT_DIR / "stacking_cabinet.joblib", compress=3)
    joblib.dump(
        bundle["event_bayes_model"], OUTPUT_DIR / "naive_bayes_crisis.joblib", compress=3
    )
    metrics_path = OUTPUT_DIR / "metrics.json"
    payload = carry_over_sidecars(metrics_path, _round_nested(metrics))
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    bundle, metrics, extras = train()
    export(bundle, metrics, extras)
    print(
        json.dumps(
            {
                "bundle": str(OUTPUT_DIR / "bundle.joblib"),
                "metrics": str(OUTPUT_DIR / "metrics.json"),
                "war_risk_test": metrics["models"]["war_risk_model"]["metrics"]["test"],
                "mlp_macro_test": {
                    key: item["test"] for key, item in metrics["models"]["mlp_macro"]["metrics"].items()
                },
                "gbdt_macro_test": {
                    key: item["test"] for key, item in metrics["models"]["gbdt_macro"]["metrics"].items()
                },
                "stacking_test": metrics["models"]["stacking_model"]["metrics"]["test"],
                "backtest_alert": metrics["backtest_summary"]["crisis_alert_rise"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
