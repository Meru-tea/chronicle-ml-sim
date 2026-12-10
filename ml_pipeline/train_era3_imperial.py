"""第 3 章（近代列强 · 1905–1918）模型训练与 1914 历史回测。

数据源为真实 COW 面板 ``data/processed/era3.csv``（1870–1939，25 国）。训练遵循
严格时序与分组纪律：

* 前 70% 年份训练、中间 15% 验证、最后 15% 测试，绝不使用无序随机切分；
* 所有插补与标准化封装在 ``sklearn.pipeline.Pipeline``，仅在训练年份 ``fit``；
* 另以 ``GroupKFold(5, groups=country_code)`` 做跨国泛化交叉验证。

12 维特征与 ``backend/era_configs/era3.json`` 的 ``feature_names`` 一一对应，
均由同国历史前序（expanding 统计）或当年横截面构造，不使用未来信息：

===============  =========================================================
feature          真实 COW 映射
===============  =========================================================
economy          ``economy_idx``（同国扩展窗口 GDP 增长 z 分数 → 0–100）
military         ``military_idx``（军费/人口负担 z 分数 → 0–100）
society          ``society_idx``（城市人口/总人口增长 z 分数 → 0–100）
diplomacy        ``diplomacy_idx``（联盟 − 敌对 z 分数 → 0–100）
mobilization     同国 ``milper_ratio`` 扩展百分位（0–100）
navy_budget      同国 ``milex_ratio`` 扩展百分位（0–100）
industry         同国 ``log1p(irst)`` 扩展 z 分数 → 0–100
rd_arms          同国 ``irst_growth`` 扩展百分位（0–100）
tax              ``upop_ratio / 0.26 × 100``（城市化税基，截断 0–100）
relation_avg     0.5·(diplomacy_idx−50) − 8·mid_hostility + 2·alliance_count
relation_min     relation_avg − 10·mid_hostility − 5（最恶劣邦交）
                 mid_hostility 为 0/1 争端正进行指示，不含争端结束才知的最终 hostlev
cinc_ratio       当年国力前 8 强中除本国均值作对手基准的份额比
===============  =========================================================

目标：``war_onset_next``（下一年的 MID hostlev=5 开战）、``war_win``（战局胜负）
以及四维指数下一年的差分。为匹配 14 回合状态机的变化幅度，宏观差分按 0.05
压缩为“回合级政策变化量”（与 ``ml_mapping.fallback.macro_baseline`` 同量级）。

导出 ``models/era3/bundle.joblib``、六个轻量独立模型与 ``metrics.json``。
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
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    StackingClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "era3.csv"
CONFIG_PATH = ROOT / "backend" / "era_configs" / "era3.json"
OUTPUT_DIR = ROOT / "models" / "era3"

ERA_ID = "era3_imperial"
PLAYER = "DEU"
METRIC_KEYS = ("economy", "military", "society", "diplomacy")
SCENARIO_WINDOW = (1905, 1918)
SCENARIO_KNN_WINDOW = (1905, 1918)
SEED = 42
RANDOM_STATE = SEED
MACRO_SCALE = 0.05  # 年度指数差分 → 回合级政策变化量
TAX_SCALE = 0.26  # 城市化税基上限（upop_ratio 的物理上界近似）
N_CV_FOLDS = 5
CABINET_KEYS = ("linear_minister", "tree_minister", "svm_minister", "neural_minister")

FEATURE_NAMES = [
    "economy",
    "military",
    "society",
    "diplomacy",
    "mobilization",
    "navy_budget",
    "industry",
    "rd_arms",
    "tax",
    "relation_avg",
    "relation_min",
    "cinc_ratio",
]

FEATURE_DESCRIPTIONS = {
    "economy": "economy_idx：同国 GDP 增长扩展 z 分数映射 0–100",
    "military": "military_idx：军费/人口负担扩展 z 分数映射 0–100",
    "society": "society_idx：城市人口与总人口增长扩展 z 分数映射 0–100",
    "diplomacy": "diplomacy_idx：联盟减敌对扩展 z 分数映射 0–100",
    "mobilization": "同国 milper_ratio 扩展百分位（0–100）",
    "navy_budget": "同国 milex_ratio 扩展百分位（0–100）",
    "industry": "同国 log1p(irst) 扩展 z 分数映射 0–100",
    "rd_arms": "同国 irst_growth 扩展百分位（0–100）",
    "tax": f"upop_ratio / {TAX_SCALE:g} × 100，截断 0–100",
    "relation_avg": "0.5·(diplomacy_idx−50) − 8·mid_hostility + 2·alliance_count（mid_hostility 为 0/1 争端正进行指示）",
    "relation_min": "relation_avg − 10·mid_hostility − 5（最恶劣邦交）",
    "cinc_ratio": "本国 cinc / (本国 cinc + 当年前 8 强他国均值 cinc)",
}


# ---------------------------------------------------------------------------
# 数据与特征
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"缺少真实 COW 面板：{DATA_PATH}")
    panel = pd.read_csv(DATA_PATH)
    required = {
        "country_code",
        "year",
        "cinc",
        "milex_ratio",
        "milper_ratio",
        "irst",
        "irst_growth",
        "upop_ratio",
        "alliance_count",
        "mid_hostility",
        "mid_participation",
        "war_onset_next",
        "war_win",
        *(f"{metric}_idx" for metric in METRIC_KEYS),
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise KeyError(f"era3.csv 缺少列：{', '.join(missing)}")
    return panel.sort_values(["country_code", "year"]).reset_index(drop=True)


def _expanding_rank(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口百分位；t 年只使用 ≤t 的观测。"""
    return series.expanding(min_periods=min_periods).rank(pct=True) * 100.0


def _expanding_index(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口 z 分数 → 0–100（±3σ 截尾），t 年只使用 ≤t 的观测。"""
    expanding = series.expanding(min_periods=min_periods)
    mean = expanding.mean()
    std = expanding.std(ddof=1).replace(0.0, np.nan)
    z = ((series - mean) / std).clip(-3.0, 3.0)
    return 50.0 + 50.0 * z / 3.0


def _cinc_ratio(panel: pd.DataFrame) -> pd.Series:
    """当年国力前 8 强（剔除本国）均值作对手基准的份额比。"""
    ratio = np.full(len(panel), np.nan)
    for _, index in panel.groupby("year").indices.items():
        block = panel.iloc[index]
        own = block["cinc"].to_numpy(dtype=float)
        top = block.nlargest(8, "cinc")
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


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """构造与运行时 12 维 ``feature_names`` 同序、同物理尺度的特征矩阵。"""
    frame = panel.copy()
    frame = frame.sort_values(["country_code", "year"]).reset_index(drop=True)
    grouped = frame.groupby("country_code", sort=False)

    frame["economy"] = frame["economy_idx"]
    frame["military"] = frame["military_idx"]
    frame["society"] = frame["society_idx"]
    frame["diplomacy"] = frame["diplomacy_idx"]
    frame["mobilization"] = grouped["milper_ratio"].transform(_expanding_rank).fillna(50.0)
    frame["navy_budget"] = grouped["milex_ratio"].transform(_expanding_rank).fillna(50.0)
    frame["industry"] = grouped["irst"].transform(
        lambda series: _expanding_index(np.log1p(series))
    ).fillna(50.0)
    frame["rd_arms"] = grouped["irst_growth"].transform(_expanding_rank).fillna(50.0)
    frame["tax"] = (frame["upop_ratio"] / TAX_SCALE * 100.0).clip(0.0, 100.0)
    frame["relation_avg"] = (
        0.5 * (frame["diplomacy_idx"] - 50.0)
        - 8.0 * frame["mid_hostility"]
        + 2.0 * frame["alliance_count"]
    ).clip(-100.0, 100.0)
    frame["relation_min"] = (
        frame["relation_avg"] - 10.0 * frame["mid_hostility"] - 5.0
    ).clip(-100.0, 100.0)
    frame["cinc_ratio"] = _cinc_ratio(frame)
    return frame


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["country_code", "year"]).reset_index(drop=True)
    grouped = frame.groupby("country_code", sort=False)
    next_year = grouped["year"].shift(-1)
    consecutive = (next_year == frame["year"] + 1).fillna(False)
    for metric in METRIC_KEYS:
        delta = (grouped[metric].shift(-1) - frame[metric]) * MACRO_SCALE
        frame[f"delta_{metric}"] = delta.where(consecutive)
    frame["war_label"] = frame["war_onset_next"]
    # 危机标签只看次年是否开战（标签本身）；不得再用争端结束才知的最终 hostlev。
    frame["crisis_label"] = (frame["war_onset_next"] == 1).astype(int)
    return frame


def outcome_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """用真实战局胜负行构造双方国力对比样本（含镜像样本）。"""
    strength = frame["cinc"] * (0.5 + frame["military"] / 100.0)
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
                        C=0.5, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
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
                        min_samples_leaf=8,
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
                        C=0.1,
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
                        hidden_layer_sizes=(16,),
                        alpha=0.1,
                        learning_rate_init=1e-3,
                        max_iter=800,
                        early_stopping=True,
                        n_iter_no_change=25,
                        validation_fraction=0.15,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def make_macro_models(preprocessor: Pipeline) -> dict[str, Pipeline]:
    estimators = {
        "economy": Ridge(alpha=3.0),
        "military": GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
        "society": AdaBoostRegressor(
            n_estimators=120,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
        "diplomacy": SVR(kernel="rbf", C=1.0, epsilon=0.05, gamma="scale"),
    }
    return {
        metric: Pipeline([("prep", clone(preprocessor)), ("reg", estimator)])
        for metric, estimator in estimators.items()
    }


def lda_labels(frame: pd.DataFrame) -> np.ndarray:
    """三分类供 2D LDA：和平演进 / 紧张对峙 / 大战危机。"""
    labels = np.zeros(len(frame), dtype=int)
    tension = (frame["mid_participation"] >= 1) & (frame["crisis_label"] == 0)
    labels[tension.to_numpy()] = 1
    labels[(frame["crisis_label"] == 1).to_numpy()] = 2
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
        min_samples_leaf=8,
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
            min_samples_leaf=8,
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
        ("军国扩张型", lambda row: value(row, "military") + value(row, "mobilization")),
        ("工业科技型", lambda row: value(row, "industry") + value(row, "rd_arms")),
        ("民生福利型", lambda row: value(row, "tax") + 0.4 * value(row, "society")),
        ("均势守成型", lambda row: 100.0 - abs(value(row, "economy") - 55.0)),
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
    """真实历史切片：全部开战年 + 大国定期采样 + 剧本窗口参考行。"""
    pool = frame if scenario_pool is None else scenario_pool
    scenario = _scenario_reference_rows(pool, SCENARIO_KNN_WINDOW, "country_code")
    crisis = frame[frame["war_onset_next"] == 1]
    powers = frame[frame["cinc_ratio"] >= 0.40].iloc[::3]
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
    return "大战危机" if float(row["crisis_label"]) >= 1 else "和平演进"


def country_name(row: pd.Series) -> str:
    name = str(row.get("country_name", "")).strip()
    return name or str(row["country_code"])


# ---------------------------------------------------------------------------
# 训练主流程
# ---------------------------------------------------------------------------
def train() -> tuple[dict[str, Any], dict[str, Any]]:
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

    # ------------------------------------------------------------ war risk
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
                        max_iter=2000,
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
                    max_iter=2000,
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
                        max_iter=2000,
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
            "groupkfold": classification_metrics(
                y_train, _proba(cabinet_models[key], Xr_train)
            ),
        }
    # GroupKFold 指标重新按折外预测计算，避免把训练拟合度误报为泛化。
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
                                max_iter=1000,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "tree",
                            DecisionTreeClassifier(
                                max_depth=3,
                                min_samples_leaf=8,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "svm",
                            SVC(
                                kernel="rbf",
                                probability=True,
                                C=0.1,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "neural",
                            MLPClassifier(
                                hidden_layer_sizes=(16,),
                                alpha=0.1,
                                max_iter=500,
                                early_stopping=True,
                                n_iter_no_change=20,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ],
                    final_estimator=LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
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
        params = {
            "x_train": train_frame.loc[train_valid, FEATURE_NAMES].to_numpy(dtype=float),
            "x_val": val_frame.loc[val_valid, FEATURE_NAMES].to_numpy(dtype=float),
            "x_test": test_frame.loc[test_valid, FEATURE_NAMES].to_numpy(dtype=float),
        }
        macro_models[metric].fit(params["x_train"], yt_train)
        macro_metrics[metric] = {
            "train": regression_metrics(yt_train, macro_models[metric].predict(params["x_train"])),
            "val": regression_metrics(yt_val, macro_models[metric].predict(params["x_val"])),
            "test": regression_metrics(yt_test, macro_models[metric].predict(params["x_test"])),
            "target_scale": "年度指数差分 × 0.05",
        }
        cv_pred = cross_val_predict(
            make_macro_models(preprocessor)[metric],
            params["x_train"],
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
        "samples": {"train": int(len(pair_train)), "val": int(len(pair_val)), "test": int(len(pair_test))},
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
    ccp_alpha_curve, best_alpha = prune_curve(X_train, y_train, X_val, y_val)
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
    cart_metrics = {
        "alpha": round(float(best_alpha), 6),
        "leaves": int(cart_model.get_n_leaves()),
        "depth": int(cart_model.get_depth()),
        "train": classification_metrics(y_train, _proba(cart_model, X_train)),
        "val": classification_metrics(y_val, _proba(cart_model, X_val)),
        "test": classification_metrics(
            y_test, _proba(cart_model, preprocessor.transform(Xr_test))
        ),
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
    backtest = backtest_1914(frame)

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
            "rows": int(len(frame)),
            "countries": int(frame["country_code"].nunique()),
            "year_min": int(frame["year"].min()),
            "year_max": int(frame["year"].max()),
            "war_onset_positives": int(frame["war_label"].fillna(0).sum()),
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
            "train_war_positive": int(y_train.sum()),
            "val_war_positive": int(y_val.sum()),
            "test_war_positive": int(y_test.sum()),
        },
        "preprocessing": {
            "pipeline": "SimpleImputer(median) → StandardScaler，仅 fit 于训练年份",
            "macro_target_scale": MACRO_SCALE,
            "tax_scale": TAX_SCALE,
            "feature_mapping": FEATURE_DESCRIPTIONS,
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
                "description": "LogisticRegression：P(开战) 与 coef_ 史官归因；C 由验证集 ROC-AUC 选择。",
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
                "description": "StackingClassifier：四顾问折外概率经 LogisticRegression 元学习器熔炼。",
            },
            "macro_regressor": {
                "metrics": {
                    "test": macro_metrics,
                    "groupkfold": macro_groupkfold,
                },
                "description": "Ridge(经济) / GradientBoosting(军备) / AdaBoost(社会) / SVR(外交) 输出回合级变化量。",
            },
            "war_outcome_model": {
                "metrics": outcome_metrics,
                "description": "RBF SVC(probability=True)：输入双方国力差与份额比，输出战局胜率。",
            },
            "event_bayes_model": {
                "metrics": bayes_metrics,
                "description": "GaussianNB：当前 12 维状态下的动态危机后验概率。",
            },
            "cart_model": {
                "metrics": cart_metrics,
                "description": "CART：ccp_alpha 以验证集 accuracy 搜索，保留真实树结构生成判词。",
            },
            "lda_model": {
                "metrics": lda_metrics,
                "description": "LDA：和平/紧张/危机三分类，1D 阈值 + 2D 投影散点。",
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
                "description": "NearestNeighbors：真实历史切片镜像检索（含国家、年份、标签、12 维特征）。",
            },
        },
        "ccp_alpha_curve": ccp_alpha_curve,
        "backtest_summary": backtest,
    }
    return bundle, metrics


def backtest_1914(frame: pd.DataFrame) -> dict[str, Any]:
    """1905–1914 德意志帝国回测：仅用 year <= 1910 的数据训练 GMM 与 Logit。"""
    education_mask = frame["year"] <= 1910
    supervised_mask = frame["year"] <= 1909  # 标签 war_onset_next 落在 ≤1910
    edu = frame[education_mask]
    supervised = frame[supervised_mask & frame["war_label"].notna()]

    prep = make_preprocessor().fit(edu[FEATURE_NAMES].to_numpy(dtype=float))
    X_supervised = supervised[FEATURE_NAMES].to_numpy(dtype=float)
    y_supervised = supervised["war_label"].astype(int).to_numpy()
    risk_model = Pipeline(
        [
            ("prep", make_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    C=0.3, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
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
    threshold = float(np.percentile(gmm.score_samples(prep.transform(edu[FEATURE_NAMES].to_numpy(float))), 5))

    player_rows = frame[(frame["country_code"] == PLAYER) & frame["year"].between(1905, 1914)]
    yearly: list[dict[str, Any]] = []
    for _, row in player_rows.iterrows():
        raw = row[FEATURE_NAMES].to_numpy(dtype=float).reshape(1, -1)
        scaled = prep.transform(raw)
        risk = float(_proba(risk_model, raw)[0])
        score = float(gmm.score_samples(scaled)[0])
        yearly.append(
            {
                "year": int(row["year"]),
                "war_risk": round(risk, 4),
                "gmm_score": round(score, 4),
                "is_anomaly": bool(score < threshold),
                "actual_war_onset_next": (
                    None if pd.isna(row["war_label"]) else int(row["war_label"])
                ),
            }
        )

    early = [item for item in yearly if item["year"] <= 1911]
    crisis = [item for item in yearly if item["year"] >= 1912]
    early_risk = float(np.mean([item["war_risk"] for item in early])) if early else 0.0
    crisis_risk = float(np.mean([item["war_risk"] for item in crisis])) if crisis else 0.0
    early_gmm = float(np.mean([item["gmm_score"] for item in early])) if early else 0.0
    crisis_gmm = float(np.mean([item["gmm_score"] for item in crisis])) if crisis else 0.0
    rise = crisis_risk > early_risk
    density_drop = crisis_gmm < early_gmm
    return {
        "experiment": "1914 德意志帝国防泄露回测",
        "train_window": "GMM/预处理器 fit 于 year <= 1910；Logit 标签行 year <= 1909（标签落在 <=1910）",
        "player": PLAYER,
        "player_name": "德意志帝国",
        "years": yearly,
        "gmm_threshold": round(threshold, 4),
        "mean_war_risk_1905_1911": round(early_risk, 4),
        "mean_war_risk_1912_1914": round(crisis_risk, 4),
        "risk_delta": round(crisis_risk - early_risk, 4),
        "mean_gmm_score_1905_1911": round(early_gmm, 4),
        "mean_gmm_score_1912_1914": round(crisis_gmm, 4),
        "gmm_delta": round(crisis_gmm - early_gmm, 4),
        "crisis_alert_rise": bool(rise and density_drop),
        "interpretation": (
            "1912–1914 平均开战概率上升且政策密度下降，模型在萨拉热窝前捕捉到危机累积。"
            if rise and density_drop
            else "回测未同时出现开战概率上升与政策密度下降，需检查特征或窗口。"
        ),
    }


def _carry_over_sidecars(metrics: dict[str, Any]) -> dict[str, Any]:
    """保留 ``ml_pipeline/train_combat_v3`` 写入的侧栏。

    本脚本不生成 ``war_outcome_model_v3`` / ``ncp_weights``，但会整体覆盖
    ``metrics.json``；这两个块描述的 ``bundle_v3.joblib`` 并未在此重训，
    因此必须原样保留，否则 base 重训会静默丢掉战争结果模型与 NCP 权重的记录。
    """
    path = OUTPUT_DIR / "metrics.json"
    if not path.exists():
        return metrics
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return metrics
    for key in ("war_outcome_model_v3", "ncp_weights"):
        if key not in metrics and key in existing:
            metrics[key] = existing[key]
    return metrics


def export(bundle: dict[str, Any], metrics: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT_DIR / "bundle.joblib", compress=3)
    joblib.dump(bundle["war_risk_model"], OUTPUT_DIR / "logistic_war.joblib", compress=3)
    joblib.dump(bundle["war_outcome_model"], OUTPUT_DIR / "svm_outcome.joblib", compress=3)
    joblib.dump(bundle["macro_regressor"]["society"], OUTPUT_DIR / "adaboost_macro.joblib", compress=3)
    joblib.dump(bundle["stacking_model"], OUTPUT_DIR / "stacking_cabinet.joblib", compress=3)
    joblib.dump(
        {
            "gmm_model": bundle["gmm_model"],
            "gmm_threshold": bundle["gmm_threshold"],
            "scaler": bundle["scaler"],
            "feature_names": bundle["feature_names"],
        },
        OUTPUT_DIR / "gmm_anomaly.joblib",
        compress=3,
    )
    joblib.dump(
        {
            "knn_model": bundle["knn_model"],
            "knn_reference": bundle["knn_reference"],
            "scaler": bundle["scaler"],
            "feature_names": bundle["feature_names"],
        },
        OUTPUT_DIR / "knn_mirror.joblib",
        compress=3,
    )
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(
            _carry_over_sidecars(_round_nested(metrics)),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    bundle, metrics = train()
    export(bundle, metrics)
    print(
        json.dumps(
            {
                "bundle": str(OUTPUT_DIR / "bundle.joblib"),
                "metrics": str(OUTPUT_DIR / "metrics.json"),
                "war_risk_test": metrics["models"]["war_risk_model"]["metrics"]["test"],
                "stacking_test": metrics["models"]["stacking_model"]["metrics"]["test"],
                "backtest_rise": metrics["backtest_summary"]["crisis_alert_rise"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
