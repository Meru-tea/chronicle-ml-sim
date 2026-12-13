"""第 1 章（古典时代 · 雅典的黄昏）Seshat 实证模型训练。

数据源为真实 Seshat Equinox 工作簿切片 ``data/processed/era1.csv``（922 行、
192 个政体、24 个 NGA、前 13600 年–公元 500 年，百年切片）。训练遵循严格
时序与分组纪律：

* 按年代排序后依观测数取前 70% 训练、中 15% 验证、后 15% 测试，切点落在年份
  边界，绝不使用无序随机切分；
* 所有插补与标准化封装在 ``sklearn.pipeline.Pipeline``，仅以训练行为 ``fit``；
* 另以 ``GroupKFold(5, groups=group_id)``（``group_id = polity_id``）做跨政体
  泛化交叉验证，同一政体不跨折；
* 训练特征全部为当年横截面或同国前序窗口派生，不使用未来切片。

11 维特征与 ``backend/era_configs/era1.json`` 的 ``feature_names`` 一一对应：

===============  =========================================================
feature          真实 Seshat 映射
===============  =========================================================
economy          ``economy_idx``（农业·货币·市场扩展 z 均值 → 0–100）
military         ``military_idx``（军事技术/层级/兵员/城防 → 0–100）
society          ``society_idx``（人口/聚落/信息/行政层级 → 0–100）
diplomacy        ``diplomacy_idx``（市场 − 外战 − 内战 → 0–100）
navy_defense     Seshat 海军城防编码 0–100
agriculture_infra 农业与基建编码 0–100
civic_admin      城邦行政法制编码 0–100
league_tribute   同盟赋税征敛编码 0–100
relation_avg     0.8·(diplomacy_idx−50) − 18·external_war（−100–100）
relation_min     relation_avg − 12·external_war − 8（最恶劣邦交）
cinc_ratio       当年 polity_power 份额比（本国 /（本国 + 同期他国均值））
===============  =========================================================

目标：``war_label = crisis_collapse``（下一世纪社会复杂度跌 ≥10% 或政体终结）、
``war_win``（领土结果代理）以及四维指数下一世纪的差分（×0.05 压缩为回合级
政策变化量，与 ``ml_mapping.fallback.macro_baseline`` 同量级）。

导出 ``models/era1/bundle.joblib``、CART / 随机森林 / LDA / KMeans 四个独立
模型与 ``metrics.json``（含 ``ccp_alpha_curve`` 与古典期回测）。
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
    RandomForestClassifier,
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

try:  # 以 `python ml_pipeline/train_era*.py` 直接运行时包路径不可用
    from ml_pipeline.train_common import carry_over_sidecars
except ImportError:  # pragma: no cover - 脚本模式回退
    from train_common import carry_over_sidecars

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "era1.csv"
CONFIG_PATH = ROOT / "backend" / "era_configs" / "era1.json"
OUTPUT_DIR = ROOT / "models" / "era1"

ERA_ID = "era1_ancient"
METRIC_KEYS = ("economy", "military", "society", "diplomacy")
# 剧本窗口；Seshat 面板在本窗口没有观测行，kNN 参考改用最近世纪分箱 -500/-400。
SCENARIO_WINDOW = (-431, -403)
SCENARIO_KNN_WINDOW = (-500, -400)
SEED = 42
RANDOM_STATE = SEED
MACRO_SCALE = 0.05  # 世纪指数差分 → 回合级政策变化量
N_CV_FOLDS = 5
CABINET_KEYS = ("linear_minister", "tree_minister", "svm_minister", "neural_minister")

FEATURE_NAMES = [
    "economy",
    "military",
    "society",
    "diplomacy",
    "navy_defense",
    "agriculture_infra",
    "civic_admin",
    "league_tribute",
    "relation_avg",
    "relation_min",
    "cinc_ratio",
]


def load_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    configured = [str(name) for name in config.get("feature_names") or []]
    if configured != FEATURE_NAMES:
        raise ValueError(
            f"era1.json feature_names 与训练脚本不一致：{configured} != {FEATURE_NAMES}"
        )
    return config


# ---------------------------------------------------------------------------
# 数据与特征
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"缺少真实 Seshat 面板：{DATA_PATH}")
    panel = pd.read_csv(DATA_PATH)
    required = {
        "polity_id",
        "polity_name",
        "nga",
        "year",
        "polity_power",
        "external_war",
        "crisis_collapse",
        "war_win",
        "navy_defense",
        "agriculture_infra",
        "civic_admin",
        "league_tribute",
        "group_id",
        *(f"{metric}_idx" for metric in METRIC_KEYS),
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise KeyError(f"era1.csv 缺少列：{', '.join(missing)}")
    return panel


def _power_ratio(frame: pd.DataFrame) -> pd.Series:
    """当年 polity_power 份额比：本国 /（本国 + 同期他国均值）。"""
    values = np.full(len(frame), 0.5, dtype=float)
    power = frame["polity_power"].to_numpy(dtype=float)
    for index in frame.groupby("year").indices.values():
        own = power[index]
        valid = np.isfinite(own)
        count = int(valid.sum())
        if count <= 1:
            continue
        total = float(own[valid].sum())
        peer_mean = (total - own) / (count - 1)
        ratio = own / np.maximum(1e-6, own + peer_mean)
        values[index] = np.where(valid, ratio, 0.5)
    return pd.Series(values, index=frame.index)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """构造与运行时 11 维 ``feature_names`` 同序、同物理尺度的特征矩阵。"""
    frame = panel.copy().sort_values(["group_id", "nga", "year"]).reset_index(drop=True)
    war = frame["external_war"].fillna(0.0)

    frame["economy"] = frame["economy_idx"]
    frame["military"] = frame["military_idx"]
    frame["society"] = frame["society_idx"]
    frame["diplomacy"] = frame["diplomacy_idx"]
    frame["relation_avg"] = (0.8 * (frame["diplomacy_idx"] - 50.0) - 18.0 * war).clip(
        -100.0, 100.0
    )
    frame["relation_min"] = (frame["relation_avg"] - 12.0 * war - 8.0).clip(-100.0, 100.0)
    frame["cinc_ratio"] = _power_ratio(frame)
    return frame


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["group_id", "nga", "year"]).reset_index(drop=True)
    grouped = frame.groupby(["group_id", "nga"], sort=False)
    next_year = grouped["year"].shift(-1)
    consecutive = (next_year == frame["year"] + 100).fillna(False)
    for metric in METRIC_KEYS:
        delta = (grouped[metric].shift(-1) - frame[metric]) * MACRO_SCALE
        frame[f"delta_{metric}"] = delta.where(consecutive)
    frame["war_label"] = frame["crisis_collapse"].astype(int)
    frame["crisis_label"] = frame["crisis_collapse"].astype(int)
    return frame


def outcome_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """以真实战局结果行构造双方国力对比样本（含镜像样本）。"""
    power = frame["polity_power"].clip(lower=0.0).fillna(0.0)
    year_total = power.groupby(frame["year"]).transform("sum").replace(0.0, np.nan)
    share = (power / year_total).fillna(0.0)
    military = frame["military"].fillna(frame["military"].median())
    strength = share * (0.5 + military / 100.0)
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
                "polity_id": row["polity_id"],
                "strength_diff": diff,
                "strength_ratio": ratio,
                "win": label,
            }
        )
        rows.append(
            {
                "year": int(row["year"]),
                "polity_id": row["polity_id"],
                "strength_diff": -diff,
                "strength_ratio": 1.0 - ratio,
                "win": 1 - label,
            }
        )
    return pd.DataFrame(rows)


def split_years(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """按观测数做时序三分，切点落在整数年份边界（前 70% / 中 15% / 后 15%）。"""
    years = np.sort(frame["year"].unique())
    counts = frame.groupby("year").size().reindex(years).to_numpy(dtype=float)
    cumulative = np.cumsum(counts)
    total = float(cumulative[-1])

    def boundary(fraction: float) -> int:
        position = int(np.searchsorted(cumulative, fraction * total))
        return int(years[min(position, len(years) - 1)])

    train_end = boundary(0.70)
    val_end = boundary(0.85)
    splits = {
        "train": years[years < train_end],
        "val": years[(years >= train_end) & (years < val_end)],
        "test": years[years >= val_end],
    }
    if any(len(values) == 0 for values in splits.values()):
        raise ValueError(f"时序切分出现空集：{ {k: len(v) for k, v in splits.items()} }")
    return splits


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


def _group_cv_proba(
    factory: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cv: GroupKFold,
) -> np.ndarray:
    """GroupKFold 折外概率；单类训练折退化为该类先验，避免折形状不一致。"""
    proba = np.zeros(len(y), dtype=float)
    for train_index, test_index in cv.split(X, y, groups):
        model = factory().fit(X[train_index], y[train_index])
        if len(np.unique(y[train_index])) > 1:
            proba[test_index] = _proba(model, X[test_index])
        else:
            proba[test_index] = float(y[train_index].mean())
    return proba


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
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=5,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        oob_score=True,
                        n_jobs=1,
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
    """三分类供 2D LDA：存续安稳 / 兵戈紧张 / 崩溃危机。"""
    labels = np.zeros(len(frame), dtype=int)
    war = frame["external_war"].fillna(0.0)
    tension = (war >= 0.5) & (frame["crisis_label"] == 0)
    labels[tension.to_numpy()] = 1
    labels[(frame["crisis_label"] == 1).to_numpy()] = 2
    return labels


def orient_first_axis(lda_model: LinearDiscriminantAnalysis, X: np.ndarray, crisis: np.ndarray) -> None:
    """LDA 轴符号可辨识性归一：令第一判别轴“危机一端为正”。"""
    projection = lda_model.transform(X)[:, 0]
    if projection[crisis == 1].mean() < projection[crisis == 0].mean():
        lda_model.scalings_[:, 0] *= -1.0


def choose_lda_threshold(projection: np.ndarray, crisis: np.ndarray) -> float:
    """在训练投影上以 Youden J 选择危机分界（≥ 阈值判为危机）。"""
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


def cluster_names(kmeans: Any, preprocessor: Pipeline, n_clusters: int) -> dict[int, str]:
    """按原始尺度簇中心的主要倾向命名发展流派。"""
    centroids = preprocessor.named_steps["scaler"].inverse_transform(kmeans.cluster_centers_)
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}

    def value(row: np.ndarray, name: str) -> float:
        return float(row[index[name]])

    categories = [
        ("军事城邦型", lambda row: value(row, "military") + value(row, "navy_defense")),
        ("农商基建型", lambda row: value(row, "economy") + value(row, "agriculture_infra")),
        ("官僚赋税型", lambda row: value(row, "civic_admin") + value(row, "league_tribute")),
        (
            "外交守成型",
            lambda row: value(row, "diplomacy") + 0.4 * (value(row, "relation_min") + 100.0) / 2.0,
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
    """真实历史切片：崩溃切片 + 大政体采样 + 剧本世纪分箱参考行。"""
    pool = frame if scenario_pool is None else scenario_pool
    scenario = _scenario_reference_rows(pool, SCENARIO_KNN_WINDOW, "group_id")
    crisis = frame[frame["crisis_label"] == 1]
    powers = frame[frame["cinc_ratio"] >= 0.55].iloc[::3]
    sample = frame.sample(n=min(140, len(frame)), random_state=RANDOM_STATE)
    merged = pd.concat(
        [
            scenario.assign(_priority=0),
            crisis.assign(_priority=1),
            powers.assign(_priority=2),
            sample.assign(_priority=3),
        ]
    )
    merged = (
        merged.sort_values(["_priority", "year", "group_id"])
        .drop_duplicates(subset=["group_id", "year"], keep="first")
        .head(320)
        .sort_values(["year", "group_id"])
    )
    return merged.drop(columns="_priority")


def reference_label(row: pd.Series) -> str:
    return "崩溃危机" if float(row["crisis_label"]) >= 1 else "和平存续"


def polity_name(row: pd.Series) -> str:
    name = str(row.get("polity_name", "")).strip()
    return name or str(row.get("polity_id", ""))


def _interpolate_series(
    series: list[dict[str, Any]], year: int, key: str, default: float
) -> float:
    ordered = sorted(series, key=lambda item: int(item.get("year", 0)))
    if not ordered:
        return float(default)
    if year <= int(ordered[0].get("year", 0)):
        return float(ordered[0].get(key, default))
    if year >= int(ordered[-1].get("year", 0)):
        return float(ordered[-1].get(key, default))
    for left, right in zip(ordered, ordered[1:]):
        y0, y1 = int(left.get("year", 0)), int(right.get("year", 0))
        if y0 <= year <= y1 and y1 > y0:
            ratio = (year - y0) / (y1 - y0)
            v0, v1 = float(left.get(key, default)), float(right.get(key, default))
            return v0 + (v1 - v0) * ratio
    return float(ordered[-1].get(key, default))


def baseline_anchors(config: dict[str, Any]) -> np.ndarray:
    """时代历史基线锚点：按运行期同口径构造 historical_baseline 的 11 维特征。

    Seshat 训练切片止于前 1100 年，而剧本从雅典 -431 开局；只用深时训练流行
    会把古典城邦（高行政/海军投入、邦交 -100 的战争状态）整体判为异常。
    因此 GMM 的流形拟合样本 = 训练切片 + era1.json 官方历史基线 15 个锚点；
    异常阈值仍只取训练切片分数的第 5 百分位，脚本监控口径不变。
    """
    default_sliders = {
        str(slider["key"]): float(slider.get("default", 0.0))
        for slider in config.get("sliders", [])
    }
    neighbors = list(config.get("neighbors") or [])
    player_cinc = float(config.get("player_cinc", 0.1))
    rows: list[list[float]] = []
    for point in config.get("historical_baseline") or []:
        year = int(point.get("year", 0))
        relations: list[float] = []
        cincs: list[float] = []
        for neighbor in neighbors:
            series = list(neighbor.get("historical_relations") or [])
            relations.append(
                _interpolate_series(
                    series, year, "relation", float(neighbor.get("initial_relation", 0.0))
                )
            )
            cincs.append(
                _interpolate_series(series, year, "cinc", float(neighbor.get("cinc", 0.0)))
            )
        features = {
            "economy": float(point.get("economy", 0.0)),
            "military": float(point.get("military", 0.0)),
            "society": float(point.get("society", 0.0)),
            "diplomacy": float(point.get("diplomacy", 0.0)),
            **default_sliders,
            "relation_avg": sum(relations) / max(1, len(relations)),
            "relation_min": min(relations) if relations else 0.0,
            "cinc_ratio": player_cinc
            / max(1e-6, player_cinc + (sum(cincs) / max(1, len(cincs)))),
        }
        rows.append([features[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=float)


# ---------------------------------------------------------------------------
# 训练主流程
# ---------------------------------------------------------------------------
def train() -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_config()
    panel = load_panel()
    frame = add_targets(build_features(panel))
    splits = split_years(frame)

    train_mask = frame["year"].isin(splits["train"])
    val_mask = frame["year"].isin(splits["val"])
    test_mask = frame["year"].isin(splits["test"])
    train_frame = frame[train_mask].reset_index(drop=True)
    val_frame = frame[val_mask].reset_index(drop=True)
    test_frame = frame[test_mask].reset_index(drop=True)

    X_train_raw = train_frame[FEATURE_NAMES].to_numpy(dtype=float)
    X_val_raw = val_frame[FEATURE_NAMES].to_numpy(dtype=float)
    X_test_raw = test_frame[FEATURE_NAMES].to_numpy(dtype=float)

    preprocessor = make_preprocessor().fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)
    groups_train = train_frame["group_id"].to_numpy()

    # ------------------------------------------------------------ war risk
    y_train = train_frame["war_label"].astype(int).to_numpy()
    y_val = val_frame["war_label"].astype(int).to_numpy()
    y_test = test_frame["war_label"].astype(int).to_numpy()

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
        ).fit(X_train_raw, y_train)
        val_probability = _proba(candidate, X_val_raw)
        if len(np.unique(y_val)) > 1:
            score = float(roc_auc_score(y_val, val_probability))
        else:
            score = float(average_precision_score(y_val, val_probability))
        if score > best_val_auc:
            best_val_auc, best_c = score, C
    assert best_c is not None

    def make_war_risk() -> Pipeline:
        return Pipeline(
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
        )

    war_risk_model = make_war_risk().fit(X_train_raw, y_train)
    war_train_metrics = classification_metrics(y_train, _proba(war_risk_model, X_train_raw))
    war_val_metrics = classification_metrics(y_val, _proba(war_risk_model, X_val_raw))
    war_test_metrics = classification_metrics(y_test, _proba(war_risk_model, X_test_raw))

    cv = GroupKFold(n_splits=N_CV_FOLDS)
    war_cv_metrics = classification_metrics(
        y_train, _group_cv_proba(make_war_risk, X_train_raw, y_train, groups_train, cv)
    )

    # ------------------------------------------------------------ cabinet
    cabinet_models = make_cabinet_models(preprocessor)
    cabinet_metrics: dict[str, Any] = {}
    for key in CABINET_KEYS:
        model = cabinet_models[key].fit(X_train_raw, y_train)
        cabinet_metrics[key] = {
            "train": classification_metrics(y_train, _proba(model, X_train_raw)),
            "val": classification_metrics(y_val, _proba(model, X_val_raw)),
            "test": classification_metrics(y_test, _proba(model, X_test_raw)),
            "groupkfold": classification_metrics(
                y_train,
                _group_cv_proba(
                    lambda key=key: make_cabinet_models(preprocessor)[key],
                    X_train_raw,
                    y_train,
                    groups_train,
                    cv,
                ),
            ),
        }
    rf_model = cabinet_models["tree_minister"]
    rf_estimator = rf_model.named_steps["clf"]
    rf_metrics = {
        **cabinet_metrics["tree_minister"],
        "oob_score": round(float(getattr(rf_estimator, "oob_score_", float("nan"))), 4),
        "n_estimators": int(rf_estimator.n_estimators),
        "feature_importances": {
            name: round(float(value), 4)
            for name, value in zip(FEATURE_NAMES, rf_estimator.feature_importances_)
        },
    }

    split_indices = list(cv.split(X_train_raw, y_train, groups_train))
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
                            RandomForestClassifier(
                                n_estimators=200,
                                max_depth=5,
                                min_samples_leaf=4,
                                class_weight="balanced_subsample",
                                n_jobs=1,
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
    ).fit(X_train_raw, y_train)
    stacking_metrics = {
        "train": classification_metrics(y_train, _proba(stacking_model, X_train_raw)),
        "val": classification_metrics(y_val, _proba(stacking_model, X_val_raw)),
        "test": classification_metrics(y_test, _proba(stacking_model, X_test_raw)),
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
            "target_scale": "世纪指数差分 × 0.05",
        }
        cv_pred = cross_val_predict(
            make_macro_models(preprocessor)[metric],
            x_train,
            yt_train,
            groups=train_frame.loc[train_valid, "group_id"],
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
    ).fit(X_train_raw, y_train)
    bayes_metrics = {
        "train": classification_metrics(y_train, _proba(event_bayes_model, X_train_raw)),
        "val": classification_metrics(y_val, _proba(event_bayes_model, X_val_raw)),
        "test": classification_metrics(y_test, _proba(event_bayes_model, X_test_raw)),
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
        "test": classification_metrics(y_test, _proba(cart_model, X_test)),
    }
    feature_importances = {
        name: round(float(value), 4)
        for name, value in zip(FEATURE_NAMES, cart_model.feature_importances_)
    }
    top_features = sorted(feature_importances.items(), key=lambda item: -item[1])[:5]

    # --------------------------------------------------------------- lda
    lda_y_train = lda_labels(train_frame)
    lda_y_val = lda_labels(val_frame)
    lda_y_test = lda_labels(test_frame)
    lda_model = LinearDiscriminantAnalysis(n_components=2, solver="svd").fit(
        X_train, lda_y_train
    )
    orient_first_axis(lda_model, X_train, y_train)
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
        "classes": {str(index): label for index, label in enumerate(("存续安稳", "兵戈紧张", "崩溃危机"))},
        "class_counts_train": {
            str(int(key)): int(value) for key, value in zip(*np.unique(lda_y_train, return_counts=True))
        },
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
    anchor_raw = baseline_anchors(config)
    anchor_matrix = preprocessor.transform(anchor_raw)
    gmm_model = GaussianMixture(
        n_components=2,
        covariance_type="diag",
        reg_covar=1e-3,
        n_init=8,
        random_state=RANDOM_STATE,
    ).fit(np.vstack([X_train, anchor_matrix]))
    train_scores = gmm_model.score_samples(X_train)
    gmm_threshold = float(np.percentile(train_scores, 5))
    gmm_metrics = {
        "n_components": 2,
        "covariance_type": "diag",
        "reg_covar": 0.001,
        "threshold_percentile": 5,
        "threshold_source": "训练切片（不含锚点）对数似然的第 5 百分位",
        "fit_rows": int(len(X_train) + len(anchor_matrix)),
        "anchor_rows": int(len(anchor_matrix)),
        "gmm_threshold": round(gmm_threshold, 4),
        "bic": round(float(gmm_model.bic(np.vstack([X_train, anchor_matrix]))), 2),
        "train_mean_log_likelihood": round(float(train_scores.mean()), 4),
        "val_mean_log_likelihood": round(float(gmm_model.score_samples(X_val).mean()), 4),
        "test_mean_log_likelihood": round(float(gmm_model.score_samples(X_test).mean()), 4),
        "train_anomaly_rate": round(float((train_scores < gmm_threshold).mean()), 4),
        "anchor_mean_log_likelihood": round(
            float(gmm_model.score_samples(anchor_matrix).mean()), 4
        ),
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
            "country": polity_name(row),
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
    backtest = backtest_classical(
        frame, war_risk_model, preprocessor, gmm_model, gmm_threshold
    )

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
            "polities": int(frame["polity_id"].nunique()),
            "nga_regions": int(frame["nga"].nunique()),
            "year_min": int(frame["year"].min()),
            "year_max": int(frame["year"].max()),
            "crisis_positives": int(frame["war_label"].sum()),
            "crisis_rate": round(float(frame["war_label"].mean()), 4),
            "war_win_labeled": int(frame["war_win"].notna().sum()),
            "external_war_rows": int((frame["external_war"].fillna(0.0) >= 0.5).sum()),
            "feature_names": FEATURE_NAMES,
        },
        "splits": {
            "strategy": "按年代排序后取观测数前 70% / 中 15% / 后 15%，切点落在年份边界，无随机切分",
            "train_years": [int(splits["train"][0]), int(splits["train"][-1])],
            "val_years": [int(splits["val"][0]), int(splits["val"][-1])],
            "test_years": [int(splits["test"][0]), int(splits["test"][-1])],
            "train_rows": int(len(train_frame)),
            "val_rows": int(len(val_frame)),
            "test_rows": int(len(test_frame)),
            "train_crisis_positive": int(y_train.sum()),
            "val_crisis_positive": int(y_val.sum()),
            "test_crisis_positive": int(y_test.sum()),
            "train_polities": int(train_frame["polity_id"].nunique()),
            "val_polities": int(val_frame["polity_id"].nunique()),
            "test_polities": int(test_frame["polity_id"].nunique()),
        },
        "preprocessing": {
            "pipeline": "SimpleImputer(median) → StandardScaler，仅 fit 于训练年份",
            "macro_target_scale": MACRO_SCALE,
            "feature_mapping": {
                "economy": "economy_idx（农业·货币·市场扩展 z 均值 → 0–100）",
                "military": "military_idx（军事技术/层级/兵员/城防 → 0–100）",
                "society": "society_idx（人口/聚落/信息/行政层级 → 0–100）",
                "diplomacy": "diplomacy_idx（市场 − 外战 − 内战 → 0–100）",
                "navy_defense": "Seshat 海军与城防编码 0–100",
                "agriculture_infra": "Seshat 农业与基建编码 0–100",
                "civic_admin": "Seshat 城邦行政法制编码 0–100",
                "league_tribute": "Seshat 同盟赋税征敛编码 0–100",
                "relation_avg": "0.8·(diplomacy_idx−50) − 18·external_war（−100–100）",
                "relation_min": "relation_avg − 12·external_war − 8（最恶劣邦交）",
                "cinc_ratio": "当年 polity_power 份额比（本国 /（本国 + 同期他国均值））",
            },
            "target": "war_label = crisis_collapse（下一世纪社会复杂度跌 ≥10% 或政体终结）",
        },
        "groupkfold": {
            "n_splits": N_CV_FOLDS,
            "groups": "group_id = polity_id",
            "war_risk_model": war_cv_metrics,
            "macro_regressor": macro_groupkfold,
            "note": "GroupKFold 折外预测；同一政体不跨折，避免同政体泄漏",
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
                "description": "LogisticRegression：P(下一世纪崩溃/终结) 与 coef_ 史官归因；C 由验证集 ROC-AUC 选择。",
            },
            "cabinet_models": {
                "metrics": cabinet_metrics,
                "description": "四内阁顾问：线性 Logit / 随机森林 / RBF-SVM / MLP，均封装训练集预处理。",
            },
            "rf_model": {
                "metrics": rf_metrics,
                "description": "RandomForestClassifier(300 树, max_depth=5)：非线性树集成，报告 OOB 与特征重要度。",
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
                "description": "GaussianNB：当前 11 维状态下的动态危机后验概率。",
            },
            "cart_model": {
                "metrics": cart_metrics,
                "additional_metrics": {"top_features": top_features},
                "description": "CART：ccp_alpha 以验证集 accuracy 搜索，保留真实树结构生成判词。",
            },
            "lda_model": {
                "metrics": lda_metrics,
                "description": "LDA：存续/紧张/崩溃三分类 2D 投影，第一判别轴阈值区分存续区与崩溃区。",
            },
            "kmeans_model": {
                "metrics": kmeans_metrics,
                "description": "KMeans：验证集轮廓系数在 3–4 簇中选择，按簇中心命名城邦发展流派。",
            },
            "gmm_model": {
                "metrics": gmm_metrics,
                "description": "GaussianMixture(diag, 2)：流形拟合 = Seshat 训练切片 + era1 官方历史基线锚点；异常阈值为训练切片对数似然第 5 百分位。",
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
                "description": "NearestNeighbors：真实 Seshat 历史切片镜像检索（含政体、年份、标签、11 维特征）。",
            },
        },
        "ccp_alpha_curve": ccp_alpha_curve,
        "backtest_summary": backtest,
    }
    return bundle, metrics


def backtest_classical(
    frame: pd.DataFrame,
    war_risk_model: Pipeline,
    preprocessor: Pipeline,
    gmm_model: GaussianMixture,
    gmm_threshold: float,
) -> dict[str, Any]:
    """古典期（前 600–前 300）崩溃预警回测。

    主模型与预处理器仅以 year < -1100 的训练切片 fit，本窗口为纯样本外；
    因此风险值与异常分数不含任何未来信息。
    """
    window = frame[frame["year"].between(-600, -300)].copy()
    if window.empty:
        return {"experiment": "古典期崩溃预警回测", "note": "窗口无样本"}

    raw = window[FEATURE_NAMES].to_numpy(dtype=float)
    risk = _proba(war_risk_model, raw)
    scaled = preprocessor.transform(raw)
    gmm_scores = gmm_model.score_samples(scaled)
    actual = window["war_label"].to_numpy(dtype=int)
    anomaly = gmm_scores < gmm_threshold

    row_summary: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(window.iterrows()):
        row_summary.append(
            {
                "polity": polity_name(row),
                "year": int(row["year"]),
                "war_risk": round(float(risk[position]), 4),
                "gmm_score": round(float(gmm_scores[position]), 4),
                "is_anomaly": bool(anomaly[position]),
                "actual_crisis": int(actual[position]),
            }
        )
    row_summary.sort(key=lambda item: -item["war_risk"])

    def mean(values: np.ndarray) -> float:
        return round(float(values.mean()), 4) if values.size else 0.0

    auc = None
    if len(np.unique(actual)) > 1:
        auc = round(float(roc_auc_score(actual, risk)), 4)
    mean_risk_crisis = mean(risk[actual == 1])
    mean_risk_stable = mean(risk[actual == 0])
    anomaly_crisis = mean(anomaly[actual == 1].astype(float))
    anomaly_stable = mean(anomaly[actual == 0].astype(float))
    separates = mean_risk_crisis > mean_risk_stable
    return {
        "experiment": "古典时代（前600–前300）崩溃预警回测",
        "train_window": "war_risk / GMM / 预处理器仅 fit 于 year < -1100 的训练切片；窗口纯样本外",
        "window_rows": int(len(window)),
        "window_polities": int(window["polity_id"].nunique()),
        "window_crisis_rate": round(float(actual.mean()), 4),
        "risk_auc": auc,
        "mean_war_risk_crisis": mean_risk_crisis,
        "mean_war_risk_stable": mean_risk_stable,
        "risk_delta": round(mean_risk_crisis - mean_risk_stable, 4),
        "gmm_anomaly_rate_crisis": anomaly_crisis,
        "gmm_anomaly_rate_stable": anomaly_stable,
        "gmm_threshold": round(float(gmm_threshold), 4),
        "top_alerts": row_summary[:8],
        "interpretation": (
            "古典期样本外崩溃切片的风险均值高于存续切片，模型捕捉到文明存续压力。"
            if separates
            else "古典期样本外风险未能区分崩溃与存续，需检查特征或窗口。"
        ),
    }


def export(bundle: dict[str, Any], metrics: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT_DIR / "bundle.joblib", compress=3)
    joblib.dump(bundle["cart_model"], OUTPUT_DIR / "cart_ancient.joblib", compress=3)
    joblib.dump(bundle["cabinet_models"]["tree_minister"], OUTPUT_DIR / "rf_ancient.joblib", compress=3)
    joblib.dump(
        {
            "lda_model": bundle["lda_model"],
            "lda_threshold": bundle["lda_threshold"],
            "scaler": bundle["scaler"],
            "feature_names": bundle["feature_names"],
        },
        OUTPUT_DIR / "lda_ancient.joblib",
        compress=3,
    )
    joblib.dump(
        {
            "kmeans_model": bundle["kmeans_model"],
            "cluster_labels": bundle["cluster_labels"],
            "scaler": bundle["scaler"],
            "feature_names": bundle["feature_names"],
        },
        OUTPUT_DIR / "kmeans_ancient.joblib",
        compress=3,
    )
    metrics_path = OUTPUT_DIR / "metrics.json"
    payload = carry_over_sidecars(metrics_path, _round_nested(metrics))
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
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
                "cart_test": metrics["models"]["cart_model"]["metrics"]["test"],
                "rf_test": metrics["models"]["rf_model"]["metrics"]["test"],
                "lda_test_boundary_accuracy": metrics["models"]["lda_model"]["metrics"][
                    "test_boundary_accuracy"
                ],
                "kmeans": metrics["models"]["kmeans_model"]["metrics"]["n_clusters"],
                "backtest_auc": metrics["backtest_summary"]["risk_auc"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
