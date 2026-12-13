"""第 2 章（中世纪与文艺复兴 · 1348–1378）模型训练与黑死病回测。

数据源为真实 Maddison 2023 + Seshat 面板 ``data/processed/era2.csv``
（1000–1700，12 国）。训练遵循严格时序与分组纪律：

* 前 70% 年份训练、中间 15% 验证、最后 15% 测试，绝不使用无序随机切分；
* 所有插补与标准化封装在 ``sklearn.pipeline.Pipeline``，仅在训练年份 ``fit``；
* 另以 ``GroupKFold(5, groups=country_code)`` 做跨国泛化交叉验证。

11 维特征与 ``backend/era_configs/era2.json`` 的 ``feature_names`` 一一对应，
运行期由 ``state_metrics`` + 4 个政策滑块 + 邻国邦交/国力构造，训练期用同尺度
历史代理构造：

=================  =========================================================
feature            真实 Maddison / Seshat 映射
=================  =========================================================
economy            ``economy_idx``（人均 GDP 增长与水平扩展 z 分数 → 0–100）
military           ``military_idx``（总产出 gdppc×pop 对数扩展 z 分数 → 0–100）
society            ``society_idx``（人口增长与人均 GDP 扩展 z 分数 → 0–100）
diplomacy          ``diplomacy_idx``（增长波动率反向 z 分数 → 0–100）
overseas_trade     Seshat 商路代理的同国扩展 z 分数（0–100）
public_health      Seshat 公共卫生代理的同国扩展 z 分数（0–100）
guild_tax          Seshat 行会/盐税代理的同国扩展 z 分数（0–100）
fleet_academy      Seshat 海军/学术代理的同国扩展 z 分数（0–100）
relation_avg       2·(diplomacy_idx − 50)，截断 −100–100
relation_min       relation_avg − 15·(1 − diplomacy_idx/100) − 5
cinc_ratio         本国总产出 / (本国总产出 + 当年他国平均总产出)
=================  =========================================================

目标：``crisis_event``（下一年人均 GDP 增速 ≤ −2%，作为开战/经济危机风险标签）、
``war_win``（Seshat 外部战争与下一世纪疆域结果）以及四维指数下一年的差分。
差分按 ``MACRO_SCALE = 0.05`` 压缩为“回合级政策变化量”，与
``ml_mapping.fallback.macro_baseline`` 同量级。

第 2 章招牌算法：RBF SVR 经济复苏轨迹回归（``svr_recovery.joblib``）、
Ridge 线性基准（``ridge_baseline.joblib``）、KMeans 商贸繁荣层级
（``kmeans_trade.joblib``）与 GMM 黑天鹅异常检测（``gmm_anomaly.joblib``）。

导出 ``models/era2/bundle.joblib``、四个招牌独立模型与 ``metrics.json``。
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

try:  # 以 `python ml_pipeline/train_era*.py` 直接运行时包路径不可用
    from ml_pipeline.train_common import carry_over_sidecars
except ImportError:  # pragma: no cover - 脚本模式回退
    from train_common import carry_over_sidecars

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "era2.csv"
CONFIG_PATH = ROOT / "backend" / "era_configs" / "era2.json"
OUTPUT_DIR = ROOT / "models" / "era2"

ERA_ID = "era2_renaissance"
PLAYER = "VEN"
METRIC_KEYS = ("economy", "military", "society", "diplomacy")
SCENARIO_WINDOW = (1348, 1376)
SCENARIO_KNN_WINDOW = (1348, 1376)
SEED = 42
RANDOM_STATE = SEED
MACRO_SCALE = 0.05  # 年度指数差分 → 回合级政策变化量
N_CV_FOLDS = 5
CABINET_KEYS = ("linear_minister", "tree_minister", "svm_minister", "neural_minister")

FEATURE_NAMES = [
    "economy",
    "military",
    "society",
    "diplomacy",
    "overseas_trade",
    "public_health",
    "guild_tax",
    "fleet_academy",
    "relation_avg",
    "relation_min",
    "cinc_ratio",
]

FEATURE_DESCRIPTIONS = {
    "economy": "economy_idx：人均 GDP 增长与水平扩展 z 分数映射 0–100",
    "military": "military_idx：总产出 gdppc×pop 对数扩展 z 分数映射 0–100",
    "society": "society_idx：人口增长与人均 GDP 扩展 z 分数映射 0–100",
    "diplomacy": "diplomacy_idx：增长波动率反向扩展 z 分数映射 0–100",
    "overseas_trade": "Seshat 商路代理的同国扩展 z 分数（0–100）",
    "public_health": "Seshat 公共卫生代理的同国扩展 z 分数（0–100）",
    "guild_tax": "Seshat 行会/盐税代理的同国扩展 z 分数（0–100）",
    "fleet_academy": "Seshat 海军/学术代理的同国扩展 z 分数（0–100）",
    "relation_avg": "2·(diplomacy_idx−50)，截断 −100–100",
    "relation_min": "relation_avg − 15·(1−diplomacy_idx/100) − 5（最恶劣邦交）",
    "cinc_ratio": "本国总产出 / (本国总产出 + 当年他国平均总产出)",
}


# ---------------------------------------------------------------------------
# 数据与特征
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"缺少真实 Maddison/Seshat 面板：{DATA_PATH}")
    panel = pd.read_csv(DATA_PATH)
    required = {
        "country_code",
        "year",
        "gdppc",
        "pop",
        "crisis_event",
        "war_win",
        "overseas_trade",
        "public_health",
        "guild_tax",
        "fleet_academy",
        *(f"{metric}_idx" for metric in METRIC_KEYS),
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise KeyError(f"era2.csv 缺少列：{', '.join(missing)}")
    return panel.sort_values(["country_code", "year"]).reset_index(drop=True)


def _expanding_index(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口 z 分数 → 0–100（±3σ 截尾），t 年只使用 ≤t 的观测。"""
    expanding = series.expanding(min_periods=min_periods)
    mean = expanding.mean()
    std = expanding.std(ddof=1).replace(0.0, np.nan)
    z = ((series - mean) / std).clip(-3.0, 3.0)
    return 50.0 + 50.0 * z / 3.0


def _total_output(panel: pd.DataFrame) -> pd.Series:
    return panel["gdppc"].to_numpy(dtype=float) * panel["pop"].to_numpy(dtype=float)


def _cinc_ratio(panel: pd.DataFrame) -> pd.Series:
    """本国总产出占“本国 + 当年他国均值”的份额比，映射运行期 cinc_ratio。"""
    ratio = np.full(len(panel), np.nan)
    for _, index in panel.groupby("year").indices.items():
        total = _total_output(panel.iloc[index])
        others_mean = (total.sum() - total) / max(len(total) - 1, 1)
        ratio[index] = total / np.maximum(1e-6, total + others_mean)
    return pd.Series(ratio, index=panel.index)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """构造与运行时 11 维 ``feature_names`` 同序、同物理尺度的特征矩阵。"""
    frame = panel.copy().sort_values(["country_code", "year"]).reset_index(drop=True)
    grouped = frame.groupby("country_code", sort=False)

    frame["economy"] = frame["economy_idx"]
    frame["military"] = frame["military_idx"]
    frame["society"] = frame["society_idx"]
    frame["diplomacy"] = frame["diplomacy_idx"]
    # 政策滑块运行期为 0–100 的相对强度（默认值集中在 40–60）；Seshat 世纪代理
    # 的绝对水平聚在 72–100 且方差极小，直接用会让默认国策成为 10σ+ 异常。
    # 以同国扩展窗口 z 分数重标定到 0–100（均值 50、跨世纪平稳），t 年只用
    # ≤t 观测，无未来泄漏。
    for policy in ("overseas_trade", "public_health", "guild_tax", "fleet_academy"):
        frame[policy] = grouped[policy].transform(_expanding_index).fillna(50.0)
    frame["relation_avg"] = (2.0 * (frame["diplomacy_idx"] - 50.0)).clip(-100.0, 100.0)
    frame["relation_min"] = (
        frame["relation_avg"] - 15.0 * (1.0 - frame["diplomacy_idx"] / 100.0) - 5.0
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
    frame["war_label"] = frame["crisis_event"]
    frame["crisis_label"] = (frame["crisis_event"] == 1).astype(int)
    return frame


def outcome_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """用真实战局胜负行构造双方国力对比样本（含镜像样本）。"""
    frame = frame.assign(
        strength=_total_output(frame) * (0.5 + frame["military"] / 100.0)
    )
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


def make_economy_svr(preprocessor: Pipeline) -> Pipeline:
    return Pipeline(
        [
            ("prep", clone(preprocessor)),
            ("reg", SVR(kernel="rbf", C=1.0, epsilon=0.02, gamma="scale")),
        ]
    )


def make_economy_ridge(preprocessor: Pipeline) -> Pipeline:
    return Pipeline(
        [
            ("prep", clone(preprocessor)),
            ("reg", Ridge(alpha=1.0)),
        ]
    )


def make_macro_models(preprocessor: Pipeline) -> dict[str, Pipeline]:
    estimators = {
        "economy": SVR(kernel="rbf", C=1.0, epsilon=0.02, gamma="scale"),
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
        "diplomacy": Ridge(alpha=1.0),
    }
    return {
        metric: Pipeline([("prep", clone(preprocessor)), ("reg", estimator)])
        for metric, estimator in estimators.items()
    }


def lda_labels(frame: pd.DataFrame) -> np.ndarray:
    """三分类供 2D LDA：和平演进 / 紧张对峙 / 危机。"""
    labels = np.zeros(len(frame), dtype=int)
    crisis = (frame["crisis_label"] == 1).to_numpy()
    tension = ((frame["diplomacy_idx"] < 35.0) & ~crisis).to_numpy()
    labels[tension] = 1
    labels[crisis] = 2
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
    """按原始尺度簇中心的主要倾向命名商贸层级。"""
    centroids = scaler.named_steps["scaler"].inverse_transform(kmeans.cluster_centers_)
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}

    def value(row: np.ndarray, name: str) -> float:
        return float(row[index[name]])

    categories = [
        ("商贸繁荣型", lambda row: value(row, "overseas_trade") + value(row, "guild_tax")),
        ("海权军备型", lambda row: value(row, "fleet_academy") + value(row, "military")),
        ("公共卫生型", lambda row: value(row, "public_health") + 0.5 * value(row, "society")),
        ("均衡复兴型", lambda row: 100.0 - abs(value(row, "economy") - 55.0)),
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
        labels[cluster_id] = f"城邦层级 {cluster_id}"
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
    """真实历史切片：危机年份 + 繁荣年份 + 随机采样 + 剧本窗口参考行。"""
    pool = frame if scenario_pool is None else scenario_pool
    scenario = _scenario_reference_rows(pool, SCENARIO_KNN_WINDOW, "country_code")
    crisis = frame[frame["crisis_label"] == 1]
    if len(crisis) > 160:
        crisis = crisis.sample(n=160, random_state=RANDOM_STATE)
    prosperous = frame[frame["prosperity_high"] == 1]
    if len(prosperous) > 100:
        prosperous = prosperous.sample(n=100, random_state=RANDOM_STATE)
    sample = frame.sample(n=min(140, len(frame)), random_state=RANDOM_STATE)
    merged = pd.concat(
        [
            scenario.assign(_priority=0),
            crisis.assign(_priority=1),
            prosperous.assign(_priority=2),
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
    return "商业危机" if float(row["crisis_label"]) >= 1 else "和平演进"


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
        }
    # GroupKFold 指标按折外预测计算，避免把训练拟合度误报为泛化。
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
    economy_frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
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
        if metric == "economy":
            economy_frames = {
                "train": (params["x_train"], yt_train),
                "val": (params["x_val"], yt_val),
                "test": (params["x_test"], yt_test),
            }

    # -------------------------------------------- economy SVR vs Ridge
    economy_svr = make_economy_svr(preprocessor).fit(*economy_frames["train"])
    economy_ridge = make_economy_ridge(preprocessor).fit(*economy_frames["train"])
    economy_compare: dict[str, Any] = {}
    for name, model in (("svr", economy_svr), ("ridge", economy_ridge)):
        economy_compare[name] = {
            split: regression_metrics(y_true, model.predict(x))
            for split, (x, y_true) in economy_frames.items()
        }
        cv_pred = cross_val_predict(
            make_economy_svr(preprocessor) if name == "svr" else make_economy_ridge(preprocessor),
            economy_frames["train"][0],
            economy_frames["train"][1],
            groups=train_frame.loc[
                train_frame["delta_economy"].notna().to_numpy(), "country_code"
            ],
            cv=GroupKFold(n_splits=N_CV_FOLDS),
        )
        economy_compare[name]["groupkfold"] = regression_metrics(
            economy_frames["train"][1], cv_pred
        )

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

    def pair_metrics(pairs_block: pd.DataFrame) -> dict[str, Any]:
        if pairs_block.empty:
            return {"n": 0}
        return classification_metrics(
            pairs_block["win"],
            _proba(war_outcome_model, pairs_block[pair_columns].to_numpy(float)),
        )

    outcome_metrics = {
        "train": pair_metrics(pair_train),
        "val": pair_metrics(pair_val),
        "test": pair_metrics(pair_test),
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
    Xr_train_scaled = preprocessor.transform(Xr_train)
    Xr_val_scaled = preprocessor.transform(Xr_val)
    ccp_alpha_curve, best_alpha = prune_curve(
        Xr_train_scaled, y_train, Xr_val_scaled, y_val
    )
    cart_model = DecisionTreeClassifier(
        ccp_alpha=best_alpha,
        max_depth=6,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ).fit(Xr_train_scaled, y_train)
    if cart_model.get_n_leaves() <= 1:
        cart_model = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ).fit(Xr_train_scaled, y_train)
    cart_metrics = {
        "alpha": round(float(best_alpha), 6),
        "leaves": int(cart_model.get_n_leaves()),
        "depth": int(cart_model.get_depth()),
        "train": classification_metrics(y_train, _proba(cart_model, Xr_train_scaled)),
        "val": classification_metrics(y_val, _proba(cart_model, Xr_val_scaled)),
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
        "val_anomaly_rate": round(
            float((gmm_model.score_samples(X_val) < gmm_threshold).mean()), 4
        ),
        "test_anomaly_rate": round(
            float((gmm_model.score_samples(X_test) < gmm_threshold).mean()), 4
        ),
        "note": "阈值取训练期第 5 百分位；1633–1700 制度特征时间外推，测试期异常率偏高属预期漂移。",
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
    backtest = backtest_plague(frame)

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
        "svr_recovery": economy_svr,
        "ridge_baseline": economy_ridge,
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
            "crisis_positives": int(frame["war_label"].fillna(0).sum()),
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
            "train_positive": int(y_train.sum()),
            "val_positive": int(y_val.sum()),
            "test_positive": int(y_test.sum()),
        },
        "preprocessing": {
            "pipeline": "SimpleImputer(median) → StandardScaler，仅 fit 于训练年份",
            "macro_target_scale": MACRO_SCALE,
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
                "description": "Ridge 对数几率回归：P(经济危机/开战风险) 与 coef_ 史官归因；C 由验证集 ROC-AUC 选择。",
            },
            "cabinet_models": {
                "metrics": cabinet_metrics,
                "description": "四内阁顾问：线性 Logit / CART / RBF-SVM / MLP，均封装训练集预处理。",
            },
            **{
                key: {"metrics": cabinet_metrics[key], "description": f"内阁顾问 {key}"}
                for key in CABINET_KEYS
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
                "description": "RBF SVR(经济) / GradientBoosting(军备) / AdaBoost(社会) / Ridge(外交) 输出回合级变化量。",
            },
            "svr_recovery": {
                "metrics": economy_compare["svr"],
                "description": "RBF SVR：小样本非线性经济复苏轨迹回归，驱动 economy 宏观维度。",
            },
            "ridge_baseline": {
                "metrics": economy_compare["ridge"],
                "description": "Ridge 线性基准：与 SVR 对比经济复苏回归的偏差—方差权衡。",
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
                "description": "CART：ccp_alpha 以验证集 accuracy 搜索，保留真实树结构生成判词。",
            },
            "lda_model": {
                "metrics": lda_metrics,
                "description": "LDA：和平/紧张/危机三分类，1D 阈值 + 2D 投影散点。",
            },
            "kmeans_model": {
                "metrics": kmeans_metrics,
                "description": "KMeans：验证集轮廓系数在 3–4 簇中选择，按簇中心命名商贸层级。",
            },
            "gmm_model": {
                "metrics": gmm_metrics,
                "description": "GaussianMixture(diag, 3)：训练集第 5 百分位对数似然为黑天鹅异常阈值。",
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
                "description": "NearestNeighbors：真实历史切片镜像检索（含国家、年份、标签、11 维特征）。",
            },
        },
        "ccp_alpha_curve": ccp_alpha_curve,
        "backtest_summary": backtest,
    }
    return bundle, metrics


def backtest_plague(frame: pd.DataFrame) -> dict[str, Any]:
    """黑死病窗口 1348–1378 池化回测：仅用 year <= 1347 的数据训练风险与 GMM。

    ``VEN`` 不在 Maddison 面板中（威尼斯无 1000–1700 连续人均 GDP），故以
    当年有观测的西欧国家池化均值衡量模型对瘟疫冲击与复兴的响应。
    """
    cutoff = 1347
    education = frame[frame["year"] <= cutoff]
    supervised = frame[(frame["year"] <= cutoff) & frame["war_label"].notna()]

    prep = make_preprocessor().fit(education[FEATURE_NAMES].to_numpy(dtype=float))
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
    ).fit(
        supervised[FEATURE_NAMES].to_numpy(dtype=float),
        supervised["war_label"].astype(int).to_numpy(),
    )
    gmm = GaussianMixture(
        n_components=3,
        covariance_type="diag",
        reg_covar=1e-3,
        n_init=8,
        random_state=RANDOM_STATE,
    ).fit(prep.transform(education[FEATURE_NAMES].to_numpy(dtype=float)))
    education_scaled = prep.transform(education[FEATURE_NAMES].to_numpy(dtype=float))
    threshold = float(np.percentile(gmm.score_samples(education_scaled), 5))

    windows = {
        "pre_plague_1300_1347": (1300, 1347),
        "plague_1348_1354": (1348, 1354),
        "recovery_1355_1378": (1355, 1378),
    }
    summary: dict[str, Any] = {}
    for name, (start, end) in windows.items():
        block = frame[frame["year"].between(start, end)]
        if block.empty:
            summary[name] = {"rows": 0}
            continue
        raw = block[FEATURE_NAMES].to_numpy(dtype=float)
        risk = _proba(risk_model, raw)
        scores = gmm.score_samples(prep.transform(raw))
        summary[name] = {
            "rows": int(len(block)),
            "countries": int(block["country_code"].nunique()),
            "mean_risk": round(float(risk.mean()), 4),
            "anomaly_rate": round(float((scores < threshold).mean()), 4),
            "mean_gmm_score": round(float(scores.mean()), 4),
        }
    pre = summary.get("pre_plague_1300_1347", {})
    plague = summary.get("plague_1348_1354", {})
    recovery = summary.get("recovery_1355_1378", {})
    risk_rise = float(plague.get("mean_risk", 0.0)) > float(pre.get("mean_risk", 0.0))
    anomaly_rise = float(plague.get("anomaly_rate", 0.0)) > float(
        pre.get("anomaly_rate", 0.0)
    )
    return {
        "experiment": "1348 黑死病冲击防泄露回测",
        "train_window": "预处理器 / GMM / Logit 仅 fit 于 year <= 1347",
        "player": PLAYER,
        "player_note": "VEN 不在 Maddison 面板，回测使用当年有观测西欧国家池化均值",
        "windows": summary,
        "risk_rise_in_plague": bool(risk_rise),
        "anomaly_rate_rise_in_plague": bool(anomaly_rise),
        "interpretation": (
            "1348–1354 危机概率与 GMM 异常率同步高于 1300–1347，模型在瘟疫前夜捕捉到制度冲击。"
            if risk_rise and anomaly_rise
            else "黑死病窗口未同时出现风险与异常率上升，需检查特征或窗口。"
        ),
        "recovery_mean_risk": recovery.get("mean_risk"),
    }


def export(bundle: dict[str, Any], metrics: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]
    joblib.dump(bundle, OUTPUT_DIR / "bundle.joblib", compress=3)
    joblib.dump(
        {
            "model": bundle["svr_recovery"],
            "scaler": scaler,
            "feature_names": feature_names,
            "target": "delta_economy",
            "metrics": metrics["models"]["svr_recovery"]["metrics"],
        },
        OUTPUT_DIR / "svr_recovery.joblib",
        compress=3,
    )
    joblib.dump(
        {
            "model": bundle["ridge_baseline"],
            "scaler": scaler,
            "feature_names": feature_names,
            "target": "delta_economy",
            "metrics": metrics["models"]["ridge_baseline"]["metrics"],
        },
        OUTPUT_DIR / "ridge_baseline.joblib",
        compress=3,
    )
    joblib.dump(
        {
            "kmeans_model": bundle["kmeans_model"],
            "cluster_labels": bundle["cluster_labels"],
            "scaler": scaler,
            "feature_names": feature_names,
            "metrics": metrics["models"]["kmeans_model"]["metrics"],
        },
        OUTPUT_DIR / "kmeans_trade.joblib",
        compress=3,
    )
    joblib.dump(
        {
            "gmm_model": bundle["gmm_model"],
            "gmm_threshold": bundle["gmm_threshold"],
            "scaler": scaler,
            "feature_names": feature_names,
            "metrics": metrics["models"]["gmm_model"]["metrics"],
        },
        OUTPUT_DIR / "gmm_anomaly.joblib",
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
                "svr_economy_test": metrics["models"]["svr_recovery"]["metrics"]["test"],
                "ridge_economy_test": metrics["models"]["ridge_baseline"]["metrics"]["test"],
                "kmeans_silhouette_val": metrics["models"]["kmeans_model"]["metrics"][
                    "val"
                ].get("silhouette"),
                "gmm_threshold": metrics["models"]["gmm_model"]["metrics"]["gmm_threshold"],
                "backtest_risk_rise": metrics["backtest_summary"]["risk_rise_in_plague"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
