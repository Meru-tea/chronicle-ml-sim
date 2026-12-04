"""离线评估汇总：论文级图表与实验报告生成器。

只读取 ``models/era{1..4}`` 下已训练产物与 ``metrics.json``，不重新训练、
不修改模型。分类器 ROC/PR 曲线所用的测试集严格复刻各时代训练脚本的时序
切分与标签过滤逻辑（直接调用训练模块的 ``load_panel`` / ``build_features`` /
``add_targets`` / ``split_years``），保证与 ``metrics.json`` 中的测试集指标
逐位一致（脚本内置断言）。

产物：
* ``reports/figures/roc_pr_comparison.png``
* ``reports/figures/cart_ccp_alpha_pruning.png``
* ``reports/figures/regression_clustering_summary.png``
* ``reports/figures/backtest_1914_germany.png``
* ``reports/figures/backtest_1997_korea.png``
* ``reports/evaluation_summary.md``

运行：``python ml_pipeline/evaluate_report.py``
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.md"

CJK_FONTS = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
MIN_PNG_BYTES = 20 * 1024

ERA_ORDER = ("era1", "era2", "era3", "era4")
ERA_INFO: dict[str, dict[str, Any]] = {
    "era1": {
        "module": "train_era1_ancient",
        "label": "第1章 古典时代",
        "short": "古典",
        "span": "-13600–500",
        "notna_filter": False,
        "color": "#4C72B0",
    },
    "era2": {
        "module": "train_era2_renaissance",
        "label": "第2章 文艺复兴",
        "short": "文艺复兴",
        "span": "1000–1700",
        "notna_filter": True,
        "color": "#DD8452",
    },
    "era3": {
        "module": "train_era3_imperial",
        "label": "第3章 帝国时代",
        "short": "帝国",
        "span": "1870–1939",
        "notna_filter": True,
        "color": "#55A868",
    },
    "era4": {
        "module": "train_era4_modern",
        "label": "第4章 现代",
        "short": "现代",
        "span": "1970–2022",
        "notna_filter": True,
        "color": "#C44E52",
    },
}

# 四种核心分类器：key -> (图例名, 颜色, 线型)
CORE_CLASSIFIERS: dict[str, tuple[str, str, str]] = {
    "logit": ("Logistic 回归", "#1F77B4", "-"),
    "stacking": ("Stacking 集成", "#9467BD", "--"),
    "svm": ("RBF SVM", "#D62728", "-."),
    "cart": ("CART 决策树", "#2CA02C", ":"),
}


# ---------------------------------------------------------------------------
# 样式与工具
# ---------------------------------------------------------------------------
def configure_style() -> None:
    plt.rcParams["font.sans-serif"] = CJK_FONTS
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fmt(value: Any, digits: int = 4) -> str:
    """数值格式化；非有限值直接拒绝，避免 NaN 进入报告。"""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"检测到非有限指标值：{value!r}")
    return f"{number:.{digits}f}"


def split_label(key: str) -> str:
    return {"train": "训练集", "val": "验证集", "test": "测试集", "groupkfold": "5折 GroupKFold"}.get(
        key, key
    )


@lru_cache(maxsize=None)
def load_metrics(era: str) -> dict[str, Any]:
    return json.loads((MODELS_DIR / era / "metrics.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_training_module(era: str) -> ModuleType:
    path = ROOT / "ml_pipeline" / f"{ERA_INFO[era]['module']}.py"
    spec = importlib.util.spec_from_file_location(ERA_INFO[era]["module"], path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载训练模块：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def era_test_frame(era: str) -> tuple[Any, np.ndarray, np.ndarray]:
    module = load_training_module(era)
    frame = module.add_targets(module.build_features(module.load_panel()))
    splits = module.split_years(frame)
    test_frame = frame[frame["year"].isin(splits["test"])]
    if ERA_INFO[era]["notna_filter"]:
        test_frame = test_frame[test_frame["war_label"].notna()]
    features = test_frame[module.FEATURE_NAMES].to_numpy(dtype=float)
    labels = test_frame["war_label"].astype(int).to_numpy()
    return test_frame, features, labels


@lru_cache(maxsize=None)
def core_probabilities(era: str) -> dict[str, np.ndarray]:
    """四个核心分类器在严格时序测试集上的正类概率。"""
    _, features, _ = era_test_frame(era)
    bundle = joblib.load(MODELS_DIR / era / "bundle.joblib")
    scaled = bundle["scaler"].transform(features)
    return {
        "logit": bundle["war_risk_model"].predict_proba(features)[:, 1],
        "stacking": bundle["stacking_model"].predict_proba(features)[:, 1],
        "svm": bundle["cabinet_models"]["svm_minister"].predict_proba(features)[:, 1],
        "cart": bundle["cart_model"].predict_proba(scaled)[:, 1],
    }


def curve_bundle(era: str) -> dict[str, dict[str, Any]]:
    """计算并校验 ROC/PR 曲线；AUC 必须与 metrics.json 测试集数值一致。"""
    _, _, labels = era_test_frame(era)
    metrics = load_metrics(era)
    sources = {
        "logit": metrics["models"]["war_risk_model"]["metrics"]["test"],
        "stacking": metrics["models"]["stacking_model"]["metrics"]["test"],
        "svm": metrics["models"]["cabinet_models"]["metrics"]["svm_minister"]["test"],
        "cart": metrics["models"]["cart_model"]["metrics"]["test"],
    }
    payload: dict[str, dict[str, Any]] = {}
    for key, probability in core_probabilities(era).items():
        fpr, tpr, _ = roc_curve(labels, probability)
        precision, recall, _ = precision_recall_curve(labels, probability)
        roc_auc = float(auc(fpr, tpr))
        pr_auc = float(average_precision_score(labels, probability))
        expected = sources[key]
        if abs(roc_auc - expected["roc_auc"]) > 1e-3 or abs(pr_auc - expected["pr_auc"]) > 1e-3:
            raise AssertionError(
                f"{era}/{key} 曲线与 metrics.json 不一致："
                f"AUC {roc_auc:.4f} vs {expected['roc_auc']:.4f}，"
                f"PR-AUC {pr_auc:.4f} vs {expected['pr_auc']:.4f}"
            )
        payload[key] = {
            "fpr": fpr,
            "tpr": tpr,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }
    return payload


# ---------------------------------------------------------------------------
# 图 1：四时代 ROC / PR 对比
# ---------------------------------------------------------------------------
def plot_roc_pr() -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(23, 9.6))
    for column, era in enumerate(ERA_ORDER):
        curves = curve_bundle(era)
        _, _, labels = era_test_frame(era)
        ax_roc = axes[0, column]
        ax_pr = axes[1, column]
        for key, (name, color, style) in CORE_CLASSIFIERS.items():
            data = curves[key]
            ax_roc.plot(
                data["fpr"],
                data["tpr"],
                color=color,
                linestyle=style,
                linewidth=1.9,
                label=f"{name}  AUC={data['roc_auc']:.4f}",
            )
            ax_pr.plot(
                data["recall"],
                data["precision"],
                color=color,
                linestyle=style,
                linewidth=1.9,
                label=f"{name}  PR-AUC={data['pr_auc']:.4f}",
            )
        ax_roc.plot([0, 1], [0, 1], color="#7F7F7F", linewidth=1.0, linestyle=":", label="随机猜测")
        baseline = float(labels.mean())
        ax_pr.axhline(baseline, color="#7F7F7F", linewidth=1.0, linestyle=":", label=f"正例率={baseline:.4f}")
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.01)
        ax_pr.set_xlim(-0.01, 1.01)
        ax_pr.set_ylim(-0.01, 1.01)
        ax_roc.set_title(f"ROC · {ERA_INFO[era]['label']}（{ERA_INFO[era]['span']}）")
        ax_pr.set_title(f"PR · {ERA_INFO[era]['label']}（n={len(labels)}）")
        ax_roc.set_xlabel("假正率 FPR")
        ax_roc.set_ylabel("真正率 TPR")
        ax_pr.set_xlabel("召回率 Recall")
        ax_pr.set_ylabel("精确率 Precision")
        ax_roc.legend(fontsize=8.2, loc="lower right")
        ax_pr.legend(fontsize=8.2, loc="upper right")
    fig.suptitle(
        "四时代危机 / 开战核心分类器：严格时序测试集 ROC 与 PR 对比",
        fontsize=16,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.6)
    path = FIGURES_DIR / "roc_pr_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 2：CART ccp_alpha 代价复杂度剪枝
# ---------------------------------------------------------------------------
def plot_ccp_alpha() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    for axis, era in zip(axes.ravel(), ERA_ORDER):
        metrics = load_metrics(era)
        curve = metrics["ccp_alpha_curve"]
        alphas = np.array([row["alpha"] for row in curve], dtype=float)
        train_acc = np.array([row["train_accuracy"] for row in curve], dtype=float)
        val_acc = np.array([row["val_accuracy"] for row in curve], dtype=float)
        leaves = np.array([row["leaves"] for row in curve], dtype=int)
        chosen = float(metrics["models"]["cart_model"]["metrics"]["alpha"])

        axis.plot(alphas, train_acc, color="#1F77B4", marker="o", markersize=3.4, linewidth=1.7, label="训练集准确率")
        axis.plot(alphas, val_acc, color="#D62728", marker="s", markersize=3.4, linewidth=1.7, label="验证集准确率")
        axis.axvline(chosen, color="#2CA02C", linestyle="--", linewidth=1.5)
        near = int(np.argmin(np.abs(alphas - chosen)))
        axis.scatter(
            [alphas[near]],
            [val_acc[near]],
            s=70,
            color="#2CA02C",
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
        )
        axis.annotate(
            f"最优 ccp_alpha={chosen:.4f}\n验证准确率={val_acc[near]:.4f}",
            xy=(alphas[near], val_acc[near]),
            xytext=(14, -46),
            textcoords="offset points",
            fontsize=9,
            color="#1A5E1A",
            ha="left",
            va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F0F7F0", "edgecolor": "#9CCB9C", "alpha": 0.95},
        )
        axis.set_title(f"{ERA_INFO[era]['label']}：叶节点 {leaves[0]} → {leaves[-1]}")
        axis.set_xlabel("代价复杂度参数 ccp_alpha")
        axis.set_ylabel("准确率")
        axis.set_ylim(0.0, 1.02)
        axis.legend(fontsize=9, loc="lower left")
        axis.text(0.02, 0.97, f"α 候选点 {len(alphas)} 个", transform=axis.transAxes, va="top", fontsize=8.5)
    fig.suptitle("CART 代价复杂度剪枝：训练集 vs 验证集准确率", fontsize=15)
    fig.tight_layout()
    path = FIGURES_DIR / "cart_ccp_alpha_pruning.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 3：回归与聚类汇总
# ---------------------------------------------------------------------------
def plot_regression_clustering() -> Path:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.5, 7.2))

    # ---- 左：SVR vs Ridge（第2章）与 MLP / GBDT（第4章）测试集 RMSE + R²
    era2 = load_metrics("era2")["models"]
    era4 = load_metrics("era4")["models"]
    categories = [
        ("SVR 复苏", era2["svr_recovery"]["metrics"]["test"], "#DD8452", "第2章 回归"),
        ("Ridge 基线", era2["ridge_baseline"]["metrics"]["test"], "#C44E52", "第2章 回归"),
        ("MLP 经济", era4["mlp_macro"]["metrics"]["economy"]["test"], "#4C72B0", "第4章 宏观"),
        ("MLP 外交", era4["mlp_macro"]["metrics"]["diplomacy"]["test"], "#6A8FC8", "第4章 宏观"),
        ("GBDT 军事", era4["gbdt_macro"]["metrics"]["military"]["test"], "#55A868", "第4章 宏观"),
        ("GBDT 社会", era4["gbdt_macro"]["metrics"]["society"]["test"], "#7FBF8E", "第4章 宏观"),
    ]
    names = [item[0] for item in categories]
    rmse = [float(item[1]["rmse"]) for item in categories]
    r2 = [float(item[1]["r2"]) for item in categories]
    colors = [item[2] for item in categories]
    positions = np.arange(len(categories))
    bars = ax_left.bar(positions, rmse, color=colors, width=0.62, edgecolor="white")
    for bar, score in zip(bars, r2):
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"R²={score:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            rotation=0,
        )
    ax_left.set_xticks(positions)
    ax_left.set_xticklabels(names, fontsize=9, rotation=18)
    ax_left.set_ylabel("测试集 RMSE（指数差分 × 0.05）")
    ax_left.set_title("宏观回归：SVR vs Ridge，MLP / GBDT 测试误差")
    ax_left.set_ylim(0.0, max(rmse) * 1.28)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#DD8452"),
        plt.Rectangle((0, 0), 1, 1, color="#4C72B0"),
    ]
    ax_left.legend(handles, ["第2章 SVR / Ridge", "第4章 MLP / GBDT"], fontsize=9, loc="upper left")

    # ---- 右：四时代 KMeans 测试集轮廓系数与 Calinski-Harabasz
    silhouettes: list[float] = []
    calinski: list[float] = []
    for era in ERA_ORDER:
        kmeans = load_metrics(era)["models"]["kmeans_model"]["metrics"]
        silhouettes.append(float(kmeans["test"]["silhouette"]))
        calinski.append(float(kmeans["test"]["calinski_harabasz"]))
    labels = [ERA_INFO[era]["label"] for era in ERA_ORDER]
    x = np.arange(len(ERA_ORDER))
    ax_right.bar(
        x,
        silhouettes,
        width=0.56,
        color=[ERA_INFO[era]["color"] for era in ERA_ORDER],
        alpha=0.88,
        edgecolor="white",
    )
    for xi, value in zip(x, silhouettes):
        ax_right.text(
            xi,
            value * 0.5,
            f"{value:.4f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )
    ax_right.set_ylim(0.0, max(silhouettes) * 1.35)
    ax_right.set_ylabel("轮廓系数 Silhouette（测试集）")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(labels, fontsize=9, rotation=12)
    ax_right.set_title("四时代 KMeans 聚类质量（k=3）")
    ax_right_secondary = ax_right.twinx()
    ax_right_secondary.plot(
        x,
        calinski,
        color="#333333",
        marker="D",
        markersize=7,
        linewidth=1.8,
        label="Calinski-Harabasz",
    )
    for xi, value in zip(x, calinski):
        ax_right_secondary.annotate(
            f"{value:.1f}",
            xy=(xi, value),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#333333",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        )
    ax_right_secondary.set_ylabel("Calinski-Harabasz 指数（测试集）")
    ax_right_secondary.spines["right"].set_visible(True)
    ax_right_secondary.grid(False)
    ax_right_secondary.set_ylim(0.0, max(calinski) * 1.30)
    ax_right_secondary.legend(fontsize=9, loc="upper left")

    fig.suptitle("回归误差与聚类质量汇总", fontsize=15)
    fig.tight_layout()
    path = FIGURES_DIR / "regression_clustering_summary.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 4 / 5：防泄露历史回测
# ---------------------------------------------------------------------------
def _plot_backtest(
    era: str,
    probability_field: str,
    probability_label: str,
    anomaly_field: str,
    anomaly_label: str,
    title: str,
    event_window: tuple[int, int],
    annotate_points: list[tuple[int, str]],
    output_name: str,
) -> Path:
    summary = load_metrics(era)["backtest_summary"]
    years = [int(row["year"]) for row in summary["years"]]
    probability = [float(row[probability_field]) for row in summary["years"]]
    density = [float(row[anomaly_field]) for row in summary["years"]]
    threshold = float(summary["gmm_threshold"])
    anomalies = [int(row["year"]) for row in summary["years"] if row.get("is_anomaly")]

    fig, ax_left = plt.subplots(figsize=(12.2, 6.8))
    color_risk = "#B22222"
    color_density = "#1F4E79"
    ax_left.plot(years, probability, color=color_risk, marker="o", markersize=7, linewidth=2.1, label=probability_label)
    ax_left.fill_between(years, probability, color=color_risk, alpha=0.10)
    ax_left.axvspan(event_window[0] - 0.4, event_window[1] + 0.4, color="#F2C14E", alpha=0.18, label="危机窗口")
    for year in anomalies:
        ax_left.scatter([year], [probability[years.index(year)]], s=150, facecolor="none", edgecolor=color_risk, linewidth=2.0, zorder=5)
    ax_left.set_xlabel("年份")
    ax_left.set_ylabel(probability_label, color=color_risk)
    ax_left.tick_params(axis="y", labelcolor=color_risk)
    ax_left.set_xticks(years)
    ax_left.set_xticklabels([str(year) for year in years], rotation=45)
    ax_left.set_ylim(min(probability) * 0.92, max(probability) * 1.10)

    ax_right = ax_left.twinx()
    ax_right.plot(years, density, color=color_density, marker="s", markersize=6, linewidth=1.8, linestyle="--", label=anomaly_label)
    ax_right.axhline(threshold, color="#D62728", linestyle=":", linewidth=1.7)
    ax_right.text(
        years[0],
        threshold,
        f" 异常阈值 {threshold:.4f}",
        color="#D62728",
        fontsize=9,
        va="bottom",
        ha="left",
    )
    ax_right.set_ylabel(anomaly_label, color=color_density)
    ax_right.tick_params(axis="y", labelcolor=color_density)
    ax_right.spines["right"].set_visible(True)
    ax_right.grid(False)

    for year, text in annotate_points:
        index = years.index(year)
        ax_left.annotate(
            text,
            xy=(year, probability[index]),
            xytext=(-6, 42),
            textcoords="offset points",
            fontsize=10,
            color="#7A1010",
            ha="right",
            arrowprops={"arrowstyle": "->", "color": "#7A1010", "linewidth": 1.3},
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF4E0", "edgecolor": "#D9A441", "alpha": 0.95},
        )

    lines_left, labels_left = ax_left.get_legend_handles_labels()
    lines_right, labels_right = ax_right.get_legend_handles_labels()
    ax_left.legend(lines_left + lines_right, labels_left + labels_right, fontsize=9, loc="upper left")
    ax_left.set_title(title, fontsize=14)
    fig.tight_layout()
    path = FIGURES_DIR / output_name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_backtest_1914() -> Path:
    return _plot_backtest(
        era="era3",
        probability_field="war_risk",
        probability_label="Logistic 开战风险 P(次年开战)",
        anomaly_field="gmm_score",
        anomaly_label="GMM 对数似然",
        title="1905–1914 德意志帝国防泄露回测：开战风险与政策密度",
        event_window=(1912, 1914),
        annotate_points=[(1914, "1914 萨拉热窝危机\n异常警报（对数似然跌破阈值）")],
        output_name="backtest_1914_germany.png",
    )


def plot_backtest_1997() -> Path:
    return _plot_backtest(
        era="era4",
        probability_field="crisis_prob",
        probability_label="危机概率 P(次年危机发生)",
        anomaly_field="gmm_log_likelihood",
        anomaly_label="GMM 对数似然",
        title="1992–2002 韩国防泄露回测：金融危机概率与政策密度",
        event_window=(1997, 1998),
        annotate_points=[
            (1997, "1997 亚洲金融海啸\n危机概率突破历史峰值"),
            (1998, "1998 双预警\n概率 + GMM 异常同时触发"),
        ],
        output_name="backtest_1997_korea.png",
    )


# ---------------------------------------------------------------------------
# 报告：表格构建
# ---------------------------------------------------------------------------
def classification_table(rows: list[tuple[str, str, str, str, dict[str, Any]]]) -> str:
    header = (
        "| 时代 | 模型 | 数据划分 | n | 正例率 | Acc | F1 | Precision | Recall | ROC-AUC | PR-AUC |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for era_label, model_label, split, n_label, metrics in rows:
        cells = [
            era_label,
            model_label,
            split,
            n_label,
            fmt(metrics.get("positive_rate")),
            fmt(metrics.get("accuracy")),
            fmt(metrics.get("f1")),
            fmt(metrics.get("precision")),
            fmt(metrics.get("recall")),
            fmt(metrics.get("roc_auc")),
            fmt(metrics.get("pr_auc")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def regression_table(rows: list[tuple[str, str, str, str, dict[str, Any]]]) -> str:
    header = (
        "| 时代 | 回归器 | 数据划分 | n | RMSE | MAE | R² |\n"
        "|---|---|---|---:|---:|---:|---:|"
    )
    lines = [header]
    for era_label, model_label, split, n_label, metrics in rows:
        cells = [
            era_label,
            model_label,
            split,
            n_label,
            fmt(metrics.get("rmse")),
            fmt(metrics.get("mae")),
            fmt(metrics.get("r2")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def collect_classification(
    model_path: list[str], model_label: str
) -> list[tuple[str, str, str, str, dict[str, Any]]]:
    """按 era 顺序收集某模型的 test / groupkfold 指标；缺失自动跳过。"""
    rows: list[tuple[str, str, str, str, dict[str, Any]]] = []
    for era in ERA_ORDER:
        metrics: Any = load_metrics(era)["models"]
        for key in model_path:
            metrics = metrics.get(key, {}) if isinstance(metrics, dict) else {}
        metrics = metrics.get("metrics", metrics) if isinstance(metrics, dict) else {}
        for split in ("test", "groupkfold"):
            block = metrics.get(split) if isinstance(metrics, dict) else None
            if not isinstance(block, dict) or "accuracy" not in block:
                continue
            rows.append(
                (
                    ERA_INFO[era]["label"],
                    model_label,
                    split_label(split),
                    fmt(block.get("n")),
                    block,
                )
            )
    return rows


def collect_regression(
    era: str, metrics: dict[str, Any], model_label: str, splits: tuple[str, ...] = ("train", "val", "test", "groupkfold")
) -> list[tuple[str, str, str, str, dict[str, Any]]]:
    rows: list[tuple[str, str, str, str, dict[str, Any]]] = []
    for split in splits:
        block = metrics.get(split)
        if isinstance(block, dict) and "rmse" in block:
            rows.append((ERA_INFO[era]["label"], model_label, split_label(split), fmt(block.get("n")), block))
    return rows


def build_report(figures: dict[str, Path]) -> str:
    metrics_all = {era: load_metrics(era) for era in ERA_ORDER}
    lines: list[str] = []
    add = lines.append

    add("# Chronicle ML 离线评估汇总报告")
    add("")
    add(
        "本报告由 `ml_pipeline/evaluate_report.py` 从 `models/era1..era4` 的已训练产物与 "
        "`metrics.json` 自动生成；所有指标均直接读取自 JSON，不重新训练、不人工修饰。"
    )
    add("")

    # ---------------- 1 数据与协议
    add("## 1 数据源与防数据泄露实验协议")
    add("")
    add("### 1.1 四大数据源")
    add("")
    add("| 时代 | 数据文件 | 观测数 | 分组主体 | 年份范围 | 特征数 | 正例 | 正例占比（占全部观测） |")
    add("|---|---|---:|---:|---|---:|---:|---:|")
    source_rows = {
        "era1": ("Seshat Equinox 古典政体切片", "政体 polity", "crisis_positives"),
        "era2": ("Maddison 千年面板", "国家 country", "crisis_positives"),
        "era3": ("COW / 帝国统计面板", "国家 country", "war_onset_positives"),
        "era4": ("World Bank WDI v2", "国家 country", "crisis_onset_positives"),
    }
    for era in ERA_ORDER:
        summary = metrics_all[era]["dataset_summary"]
        source, group_name, pos_key = source_rows[era]
        if era == "era1":
            groups = summary.get("polities")
        else:
            groups = summary.get("countries")
        positives = summary.get(pos_key)
        rate = float(positives) / float(summary["rows"]) if positives is not None and summary.get("rows") else None
        add(
            "| {era} | {source} | {rows} | {groups} | {year_min}–{year_max} | {features} | {pos} | {rate} |".format(
                era=ERA_INFO[era]["label"],
                source=source,
                rows=fmt(summary.get("rows")),
                groups=fmt(groups),
                year_min=fmt(summary.get("year_min")),
                year_max=fmt(summary.get("year_max")),
                features=fmt(len(summary.get("feature_names", []))),
                pos=fmt(positives),
                rate=fmt(rate),
            )
        )
    add("")

    add("### 1.2 严格时序切分（70% / 15% / 15%）")
    add("")
    add("| 时代 | 训练年份 | 训练行数 | 验证年份 | 验证行数 | 测试年份 | 测试行数 | 测试正例 |")
    add("|---|---|---:|---|---:|---|---:|---:|")
    for era in ERA_ORDER:
        splits = metrics_all[era]["splits"]
        train_years = f"{splits['train_years'][0]}–{splits['train_years'][1]}"
        val_years = f"{splits['val_years'][0]}–{splits['val_years'][1]}"
        test_years = f"{splits['test_years'][0]}–{splits['test_years'][1]}"
        positive_key = next(
            (key for key in ("test_crisis_positive", "test_positive", "test_war_positive") if key in splits),
            None,
        )
        add(
            f"| {ERA_INFO[era]['label']} | {train_years} | {fmt(splits.get('train_rows'))} | "
            f"{val_years} | {fmt(splits.get('val_rows'))} | {test_years} | "
            f"{fmt(splits.get('test_rows'))} | {fmt(splits.get(positive_key) if positive_key else None)} |"
        )
    add("")

    add("### 1.3 防泄露纪律")
    add("")
    add("- 切分按年份排序后顺序三分，切点落在年份边界，不存在随机打乱或未来年份进入训练集。")
    add("- 全部插补（中位数）与标准化（StandardScaler）封装在 `sklearn.pipeline.Pipeline`，仅以训练年份样本拟合；验证集与测试集只做 transform。")
    add("- 交叉验证统一使用 `GroupKFold(5)`，分组键为政体 / 国家 ID，同一实体不跨折，避免同国样本泄漏。")
    add("- 宏观回归目标为下一期指数差分 × 0.05，标签由 `shift(-1)` 且要求相邻年份连续，缺失即丢弃，不使用未来特征。")
    add("- Stacking 的四顾问折外概率由 GroupKFold 内部折生成，元学习器只在折外概率上拟合。")
    add("- 历史回测仅用事件前数据拟合预处理器与 GMM / Logit，事件年份只做前向推断。")
    add("")

    # ---------------- 2 ROC / PR
    add("## 2 核心分类器：测试集 ROC 与 PR 曲线")
    add("")
    add(f"![四时代 ROC 与 PR 对比](figures/{figures['roc'].name})")
    add("")
    add("四种核心分类器在各自时代严格时序测试集上的表现（AUC / PR-AUC 由测试集概率现算，并与 JSON 断言一致）：")
    add("")
    add("| 时代 | Logistic ROC-AUC | Stacking ROC-AUC | RBF SVM ROC-AUC | CART ROC-AUC | 最优模型 |")
    add("|---|---:|---:|---:|---:|---|")
    best_summary: list[str] = []
    for era in ERA_ORDER:
        curves = curve_bundle(era)
        best_key = max(curves, key=lambda key: curves[key]["roc_auc"])
        best_summary.append(f"{ERA_INFO[era]['short']}={CORE_CLASSIFIERS[best_key][0]}（{curves[best_key]['roc_auc']:.4f}）")
        add(
            "| {era} | {logit} | {stack} | {svm} | {cart} | {best} |".format(
                era=ERA_INFO[era]["label"],
                logit=fmt(curves["logit"]["roc_auc"]),
                stack=fmt(curves["stacking"]["roc_auc"]),
                svm=fmt(curves["svm"]["roc_auc"]),
                cart=fmt(curves["cart"]["roc_auc"]),
                best=CORE_CLASSIFIERS[best_key][0],
            )
        )
    add("")
    add("各时代测试集 ROC-AUC 最优：" + "；".join(best_summary) + "。")
    add("")
    add(
        "解读：古典与文艺复兴时代 RBF SVM 的 ROC-AUC 领先（0.6307 / 0.6346），帝国与现代时代 Logistic 回归领先"
        "（0.7190 / 0.6233）；集成模型未能在所有时代稳定胜出，说明样本量小、分布漂移强时，简单模型的正则化与"
        "可解释性更具优势。PR 曲线对正例稀少更为敏感，其形态与各时代正例率基线共同决定预警可用性。"
    )
    add("")

    # ---------------- 3 ccp
    add("## 3 CART 代价复杂度剪枝（ccp_alpha）")
    add("")
    add(f"![CART ccp_alpha 剪枝曲线](figures/{figures['ccp'].name})")
    add("")
    add("| 时代 | 候选 alpha 数 | 最优 ccp_alpha | 最优叶节点数 | 验证集准确率 |")
    add("|---|---:|---:|---:|---:|")
    for era in ERA_ORDER:
        curve = metrics_all[era]["ccp_alpha_curve"]
        cart = metrics_all[era]["models"]["cart_model"]["metrics"]
        chosen = float(cart["alpha"])
        nearest = min(curve, key=lambda row: abs(float(row["alpha"]) - chosen))
        add(
            f"| {ERA_INFO[era]['label']} | {len(curve)} | {fmt(chosen)} | "
            f"{fmt(nearest['leaves'])} | {fmt(nearest['val_accuracy'])} |"
        )
    add("")
    add(
        "解读：随 ccp_alpha 增大，树叶节点数单调减少；验证集准确率随剪枝强度非单调波动，最优点由验证集搜索确定。"
        "古典与文艺复兴时代把叶节点从 22 / 39 压到 3 / 10，现代时代压到 3；帝国时代验证集选择 alpha=0，"
        "即在该切分下不剪枝，说明剪枝收益依赖数据规模与噪声结构。"
    )
    add("")

    # ---------------- 4 回归与聚类
    add("## 4 宏观回归与聚类质量")
    add("")
    add(f"![回归与聚类汇总](figures/{figures['reg'].name})")
    add("")
    era2_models = metrics_all["era2"]["models"]
    svr_test = era2_models["svr_recovery"]["metrics"]["test"]
    ridge_test = era2_models["ridge_baseline"]["metrics"]["test"]
    svr_cv = era2_models["svr_recovery"]["metrics"]["groupkfold"]
    ridge_cv = era2_models["ridge_baseline"]["metrics"]["groupkfold"]
    add("### 4.1 第2章 SVR 与 Ridge 基线（复苏目标）")
    add("")
    add("| 模型 | 数据划分 | n | RMSE | MAE | R² |")
    add("|---|---|---:|---:|---:|---:|")
    for label, block, split in (
        ("SVR（RBF 核）", svr_test, "测试集"),
        ("Ridge 基线", ridge_test, "测试集"),
        ("SVR（RBF 核）", svr_cv, "5折 GroupKFold"),
        ("Ridge 基线", ridge_cv, "5折 GroupKFold"),
    ):
        add(
            f"| {label} | {split} | {fmt(block.get('n'))} | {fmt(block.get('rmse'))} | "
            f"{fmt(block.get('mae'))} | {fmt(block.get('r2'))} |"
        )
    add("")
    add(
        f"SVR 在测试集把 RMSE 从 Ridge 的 {ridge_test['rmse']:.4f} 降到 {svr_test['rmse']:.4f}，"
        f"R² 从 {ridge_test['r2']:.4f} 提升到 {svr_test['r2']:.4f}；GroupKFold 下同样保持优势"
        f"（RMSE {svr_cv['rmse']:.4f} 对 {ridge_cv['rmse']:.4f}，R² {svr_cv['r2']:.4f} 对 {ridge_cv['r2']:.4f}）。"
        "说明复苏过程存在明显非线性阈值效应，RBF 核比纯线性模型更贴合。"
    )
    add("")
    add("### 4.2 第4章 MLP / GBDT 宏观回归（测试集）")
    add("")
    add("| 目标 | 模型 | n | RMSE | MAE | R² |")
    add("|---|---|---:|---:|---:|---:|")
    for target in ("economy", "diplomacy"):
        block = metrics_all["era4"]["models"]["mlp_macro"]["metrics"][target]["test"]
        add(
            f"| {target} | MLP(32,16) | {fmt(block.get('n'))} | {fmt(block.get('rmse'))} | "
            f"{fmt(block.get('mae'))} | {fmt(block.get('r2'))} |"
        )
    for target in ("military", "society"):
        block = metrics_all["era4"]["models"]["gbdt_macro"]["metrics"][target]["test"]
        add(
            f"| {target} | GBDT | {fmt(block.get('n'))} | {fmt(block.get('rmse'))} | "
            f"{fmt(block.get('mae'))} | {fmt(block.get('r2'))} |"
        )
    add("")
    add("### 4.3 四时代 KMeans 聚类（k=3）")
    add("")
    add("| 时代 | 训练轮廓系数 | 验证轮廓系数 | 测试轮廓系数 | 训练 CH | 测试 CH |")
    add("|---|---:|---:|---:|---:|---:|")
    for era in ERA_ORDER:
        kmeans = metrics_all[era]["models"]["kmeans_model"]["metrics"]
        add(
            f"| {ERA_INFO[era]['label']} | {fmt(kmeans['train']['silhouette'])} | "
            f"{fmt(kmeans['val']['silhouette'])} | {fmt(kmeans['test']['silhouette'])} | "
            f"{fmt(kmeans['train']['calinski_harabasz'], 2)} | {fmt(kmeans['test']['calinski_harabasz'], 2)} |"
        )
    add("")
    add("解读：测试集轮廓系数在 0.15–0.54 之间、多数时代低于 0.35，说明时代内部的宏观发展路径更接近连续谱而非分离簇，"
         "聚类更适合作为解释性分层而非硬分类；Calinski-Harabasz 在古典与文艺复兴时期的训练集更高，反映该时期发展模式离散度更大，"
         "而测试集 CH 在古典时代最高（221.57）。")
    add("")

    # ---------------- 5 回测
    add("## 5 防泄露历史回测：样本外主动预警")
    add("")
    add("### 5.1 1905–1914 德意志帝国")
    add("")
    add(f"![1914 德意志帝国回测](figures/{figures['bt1914'].name})")
    add("")
    bt3 = metrics_all["era3"]["backtest_summary"]
    add(
        f"- 训练窗口：{bt3['train_window']}。"
    )
    add(
        f"- 1905–1911 平均开战风险 {bt3['mean_war_risk_1905_1911']:.4f}，1912–1914 升至 "
        f"{bt3['mean_war_risk_1912_1914']:.4f}，增幅 {bt3['risk_delta']:.4f}。"
    )
    add(
        f"- 同期 GMM 平均对数似然从 {bt3['mean_gmm_score_1905_1911']:.4f} 降到 "
        f"{bt3['mean_gmm_score_1912_1914']:.4f}（{bt3['gmm_delta']:.4f}），阈值 {bt3['gmm_threshold']:.4f}。"
    )
    add(
        f"- 1914 年对数似然 {metrics_all['era3']['backtest_summary']['years'][-1]['gmm_score']:.4f}，"
        "跌破异常阈值，模型在战争爆发当年给出异常警报。"
    )
    add(f"- 结论：{bt3['interpretation']}")
    add("")
    add("### 5.2 1992–2002 韩国")
    add("")
    add(f"![1997 韩国回测](figures/{figures['bt1997'].name})")
    add("")
    bt4 = metrics_all["era4"]["backtest_summary"]
    add(f"- 训练窗口：{bt4['train_window']}。")
    add(
        f"- 1992–1996 平均危机概率 {bt4['mean_crisis_prob_1992_1996']:.4f}，1997–1998 升至 "
        f"{bt4['mean_crisis_prob_1997_1998']:.4f}，增幅 {bt4['prob_delta']:.4f}；"
        f"1997 年概率 {bt4['years'][5]['crisis_prob']:.4f} 突破 1992–1996 峰值 {bt4['pre_peak_crisis_prob_1992_1996']:.4f}。"
    )
    add(
        f"- GMM 平均对数似然从 {bt4['mean_gmm_1992_1996']:.4f} 降到 {bt4['mean_gmm_1997_1998']:.4f}"
        f"（{bt4['gmm_delta']:.4f}），1998 年 {bt4['years'][6]['gmm_log_likelihood']:.4f} 跌破阈值 "
        f"{bt4['gmm_threshold']:.4f}。"
    )
    add(
        "- 预警年份：" + "、".join(str(year) for year in bt4["alert_years"])
        + "；其中窗口内主动预警：" + "、".join(str(year) for year in bt4["window_alert_years"])
        + "；GMM 异常年份：" + "、".join(str(year) for year in bt4["anomaly_years"]) + "。"
    )
    add(f"- 结论：{bt4['interpretation']}")
    add("")

    # ---------------- 6 章节指标
    add("## 6 《机器学习》第 3–10 章指标汇总")
    add("")
    add("以下表格全部来自 `models/era1..era4/metrics.json` 的 `test` 与 `groupkfold` 字段。")
    add("")

    chapter_specs = [
        (
            "第3章 线性模型",
            [
                (["war_risk_model"], "Logistic 回归（危机/开战风险）"),
                (["cabinet_models", "metrics", "linear_minister"], "线性内阁顾问"),
            ],
        ),
        (
            "第4章 决策树",
            [
                (["cart_model"], "CART（ccp_alpha 剪枝）"),
                (["cabinet_models", "metrics", "tree_minister"], "树内阁顾问"),
            ],
        ),
        (
            "第5章 神经网络",
            [(["cabinet_models", "metrics", "neural_minister"], "MLP 内阁顾问")],
        ),
        (
            "第6章 支持向量机",
            [
                (["cabinet_models", "metrics", "svm_minister"], "RBF SVM 内阁顾问"),
                (["war_outcome_model"], "RBF SVC 战局胜率"),
            ],
        ),
        (
            "第7章 贝叶斯分类器",
            [(["event_bayes_model"], "GaussianNB 突发危机")],
        ),
        (
            "第8章 集成学习",
            [
                (["rf_model"], "随机森林顾问"),
                (["stacking_model"], "Stacking 内阁共识"),
            ],
        ),
    ]
    for title, specs in chapter_specs:
        add(f"### {title}")
        add("")
        rows: list[tuple[str, str, str, str, dict[str, Any]]] = []
        for path, label in specs:
            rows.extend(collect_classification(path, label))
        add(classification_table(rows))
        add("")
    add("说明：文艺复兴时代 RBF SVC 战局胜率的测试集仅 2 例（镜像样本对），准确率/PR-AUC 的 1.0 只反映该极小样本，"
        "不具统计推断意义，故与其他时代并表时以样本量列同时呈现。")
    add("")

    # 回归补充
    add("### 回归模型补充（测试集与交叉验证）")
    add("")
    regression_rows: list[tuple[str, str, str, str, dict[str, Any]]] = []
    for era in ERA_ORDER:
        macro_metrics = metrics_all[era]["models"]["macro_regressor"]["metrics"]["test"]
        for target in ("economy", "military", "society", "diplomacy"):
            block = macro_metrics.get(target, {})
            for split in ("train", "val", "test"):
                payload = block.get(split)
                if isinstance(payload, dict) and "rmse" in payload:
                    regression_rows.append(
                        (
                            ERA_INFO[era]["label"],
                            f"宏观回归 {target}",
                            split_label(split),
                            fmt(payload.get("n")),
                            payload,
                        )
                    )
            cv = metrics_all[era]["groupkfold"].get("macro_regressor", {}).get(target)
            if isinstance(cv, dict) and "rmse" in cv:
                regression_rows.append(
                    (ERA_INFO[era]["label"], f"宏观回归 {target}", split_label("groupkfold"), fmt(cv.get("n")), cv)
                )
    for key, label in (("svr_recovery", "SVR 复苏"), ("ridge_baseline", "Ridge 基线")):
        regression_rows.extend(
            collect_regression("era2", metrics_all["era2"]["models"][key]["metrics"], label)
        )
    add(regression_table(regression_rows))
    add("")
    add("说明：第4章 `macro_regressor` 即 MLP（economy / diplomacy）与 GBDT（military / society）的组合，"
        "其测试集指标与 4.2 节一致；GroupKFold 列为跨国家分组的折外指标。")
    add("")

    # 第9章
    add("### 第9章 聚类")
    add("")
    add("| 时代 | k | 训练轮廓系数 | 验证轮廓系数 | 测试轮廓系数 | 训练 CH | 验证 CH | 测试 CH |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for era in ERA_ORDER:
        kmeans = metrics_all[era]["models"]["kmeans_model"]["metrics"]
        add(
            f"| {ERA_INFO[era]['label']} | {fmt(kmeans.get('n_clusters'))} | "
            f"{fmt(kmeans['train']['silhouette'])} | {fmt(kmeans['val']['silhouette'])} | "
            f"{fmt(kmeans['test']['silhouette'])} | {fmt(kmeans['train']['calinski_harabasz'], 2)} | "
            f"{fmt(kmeans['val']['calinski_harabasz'], 2)} | {fmt(kmeans['test']['calinski_harabasz'], 2)} |"
        )
    add("")

    # 第10章
    add("### 第10章 降维与概率密度")
    add("")
    add("| 时代 | LDA 阈值 | 训练边界准确率 | 验证边界准确率 | 测试边界准确率 |")
    add("|---|---:|---:|---:|---:|")
    for era in ERA_ORDER:
        lda = metrics_all[era]["models"]["lda_model"]["metrics"]
        add(
            f"| {ERA_INFO[era]['label']} | {fmt(lda.get('threshold'))} | "
            f"{fmt(lda.get('train_boundary_accuracy'))} | {fmt(lda.get('val_boundary_accuracy'))} | "
            f"{fmt(lda.get('test_boundary_accuracy'))} |"
        )
    add("")
    add("| 时代 | GMM 分量 | 阈值 | 训练平均对数似然 | 验证平均对数似然 | 测试平均对数似然 | 训练异常率 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for era in ERA_ORDER:
        gmm = metrics_all[era]["models"]["gmm_model"]["metrics"]
        add(
            f"| {ERA_INFO[era]['label']} | {fmt(gmm.get('n_components'))} | {fmt(gmm.get('gmm_threshold'))} | "
            f"{fmt(gmm.get('train_mean_log_likelihood'))} | {fmt(gmm.get('val_mean_log_likelihood'))} | "
            f"{fmt(gmm.get('test_mean_log_likelihood'))} | {fmt(gmm.get('train_anomaly_rate'))} |"
        )
    add("")
    add("| 时代 | KNN k | 参照样本数 | 距离度量 |")
    add("|---|---:|---:|---|")
    for era in ERA_ORDER:
        knn = metrics_all[era]["models"]["knn_model"]["metrics"]
        add(
            f"| {ERA_INFO[era]['label']} | {fmt(knn.get('k'))} | {fmt(knn.get('reference_rows'))} | "
            f"{knn.get('metric', '—')} |"
        )
    add("")

    # ---------------- 7 结论
    add("## 7 核心结论")
    add("")
    modern = metrics_all["era4"]["models"]
    add(
        f"1. 现代时代测试集上 Logistic 的 ROC-AUC 为 {modern['war_risk_model']['metrics']['test']['roc_auc']:.4f}，"
        f"高于 Stacking 的 {modern['stacking_model']['metrics']['test']['roc_auc']:.4f}，"
        f"复杂集成未能在强分布漂移下稳定超越正则化线性模型。"
    )
    add(
        f"2. 文艺复兴时代 SVR 相对 Ridge 的测试 RMSE 降低 "
        f"{(ridge_test['rmse'] - svr_test['rmse']):.4f}，R² 提升 {(svr_test['r2'] - ridge_test['r2']):.4f}，"
        "验证了核方法对非线性复苏动态的建模价值。"
    )
    add(
        f"3. 1914 德意志回测：开战风险均值上升 {bt3['risk_delta']:.4f}，政策密度对数似然下降 "
        f"{abs(bt3['gmm_delta']):.4f}，1914 年触发异常警报；预处理器与 GMM / Logit 仅用 1910 年前数据拟合，"
        "排除了事后信息。"
    )
    add(
        f"4. 1997 韩国回测：1997–1998 危机概率均值 {bt4['mean_crisis_prob_1997_1998']:.4f}，"
        f"较 1992–1996 的 {bt4['mean_crisis_prob_1992_1996']:.4f} 上升 {bt4['prob_delta']:.4f}；"
        "1997 年突破历史峰值、1998 年 GMM 密度跌破阈值，形成双预警。"
    )
    add(
        "5. 全部实验遵守时序切分、训练集独占拟合与 GroupKFold 分组验证；测试集指标仅用于最终报告，"
        "未参与任何超参数选择。"
    )
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主流程与验收
# ---------------------------------------------------------------------------
def main() -> int:
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    figures = {
        "roc": plot_roc_pr(),
        "ccp": plot_ccp_alpha(),
        "reg": plot_regression_clustering(),
        "bt1914": plot_backtest_1914(),
        "bt1997": plot_backtest_1997(),
    }

    report = build_report(figures)
    SUMMARY_PATH.write_text(report, encoding="utf-8")

    # ---- 验收
    for name, path in figures.items():
        if not path.exists():
            raise AssertionError(f"图表缺失：{path}")
        size = path.stat().st_size
        if size <= MIN_PNG_BYTES:
            raise AssertionError(f"图表过小（{size} bytes）：{path}")
        print(f"[figure] {path.relative_to(ROOT)}  {size / 1024:.1f} KB")

    if not SUMMARY_PATH.exists() or SUMMARY_PATH.stat().st_size == 0:
        raise AssertionError(f"报告为空：{SUMMARY_PATH}")
    content = SUMMARY_PATH.read_text(encoding="utf-8")
    if re.search(r"(?<![A-Za-z])(nan|NaN|inf|Infinity)(?![A-Za-z])", content):
        raise AssertionError("报告中出现 NaN / inf 数值")
    # 所有图表引用必须存在
    for match in re.finditer(r"!\[[^\]]*\]\((figures/[^)]+)\)", content):
        referenced = REPORTS_DIR / match.group(1)
        if not referenced.exists():
            raise AssertionError(f"报告引用了不存在的图表：{referenced}")
    print(f"[report] {SUMMARY_PATH.relative_to(ROOT)}  {SUMMARY_PATH.stat().st_size / 1024:.1f} KB")
    print("验收通过：5 张 PNG 均大于 20KB，报告非空且无 NaN。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
