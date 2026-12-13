"""`war_outcome_model` v3 重训 + NCP 六维权重约束搜索（仅战争结果模型）。

对应契约：`docs/REDESIGN_CONTRACT_v3.md` §6（战争结果重训）与 §9（Q11 / Q24）。

本脚本只处理**战争结果**这一个模型，产出 `models/eraN/bundle_v3.joblib`：

1. **标签语义修正**：只有 era3 的 `war_win` 是真实战争胜负（COW/MID）。era1 的
   `war_win` 是「100 年内崩溃」、era2 是「次年 GDP ≤ -2%」、era4 是「宏观健康度」，
   **不得**用作战争结果标签 → 这三个时代不训练分类器，只产出 `method="lanchester_prior"`
   的兰彻斯特标定参数。
2. **国家标签 + 地图派生省份份额**：把国家历史总量（era1 人口指数、era2 人口、
   era3 军力人员、era4 军备强度）按该时代真实省份集的人力份额分摊到省份，
   再用 `ml_pipeline.combat_features.province_aggregates` 聚合回国家 —— 与运行期
   使用同一个聚合函数，避免训练/推理口径漂移。
3. **NCP 权重约束搜索**：单纯形上做 Dirichlet 采样 + 局部换位爬山，目标函数是
   era3 历史战争胜负的排序一致性（AUC），受 `[0.03, 0.45]` 盒约束与先验 L1 惩罚约束；
   era1/2/4 无真实战争标签，取 era3 搜索解与该时代领域先验的 50/50 混合。
4. **模型**：`Pipeline([imputer, scaler, CalibratedClassifierCV(SVC(rbf), cv=3, ensemble=False)])`
   （sklearn 1.9 已弃用 `SVC(probability=True)`），时间序列 70/15/15 切分 + GroupKFold(5)。
5. **维度回归守卫**：断言特征矩阵列数 == `len(COMBAT_V3_FEATURE_NAMES)`（era2 曾出现
   12 维模型喂 14 维输入的静默错位），并把运行期输入的 1%–99% 分位区间写入 bundle。

用法::

    python -m ml_pipeline.train_combat_v3 --era all
    python -m ml_pipeline.train_combat_v3 --era era3 --force
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.military import clear_ncp_weights_cache, ncp_weights  # noqa: E402
from ml_pipeline.combat_features import (  # noqa: E402
    COMBAT_V3_FEATURE_NAMES,
    CombatScaling,
    aggregate_cinc,
    combat_feature_vector,
    combat_power_v3_aggregate,
    lanchester_prior,
    province_aggregates,
)

PROCESSED = ROOT / "data" / "processed"
MAPS = ROOT / "data" / "maps"
MODELS = ROOT / "models"

FEATURE_SCHEMA_VERSION = 3
BUNDLE_FAMILY = "v3"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
WEIGHT_FLOOR = 0.03
WEIGHT_CAP = 0.45
WEIGHT_PRIOR_L1 = 0.30
DIRICHLET_STRENGTH = 10.0
SEARCH_SAMPLES = 6000
SEARCH_SEED = 11
#: 运行期国力标量取值区间（`strength_to_cinc` 值域），用于 1%–99% 分位覆盖检查
RUNTIME_STRENGTH_GRID = tuple(round(0.02 + 0.28 * index / 10.0, 4) for index in range(11))


# ---------------------------------------------------------------------------
# 时代规格
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EraSpec:
    """每个时代的标签语义、国家键与地图总量来源（全部来自历史面板列）。"""

    short: str
    era_id: str
    csv_name: str
    map_dir: str
    group_col: str
    year_col: str
    manpower_col: str
    manpower_transform: str
    label_col: str
    authentic_war_label: bool
    label_note: str
    prior_weights: tuple[float, ...]
    strength_proxy_col: str
    tech_col: str | None = None
    tech_scale: float | None = None
    #: 面板列 → 地图 `owner_id` 的桥接列（面板 COW 码与地图本地码不一致时使用）
    map_code_col: str | None = None

    @property
    def owner_col(self) -> str:
        return self.map_code_col or self.group_col

    @property
    def csv_path(self) -> Path:
        return PROCESSED / self.csv_name

    @property
    def map_path(self) -> Path:
        return MAPS / self.map_dir / "provinces.index.json"

    @property
    def models_dir(self) -> Path:
        return MODELS / self.short


ERA_SPECS: dict[str, EraSpec] = {
    "era1": EraSpec(
        short="era1",
        era_id="era1_ancient",
        csv_name="era1.csv",
        map_dir="era1",
        group_col="polity_id",
        year_col="year",
        manpower_col="log_population",
        manpower_transform="log10_population_hundredths",
        label_col="war_win",
        authentic_war_label=False,
        label_note=(
            "era1 `war_win` = 该世纪有外部战争（ExternalW ≥ 0.5）且下一世纪疆域扩大（PolTerr 增长 > 0）；"
            "是「战争结果/领土收益」代理，不是战争爆发或战役胜负 → 不训练真实战争分类器。"
        ),
        prior_weights=(0.22, 0.34, 0.18, 0.12, 0.06, 0.08),
        strength_proxy_col="polity_power",
        tech_col="miltech",
        tech_scale=28.0,
    ),
    "era2": EraSpec(
        short="era2",
        era_id="era2_renaissance",
        csv_name="era2.csv",
        map_dir="era2",
        group_col="country_code",
        year_col="year",
        manpower_col="pop",
        manpower_transform="population_thousands",
        label_col="war_win",
        authentic_war_label=False,
        label_note=(
            "era2 `war_win` = Seshat 同 NGA 政体该世纪有外部战争且下一世纪疆域扩大（PolTerr 增长 > 0）；"
            "是「战争结果/领土收益」代理，不是战争爆发或战役胜负 → 不训练真实战争分类器。"
        ),
        prior_weights=(0.28, 0.30, 0.16, 0.12, 0.09, 0.05),
        strength_proxy_col="gdppc",
        tech_col="seshat_miltech",
        tech_scale=31.0,
    ),
    "era3": EraSpec(
        short="era3",
        era_id="era3_imperial",
        csv_name="era3.csv",
        map_dir="era3",
        group_col="country_code",
        year_col="year",
        manpower_col="milper",
        manpower_transform="military_personnel_thousands",
        label_col="war_win",
        authentic_war_label=True,
        label_note=(
            "era3 `war_win` 为 COW/MID 真实战争胜负；只用 "
            "`mid_participation>0` 或 `war_onset_next==1` 的行，共 85 条有标签样本。"
        ),
        prior_weights=(0.28, 0.30, 0.16, 0.12, 0.09, 0.05),
        strength_proxy_col="cinc",
        tech_col=None,
        tech_scale=None,
        map_code_col="map_code",
    ),
    "era4": EraSpec(
        short="era4",
        era_id="era4_modern",
        csv_name="era4.csv",
        map_dir="era4",
        group_col="country_code",
        year_col="year",
        manpower_col="military_idx",
        manpower_transform="military_index_tenths",
        label_col="war_win",
        authentic_war_label=False,
        label_note=(
            "era4 `war_win` 实测为宏观健康度标签（2259/2491 非空、均值≈0.67），"
            "不是战争胜负 → 不训练分类器。"
        ),
        prior_weights=(0.24, 0.22, 0.14, 0.16, 0.14, 0.10),
        strength_proxy_col="military_expenditure",
        tech_col="tech_rd",
        tech_scale=100.0,
    ),
}


# ---------------------------------------------------------------------------
# 数据加载与省份份额索引
# ---------------------------------------------------------------------------
def _manpower_series(spec: EraSpec, frame: pd.DataFrame) -> pd.Series:
    """把该时代的历史总量列换算成「人力当量」（仅相对大小有意义，标度会被 CD 拟合吸收）。"""
    raw = pd.to_numeric(frame[spec.manpower_col], errors="coerce")
    transform = spec.manpower_transform
    if transform == "log10_population_hundredths":
        # 人口以 log10 千人给出 → 还原为千人的 1/100，避免 10**4.7 的数值爆炸
        return (10.0 ** raw) / 100.0
    if transform == "military_index_tenths":
        return raw * 10.0
    return raw


class EraProvinceIndex:
    """按「省份人力份额」标准化的省份聚合缓存（每时代构建一次）。

    省份原生的 `manpower` 被份额化（Σ≈1），国家级历史总量在取用时按国家-年相乘，
    因此 `province_aggregates` 只跑一次，逐年份只做一次乘法即可。
    """

    def __init__(self, spec: EraSpec, provinces: dict[str, Any]) -> None:
        self.spec = spec
        self.raw = provinces
        owners = {
            str(province.get("owner_id"))
            for province in provinces.values()
            if isinstance(province, dict) and province.get("owner_id")
        }
        share_provinces: dict[str, dict[str, Any]] = {}
        for pid, province in provinces.items():
            if not isinstance(province, dict):
                continue
            copy = dict(province)
            copy["manpower"] = float(province.get("manpower", 0.0) or 0.0)
            share_provinces[str(pid)] = copy
        totals: dict[str, float] = {}
        for code in owners:
            totals[code] = sum(
                p["manpower"] for p in share_provinces.values() if p.get("owner_id") == code
            )
        for province in share_provinces.values():
            total = totals.get(str(province.get("owner_id")), 0.0)
            province["manpower"] = (
                province["manpower"] / total if total > 0 else 0.0
            )
        self.share_provinces = share_provinces
        self.base: dict[str, dict[str, float]] = {
            code: province_aggregates(share_provinces, code) for code in sorted(owners)
        }
        #: 地图原生人力总量（未份额化），用于「只有地图、没有国家面板」的时代
        self.raw_manpower: dict[str, float] = {
            code: float(
                sum(
                    float(p.get("manpower", 0.0) or 0.0)
                    for p in provinces.values()
                    if isinstance(p, dict) and str(p.get("owner_id")) == code
                )
            )
            for code in sorted(owners)
        }
        self._scaler_keys = ("core_manpower", "manpower_total")

    def has(self, code: str) -> bool:
        return str(code) in self.base

    def aggregate(self, code: str, manpower_total: float) -> dict[str, float]:
        """把份额聚合还原为国家-年的绝对聚合量（人力维按 `manpower_total` 缩放）。"""
        base = self.base[str(code)]
        out = dict(base)
        scale = max(0.0, float(manpower_total))
        for key in self._scaler_keys:
            out[key] = float(base[key]) * scale
        return out

    def mean_aggregate(
        self, codes: list[str], manpower: dict[str, float]
    ) -> dict[str, float] | None:
        """同一年份内其他国家的聚合量均值（作为「对手综合画像」）。"""
        usable = [code for code in codes if self.has(code)]
        if not usable:
            return None
        keys = self.base[usable[0]].keys()
        scaled = [self.aggregate(code, manpower.get(code, 0.0)) for code in usable]
        return {
            key: float(np.mean([row[key] for row in scaled]))
            for key in keys
        }


@dataclass
class _RawRow:
    """一个国家-年的原始聚合（尚未绑定战力标量）。"""

    owner: str
    label_group: str
    year: int
    manpower: float
    agg: dict[str, float]
    strength: float | None


def _era_raw_rows(
    spec: EraSpec, panel: pd.DataFrame, index: EraProvinceIndex
) -> list[_RawRow]:
    """抽取「国家-年 → 地图省份聚合」的原始行。

    * era3：面板自带 COW↔地图码桥接列（`map_code`）与权威 `cinc`，可用**国家历史总量**
      按省份人力份额分摊后再聚合回去；
    * era1/2/4：面板的国家标识（Seshat polity_id / 本地国家码）与地图 `owner_id`
      完全对不上（era1 0/192、era2 0/12、era4 5/47），**不存在**可用的对应表 →
      只用该时代真实省份集自身的国家分布，`national totals` 退化为地图原生人力总量。
      这三个时代本来也不训练分类器，该分支只服务于标度拟合与运行期分位守卫。
    """
    if spec.authentic_war_label:
        manpower = _manpower_series(spec, panel).to_numpy(dtype=float)
        strength = (
            pd.to_numeric(panel[spec.strength_proxy_col], errors="coerce").to_numpy(dtype=float)
            if spec.strength_proxy_col in panel
            else np.full(len(panel), np.nan)
        )
        owners = panel[spec.owner_col].astype(str).to_numpy()
        groups = panel[spec.group_col].astype(str).to_numpy()
        years = pd.to_numeric(panel[spec.year_col], errors="coerce").to_numpy(dtype=float)
        rows: list[_RawRow] = []
        for position in range(len(panel)):
            owner = owners[position]
            if not index.has(owner) or not np.isfinite(manpower[position]):
                continue
            if not np.isfinite(years[position]):
                continue
            mp = float(manpower[position])
            rows.append(
                _RawRow(
                    owner=owner,
                    label_group=groups[position],
                    year=int(years[position]),
                    manpower=mp,
                    agg=index.aggregate(owner, mp),
                    strength=(
                        float(strength[position])
                        if np.isfinite(strength[position])
                        else None
                    ),
                )
            )
        return rows
    rows = []
    for owner in sorted(index.base):
        mp = float(index.raw_manpower.get(owner, 0.0))
        rows.append(
            _RawRow(
                owner=owner,
                label_group=owner,
                year=0,
                manpower=mp,
                agg=index.aggregate(owner, mp),
                strength=None,
            )
        )
    return rows


def _era_scaling(rows: list[_RawRow]) -> CombatScaling:
    """用该时代全部聚合行的中位数拟合省份聚合标度常量（饱和参考点）。"""
    default = CombatScaling()
    if not rows:
        return default
    cp3_values = [combat_power_v3_aggregate(row.agg) for row in rows]
    prod_values = [float(row.agg["production_total"]) for row in rows]
    mp_values = [float(row.agg["manpower_total"]) for row in rows]
    dev_values = [float(row.agg["mean_development"]) for row in rows]
    return CombatScaling(
        army_unit=default.army_unit,
        cp3_k=max(1e-6, float(np.median(cp3_values))),
        prod_k=max(1e-6, float(np.median(prod_values))),
        manpower_k=max(1e-6, float(np.median(mp_values))),
        dev_scale=max(1e-6, float(np.percentile(dev_values, 95))),
    )


def _bind_strength(
    rows: list[_RawRow],
    spec: EraSpec,
    scaling: CombatScaling,
    weights: tuple[float, ...],
) -> pd.DataFrame:
    """把每一行绑定到 `[0.02, 0.30]` 国力标量（运行期 `_strength` 同量纲）。"""
    records = []
    for row in rows:
        strength = row.strength
        if strength is None or not np.isfinite(strength):
            strength = aggregate_cinc(
                row.agg,
                0.0,
                era_id=spec.era_id,
                weights=weights,
                scaling=scaling,
            )
        records.append(
            {
                "owner": row.owner,
                "group": row.label_group,
                "year": row.year,
                "manpower": row.manpower,
                "strength": float(strength),
            }
        )
    return pd.DataFrame(records, columns=["owner", "group", "year", "manpower", "strength"])


# ---------------------------------------------------------------------------
# 运行期分布守卫
# ---------------------------------------------------------------------------
def _runtime_reference_vectors(
    scaling: CombatScaling, weights: tuple[float, ...], era_id: str
) -> list[dict[str, float]]:
    """运行期真实调用形态：`predict_war_outcome(strength_self, strength_enemy)` 的标量分支。"""
    rows = []
    for self_strength in RUNTIME_STRENGTH_GRID:
        for enemy_strength in RUNTIME_STRENGTH_GRID:
            rows.append(
                combat_feature_vector(
                    None,
                    None,
                    0.0,
                    0.0,
                    era_id=era_id,
                    weights=weights,
                    scaling=scaling,
                    cinc_self=self_strength,
                    cinc_enemy=enemy_strength,
                )
            )
    return rows


def _feature_quantiles(
    table: pd.DataFrame, scaling: CombatScaling, weights: tuple[float, ...], era_id: str
) -> tuple[dict[str, dict[str, float]], bool]:
    """训练矩阵 1%/99% 分位，并扩宽到覆盖运行期标量网格（记录是否扩宽）。"""
    quantiles: dict[str, dict[str, float]] = {}
    widened = False
    runtime = pd.DataFrame(_runtime_reference_vectors(scaling, weights, era_id))
    for name in COMBAT_V3_FEATURE_NAMES:
        column = table[name].to_numpy(dtype=float)
        low = float(np.percentile(column, 1))
        high = float(np.percentile(column, 99))
        if name in runtime:
            runtime_column = runtime[name].to_numpy(dtype=float)
            new_low = min(low, float(runtime_column.min()))
            new_high = max(high, float(runtime_column.max()))
            if (new_low, new_high) != (low, high):
                widened = True
            low, high = new_low, new_high
        quantiles[name] = {"q01": round(low, 6), "q99": round(high, 6)}
    return quantiles, widened


def _assert_feature_contract(
    table: pd.DataFrame,
    quantiles: dict[str, dict[str, float]],
    scaling: CombatScaling,
    weights: tuple[float, ...],
    era_id: str,
) -> None:
    """维度 + 分布回归守卫（前置 assert，失败即中止训练）。"""
    assert list(table.columns) == list(COMBAT_V3_FEATURE_NAMES), (
        "维度回归：特征列顺序与 COMBAT_V3_FEATURE_NAMES 不一致 "
        f"（表={list(table.columns)}）"
    )
    assert table.shape[1] == len(COMBAT_V3_FEATURE_NAMES), (
        f"维度回归：模型训练列数 {table.shape[1]} != {len(COMBAT_V3_FEATURE_NAMES)}"
    )
    assert np.isfinite(table.to_numpy(dtype=float)).all(), "特征矩阵含 NaN/inf"
    for row in _runtime_reference_vectors(scaling, weights, era_id):
        for name, value in row.items():
            assert quantiles[name]["q01"] - 1e-9 <= value <= quantiles[name]["q99"] + 1e-9, (
                f"运行期输入越界：{name}={value} 不在 "
                f"[{quantiles[name]['q01']}, {quantiles[name]['q99']}] 内"
            )


# ---------------------------------------------------------------------------
# 特征表构建
# ---------------------------------------------------------------------------
def _war_rows(spec: EraSpec, panel: pd.DataFrame) -> pd.DataFrame:
    """筛出可用于战争结果建模的行（仅 era3 有真实标签）。"""
    if not spec.authentic_war_label:
        return panel.iloc[0:0]
    label = pd.to_numeric(panel[spec.label_col], errors="coerce")
    mask = label.notna()
    participation = pd.to_numeric(panel.get("mid_participation"), errors="coerce").fillna(0.0)
    onset = pd.to_numeric(panel.get("war_onset_next"), errors="coerce").fillna(0.0)
    mask &= (participation > 0) | (onset == 1)
    return panel.loc[mask].copy()


def build_feature_table(
    spec: EraSpec,
    source: pd.DataFrame,
    index: EraProvinceIndex,
    scaling: CombatScaling,
    weights: tuple[float, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建「每行 = 一次双边配对」的特征表（含镜像行）。"""
    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    if source.empty:
        return pd.DataFrame(columns=list(COMBAT_V3_FEATURE_NAMES)), pd.DataFrame(
            columns=["year", "group", "is_mirror", "feature_source"]
        )
    for year, group in source.groupby("year", sort=True):
        codes = [str(code) for code in group["owner"].to_numpy()]
        labels = [str(code) for code in group["group"].to_numpy()]
        manpower_map = {
            str(code): float(mp)
            for code, mp in zip(codes, group["manpower"].to_numpy())
            if np.isfinite(mp)
        }
        strength_map = {
            str(code): float(value)
            for code, value in zip(codes, group["strength"].to_numpy())
            if np.isfinite(value)
        }
        present = [code for code in codes if index.has(code)]
        if len(present) < 2:
            continue
        aggregate_cache = {
            code: index.aggregate(code, manpower_map.get(code, 0.0)) for code in present
        }
        for code in present:
            peers = [peer for peer in present if peer != code]
            if not peers:
                continue
            rival = index.mean_aggregate(peers, manpower_map)
            if rival is None:
                continue
            self_agg = aggregate_cache[code]
            strength_self = strength_map.get(code, float("nan"))
            strength_rival = float(
                np.nanmean(
                    [strength_map.get(peer, np.nan) for peer in peers]
                )
            )
            label_group = labels[codes.index(code)]
            forward = combat_feature_vector(
                self_agg,
                rival,
                0.0,
                0.0,
                era_id=spec.era_id,
                weights=weights,
                scaling=scaling,
                cinc_self=None if not np.isfinite(strength_self) else strength_self,
                cinc_enemy=None if not np.isfinite(strength_rival) else strength_rival,
            )
            backward = combat_feature_vector(
                rival,
                self_agg,
                0.0,
                0.0,
                era_id=spec.era_id,
                weights=weights,
                scaling=scaling,
                cinc_self=None if not np.isfinite(strength_rival) else strength_rival,
                cinc_enemy=None if not np.isfinite(strength_self) else strength_self,
            )
            for features, is_mirror in ((forward, False), (backward, True)):
                rows.append(features)
                meta.append(
                    {
                        "year": int(year),
                        "group": label_group,
                        "is_mirror": is_mirror,
                        "feature_source": "national labels + map-derived province shares",
                    }
                )
    table = pd.DataFrame(rows, columns=list(COMBAT_V3_FEATURE_NAMES))
    meta_frame = pd.DataFrame(meta, columns=["year", "group", "is_mirror", "feature_source"])
    return table, meta_frame


def build_war_pairs(
    spec: EraSpec,
    war: pd.DataFrame,
    source: pd.DataFrame,
    index: EraProvinceIndex,
    scaling: CombatScaling,
    weights: tuple[float, ...],
) -> pd.DataFrame:
    """era3 真实战争行 → 配对样本（含镜像行），用于分类器训练与权重搜索。

    `source` 是 `_bind_strength` 输出的国家-年表；战争行按 `(year, group)` 关联。
    """
    columns = [
        "year",
        "group",
        "is_mirror",
        "label",
        "strength_self",
        "strength_enemy",
        *COMBAT_V3_FEATURE_NAMES,
    ]
    if war.empty or source.empty:
        return pd.DataFrame(columns=columns)
    lookup = {
        (int(year), str(group)): row
        for (year, group), row in zip(
            zip(source["year"].to_numpy(), source["group"].to_numpy()),
            source.to_dict("records"),
        )
    }
    by_year = {int(year): group for year, group in source.groupby("year", sort=True)}
    rows: list[dict[str, Any]] = []
    for _, record in war.iterrows():
        year = int(record[spec.year_col])
        label_group = str(record[spec.group_col])
        hit = lookup.get((year, label_group))
        if hit is None:
            continue
        code = str(hit["owner"])
        group = by_year.get(year)
        if group is None or not index.has(code):
            continue
        codes = [str(value) for value in group["owner"].to_numpy()]
        manpower_map = {
            str(value): float(mp)
            for value, mp in zip(codes, group["manpower"].to_numpy())
            if np.isfinite(mp)
        }
        strength_map = {
            str(value): float(value_strength)
            for value, value_strength in zip(codes, group["strength"].to_numpy())
            if np.isfinite(value_strength)
        }
        peers = [peer for peer in codes if peer != code and index.has(peer)]
        if not peers:
            continue
        rival = index.mean_aggregate(peers, manpower_map)
        if rival is None:
            continue
        self_agg = index.aggregate(code, manpower_map.get(code, 0.0))
        strength_self = float(hit["strength"])
        strength_rival = float(
            np.nanmean([strength_map.get(peer, np.nan) for peer in peers])
        )
        if not (np.isfinite(strength_self) and np.isfinite(strength_rival)):
            continue
        label = 1 if float(record[spec.label_col]) >= 0.5 else 0
        for is_mirror, (left, right, c_left, c_right, flip) in enumerate(
            (
                (self_agg, rival, strength_self, strength_rival, 0),
                (rival, self_agg, strength_rival, strength_self, 1),
            )
        ):
            features = combat_feature_vector(
                left,
                right,
                0.0,
                0.0,
                era_id=spec.era_id,
                weights=weights,
                scaling=scaling,
                cinc_self=c_left,
                cinc_enemy=c_right,
            )
            rows.append(
                {
                    "year": year,
                    "group": label_group,
                    "is_mirror": bool(is_mirror),
                    "label": label if not flip else 1 - label,
                    "strength_self": float(c_left),
                    "strength_enemy": float(c_right),
                    **features,
                }
            )
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# NCP 六维权重约束搜索
# ---------------------------------------------------------------------------
def _project_simplex(weights: np.ndarray) -> np.ndarray:
    """盒约束 `[0.03, 0.45]` + 单纯形投影（交替裁剪-归一化至收敛）。"""
    out = np.asarray(weights, dtype=float)
    out = np.clip(out, 1e-9, None)
    out = out / out.sum()
    for _ in range(12):
        clipped = np.clip(out, WEIGHT_FLOOR, WEIGHT_CAP)
        clipped = clipped / clipped.sum()
        if np.allclose(clipped, out, atol=1e-12):
            return clipped
        out = clipped
    return out


def _ncp_dimension_matrix(spec: EraSpec, panel: pd.DataFrame) -> np.ndarray:
    """面板六维 NCP 分项（0–1）：经济/军事/社会/外交/科技/人力。"""
    def _norm(name: str, fallback: float = 0.5) -> np.ndarray:
        if name not in panel:
            return np.full(len(panel), fallback)
        values = pd.to_numeric(panel[name], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        if finite.sum() == 0:
            return np.full(len(panel), fallback)
        fill = float(np.nanmedian(values))
        values = np.where(finite, values, fill)
        return np.clip(values / 100.0, 0.0, 1.0)

    eco = _norm("economy_idx")
    mil = _norm("military_idx")
    soc = _norm("society_idx")
    dip = _norm("diplomacy_idx")
    if spec.tech_col and spec.tech_col in panel:
        tech_raw = pd.to_numeric(panel[spec.tech_col], errors="coerce").to_numpy(dtype=float)
        scale = float(spec.tech_scale or 100.0)
        tech = np.clip(np.nan_to_num(tech_raw, nan=scale / 2.0) / max(1e-9, scale), 0.0, 1.0)
    else:
        tech = np.full(len(panel), 0.5)
    manpower = _manpower_series(spec, panel).to_numpy(dtype=float)
    finite = np.isfinite(manpower)
    if finite.sum():
        manpower = np.where(finite, manpower, float(np.nanmedian(manpower[finite])))
        k = max(1e-9, float(np.nanmedian(manpower)))
        mp = manpower / (manpower + k)
    else:
        mp = np.full(len(panel), 0.5)
    return np.column_stack([eco, mil, soc, dip, tech, mp])


def _pair_score(ncp: np.ndarray, years: np.ndarray) -> np.ndarray:
    """本国 NCP / (本国 NCP + 同年其他国 NCP 均值)。"""
    series = pd.Series(ncp)
    total = series.groupby(years).transform("sum").to_numpy()
    count = series.groupby(years).transform("count").to_numpy()
    peer = (total - ncp) / np.maximum(1e-9, count - 1.0)
    return ncp / np.maximum(1e-12, ncp + peer)


def search_ncp_weights(
    spec: EraSpec, panel: pd.DataFrame, train_years: set[int]
) -> dict[str, Any]:
    """在单纯形上做 Dirichlet 采样 + 局部换位爬山，最大化历史战争胜负排序一致性。"""
    prior = np.asarray(spec.prior_weights, dtype=float)
    if not spec.authentic_war_label:
        return {
            "weights": tuple(prior),
            "source": "prior_only",
            "objective": None,
            "search": None,
        }
    dims = _ncp_dimension_matrix(spec, panel)
    years = pd.to_numeric(panel[spec.year_col], errors="coerce").to_numpy()
    war = _war_rows(spec, panel)
    mask = war[spec.year_col].astype(int).isin(train_years).to_numpy()
    war = war.loc[mask]
    if war.empty:
        return {"weights": tuple(prior), "source": "prior_only", "objective": None, "search": None}
    labels = (pd.to_numeric(war[spec.label_col], errors="coerce") >= 0.5).to_numpy(dtype=int)
    war_index = war.index.to_numpy()

    def objective(candidate: np.ndarray) -> float:
        if labels.size == 0 or len(np.unique(labels)) < 2:
            return float("-inf")
        score = _pair_score(dims @ candidate, years)[war_index]
        return float(roc_auc_score(labels, score)) - WEIGHT_PRIOR_L1 * float(
            np.abs(candidate - prior).sum()
        )

    rng = np.random.default_rng(SEARCH_SEED)
    alpha = np.maximum(prior, 1e-3) * DIRICHLET_STRENGTH
    best_score = float("-inf")
    best_weights = _project_simplex(prior)
    for _ in range(SEARCH_SAMPLES):
        candidate = _project_simplex(rng.dirichlet(alpha))
        score = objective(candidate)
        if score > best_score:
            best_score, best_weights = score, candidate
    # 局部爬山：每次把 step 权重从一维搬到另一维，直到无改进
    current, current_score = best_weights.copy(), best_score
    improved = True
    while improved:
        improved = False
        for step in (0.05, 0.02, 0.01, 0.005):
            for source in range(6):
                for target in range(6):
                    if source == target:
                        continue
                    candidate = current.copy()
                    candidate[source] -= step
                    candidate[target] += step
                    if candidate[source] < WEIGHT_FLOOR or candidate[target] > WEIGHT_CAP:
                        continue
                    candidate = _project_simplex(candidate)
                    score = objective(candidate)
                    if score > current_score + 1e-9:
                        current, current_score, improved = candidate, score, True
    searched = tuple(float(value) for value in _project_simplex(current))
    score_prior = objective(_project_simplex(prior))
    return {
        "weights": searched,
        "source": "constrained_search",
        "objective": {
            "metric": "era3_war_win_pair_auc_minus_prior_l1",
            "train_auc_searched": round(
                float(roc_auc_score(labels, _pair_score(dims @ np.asarray(searched), years)[war_index])), 4
            ),
            "train_auc_prior": round(
                float(roc_auc_score(labels, _pair_score(dims @ _project_simplex(prior), years)[war_index])), 4
            ),
            "penalized_score_searched": round(float(current_score), 6),
            "penalized_score_prior": round(float(score_prior), 6),
        },
        "search": {
            "method": "dirichlet_sampling + coordinate_hill_climb",
            "samples": SEARCH_SAMPLES,
            "seed": SEARCH_SEED,
            "dirichlet_strength": DIRICHLET_STRENGTH,
            "simplex_floor": WEIGHT_FLOOR,
            "simplex_cap": WEIGHT_CAP,
            "prior_l1_penalty": WEIGHT_PRIOR_L1,
            "objective_rows": int(labels.size),
            "train_years": sorted(train_years),
        },
    }


def _round_weights(values: Any, digits: int = 6) -> tuple[float, ...]:
    """四舍五入到 ``digits`` 位，并把残差并入最大项，保证六维权重和严格为 1。"""
    rounded = [round(float(value), digits) for value in values]
    residual = round(1.0 - sum(rounded), digits)
    if residual:
        index = max(range(len(rounded)), key=lambda position: rounded[position])
        rounded[index] = round(rounded[index] + residual, digits)
    return tuple(rounded)


def derive_era_weights(
    searched: tuple[float, ...], prior: tuple[float, ...], *, transfer: bool
) -> tuple[float, ...]:
    """era1/2/4 无真实战争标签 → era3 搜索解与本地领域先验 50/50 混合。"""
    if not transfer:
        return tuple(round(float(value), 6) for value in searched)
    blended = 0.5 * np.asarray(searched, dtype=float) + 0.5 * np.asarray(prior, dtype=float)
    projected = _project_simplex(blended)
    return tuple(round(float(value), 6) for value in projected)


ERA3_WEIGHTS_CACHE = ROOT / "data" / "raw" / "ncp_weights_era3_reference.json"


def era3_reference_weights() -> tuple[float, ...]:
    """取 era3 搜索解（era1/2/4 权重混合的基准）。

    优先级：era3 metrics.json → `data/raw/ncp_weights_era3_reference.json` 缓存
    → 现场在 era3 面板上跑一次搜索（并回写缓存）。
    """
    metrics_path = ERA_SPECS["era3"].models_dir / "metrics.json"
    if metrics_path.exists():
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            values = payload["war_outcome_model_v3"]["ncp_weights"]["weights"]
            if len(values) == 6:
                return tuple(float(value) for value in values)
        except Exception:
            pass
    if ERA3_WEIGHTS_CACHE.exists():
        try:
            values = json.loads(ERA3_WEIGHTS_CACHE.read_text(encoding="utf-8"))["weights"]
            if len(values) == 6:
                return tuple(float(value) for value in values)
        except Exception:
            pass
    spec = ERA_SPECS["era3"]
    panel = pd.read_csv(spec.csv_path)
    index = EraProvinceIndex(spec, json.loads(spec.map_path.read_text(encoding="utf-8")))
    train_years, _, _ = _time_split(pd.to_numeric(panel[spec.year_col]).to_numpy())
    values = search_ncp_weights(spec, panel, train_years)["weights"]
    _write_era3_weights_cache(values)
    return values


def _write_era3_weights_cache(weights: tuple[float, ...]) -> None:
    ERA3_WEIGHTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ERA3_WEIGHTS_CACHE.write_text(
        json.dumps(
            {
                "weights": [round(float(value), 6) for value in weights],
                "source": "ml_pipeline.train_combat_v3.search_ncp_weights",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 分类器训练
# ---------------------------------------------------------------------------
def _runtime_feature_matrix(war_table: pd.DataFrame) -> np.ndarray:
    """同一批事件在**运行期输入形态**（只有两个实力标量）下的 12 维特征矩阵。"""
    scaling = war_table.attrs.get("combat_scaling")
    weights = war_table.attrs.get("ncp_weights")
    era_id = str(war_table.attrs.get("era_id", "era3_imperial"))
    if scaling is None or weights is None:
        raise ValueError("war_table 缺少 combat_scaling / ncp_weights 属性")
    rows = [
        combat_feature_vector(
            None,
            None,
            cinc_self=float(self_strength),
            cinc_enemy=float(enemy_strength),
            era_id=era_id,
            weights=tuple(weights),
            scaling=scaling,
        )
        for self_strength, enemy_strength in zip(
            war_table["strength_self"].to_numpy(dtype=float),
            war_table["strength_enemy"].to_numpy(dtype=float),
        )
    ]
    return np.array(
        [[float(row[name]) for name in COMBAT_V3_FEATURE_NAMES] for row in rows],
        dtype=float,
    )


def _time_split(years: np.ndarray) -> tuple[set[int], set[int], set[int]]:
    unique = sorted(set(int(year) for year in years))
    count = len(unique)
    if count < 3:
        return set(unique), set(), set()
    train_end = max(1, int(round(count * SPLIT_FRACTIONS[0])))
    val_end = max(train_end + 1, int(round(count * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1]))))
    return set(unique[:train_end]), set(unique[train_end:val_end]), set(unique[val_end:])


def _calibration_cv(
    y: np.ndarray, groups: np.ndarray, n_splits: int = 5
) -> Any:
    """校准器内部 CV：按 ``(year, event)`` 分组，保证镜像对不跨折泄露。

    镜像行是同一战争事件的左右互换，若被随机分到训练/校准两侧，概率校准会
    直接记住事件，从而系统性高估运行期判别力。分组数不足或单类折时退回 ``3``。
    """
    n_groups = len(np.unique(groups))
    for splits in range(min(n_splits, n_groups), 1, -1):
        try:
            pairs = list(GroupKFold(n_splits=splits).split(np.zeros(len(y)), y, groups))
        except ValueError:
            continue
        if all(len(np.unique(y[train])) > 1 for train, _ in pairs):
            return [(train, test) for train, test in pairs]
    return 3


def _build_model(
    c_value: float,
    gamma: Any,
    y: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> Pipeline:
    cv: Any = 3
    if y is not None and groups is not None:
        cv = _calibration_cv(np.asarray(y), np.asarray(groups))
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=c_value, gamma=gamma, random_state=42),
                    cv=cv,
                    ensemble=False,
                ),
            ),
        ]
    )


def _score_split(model: Pipeline, x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    if x.size == 0:
        return {"auc": None, "brier": None, "n": 0}
    probability = model.predict_proba(x)[:, 1]
    auc = float(roc_auc_score(y, probability)) if len(np.unique(y)) > 1 else None
    return {
        "auc": None if auc is None else round(auc, 4),
        "brier": round(float(brier_score_loss(y, probability)), 4),
        "n": int(y.size),
    }


def _fold_scores(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    c_value: float,
    gamma: Any,
    x_runtime: np.ndarray | None = None,
) -> dict[str, Any]:
    """GroupKFold(5) 按「战争年份」分组交叉验证：返回 OOF 概率与折内指标。

    ``x_runtime`` 是同一批事件在**运行期输入形态**（只有两个实力标量）下的特征矩阵，
    折内模型额外对它做预测，用于诚实地度量「部署后真正可用的判别力」。
    """
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return {"n_splits": 0, "auc_mean": None, "auc_std": None, "brier_mean": None, "oof": None}
    oof = np.full(y.shape, np.nan, dtype=float)
    oof_runtime = np.full(y.shape, np.nan, dtype=float) if x_runtime is not None else None
    aucs: list[float] = []
    briers: list[float] = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(x, y, groups):
        if len(np.unique(y[train_idx])) < 2:
            continue
        model = _build_model(
            c_value, gamma, y[train_idx], groups[train_idx]
        ).fit(x[train_idx], y[train_idx])
        probability = model.predict_proba(x[test_idx])[:, 1]
        oof[test_idx] = probability
        if oof_runtime is not None:
            oof_runtime[test_idx] = model.predict_proba(x_runtime[test_idx])[:, 1]
        if len(np.unique(y[test_idx])) > 1:
            aucs.append(float(roc_auc_score(y[test_idx], probability)))
        briers.append(float(brier_score_loss(y[test_idx], probability)))
    scored = np.isfinite(oof)
    overall_auc = (
        float(roc_auc_score(y[scored], oof[scored]))
        if scored.any() and len(np.unique(y[scored])) > 1
        else None
    )
    return {
        "n_splits": int(n_splits),
        "group_col": "war_year",
        "auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
        "auc_std": round(float(np.std(aucs)), 4) if aucs else None,
        "brier_mean": round(float(np.mean(briers)), 4) if briers else None,
        "auc_pooled_oof": None if overall_auc is None else round(overall_auc, 4),
        "fold_count_scored": len(aucs),
        "oof": oof if scored.any() else None,
        "oof_runtime": oof_runtime,
    }


RUNTIME_FUSION = "prior_anchor_additive"
MAX_MODEL_SHIFT = 0.5
#: 运行期 OOF Brier 达到该阈值（≈随机猜）时给模型权重设上限，避免先验被噪声覆盖。
RUNTIME_RANDOM_BRIER = 0.25
RUNTIME_MODEL_WEIGHT_CAP = 0.35


def _lanchester_calibration(
    oof_runtime: np.ndarray | None,
    oof_rich: np.ndarray | None,
    y: np.ndarray,
    prior: np.ndarray,
) -> dict[str, Any]:
    """在运行期形态的 OOF 概率上标定「先验锚点 + 有界模型修正」的混合强度。

    运行期融合式（训练期与 ``backend/inference.py`` 完全一致）::

        win = clip(prior + model_weight * (p_model - 0.5), 0.02, 0.98)

    即分类器只在兰彻斯特先验上做**有界加性修正**，不会把「压倒性优势」拉回 0.5 附近。
    """
    empty = {
        "anchor": "lanchester_prior",
        "prior_weight": 1.0,
        "model_weight": 0.0,
        "fit_scope": "none",
        "fusion": RUNTIME_FUSION,
    }
    if oof_runtime is None or y.size == 0 or len(np.unique(y)) < 2:
        return empty
    usable = np.isfinite(oof_runtime)
    if usable.sum() == 0 or len(np.unique(y[usable])) < 2:
        return empty
    probability = oof_runtime[usable]
    labels = y[usable]
    prior_values = prior[usable]
    prior_brier = float(brier_score_loss(labels, prior_values))
    runtime_brier = float(brier_score_loss(labels, probability))
    grid = np.linspace(0.0, 1.0, 21)
    losses = [
        float(
            brier_score_loss(
                labels,
                np.clip(prior_values + weight * (probability - 0.5), 0.02, 0.98),
            )
        )
        for weight in grid
    ]
    best_index = int(np.argmin(losses))
    best_weight = float(grid[best_index])
    # 运行期 OOF Brier >= 0.25 意味着模型几乎接近随机（二分类均匀先验 Brier=0.25）；
    # 此时禁止把 1.0 权重交给它，否则会覆盖物理正确的兰彻斯特先验。
    capped = runtime_brier >= RUNTIME_RANDOM_BRIER
    if capped:
        best_weight = min(best_weight, RUNTIME_MODEL_WEIGHT_CAP)
    fused_brier = float(
        brier_score_loss(
            labels,
            np.clip(prior_values + best_weight * (probability - 0.5), 0.02, 0.98),
        )
    )
    report: dict[str, Any] = {
        "anchor": "lanchester_prior",
        "prior_weight": 1.0,
        "model_weight": round(best_weight, 4),
        "fit_scope": "groupkfold_oof_runtime_inputs",
        "fusion": RUNTIME_FUSION,
        "oof_brier": round(fused_brier, 4),
        "oof_brier_prior_only": round(prior_brier, 4),
        "runtime_oof_brier": round(runtime_brier, 4),
        "model_weight_capped": bool(capped),
        "model_weight_cap": RUNTIME_MODEL_WEIGHT_CAP if capped else None,
        "runtime_oof_auc": _safe_auc(labels, probability),
        "runtime_oof_auc_prior_only": _safe_auc(labels, prior_values),
    }
    if oof_rich is not None:
        rich = np.isfinite(oof_rich)
        if rich.sum() and len(np.unique(y[rich])) > 1:
            report["rich_oof_auc"] = _safe_auc(y[rich], oof_rich[rich])
            report["rich_oof_brier"] = round(
                float(brier_score_loss(y[rich], oof_rich[rich])), 4
            )
    return report


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return None
    return round(float(roc_auc_score(labels, scores)), 4)


HYPERPARAMETER_GRID: tuple[tuple[float, Any], ...] = tuple(
    (c_value, "scale") for c_value in (0.3, 0.5, 1.0, 2.0, 5.0)
)


def train_era3_classifier(
    war_table: pd.DataFrame,
) -> tuple[Pipeline | None, dict[str, Any]]:
    """era3：时间序列 70/15/15 切分 + GroupKFold(5) 选参与混合权重标定。

    选参口径刻意保守：``gamma`` 固定为 ``"scale"``（标准化后 RBF 宽度应由数据尺度决定），
    只搜索 ``C``；若把 ``gamma`` 也放进网格，44 条战争事件上的折内 AUC 会被噪声主导。
    """
    if war_table.empty:
        return None, {"enabled": False, "reason": "no_rows"}
    years = war_table["year"].to_numpy(dtype=int)
    train_years, val_years, test_years = _time_split(years)
    x = war_table[list(COMBAT_V3_FEATURE_NAMES)].to_numpy(dtype=float)
    y = war_table["label"].to_numpy(dtype=int)
    train_mask = np.isin(years, list(train_years))
    val_mask = np.isin(years, list(val_years))
    test_mask = np.isin(years, list(test_years))
    if len(np.unique(y[train_mask])) < 2:
        return None, {"enabled": False, "reason": "single_class_train"}
    prior = np.array(
        [
            lanchester_prior(self_strength, enemy_strength)
            for self_strength, enemy_strength in zip(
                war_table["strength_self"].to_numpy(dtype=float),
                war_table["strength_enemy"].to_numpy(dtype=float),
            )
        ]
    )
    x_runtime = _runtime_feature_matrix(war_table)
    # 镜像对共享同一 (year, event) 分组，校准器内部 CV 绝不跨折。
    pair_groups = np.array(
        [
            f"{int(year)}|{group}"
            for year, group in zip(war_table["year"], war_table["group"])
        ],
        dtype=object,
    )
    select_mask = train_mask | val_mask

    grid_rows: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    for c_value, gamma in HYPERPARAMETER_GRID:
        folds = _fold_scores(
            x[select_mask],
            y[select_mask],
            years[select_mask],
            c_value,
            gamma,
            x_runtime[select_mask],
        )
        grid_rows.append(
            {
                "C": c_value,
                "gamma": str(gamma),
                "cv_auc_mean": folds["auc_mean"],
                "cv_brier_mean": folds["brier_mean"],
            }
        )
        if folds["auc_pooled_oof"] is None:
            continue
        if chosen is None or folds["auc_pooled_oof"] > chosen["folds"]["auc_pooled_oof"] + 1e-9:
            chosen = {"C": c_value, "gamma": gamma, "folds": folds}
    if chosen is None:
        return None, {"enabled": False, "reason": "no_cv_signal", "grid": grid_rows}
    best_c, best_gamma = float(chosen["C"]), chosen["gamma"]
    folds = chosen["folds"]

    calibration = _lanchester_calibration(
        folds["oof_runtime"], folds["oof"], y[select_mask], prior[select_mask]
    )
    final_model = _build_model(
        best_c,
        best_gamma,
        y[select_mask],
        pair_groups[select_mask],
    ).fit(x[select_mask], y[select_mask])
    metrics = {
        "train": _score_split(final_model, x[train_mask], y[train_mask]),
        "val": _score_split(final_model, x[val_mask], y[val_mask]),
        "test": _score_split(final_model, x[test_mask], y[test_mask]),
    }
    report = {
        "enabled": True,
        "method": "rbf_svm_calibrated",
        "hyperparameters": {"C": best_c, "gamma": str(best_gamma), "kernel": "rbf"},
        "selection": "groupkfold_pooled_oof_auc_on_train_val",
        "gamma_policy": "fixed_scale（避免在小样本上过拟合 RBF 宽度）",
        "grid": grid_rows,
        "fit_scope": "train+val",
        "in_sample_note": "train/val 指标来自最终模型自身的拟合样本，只有 test 与 OOF 是样本外",
        "splits": {
            "train_years": sorted(train_years),
            "val_years": sorted(val_years),
            "test_years": sorted(test_years),
            "rows": {
                "train": int(train_mask.sum()),
                "val": int(val_mask.sum()),
                "test": int(test_mask.sum()),
            },
            "events": int(war_table[~war_table["is_mirror"]].shape[0]),
        },
        "metrics": metrics,
        "groupkfold": {
            key: value for key, value in folds.items() if key not in ("oof", "oof_runtime")
        },
        "lanchester_calibration": calibration,
        "n_features_in": int(x.shape[1]),
        "classes": [0, 1],
    }
    return final_model, report


# ---------------------------------------------------------------------------
# bundle 装配
# ---------------------------------------------------------------------------
def _load_v1_bundle(spec: EraSpec) -> dict[str, Any]:
    import joblib

    path = spec.models_dir / "bundle.joblib"
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise TypeError(f"{path} 根对象不是 dict")
    return dict(bundle)


def _bundle_v3_payload(
    spec: EraSpec,
    v1_bundle: dict[str, Any],
    classifier: Pipeline | None,
    report: dict[str, Any],
    scaling: CombatScaling,
    weights: tuple[float, ...],
    quantiles: dict[str, dict[str, float]],
) -> dict[str, Any]:
    payload = dict(v1_bundle)
    payload["era_id"] = spec.era_id
    payload["model_bundle"] = BUNDLE_FAMILY
    payload["feature_schema_version"] = FEATURE_SCHEMA_VERSION
    if classifier is None:
        payload["war_outcome_model"] = None
    else:
        payload["war_outcome_model"] = classifier
    payload["war_outcome_method"] = report.get("method", "lanchester_prior")
    payload["lanchester_calibration"] = report.get("lanchester_calibration") or {
        "prior_weight": 1.0,
        "model_weight": 0.0,
        "fit_scope": "none",
    }
    payload["ncp_weights"] = tuple(weights)
    payload["combat_scaling"] = scaling.as_dict()
    payload["combat_feature_names"] = tuple(COMBAT_V3_FEATURE_NAMES)
    payload["combat_feature_quantiles"] = quantiles
    return payload


def _append_metrics(spec: EraSpec, section: dict[str, Any], weights: tuple[float, ...]) -> None:
    path = spec.models_dir / "metrics.json"
    payload: dict[str, Any] = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    payload["war_outcome_model_v3"] = section
    payload["ncp_weights"] = {
        "weights": [round(float(value), 6) for value in weights],
        "era_id": spec.era_id,
        "source": section.get("ncp_weights", {}).get("source"),
        "generated_at": section["generated_at"],
        "consumer": "backend.military.ncp_weights",
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def train_era(short: str, *, force: bool = False) -> dict[str, Any]:
    spec = ERA_SPECS[short]
    bundle_path = spec.models_dir / "bundle_v3.joblib"
    if bundle_path.exists() and not force:
        print(f"[{short}] 跳过：{bundle_path.name} 已存在（--force 覆盖）")
        return {"era": short, "status": "skipped"}

    started = time.time()
    panel = pd.read_csv(spec.csv_path)
    provinces = json.loads(spec.map_path.read_text(encoding="utf-8"))
    index = EraProvinceIndex(spec, provinces)
    raw_rows = _era_raw_rows(spec, panel, index)
    scaling = _era_scaling(raw_rows)
    print(
        f"[{short}] 面板 {len(panel)} 行，聚合行 {len(raw_rows)}，"
        f"省份 {len(provinces)} 个，标度 {scaling.as_dict()}"
    )

    years = pd.to_numeric(panel[spec.year_col], errors="coerce").to_numpy()
    train_years, val_years, test_years = _time_split(years)

    # 1) NCP 六维权重（era3 约束搜索）→ 2) era3 之外按先验混合
    if spec.authentic_war_label:
        search = search_ncp_weights(spec, panel, train_years)
        weights = _round_weights(search["weights"])
        source = "constrained_search"
        search_blob = {**search, "weights": list(weights)}
        _write_era3_weights_cache(weights)
    else:
        reference = era3_reference_weights()
        weights = derive_era_weights(reference, spec.prior_weights, transfer=True)
        source = "era3_search_blend_prior"
        search_blob = {
            "weights": list(weights),
            "source": source,
            "transfer": {
                "base_era3_weights": [round(float(value), 6) for value in reference],
                "blend": {"era3_searched": 0.5, "era_prior": 0.5},
                "era_prior_weights": list(spec.prior_weights),
                "reason": (
                    "该时代无真实战争胜负标签，无法独立搜索；"
                    "取 era3 约束搜索解与本地领域先验的 50/50 混合"
                ),
            },
        }
    print(f"[{short}] ncp_weights={weights} ({source})")

    # 3) 特征表（全国家-年，用于分位与守卫）+ era3 战争配对表
    source = _bind_strength(raw_rows, spec, scaling, weights)
    table, meta = build_feature_table(spec, source, index, scaling, weights)
    quantiles, widened = _feature_quantiles(table, scaling, weights, spec.era_id)
    _assert_feature_contract(table, quantiles, scaling, weights, spec.era_id)

    war_table = build_war_pairs(
        spec, _war_rows(spec, panel), source, index, scaling, weights
    )
    war_table.attrs["combat_scaling"] = scaling
    war_table.attrs["ncp_weights"] = weights
    war_table.attrs["era_id"] = spec.era_id
    classifier: Pipeline | None = None
    report: dict[str, Any]
    if spec.authentic_war_label and not war_table.empty:
        classifier, report = train_era3_classifier(war_table)
        report["enabled"] = classifier is not None
    else:
        report = {
            "enabled": False,
            "method": "lanchester_prior",
            "reason": "no_authentic_war_label",
            "lanchester_calibration": {
                "anchor": "lanchester_prior",
                "prior_weight": 1.0,
                "model_weight": 0.0,
                "fit_scope": "none",
                "fusion": RUNTIME_FUSION,
                "note": spec.label_note,
            },
        }

    bundle = _bundle_v3_payload(
        spec, _load_v1_bundle(spec), classifier, report, scaling, weights, quantiles
    )
    import joblib

    joblib.dump(bundle, bundle_path, compress=3)
    print(f"[{short}] 已写出 {bundle_path}（{time.time() - started:.1f}s）")

    section = {
        "era_id": spec.era_id,
        "era_short": short,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "contract": "docs/REDESIGN_CONTRACT_v3.md §6",
        "model_bundle": BUNDLE_FAMILY,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "label_semantics": {
            "column": spec.label_col,
            "authentic_war_label": spec.authentic_war_label,
            "note": spec.label_note,
            "training_rows": int(war_table.shape[0]),
            "unique_events": int(war_table[~war_table["is_mirror"]].shape[0]) if not war_table.empty else 0,
        },
        "data_source": "national labels + map-derived province shares",
        "province_source": str(spec.map_path.relative_to(ROOT)).replace("\\", "/"),
        "panel_source": spec.csv_path.name,
        "combat_feature_names": list(COMBAT_V3_FEATURE_NAMES),
        "combat_scaling": scaling.as_dict(),
        "feature_quantiles": quantiles,
        "runtime_guard": {
            "empirical_quantiles_widened_to_runtime_grid": widened,
            "runtime_strength_grid": list(RUNTIME_STRENGTH_GRID),
            "n_feature_rows": int(table.shape[0]),
        },
        "method": report.get("method", "lanchester_prior"),
        "classifier": report if report.get("enabled") else {"enabled": False, **report},
        "lanchester_calibration": report.get("lanchester_calibration"),
        "ncp_weights": search_blob,
        "splits": {
            "train_years": sorted(train_years),
            "val_years": sorted(val_years),
            "test_years": sorted(test_years),
            "fractions": list(SPLIT_FRACTIONS),
        },
    }
    _append_metrics(spec, section, weights)
    clear_ncp_weights_cache()
    return {"era": short, "status": "trained", "weights": weights, "section": section}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="war_outcome_model v3 重训 + NCP 权重约束搜索")
    parser.add_argument("--era", default="all", help="era1|era2|era3|era4|all")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 bundle_v3.joblib")
    args = parser.parse_args(argv)
    targets = list(ERA_SPECS) if args.era == "all" else [args.era]
    for short in targets:
        if short not in ERA_SPECS:
            parser.error(f"未知时代：{short}")
    results = [train_era(short, force=args.force) for short in targets]
    for result in results:
        print(f"== {result['era']}: {result['status']}")
        if result["status"] == "trained":
            print(f"   ncp_weights={result['weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
