"""省份聚合战斗特征（训练期与运行期共用的纯函数）。

本模块把 `data/maps/eraN/provinces.index.json` 的省份表聚合为国家级战斗特征，
是 `ml_pipeline/train_combat_v3.py`（训练期）与 `backend/inference.py`
（运行期 `predict_war_outcome` 的 v3 分支）**唯一共用**的特征入口。

设计原则
--------
1. **常量不复制**：核心省 +15%、沦陷省保留 45%、地方自治度公式全部从
   `backend.province` 导入，避免训练期与运行期口径漂移。
2. **纯函数**：无全局状态、无 I/O；输入为 `Mapping`，输出为普通 `dict` / `float`。
3. **训练期 = 运行期**：两侧调用同一 `combat_feature_vector`，
   `COMBAT_V3_FEATURE_NAMES` 即 bundle 中 `combat_feature_names` 的顺序来源。

数据来源与已知简化
------------------
* 战争标签是**国家级**（COW/MID `war_win`），省份份额是由**地图派生**的分摊比例；
  本模块不宣称省份级历史精度。
* `mean_terrain_factor` / `mean_fort` / `mean_development` 为省数等权均值；
  `supply_index` 为产出加权的有效补给率；`colonial_supply` 为殖民地省份产出占比。
* `cinc` 维度由 `province_aggregates` → `ncp_components` → 六维加权 NCP →
  `[0.02, 0.30]` 线性映射得到，与运行期国力标量同量纲。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.military import (
    CINC_FLOOR,
    CINC_SPAN,
    combat_power_v3,
    ncp_weights,
)
from backend.province import (
    CORE_MANPOWER_BONUS,
    OCCUPIED_MANPOWER_RATIO,
    province_autonomy,
)

__all__ = [
    "COMBAT_V3_FEATURE_NAMES",
    "CombatScaling",
    "DEFAULT_NCP_WEIGHTS",
    "LANCHESTER_DIFF_W",
    "LANCHESTER_RATIO_W",
    "SCALING_DEFAULT",
    "TERRAIN_DEFENSE",
    "TERRAIN_SUPPLY",
    "aggregate_cinc",
    "combat_feature_vector",
    "combat_power_v3_aggregate",
    "lanchester_prior",
    "ncp_components",
    "province_aggregates",
]

#: v3 战斗特征（顺序固定，即 bundle 中 `combat_feature_names` 的顺序）
COMBAT_V3_FEATURE_NAMES: tuple[str, ...] = (
    "core_manpower_diff",
    "manpower_ratio",
    "occupied_ratio_self",
    "occupied_ratio_enemy",
    "terrain_factor_diff",
    "fort_diff",
    "supply_diff",
    "development_diff",
    "subject_troops_diff",
    "colonial_supply_diff",
    "cinc_diff",
    "cinc_ratio",
)

#: 地形 → 防御因子（山地最利守、沙漠/海岸最差）
TERRAIN_DEFENSE: dict[str, float] = {
    "plains": 1.00,
    "hills": 1.10,
    "forest": 1.05,
    "mountains": 1.25,
    "desert": 0.95,
    "coast": 0.95,
    "swamp": 1.05,
}

#: 地形 → 补给因子
TERRAIN_SUPPLY: dict[str, float] = {
    "plains": 1.00,
    "coast": 0.98,
    "hills": 0.92,
    "forest": 0.88,
    "mountains": 0.80,
    "desert": 0.72,
    "swamp": 0.75,
}

#: 缺失地形字段时的中性值
TERRAIN_NEUTRAL = 1.00
SUPPLY_NEUTRAL = 0.62

#: 六维 NCP 中「可由地图观测」的四维下标：经济 / 军事 / 社会 / 人力
MAP_WEIGHT_SLOTS: tuple[int, ...] = (0, 1, 2, 5)

#: 无 metrics.json 时的兜底六维权重（与 backend.military.NCP_WEIGHTS_ERA3 同源）
DEFAULT_NCP_WEIGHTS: tuple[float, ...] = (0.28, 0.30, 0.16, 0.12, 0.09, 0.05)

#: 兰彻斯特先验系数（`0.65` 混合权重的来源公式）
LANCHESTER_RATIO_W = 5.6
LANCHESTER_DIFF_W = 4.5


@dataclass(frozen=True)
class CombatScaling:
    """训练期拟合、随 bundle 下发的省份聚合标度常量。

    * `army_unit`：人力总量 → 常备军当量的分母（固化 `combat_power_v3` 的量级）；
    * `cp3_k`：`combat_power_v3 → strength_to_cinc` 的饱和参考点；
    * `prod_k` / `manpower_k`：经济维与人力维的饱和参考点（NCP 归一化）；
    * `dev_scale`：社会维发展度满分标度。
    """

    army_unit: float = 10.0
    cp3_k: float = 25.0
    prod_k: float = 60.0
    manpower_k: float = 400.0
    dev_scale: float = 100.0

    def as_dict(self) -> dict[str, float]:
        return {
            "army_unit": float(self.army_unit),
            "cp3_k": float(self.cp3_k),
            "prod_k": float(self.prod_k),
            "manpower_k": float(self.manpower_k),
            "dev_scale": float(self.dev_scale),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> "CombatScaling":
        if not payload:
            return SCALING_DEFAULT
        base = SCALING_DEFAULT.as_dict()
        for key in base:
            if key in payload and payload[key] is not None:
                base[key] = float(payload[key])
        return cls(**base)


SCALING_DEFAULT = CombatScaling()


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key)
        return default if value is None else value
    value = getattr(obj, key, None)
    return default if value is None else value


def _iter_provinces(provinces: Any) -> list[tuple[str, Any]]:
    if not provinces:
        return []
    if isinstance(provinces, Mapping):
        return [(str(key), value) for key, value in provinces.items()]
    try:
        items = list(provinces)
    except TypeError:
        return []
    out: list[tuple[str, Any]] = []
    for position, province in enumerate(items):
        pid = _field(province, "province_id", None) or _field(province, "id", None)
        out.append((str(pid if pid is not None else position), province))
    return out


def _province_id(pid: str, province: Any) -> str:
    return str(_field(province, "province_id", None) or _field(province, "id", None) or pid)


def _terrain(province: Any) -> str:
    return str(_field(province, "terrain", "plains") or "plains").strip().lower()


def lanchester_prior(cp_self: float, cp_enemy: float) -> float:
    """兰彻斯特物理单调先验（运行期 v1/v2/v3 共用的「0.65 混合」基准）。

    ``sigmoid(5.6·(r − 0.5) + 4.5·Δ)``，其中 ``r = cp_self / (cp_self + cp_enemy)``、
    ``Δ = cp_self − cp_enemy``，两个参数均为 `[0.02, 0.30]` 量级国力标度。
    """
    self_cp = max(1e-6, float(cp_self))
    enemy_cp = max(1e-6, float(cp_enemy))
    diff = self_cp - enemy_cp
    ratio = self_cp / (self_cp + enemy_cp)
    logit = LANCHESTER_RATIO_W * (ratio - 0.5) + LANCHESTER_DIFF_W * diff
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    ez = math.exp(logit)
    return ez / (1.0 + ez)


# ---------------------------------------------------------------------------
# 省份 → 国家聚合
# ---------------------------------------------------------------------------
def province_aggregates(
    provinces: Mapping[str, Mapping[str, Any]] | Any,
    owner: str,
    occupied: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """把 `owner` 名下省份聚合为战斗特征所需的派生量。

    * `core_manpower`：核心省 × `CORE_MANPOWER_BONUS`（1.15）、沦陷省 ×
      `OCCUPIED_MANPOWER_RATIO`（0.45），常量取自 `backend.province`；
    * `occupied_ratio`：沦陷省 / 领有省；
    * `mean_terrain_factor` / `mean_fort` / `mean_development`：省数等权均值；
    * `supply_index`：产出加权有效补给率（扣自治度 × 地形补给因子），`[0, 1]`；
    * `colonial_supply`：殖民地省份产出占全部产出的比例，`[0, 1]`；
    * `manpower_total` / `production_total` / `development_total`：原始总量。

    沦陷判定：`occupied[province_id]` 存在且不等于 `owner`，或
    `controller_id != owner`（`occupied` 优先级更高）。
    """
    owner_code = str(owner)
    occupied_map = {str(k): str(v) for k, v in (occupied or {}).items()}

    owned: list[tuple[str, Any]] = [
        (pid, province)
        for pid, province in _iter_provinces(provinces)
        if str(_field(province, "owner_id", "")) == owner_code
    ]
    empty = {
        "province_count": 0.0,
        "core_manpower": 0.0,
        "manpower_total": 0.0,
        "production_total": 0.0,
        "development_total": 0.0,
        "effective_production": 0.0,
        "occupied_ratio": 0.0,
        "mean_terrain_factor": TERRAIN_NEUTRAL,
        "mean_fort": 0.0,
        "mean_development": 0.0,
        "supply_index": 0.0,
        "colonial_supply": 0.0,
    }
    if not owned:
        return empty

    core_manpower = 0.0
    manpower_total = 0.0
    production_total = 0.0
    development_total = 0.0
    effective_production = 0.0
    colonial_production = 0.0
    terrain_sum = 0.0
    fort_sum = 0.0
    occupied_count = 0

    for pid, province in owned:
        pid_str = _province_id(pid, province)
        core_ids = [str(code) for code in (_field(province, "core_ids", []) or [])]
        is_core = owner_code in core_ids
        controller = str(
            occupied_map.get(pid_str)
            or _field(province, "controller_id", None)
            or owner_code
        )
        is_occupied = controller != owner_code

        manpower = max(0.0, float(_field(province, "manpower", 0.0) or 0.0))
        production = max(0.0, float(_field(province, "production", 0.0) or 0.0))
        development = max(0.0, float(_field(province, "development", 0.0) or 0.0))
        terrain = _terrain(province)
        fort = max(0.0, float(_field(province, "fort_level", 0) or 0))

        manpower_total += manpower
        production_total += production
        development_total += development
        core_manpower += manpower * (CORE_MANPOWER_BONUS if is_core else 1.0) * (
            OCCUPIED_MANPOWER_RATIO if is_occupied else 1.0
        )

        autonomy = province_autonomy(is_core, is_occupied)
        effective_production += production * (1.0 - autonomy) * TERRAIN_SUPPLY.get(
            terrain, 1.0
        )
        is_colonial = bool(_field(province, "is_colonial", False)) or bool(
            _field(province, "colonial_owner", None)
        )
        if is_colonial:
            colonial_production += production

        terrain_sum += TERRAIN_DEFENSE.get(terrain, TERRAIN_NEUTRAL)
        fort_sum += fort
        occupied_count += 1 if is_occupied else 0

    count = float(len(owned))
    return {
        "province_count": count,
        "core_manpower": core_manpower,
        "manpower_total": manpower_total,
        "production_total": production_total,
        "development_total": development_total,
        "effective_production": effective_production,
        "occupied_ratio": occupied_count / count,
        "mean_terrain_factor": terrain_sum / count,
        "mean_fort": fort_sum / count,
        "mean_development": development_total / count,
        "supply_index": _clamp(
            effective_production / max(1e-9, production_total), 0.0, 1.0
        ),
        "colonial_supply": _clamp(
            colonial_production / max(1e-9, production_total), 0.0, 1.0
        ),
    }


def combat_power_v3_aggregate(
    agg: Mapping[str, Any],
    subject_contribution: float = 0.0,
    *,
    discipline: float = 0.55,
    tech: float = 50.0,
    scaling: CombatScaling = SCALING_DEFAULT,
) -> float:
    """把 `province_aggregates` 的输出喂给 `backend.military.combat_power_v3`。"""
    return combat_power_v3(
        core_manpower=float(_field(agg, "core_manpower", 0.0)),
        occupied_ratio=float(_field(agg, "occupied_ratio", 0.0)),
        terrain_factor=float(_field(agg, "mean_terrain_factor", TERRAIN_NEUTRAL)),
        fort_level=float(_field(agg, "mean_fort", 0.0)),
        supply_index=float(_field(agg, "supply_index", 0.0)),
        subject_troops=max(0.0, float(subject_contribution)),
        colonial_supply=float(_field(agg, "colonial_supply", 0.0)),
        discipline=discipline,
        tech=tech,
        army_unit=scaling.army_unit,
    )


def ncp_components(
    agg: Mapping[str, Any],
    subject_contribution: float = 0.0,
    *,
    scaling: CombatScaling = SCALING_DEFAULT,
    discipline: float = 0.55,
    tech: float = 50.0,
) -> tuple[float, ...]:
    """省份聚合 → 六维 NCP 分项（0–1），顺序 `(eco, mil, soc, dip, tech, mp)`。

    地图只能观测经济 / 军事 / 社会 / 人力四维；外交与科技取时代中性值 0.5
    （该简化在 `metrics.json` 与 README 中标注，不宣称省份级历史精度）。
    """
    prod = float(_field(agg, "production_total", 0.0))
    dev = float(_field(agg, "mean_development", 0.0))
    manpower = float(_field(agg, "manpower_total", 0.0))
    cp3 = combat_power_v3_aggregate(
        agg, subject_contribution, discipline=discipline, tech=tech, scaling=scaling
    )
    eco = prod / (prod + max(1e-9, scaling.prod_k))
    mil = cp3 / (cp3 + max(1e-9, scaling.cp3_k))
    soc = _clamp(dev / max(1e-9, scaling.dev_scale), 0.0, 1.0)
    mp = manpower / (manpower + max(1e-9, scaling.manpower_k))
    return (eco, mil, soc, 0.5, 0.5, mp)


def _map_weighted_power(
    components: tuple[float, ...], weights: tuple[float, ...] | None
) -> float:
    """只对地图可观测的四维做权重重归一化后加权（外交/科技不参与地图层）。"""
    base = tuple(float(value) for value in (weights or DEFAULT_NCP_WEIGHTS))
    if len(base) != 6:
        base = DEFAULT_NCP_WEIGHTS
    slots = MAP_WEIGHT_SLOTS
    total = sum(base[index] for index in slots)
    if total <= 0.0:
        normalized = [1.0 / len(slots)] * len(slots)
    else:
        normalized = [base[index] / total for index in slots]
    return sum(
        weight * float(components[index])
        for weight, index in zip(normalized, slots)
    )


def aggregate_cinc(
    agg: Mapping[str, Any],
    subject_contribution: float = 0.0,
    *,
    era_id: str = "era3_imperial",
    weights: tuple[float, ...] | None = None,
    scaling: CombatScaling = SCALING_DEFAULT,
    discipline: float = 0.55,
    tech: float = 50.0,
) -> float:
    """省份聚合 → `[0.02, 0.30]` 国力标度（与运行期 `_strength` 同量纲）。

    ``cinc = clamp(0.02 + 0.28 · Σ wᵢ·componentᵢ, 0.02, 0.30)``，
    其中权重来自历史战争结果约束搜索（`metrics.json: ncp_weights`）。
    """
    if weights is None:
        weights = ncp_weights(era_id)
    components = ncp_components(
        agg, subject_contribution, scaling=scaling, discipline=discipline, tech=tech
    )
    power = _map_weighted_power(components, weights)
    return max(CINC_FLOOR, min(CINC_FLOOR + CINC_SPAN, CINC_FLOOR + CINC_SPAN * power))


# ---------------------------------------------------------------------------
# 特征向量
# ---------------------------------------------------------------------------
def _diff(a: Mapping[str, Any], b: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    return float(_field(a, key, default)) - float(_field(b, key, default))


def combat_feature_vector(
    agg_self: Mapping[str, Any] | None,
    agg_enemy: Mapping[str, Any] | None,
    subject_contribution_self: float = 0.0,
    subject_contribution_enemy: float = 0.0,
    *,
    era_id: str = "era3_imperial",
    weights: tuple[float, ...] | None = None,
    scaling: CombatScaling = SCALING_DEFAULT,
    cinc_self: float | None = None,
    cinc_enemy: float | None = None,
) -> dict[str, float]:
    """产出 v3 战斗特征字典（键顺序 == `COMBAT_V3_FEATURE_NAMES`，无 NaN/inf）。

    两种输入模式：

    1. **省份聚合模式**（训练期与带地图上下文的调用）：传 `agg_self` / `agg_enemy`，
       `cinc` 由 `aggregate_cinc` 从聚合量复算；
    2. **标量中性与模式**（运行期 `predict_war_outcome(player_strength, enemy_strength)`）：
       两个 `agg` 传 `None` 并显式给 `cinc_self` / `cinc_enemy`；此时所有
       省份派生维度取训练镜像对的中性值 0，`manpower_ratio` 用国力份额近似。
       该分支与训练矩阵中的「中性行」同分布（见 `train_combat_v3.py`）。
    """
    subject_self = max(0.0, float(subject_contribution_self or 0.0))
    subject_enemy = max(0.0, float(subject_contribution_enemy or 0.0))

    neutral = agg_self is None and agg_enemy is None and (
        cinc_self is not None or cinc_enemy is not None
    )
    if neutral:
        c_self = max(1e-6, float(cinc_self if cinc_self is not None else 1e-6))
        c_enemy = max(1e-6, float(cinc_enemy if cinc_enemy is not None else 1e-6))
        ratio = c_self / (c_self + c_enemy)
        features = {
            "core_manpower_diff": 0.0,
            "manpower_ratio": ratio,
            "occupied_ratio_self": 0.0,
            "occupied_ratio_enemy": 0.0,
            "terrain_factor_diff": 0.0,
            "fort_diff": 0.0,
            "supply_diff": 0.0,
            "development_diff": 0.0,
            "subject_troops_diff": 0.0,
            "colonial_supply_diff": 0.0,
            "cinc_diff": c_self - c_enemy,
            "cinc_ratio": ratio,
        }
        return {name: _finite(features[name]) for name in COMBAT_V3_FEATURE_NAMES}

    a = dict(agg_self or {})
    b = dict(agg_enemy or {})
    c_self = (
        float(cinc_self)
        if cinc_self is not None
        else aggregate_cinc(
            a, subject_self, era_id=era_id, weights=weights, scaling=scaling
        )
    )
    c_enemy = (
        float(cinc_enemy)
        if cinc_enemy is not None
        else aggregate_cinc(
            b, subject_enemy, era_id=era_id, weights=weights, scaling=scaling
        )
    )
    self_manpower = float(_field(a, "core_manpower", 0.0)) + subject_self
    enemy_manpower = float(_field(b, "core_manpower", 0.0)) + subject_enemy

    features = {
        "core_manpower_diff": self_manpower - enemy_manpower,
        "manpower_ratio": self_manpower / max(1e-9, self_manpower + enemy_manpower),
        "occupied_ratio_self": float(_field(a, "occupied_ratio", 0.0)),
        "occupied_ratio_enemy": float(_field(b, "occupied_ratio", 0.0)),
        "terrain_factor_diff": _diff(a, b, "mean_terrain_factor", TERRAIN_NEUTRAL),
        "fort_diff": _diff(a, b, "mean_fort"),
        "supply_diff": _diff(a, b, "supply_index"),
        "development_diff": _diff(a, b, "mean_development"),
        "subject_troops_diff": subject_self - subject_enemy,
        "colonial_supply_diff": _diff(a, b, "colonial_supply"),
        "cinc_diff": c_self - c_enemy,
        "cinc_ratio": c_self / max(1e-9, c_self + c_enemy),
    }
    return {name: _finite(features[name]) for name in COMBAT_V3_FEATURE_NAMES}


def _finite(value: float) -> float:
    out = float(value)
    if not math.isfinite(out):
        return 0.0
    return out
