"""多维度军事战力（CP）与国家综合实力（NCP）评估（纯 Python 标准库实现）。

- `combat_power`：把常备军规模、人力池、训练度、科技与补给协同建模为连续战力，
  人力池以 `M / (M + K_mp)` 的饱和形式封顶，避免无限堆叠；
- `combat_power_v3`：接受省份聚合输入（核心人力、占领比例、地形、要塞、补给、附庸贡献、
  殖民地补给）的战力扩展式，供 `bundle_v3` 的战争结果模型与训练管线共用；
- `national_comprehensive_power`：按时代差异化权重合成经济/军事/社会/外交/科技/人力
  六个归一化分项，用于全图 cinc 占比重算与外交威慑维度；
- `ncp_weights`：六维权重优先从 `models/eraN/metrics.json` 的 `ncp_weights` 段读取
  （由 `ml_pipeline/train_combat_v3.py` 的历史战争结果约束搜索产出），缺失时回退到
  下方硬编码常量；
- `ncp_to_cinc_shares`：把 NCP 归一化为各国 `cinc` 份额。

本模块为 Milestone 1 纯域逻辑：不依赖 Pydantic 与任何全局状态，输入均为标量数值。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

MANPOWER_K = 25.0
CP_ARMY_FLOOR = 0.5
CP_ARMY_CAP = 300.0
CINC_FLOOR = 0.02
CINC_SPAN = 0.28
CINC_CAP = 0.30
CINC_K_REF = 1.0

# combat_power_v3 的省份聚合修正系数
V3_ARMY_UNIT = 10.0           # 人力总量 → 常备军当量（十万人制）
V3_OCCUPATION_PENALTY = 0.45  # 全境沦陷时保留 55% 战力
V3_FORT_PER_LEVEL = 0.10      # 每级要塞 +10% 战力
V3_COLONIAL_BONUS = 0.35      # 殖民地补给满值 +35% 战力
V3_SUPPLY_FLOOR = 0.55        # supply_index = 0 时的补给系数

# 时代权重：(w_eco, w_mil, w_soc, w_dip, w_tech, w_mp)，每组和严格为 1.0
# 由 `ml_pipeline/train_combat_v3.py` 的约束搜索产出后写入；以下为 metrics.json 缺失时的回退常量。
NCP_WEIGHTS_ERA1: tuple[float, ...] = (
    0.265796,
    0.303008,
    0.174974,
    0.114005,
    0.077216,
    0.065,
)
NCP_WEIGHTS_ERA2: tuple[float, ...] = (
    0.295797,
    0.283008,
    0.164973,
    0.114005,
    0.092217,
    0.05,
)
NCP_WEIGHTS_ERA3: tuple[float, ...] = (
    0.311593,
    0.266016,
    0.169947,
    0.108011,
    0.094433,
    0.05,
)
NCP_WEIGHTS_ERA4: tuple[float, ...] = (
    0.275796,
    0.243008,
    0.154973,
    0.134005,
    0.117217,
    0.075,
)
NCP_WEIGHTS_DEFAULT: tuple[float, ...] = NCP_WEIGHTS_ERA3

_METRICS_CACHE: dict[str, tuple[float, ...]] = {}


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(value)))


def combat_power(
    standing_army: float,
    manpower_pool: float,
    discipline: float = 0.55,
    tech: float = 50.0,
    supply: float = 0.85,
    k_mp: float = MANPOWER_K,
) -> float:
    """多维战力：`CP = A^0.85 · (0.55+0.45·disc) · (0.70+0.30·tech/100) · (0.65+0.35·sup) · (0.60+0.40·u)`。

    常备军规模截断到 `[0.5, 300.0]`（避免 0 兵导致战力归零），人力池按 `u = M/(M+k)` 饱和；
    即使 `manpower_pool = 0`，战力仍为正。`manpower_pool` 为千人标度，`tech` 为 `[0, 100]`。
    """
    manpower = max(0.0, float(manpower_pool))
    k = max(1e-9, float(k_mp))
    u = manpower / (manpower + k)
    army = _clamp(float(standing_army), CP_ARMY_FLOOR, CP_ARMY_CAP)
    disc = _clamp(float(discipline), 0.0, 1.0)
    tech_norm = _clamp(float(tech), 0.0, 100.0)
    sup = _clamp(float(supply), 0.0, 1.0)
    return (
        (army ** 0.85)
        * (0.55 + 0.45 * disc)
        * (0.70 + 0.30 * tech_norm / 100.0)
        * (0.65 + 0.35 * sup)
        * (0.60 + 0.40 * u)
    )


def strength_to_cinc(cp: float, k_ref: float = CINC_K_REF) -> float:
    """战力 → 旧引擎强度区间：`clamp(0.02 + 0.28 · CP/(CP + k_ref), 0.02, 0.30)`。"""
    cp_pos = max(0.0, float(cp))
    k = max(1e-9, float(k_ref))
    return _clamp(CINC_FLOOR + CINC_SPAN * (cp_pos / (cp_pos + k)), CINC_FLOOR, CINC_CAP)


def combat_power_v3(
    core_manpower: float,
    occupied_ratio: float = 0.0,
    terrain_factor: float = 1.0,
    fort_level: float = 0.0,
    supply_index: float = 0.85,
    subject_troops: float = 0.0,
    colonial_supply: float = 0.0,
    discipline: float = 0.55,
    tech: float = 50.0,
    army_unit: float = V3_ARMY_UNIT,
) -> float:
    """省份聚合战力（v3）：在 `combat_power` 的乘性框架上接入地图派生量。

    ``CP3 = A^0.85 · (0.55+0.45·disc) · (0.70+0.30·tech/100)
             · (1 − 0.45·occupied_ratio) · terrain_factor
             · (1 + 0.10·fort_level) · (0.55 + 0.45·supply_index)
             · (1 + 0.35·colonial_supply)``

    其中 ``A = max(0.5, (core_manpower + subject_troops) / army_unit)``。
    与 `combat_power` 的差异：不做 `[0.5, 300]` 硬截断（改为分母归一化 `army_unit`），
    并新增占领惩罚 / 地形 / 要塞 / 补给 / 殖民地补给五项省份修正；无量输入按 0 截断，
    结果恒为正。
    """
    manpower = max(0.0, float(core_manpower)) + max(0.0, float(subject_troops))
    unit = max(1e-9, float(army_unit))
    army = max(CP_ARMY_FLOOR, manpower / unit)
    occ = _clamp(float(occupied_ratio), 0.0, 1.0)
    terrain = max(0.0, float(terrain_factor))
    fort = max(0.0, float(fort_level))
    supply = _clamp(float(supply_index), 0.0, 1.0)
    colonial = _clamp(float(colonial_supply), 0.0, 1.0)
    disc = _clamp(float(discipline), 0.0, 1.0)
    tech_norm = _clamp(float(tech), 0.0, 100.0)
    return (
        (army ** 0.85)
        * (0.55 + 0.45 * disc)
        * (0.70 + 0.30 * tech_norm / 100.0)
        * (1.0 - V3_OCCUPATION_PENALTY * occ)
        * terrain
        * (1.0 + V3_FORT_PER_LEVEL * fort)
        * (V3_SUPPLY_FLOOR + (1.0 - V3_SUPPLY_FLOOR) * supply)
        * (1.0 + V3_COLONIAL_BONUS * colonial)
    )


def _metrics_weights(era_id: str) -> tuple[float, ...] | None:
    """从 `models/eraN/metrics.json` 的 `ncp_weights` 段读取六维权重。

    键缺失、文件缺失或格式非法时返回 `None`（由调用方回退到硬编码常量）。
    结果按 `era1..era4` 缓存，避免每次 NCP 计算都读盘。
    """
    short = str(era_id).split("_", 1)[0]
    if short in _METRICS_CACHE:
        return _METRICS_CACHE[short]
    try:
        from .paths import get_resource_path

        path = get_resource_path(f"models/{short}/metrics.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload.get("ncp_weights")
        values = raw.get("weights") if isinstance(raw, Mapping) else raw
        if not values or len(values) != 6:
            return None
        weights = tuple(max(0.0, float(value)) for value in values)
        total = sum(weights)
        if total <= 0.0:
            return None
        weights = tuple(value / total for value in weights)
    except Exception:
        return None
    _METRICS_CACHE[short] = weights
    return weights


def ncp_weights(era_id: str) -> tuple[float, ...]:
    """按时代返回六维 NCP 权重：优先 metrics.json（约束搜索产物），否则用回退常量。"""
    searched = _metrics_weights(era_id)
    if searched is not None:
        return searched
    era = str(era_id)
    if era.startswith("era1"):
        return NCP_WEIGHTS_ERA1
    if era.startswith("era2"):
        return NCP_WEIGHTS_ERA2
    if era.startswith("era4"):
        return NCP_WEIGHTS_ERA4
    return NCP_WEIGHTS_DEFAULT


def clear_ncp_weights_cache() -> None:
    """清空 metrics.json 权重缓存（训练脚本重写 metrics.json 后调用）。"""
    _METRICS_CACHE.clear()


def national_comprehensive_power(
    era_id: str,
    eco: float,
    mil: float,
    soc: float,
    dip: float,
    tech: float = 50.0,
    manpower_norm: float = 0.5,
) -> float:
    """国家综合实力 NCP ∈ [0, 1]。

    `eco/mil/soc/dip/tech` 为 `[0, 100]` 标度（内部按 `/100` 归一化），
    `manpower_norm` 本身已在 `[0, 1]` 标度（仅限幅）。
    """
    w_eco, w_mil, w_soc, w_dip, w_tech, w_mp = ncp_weights(era_id)
    e = _clamp(float(eco) / 100.0, 0.0, 1.0)
    m = _clamp(float(mil) / 100.0, 0.0, 1.0)
    s = _clamp(float(soc) / 100.0, 0.0, 1.0)
    d = _clamp(float(dip) / 100.0, 0.0, 1.0)
    t = _clamp(float(tech) / 100.0, 0.0, 1.0)
    p = _clamp(float(manpower_norm), 0.0, 1.0)
    total = w_eco * e + w_mil * m + w_soc * s + w_dip * d + w_tech * t + w_mp * p
    return _clamp(total, 0.0, 1.0)


def ncp_to_cinc_shares(ncp_map: Mapping[str, float]) -> dict[str, float]:
    """把 NCP 映射归一化为 `cinc` 份额（负值按 0 截断；全零时均匀分配）。"""
    if not ncp_map:
        return {}
    values = {str(key): max(0.0, float(value)) for key, value in ncp_map.items()}
    total = sum(values.values())
    if total > 0.0:
        return {key: value / total for key, value in values.items()}
    uniform = 1.0 / float(len(values))
    return {key: uniform for key in values}
