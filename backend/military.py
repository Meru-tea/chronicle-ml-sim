"""多维度军事战力（CP）与国家综合实力（NCP）评估（纯 Python 标准库实现）。

- `combat_power`：把常备军规模、人力池、训练度、科技与补给协同建模为连续战力，
  人力池以 `M / (M + K_mp)` 的饱和形式封顶，避免无限堆叠；
- `strength_to_cinc`：把战力压回旧引擎 `cinc ∈ [0.02, 0.30]` 区间，
  使现有 RBF SVM（`[diff, ratio]` 两列）分布无需重训即可平滑衔接；
- `national_comprehensive_power`：按时代差异化权重合成经济/军事/社会/外交/科技/人力
  六个归一化分项，用于全图 cinc 占比重算与外交威慑维度；
- `ncp_to_cinc_shares`：把 NCP 归一化为各国 `cinc` 份额。

本模块为 Milestone 1 纯域逻辑：不依赖 Pydantic 与任何全局状态，输入均为标量数值。
"""

from __future__ import annotations

from collections.abc import Mapping

MANPOWER_K = 25.0
CP_ARMY_FLOOR = 0.5
CP_ARMY_CAP = 300.0
CINC_FLOOR = 0.02
CINC_SPAN = 0.28
CINC_CAP = 0.30
CINC_K_REF = 1.0

# 时代权重：(w_eco, w_mil, w_soc, w_dip, w_tech, w_mp)，每组和严格为 1.0
NCP_WEIGHTS_ERA1: tuple[float, ...] = (0.22, 0.34, 0.18, 0.12, 0.06, 0.08)
NCP_WEIGHTS_ERA4: tuple[float, ...] = (0.24, 0.22, 0.14, 0.16, 0.14, 0.10)
NCP_WEIGHTS_DEFAULT: tuple[float, ...] = (0.28, 0.30, 0.16, 0.12, 0.09, 0.05)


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


def ncp_weights(era_id: str) -> tuple[float, ...]:
    """按时代前缀返回 NCP 权重元组（era1 偏军事、era4 偏科技/外交、其余为基准）。"""
    era = str(era_id)
    if era.startswith("era1"):
        return NCP_WEIGHTS_ERA1
    if era.startswith("era4"):
        return NCP_WEIGHTS_ERA4
    return NCP_WEIGHTS_DEFAULT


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
