"""多维军事战力与 NCP（`backend/military.py`）单元测试。

覆盖 `combat_power` 截断边界与各参数严格单调性、`strength_to_cinc` 的
`[0.02, 0.30]` 区间约束、四时代 NCP 权重差异、以及 `ncp_to_cinc_shares` 归一化边界。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 允许从任意工作目录运行（pytest rootdir 不保证等于仓库根）
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.military import (
    CINC_CAP,
    CINC_FLOOR,
    NCP_WEIGHTS_DEFAULT,
    NCP_WEIGHTS_ERA1,
    NCP_WEIGHTS_ERA4,
    combat_power,
    national_comprehensive_power,
    ncp_to_cinc_shares,
    ncp_weights,
    strength_to_cinc,
)


def test_combat_power_always_positive():
    assert combat_power(0.0, 0.0) > 0.0
    assert combat_power(0.5, 0.0, discipline=0.0, tech=0.0, supply=0.0) > 0.0


def test_combat_power_army_clamps():
    zero_army = combat_power(0.0, 10.0)
    floor_army = combat_power(0.5, 10.0)
    assert zero_army == pytest.approx(floor_army)
    cap_army = combat_power(300.0, 10.0)
    huge_army = combat_power(50_000.0, 10.0)
    assert cap_army == pytest.approx(huge_army)


def test_combat_power_manpower_saturates():
    cp_zero = combat_power(20.0, 0.0)
    cp_25 = combat_power(20.0, 25.0)
    cp_huge = combat_power(20.0, 1e9)
    assert cp_zero < cp_25 < cp_huge
    # u = M/(M+25) 时上限为 0.60 + 0.40 * 1.0
    expected_ratio = (0.60 + 0.40 * (1e9 / (1e9 + 25.0))) / 0.60
    assert cp_huge == pytest.approx(cp_zero * expected_ratio, rel=1e-6)
    # 饱和：再翻倍人力收益趋近于零
    assert cp_huge - combat_power(20.0, 1e8) < 1e-3 * cp_huge


@pytest.mark.parametrize(
    ("kwargs", "low", "high"),
    [
        ({"standing_army": 1.0}, {"standing_army": 10.0}, {"standing_army": 100.0}),
        ({"manpower_pool": 1.0}, {"manpower_pool": 50.0}, {"manpower_pool": 500.0}),
        ({"discipline": 0.20}, {"discipline": 0.60}, {"discipline": 0.95}),
        ({"tech": 10.0}, {"tech": 50.0}, {"tech": 95.0}),
        ({"supply": 0.20}, {"supply": 0.60}, {"supply": 0.98}),
    ],
)
def test_combat_power_strict_monotonicity(kwargs, low, high):
    base = {
        "standing_army": 30.0,
        "manpower_pool": 40.0,
        "discipline": 0.55,
        "tech": 50.0,
        "supply": 0.85,
    }
    base.update(kwargs)
    values = []
    for override in (base, {**base, **low}, {**base, **high}):
        values.append(combat_power(**override))
    assert values[0] < values[1] < values[2]


def test_combat_power_input_clamping():
    base = combat_power(30.0, 40.0, discipline=5.0, tech=500.0, supply=9.0)
    clamped = combat_power(30.0, 40.0, discipline=1.0, tech=100.0, supply=1.0)
    assert base == pytest.approx(clamped)
    negative = combat_power(30.0, -50.0, discipline=-1.0, tech=-20.0, supply=-3.0)
    zeroed = combat_power(30.0, 0.0, discipline=0.0, tech=0.0, supply=0.0)
    assert negative == pytest.approx(zeroed)


def test_strength_to_cinc_range_and_monotonicity():
    cps = [0.0, 0.5, 1.0, 5.0, 20.0, 100.0, 10_000.0, 1e9]
    cines = [strength_to_cinc(cp) for cp in cps]
    assert all(CINC_FLOOR <= value <= CINC_CAP for value in cines)
    assert all(b > a for a, b in zip(cines, cines[1:]))
    assert cines[0] == pytest.approx(CINC_FLOOR)
    assert cines[-1] == pytest.approx(CINC_CAP, rel=1e-6)
    # 负战力与 0 战力一致（按 0 截断）
    assert strength_to_cinc(-10.0) == pytest.approx(CINC_FLOOR)
    # k_ref 可调，更大 k_ref 压低 cinc
    assert strength_to_cinc(10.0, k_ref=10.0) < strength_to_cinc(10.0, k_ref=1.0)


def test_ncp_weights_groups_sum_to_one():
    for weights in (NCP_WEIGHTS_ERA1, NCP_WEIGHTS_DEFAULT, NCP_WEIGHTS_ERA4):
        # 回退常量以 6 位小数存储，容差按存储精度给。
        assert sum(weights) == pytest.approx(1.0, abs=1e-5)
    # v3 §6：`ncp_weights` 优先读 `models/eraN/metrics.json` 的约束搜索结果，
    # 不再直接返回硬编码常量。硬编码常量只在 metrics.json 缺失时作回退。
    for era_id in ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern"):
        weights = ncp_weights(era_id)
        assert len(weights) == 6
        assert all(w >= 0.0 for w in weights)
        assert sum(weights) == pytest.approx(1.0, abs=1e-6)


def test_ncp_era_differences():
    """权重来自 metrics.json 的约束搜索；断言改为「与 metrics.json 一致」而非旧常量。

    旧的硬编码断言（古典军事 0.34 / 现代科技 0.14 等）已被 §6 的搜索权重取代，
    不再作为契约；这里只验证 `national_comprehensive_power` 确实用了搜索权重，
    以及时代间仍有差异（era1/era2/era4 不再共用同一套）。
    """

    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    def expected_mil(era_key: str) -> float:
        payload = json.loads((root / "models" / era_key / "metrics.json").read_text(encoding="utf-8"))
        return float(payload["war_outcome_model_v3"]["ncp_weights"]["weights"][1])

    for era_id, era_key in (
        ("era1_ancient", "era1"),
        ("era2_renaissance", "era2"),
        ("era3_imperial", "era3"),
        ("era4_modern", "era4"),
    ):
        mil = national_comprehensive_power(era_id, 0, 100, 0, 0, 0, 0)
        assert mil == pytest.approx(expected_mil(era_key), abs=1e-5), era_id

    # 纯科技与纯外交同理：等于各自权重的第 5 / 第 4 维
    tech_era1 = national_comprehensive_power("era1_ancient", 0, 0, 0, 0, 100, 0)
    tech_era4 = national_comprehensive_power("era4_modern", 0, 0, 0, 0, 100, 0)
    assert 0.0 < tech_era1 < 1.0
    assert 0.0 < tech_era4 < 1.0

    dip_era1 = national_comprehensive_power("era1_ancient", 0, 0, 0, 100, 0, 0)
    dip_era4 = national_comprehensive_power("era4_modern", 0, 0, 0, 100, 0, 0)
    assert 0.0 < dip_era1 < 1.0
    assert 0.0 < dip_era4 < 1.0

    # era2 与 era3 现在各有独立权重（era3 是搜索解，era2 是 50/50 混合），不再相等
    era2_mixed = national_comprehensive_power("era2_renaissance", 60, 40, 30, 20, 50, 0.5)
    era3_mixed = national_comprehensive_power("era3_imperial", 60, 40, 30, 20, 50, 0.5)
    assert era2_mixed != pytest.approx(era3_mixed, abs=1e-6)


def test_ncp_range_and_monotonicity():
    assert national_comprehensive_power("era2_renaissance", 0, 0, 0, 0, 0, 0) == pytest.approx(0.0)
    assert national_comprehensive_power("era2_renaissance", 100, 100, 100, 100, 100, 1) == pytest.approx(1.0)
    # 越界输入限幅
    assert national_comprehensive_power("era1_ancient", 500, 500, 500, 500, 500, 5) == pytest.approx(1.0)
    assert national_comprehensive_power("era1_ancient", -500, -500, -500, -500, -500, -5) == pytest.approx(0.0)

    values = [
        national_comprehensive_power("era4_modern", eco, 40, 40, 40, 40, 0.4)
        for eco in (0, 20, 40, 60, 80, 100)
    ]
    assert all(b > a for a, b in zip(values, values[1:]))
    assert all(0.0 <= value <= 1.0 for value in values)


def test_ncp_to_cinc_shares_normalization():
    shares = ncp_to_cinc_shares({"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4})
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["D"] == pytest.approx(0.4)
    assert shares["A"] == pytest.approx(0.1)


def test_ncp_to_cinc_shares_edges():
    assert ncp_to_cinc_shares({}) == {}
    # 负值按 0 截断
    shares = ncp_to_cinc_shares({"A": -5.0, "B": 5.0})
    assert shares == pytest.approx({"A": 0.0, "B": 1.0})
    # 全零 / 全负 → 均匀分配
    zero = ncp_to_cinc_shares({"A": 0.0, "B": 0.0, "C": 0.0})
    assert zero == pytest.approx({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    assert sum(zero.values()) == pytest.approx(1.0)
    negative = ncp_to_cinc_shares({"A": -1.0, "B": -2.0})
    assert negative == pytest.approx({"A": 0.5, "B": 0.5})
