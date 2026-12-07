"""稳定度体系（`backend/stability.py`）单元测试。

覆盖 7 档位边界、0–100 投影、宏观乘数、驱动方程的均值回归/单回合限幅/总限幅/战争与
滑块/政体/声誉/动荡方向性，以及 `s=+3.0` 与 `s=-3.0` 的严格反向极性。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# 允许从任意工作目录运行（pytest rootdir 不保证等于仓库根）
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.stability import (
    ERA_MIN_STABILITY,
    ERA_STABILITY_ALPHA,
    STABILITY_TIERS,
    stability_macro_multipliers,
    stability_metric_drifts,
    stability_positive_metric_multipliers,
    stability_tier,
    stability_to_score,
    step_stability,
)

METRICS = ("economy", "military", "society", "diplomacy")


@pytest.mark.parametrize(
    ("s", "expected_label"),
    [
        (-3.0, "崩溃边缘"),
        (-2.5, "崩溃边缘"),
        (-2.49, "动荡"),
        (-1.5, "动荡"),
        (-0.5, "不稳"),
        (0.0, "常态"),
        (0.5, "常态"),
        (1.5, "稳固"),
        (2.5, "兴盛"),
        (2.51, "黄金时代"),
        (3.0, "黄金时代"),
    ],
)
def test_tier_boundaries(s: float, expected_label: str):
    assert stability_tier(s)["label"] == expected_label


def test_tier_table_metadata_is_complete():
    assert len(STABILITY_TIERS) == 7
    labels = [tier["label"] for tier in STABILITY_TIERS]
    assert labels == ["崩溃边缘", "动荡", "不稳", "常态", "稳固", "兴盛", "黄金时代"]

    for tier in STABILITY_TIERS:
        assert set(tier) >= {
            "id",
            "label",
            "max",
            "pos_mult",
            "neg_mult",
            "regime_meter_drift",
            "unlock_extra_decree",
        }
    # 负面乘数随档位下降单调不减
    neg_mults = [tier["neg_mult"] for tier in STABILITY_TIERS]
    assert neg_mults == [1.35, 1.25, 1.10, 1.00, 1.00, 1.00, 1.00]
    # 正面乘数逐档递增
    pos_mults = [tier["pos_mult"] for tier in STABILITY_TIERS]
    assert pos_mults == [1.0, 1.0, 1.0, 1.0, 1.08, 1.15, 1.20]


def test_tier_returned_as_independent_copy():
    first = stability_tier(-3.0)
    first["pos_mult"] = 99.0
    assert stability_tier(-3.0)["pos_mult"] == 1.0


@pytest.mark.parametrize(("s", "expected"), [(-3.0, 0.0), (0.0, 50.0), (3.0, 100.0)])
def test_stability_to_score_anchors(s: float, expected: float):
    assert stability_to_score(s) == pytest.approx(expected)


def test_stability_to_score_monotonic_and_clamped():
    # 越界输入被限幅
    assert stability_to_score(-10.0) == 0.0
    assert stability_to_score(10.0) == 100.0
    scores = [stability_to_score(s / 10.0) for s in range(-30, 31)]
    assert all(b > a for a, b in zip(scores, scores[1:]))
    assert scores[0] == 0.0 and scores[-1] == 100.0


def test_macro_multipliers_key_extremes():
    collapse = stability_macro_multipliers(-3.0)
    assert collapse["regime_meter_drift"] == pytest.approx(-1.0)
    assert collapse["neg_mult"] == pytest.approx(1.35)
    assert collapse["unlock_extra_decree"] is False

    golden = stability_macro_multipliers(3.0)
    assert golden["unlock_extra_decree"] is True
    assert golden["pos_mult"] == pytest.approx(1.20)
    assert golden["regime_meter_drift"] == pytest.approx(0.0)

    normal = stability_macro_multipliers(0.0)
    assert normal == {
        "pos_mult": pytest.approx(1.0),
        "neg_mult": pytest.approx(1.0),
        "regime_meter_drift": pytest.approx(0.0),
        "unlock_extra_decree": False,
    }


def test_step_stability_mean_reversion():
    # 零输入的常态：严格按 -0.08 s 向 0 回归
    assert step_stability(0.0, {}, {}) == pytest.approx(0.0)
    assert step_stability(-2.0, {}, {}) == pytest.approx(-1.84)
    assert step_stability(2.0, {}, {}) == pytest.approx(1.84)
    # 越稳定的正值越不易继续膨胀
    assert step_stability(3.0, {}, {}) == pytest.approx(2.76)
    assert step_stability(-3.0, {}, {}) == pytest.approx(-2.76)


def test_step_stability_single_turn_limits():
    assert step_stability(0.0, {}, {}, event_delta=10.0) == pytest.approx(1.2)
    assert step_stability(0.0, {}, {}, event_delta=-10.0) == pytest.approx(-1.2)
    assert step_stability(1.0, {}, {}, event_delta=5.0) == pytest.approx(2.2)


def test_step_stability_total_limits():
    assert step_stability(2.9, {}, {}, event_delta=5.0) == pytest.approx(3.0)
    assert step_stability(-2.9, {}, {}, event_delta=-5.0) == pytest.approx(-3.0)
    # 输入越界先限幅，再演化
    assert step_stability(10.0, {}, {}) == pytest.approx(step_stability(3.0, {}, {}))
    assert step_stability(-10.0, {}, {}) == pytest.approx(step_stability(-3.0, {}, {}))


def test_step_stability_war_penalty():
    neutral = step_stability(0.0, {}, {})
    exhausted = step_stability(0.0, {}, {}, active_wars=[{"war_exhaustion": 100.0, "warscore": 0.0}])
    losing = step_stability(0.0, {}, {}, active_wars=[{"war_exhaustion": 100.0, "warscore": -20.0}])
    assert exhausted == pytest.approx(neutral - 0.15)
    assert losing == pytest.approx(exhausted - 0.25)
    # warscore 为正时不再追加败战惩罚
    winning = step_stability(0.0, {}, {}, active_wars=[{"war_exhaustion": 100.0, "warscore": 20.0}])
    assert winning == pytest.approx(exhausted)


def test_step_stability_war_input_shapes():
    war = {"war_exhaustion": 60.0, "warscore": -12.0}
    as_list = step_stability(0.0, {}, {}, active_wars=[war])
    as_tuple = step_stability(0.0, {}, {}, active_wars=(war,))
    as_dict = step_stability(0.0, {}, {}, active_wars={"war-1": war})
    as_objects = step_stability(0.0, {}, {}, active_wars=[SimpleNamespace(war_exhaustion=60.0, warscore=-12.0)])
    assert as_list == as_tuple == as_dict == as_objects == pytest.approx(-0.34)
    # None 等价于无战局
    assert step_stability(0.0, {}, {}, active_wars=None) == pytest.approx(0.0)
    # exhaustion 旧字段名回退
    legacy = step_stability(0.0, {}, {}, active_wars=[{"exhaustion": 100.0, "warscore": 0.0}])
    assert legacy == pytest.approx(-0.15)


def test_step_stability_sliders():
    kappas = {"civic_admin": 0.22, "agriculture_infra": 0.18, "league_tribute": -0.26}
    high = step_stability(0.0, {"civic_admin": 100.0, "agriculture_infra": 100.0}, kappas)
    assert high == pytest.approx(0.40)
    low = step_stability(0.0, {"civic_admin": 0.0, "agriculture_infra": 0.0}, kappas)
    assert low == pytest.approx(-0.40)
    # 缺失滑块按中性 50 记 0 驱动
    assert step_stability(0.0, {"civic_admin": 50.0}, {"civic_admin": 0.22}) == pytest.approx(0.0)
    assert step_stability(0.0, {"league_tribute": 100.0}, kappas) == pytest.approx(-0.26)


def test_step_stability_regime_reputation_unrest_directions():
    assert step_stability(0.0, {}, {}, regime_meter=100.0) == pytest.approx(0.25)
    assert step_stability(0.0, {}, {}, regime_meter=0.0) == pytest.approx(-0.25)
    assert step_stability(0.0, {}, {}, reputation=100.0) == pytest.approx(0.05)
    assert step_stability(0.0, {}, {}, reputation=0.0) == pytest.approx(-0.05)
    assert step_stability(0.0, {}, {}, province_unrest_mean=100.0) == pytest.approx(-0.03)
    assert step_stability(0.0, {}, {}, province_unrest_mean=0.0) == pytest.approx(0.03)
    assert step_stability(0.0, {}, {}, refusal_delta=-0.75) == pytest.approx(-0.75)


def test_step_stability_combines_all_drivers():
    result = step_stability(
        -1.0,
        {"a": 100.0},
        {"a": 0.2},
        regime_meter=80.0,
        event_delta=0.3,
        active_wars=[{"war_exhaustion": 50.0, "warscore": -10.0}],
        refusal_delta=-0.2,
        reputation=70.0,
        province_unrest_mean=60.0,
    )
    expected_delta = (
        -0.08 * -1.0
        + 0.2
        + 0.25 * (80.0 - 50.0) / 50.0
        + 0.3
        + (-0.15 * 0.5 - 0.25)
        - 0.2
        + 0.05 * (70.0 - 50.0) / 50.0
        - 0.03 * (60.0 - 50.0) / 50.0
    )
    assert result == pytest.approx(round(-1.0 + expected_delta, 4))


def test_metric_drift_reverse_polarity():
    alphas = {"economy": 0.35, "society": 0.45}
    positive = stability_metric_drifts(3.0, alphas)
    negative = stability_metric_drifts(-3.0, alphas)
    for metric in alphas:
        assert positive[metric] > 0.0
        assert negative[metric] < 0.0
        # 负侧惩罚放大 1.25×
        assert negative[metric] == pytest.approx(-1.25 * positive[metric], rel=1e-6)
    assert stability_metric_drifts(0.0, alphas) == {"economy": 0.0, "society": 0.0}
    # 越界输入先限幅
    assert stability_metric_drifts(10.0, alphas) == pytest.approx(stability_metric_drifts(3.0, alphas))
    assert stability_metric_drifts(-10.0, alphas) == pytest.approx(stability_metric_drifts(-3.0, alphas))


def test_positive_metric_multipliers_polarity_and_floor():
    alphas = {"economy": 0.45, "military": 0.30}
    golden = stability_positive_metric_multipliers(3.0, alphas)
    collapse = stability_positive_metric_multipliers(-3.0, alphas)
    for metric, alpha in alphas.items():
        assert golden[metric] > 1.0
        assert collapse[metric] < 1.0
        assert golden[metric] == pytest.approx(1.0 + (alpha / 8.0) * 3.0)
        assert collapse[metric] == pytest.approx(1.0 - (alpha / 8.0) * 3.0)
    # 乘数下限 0.5
    floor_map = stability_positive_metric_multipliers(-3.0, {"economy": 2.0})
    assert floor_map["economy"] == pytest.approx(0.5)
    assert stability_positive_metric_multipliers(0.0, alphas) == {"economy": 1.0, "military": 1.0}


def test_era_reference_constants_match_plan():
    assert set(ERA_STABILITY_ALPHA) == {"era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern"}
    assert ERA_STABILITY_ALPHA["era1_ancient"]["economy"] == pytest.approx(0.35)
    assert ERA_STABILITY_ALPHA["era2_renaissance"]["society"] == pytest.approx(0.50)
    assert ERA_STABILITY_ALPHA["era3_imperial"]["society"] == pytest.approx(0.55)
    assert ERA_STABILITY_ALPHA["era4_modern"]["diplomacy"] == pytest.approx(0.50)
    for era_id, alpha in ERA_STABILITY_ALPHA.items():
        assert set(alpha) == set(METRICS)
        assert all(0.0 < value <= 1.0 for value in alpha.values())
    assert ERA_MIN_STABILITY == {
        "era1_ancient": -1.0,
        "era2_renaissance": -1.5,
        "era3_imperial": -1.5,
        "era4_modern": -1.0,
    }
    # 红线必须落在持久化范围内
    assert all(-3.0 <= value <= 3.0 for value in ERA_MIN_STABILITY.values())
