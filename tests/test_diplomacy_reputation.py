"""政体外交权重、外交声誉与 Call to Arms（`backend/diplomacy_matrix.py`）单元测试。

覆盖：
- 6 政体 × 5 动作 × 5 维权重矩阵完整性与严格行和 `1.00`；
- `compute_diplomacy_score` 政体差异化、声誉/稳定度单调性、`score == 0 → p = 0.5`；
- `step_reputation` 均值回归、事件扣分/加分与 `[0, 100]` 限幅；
- `call_to_arms_relation_cost` 单调性及 `p_win=0.25` 相对 `0.80` 的 ≥2.5 倍消耗；
- `evaluate_call_to_arms` 履约/拒战完整惩罚项与 `seed_key` 确定性、抖动范围。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 允许从任意工作目录运行（pytest rootdir 不保证等于仓库根）
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.diplomacy_matrix import (
    ACTION_ALIASES,
    ACTION_THRESHOLDS,
    DIPLOMACY_DIMS,
    REGIME_DIPLOMACY_WEIGHTS,
    REPUTATION_DELTAS,
    call_to_arms_relation_cost,
    compute_diplomacy_score,
    evaluate_call_to_arms,
    normalize_action,
    regime_diplomacy_weights,
    step_reputation,
)

REGIMES = (
    "direct_democracy",
    "mercantile_oligarchy",
    "constitutional_monarchy",
    "presidential_market",
    "theocracy",
    "absolutist",
)
ACTIONS = ("alliance", "trade_pact", "non_aggression", "vassal", "call_to_arms")

EXPECTED_WEIGHTS = {
    ("direct_democracy", "alliance"): (0.20, 0.22, 0.25, 0.18, 0.15),
    ("direct_democracy", "trade_pact"): (0.12, 0.40, 0.22, 0.16, 0.10),
    ("direct_democracy", "non_aggression"): (0.18, 0.20, 0.28, 0.24, 0.10),
    ("direct_democracy", "vassal"): (0.28, 0.18, 0.16, 0.30, 0.08),
    ("direct_democracy", "call_to_arms"): (0.22, 0.16, 0.30, 0.16, 0.16),
    ("mercantile_oligarchy", "alliance"): (0.16, 0.35, 0.22, 0.14, 0.13),
    ("mercantile_oligarchy", "trade_pact"): (0.08, 0.55, 0.18, 0.12, 0.07),
    ("mercantile_oligarchy", "non_aggression"): (0.14, 0.38, 0.24, 0.16, 0.08),
    ("mercantile_oligarchy", "vassal"): (0.22, 0.34, 0.14, 0.22, 0.08),
    ("mercantile_oligarchy", "call_to_arms"): (0.18, 0.30, 0.26, 0.12, 0.14),
    ("constitutional_monarchy", "alliance"): (0.30, 0.16, 0.22, 0.20, 0.12),
    ("constitutional_monarchy", "trade_pact"): (0.18, 0.38, 0.20, 0.16, 0.08),
    ("constitutional_monarchy", "non_aggression"): (0.26, 0.18, 0.24, 0.22, 0.10),
    ("constitutional_monarchy", "vassal"): (0.34, 0.14, 0.12, 0.30, 0.10),
    ("constitutional_monarchy", "call_to_arms"): (0.32, 0.14, 0.24, 0.16, 0.14),
    ("presidential_market", "alliance"): (0.22, 0.26, 0.24, 0.14, 0.14),
    ("presidential_market", "trade_pact"): (0.10, 0.48, 0.20, 0.14, 0.08),
    ("presidential_market", "non_aggression"): (0.20, 0.26, 0.26, 0.18, 0.10),
    ("presidential_market", "vassal"): (0.26, 0.24, 0.14, 0.26, 0.10),
    ("presidential_market", "call_to_arms"): (0.24, 0.22, 0.28, 0.12, 0.14),
    ("theocracy", "alliance"): (0.18, 0.16, 0.34, 0.12, 0.20),
    ("theocracy", "trade_pact"): (0.10, 0.30, 0.30, 0.14, 0.16),
    ("theocracy", "non_aggression"): (0.20, 0.18, 0.34, 0.16, 0.12),
    ("theocracy", "vassal"): (0.26, 0.14, 0.22, 0.24, 0.14),
    ("theocracy", "call_to_arms"): (0.20, 0.14, 0.36, 0.12, 0.18),
    ("absolutist", "alliance"): (0.38, 0.14, 0.16, 0.22, 0.10),
    ("absolutist", "trade_pact"): (0.22, 0.34, 0.18, 0.18, 0.08),
    ("absolutist", "non_aggression"): (0.34, 0.16, 0.18, 0.24, 0.08),
    ("absolutist", "vassal"): (0.40, 0.12, 0.08, 0.34, 0.06),
    ("absolutist", "call_to_arms"): (0.36, 0.12, 0.18, 0.22, 0.12),
}


# ---------------------------------------------------------------------------
# 权重矩阵与门限
# ---------------------------------------------------------------------------


def test_diplomacy_dims():
    assert DIPLOMACY_DIMS == ("Mil", "Eco", "Rel", "Geo", "Rep")


def test_weights_matrix_is_complete():
    assert set(REGIME_DIPLOMACY_WEIGHTS) == set(REGIMES)
    for regime in REGIMES:
        assert set(REGIME_DIPLOMACY_WEIGHTS[regime]) == set(ACTIONS)
        for action in ACTIONS:
            weights = REGIME_DIPLOMACY_WEIGHTS[regime][action]
            assert set(weights) == set(DIPLOMACY_DIMS)


def test_every_weight_row_sums_to_one():
    total_cells = 0
    for regime, actions in REGIME_DIPLOMACY_WEIGHTS.items():
        for action, weights in actions.items():
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9), f"{regime}/{action}"
            assert all(value >= 0.0 for value in weights.values())
            total_cells += 1
    assert total_cells == len(REGIMES) * len(ACTIONS) == 30


def test_weight_values_match_design_table():
    assert set(EXPECTED_WEIGHTS) == {
        (regime, action) for regime in REGIMES for action in ACTIONS
    }
    for (regime, action), expected in EXPECTED_WEIGHTS.items():
        weights = REGIME_DIPLOMACY_WEIGHTS[regime][action]
        actual = tuple(weights[dim] for dim in DIPLOMACY_DIMS)
        assert actual == pytest.approx(expected), f"{regime}/{action}"


def test_action_thresholds_and_aliases():
    assert ACTION_THRESHOLDS == {
        "alliance": 55,
        "trade_pact": 35,
        "non_aggression": 25,
        "vassal": 65,
        "call_to_arms": 45,
    }
    assert ACTION_ALIASES == {
        "non_aggression_pact": "non_aggression",
        "demand_vassalage": "vassal",
        "war_call_ally": "call_to_arms",
    }
    for alias, canonical in ACTION_ALIASES.items():
        assert normalize_action(alias) == canonical
        assert normalize_action(canonical) == canonical


# ---------------------------------------------------------------------------
# compute_diplomacy_score
# ---------------------------------------------------------------------------


def test_regime_diplomacy_weights_lookup_and_fallback():
    assert regime_diplomacy_weights("mercantile_oligarchy", "trade_pact")["Eco"] == pytest.approx(0.55)
    # 未知政体回退直接民主
    assert regime_diplomacy_weights("unknown_regime", "alliance") == regime_diplomacy_weights(
        "direct_democracy", "alliance"
    )
    with pytest.raises(ValueError):
        regime_diplomacy_weights("direct_democracy", "not_an_action")
    # 返回副本，不会污染全局表
    weights = regime_diplomacy_weights("direct_democracy", "alliance")
    weights["Eco"] = 99.0
    assert REGIME_DIPLOMACY_WEIGHTS["direct_democracy"]["alliance"]["Eco"] == pytest.approx(0.22)


def test_compute_score_result_shape():
    result = compute_diplomacy_score("direct_democracy", "alliance", {dim: 0.6 for dim in DIPLOMACY_DIMS})
    assert set(result) == {"score", "will_accept", "accept_probability", "weighted_base", "weights"}
    assert isinstance(result["score"], int)
    assert isinstance(result["will_accept"], bool)
    assert 0.0 < result["accept_probability"] < 1.0
    assert result["weighted_base"] == pytest.approx(60.0, abs=1e-9)
    assert result["weights"] == REGIME_DIPLOMACY_WEIGHTS["direct_democracy"]["alliance"]


def test_regime_differentiated_eco_weights():
    oligarchy = regime_diplomacy_weights("mercantile_oligarchy", "trade_pact")
    despot = regime_diplomacy_weights("absolutist", "trade_pact")
    assert oligarchy["Eco"] == pytest.approx(0.55)
    assert despot["Eco"] == pytest.approx(0.34)
    assert oligarchy["Eco"] > despot["Eco"]

    # 纯经济因子下商业寡头的商约评分显著高于专制
    factors = {"Eco": 1.0, "Mil": 0.0, "Rel": 0.0, "Geo": 0.0, "Rep": 0.0}
    oligarchy_score = compute_diplomacy_score("mercantile_oligarchy", "trade_pact", factors)
    despot_score = compute_diplomacy_score("absolutist", "trade_pact", factors)
    assert oligarchy_score["weighted_base"] == pytest.approx(55.0)
    assert despot_score["weighted_base"] == pytest.approx(34.0)
    assert oligarchy_score["score"] > despot_score["score"]

    # 军威因子则倒向专制
    mil_factors = {"Mil": 1.0}
    despot_alliance = compute_diplomacy_score("absolutist", "alliance", mil_factors)
    democracy_alliance = compute_diplomacy_score("direct_democracy", "alliance", mil_factors)
    assert despot_alliance["weighted_base"] == pytest.approx(38.0)
    assert democracy_alliance["weighted_base"] == pytest.approx(20.0)


def test_score_uses_all_factors_and_clamps():
    low = compute_diplomacy_score("theocracy", "alliance", {dim: 0.0 for dim in DIPLOMACY_DIMS})
    high = compute_diplomacy_score("theocracy", "alliance", {dim: 1.0 for dim in DIPLOMACY_DIMS})
    assert low["weighted_base"] == pytest.approx(0.0)
    assert high["weighted_base"] == pytest.approx(100.0)
    # 越界因子限幅到 [0, 1]
    overshoot = compute_diplomacy_score("theocracy", "alliance", {dim: 5.0 for dim in DIPLOMACY_DIMS})
    assert overshoot["weighted_base"] == pytest.approx(100.0)
    undershoot = compute_diplomacy_score("theocracy", "alliance", {dim: -5.0 for dim in DIPLOMACY_DIMS})
    assert undershoot["weighted_base"] == pytest.approx(0.0)
    # 小写键兼容
    lower = compute_diplomacy_score(
        "theocracy", "alliance", {dim.lower(): 0.5 for dim in DIPLOMACY_DIMS}
    )
    assert lower["weighted_base"] == pytest.approx(50.0)
    # 缺失维度按 0
    partial = compute_diplomacy_score("theocracy", "alliance", {"Eco": 1.0})
    assert partial["weighted_base"] == pytest.approx(16.0)


def test_score_action_threshold_offsets():
    factors = {dim: 0.5 for dim in DIPLOMACY_DIMS}
    scores = {
        action: compute_diplomacy_score("presidential_market", action, factors)["score"]
        for action in ACTIONS
    }
    # 门限越低越容易通过
    assert scores["non_aggression"] > scores["trade_pact"] > scores["call_to_arms"] > scores["alliance"] > scores["vassal"]


def test_score_reputation_and_stability_monotonicity():
    factors = {dim: 0.6 for dim in DIPLOMACY_DIMS}
    rep_scores = [
        compute_diplomacy_score("constitutional_monarchy", "alliance", factors, reputation=rep)["score"]
        for rep in (0.0, 25.0, 50.0, 75.0, 100.0)
    ]
    assert all(b > a for a, b in zip(rep_scores, rep_scores[1:]))
    assert rep_scores[2] == compute_diplomacy_score(
        "constitutional_monarchy", "alliance", factors, reputation=50.0
    )["score"]

    stability_scores = [
        compute_diplomacy_score("constitutional_monarchy", "alliance", factors, stability=stab)["score"]
        for stab in (-3.0, -1.0, 0.0, 1.0, 3.0)
    ]
    assert all(b > a for a, b in zip(stability_scores, stability_scores[1:]))
    assert stability_scores[2] == compute_diplomacy_score(
        "constitutional_monarchy", "alliance", factors, stability=0.0
    )["score"]

    # 声誉与稳定度同时抬升 → 概率同步抬升
    probabilities = [
        compute_diplomacy_score(
            "constitutional_monarchy",
            "alliance",
            factors,
            reputation=rep,
            stability=stab,
        )["accept_probability"]
        for rep, stab in ((10.0, -2.0), (30.0, -1.0), (50.0, 0.0), (70.0, 1.0), (90.0, 2.0))
    ]
    assert all(b > a for a, b in zip(probabilities, probabilities[1:]))


def test_score_zero_maps_to_half_probability():
    # trade_pact 门限 35，五维因子 0.5 → weighted_base 50 → 需 ml_delta_sum = -15 才恰好 score 0
    result = compute_diplomacy_score(
        "direct_democracy",
        "trade_pact",
        {dim: 0.5 for dim in DIPLOMACY_DIMS},
        ml_delta_sum=-15.0,
        reputation=50.0,
        stability=0.0,
    )
    assert result["score"] == 0
    assert result["accept_probability"] == pytest.approx(0.5)
    assert result["will_accept"] is True


def test_will_accept_sign_matches_score():
    factors = {dim: 0.5 for dim in DIPLOMACY_DIMS}
    # 五维 0.5 → weighted_base 50；vassal 门限 65 → 需 Δml ≥ 15 才过线
    for ml_delta, expected_accept in ((-30.0, False), (0.0, False), (15.0, True), (30.0, True)):
        result = compute_diplomacy_score("theocracy", "vassal", factors, ml_delta_sum=ml_delta)
        assert result["will_accept"] == (result["score"] >= 0)
        assert result["will_accept"] is expected_accept


def test_ml_delta_and_action_aliases():
    factors = {dim: 0.7 for dim in DIPLOMACY_DIMS}
    canonical = compute_diplomacy_score("presidential_market", "call_to_arms", factors, ml_delta_sum=4.0)
    aliased = compute_diplomacy_score("presidential_market", "war_call_ally", factors, ml_delta_sum=4.0)
    assert canonical == aliased

    assert compute_diplomacy_score("theocracy", "demand_vassalage", factors) == compute_diplomacy_score(
        "theocracy", "vassal", factors
    )
    assert compute_diplomacy_score(
        "direct_democracy", "non_aggression_pact", factors
    ) == compute_diplomacy_score("direct_democracy", "non_aggression", factors)

    with pytest.raises(ValueError):
        compute_diplomacy_score("direct_democracy", "war_declaration", factors)


def test_unknown_regime_falls_back_to_direct_democracy():
    factors = {dim: 0.4 for dim in DIPLOMACY_DIMS}
    assert compute_diplomacy_score("federative_unknown", "alliance", factors) == compute_diplomacy_score(
        "direct_democracy", "alliance", factors
    )


# ---------------------------------------------------------------------------
# step_reputation
# ---------------------------------------------------------------------------


def test_reputation_delta_table():
    assert REPUTATION_DELTAS == {
        "break_alliance": -15.0,
        "refuse_call_to_arms": -8.0,
        "unjustified_war": -12.0,
        "break_truce": -20.0,
        "fail_guarantee": -10.0,
        "honor_call_to_arms": 8.0,
        "mediate_peace": 10.0,
        "honor_truce": 5.0,
        "magnanimous_victory": 6.0,
        "grant_trade_charter": 2.0,
    }


def test_step_reputation_mean_reversion():
    assert step_reputation(50.0) == pytest.approx(50.0)
    assert step_reputation(80.0) == pytest.approx(78.5)
    assert step_reputation(20.0) == pytest.approx(21.5)
    # 越接近 50 回归越弱
    assert abs(step_reputation(60.0) - 60.0) < abs(step_reputation(80.0) - 80.0)


def test_step_reputation_event_forms():
    assert step_reputation(50.0, "mediate_peace") == pytest.approx(60.0)
    assert step_reputation(50.0, ["mediate_peace"]) == pytest.approx(60.0)
    assert step_reputation(50.0, 5.0) == pytest.approx(55.0)
    assert step_reputation(50.0, [3.0, -1.0]) == pytest.approx(52.0)
    assert step_reputation(50.0, ["mediate_peace", "grant_trade_charter"]) == pytest.approx(62.0)
    assert step_reputation(50.0, ["honor_call_to_arms", -8.0]) == pytest.approx(50.0)
    assert step_reputation(50.0, ["unknown_event"]) == pytest.approx(50.0)
    assert step_reputation(50.0, []) == pytest.approx(50.0)


def test_step_reputation_penalties_and_clamping():
    assert step_reputation(80.0, ["break_alliance"]) == pytest.approx(78.5 - 15.0)
    assert step_reputation(50.0, ["break_truce"]) == pytest.approx(30.0)
    assert step_reputation(5.0, ["break_truce"]) == 0.0
    assert step_reputation(
        99.0, ["mediate_peace", "magnanimous_victory", "honor_call_to_arms"]
    ) == pytest.approx(100.0)
    assert step_reputation(20.0, ["unjustified_war"]) == pytest.approx(21.5 - 12.0)
    # 负值与超界输入同样限幅
    assert step_reputation(-10.0) == pytest.approx(0.0)
    assert step_reputation(150.0, ["break_truce"]) == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# call_to_arms_relation_cost
# ---------------------------------------------------------------------------


def test_relation_cost_is_always_negative_and_clamped():
    assert call_to_arms_relation_cost(1.0, 100.0) == pytest.approx(-3.0)
    assert call_to_arms_relation_cost(0.0, -100.0) == pytest.approx(-(3.0 + 18.0 + 8.0))
    # p_win 越界限幅
    assert call_to_arms_relation_cost(5.0, 100.0) == pytest.approx(-3.0)
    assert call_to_arms_relation_cost(-5.0, 100.0) == pytest.approx(call_to_arms_relation_cost(0.0, 100.0))
    assert call_to_arms_relation_cost(0.5, 500.0) == pytest.approx(call_to_arms_relation_cost(0.5, 100.0))
    assert call_to_arms_relation_cost(0.5, -500.0) == pytest.approx(call_to_arms_relation_cost(0.5, -100.0))


def test_relation_cost_monotonicity():
    # 胜率越高，好感消耗越小（绝对值下降）
    by_p = [call_to_arms_relation_cost(p, 100.0) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(b > a for a, b in zip(by_p, by_p[1:]))
    # 关系越好，消耗越小
    by_rel = [call_to_arms_relation_cost(0.5, rel) for rel in (-100.0, -50.0, 0.0, 50.0, 100.0)]
    assert all(b > a for a, b in zip(by_rel, by_rel[1:]))


def test_relation_cost_low_win_rate_costs_at_least_2_5x():
    # 高好感（relation=100）：关系附加项为 0，低胜率消耗 ≥ 高胜率消耗的 2.5 倍
    low_win = abs(call_to_arms_relation_cost(0.25, 100.0))
    high_win = abs(call_to_arms_relation_cost(0.80, 100.0))
    assert low_win >= 2.5 * high_win, f"{low_win} vs {high_win}"
    # 高好感下的具体参考值
    assert call_to_arms_relation_cost(0.80, 100.0) == pytest.approx(-(3.0 + 18.0 * (0.2 ** 1.4)))
    assert call_to_arms_relation_cost(0.25, 100.0) == pytest.approx(-(3.0 + 18.0 * (0.75 ** 1.4)))

    # 关系附加项 4(1-relation/100) 与胜率无关，会稀释总消耗比；
    # 但剔除关系附加项后的「胜率相关项」任意好感下都 ≥ 2.5 倍
    for relation in (100.0, 50.0, 0.0, -60.0, -100.0):
        base_low = abs(call_to_arms_relation_cost(0.25, relation)) - 4.0 * (1.0 - relation / 100.0)
        base_high = abs(call_to_arms_relation_cost(0.80, relation)) - 4.0 * (1.0 - relation / 100.0)
        assert base_low >= 2.5 * base_high, f"relation={relation}: {base_low} vs {base_high}"


# ---------------------------------------------------------------------------
# evaluate_call_to_arms
# ---------------------------------------------------------------------------


def test_call_to_arms_high_win_high_relation_accepted():
    result = evaluate_call_to_arms(
        p_win=0.9,
        relation=100.0,
        ally_exhaustion=0.0,
        ally_at_war=False,
        target_same_bloc=False,
        player_reputation=80.0,
        same_culture=True,
        seed_key="",
    )
    assert result["accepted"] is True
    assert result["p_min"] == pytest.approx(0.30 - 0.10 * 0.8 - 0.05)
    assert result["effective_p_win"] == pytest.approx(0.9)
    assert result["refusal_penalties"] is None
    # evaluate 返回结果保留 4 位小数
    assert result["relation_delta"] == pytest.approx(call_to_arms_relation_cost(0.9, 100.0), abs=1e-4)


def test_call_to_arms_low_win_high_exhaustion_at_war_rejected():
    result = evaluate_call_to_arms(
        p_win=0.2,
        relation=-80.0,
        ally_exhaustion=80.0,
        ally_at_war=True,
        target_same_bloc=True,
        player_reputation=20.0,
        same_culture=False,
        seed_key="",
    )
    assert result["accepted"] is False
    # p_min = 0.30 + 0.30 * 0.9 + 0.08 + 0.12 + 0.15 - 0.02
    assert result["p_min"] == pytest.approx(0.90)
    assert result["effective_p_win"] == pytest.approx(0.2)
    assert result["relation_delta"] == pytest.approx(-25.0)
    assert result["refusal_penalties"] == {
        "alliance_broken": True,
        "relation_delta": -25.0,
        "refuser_stability_delta": -0.75,
        "refuser_reputation_delta": -8.0,
        "caller_reputation_delta": -2.0,
    }


def test_call_to_arms_p_min_drivers():
    base = evaluate_call_to_arms(p_win=0.5, relation=0.0)["p_min"]
    assert base == pytest.approx(0.30 + 0.30 * 0.5 - 0.10 * 0.5)
    assert evaluate_call_to_arms(p_win=0.5, relation=0.0, ally_exhaustion=100.0)["p_min"] == pytest.approx(
        base + 0.10
    )
    assert evaluate_call_to_arms(p_win=0.5, relation=0.0, ally_at_war=True)["p_min"] == pytest.approx(
        base + 0.12
    )
    assert evaluate_call_to_arms(p_win=0.5, relation=0.0, target_same_bloc=True)[
        "p_min"
    ] == pytest.approx(base + 0.15)
    assert evaluate_call_to_arms(p_win=0.5, relation=0.0, same_culture=True)["p_min"] == pytest.approx(
        base - 0.05
    )
    # 玩家声誉越高，盟友要求越低
    high_rep = evaluate_call_to_arms(p_win=0.5, relation=0.0, player_reputation=100.0)["p_min"]
    assert high_rep == pytest.approx(0.30 + 0.30 * 0.5 - 0.10)
    assert high_rep < base
    # p_min 始终落在 [0, 1]
    assert evaluate_call_to_arms(
        p_win=0.0,
        relation=-100.0,
        ally_exhaustion=100.0,
        ally_at_war=True,
        target_same_bloc=True,
        player_reputation=0.0,
    )["p_min"] <= 1.0
    assert evaluate_call_to_arms(p_win=1.0, relation=100.0, player_reputation=100.0)[
        "p_min"
    ] >= 0.0


def test_call_to_arms_acceptance_boundary_inclusive():
    # p_min = 0.25（rel=100, rep=50）→ effective 等于门限时履约
    result = evaluate_call_to_arms(p_win=0.25, relation=100.0)
    assert result["p_min"] == pytest.approx(0.25)
    assert result["accepted"] is True
    # 胜率略低于门限 → 拒战
    assert evaluate_call_to_arms(p_win=0.24, relation=100.0)["accepted"] is False


def test_call_to_arms_refusal_and_acceptance_across_relation():
    # 低胜率 + 极差关系 → 拒战
    rejected = evaluate_call_to_arms(p_win=0.25, relation=-100.0, ally_exhaustion=100.0)
    assert rejected["accepted"] is False
    # 同一低胜率 + 铁杆关系 → 履约
    accepted = evaluate_call_to_arms(p_win=0.25, relation=100.0)
    assert accepted["accepted"] is True
    assert accepted["relation_delta"] < 0.0


def test_call_to_arms_seed_determinism_and_jitter_bounds():
    kwargs = {"p_win": 0.5, "relation": 10.0, "player_reputation": 50.0}
    first = evaluate_call_to_arms(**kwargs, seed_key="era1:ATH:SPA")
    second = evaluate_call_to_arms(**kwargs, seed_key="era1:ATH:SPA")
    assert first == second
    jitter = first["effective_p_win"] - 0.5
    assert -0.03 <= jitter <= 0.03
    assert first["p_min"] == second["p_min"]

    # 空种子 → 无抖动
    plain = evaluate_call_to_arms(**kwargs, seed_key="")
    assert plain["effective_p_win"] == pytest.approx(0.5)

    # 不同种子产生不同抖动值（至少两种），但都落在 ±0.03
    seeds = [evaluate_call_to_arms(**kwargs, seed_key=f"seed-{i}")["effective_p_win"] for i in range(12)]
    assert len(set(seeds)) > 1
    assert all(abs(value - 0.5) <= 0.03 for value in seeds)


def test_call_to_arms_effective_p_win_clamped():
    assert evaluate_call_to_arms(p_win=2.0, relation=100.0, seed_key="")["effective_p_win"] == pytest.approx(
        1.0
    )
    assert evaluate_call_to_arms(p_win=-1.0, relation=100.0, seed_key="")["effective_p_win"] == pytest.approx(
        0.0
    )
