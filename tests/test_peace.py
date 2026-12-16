"""B3 和谈会议测试（契约 §5.3）：预算 / 定价 / 条款叠加 / 履约 / 序列化。"""

from __future__ import annotations

import copy

import pytest

from backend import peace, wars
from backend.peace import (
    ACCEPTANCE_ACCEPT_THRESHOLD,
    BUDGET_MAX,
    PEACE_TERMS,
    apply_proposal,
    budget_for,
    evaluate_proposal,
    open_conference,
    price_province,
    price_term,
    serialize_conference,
)

CONTRACT_TERMS = {
    "war_reparations",
    "force_disarmament",
    "release_subject",
    "puppet",
    "cede_colony",
    "humiliate_concede",
    "white_peace",
}

# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #


def _provinces() -> dict[str, dict]:
    return {
        "p1": {
            "province_id": "p1",
            "display_name": "阿提卡",
            "owner_id": "ATCH",
            "controller_id": "ATCH",
            "core_ids": ["ATCH"],
            "development": 32.0,
            "manpower": 18.0,
            "adjacency": ["p2"],
            "occupation_progress": 0.0,
        },
        "p2": {
            "province_id": "p2",
            "display_name": "拉科尼亚",
            "owner_id": "SPR",
            "controller_id": "SPR",
            "core_ids": ["SPR"],
            "development": 28.0,
            "manpower": 22.0,
            "adjacency": ["p1", "p3"],
            "occupation_progress": 0.0,
        },
        "p3": {
            "province_id": "p3",
            "display_name": "麦西尼亚",
            "owner_id": "SPR",
            "controller_id": "SPR",
            "core_ids": ["SPR"],
            "development": 12.0,
            "manpower": 6.0,
            "adjacency": ["p2"],
            "occupation_progress": 0.0,
        },
    }


def _polities() -> dict[str, dict]:
    return {
        "ATCH": {"code": "ATCH", "display_name": "雅典", "kind": "state", "cinc": 0.12},
        "SPR": {"code": "SPR", "display_name": "斯巴达", "kind": "state", "cinc": 0.10},
    }


def make_state(warscore=(60.0, -55.0), turn_count=4, exhaustion=(20.0, 20.0), **overrides):
    state = {
        "config": {"player_country": "ATCH", "player_country_name": "雅典", "player_cinc": 0.12},
        "era_id": "era1",
        "current_turn": 5,
        "year": -427,
        "polities": _polities(),
        "countries": {},
        "provinces": _provinces(),
        "wars": {},
        "active_wars": {},
        "peace_conference": {},
        "metrics": {"economy": 50.0, "diplomacy": 50.0, "society": 50.0, "military": 50.0},
        "diplomacy_points": 6,
        "reputation": 60.0,
        "relations": {},
        "treaties": [],
        "neighbors": [],
        "subjects": {},
        "colonies": {},
        "world_dispatches": [],
        "dispatch_seq": 0,
        "flags": [],
        "territory_overrides": {},
        "last_prediction": None,
    }
    state.update(overrides)
    war_id = wars.start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]
    war["turn_count"] = int(turn_count)
    war["warscore"] = {"ATCH": float(warscore[0]), "SPR": float(warscore[1])}
    war["war_exhaustion"] = {"ATCH": float(exhaustion[0]), "SPR": float(exhaustion[1])}
    war["morale"] = {"ATCH": 75.0, "SPR": 75.0}
    war["supply"] = {"ATCH": 85.0, "SPR": 85.0}
    state["_war_id"] = war_id
    return state


def _war(state):
    return state["wars"][state["_war_id"]]


# --------------------------------------------------------------------------- #
# 条款表
# --------------------------------------------------------------------------- #


def test_peace_terms_table_is_loaded_from_era_config():
    assert set(PEACE_TERMS) == CONTRACT_TERMS
    expected_costs = {
        "war_reparations": 20.0,
        "force_disarmament": 30.0,
        "release_subject": 25.0,
        "puppet": 60.0,
        "cede_colony": 15.0,
        "humiliate_concede": 0.0,
        "white_peace": 0.0,
    }
    for term_id, cost in expected_costs.items():
        term = PEACE_TERMS[term_id]
        assert float(term["cost"]) == cost
        assert term["label"] and not term["label"].isascii(), "label 必须是中文"
        assert term["description"] and term["historical_note"]


# --------------------------------------------------------------------------- #
# 预算
# --------------------------------------------------------------------------- #


def test_budget_formula_components():
    def war_with(advantage: float, turns: int, enemy_exhaustion: float) -> dict:
        war = wars.standalone_war(["A"], ["B"], turn_count=turns, enemy_exhaustion=enemy_exhaustion)
        war["warscore"] = {"A": advantage / 2.0, "B": -advantage / 2.0}
        return war

    assert budget_for(war_with(0.0, 0, 0.0), "attackers") == 0.0
    assert budget_for(war_with(20.0, 0, 0.0), "attackers") == pytest.approx(20.0)
    # 交战回合数封顶 8 回合
    assert budget_for(war_with(0.0, 25, 0.0), "attackers") == pytest.approx(8 * 2.5)
    assert budget_for(war_with(0.0, 0, 100.0), "attackers") == pytest.approx(30.0)
    # 战分劣势被截断到 0，且永不超上限
    assert budget_for(war_with(-40.0, 3, 0.0), "attackers") == 0.0
    assert budget_for(war_with(100.0, 8, 100.0), "attackers") == pytest.approx(150.0)
    assert budget_for(war_with(400.0, 8, 100.0), "attackers") == BUDGET_MAX


def test_budget_uses_proposer_side_view():
    state = make_state(warscore=(30.0, -20.0))
    war = _war(state)
    assert budget_for(war, "attackers") == pytest.approx(30.0 - (-20.0) + 4 * 2.5 + 20.0 * 0.30)
    assert budget_for(war, "defenders") == 0.0
    # 也可以直接传政体码
    assert budget_for(war, "SPR") == 0.0
    assert budget_for(war, "ATCH") == budget_for(war, "attackers")


# --------------------------------------------------------------------------- #
# 省份定价
# --------------------------------------------------------------------------- #


def test_province_price_four_tiers():
    state = make_state()
    provinces = state["provinces"]
    provinces["px_neutral"] = {
        "province_id": "px_neutral",
        "owner_id": "SPR",
        "controller_id": "SPR",
        "core_ids": [],
        "development": 0.0,
        "manpower": 0.0,
    }
    provinces["px_core"] = {**provinces["px_neutral"], "province_id": "px_core", "core_ids": ["SPR"]}
    provinces["px_colonial"] = {
        **provinces["px_neutral"],
        "province_id": "px_colonial",
        "is_colonial": True,
    }
    provinces["px_occupied"] = {
        **provinces["px_neutral"],
        "province_id": "px_occupied",
        "controller_id": "ATCH",
    }
    provinces["px_all"] = {
        **provinces["px_neutral"],
        "province_id": "px_all",
        "core_ids": ["SPR"],
        "is_colonial": True,
        "controller_id": "ATCH",
    }

    neutral = price_province(state, "px_neutral", "SPR", proposer="ATCH")
    assert neutral["price"] == pytest.approx(4.0)
    assert neutral["occupied_by_proposer"] is False
    assert neutral["is_core_of_enemy"] is False
    assert neutral["is_colonial"] is False

    core = price_province(state, "px_core", "SPR", proposer="ATCH")
    assert core["price"] == pytest.approx(4.0 * 1.6)
    assert core["is_core_of_enemy"] is True

    colonial = price_province(state, "px_colonial", "SPR", proposer="ATCH")
    assert colonial["price"] == pytest.approx(4.0 * 0.6)
    assert colonial["is_colonial"] is True

    occupied = price_province(state, "px_occupied", "SPR", proposer="ATCH")
    assert occupied["price"] == pytest.approx(4.0 * 0.8)
    assert occupied["occupied_by_proposer"] is True

    combined = price_province(state, "px_all", "SPR", proposer="ATCH")
    assert combined["price"] == pytest.approx(4.0 * 1.6 * 0.6 * 0.8, abs=0.01)

    # development / manpower 线性计入基准价
    base = price_province(state, "p3", "SPR", proposer="ATCH")
    assert base["price"] == pytest.approx((4.0 + 12.0 * 0.16 + 6.0 * 0.08) * 1.6, abs=0.01)


# --------------------------------------------------------------------------- #
# 条款定价与可用性
# --------------------------------------------------------------------------- #


def test_price_term_fixed_costs_and_min_warscore():
    state = make_state(warscore=(19.0, -19.0))
    war = _war(state)
    reparations = price_term("war_reparations", state, war, "attackers")
    assert reparations["price"] == 20.0
    assert reparations["available"] is False
    assert reparations["reason"]

    war["warscore"] = {"ATCH": 45.0, "SPR": -40.0}
    assert price_term("war_reparations", state, war, "attackers")["available"] is True
    assert price_term("force_disarmament", state, war, "attackers")["price"] == 30.0
    assert price_term("release_subject", state, war, "attackers")["price"] == 25.0
    assert price_term("puppet", state, war, "attackers")["price"] == 60.0
    assert price_term("puppet", state, war, "attackers")["available"] is True
    assert price_term("cede_colony", state, war, "attackers")["price"] == 15.0
    assert price_term("white_peace", state, war, "attackers")["available"] is True
    assert price_term("humiliate_concede", state, war, "attackers")["available"] is False

    war["warscore"] = {"ATCH": -40.0, "SPR": 45.0}
    assert price_term("humiliate_concede", state, war, "attackers")["available"] is True
    assert price_term("humiliate_concede", state, war, "attackers")["price"] == 0.0
    assert price_term("puppet", state, war, "attackers")["available"] is False
    # 伪条款：省级割地
    cession = price_term("cede_territory", state, war, "attackers")
    assert cession["price"] == 0.0 and cession["available"] is False
    # 未知条款
    assert price_term("nope", state, war, "attackers")["available"] is False


# --------------------------------------------------------------------------- #
# 会议：evaluate
# --------------------------------------------------------------------------- #


def test_open_conference_unknown_war_returns_none():
    state = make_state()
    assert open_conference(state, "missing") is None


def test_conference_shape_and_candidate_prices():
    state = make_state()
    conference = open_conference(state, state["_war_id"])
    for key in (
        "war_id",
        "budget",
        "spent",
        "selected_provinces",
        "selected_terms",
        "province_prices",
        "term_prices",
        "enemy_acceptance",
        "will_accept",
        "refusal_reason",
        "rounds",
    ):
        assert key in conference
    assert conference["budget"] == budget_for(_war(state), "attackers")
    assert conference["spent"] == 0.0
    assert set(conference["province_prices"]) == {"p2", "p3"}
    assert conference["province_prices"]["p2"] == pytest.approx(
        (4 + 28 * 0.16 + 22 * 0.08) * 1.6, abs=0.01
    )
    assert conference["term_prices"]["war_reparations"] == 20.0
    assert state["peace_conference"][state["_war_id"]] is conference


def test_evaluate_proposal_stacks_prices_and_matches_acceptance_formula():
    state = make_state(warscore=(60.0, -55.0), turn_count=4, exhaustion=(20.0, 30.0))
    war = _war(state)
    open_conference(state, state["_war_id"])
    conference = evaluate_proposal(
        state,
        state["_war_id"],
        ["p2", "p3"],
        ["war_reparations", "force_disarmament", "white_peace"],
    )
    p2 = price_province(state, "p2", "SPR", proposer="ATCH")["price"]
    p3 = price_province(state, "p3", "SPR", proposer="ATCH")["price"]
    expected_spent = round(p2 + p3 + 20.0 + 30.0 + 0.0, 2)
    assert conference["spent"] == pytest.approx(expected_spent)
    assert conference["province_prices"] == {"p2": p2, "p3": p3}
    assert conference["term_prices"] == {
        "war_reparations": 20.0,
        "force_disarmament": 30.0,
        "white_peace": 0.0,
    }
    budget = budget_for(war, "attackers")
    expected_acceptance = round(
        max(
            0.0,
            min(
                100.0,
                50.0 + (budget - expected_spent) * 0.8 + 30.0 * 0.25 - 75.0 * 0.15,
            ),
        ),
        2,
    )
    assert conference["enemy_acceptance"] == pytest.approx(expected_acceptance)
    assert conference["will_accept"] is (expected_spent <= budget and expected_acceptance >= 50.0)
    assert conference["rounds"] == 1
    assert conference["selected_terms"] == [
        "war_reparations",
        "force_disarmament",
        "white_peace",
    ]


def test_zero_cost_white_peace_still_needs_enemy_consent():
    state = make_state(warscore=(0.0, 0.0), turn_count=0, exhaustion=(0.0, 0.0))
    open_conference(state, state["_war_id"])
    conference = evaluate_proposal(state, state["_war_id"], [], ["white_peace"])
    assert conference["spent"] == 0.0
    assert conference["budget"] == 0.0
    assert conference["enemy_acceptance"] < ACCEPTANCE_ACCEPT_THRESHOLD
    assert conference["will_accept"] is False
    assert conference["refusal_reason"] == "enemy_refuses"


# --------------------------------------------------------------------------- #
# 履约：拒绝路径
# --------------------------------------------------------------------------- #


def test_over_budget_refusal_changes_nothing():
    state = make_state(warscore=(0.0, 0.0), turn_count=0, exhaustion=(0.0, 0.0))
    open_conference(state, state["_war_id"])
    snapshot = copy.deepcopy(state)
    result = apply_proposal(
        state,
        state["_war_id"],
        {"proposer": "ATCH", "selected_provinces": ["p2"], "selected_terms": ["force_disarmament"]},
    )
    assert result["success"] is False
    assert result["refusal_reason"] == "over_budget"
    assert result["war_continues"] is True
    assert result["shortfall"] > 0
    assert state == snapshot, "超预算拒绝不得修改 state"
    assert _war(state)["status"] == "active"
    assert state["provinces"]["p2"]["owner_id"] == "SPR"


def test_apply_proposal_requires_active_war():
    state = make_state()
    missing = apply_proposal(state, "missing")
    assert missing["success"] is False and missing["refusal_reason"] == "no_active_war"
    wars.end_war(state, state["_war_id"], "white_peace")
    ended = apply_proposal(state, state["_war_id"], {"selected_terms": ["white_peace"]})
    assert ended["success"] is False and ended["refusal_reason"] == "war_already_ended"


# --------------------------------------------------------------------------- #
# 履约：成功路径
# --------------------------------------------------------------------------- #


def test_accepted_proposal_transfers_province_and_sets_truce():
    state = make_state(warscore=(60.0, -55.0), turn_count=4, exhaustion=(20.0, 30.0))
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, ["p2"], ["war_reparations"])
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})

    assert result["success"] is True
    assert result["applied"]["provinces"] == ["p2"]
    province = state["provinces"]["p2"]
    assert province["owner_id"] == "ATCH"
    assert province["controller_id"] == "ATCH"
    assert "ATCH" in province["core_ids"], "core_ids 必须包含新主"
    assert "SPR" in province["core_ids"], "旧主保留为历史核心"
    assert result["province_transfers"] == [{"province_id": "p2", "from": "SPR", "to": "ATCH"}]
    override = state["territory_overrides"]["SPR"]
    assert override["status"] == "ceded"
    assert "owner" not in override
    assert override["province_transfers"] == [{"province_id": "p2", "from": "SPR", "to": "ATCH"}]
    assert state["provinces"]["p3"]["owner_id"] == "SPR"
    assert state["provinces"]["p3"]["controller_id"] == "SPR"

    war = _war(state)
    assert war["status"] == "ended"
    expected_truce = state["current_turn"] + 4
    assert result["truce_until_turn"] == expected_truce
    assert state["polities"]["SPR"]["truce_until_turn"] == expected_truce
    assert state["polities"]["SPR"]["status"] == "truce"
    # 赔款按预算占比缩放
    budget = result["budget"]
    gain = round(8.0 * min(1.0, result["spent"] / budget), 2)
    assert state["metrics"]["economy"] == pytest.approx(round(50.0 + gain, 2))
    assert state["polities"]["SPR"]["cinc"] == pytest.approx(0.10 * 0.94, rel=1e-6)


def test_force_disarmament_extends_truce_and_cuts_cinc():
    state = make_state(warscore=(45.0, -40.0), turn_count=4, exhaustion=(20.0, 30.0))
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, [], ["force_disarmament"])
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    assert state["polities"]["SPR"]["cinc"] == pytest.approx(0.10 * 0.86, rel=1e-6)
    assert state["metrics"]["diplomacy"] == pytest.approx(56.0)
    assert result["truce_turns"] == 6
    assert result["truce_until_turn"] == state["current_turn"] + 6
    assert state["polities"]["ATCH"]["truce_until_turn"] == state["current_turn"] + 6


def test_release_subject_frees_enemy_vassal():
    subjects = {
        "CHS": {
            "code": "CHS",
            "display_name": "希俄斯",
            "overlord": "SPR",
            "type": "tributary",
            "loyalty": 40.0,
            "history": [],
        }
    }
    state = make_state(
        warscore=(45.0, -40.0), turn_count=4, exhaustion=(20.0, 30.0), subjects=subjects
    )
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, [], ["release_subject"])
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    assert result["applied"]["released_subjects"] == ["CHS"]
    assert state["subjects"]["CHS"]["overlord"] is None
    assert state["subjects"]["CHS"]["loyalty"] > 40.0


def test_puppet_makes_enemy_a_vassal():
    state = make_state(warscore=(60.0, -55.0), turn_count=4, exhaustion=(20.0, 30.0))
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, [], ["puppet"])
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    vassal = state["subjects"]["SPR"]
    assert vassal["overlord"] == "ATCH"
    assert vassal["type"] == "vassal"
    assert vassal["provinces"] == ["p2", "p3"]
    assert state["polities"]["SPR"]["status_to_player"] == "vassal"


def test_puppet_degrades_without_subject_system():
    state = make_state(warscore=(60.0, -55.0), turn_count=4, exhaustion=(20.0, 30.0), subjects=None)
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, [], ["puppet"])
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    assert "puppet:force_disarmament" in result["applied"]["degraded"]
    assert state["polities"]["SPR"]["cinc"] == pytest.approx(0.10 * 0.86, rel=1e-6)
    assert state["relations"]["ATCH"]["SPR"] == pytest.approx(-60.0)


def test_cede_colony_moves_colony_and_its_provinces():
    colonies = {
        "CRT": {
            "colony_id": "CRT",
            "display_name": "克里特",
            "owner": "SPR",
            "provinces": ["p3"],
            "loyalty": 60.0,
            "history": [],
        }
    }
    state = make_state(
        warscore=(45.0, -40.0), turn_count=4, exhaustion=(20.0, 30.0), colonies=colonies
    )
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, [], ["cede_colony"])
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    assert state["colonies"]["CRT"]["owner"] == "ATCH"
    assert state["provinces"]["p3"]["owner_id"] == "ATCH"


def test_humiliate_concede_when_player_is_losing():
    state = make_state(warscore=(-45.0, 40.0), turn_count=8, exhaustion=(20.0, 90.0))
    war_id = state["_war_id"]
    open_conference(state, war_id)
    conference = evaluate_proposal(state, war_id, [], ["humiliate_concede"])
    assert conference["will_accept"] is True
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    assert result["outcome"]["winner"] == "SPR"
    assert state["provinces"]["p1"]["owner_id"] == "SPR"
    assert state["metrics"]["economy"] == pytest.approx(42.0)
    assert state["metrics"]["diplomacy"] == pytest.approx(44.0)
    assert state["relations"]["ATCH"]["SPR"] == pytest.approx(-35.0)
    assert result["province_transfers"][0] == {"province_id": "p1", "from": "ATCH", "to": "SPR"}


def test_white_peace_restores_occupation_and_society():
    state = make_state(warscore=(0.0, 0.0), turn_count=4, exhaustion=(40.0, 40.0))
    war_id = state["_war_id"]
    war = _war(state)
    war["provinces_occupied"] = {"p2": "ATCH"}
    state["provinces"]["p2"]["controller_id"] = "ATCH"

    open_conference(state, war_id)
    conference = evaluate_proposal(state, war_id, [], ["white_peace"])
    assert conference["will_accept"] is True
    result = apply_proposal(state, war_id, {"proposer": "ATCH"})
    assert result["success"] is True
    assert war["status"] == "ended"
    assert war["province_transfers"] == []
    assert state["provinces"]["p2"]["controller_id"] == "SPR"
    assert state["metrics"]["society"] == pytest.approx(52.0)
    assert result["truce_turns"] == 4


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #


def test_serialize_conference_reports_budget_and_catalog():
    state = make_state(warscore=(60.0, -55.0), turn_count=4, exhaustion=(20.0, 30.0))
    war_id = state["_war_id"]
    open_conference(state, war_id)
    evaluate_proposal(state, war_id, ["p2"], ["war_reparations"])
    payload = serialize_conference(state, war_id)

    assert payload["war_id"] == war_id
    assert payload["budget"] == budget_for(_war(state), "attackers")
    assert payload["spent"] == payload["conference"]["spent"]
    assert payload["remaining"] == pytest.approx(payload["budget"] - payload["spent"])
    assert payload["shortfall"] == 0.0
    assert {term["id"] for term in payload["terms"]} >= CONTRACT_TERMS | {"cede_territory"}
    assert {province["province_id"] for province in payload["provinces"]} == {"p2", "p3"}
    assert [p for p in payload["provinces"] if p["selected"]][0]["province_id"] == "p2"
    assert payload["conference"] is not state["peace_conference"][war_id], "序列化需深拷贝，避免前端误改"

    # 超预算时 shortfall 反映缺口
    conference = evaluate_proposal(state, war_id, ["p2", "p3"], ["puppet"])
    _ = conference
    payload = serialize_conference(state, war_id)
    if payload["spent"] > payload["budget"]:
        assert payload["shortfall"] == pytest.approx(payload["spent"] - payload["budget"])


def test_serialize_conference_missing_war_is_error_free():
    state = make_state()
    payload = serialize_conference(state, "missing")
    assert payload["status"] == "missing"
    assert payload["terms"] == []
