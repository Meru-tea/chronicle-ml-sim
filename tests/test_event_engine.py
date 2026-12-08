"""E1 事件引擎测试：条件求值 / 确定性抽取 / 事件链 / 预警 / 后果执行。

测试全部围绕 ``backend/event_engine.py`` 的公开 API，使用纯 dict 的鸭子类型
``GameState`` 替身，确保引擎不依赖 Pydantic 也能被独立验证。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from backend import event_engine as ee
from backend.event_engine import (
    EventOptionLockedError,
    apply_event_option_effects,
    compute_brewing_situations,
    estimate_fire_probability,
    evaluate_event_conditions,
    evaluate_option_unlock,
    load_era_event_catalog,
    materialize_event,
    record_diplomacy_memory,
    select_turn_event,
)
from backend.paths import get_resource_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMON_PATH = PROJECT_ROOT / "backend" / "era_configs" / "events_common.json"
MANIFEST_PATH = PROJECT_ROOT / "frontend" / "assets" / "events" / "manifest.json"
ART_DIR = PROJECT_ROOT / "frontend" / "assets" / "events"

REQUIRED_EVENT_KEYS = (
    "id",
    "title",
    "subtitle",
    "description",
    "category",
    "base_weight",
    "options",
)
REQUIRED_OPTION_KEYS = ("id", "text", "effects")


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #


def make_state(**overrides):
    """构造一个满足引擎全部读取路径的 era2 威尼斯战局。"""
    state = {
        "era_id": "era2_renaissance",
        "game_over": False,
        "config": {
            "player_country": "VEN",
            "player_country_name": "威尼斯共和国",
        },
        "current_turn": 5,
        "year": 1352,
        "metrics": {"economy": 62.0, "military": 48.0, "society": 55.0, "diplomacy": 60.0},
        "stability": 0.4,
        "reputation": 52.0,
        "budget_limit": 100.0,
        "diplomacy_points": 8,
        "countries": {
            "VEN": {
                "name": "VEN",
                "display_name": "威尼斯共和国",
                "tier": "major",
                "metrics": {"economy": 62.0, "military": 48.0, "society": 55.0, "diplomacy": 60.0},
                "stability": 0.4,
                "reputation": 52.0,
                "manpower_pool": 300.0,
                "standing_army": 120.0,
                "capital_province": "PV1",
            },
            "OTT": {
                "name": "OTT",
                "display_name": "奥斯曼帝国",
                "tier": "major",
                "metrics": {"economy": 55.0, "military": 72.0, "society": 50.0, "diplomacy": 45.0},
                "stability": 0.2,
                "cinc": 0.30,
                "standing_army": 220.0,
                "is_hre_emperor": False,
                "hre_member": "none",
                "capital_province": "PV9",
            },
            "HRE": {
                "name": "HRE",
                "display_name": "神圣罗马帝国",
                "tier": "major",
                "metrics": {"economy": 58.0, "military": 60.0, "society": 52.0, "diplomacy": 55.0},
                "stability": 0.1,
                "cinc": 0.25,
                "standing_army": 180.0,
                "is_hre_emperor": True,
                "hre_member": "de_jure",
            },
            "GEN": {
                "name": "GEN",
                "display_name": "热那亚共和国",
                "tier": "minor",
                "metrics": {"economy": 58.0, "military": 40.0, "society": 48.0, "diplomacy": 42.0},
                "stability": -0.4,
                "cinc": 0.10,
                "standing_army": 60.0,
            },
            "MIL": {
                "name": "MIL",
                "display_name": "米兰公国",
                "tier": "minor",
                "metrics": {"economy": 50.0, "military": 46.0, "society": 47.0, "diplomacy": 40.0},
                "stability": -0.8,
                "cinc": 0.08,
                "standing_army": 55.0,
            },
            "KINGDO": {
                "name": "KINGDO",
                "display_name": "匈牙利王国",
                "tier": "major",
                "metrics": {"economy": 45.0, "military": 58.0, "society": 46.0, "diplomacy": 44.0},
                "stability": -0.2,
                "cinc": 0.18,
                "standing_army": 140.0,
            },
        },
        "neighbors": [
            {
                "code": "OTT",
                "name": "Ottoman",
                "display_name": "奥斯曼帝国",
                "relation": -30.0,
                "cinc": 0.30,
                "status": "active",
            },
            {
                "code": "GEN",
                "name": "Genoa",
                "display_name": "热那亚共和国",
                "relation": -45.0,
                "cinc": 0.10,
                "status": "active",
            },
            {
                "code": "HRE",
                "name": "HRE",
                "display_name": "神圣罗马帝国",
                "relation": 20.0,
                "cinc": 0.25,
                "status": "active",
            },
        ],
        "relations": {
            "VEN": {"OTT": -30.0, "GEN": -45.0, "HRE": 20.0},
            "OTT": {"HRE": -40.0, "GEN": -20.0},
            "HRE": {"OTT": -40.0, "GEN": 5.0},
            "GEN": {"MIL": -10.0},
        },
        "treaties": [
            {"type": "trade", "parties": ["VEN", "GEN"], "start_year": 1350, "name": "威尼斯—热那亚商约"},
            {"type": "alliance", "parties": ["VEN", "HRE"], "start_year": 1351, "name": "威尼斯—帝国盟约"},
        ],
        "provinces": {
            "PV1": {
                "province_id": "PV1",
                "name": "威尼斯",
                "owner_id": "VEN",
                "development": 42.0,
                "unrest": 20.0,
                "production": 30.0,
                "adjacency": ["PV2", "PV3"],
            },
            "PV2": {
                "province_id": "PV2",
                "name": "维罗纳",
                "owner_id": "VEN",
                "development": 24.0,
                "unrest": 38.0,
                "production": 18.0,
                "adjacency": ["PV1", "PV4"],
            },
            "PV3": {
                "province_id": "PV3",
                "name": "热那亚城",
                "owner_id": "GEN",
                "development": 30.0,
                "unrest": 10.0,
                "production": 22.0,
                "adjacency": ["PV1"],
            },
        },
        "active_wars": {},
        "fired_events": [],
        "flags": [],
        "diplomacy_memory": [],
    }
    state.update(overrides)
    return state


VALID_PREDICTION = {
    "stacking_consensus": {"war_risk": 0.78},
    "bayes_crisis_prob": 0.66,
    "is_anomaly": True,
}


@pytest.fixture()
def state():
    return make_state()


@pytest.fixture(scope="module")
def common_events():
    return ee._load_json_events("backend/era_configs/events_common.json")


@pytest.fixture(scope="module")
def catalog():
    return load_era_event_catalog("era2_renaissance", make_state())


# --------------------------------------------------------------------------- #
# (A) 事件库加载
# --------------------------------------------------------------------------- #


def test_common_catalog_loads_all_fourteen_templates(common_events):
    assert len(common_events) == 14
    ids = [event["id"] for event in common_events]
    assert len(set(ids)) == 14
    categories = {event["category"] for event in common_events}
    assert {"diplomacy", "opportunity", "crisis", "chain"} <= categories


def test_catalog_merges_common_and_era_specific(state):
    catalog = load_era_event_catalog("era1_classical", state)
    ids = {event["id"] for event in catalog}
    assert "evt_common_border_buildup" in ids
    assert len(catalog) > 14  # era1 专属事件已并入
    assert len(ids) == len(catalog)  # 同 id 去重


def test_catalog_conditional_overrides_historical_fixed_year(state):
    historical = {
        "id": "evt_common_border_buildup",
        "title": "旧版固定年份事件",
        "year": 1352,
        "is_historical": True,
        "options": [{"id": "old", "text": "旧选项", "effects": {}}],
    }
    state["config"]["historical_events"] = [
        historical,
        {
            "id": "evt_legacy_only",
            "title": "仅存在于历史的旧事件",
            "year": 1352,
            "is_historical": True,
            "options": [{"id": "legacy", "text": "旧", "effects": {}}],
        },
    ]
    catalog = load_era_event_catalog("era2_renaissance", state)
    index = {event["id"]: event for event in catalog}
    # 条件化模板覆写了同 id 的固定年份史实事件
    assert index["evt_common_border_buildup"]["title"] != "旧版固定年份事件"
    assert "conditions" in index["evt_common_border_buildup"]
    # 未出现在 JSON 中的历史事件仍被保留
    assert index["evt_legacy_only"]["title"] == "仅存在于历史的旧事件"


def test_catalog_missing_files_degrade_to_empty(monkeypatch):
    monkeypatch.setattr(ee, "_load_json_events", lambda _path: [])
    assert load_era_event_catalog("era4_industrial", make_state()) == []


# --------------------------------------------------------------------------- #
# (B) 外交记忆
# --------------------------------------------------------------------------- #


def test_record_diplomacy_memory_keeps_last_four_turns(state):
    for turn in range(1, 8):
        state["current_turn"] = turn
        state["year"] = 1347 + turn
        record_diplomacy_memory(state, "declare_war", "GEN", extra={"casus_belli": "border"})
    memory = state["diplomacy_memory"]
    assert [entry["turn"] for entry in memory] == [4, 5, 6, 7]
    assert all(entry["action"] == "declare_war" for entry in memory)
    assert memory[-1]["target_code"] == "GEN"
    assert memory[-1]["target_name"] == "热那亚共和国"
    assert memory[-1]["extra"] == {"casus_belli": "border"}
    assert set(memory[-1]) == {"turn", "year", "action", "target_code", "target_name", "extra"}


def test_recent_diplomacy_condition_binds_target(state):
    record_diplomacy_memory(state, "declare_war", "OTT")
    event = {"id": "x", "category": "diplomacy", "conditions": {"recent_diplomacy": ["declare_war"]}}
    result = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert result["eligible"] is True
    assert result["bindings"]["target"] == "OTT"
    assert result["bindings"]["target_name"] == "奥斯曼帝国"

    stale = evaluate_event_conditions(
        {"id": "y", "conditions": {"recent_diplomacy": ["annex"]}}, state, VALID_PREDICTION
    )
    assert stale["eligible"] is False


# --------------------------------------------------------------------------- #
# (C) 条件求值
# --------------------------------------------------------------------------- #


def test_player_metrics_and_domestic_conditions(state):
    event = {
        "id": "metrics",
        "conditions": {
            "player_metrics": {"economy_gt": 60, "military_gt": 45},
            "stability_lt": 1.0,
            "reputation_gt": 50,
            "manpower_gt": 200,
            "active_wars_min": 0,
            "active_wars_max": 1,
            "ally_count_min": 1,
            "unrest_lt": 40,
        },
    }
    result = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert result["eligible"] is True
    assert result["satisfied"] == result["total"] == 9
    assert 2 <= len(result["reasons"]) <= 4

    state["metrics"]["military"] = 40
    failing = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert failing["eligible"] is False
    assert failing["satisfied"] == failing["total"] - 1


def test_ml_signal_conditions(state):
    event = {
        "id": "ml",
        "conditions": {
            "ml_risk_gt": 0.7,
            "ml_bayes_gt": 0.6,
            "ml_anomaly": True,
        },
    }
    result = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert result["eligible"] is True
    assert any("ML" in reason or "GMM" in reason for reason in result["reasons"])

    calm = {"stacking_consensus": {"war_risk": 0.1}, "bayes_crisis_prob": 0.1, "is_anomaly": False}
    assert evaluate_event_conditions(event, state, calm)["eligible"] is False


def test_ml_risk_boosts_crisis_weight(state):
    event = {
        "id": "weight",
        "category": "crisis",
        "base_weight": 1.0,
        "weight_factors": [{"key": "reputation_lt", "value": 60, "mult": 1.5}],
    }
    risk = evaluate_event_conditions(event, state, VALID_PREDICTION)["weight"]
    calm = evaluate_event_conditions(
        event, state, {"stacking_consensus": {"war_risk": 0.0}, "bayes_crisis_prob": 0.0}
    )["weight"]
    assert risk > calm
    assert risk == pytest.approx(1.5 * ee._ml_weight_boost(event, state, VALID_PREDICTION))


def test_target_matching_any_major_binds_lowest_relation(state):
    event = {"id": "t", "conditions": {"target": {"any_major": True, "relation_lt": -15}}}
    result = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert result["eligible"] is True
    assert result["bindings"]["target"] == "OTT"
    assert result["bindings"]["target_name"] == "奥斯曼帝国"
    assert "好感" in result["reasons"][0]


def test_target_matching_code_alias_and_hre_fields(state):
    alias_event = {"id": "a", "conditions": {"target": {"code": "HUN"}}}
    result = evaluate_event_conditions(alias_event, state, VALID_PREDICTION)
    assert result["eligible"] is True
    assert result["bindings"]["target"] == "KINGDO"

    emperor = {
        "id": "e",
        "conditions": {"target": {"code": "HRE", "is_hre_emperor": True, "hre_member": "de_jure"}},
    }
    assert evaluate_event_conditions(emperor, state, VALID_PREDICTION)["eligible"] is True

    ratio = {"id": "r", "conditions": {"target": {"code": "OTT", "military_ratio_gt": 1.2}}}
    assert evaluate_event_conditions(ratio, state, VALID_PREDICTION)["eligible"] is True


def test_target_matching_filters_by_status(state):
    allied = {"id": "s", "conditions": {"target": {"status_in": ["allied"]}}}
    result = evaluate_event_conditions(allied, state, VALID_PREDICTION)
    assert result["eligible"] is True
    assert result["bindings"]["target"] == "HRE"

    not_at_war = {"id": "n", "conditions": {"target": {"code": "OTT", "status_not_in": ["at_war"]}}}
    assert evaluate_event_conditions(not_at_war, state, VALID_PREDICTION)["eligible"] is True


def test_third_party_pair_binds_both_sides(state):
    event = {"id": "p", "conditions": {"third_party_pair": {"any_pair": True, "relation_lt": -30}}}
    result = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert result["eligible"] is True
    bindings = result["bindings"]
    assert {bindings["third_a"], bindings["third_b"]} == {"OTT", "HRE"}
    assert bindings["third_a_name"] == "神圣罗马帝国"
    assert bindings["third_b_name"] == "奥斯曼帝国"

    explicit = {
        "id": "p2",
        "conditions": {"third_party_pair": {"codes": ["HUN", "OTT"], "relation_lt": 0}},
    }
    explicit_result = evaluate_event_conditions(explicit, state, VALID_PREDICTION)
    assert explicit_result["eligible"] is True
    assert {explicit_result["bindings"]["third_a"], explicit_result["bindings"]["third_b"]} == {
        "KINGDO",
        "OTT",
    }


def test_flags_and_any_of_conditions(state):
    state["event_flags"] = {"border_incident"}
    event = {
        "id": "f",
        "conditions": {
            "has_flags": ["border_incident"],
            "not_flags": ["war_over"],
            "any_of": [{"economy_lt": 10}, {"stability_lt": 0.5}],
        },
    }
    result = evaluate_event_conditions(event, state, VALID_PREDICTION)
    assert result["eligible"] is True

    state["event_flags"].add("war_over")
    assert evaluate_event_conditions(event, state, VALID_PREDICTION)["eligible"] is False


def test_event_condition_wrappers_and_year_window(state):
    event = {
        "id": "w",
        "year_min": 1350,
        "year_max": 1360,
        "turn_min": 1,
        "turn_max": 10,
        "player_metrics": {"diplomacy_gt": 50},
    }
    state["year"], state["current_turn"] = 1352, 5
    assert evaluate_event_conditions(event, state, VALID_PREDICTION)["eligible"] is True
    state["year"] = 1400
    assert evaluate_event_conditions(event, state, VALID_PREDICTION)["eligible"] is False


# --------------------------------------------------------------------------- #
# (D) 条件化选项解锁
# --------------------------------------------------------------------------- #


def test_option_unlock_badges_and_locked_execution(state):
    option = {
        "id": "opt",
        "text": "调停",
        "effects": {"reputation": 3},
        "is_diplomatic_unlock": True,
        "badge_label": "高声誉调停",
        "unlock_conditions": {"reputation_gt": 55},
    }
    unlocked, badge, diplomatic = evaluate_option_unlock(option, state)
    assert unlocked is False
    assert badge == "🔒 高声誉调停"
    assert diplomatic is True
    with pytest.raises(EventOptionLockedError):
        apply_event_option_effects(
            state, {"id": "e", "category": "diplomacy"}, {**option, "unlocked": False}
        )

    state["reputation"] = 70.0
    unlocked, badge, _ = evaluate_option_unlock(option, state)
    assert unlocked is True
    assert badge == "✦ 高声誉调停"


def test_option_unlock_allied_with_and_flags(state):
    allied = {"id": "a", "unlock_conditions": {"allied_with": "{target}"}, "text": "x", "effects": {}}
    bindings = {"target": "HRE", "target_name": "神圣罗马帝国"}
    assert evaluate_option_unlock(allied, state, bindings)[0] is True
    assert evaluate_option_unlock(allied, state, {"target": "OTT"})[0] is False

    state["event_flags"] = {"academy_founded"}
    flagged = {"id": "f", "unlock_conditions": {"has_flags": ["academy_founded"]}, "text": "x"}
    assert evaluate_option_unlock(flagged, state)[0] is True
    assert evaluate_option_unlock({**flagged, "unlock_conditions": {"has_flags": ["nope"]}}, state)[0] is False

    metric = {
        "id": "m",
        "unlock_conditions": {"economy_gt": 60, "military_gt": 40, "stability_gt": 0.2},
        "text": "x",
    }
    assert evaluate_option_unlock(metric, state)[0] is True


def test_materialize_event_substitutes_placeholders(state, common_events):
    template = next(event for event in common_events if event["id"] == "evt_common_chain_caravan_clash")
    card = materialize_event(
        template,
        {"target": "GEN", "target_name": "热那亚共和国"},
        state,
        VALID_PREDICTION,
    )
    assert "{target" not in card["subtitle"] and "{target" not in card["description"]
    assert "热那亚共和国" in card["description"]
    assert card["options"][0]["effects"]["relations"] == {"GEN": 10}
    assert card["options"][0]["effects"]["treaty"]["target"] == "GEN"
    assert card["options"][0]["effects"]["queue_chain"]["event_id"] == "evt_common_chain_ultimatum"
    for option in card["options"]:
        assert option["unlock_badge"].startswith(("✦ ", "🔒 "))
        assert isinstance(option["unlocked"], bool)


def test_materialize_third_party_relations_keys(state, common_events):
    template = next(event for event in common_events if event["id"] == "evt_common_great_power_mediation")
    bindings = {
        "third_a": "HRE",
        "third_a_name": "神圣罗马帝国",
        "third_b": "OTT",
        "third_b_name": "奥斯曼帝国",
    }
    card = materialize_event(template, bindings, state, VALID_PREDICTION)
    relations = card["options"][1]["effects"]["relations"]
    assert relations == {"HRE": 12, "OTT": -15}
    assert "神圣罗马帝国" in card["subtitle"]


# --------------------------------------------------------------------------- #
# (E) 确定性抽取 / 防 S/L
# --------------------------------------------------------------------------- #


def test_fire_probability_bounds_and_empty_streak_boost(state):
    calm = {"stacking_consensus": {"war_risk": 0.0}, "bayes_crisis_prob": 0.0}
    low = estimate_fire_probability(state, calm, pool_size=1, pool_weight=1.0)
    assert 0.72 <= low <= 0.96

    state["current_turn"] = 1
    state["event_last_turn"] = 0
    streak = estimate_fire_probability(state, calm, pool_size=1, pool_weight=1.0)
    assert streak >= 0.92
    assert streak <= 0.96


def test_selection_is_deterministic_across_identical_states(catalog):
    state_a = make_state()
    state_b = copy.deepcopy(state_a)
    card_a = select_turn_event(state_a, VALID_PREDICTION, catalog)
    card_b = select_turn_event(state_b, VALID_PREDICTION, catalog)
    assert card_a == card_b
    if card_a is not None:
        card_a.pop("options", None)
        card_b.pop("options", None)
        assert card_a == card_b


def test_selection_never_repeats_fired_once_events(catalog):
    once_catalog = [event for event in catalog if event.get("once", True)]
    state = make_state()
    state["fired_events"] = [event["id"] for event in once_catalog]
    assert select_turn_event(state, VALID_PREDICTION, once_catalog) is None

    # 完整目录中仍可触发可重复事件，但绝不再触发已记录的 once 事件。
    state = make_state()
    state["fired_events"] = [event["id"] for event in once_catalog]
    card = select_turn_event(state, VALID_PREDICTION, catalog)
    if card is not None:
        assert card["id"] not in {event["id"] for event in once_catalog}


def test_selection_eventually_fires_and_skips_when_game_over(catalog):
    once_ids = {event["id"] for event in catalog if event.get("once", True)}
    fired = []
    state = make_state()
    for turn in range(1, 10):
        state["current_turn"] = turn
        state["year"] = 1347 + turn
        state["event_last_turn"] = turn - 2
        card = select_turn_event(state, VALID_PREDICTION, catalog)
        if card is not None:
            fired.append(card)
            # 模拟事件已结算，保证 once 事件不会在同一局重复
            if card["id"] not in state["fired_events"]:
                state["fired_events"].append(card["id"])
    assert fired, "连续 9 回合应至少触发一次事件"
    once_hits = [card["id"] for card in fired if card["id"] in once_ids]
    assert len(once_hits) == len(set(once_hits)), "once 事件不应在记录 fired 后重复"

    over = make_state(game_over=True)
    assert select_turn_event(over, VALID_PREDICTION, catalog) is None


def test_selection_uses_sha256_seed_parts(state, monkeypatch):
    captured = {}
    original = ee._hash_unit

    def spy(*parts):
        captured.setdefault("parts", parts)
        return original(*parts)

    monkeypatch.setattr(ee, "_hash_unit", spy)
    state["fired_events"] = ["a", "b"]
    state["stability"] = 0.44
    state["reputation"] = 52.4
    select_turn_event(state, VALID_PREDICTION, load_era_event_catalog("era2_renaissance", state))
    seed = captured["parts"][1:]
    assert seed == ("era2_renaissance", "5", "1352", "2", "0.4", "52")


# --------------------------------------------------------------------------- #
# (F) 两段式事件链
# --------------------------------------------------------------------------- #


def test_two_step_chain_queue_and_trigger(state, common_events):
    catalog = common_events
    step1 = next(event for event in catalog if event["id"] == "evt_common_chain_caravan_clash")
    result = evaluate_event_conditions(step1, state, VALID_PREDICTION)
    assert result["eligible"] is True
    card = materialize_event(step1, result["bindings"], state, VALID_PREDICTION, reasons=result["reasons"])
    option = next(item for item in card["options"] if item["id"] == "caravan_clash_compensate")
    apply_event_option_effects(state, card, option)

    pending = state["pending_event_chains"]
    assert len(pending) == 1
    assert pending[0]["event_id"] == "evt_common_chain_ultimatum"
    assert pending[0]["due_turn"] == state["current_turn"] + 2
    assert pending[0]["bindings"]["target"] == card["bindings"]["target"]
    assert "evt_common_chain_caravan_clash" in state["fired_events"]

    # 未到期时不应触发链事件
    state["current_turn"] = pending[0]["due_turn"] - 1
    premature = select_turn_event(state, VALID_PREDICTION, catalog)
    assert premature is None or premature["id"] != "evt_common_chain_ultimatum"

    # 到期后事件链优先于普通池
    state["current_turn"] = pending[0]["due_turn"]
    chain_card = select_turn_event(state, VALID_PREDICTION, catalog)
    assert chain_card is not None
    assert chain_card["id"] == "evt_common_chain_ultimatum"
    assert chain_card["from_chain"] is True
    assert chain_card["_consumed_chain_event"] == "evt_common_chain_ultimatum"
    assert chain_card["bindings"]["target"] == pending[0]["bindings"]["target"]

    # 执行后消费该链，不再重复触发
    apply_event_option_effects(state, chain_card, chain_card["options"][0])
    assert state["pending_event_chains"] == []
    assert "evt_common_chain_ultimatum" in state["fired_events"]
    for extra_turn in range(1, 6):
        state["current_turn"] = chain_card["bindings"]["year"] if False else state["current_turn"] + 1
        later = select_turn_event(state, VALID_PREDICTION, catalog)
        assert later is None or later["id"] != "evt_common_chain_ultimatum"


# --------------------------------------------------------------------------- #
# (G) 酝酿局势 Top 3
# --------------------------------------------------------------------------- #


def test_brewing_situations_top_three(state, catalog):
    tea = compute_brewing_situations(state, VALID_PREDICTION, catalog, top_k=3)
    assert 1 <= len(tea) <= 3
    for item in tea:
        assert set(item) == {
            "id",
            "title",
            "category",
            "progress_pct",
            "trigger_hint",
            "mitigation_hint",
            "target_code",
            "target_name",
        }
        assert 60 <= item["progress_pct"] <= 100
        assert item["title"]
        assert item["trigger_hint"]
        assert item["mitigation_hint"]
    assert [item["progress_pct"] for item in tea] == sorted(
        (item["progress_pct"] for item in tea), reverse=True
    )


def test_brewing_excludes_fired_and_partial_events(state):
    catalog = load_era_event_catalog("era2_renaissance", state)
    fired_ids = {event["id"] for event in compute_brewing_situations(state, VALID_PREDICTION, catalog)}
    assert fired_ids
    state["fired_events"] = sorted(fired_ids)
    remaining = compute_brewing_situations(state, VALID_PREDICTION, catalog)
    assert not (fired_ids & {item["id"] for item in remaining})

    hopeless = make_state(reputation=0.0, stability=-3.0)
    assert compute_brewing_situations(hopeless, VALID_PREDICTION, catalog, top_k=3) == [] or all(
        item["progress_pct"] >= 60
        for item in compute_brewing_situations(hopeless, VALID_PREDICTION, catalog, top_k=3)
    )


# --------------------------------------------------------------------------- #
# (H) 后果执行器
# --------------------------------------------------------------------------- #


def test_apply_stability_reputation_manpower_and_province(state):
    event = {
        "id": "evt_effect_test",
        "category": "diplomacy",
        "bindings": {"target": "GEN", "target_name": "热那亚共和国"},
    }
    option = {
        "id": "harsh",
        "text": "严惩",
        "effects": {
            "stability": 10,
            "reputation": -80,
            "manpower": -9999,
            "relations": {"{target}": -10, "OTT": 4},
            "province": {"target": "capital", "development": 5, "unrest": -10, "production": 3},
        },
    }
    applied = apply_event_option_effects(state, event, option)
    assert state["stability"] == 3.0
    assert state["reputation"] == 0.0
    assert state["countries"]["VEN"]["manpower_pool"] == 0.0
    assert state["provinces"]["PV1"]["development"] == 47.0
    assert state["provinces"]["PV1"]["unrest"] == 10.0
    assert state["provinces"]["PV1"]["production"] == 33.0
    assert state["relations"]["VEN"]["GEN"] == -55.0
    assert state["relations"]["VEN"]["OTT"] == -26.0
    assert applied["stability"]["after"] == 3.0
    assert applied["relations"]["GEN"]["delta"] == -10.0
    assert applied["provinces"][0]["province_id"] == "PV1"
    assert "evt_effect_test" in state["fired_events"]


def test_apply_state_metrics_clamped_and_budget(state):
    event = {"id": "evt_metric_test", "category": "diplomacy"}
    option = {
        "id": "o",
        "text": "投资",
        "effects": {
            "state": {"economy": 100, "military": -100, "society": 3},
            "budget_bonus": 15,
            "diplomacy_points": -3,
        },
    }
    applied = apply_event_option_effects(state, event, option)
    assert state["metrics"]["economy"] == 100.0
    assert state["metrics"]["military"] == 0.0
    assert state["metrics"]["society"] == 58.0
    assert state["countries"]["VEN"]["metrics"]["economy"] == 100.0
    assert state["budget_limit"] == 115.0
    assert state["diplomacy_points"] == 5
    assert applied["budget"]["delta"] == 15.0


def test_apply_treaty_form_alliance_then_declare_war(state):
    event = {"id": "evt_treaty", "category": "diplomacy", "bindings": {"target": "GEN"}}
    alliance = {
        "id": "ally",
        "text": "结盟",
        "effects": {"treaty": {"action": "form_alliance", "target": "{target}"}},
    }
    summary = apply_event_option_effects(state, event, alliance)
    assert summary["treaties"][0]["action"] == "form_alliance"
    assert any(
        treaty["type"] == "alliance" and set(treaty["parties"]) == {"VEN", "GEN"}
        for treaty in state["treaties"]
    )
    neighbor = next(item for item in state["neighbors"] if item["code"] == "GEN")
    assert neighbor["status"] == "allied"
    assert state["relations"]["VEN"]["GEN"] == -30.0
    memory = state["diplomacy_memory"]
    assert memory[-1]["action"] == "alliance"
    assert memory[-1]["target_code"] == "GEN"

    war = {
        "id": "war",
        "text": "宣战",
        "effects": {"treaty": {"action": "declare_war", "target": "GEN"}},
    }
    apply_event_option_effects(state, event, war)
    assert "GEN" in state["active_wars"]
    assert state["active_wars"]["GEN"]["enemy_code"] == "GEN"
    assert not any(
        treaty["type"] == "alliance" and set(treaty["parties"]) == {"VEN", "GEN"}
        for treaty in state["treaties"]
    )
    assert state["relations"]["VEN"]["GEN"] == -100.0
    assert memory[-1]["action"] == "declare_war"


def test_apply_force_peace_ends_war(state):
    state["active_wars"] = {
        "OTT": {
            "enemy_code": "OTT",
            "enemy_name": "奥斯曼帝国",
            "warscore": 12.0,
            "turns_at_war": 3,
        }
    }
    event = {"id": "evt_peace", "category": "diplomacy", "bindings": {"enemy": "OTT"}}
    option = {
        "id": "peace",
        "text": "停战",
        "effects": {"treaty": {"action": "force_peace", "target": "{enemy}"}},
    }
    summary = apply_event_option_effects(state, event, option)
    assert "OTT" not in state["active_wars"]
    assert summary["treaties"][0]["removed_war"] is True
    assert any(
        treaty["type"] == "truce" and set(treaty["parties"]) == {"VEN", "OTT"}
        for treaty in state["treaties"]
    )


def test_apply_flags_and_chain_queue(state):
    event = {"id": "evt_flags", "category": "diplomacy"}
    option = {
        "id": "o",
        "text": "铺垫",
        "effects": {
            "set_flags": ["stage_one"],
            "clear_flags": ["stage_zero"],
            "queue_chain": {"event_id": "evt_common_chain_ultimatum", "due_in_turns": 3},
        },
    }
    state["event_flags"] = {"stage_zero"}
    applied = apply_event_option_effects(state, event, option)
    assert "stage_one" in state["event_flags"]
    assert "stage_zero" not in state["event_flags"]
    assert applied["flags_set"] == ["stage_one"]
    assert applied["flags_cleared"] == ["stage_zero"]
    assert state["pending_event_chains"][0]["due_turn"] == state["current_turn"] + 3


def test_apply_legacy_flags_effect_compat(state):
    event = {"id": "evt_legacy_flags", "category": "diplomacy"}
    applied = apply_event_option_effects(
        state, event, {"id": "o", "text": "旧格式", "effects": {"flags": ["legacy_flag"]}}
    )
    assert "legacy_flag" in state["flags"]
    assert applied["flags_set"] == ["legacy_flag"]


def test_apply_unknown_target_treaty_is_noop(state):
    before = len(state["treaties"])
    event = {"id": "evt_noop", "category": "diplomacy"}
    applied = apply_event_option_effects(
        state,
        event,
        {"id": "o", "text": "x", "effects": {"treaty": {"action": "trade_pact", "target": ""}}},
    )
    assert applied["treaties"] == []
    assert len(state["treaties"]) == before


# --------------------------------------------------------------------------- #
# (I) JSON schema / art_key 资产校验
# --------------------------------------------------------------------------- #


def test_events_common_schema(common_events):
    assert len(common_events) == 14
    for event in common_events:
        for key in REQUIRED_EVENT_KEYS:
            assert key in event, f"{event.get('id')} 缺少 {key}"
        assert isinstance(event["title"], str) and event["title"]
        assert isinstance(event["base_weight"], (int, float)) and event["base_weight"] > 0
        assert event["category"] in ee.EVENT_CATEGORIES
        assert len(event["options"]) >= 2
        for option in event["options"]:
            for key in REQUIRED_OPTION_KEYS:
                assert key in option, f"{event['id']} / {option.get('id')} 缺少 {key}"
            assert isinstance(option["effects"], dict)
            assert option["effects"], f"{event['id']} / {option['id']} effects 不能为空"


def test_events_common_covers_required_dimensions(common_events):
    by_id = {event["id"]: event for event in common_events}
    assert by_id["evt_common_border_buildup"]["conditions"]["target"]["any_major"] is True
    assert by_id["evt_common_alliance_celebrated"]["conditions"]["recent_diplomacy"] == ["alliance"]
    assert by_id["evt_common_trade_charter_review"]["conditions"]["reputation_lt"] == 38
    assert by_id["evt_common_neutral_mediation"]["conditions"]["active_wars_min"] == 1
    assert by_id["evt_common_golden_route"]["conditions"]["target"]["relation_gt"] == 35
    assert by_id["evt_common_golden_route"]["conditions"]["player_metrics"]["economy_gt"] == 55
    assert by_id["evt_common_golden_age_festival"]["conditions"]["stability_gt"] == 1.5
    unrest = by_id["evt_common_provincial_unrest"]["conditions"]
    assert {"stability_lt", "unrest_gt"} <= set(unrest["any_of"][0]) | set(unrest["any_of"][1])
    assert {
        by_id["evt_common_chain_caravan_clash"]["chain_id"],
        by_id["evt_common_chain_ultimatum"]["chain_id"],
    } == {"evt_common_border_caravan"}
    assert by_id["evt_common_chain_caravan_clash"]["chain_next"] == "evt_common_chain_ultimatum"

    # 第三方大国博弈至少 2 个，且斡旋选项受高声誉条件约束
    third = [
        event
        for event in common_events
        if isinstance(event["conditions"].get("third_party_pair"), dict)
    ]
    assert len(third) >= 2
    mediation = by_id["evt_common_great_power_mediation"]["options"][0]
    assert mediation["unlock_conditions"]["reputation_gt"] == 55
    assert mediation["is_diplomatic_unlock"] is True


def test_all_art_keys_are_local_manifest_assets(common_events):
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    known = {
        str(value).rsplit(".", 1)[0]
        for bucket in ("by_event", "by_option")
        for value in (manifest.get(bucket) or {}).values()
    }
    for event in common_events:
        art_key = event.get("art_key")
        assert art_key, f"{event['id']} 缺少 art_key"
        assert "/" not in art_key and "." not in art_key
        assert art_key in known or (ART_DIR / f"{art_key}.jpg").exists(), (
            f"{event['id']} 的 art_key {art_key} 不是本地事件美术资产"
        )


def test_json_file_is_valid_utf8_and_no_placeholders_leak(common_events):
    raw = COMMON_PATH.read_text(encoding="utf-8")
    assert "\\u" not in raw
    payload = json.loads(raw)
    assert payload["era_id"] == "common"
    for event in common_events:
        allowed = {
            "target",
            "target_name",
            "third_a",
            "third_b",
            "third_a_name",
            "third_b_name",
            "enemy",
            "enemy_name",
            "ally",
            "ally_name",
            "year",
            "turn",
            "player",
            "player_name",
            "stability",
            "reputation",
            "manpower",
            "regime_meter",
            "active_wars",
            "ally_count",
            "unrest",
            "ml_risk",
            "ml_bayes",
            "economy",
            "military",
            "society",
            "diplomacy",
        }
        text = json.dumps(event, ensure_ascii=False)
        for placeholder in ee.PLACEHOLDER_RE.findall(text):
            assert placeholder in allowed, f"{event['id']} 使用了未知占位符 {{{placeholder}}}"


def test_get_resource_path_resolves_common_json():
    path = get_resource_path("backend/era_configs/events_common.json")
    assert path.exists() and path.name == "events_common.json"
