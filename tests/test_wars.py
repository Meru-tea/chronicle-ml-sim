"""B3 战争泛化测试（契约 §5.1 / §5.2）。

全部围绕 ``backend.wars`` 的公开 API，使用纯 ``SimpleNamespace`` /
``dict`` 的鸭子类型 ``GameState`` 替身，不启动 FastAPI、不读 models/。
"""

from __future__ import annotations

import copy

import pytest

from backend import peace, wars
from backend.wars import (
    ACTIVE_WAR_FIELDS,
    WarRejected,
    active_wars_compat,
    ai_declare_war_candidates,
    end_war,
    join_war,
    mediate,
    run_ai_wars,
    serialize_wars,
    start_war,
    step_wars,
    sync_player_active_wars,
)

# --------------------------------------------------------------------------- #
# 测试夹具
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
        "p4": {
            "province_id": "p4",
            "display_name": "塔兰托",
            "owner_id": "THB",
            "controller_id": "THB",
            "core_ids": ["THB"],
            "development": 10.0,
            "manpower": 5.0,
            "adjacency": ["p2"],
            "occupation_progress": 0.0,
        },
    }


def _polities() -> dict[str, dict]:
    return {
        "ATCH": {
            "code": "ATCH",
            "display_name": "雅典",
            "kind": "state",
            "cinc": 0.12,
            "relation_to_player": 100.0,
        },
        "SPR": {
            "code": "SPR",
            "display_name": "斯巴达",
            "kind": "state",
            "cinc": 0.10,
            "relation_to_player": -20.0,
        },
        "THB": {
            "code": "THB",
            "display_name": "底比斯",
            "kind": "state",
            "cinc": 0.06,
            "relation_to_player": 5.0,
        },
        "KRT": {
            "code": "KRT",
            "display_name": "克里特诸邦",
            "kind": "state",
            "cinc": 0.04,
            "relation_to_player": 0.0,
        },
        "PRS": {
            "code": "PRS",
            "display_name": "波斯",
            "kind": "state",
            "cinc": 0.16,
            "relation_to_player": -40.0,
        },
        "ARG": {
            "code": "ARG",
            "display_name": "阿尔戈斯",
            "kind": "state",
            "cinc": 0.05,
            "relation_to_player": 0.0,
        },
        "ORG": {
            "code": "ORG",
            "display_name": "提洛同盟",
            "kind": "organization",
            "relation_to_player": 30.0,
        },
    }


def make_state(**overrides):
    state = {
        "config": {"player_country": "ATCH", "player_country_name": "雅典", "player_cinc": 0.12},
        "era_id": "era1",
        "current_turn": 3,
        "year": -429,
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
    return state


def _relation_row(state, a, b, value):
    state["relations"].setdefault(a, {})[b] = value
    state["relations"].setdefault(b, {})[a] = value


# --------------------------------------------------------------------------- #
# start_war：记录结构
# --------------------------------------------------------------------------- #


def test_start_war_builds_generalized_record():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])

    assert isinstance(war_id, str) and war_id
    war = state["wars"][war_id]
    for key in (
        "war_id",
        "name",
        "initiated_by",
        "attackers",
        "defenders",
        "start_turn",
        "start_year",
        "turn_count",
        "warscore",
        "frontline",
        "provinces_occupied",
        "stance",
        "mobilized",
        "war_exhaustion",
        "morale",
        "supply",
        "svm_win_rate",
        "contested_provinces",
        "peace_proposals",
        "status",
    ):
        assert key in war, f"War 记录缺少 §5.1 字段 {key}"
    assert war["attackers"] == ["ATCH"]
    assert war["defenders"] == ["SPR"]
    assert war["status"] == "active"
    assert war["turn_count"] == 0
    assert war["initiated_by"] == "player"
    assert war["provinces_occupied"] == {}
    # 每方独立取值（不是单方视角）
    assert set(war["warscore"]) == {"ATCH", "SPR"}
    assert set(war["frontline"]) == {"ATCH", "SPR"}
    # 省份级争议省来自邻接推算，且不含攻方自有省
    assert set(war["contested_provinces"]) == {"p2", "p3"}
    assert state["polities"]["SPR"]["status"] == "at_war"
    assert f"war_{war_id}" in state["flags"]


def test_start_war_rejection_paths_leave_state_untouched():
    base = make_state()
    truce_state = make_state()
    truce_state["polities"]["SPR"]["truce_until_turn"] = 9
    existing = make_state()
    start_war(existing, ["ATCH"], ["SPR"])

    cases = [
        (base, (["ATCH"], []), "empty_side"),
        (base, ([], ["SPR"]), "empty_side"),
        (base, (["ATCH"], ["ATCH"]), "overlapping_sides"),
        (base, (["ATCH"], ["ORG"]), "non_territorial"),
        (base, (["ORG"], ["SPR"]), "non_territorial"),
        (truce_state, (["ATCH"], ["SPR"]), "truce"),
        (existing, (["ATCH"], ["SPR"]), "duplicate_war"),
        (existing, (["SPR"], ["ATCH"]), "duplicate_war"),
    ]
    for state, (attackers, defenders), reason in cases:
        snapshot = copy.deepcopy(state)
        with pytest.raises(WarRejected) as excinfo:
            start_war(state, attackers, defenders)
        assert excinfo.value.reason == reason
        assert state == snapshot, f"拒绝路径 {reason} 不应修改 state"


def test_ai_war_limits_are_enforced():
    state = make_state()
    first = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    assert state["wars"][first]["initiated_by"] == "ai"

    # 同回合第二场 AI 宣战 → 每回合 1 场上限
    with pytest.raises(WarRejected) as excinfo:
        start_war(state, ["KRT"], ["PRS"], initiated_by="ai")
    assert excinfo.value.reason == "ai_declaration_limit"

    # 换回合后可再宣一场，第三场触发并发上限 2
    state["current_turn"] = 4
    start_war(state, ["KRT"], ["PRS"], initiated_by="ai")
    state["current_turn"] = 5
    with pytest.raises(WarRejected) as excinfo:
        start_war(state, ["THB"], ["ARG"], initiated_by="ai")
    assert excinfo.value.reason == "ai_war_limit"
    # 玩家宣战不受 AI 上限约束
    assert start_war(state, ["ATCH"], ["SPR"]) in state["wars"]


# --------------------------------------------------------------------------- #
# step_wars：玩家战争推进
# --------------------------------------------------------------------------- #


def test_player_war_step_progression_is_monotonic_and_uses_svm():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])

    previous_fl = state["wars"][war_id]["warscore"]["ATCH"]
    for turn in range(4):
        result = step_wars(state, {"war_win_rate": 0.93})
        assert result["wars"], "step_wars 必须返回逐步结果"
        entry = result["wars"][0]
        assert entry["method"] == "svm"
        war = state["wars"][war_id]
        assert war["turn_count"] == turn + 1
        assert war["warscore"]["ATCH"] > previous_fl
        assert war["warscore"]["SPR"] < war["warscore"]["ATCH"]
        assert war["frontline"]["SPR"] == -war["frontline"]["ATCH"]
        previous_fl = war["warscore"]["ATCH"]
        assert entry["report"] and "回合交锋" in entry["report"]


def test_player_war_without_prediction_falls_back_to_lanchester_prior():
    state = make_state()
    state["config"].pop("player_cinc", None)
    start_war(state, ["ATCH"], ["SPR"])
    result = step_wars(state)
    assert result["wars"][0]["method"] == "lanchester_prior"
    assert 0.0 < result["wars"][0]["attacker_win_rate"] < 1.0


def test_occupation_only_starts_past_thresholds():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]

    # 战分 20 未达 25 → 不占领
    war["warscore"] = {"ATCH": 20.0, "SPR": -18.0}
    war["frontline"] = {"ATCH": 18.0, "SPR": -18.0}
    step_wars(state, {"war_win_rate": 0.5})
    assert war["provinces_occupied"] == {}
    assert state["provinces"]["p2"]["controller_id"] == "SPR"

    # 夺取 1 个争议省：占领判定用的是**重算后**的战分
    # （`recalc_warscore` = 前线 + 补给边 + 士气边），因此夹具要给足余量：
    # 前线 45 → 重算后战分 ≈ 44，仍高于 OCCUPY_WARSCORE(25)。
    war["warscore"] = {"ATCH": 45.0, "SPR": -45.0}
    war["frontline"] = {"ATCH": 45.0, "SPR": -45.0}
    war["supply"] = {"ATCH": 92.0, "SPR": 80.0}
    result = step_wars(state, {"war_win_rate": 0.5})
    occupied = war["provinces_occupied"]
    assert len(occupied) == 1
    assert result["wars"][0]["newly_occupied"]
    pid, occupier = next(iter(occupied.items()))
    assert occupier == "ATCH"
    assert state["provinces"][pid]["controller_id"] == "ATCH"
    assert result["wars"][0]["newly_occupied"] == [pid]

    # 战线崩溃 → 全部占领归还
    war["warscore"] = {"ATCH": -60.0, "SPR": 55.0}
    war["frontline"] = {"ATCH": -50.0, "SPR": 50.0}
    result = step_wars(state, {"war_win_rate": 0.5})
    assert war["provinces_occupied"] == {}
    assert state["provinces"][pid]["controller_id"] == "SPR"
    assert pid in result["wars"][0]["released"]


def test_full_occupation_when_overwhelming():
    """压倒性优势（战分 ≥ 50、前线 ≥ 40、敌补给 ≤ 55）→ 守方全部争议省被占领。

    注意两条规则的**真实交互**：攻方前线 ≥ 25 会先触发「敌国总动员」，
    把守方补给回补 +22。守方补给必须低到动员后仍 ≤ 55：
    取 20（动员后 47），取 30（动员后 57）就会退回单省占领。
    """

    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]
    war["warscore"] = {"ATCH": 62.0, "SPR": -60.0}
    war["frontline"] = {"ATCH": 55.0, "SPR": -55.0}
    war["supply"] = {"ATCH": 92.0, "SPR": 20.0}
    step_wars(state, {"war_win_rate": 0.5})
    assert war["mobilized"]["SPR"] is True, "攻方前线 ≥ 25 应触发敌国总动员"
    assert set(war["provinces_occupied"]) == {"p2", "p3"}


def test_partial_occupation_when_defender_mobilizes():
    """敌国总动员把补给拉回 55 以上时，只占领 1 个争议省（对照用例）。"""

    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]
    war["warscore"] = {"ATCH": 62.0, "SPR": -60.0}
    war["frontline"] = {"ATCH": 55.0, "SPR": -55.0}
    war["supply"] = {"ATCH": 92.0, "SPR": 50.0}
    step_wars(state, {"war_win_rate": 0.5})
    assert war["mobilized"]["SPR"] is True
    assert len(war["provinces_occupied"]) == 1


def test_no_occupation_without_advantage():
    """未达占领阈值（战分 < 25 或前线 < 20）时不得占领任何省份。"""

    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]
    war["warscore"] = {"ATCH": 10.0, "SPR": -10.0}
    war["frontline"] = {"ATCH": 10.0, "SPR": -10.0}
    war["supply"] = {"ATCH": 92.0, "SPR": 80.0}
    step_wars(state, {"war_win_rate": 0.5})
    assert war["provinces_occupied"] == {}


def test_defender_mobilizes_when_supply_collapses():
    """守方补给 ≤ 48 且国力达标时必须触发总动员，并把 `mobilized` 持久化到战争记录。"""

    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]
    war["frontline"] = {"ATCH": 30.0, "SPR": -30.0}
    war["supply"] = {"ATCH": 90.0, "SPR": 40.0}
    step_wars(state, {"war_win_rate": 0.5})
    assert war["mobilized"]["SPR"] is True, "敌国总动员必须写回战争记录"
    assert war["supply"]["SPR"] > 40.0, "总动员应回补补给"


# --------------------------------------------------------------------------- #
# 兼容投影
# --------------------------------------------------------------------------- #


def test_active_wars_compat_matches_legacy_field_set():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    step_wars(state, {"war_win_rate": 0.6})
    compat = active_wars_compat(state)

    assert set(compat) == {"SPR"}
    entry = compat["SPR"]
    assert set(entry) == set(ACTIVE_WAR_FIELDS)
    assert entry["enemy_code"] == "SPR"
    assert entry["enemy_name"] == "斯巴达"
    assert entry["initiated_by"] == "player"
    assert entry["turns_at_war"] == 1
    assert entry["allies_called"] == []
    assert entry["strategic_depth"] == "standard"
    assert entry["contested_territories"] == ["p2", "p3"]
    assert isinstance(entry["peace_options"], list)
    assert {opt["id"] for opt in entry["peace_options"]} >= {
        "war_reparations",
        "force_disarmament",
        "release_subject",
        "puppet",
        "cede_colony",
        "humiliate_concede",
        "white_peace",
    }
    assert state["wars"][war_id]["status"] == "active"

    # 敌国视角：玩家作为守方时投影同样成立
    state2 = make_state()
    start_war(state2, ["SPR"], ["ATCH"], initiated_by="ai")
    compat2 = active_wars_compat(state2)
    assert set(compat2) == {"SPR"}
    assert compat2["SPR"]["initiated_by"] == "ai"


def test_active_wars_compat_field_set_matches_schemas_active_war():
    schemas = pytest.importorskip("backend.schemas")
    model = getattr(schemas, "ActiveWar", None)
    if model is None or not hasattr(model, "model_fields"):
        pytest.skip("schemas.ActiveWar 不可用")
    assert set(ACTIVE_WAR_FIELDS) == set(model.model_fields)


def test_sync_player_active_wars_writes_and_clears_entries():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    synced = sync_player_active_wars(state)
    assert set(synced) == {"SPR"}
    assert state["active_wars"]["SPR"]["enemy_code"] == "SPR"
    # 引擎写入的战术字段必须被保留
    state["active_wars"]["SPR"]["stance"] = "flank"
    sync_player_active_wars(state)
    assert state["active_wars"]["SPR"]["stance"] == "flank"

    end_war(state, war_id, "white_peace")
    sync_player_active_wars(state)
    assert state["active_wars"] == {}


# --------------------------------------------------------------------------- #
# join_war / mediate
# --------------------------------------------------------------------------- #


def test_join_war_relation_gate_and_diplomacy_cost():
    state = make_state()
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")

    snapshot = copy.deepcopy(state)
    denied = join_war(state, war_id, "attackers", "KRT")
    assert denied["ok"] is False and denied["reason"] == "relation_gate"
    assert state["diplomacy_points"] == 6
    assert state["wars"][war_id]["attackers"] == ["SPR"]
    assert state["polities"]["KRT"].get("truce_until_turn", 0) == 0
    assert state["wars"] == snapshot["wars"]

    _relation_row(state, "KRT", "SPR", 55.0)
    ok = join_war(state, war_id, "attackers", "KRT")
    assert ok["ok"] is True
    assert ok["cost"] == 2
    assert state["diplomacy_points"] == 4
    assert state["wars"][war_id]["attackers"] == ["SPR", "KRT"]
    assert state["polities"]["KRT"]["status"] == "at_war"

    # 已在战争中 → 拒绝
    again = join_war(state, war_id, "defenders", "KRT")
    assert again["ok"] is False and again["reason"] == "already_involved"

    # 外交点不足
    state["diplomacy_points"] = 1
    _relation_row(state, "ATCH", "THB", 60.0)
    poor = join_war(state, war_id, "defenders", "ATCH")
    assert poor["ok"] is False and poor["reason"] == "insufficient_diplomacy_points"
    assert state["diplomacy_points"] == 1


def test_join_war_accepts_alliance_treaty_below_relation_gate():
    state = make_state()
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    state["treaties"] = [{"type": "alliance", "parties": ["KRT", "SPR"]}]
    ok = join_war(state, war_id, "attackers", "KRT")
    assert ok["ok"] is True
    assert state["wars"][war_id]["attackers"] == ["SPR", "KRT"]


def test_mediate_failure_charges_cost_and_keeps_war():
    state = make_state()
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    before_rep = state["reputation"]
    failed = mediate(state, war_id, roll=0.99)
    assert failed["success"] is False and failed["war_continues"] is True
    assert state["diplomacy_points"] == 4
    assert state["reputation"] < before_rep
    assert state["wars"][war_id]["status"] == "active"


def test_mediate_success_sets_white_peace_truce_and_relations():
    state = make_state()
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    _relation_row(state, "SPR", "THB", -10.0)
    ok = mediate(state, war_id, roll=0.0)
    assert ok["success"] is True and ok["war_continues"] is False
    assert state["diplomacy_points"] == 4
    war = state["wars"][war_id]
    assert war["status"] == "ended"
    assert war["outcome"] == ["white_peace"]
    expected = state["current_turn"] + 4
    assert war["ended_turn"] + 4 == expected
    assert state["polities"]["SPR"]["truce_until_turn"] == expected
    assert state["polities"]["THB"]["truce_until_turn"] == expected
    assert state["polities"]["SPR"]["status"] == "truce"
    assert state["relations"]["SPR"]["THB"] == pytest.approx(0.0)


def test_mediate_requires_active_war_and_points():
    state = make_state()
    missing = mediate(state, "nope")
    assert missing["success"] is False and missing["reason"] == "no_active_war"
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    state["diplomacy_points"] = 1
    poor = mediate(state, war_id)
    assert poor["success"] is False and poor["reason"] == "insufficient_diplomacy_points"


# --------------------------------------------------------------------------- #
# end_war / 领土结算
# --------------------------------------------------------------------------- #


def test_end_war_with_explicit_transfer_writes_overrides_and_truce():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    result = end_war(
        state,
        war_id,
        {"winner": "ATCH", "terms": ["cede_territory"]},
        winner="ATCH",
        province_transfers=[{"province_id": "p2", "from": "SPR", "to": "ATCH"}],
    )
    assert result["status"] == "ended"
    assert result["province_transfers"] == [{"province_id": "p2", "from": "SPR", "to": "ATCH"}]
    province = state["provinces"]["p2"]
    assert province["owner_id"] == "ATCH"
    assert province["controller_id"] == "ATCH"
    assert "ATCH" in province["core_ids"]
    override = state["territory_overrides"]["SPR"]
    assert override["status"] == "ceded"
    assert "owner" not in override, "局部割省不得写国家级 owner"
    assert override["province_transfers"] == [
        {"province_id": "p2", "from": "SPR", "to": "ATCH"}
    ]
    # 未割让的其余斯巴达省份保持原归属与控制
    assert state["provinces"]["p3"]["owner_id"] == "SPR"
    assert state["provinces"]["p3"]["controller_id"] == "SPR"
    expected_truce = state["current_turn"] + result["truce_turns"]
    assert result["truce_until_turn"] == expected_truce
    assert state["polities"]["SPR"]["truce_until_turn"] == expected_truce
    assert state["polities"]["ATCH"]["status"] == "truce"
    assert state["wars"][war_id]["province_transfers"] == result["province_transfers"]


def test_end_war_white_peace_releases_occupation():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    war = state["wars"][war_id]
    war["warscore"] = {"ATCH": 60.0, "SPR": -55.0}
    war["frontline"] = {"ATCH": 40.0, "SPR": -40.0}
    war["supply"] = {"ATCH": 90.0, "SPR": 45.0}
    step_wars(state, {"war_win_rate": 0.5})
    assert war["provinces_occupied"], "前置条件：应先有占领省"

    result = end_war(state, war_id, "white_peace")
    assert war["status"] == "ended"
    assert result["released"]
    assert all(
        state["provinces"][pid]["controller_id"] == state["provinces"][pid]["owner_id"]
        for pid in state["provinces"]
        if pid in result["released"] or state["provinces"][pid]["owner_id"] == "SPR"
    )


def test_end_war_cede_territory_auto_picks_border_provinces():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    result = end_war(state, war_id, {"winner": "ATCH", "terms": ["cede_territory"]})
    assert 1 <= len(result["province_transfers"]) <= 2
    for item in result["province_transfers"]:
        assert item["from"] == "SPR" and item["to"] == "ATCH"
        assert state["provinces"][item["province_id"]]["owner_id"] == "ATCH"


def test_partial_cession_does_not_mark_remaining_loser_provinces_occupied():
    """局部割省：被割 2 省归胜方，失败国其余省份保持原主且不被占。"""
    provinces = {
        "p1": {
            "province_id": "p1", "owner_id": "RUS", "controller_id": "RUS",
            "core_ids": ["RUS"], "adjacency": ["p2"], "occupation_progress": 0.0,
        },
        "p2": {
            "province_id": "p2", "owner_id": "OTT", "controller_id": "OTT",
            "core_ids": ["OTT"], "adjacency": ["p1", "p3", "p4"], "occupation_progress": 0.0,
        },
        "p3": {
            "province_id": "p3", "owner_id": "OTT", "controller_id": "OTT",
            "core_ids": ["OTT"], "adjacency": ["p2", "p4"], "occupation_progress": 0.0,
        },
        "p4": {
            "province_id": "p4", "owner_id": "OTT", "controller_id": "OTT",
            "core_ids": ["OTT"], "adjacency": ["p2", "p3"], "occupation_progress": 0.0,
        },
    }
    polities = {
        "RUS": {"code": "RUS", "display_name": "俄罗斯帝国", "kind": "state", "cinc": 0.135},
        "OTT": {"code": "OTT", "display_name": "奥斯曼帝国", "kind": "state", "cinc": 0.10},
        "PLAY": {"code": "PLAY", "display_name": "观察者", "kind": "state", "cinc": 0.05},
    }
    state = make_state(
        config={"player_country": "PLAY", "player_country_name": "观察者", "player_cinc": 0.05},
        provinces=provinces,
        polities=polities,
    )
    war_id = start_war(state, ["RUS"], ["OTT"], initiated_by="ai")
    result = end_war(
        state, war_id,
        {"winner": "RUS", "terms": ["war_reparations", "cede_territory"]},
        winner="RUS",
    )
    ceded_ids = [item["province_id"] for item in result["province_transfers"]]
    assert len(ceded_ids) == 2
    for pid in ceded_ids:
        assert state["provinces"][pid]["owner_id"] == "RUS"
        assert state["provinces"][pid]["controller_id"] == "RUS"
    remaining = [pid for pid, p in state["provinces"].items() if p["owner_id"] == "OTT"]
    assert remaining == ["p4"]
    assert state["provinces"]["p4"]["controller_id"] == "OTT"
    override = state["territory_overrides"]["OTT"]
    assert override["status"] == "ceded"
    assert "owner" not in override
    assert [item["province_id"] for item in override["province_transfers"]] == ceded_ids


def test_full_annexation_writes_country_level_owner_override():
    """真正全吞（失败国无剩余省份）仍写国家级 owner + status=annexed。"""
    state = make_state()
    state["provinces"] = {
        "p1": {
            "province_id": "p1", "owner_id": "ATCH", "controller_id": "ATCH",
            "core_ids": ["ATCH"], "adjacency": ["p2"], "occupation_progress": 0.0,
        },
        "p2": {
            "province_id": "p2", "owner_id": "SPR", "controller_id": "SPR",
            "core_ids": ["SPR"], "adjacency": ["p1"], "occupation_progress": 0.0,
        },
    }
    war_id = start_war(state, ["ATCH"], ["SPR"])
    end_war(
        state, war_id,
        {"winner": "ATCH", "terms": ["cede_territory"]},
        winner="ATCH",
        province_transfers=[{"province_id": "p2", "from": "SPR", "to": "ATCH"}],
    )
    override = state["territory_overrides"]["SPR"]
    assert override["status"] == "annexed"
    assert override["owner"] == "ATCH"
    assert "province_transfers" not in override


# --------------------------------------------------------------------------- #
# AI 战争
# --------------------------------------------------------------------------- #


def test_ai_declare_war_candidates_filter_relations():
    state = make_state()
    _relation_row(state, "SPR", "THB", -60.0)
    _relation_row(state, "KRT", "PRS", -10.0)
    candidates = ai_declare_war_candidates(state)
    pairs = {(item["attacker"], item["defender"]) for item in candidates}
    assert ("SPR", "THB") in pairs
    assert ("KRT", "PRS") not in pairs
    assert all("ATCH" not in pair for pair in pairs)


def test_run_ai_wars_declares_and_auto_peace_with_reparations():
    state = make_state()
    _relation_row(state, "SPR", "THB", -70.0)
    first = run_ai_wars(state)
    assert len(first["declared"]) == 1
    assert len(first["settled"]) == 0
    war_id = first["declared"][0]
    assert state["wars"][war_id]["initiated_by"] == "ai"

    # 推高攻方战分 → 自动和谈：赔款 + 割 1–2 省 + 停战
    war = state["wars"][war_id]
    war["warscore"] = {"SPR": 48.0, "THB": -45.0}
    second = run_ai_wars(state)
    assert len(second["settled"]) == 1
    settled = second["settled"][0]
    assert settled["auto"] == "victory"
    assert settled["winner"] == "SPR"
    assert war["status"] == "ended"
    assert 1 <= len(settled["province_transfers"]) <= 2
    truce = state["polities"]["THB"]["truce_until_turn"]
    assert truce == state["current_turn"] + 4
    assert state["polities"]["SPR"]["truce_until_turn"] == truce


def test_run_ai_wars_white_peace_when_stalemate():
    state = make_state()
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    war = state["wars"][war_id]
    war["turn_count"] = 4
    war["warscore"] = {"SPR": 2.0, "THB": -1.0}
    result = run_ai_wars(state)
    assert result["settled"] and result["settled"][0]["auto"] == "white_peace"
    assert war["status"] == "ended"
    assert war["province_transfers"] == []


def test_run_ai_wars_white_peace_on_zero_frontline_when_warscore_drifts():
    """前线长期贴 0、战分被补给/士气边拉到 ±7 的僵持 AI 战争也应自动白和。"""
    state = make_state()
    war_id = start_war(state, ["SPR"], ["THB"], initiated_by="ai")
    war = state["wars"][war_id]
    war["turn_count"] = 5
    war["frontline"] = {"SPR": 0.0, "THB": -0.0}
    war["warscore"] = {"SPR": -7.2, "THB": -5.0}
    result = run_ai_wars(state)
    settled = [item for item in result["settled"] if item["war_id"] == war_id]
    assert settled and settled[0]["auto"] == "white_peace"
    assert war["status"] == "ended"
    assert war["province_transfers"] == []


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #


def test_serialize_wars_player_view():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    step_wars(state, {"war_win_rate": 0.7})
    payload = serialize_wars(state)
    assert len(payload) == 1
    entry = payload[0]
    assert entry["war_id"] == war_id
    assert entry["player_side"] == "attackers"
    assert entry["is_player_war"] is True
    assert entry["attacker_names"] == ["雅典"]
    assert entry["defender_names"] == ["斯巴达"]
    assert entry["turn_count"] == 1
    assert entry["occupied_count"] == 0
    assert entry["battle_report"]

    state2 = make_state()
    start_war(state2, ["SPR"], ["THB"], initiated_by="ai")
    assert serialize_wars(state2, player_only=True) == []
    assert len(serialize_wars(state2)) == 1


def test_war_record_exposes_peace_options_through_peace_module():
    state = make_state()
    war_id = start_war(state, ["ATCH"], ["SPR"])
    options = wars.peace_options(state, war_id)
    assert {opt["id"] for opt in options} >= set(peace.PEACE_TERMS)
    assert all("available" in opt and "reason" in opt for opt in options)
