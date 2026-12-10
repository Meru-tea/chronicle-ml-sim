"""E4 集成测试：94 事件库接入引擎 / 外交记忆 / 酝酿局势 / 选项后果端到端。

覆盖范围：
1. 四个时代事件库全部加载（每时代 20 专属 + 14 通用 = 34 候选，全库 94 个），
   且每个 ``art_key`` 都能在 ``frontend/assets/events`` 找到本地 ``.jpg``。
2. 连续推进 8–10 回合会触发多个由双方数值驱动的事件（带 ``trigger_reasons`` 与
   ``category``），同时 ``brewing_situations`` 保持非空且不超过 3 条。
3. 外交行动（宣战 / 结盟 / 商约）写入 ``diplomacy_memory`` 并实时改变酝酿局势；
   与热那亚结盟或关系 ≥ 25 时「热那亚舰队封锁」被化解；锁止态外交选项强选返回 400。
4. 事件选项的稳定度 / 声誉 / 人力 / 条约 / 事件链 ``queue_chain`` 效果端到端生效。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from backend import event_engine as ee
from backend import engine as engine_mod
from backend import schemas
from backend.countries import adjust_relation, get_relation
from backend.engine import SimulationEngine
from backend.event_engine import (
    compute_brewing_situations,
    evaluate_event_conditions,
    load_era_event_catalog,
    materialize_event,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ERA_CONFIG_DIR = PROJECT_ROOT / "backend" / "era_configs"
ART_DIR = PROJECT_ROOT / "frontend" / "assets" / "events"
ERA_IDS = ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")
LIBRARY_FILES = ("events_common.json",) + tuple(
    f"events_era{index}.json" for index in range(1, 5)
)
EXPECTED_LIBRARY_SIZE = 94
EXPECTED_ERA_CANDIDATES = 34
COMMON_EVENT_COUNT = 14
# 事件库允许的情感分类 + 剧本史实标记（前端按 label 着色）
KNOWN_CATEGORIES = set(ee.EVENT_CATEGORIES) | {"historical"}


# --------------------------------------------------------------------------- 辅助


def _library_payload(name: str) -> dict:
    return json.loads((ERA_CONFIG_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture()
def api_client():
    """HTTP 入口（严格模式）：选中锁止选项必须返回 400。"""
    from fastapi.testclient import TestClient

    from backend.main import app, engine as api_engine

    api_engine.state = None
    yield TestClient(app), api_engine
    api_engine.state = None


def _fresh_engine(era_id: str = "era2_renaissance") -> SimulationEngine:
    engine = SimulationEngine()
    engine.start_era(era_id)
    return engine


def _catalog(era_id: str) -> dict[str, dict]:
    return {str(event["id"]): event for event in load_era_event_catalog(era_id)}


def _inject(
    engine: SimulationEngine, event_id: str, bindings: dict[str, str]
) -> dict:
    """把事件库中的事件手工装配成当前活动事件（模拟自然触发）。"""
    state = engine.state
    event = copy.deepcopy(_catalog(state.era_id)[event_id])
    card = materialize_event(
        event,
        dict(bindings),
        state,
        state.last_prediction,
        reasons=["集成测试注入：条件已满足"],
    )
    card["engine_managed"] = True
    state.active_event = card
    return card


def _pick_option(engine: SimulationEngine) -> str | None:
    """选出当前活动事件中第一个未锁止的选项，模拟玩家点击。"""
    event = engine.state.active_event
    if not event or not event.get("options"):
        return None
    options = [item for item in event["options"] if item.get("unlocked") is not False]
    return str((options or event["options"])[0]["id"])


def _force_relation(engine: SimulationEngine, code: str, value: float) -> None:
    state = engine.state
    player = str(state.config["player_country"])
    adjust_relation(
        state.relations, player, code, float(value) - float(get_relation(state.relations, player, code))
    )
    for neighbor in state.neighbors:
        if str(neighbor.get("code")) == code:
            neighbor["relation"] = float(value)


# ----------------------------------------------------------------- 1. 事件库与美术资源


def test_library_has_94_unique_events() -> None:
    ids: list[str] = []
    for name in LIBRARY_FILES:
        payload = _library_payload(name)
        assert payload["events"], f"{name} 事件列表为空"
        ids.extend(str(event["id"]) for event in payload["events"])
    assert len(ids) == EXPECTED_LIBRARY_SIZE
    assert len(set(ids)) == EXPECTED_LIBRARY_SIZE, "事件库存在重复 ID"


def test_all_event_art_keys_have_local_jpg() -> None:
    missing: list[str] = []
    checked = 0
    for name in LIBRARY_FILES:
        for event in _library_payload(name)["events"]:
            for art_key in [event.get("art_key")] + [
                option.get("art_key") for option in event.get("options", [])
            ]:
                if not art_key:
                    continue
                checked += 1
                if not (ART_DIR / f"{art_key}.jpg").is_file():
                    missing.append(f"{event['id']}:{art_key}")
    assert checked > 0
    assert not missing, f"缺少事件插画：{missing}"


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_each_era_loads_34_candidates(era_id: str) -> None:
    catalog = load_era_event_catalog(era_id)
    assert len(catalog) == EXPECTED_ERA_CANDIDATES
    era_ids = {str(event["id"]) for event in catalog}
    common_ids = {
        str(event["id"]) for event in load_era_event_catalog(era_id)
        if str(event["id"]).startswith("evt_common_")
    }
    assert len(common_ids) == COMMON_EVENT_COUNT
    assert len(era_ids - common_ids) == EXPECTED_ERA_CANDIDATES - COMMON_EVENT_COUNT
    for event in catalog:
        assert event["title"]
        assert event["category"] in KNOWN_CATEGORIES
        assert event.get("options"), f"{event['id']} 缺少选项"
        assert (ART_DIR / f"{event['art_key']}.jpg").is_file()


def test_engine_dynamic_pool_excludes_scripted_historical_events() -> None:
    """年份脚本事件仍由旧版史实通道按年触发，因此不进入动态候选池。"""
    engine = _fresh_engine("era2_renaissance")
    scripted = {
        str(event["id"])
        for event in engine.state.config.get("historical_events", [])
        if event.get("id")
    }
    dynamic = {str(event["id"]) for event in engine_mod._dynamic_event_catalog(engine.state)}
    assert scripted and not (scripted & dynamic)
    assert len(dynamic) == EXPECTED_ERA_CANDIDATES - len(scripted)


# --------------------------------------------------- 2. 多回合数值驱动事件与酝酿局势


def test_ten_turns_trigger_value_driven_events_and_brewing() -> None:
    engine = _fresh_engine("era3_imperial")
    library_events: list[dict] = []
    body: dict | None = None
    for _ in range(10):
        body = engine.next_turn({}, _pick_option(engine))
        brewing = body["brewing_situations"]
        assert isinstance(brewing, list)
        assert len(brewing) <= 3
        card = body["triggered_event"]
        if card and card.get("engine_managed"):
            library_events.append(card)
        if body["is_game_over"]:
            break

    assert body is not None
    assert len(library_events) >= 3, f"事件库触发过少：{[c['id'] for c in library_events]}"
    for card in library_events:
        assert card["category"] in KNOWN_CATEGORIES
        assert isinstance(card["trigger_reasons"], list) and card["trigger_reasons"]
        assert card.get("art_key")
        assert isinstance(card.get("chain_step", 1), int)

    brewing = body["brewing_situations"]
    assert brewing, "八至十回合后酝酿局势不应为空"
    for item in brewing:
        assert 60 <= int(item["progress_pct"]) <= 100
        assert item["category"] in KNOWN_CATEGORIES
        assert item["trigger_hint"] and item["mitigation_hint"]
    assert len({item["id"] for item in brewing}) == len(brewing)


def test_brewing_payload_matches_engine_computation() -> None:
    engine = _fresh_engine("era2_renaissance")
    engine.next_turn({}, _pick_option(engine))
    payload = engine._v2_payload(engine.state)
    expected = compute_brewing_situations(
        engine.state,
        engine.state.last_prediction or engine_mod._neutral_prediction(),
        catalog=engine_mod._dynamic_event_catalog(engine.state),
        top_k=3,
    )
    assert payload["brewing_situations"] == expected


# ------------------------------------------------ 3. 外交记忆 / 封锁化解 / 锁止选项


def test_diplomacy_actions_write_memory_and_update_brewing_live() -> None:
    engine = _fresh_engine("era2_renaissance")
    state = engine.state
    player = str(state.config["player_country"])
    state.diplomacy_points = 60
    _force_relation(engine, "GEN", -45.0)

    condemnation = _catalog(state.era_id)["evt_common_war_condemnation"]
    assert evaluate_event_conditions(condemnation, state, state.last_prediction)["eligible"] is False

    # 结盟：写入外交记忆，并让酝酿局势立刻反映当前状态
    _force_relation(engine, "GEN", 60.0)
    alliance = engine.act_diplomacy("GEN", "alliance")
    assert alliance["success"] is True
    assert "brewing_situations" in alliance
    assert any(
        item["action"] == "alliance" and item["target_code"] == "GEN"
        for item in state.diplomacy_memory
    )

    # 商约
    _force_relation(engine, "HRE", 30.0)
    trade = engine.act_diplomacy("HRE", "trade_pact")
    assert trade["success"] is True

    # 宣战：外交记忆实时接入事件条件（谴责事件由不可触发变为可触发）
    war_before = engine._v2_payload(state)["brewing_situations"]
    war = engine.act_diplomacy("OTT", "declare_war")
    assert war["success"] is True
    recorded = {(item["action"], item["target_code"]) for item in state.diplomacy_memory}
    assert ("alliance", "GEN") in recorded
    assert ("trade_pact", "HRE") in recorded
    assert ("declare_war", "OTT") in recorded

    assert evaluate_event_conditions(condemnation, state, state.last_prediction)["eligible"] is True
    reasons = " ".join(
        evaluate_event_conditions(condemnation, state, state.last_prediction)["reasons"]
    )
    assert "宣战" in reasons

    # 返回体里的酝酿局势必须与当前状态一致（实时重算，不是缓存快照）
    assert war["brewing_situations"] == compute_brewing_situations(
        state,
        state.last_prediction or engine_mod._neutral_prediction(),
        catalog=engine_mod._dynamic_event_catalog(state),
        top_k=3,
    )
    assert war["brewing_situations"] != war_before or war_before == []

    # 外交记忆按 4 回合窗口裁剪
    legacy_entry = {"turn": -99, "year": state.year, "action": "declare_war", "target_code": "MIL"}
    state.diplomacy_memory.insert(0, dict(legacy_entry))
    engine._record_diplomacy_memory(state, "trade_pact", "MIL")
    assert all(item["turn"] != -99 for item in state.diplomacy_memory)


def test_genoa_blockade_mitigated_by_alliance_or_relation() -> None:
    event = copy.deepcopy(_catalog("era2_renaissance")["evt_genoa_blockade_1354"])
    engine = _fresh_engine("era2_renaissance")
    state = engine.state
    state.current_turn = 4
    state.year = 1354

    baseline = evaluate_event_conditions(event, state, state.last_prediction)
    assert baseline["eligible"] is True
    assert any("热那亚" in reason for reason in baseline["reasons"])

    # 路径 A：关系拉升至 25 以上即可化解
    _force_relation(engine, "GEN", 40.0)
    by_relation = evaluate_event_conditions(event, state, state.last_prediction)
    assert by_relation["eligible"] is False

    # 路径 B：正式结盟同样化解（即使关系值被压回敌对区）
    allied = _fresh_engine("era2_renaissance")
    allied.state.current_turn = 4
    allied.state.year = 1354
    allied.state.diplomacy_points = 60
    _force_relation(allied, "GEN", 60.0)
    assert allied.act_diplomacy("GEN", "alliance")["success"] is True
    _force_relation(allied, "GEN", -20.0)
    by_alliance = evaluate_event_conditions(event, allied.state, allied.state.last_prediction)
    assert by_alliance["eligible"] is False
    blockade_ids = {
        item["id"] for item in allied._v2_payload(allied.state)["brewing_situations"]
    }
    assert "evt_genoa_blockade_1354" not in blockade_ids


def test_locked_option_soft_falls_back_inside_engine() -> None:
    """引擎 / 脚本调用：锁止选项回退到可选项，并写明原因（不中断推演）。"""
    engine = _fresh_engine("era2_renaissance")
    state = engine.state
    state.current_turn = 4
    state.year = 1354
    state.metrics["military"] = 40.0
    card = _inject(engine, "evt_genoa_blockade_1354", {"target": "GEN", "target_name": "热那亚共和国"})
    locked = next(option for option in card["options"] if option["id"] == "genoa_counter_blockade")
    assert locked["unlocked"] is False
    assert locked["unlock_badge"].startswith("🔒")

    body = engine.next_turn({}, "genoa_counter_blockade")
    assert not (
        state.active_event and state.active_event.get("id") == "evt_genoa_blockade_1354"
    ), "回退后原事件应当已结算（新触发的事件可以接管）"
    assert any("尚未解锁" in line for line in body["turn_summary"])
    assert body["applied_event_effects"]["flags_set"] != ["genoa_counter_blockade"]

    # 军力达标后同一选项放开，正常执行
    state.metrics["military"] = 70.0
    unlocked_card = _inject(
        engine, "evt_genoa_blockade_1354", {"target": "GEN", "target_name": "热那亚共和国"}
    )
    option = next(o for o in unlocked_card["options"] if o["id"] == "genoa_counter_blockade")
    assert option["unlocked"] is True
    body = engine.next_turn({}, "genoa_counter_blockade")
    assert body["applied_event_effects"]["flags_set"] == ["genoa_counter_blockade"]


def test_locked_option_returns_400_over_api(api_client) -> None:
    """HTTP 入口（严格模式）：锁止选项强选返回 400 与中文解锁提示。"""
    client, api_engine = api_client
    api_engine.start_era("era2_renaissance")
    api_engine.state.current_turn = 4
    api_engine.state.year = 1354
    api_engine.state.metrics["military"] = 40.0
    _inject(api_engine, "evt_genoa_blockade_1354", {"target": "GEN", "target_name": "热那亚共和国"})

    response = client.post(
        "/api/turn/next",
        json={"sliders": {}, "selected_event_option_id": "genoa_counter_blockade"},
    )
    assert response.status_code == 400
    assert "解锁" in response.json()["detail"]
    assert api_engine.state.active_event is not None, "400 不应结算当前事件"


def test_diplomatic_unlock_badge_is_flagged(api_client) -> None:
    engine = _fresh_engine("era3_imperial")
    state = engine.state
    card = _inject(engine, "evt_sarajevo_1914", {"target": "AUT", "target_name": "奥匈帝国"})
    option = next(
        item for item in card["options"] if item["id"] == "sarajevo_berlin_peace_conference"
    )
    assert option["unlocked"] is False
    assert option["is_diplomatic_unlock"] is True
    assert "声誉" in option["unlock_badge"] or "reputation" in option["unlock_badge"]
    fallback_body = engine.next_turn({}, "sarajevo_berlin_peace_conference")
    assert any("尚未解锁" in line for line in fallback_body["turn_summary"])

    # HTTP 入口同一选项返回 400
    client, api_engine = api_client
    api_engine.start_era("era3_imperial")
    _inject(api_engine, "evt_sarajevo_1914", {"target": "AUT", "target_name": "奥匈帝国"})
    response = client.post(
        "/api/turn/next",
        json={"sliders": {}, "selected_event_option_id": "sarajevo_berlin_peace_conference"},
    )
    assert response.status_code == 400
    assert "解锁" in response.json()["detail"]

    # 满足声誉 / 外交 / 任一大国关系门槛后解锁，可正常执行
    player = str(state.config["player_country"])
    state.reputation = 80.0
    state.metrics["diplomacy"] = 70.0
    adjust_relation(
        state.relations, player, "RUS", 10.0 - float(get_relation(state.relations, player, "RUS"))
    )
    unlocked_card = _inject(
        engine, "evt_sarajevo_1914", {"target": "AUT", "target_name": "奥匈帝国"}
    )
    unlocked = next(
        item for item in unlocked_card["options"] if item["id"] == "sarajevo_berlin_peace_conference"
    )
    assert unlocked["unlocked"] is True
    assert unlocked["unlock_badge"].startswith("✦")
    body = engine.next_turn({}, "sarajevo_berlin_peace_conference")
    assert body["applied_event_effects"]["flags_set"] == [
        "berlin_peace_congress",
        "great_war_averted",
    ]


# ------------------------------------------------- 4. 选项效果：稳定度 / 声誉 / 人力 / 条约 / 事件链


def test_option_applies_stability_reputation_manpower_and_war() -> None:
    engine = _fresh_engine("era2_renaissance")
    state = engine.state
    player = str(state.config["player_country"])
    manpower_before = float(state.countries[player]["manpower_pool"])
    card = _inject(
        engine,
        "evt_common_chain_caravan_clash",
        {"target": "GEN", "target_name": "热那亚共和国"},
    )
    assert any(option["id"] == "caravan_clash_war" for option in card["options"])

    body = engine.next_turn({}, "caravan_clash_war")
    applied = body["applied_event_effects"]
    assert applied["stability"]["delta"] == pytest.approx(0.2)
    assert applied["reputation"]["delta"] == pytest.approx(-6.0)
    assert applied["manpower"]["delta"] == pytest.approx(-40.0)
    # 事件引擎把人力结算到 2 位小数；初始 manpower_pool 可能带更多小数位
    # （如 320.1485），因此比较按结算精度取整后的期望值。
    assert float(state.countries[player]["manpower_pool"]) == pytest.approx(
        round(manpower_before - 40.0, 2), abs=1e-6
    )
    assert applied["flags_set"] == ["caravan_war_declared"]
    assert state.event_flags and "caravan_war_declared" in state.event_flags
    assert applied["treaties"] and applied["treaties"][0]["action"] == "declare_war"
    assert any(war["enemy_code"] == "GEN" for war in body["active_wars"])
    assert get_relation(state.relations, player, "GEN") <= -90


def test_option_applies_treaty_and_queues_chain_event() -> None:
    engine = _fresh_engine("era2_renaissance")
    state = engine.state
    _inject(
        engine,
        "evt_common_chain_caravan_clash",
        {"target": "HRE", "target_name": "神圣罗马帝国"},
    )
    relation_before = get_relation(state.relations, str(state.config["player_country"]), "HRE")

    body = engine.next_turn({}, "caravan_clash_compensate")
    applied = body["applied_event_effects"]
    assert applied["treaties"] and applied["treaties"][0]["action"] == "trade_pact"
    assert any(
        treaty.get("type") == "trade" and "HRE" in [str(p) for p in treaty.get("parties", [])]
        for treaty in state.treaties
    )
    assert get_relation(state.relations, str(state.config["player_country"]), "HRE") > relation_before

    queues = applied["chains_queued"]
    assert queues and queues[0]["event_id"] == "evt_common_chain_ultimatum"
    assert queues[0]["due_turn"] > int(state.current_turn)
    assert any(
        chain["event_id"] == "evt_common_chain_ultimatum" for chain in state.pending_event_chains
    )

    fired_chain = None
    for _ in range(6):
        body = engine.next_turn({}, _pick_option(engine))
        card = body["triggered_event"]
        if card and card.get("id") == "evt_common_chain_ultimatum":
            fired_chain = card
            break
        if body["is_game_over"]:
            break
    assert fired_chain is not None, "queue_chain 到期后未接管回合"
    assert fired_chain.get("chain_id")
    assert fired_chain.get("chain_step", 1) >= 2
    assert body["triggered_event"]["id"] == "evt_common_chain_ultimatum"


# --------------------------------------------------------------- 5. 模式层字段契约


def test_event_payload_schema_exposes_e4_fields() -> None:
    engine = _fresh_engine("era2_renaissance")
    engine.next_turn({}, _pick_option(engine))
    body = engine.next_turn({}, _pick_option(engine))

    card = body["triggered_event"]
    if card is not None:
        model = schemas.ActiveEvent.model_validate(card)
        assert model.category in ee.EVENT_CATEGORIES
        assert isinstance(model.trigger_reasons, list)
        for option in model.options:
            assert isinstance(option.unlocked, bool)
            assert isinstance(option.is_diplomatic_unlock, bool)

    for name in (
        "TurnNextResponse",
        "TurnPreviewResponse",
        "RegimeActResponse",
        "EraStartResponse",
        "DiplomacyActResponse",
    ):
        assert "brewing_situations" in getattr(schemas, name).model_fields
        assert "brewing_situations" in body or name != "TurnNextResponse"
    assert isinstance(body["brewing_situations"], list)
