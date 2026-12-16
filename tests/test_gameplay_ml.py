"""四大 ML 玩法系统综合测试：
1. EU4 风格关系门槛 + 四源 ML 接受度拆解（relation / Logistic / RBF SVM / KMeans）；
2. 多回合动态战局 + 4 项战时指令 + 割地赔款和约与全面溃败；
3. AI 邻国自主外交/战争/小国吞并 + 动态地图 territory_overrides + world_dispatches；
4. 2 回合崩溃红线缓冲倒计时 + standard/hardcore 难度 + 全 4 时代挂机必败与策略可胜。
"""

from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from backend.engine import ERA_ORDER, SimulationEngine
from backend.main import app, engine as api_engine
from backend.paths import get_resource_path
from backend import polities as polity_registry

ERA_IDS = list(ERA_ORDER)

# 全程多回合对战 + 四时代挂机/策略胜负校验：属于分钟级端到端，默认排除在快测之外。
pytestmark = pytest.mark.slow

SMART_SLIDERS = {
    "era1_ancient": {"navy_defense": 40, "agriculture_infra": 70, "civic_admin": 65, "league_tribute": 55},
    "era2_renaissance": {"overseas_trade": 65, "public_health": 55, "guild_tax": 50, "fleet_academy": 40},
    "era3_imperial": {"mobilization": 40, "navy_budget": 30, "industry": 75, "rd_arms": 45, "tax": 60},
    "era4_modern": {"fiscal_stimulus": 65, "monetary_tightening": 40, "tech_rd": 60, "social_safety": 60, "capital_openness": 55},
}

SMART_EVENTS = {
    "evt_plague_429": "plague_negotiate_truce",
    "evt_sicily_415": "sicily_recon_only",
    "evt_aegospotami_405": "aegospotami_concentrate",
    "evt_black_death_1348": "plague_health_board",
    "evt_genoa_blockade_1354": "genoa_lagoon_defense",
    "evt_levant_1372": "levant_ottoman_treaty",
    "evt_bosnia_1908": "bosnia_international_conference",
    "evt_agadir_1911": "agadir_negotiate",
    "evt_sarajevo_1914": "sarajevo_restrain_austria",
    "evt_imf_1997": "imf_renegotiate",
    "evt_chaebol_1998": "chaebol_reform",
    "evt_dotcom_2000": "dotcom_tech_pivot",
}


# --------------------------------------------------------------------------- #
# v3 §5.1：`state.wars` 是战争记录的唯一真相源，`state.active_wars` 只是兼容投影
# （由 `wars.sync_player_active_wars` 重建）。测试若直接改 `active_wars`，
# 下一次同步就会被覆盖，因此必须写穿到 `state.wars`。
# --------------------------------------------------------------------------- #


def _player_war_record(state, enemy_code: str) -> dict:
    """返回玩家参与的、对 `enemy_code` 的战争记录（`state.wars` 中）。"""

    from backend import wars as wars_module

    player = str(state.config.get("player_country", ""))
    for war in (state.wars or {}).values():
        if not isinstance(war, dict):
            continue
        if wars_module.player_war_side(war, player) is None:
            continue
        side = wars_module.war_side_of(war, player)
        if side is None:
            continue
        if str(enemy_code) in {
            str(code) for code in wars_module.side_codes(war, wars_module.other_side(side))
        }:
            return war
    raise AssertionError(f"没有找到对 {enemy_code} 的战争记录")


def _mirror_field(record: dict, field: str, player: str, enemy: str, value: float) -> None:
    """把数值写进 `record[field]`，并给对侧写镜像值。

    `side_mean` / `_set_side` 都按**政体码**索引（不是阵营名），因此这里必须用
    玩家码与敌国码作键；早先用 `war_side_of` 的返回值（`attackers` /
    `defenders`）当键会写出无人读取的伪条目。
    参战盟友（如 AUT）同样属于该阵营，必须一并写入，否则 side_mean 会被旧值稀释。
    """

    table = record.get(field)
    if not isinstance(table, dict):
        table = {}
        record[field] = table
    for code in record.get("attackers") or []:
        table[str(code)] = float(value)
    for code in record.get("defenders") or []:
        table[str(code)] = -float(value)


def set_war_frontline(state, enemy_code: str, frontline: float, *, recalc: bool = True) -> None:
    """把前线值写进权威战争记录，并同步回兼容投影。"""

    from backend import wars as wars_module

    record = _player_war_record(state, enemy_code)
    player = str(state.config.get("player_country", ""))
    _mirror_field(record, "frontline", player, str(enemy_code), frontline)
    if recalc:
        wars_module.recalc_warscore(record)
    wars_module.sync_player_active_wars(state)


def set_war_warscore(state, enemy_code: str, warscore: float) -> None:
    """把战分写进权威战争记录（玩家视角），并同步回兼容投影。"""

    from backend import wars as wars_module

    record = _player_war_record(state, enemy_code)
    player = str(state.config.get("player_country", ""))
    _mirror_field(record, "warscore", player, str(enemy_code), warscore)
    wars_module.sync_player_active_wars(state)


@pytest.fixture(autouse=True)
def reset_api_engine():
    api_engine.state = None
    yield
    api_engine.state = None


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _pick_smart_event_option(event: dict) -> str:
    if event["id"] in SMART_EVENTS:
        return SMART_EVENTS[event["id"]]
    best_id, best_score = event["options"][0]["id"], -999.0
    for opt in event.get("options") or []:
        st = (opt.get("effects") or {}).get("state") or {}
        rels = (opt.get("effects") or {}).get("relations") or {}
        score = sum(float(v) for v in st.values()) + 0.1 * sum(float(v) for v in rels.values())
        if score > best_score:
            best_score = score
            best_id = str(opt["id"])
    return best_id


def test_models_guide_reports_has_active_game(client: TestClient):
    before = client.get("/api/models/guide")
    assert before.status_code == 200
    assert before.json()["has_active_game"] is False

    client.post("/api/era/start", json={"era_id": "era3_imperial"})
    after = client.get("/api/models/guide")
    assert after.status_code == 200
    assert after.json()["has_active_game"] is True


# ---------------------------------------------------------------------------
# 1. EU4 关系门槛 + ML 接受度拆解 + 拒绝不扣外交点
# ---------------------------------------------------------------------------
def test_eu4_diplomacy_gates_and_ml_acceptance_breakdown(client: TestClient):
    start = client.post(
        "/api/era/start", json={"era_id": "era3_imperial", "difficulty": "standard"}
    ).json()
    assert start["difficulty"] == "standard"
    avail = start["diplomacy_availability"]
    # v3 §3.3 全民外交：**每个领土政体**都有 action_availability（era3 = 128 个），
    # 不再只是 4 个核心邻国。非领土组织（IMF / EUU）不可宣战但可谈判。
    territorial = {
        code
        for code, polity in api_engine.state.polities.items()
        if polity_registry.is_territorial(polity)
    }
    assert set(avail) == territorial
    assert {"GBR", "FRA", "RUS", "AUT"} <= set(avail)
    assert len(avail) > 4, "全民外交：外交可用性必须覆盖全部领土政体"
    for code, actions in avail.items():
        assert {"declare_war", "alliance", "trade_pact", "improve_relations"} <= set(actions)

    # GBR 初始关系 -30：alliance(>=35) / trade_pact(>=0) / non_aggression_pact(>=-25) 全被硬门槛锁定
    for act in ("alliance", "trade_pact", "non_aggression_pact"):
        entry = avail["GBR"][act]
        assert entry["allowed"] is False
        assert entry["gate_reason"]
        assert isinstance(entry["acceptance_score"], int)
        assert {f["source"] for f in entry["breakdown"]} == {
            "relation",
            "Logistic",
            "RBF SVM",
            "KMeans",
        }
        assert sum(f["delta"] for f in entry["breakdown"]) == entry["acceptance_score"]

    # 每个 neighbor 对象也同步暴露 action_availability
    gbr_neighbor = next(n for n in start["neighbors"] if n["code"] == "GBR")
    assert gbr_neighbor["action_availability"]["alliance"]["allowed"] is False

    # 对 GBR 强行结盟：返回 HTTP 200, success=False, 外交点保持 3 不扣！
    rejected = client.post(
        "/api/diplomacy/act", json={"target_country": "GBR", "action": "alliance"}
    )
    assert rejected.status_code == 200
    rej_body = rejected.json()
    assert rej_body["success"] is False
    assert rej_body["remaining_points"] == 3
    assert "未扣除外交点" in rej_body["message"]

    # 遣使修好（无关系门槛）成功并扣 1 点，关系 +14
    imp = client.post(
        "/api/diplomacy/act", json={"target_country": "GBR", "action": "improve_relations"}
    )
    assert imp.status_code == 200
    imp_body = imp.json()
    assert imp_body["success"] is True
    assert imp_body["remaining_points"] == 2
    assert imp_body["updated_relation"] == pytest.approx(-16.0, abs=0.01)

    # AUT 开局已与玩家结盟（DEU—AUT 同盟条约）：`alliance` 硬门槛锁定为「已缔结同盟」，
    # 重复结盟必须被拒且不扣点（v3 §3.3 门槛语义）。
    assert imp_body["diplomacy_availability"]["AUT"]["alliance"]["allowed"] is False
    assert imp_body["diplomacy_availability"]["AUT"]["alliance"]["gate_reason"] == "已缔结同盟"
    dup = client.post(
        "/api/diplomacy/act", json={"target_country": "AUT", "action": "alliance"}
    ).json()
    assert dup["success"] is False
    assert dup["remaining_points"] == imp_body["remaining_points"]

    # OTT 初始关系 +20（商约）：先遣使修好两次过 +35 硬门槛，ML 接受度转正后结盟成功
    api_engine.state.diplomacy_points = 6
    for _ in range(2):
        assert client.post(
            "/api/diplomacy/act", json={"target_country": "OTT", "action": "improve_relations"}
        ).json()["success"] is True
    ott = client.get("/api/polities/OTT")
    assert ott.status_code == 200
    ally = client.post(
        "/api/diplomacy/act", json={"target_country": "OTT", "action": "alliance"}
    )
    assert ally.status_code == 200
    ally_body = ally.json()
    assert ally_body["success"] is True
    # 6 点 − 遣使 2×1 − 结盟 2 = 2
    assert ally_body["remaining_points"] == 2
    assert ally_body["map_states"]["OTT"]["status"] == "allied"
    assert any(d["kind"] == "alliance" for d in ally_body["world_dispatches"])


# ---------------------------------------------------------------------------
# 2. 多回合动态战局 + 4 项战时指令 + 割地和约 + 溃败终局
# ---------------------------------------------------------------------------
def test_multiturn_war_stances_peace_treaty_and_territory_transfer(client: TestClient):
    # 使用 era2 对弱邻 PAP/GEN 或 era3 对 FRA 验证多回合战争完整闭环
    client.post("/api/era/start", json={"era_id": "era3_imperial", "difficulty": "standard"})

    # 1) 宣战不立即终局
    war = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "declare_war"}
    ).json()
    assert war["success"] is True
    assert war["is_game_over"] is False
    assert war["victory_status"] == "ongoing"
    assert war["map_states"]["FRA"]["status"] == "at_war"
    assert len(war["active_wars"]) == 1
    assert war["active_wars"][0]["enemy_code"] == "FRA"
    assert war["active_wars"][0]["contested_territories"]

    # 2) 首回合低战分尝试立即和谈被拒，不扣外交点
    early_peace = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "sue_peace"}
    ).json()
    assert early_peace["success"] is False
    assert early_peace["remaining_points"] == war["remaining_points"]

    # 3) 执行战时指令（每回合限 1 次前线战术指令）：全面总攻 / 破交封锁 / 纵深防御
    for idx, stance_action in enumerate(("war_offensive", "war_blockade", "war_defensive")):
        if idx > 0 or api_engine.state.diplomacy_points < 1:
            t_res = client.post(
                "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
            ).json()
            assert t_res["is_game_over"] is False
        st_res = client.post(
            "/api/diplomacy/act", json={"target_country": "FRA", "action": stance_action}
        ).json()
        assert st_res["success"] is True
        expected_stance = stance_action.replace("war_", "")
        assert st_res["active_wars"][0]["stance"] == expected_stance
        assert st_res["active_wars"][0]["tactic_ordered_this_turn"] is True

    # 继续进攻（配合战时动员，每回合 1 次前线总攻）推高战分至 >= 55 并验证地图占领标记
    if api_engine.state.diplomacy_points >= 1 and not api_engine.state.active_wars["FRA"].get("mobilized"):
        client.post("/api/diplomacy/act", json={"target_country": "FRA", "action": "war_mobilize"})
    for _ in range(7):
        if api_engine.state.active_wars["FRA"]["warscore"] >= 55.0:
            break
        t_adv = client.post("/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}).json()
        if t_adv["is_game_over"] or "FRA" not in api_engine.state.active_wars:
            break
        # 拉满社会/外交/经济：多线 AI 施压（最后通牒 -2 社会、禁运 -1.5 经济）叠加 GMM
        # 异常惩罚（社会 -8）会让指标在推高战分前就跌破存续红线（era3 society 下限 20），
        # 与本用例要验证的「战争闭环」无关。
        for metric in ("society", "diplomacy", "economy"):
            api_engine.state.metrics[metric] = 80.0
        client.post(
            "/api/diplomacy/act", json={"target_country": "FRA", "action": "war_offensive"}
        )
    assert api_engine.state.active_wars["FRA"]["warscore"] >= 55.0
    contested_code = api_engine.state.active_wars["FRA"]["contested_territories"][0]
    assert api_engine.state.map_states[contested_code]["occupied_by"] == "DEU"

    # 4) 和谈会议（v3 §5.3 单轮积分预算）：自选割让省份 + 战争赔款条款。
    #    不带 `peace_provinces` 时默认白色和平，不割地、不赔款。
    api_engine.state.diplomacy_points = max(1, api_engine.state.diplomacy_points)
    war_id = api_engine._player_war_id_for(api_engine.state, "FRA")
    assert war_id is not None
    record = api_engine.state.wars[war_id]
    ceded_pid = str(record["contested_provinces"][0])
    assert ceded_pid in record["provinces_occupied"], "战分 ≥55 应已占领首个争议省"
    econ_before = api_engine.state.metrics["economy"]
    peace = client.post(
        "/api/diplomacy/act",
        json={
            "target_country": "FRA",
            "action": "sue_peace",
            "peace_terms": ["war_reparations"],
            "peace_provinces": [ceded_pid],
        },
    ).json()
    assert peace["success"] is True
    assert peace["is_game_over"] is False
    # 只验证 FRA 战局已关闭；AI 可能在推高战分的 7 个回合里对玩家另开战场
    # （例如英国），这不属于本用例要验证的 FRA 和谈闭环。
    assert not any(w["enemy_code"] == "FRA" for w in peace["active_wars"])
    assert peace["map_states"]["FRA"]["status"] == "truce"
    assert peace["state_metrics"]["economy"] > econ_before
    # 省份永久划归 DEU（省级割让，非整国吞并）：不写国家级 owner
    assert peace["territory_overrides"]["FRA"]["status"] == "ceded"
    assert "owner" not in peace["territory_overrides"]["FRA"]
    assert peace["territory_overrides"]["FRA"]["province_transfers"] == [
        {"province_id": ceded_pid, "from": "FRA", "to": "DEU"}
    ]
    # 剩余法国省份不得被前端 LUT 错判为 DEU / 占领
    assert all(
        p["controller_id"] == p["owner_id"]
        for pid, p in api_engine.state.provinces.items()
        if pid != ceded_pid
    )
    assert api_engine.state.provinces[ceded_pid]["owner_id"] == "DEU"
    assert "DEU" in api_engine.state.provinces[ceded_pid]["core_ids"]
    # 省份级变更经 `province_overrides` 下发，WebGL 地图据此重绘国界
    assert peace["province_overrides"][ceded_pid]["owner_id"] == "DEU"
    # 战争结束后占领标记必须全部释放（领土级 + 省级）
    assert api_engine.state.occupied_territories == {}
    assert api_engine.state.provinces[ceded_pid]["controller_id"] == "DEU"
    assert all(
        p["controller_id"] == p["owner_id"]
        for pid, p in api_engine.state.provinces.items()
        if pid != ceded_pid
    )


def test_total_rout_triggers_war_defeat(client: TestClient):
    client.post("/api/era/start", json={"era_id": "era1_ancient", "difficulty": "hardcore"})
    client.post("/api/diplomacy/act", json={"target_country": "SPA", "action": "declare_war"})
    api_engine.state.metrics["military"] = 12.0
    # v3 §5.1：战分由 `wars.recalc_warscore` 从「前线 + 补给边 + 士气边」重算并
    # clamp 到 [-100, 100]，因此单回合从 -96 不会直接跳到 -100（旧引擎靠覆盖式
    # 写入才做得到）。这里连续把战分压到极限，验证「战分 ≤ -100 → 全面溃败」
    # 这条红线在记录式战争下依然成立。
    res = None
    for _ in range(4):
        set_war_warscore(api_engine.state, "SPA", -100.0)
        res = client.post(
            "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
        ).json()
        if res["is_game_over"]:
            break
    assert res["is_game_over"] is True
    assert res["victory_status"] == "defeat"
    assert res["end_report"] is not None


# ---------------------------------------------------------------------------
# 3. AI 邻国自主行动 + 真实 GeoJSON 小国吞并 + 世界外交速报
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_expandable_territories_exist_in_real_geojson(era_id: str):
    eng = SimulationEngine()
    cfg = eng.load_era_config(era_id)
    geo_path = get_resource_path(cfg["era_meta"]["map_geojson_url"].lstrip("/"))
    geo = json.loads(geo_path.read_text(encoding="utf-8"))
    geo_codes = {f["properties"]["code"] for f in geo["features"]}
    expand = cfg.get("expandable_territories") or {}
    expected_actors = {cfg["player_country"], *(n["code"] for n in cfg["neighbors"])}
    assert set(expand) == expected_actors
    for actor, codes in expand.items():
        assert len(codes) >= 2, f"{era_id}/{actor} 缺少可扩张小国"
        for code in codes:
            assert code in geo_codes, f"{era_id}/{actor} 的 {code} 不存在于 {geo_path.name}"


def test_ai_autonomous_moves_minor_lifecycle_and_world_dispatches(client: TestClient):
    """验证取消“隔回合瞬移秒吞”：背景小国具有独立抵抗意志，须经历施压→保卫战等渐进演化。"""
    start = client.post("/api/era/start", json={"era_id": "era3_imperial"}).json()
    assert start["world_dispatches"] == []
    assert start["territory_overrides"] == {}
    assert len(start["minor_states"]) >= 6

    all_dispatches: list[dict] = []
    saw_pressure_or_defense = False
    last_body = start
    for step in range(5):
        last_body = client.post(
            "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
        ).json()
        all_dispatches.extend(last_body["world_dispatches"])
        if step == 0:
            # 刚推进 1 回合绝不能瞬间秒吞小国
            assert last_body["territory_overrides"] == {}
        for m in last_body["minor_states"].values():
            if m["stance"] in {"pressured", "defending", "vassal"}:
                saw_pressure_or_defense = True
        if last_body["is_game_over"]:
            break

    assert len(all_dispatches) >= 2, "AI 邻国应在数回合内发出外交速报"
    assert saw_pressure_or_defense, "背景小国应逐步进入施压/保卫战/附庸等多阶段演化"
    for d in all_dispatches:
        assert {"id", "turn", "year", "actor_code", "actor_name", "kind", "title", "detail", "model_driver"} <= set(d)


def test_minor_polity_five_actions_and_vassalage_ml_gate(client: TestClient):
    """验证玩家可对背景小国执行担保独立、拉拢建交、军援抵抗、贸易特许与朝贡附庸。"""
    start = client.post("/api/era/start", json={"era_id": "era3_imperial"}).json()
    minor_code = "BELGIU"
    assert minor_code in start["minor_states"]
    # v3 §3.2：同时在 `polities` 注册表里的政体走**政体分支**，`is_actor=True`
    # （旧实现被小国分支覆盖成 `is_actor: false`，地图点不到、拿不到外交入口）。
    # `is_minor` 由 `MapState` schema 默认填 `False`，政体分支不显式写该键。
    assert minor_code in api_engine.state.polities
    map_state = start["map_states"][minor_code]
    assert map_state["is_actor"] is True
    assert map_state.get("is_minor") is False

    # 1) 担保独立
    r1 = client.post(
        "/api/diplomacy/act",
        json={"target_country": minor_code, "action": "guarantee_independence"},
    ).json()
    assert r1["success"] is True
    assert r1["minor_states"][minor_code]["guaranteed_by_player"] is True

    # 2) 拉拢建交提升倾向 -> 3) 贸易特许
    r2 = client.post(
        "/api/diplomacy/act",
        json={"target_country": minor_code, "action": "court_minor"},
    ).json()
    assert r2["success"] is True
    assert r2["minor_states"][minor_code]["inclination"] > start["minor_states"][minor_code]["inclination"]

    r3 = client.post(
        "/api/diplomacy/act",
        json={"target_country": minor_code, "action": "minor_trade"},
    ).json()
    assert r3["success"] is True
    assert r3["minor_states"][minor_code]["trade_charter"] is True

    # 4) 军援抵抗 & 5) 要求朝贡纳入势力范围
    api_engine.state.diplomacy_points = 5
    api_engine.state.minor_states[minor_code]["stance"] = "defending"
    api_engine.state.minor_states[minor_code]["aggressor_code"] = "FRA"
    api_engine.state.minor_states[minor_code]["aggressor_name"] = "法兰西第三共和国"
    r4 = client.post(
        "/api/diplomacy/act",
        json={"target_country": minor_code, "action": "aid_resistance"},
    ).json()
    assert r4["success"] is True
    assert r4["minor_states"][minor_code]["defense_progress"] > 0

    api_engine.state.minor_states[minor_code]["inclination"] = 85.0
    api_engine.state.minor_states[minor_code]["resistance_will"] = 45.0
    r5 = client.post(
        "/api/diplomacy/act",
        json={"target_country": minor_code, "action": "demand_vassalage"},
    ).json()
    assert r5["success"] is True
    assert r5["minor_states"][minor_code]["stance"] == "vassal"
    assert r5["minor_states"][minor_code]["sphere_owner"] == "DEU"


def test_three_axis_warfare_seven_actions_and_eu4_peace_clauses(client: TestClient):
    """验证三维战局（前线/敌补给/我士气）、7 项战时行动与 EU4 战分勾选和约条款。"""
    client.post("/api/era/start", json={"era_id": "era3_imperial"})
    # 把奥匈设为同盟国，以便测试「号召盟友参战」
    for n in api_engine.state.neighbors:
        if n["code"] == "AUT":
            n["status"] = "allied"
            n["relation"] = 70.0
    api_engine.state.diplomacy_points = 10

    decl = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "declare_war"}
    ).json()
    war = decl["active_wars"][0]
    assert {"frontline", "enemy_supply", "player_morale", "peace_options"} <= set(war)

    # 依次验证侧翼穿插、敌后游击、号召盟友参战、战时总动员
    for act in ("war_flank", "war_guerrilla", "war_call_ally", "war_mobilize"):
        res = client.post(
            "/api/diplomacy/act", json={"target_country": "FRA", "action": act}
        ).json()
        assert res["success"] is True, f"{act} 应执行成功：{res['message']}"

    war_after = res["active_wars"][0]
    assert war_after["guerrilla_active"] is True
    assert war_after["mobilized"] is True
    assert "AUT" in war_after["allies_called"]
    assert war_after["enemy_supply"] < 80.0

    # 用 EU4 勾选条款签约：战争赔款 (20) + 强迫裁军 (30) = 50 <= 当前战分
    set_war_frontline(api_engine.state, "FRA", 60.0)
    peace = client.post(
        "/api/diplomacy/act",
        json={
            "target_country": "FRA",
            "action": "sue_peace",
            "peace_terms": ["war_reparations", "force_disarmament"],
        },
    ).json()
    assert peace["success"] is True
    assert peace["active_wars"] == []
    assert "战争赔款" in peace["message"] and "强迫裁军" in peace["message"]


def test_monotonic_war_win_rate_and_korea_cannot_solo_beat_china(client: TestClient):
    """验证 RBF SVM 战局胜率严格物理单调，且 1997 韩国单挑中国绝不可能首回合占上风或占领中国全境。"""
    eng = SimulationEngine()
    dummy_war = {
        "warscore": 0.0,
        "frontline": 0.0,
        "enemy_supply": 80.0,
        "player_morale": 80.0,
        "allies_called": [],
        "enemy_mobilized": False,
    }

    # 1) 全时代胜率单调性校验
    eng.start_era("era4_modern")
    n_by_code = {n["code"]: n for n in eng.state.neighbors}
    kor_vs_chn = eng._war_outcome_for(eng.state, n_by_code["CHN"], dummy_war)["attacker_win_rate"]
    kor_vs_usa = eng._war_outcome_for(eng.state, n_by_code["USA"], dummy_war)["attacker_win_rate"]
    assert kor_vs_chn < 0.30, f"1997 韩国单挑中国胜率过高：{kor_vs_chn}"
    assert kor_vs_usa < 0.20, f"1997 韩国单挑美国胜率过高：{kor_vs_usa}"

    eng.start_era("era1_ancient")
    n_era1 = {n["code"]: n for n in eng.state.neighbors}
    ath_vs_per = eng._war_outcome_for(eng.state, n_era1["PER"], dummy_war)["attacker_win_rate"]
    ath_vs_cor = eng._war_outcome_for(eng.state, n_era1["COR"], dummy_war)["attacker_win_rate"]
    assert ath_vs_per < 0.35, f"雅典单挑波斯胜率过高：{ath_vs_per}"
    assert ath_vs_cor > 0.70, f"雅典对科林斯胜率过低：{ath_vs_cor}"

    eng.start_era("era3_imperial")
    n_era3 = {n["code"]: n for n in eng.state.neighbors}
    deu_vs_fra = eng._war_outcome_for(eng.state, n_era3["FRA"], dummy_war)["attacker_win_rate"]
    assert deu_vs_fra > 0.60, f"德意志对法国胜率过低：{deu_vs_fra}"

    # 2) 复现韩国剧本开局直宣中国并强攻：应立即遭反推，3 回合内绝不可占上风或占领中国本土
    client.post("/api/era/start", json={"era_id": "era4_modern", "difficulty": "standard"})
    api_engine.state.diplomacy_points = 8
    decl = client.post(
        "/api/diplomacy/act", json={"target_country": "CHN", "action": "declare_war"}
    ).json()
    assert decl["success"] is True
    w0 = decl["active_wars"][0]
    assert w0["strategic_depth"] == "superpower"
    assert w0["svm_win_rate"] < 0.30

    off = client.post(
        "/api/diplomacy/act", json={"target_country": "CHN", "action": "war_offensive"}
    ).json()
    assert off["success"] is True
    assert off["active_wars"][0]["frontline"] < 0.0
    assert off["active_wars"][0]["warscore"] < 0.0

    for _ in range(3):
        t_res = client.post(
            "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
        ).json()
        assert "CHN" not in api_engine.state.occupied_territories
        if "CHN" in api_engine.state.active_wars:
            assert api_engine.state.active_wars["CHN"]["warscore"] < 0.0
        if t_res["is_game_over"]:
            assert t_res["victory_status"] == "defeat"
            break
        if api_engine.state.diplomacy_points >= 1:
            client.post(
                "/api/diplomacy/act", json={"target_country": "CHN", "action": "war_offensive"}
            )


def test_tactical_order_once_per_turn_and_enemy_ai_counterplay(client: TestClient):
    """验证每回合限 1 次前线战术指令、推进回合重置、敌军 AI 姿态与战报、以及大国受威胁总动员。"""
    client.post("/api/era/start", json={"era_id": "era3_imperial", "difficulty": "standard"})
    api_engine.state.diplomacy_points = 8
    client.post("/api/diplomacy/act", json={"target_country": "FRA", "action": "declare_war"})

    # 同回合第 1 次战术指令成功
    first = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "war_offensive"}
    ).json()
    assert first["success"] is True
    assert first["active_wars"][0]["tactic_ordered_this_turn"] is True
    pts_after_first = first["remaining_points"]

    # 同回合第 2 次战术指令被拦截且不扣外交点
    second = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "war_flank"}
    ).json()
    assert second["success"] is False
    assert second["remaining_points"] == pts_after_first
    assert "本回合已下达战术指令" in second["message"]

    # 模拟德军前线大优，推进回合：重置战术锁、生成敌军姿态与战报、且法国触发全国总动员
    set_war_frontline(api_engine.state, "FRA", 35.0, recalc=False)
    set_war_warscore(api_engine.state, "FRA", 35.0)
    nxt = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    ).json()
    assert nxt["is_game_over"] is False
    war = nxt["active_wars"][0]
    assert war["tactic_ordered_this_turn"] is False
    assert war["enemy_stance"] in {"counter_offensive", "fortify", "encircle", "attrition_raid"}
    assert "交锋" in war["last_battle_report"]
    assert war["enemy_mobilized"] is True


# ---------------------------------------------------------------------------
# 4. 2 回合崩溃红线缓冲倒计时（第 1 回合告警不死、拉回重置、连跌 2 回合终局）
# ---------------------------------------------------------------------------
def test_two_turn_crisis_grace_countdown_recover_and_collapse(client: TestClient):
    client.post("/api/era/start", json={"era_id": "era3_imperial"})
    # 故意把外交压到红线（10）以下，验证第 1 回合仅进入 1/2 预警、不立即终局
    api_engine.state.metrics["diplomacy"] = 6.0
    t2 = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    ).json()
    assert t2["is_game_over"] is False
    assert t2["crisis_countdown"]["active"] is True
    assert t2["crisis_countdown"]["turns_below"] == 1
    assert t2["crisis_countdown"]["max_turns"] == 2
    assert "diplomacy" in t2["crisis_countdown"]["breached_metrics"]

    # 玩家拉回红线之上 -> 倒计时归零，安然存活
    api_engine.state.metrics["diplomacy"] = 45.0
    t3 = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    ).json()
    assert t3["is_game_over"] is False
    assert t3["crisis_countdown"]["active"] is False
    assert t3["crisis_countdown"]["turns_below"] == 0

    # 再次跌破且连续 2 回合未拉回 -> 第 2 回合触发崩溃失败
    api_engine.state.metrics["diplomacy"] = 4.0
    t4 = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    ).json()
    assert t4["is_game_over"] is False
    assert t4["crisis_countdown"]["turns_below"] == 1

    api_engine.state.metrics["diplomacy"] = 3.0
    t5 = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    ).json()
    assert t5["is_game_over"] is True
    assert t5["victory_status"] == "defeat"


# ---------------------------------------------------------------------------
# 5. 全 4 时代 Anti-AFK（挂机必败）与 Smart Strategy（积极治国可胜）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_afk_always_loses_on_all_four_eras(era_id: str):
    eng = SimulationEngine()
    eng.start_era(era_id, difficulty="standard")
    res = None
    for _ in range(30):
        res = eng.next_turn({}, None)
        if res["is_game_over"]:
            break
    assert res is not None
    assert res["is_game_over"] is True
    assert res["victory_status"] == "defeat", (
        f"{era_id} 挂机竟然获胜！metrics={res['state_metrics']}"
    )


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_smart_strategy_wins_on_all_four_eras(era_id: str):
    eng = SimulationEngine()
    start = eng.start_era(era_id, difficulty="standard")
    active_ev = start["active_event"]
    preferred_sliders = SMART_SLIDERS[era_id]
    res = start
    for _ in range(30):
        # 每回合充分利用外交点数：战时先稳战线/求和，平时签同盟/商约/互不侵犯/遣使修好
        for _step in range(3):
            if eng.state.diplomacy_points <= 0:
                break
            acted = False
            for w_code, war in list(eng.state.active_wars.items()):
                avail = eng.state.diplomacy_availability.get(w_code, {})
                if avail.get("sue_peace", {}).get("will_accept"):
                    if eng.act_diplomacy(w_code, "sue_peace")["success"]:
                        acted = True
                        break
                w_act = "war_offensive" if war["svm_win_rate"] >= 0.52 else "war_defensive"
                if eng.act_diplomacy(w_code, w_act)["success"]:
                    acted = True
                    break
            if acted:
                continue
            for act_name in ("alliance", "trade_pact", "non_aggression_pact"):
                cost = 2 if act_name == "alliance" else 1
                if eng.state.diplomacy_points < cost:
                    continue
                for n in eng.state.neighbors:
                    c = n["code"]
                    if n["status"] == "allied":
                        continue
                    if act_name == "non_aggression_pact" and n["status"] in ("allied", "trade", "truce"):
                        continue
                    av = eng.state.diplomacy_availability.get(c, {}).get(act_name, {})
                    if av.get("allowed") and av.get("will_accept"):
                        if eng.act_diplomacy(c, act_name)["success"]:
                            acted = True
                            break
                if acted:
                    break
            if acted:
                continue
            candidates = sorted(
                [n for n in eng.state.neighbors if n["status"] != "at_war" and n["relation"] < 55],
                key=lambda x: x["relation"],
            )
            if candidates and eng.state.diplomacy_points >= 1:
                acted = eng.act_diplomacy(candidates[0]["code"], "improve_relations")["success"]
            if not acted:
                break

        opt_id = _pick_smart_event_option(active_ev) if active_ev else None
        # 利用回合预览避开 GMM 异常流形（若超界则回拨温和中位国策）
        pv = eng.preview_turn(era_id, preferred_sliders)
        sliders_to_use = (
            {k: 50 for k in preferred_sliders} if pv["is_anomaly"] else preferred_sliders
        )
        res = eng.next_turn(sliders_to_use, opt_id)
        active_ev = res["triggered_event"]
        if res["is_game_over"]:
            break

    assert res["is_game_over"] is True
    assert res["victory_status"] == "victory", (
        f"{era_id} 聪明策略未能获胜！turn={res['current_turn']}, metrics={res['state_metrics']}"
    )


# ---------------------------------------------------------------------------
# 6. 四大历史政体 × ML 深度分化、3 回合大决议冷却、御批/总参谋部/危机折减回归测试
# ---------------------------------------------------------------------------
def test_four_distinct_regimes_and_three_turn_decree_cooldown(client: TestClient):
    """验证 4 个时代在剧本目录与开局状态中拥有迥异政体、ML 驱动与 0 消耗 3 回合共享冷却决议。"""
    catalog = {e["era_id"]: e for e in client.get("/api/models/guide").json()["eras_catalog"]}
    seen_regimes: set[str] = set()
    first_actions: dict[str, str] = {}

    for era_id in ERA_IDS:
        summary = catalog[era_id]["regime_summary"]
        assert summary["regime_id"] not in seen_regimes
        seen_regimes.add(summary["regime_id"])
        assert len(summary["ml_drivers"]) >= 2
        assert len(summary["action_titles"]) == 3

        start = client.post("/api/era/start", json={"era_id": era_id, "difficulty": "standard"}).json()
        rs = start["regime_state"]
        assert rs["regime_id"] == summary["regime_id"]
        assert rs["cooldown_remaining"] == 0
        assert rs["cooldown_total"] == 3
        assert len(rs["actions"]) == 3
        assert len(rs["ml_readings"]) >= 2
        first_actions[era_id] = rs["actions"][0]["id"]

    # 在 era1_ancient 验证颁布一次大决议：0 外交点消耗、全 3 项决议共享 3 回合冷却且逐回合递减
    client.post("/api/era/start", json={"era_id": "era1_ancient", "difficulty": "standard"})
    pts_before = api_engine.state.diplomacy_points
    act1 = client.post("/api/regime/act", json={"action": first_actions["era1_ancient"]}).json()
    assert act1["success"] is True
    assert api_engine.state.diplomacy_points == pts_before
    assert act1["regime_state"]["cooldown_remaining"] == 3
    assert all(not a["available"] for a in act1["regime_state"]["actions"])

    # 冷却期重复颁布被拦截
    blocked = client.post("/api/regime/act", json={"action": first_actions["era1_ancient"]}).json()
    assert blocked["success"] is False

    # 推进 3 个回合后解锁
    for expected_cd in (2, 1, 0):
        t = client.post("/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}).json()
        assert t["regime_state"]["cooldown_remaining"] == expected_cd
    assert all(a["available"] for a in t["regime_state"]["actions"])


def test_regime_budget_override_general_staff_and_crisis_dampening(client: TestClient):
    """验证德皇御批突破预算、总参谋部加成 RBF SVM/战线、以及政体危机(<25)正面收益×0.82 折减。"""
    start = client.post("/api/era/start", json={"era_id": "era3_imperial", "difficulty": "standard"}).json()
    base_budget = float(start["budget_limit"])
    assert base_budget == pytest.approx(60.0)

    # 1. 御批特别预算：+18 预算持续 3 回合，使原本 104 负荷的激进配置合法通过 preview_turn
    decree = client.post("/api/regime/act", json={"action": "germany_imperial_decree"}).json()
    assert decree["success"] is True
    assert decree["budget_limit"] == pytest.approx(base_budget + 18.0)
    pv = client.post(
        "/api/turn/preview",
        json={"era_id": "era3_imperial", "sliders": {k: 70 for k in SMART_SLIDERS["era3_imperial"]}},
    ).json()
    assert pv["budget_limit"] == pytest.approx(base_budget + 18.0)

    # 2. 启用总参谋部时战时 RBF SVM 胜率相比无总参谋部显著抬升（+6% 左右）
    client.post("/api/era/start", json={"era_id": "era3_imperial", "difficulty": "standard"})
    api_engine.state.diplomacy_points = 5
    war_base = client.post("/api/diplomacy/act", json={"target_country": "FRA", "action": "declare_war"}).json()
    svm_without_staff = war_base["active_wars"][0]["svm_win_rate"]

    api_engine.state.regime_state["cooldown_remaining"] = 0
    staff_res = client.post("/api/regime/act", json={"action": "germany_general_staff"}).json()
    assert staff_res["success"] is True
    assert staff_res["regime_state"]["general_staff_turns"] == 3
    svm_with_staff = staff_res["active_wars"][0]["svm_win_rate"]
    assert svm_with_staff > svm_without_staff

    # 3. 政体合法性跌破 25 进入危机时，regime_macro_multiplier 返回 0.82；高于 75 返回 1.08
    from backend.regime import regime_macro_multiplier

    api_engine.state.regime_state["meter_value"] = 18.0
    api_engine.state.regime_state["crisis_shield_turns"] = 0
    assert regime_macro_multiplier(api_engine.state.regime_state) == pytest.approx(0.82)
    api_engine.state.regime_state["meter_value"] = 82.0
    assert regime_macro_multiplier(api_engine.state.regime_state) == pytest.approx(1.08)
