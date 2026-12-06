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

ERA_IDS = list(ERA_ORDER)

SMART_SLIDERS = {
    "era1_ancient": {"navy_defense": 55, "agriculture_infra": 65, "civic_admin": 65, "league_tribute": 40},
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
    assert set(avail) == {"GBR", "FRA", "RUS", "AUT"}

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

    # AUT 初始关系 +58：允许结盟且 ML 接受度 >= 0，结盟成功
    assert imp_body["diplomacy_availability"]["AUT"]["alliance"]["allowed"] is True
    assert imp_body["diplomacy_availability"]["AUT"]["alliance"]["will_accept"] is True
    ally = client.post(
        "/api/diplomacy/act", json={"target_country": "AUT", "action": "alliance"}
    )
    assert ally.status_code == 200
    ally_body = ally.json()
    assert ally_body["success"] is True
    assert ally_body["remaining_points"] == 0
    assert ally_body["map_states"]["AUT"]["status"] == "allied"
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

    # 3) 执行战时指令：全面总攻 / 破交封锁 / 纵深防御，推进回合直至战分 >= 55
    for stance_action in ("war_offensive", "war_blockade", "war_defensive"):
        # 确保有足够外交点
        if api_engine.state.diplomacy_points < 1:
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

    # 继续进攻推高战分至 >= 55 并验证地图占领标记
    for _ in range(4):
        if api_engine.state.active_wars["FRA"]["warscore"] >= 55.0:
            break
        client.post("/api/turn/next", json={"sliders": {}, "selected_event_option_id": None})
        for _ in range(2):
            if api_engine.state.active_wars["FRA"]["warscore"] >= 55.0:
                break
            client.post(
                "/api/diplomacy/act", json={"target_country": "FRA", "action": "war_offensive"}
            )
    assert api_engine.state.active_wars["FRA"]["warscore"] >= 55.0
    contested_code = api_engine.state.active_wars["FRA"]["contested_territories"][0]
    assert api_engine.state.map_states[contested_code]["occupied_by"] == "DEU"

    # 4) 签订大胜割地和约：领土永久划归 DEU，获赔款，移除活跃战争，游戏继续！
    api_engine.state.diplomacy_points = max(1, api_engine.state.diplomacy_points)
    econ_before = api_engine.state.metrics["economy"]
    peace = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "sue_peace"}
    ).json()
    assert peace["success"] is True
    assert peace["is_game_over"] is False
    assert peace["active_wars"] == []
    assert peace["map_states"]["FRA"]["status"] == "truce"
    assert peace["state_metrics"]["economy"] > econ_before
    assert contested_code in peace["territory_overrides"]
    assert peace["territory_overrides"][contested_code]["owner"] == "DEU"
    assert peace["map_states"][contested_code]["owner_code"] == "DEU"
    assert "吞并" in peace["map_states"][contested_code]["display_name_suffix"]


def test_total_rout_triggers_war_defeat(client: TestClient):
    client.post("/api/era/start", json={"era_id": "era1_ancient", "difficulty": "hardcore"})
    client.post("/api/diplomacy/act", json={"target_country": "SPA", "action": "declare_war"})
    # 模拟极度溃败边界（warscore = -96），下回合 RBF SVM 决算跌至 -100 触发战败
    api_engine.state.active_wars["SPA"]["warscore"] = -96.0
    api_engine.state.metrics["military"] = 12.0
    res = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    ).json()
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


def test_ai_autonomous_moves_annexation_and_world_dispatches(client: TestClient):
    start = client.post("/api/era/start", json={"era_id": "era3_imperial"}).json()
    assert start["world_dispatches"] == []
    assert start["territory_overrides"] == {}

    all_dispatches: list[dict] = []
    final_overrides: dict = {}
    last_body = start
    for _ in range(5):
        last_body = client.post(
            "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
        ).json()
        all_dispatches.extend(last_body["world_dispatches"])
        final_overrides = last_body["territory_overrides"]
        if last_body["is_game_over"]:
            break

    assert len(all_dispatches) >= 2, "AI 邻国应在数回合内发出外交速报"
    assert final_overrides, "扩张主义 AI 应至少吞并一个真实毗邻小国"
    for d in all_dispatches:
        assert {"id", "turn", "year", "actor_code", "actor_name", "kind", "title", "detail", "model_driver"} <= set(d)
    annexed_code = next(iter(final_overrides))
    assert annexed_code in last_body["map_states"]
    assert last_body["map_states"][annexed_code]["owner_code"] == final_overrides[annexed_code]["owner"]
    assert "吞并" in last_body["map_states"][annexed_code]["display_name_suffix"]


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
        # 利用回合预览避开 GMM 异常流形
        pv = eng.preview_turn(era_id, preferred_sliders)
        sliders_to_use = {} if pv["is_anomaly"] else preferred_sliders
        res = eng.next_turn(sliders_to_use, opt_id)
        active_ev = res["triggered_event"]
        if res["is_game_over"]:
            break

    assert res["is_game_over"] is True
    assert res["victory_status"] == "victory", (
        f"{era_id} 聪明策略未能获胜！turn={res['current_turn']}, metrics={res['state_metrics']}"
    )
