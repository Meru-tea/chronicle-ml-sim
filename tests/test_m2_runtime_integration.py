"""Milestone 2C + Phase 2 后端运行时集成测试。

覆盖：
1. 四时代启动装载：主要国（8/9/9/8）+ 背景国全部进入 `state.countries`，省份索引与
   国家聚合（人力 / 发展度 / 科技）可用，`map_states` 携带 7 个新增展示字段；
2. 背景国系统压力排序：同一样本下 `era4 > era3 > era2 > era1`（`bg_influence_weight`
   递增），且 `metric_deltas` 与压力同向；
3. 背景国外交（经 `code_aliases` 解析 `BYZ` / `BYZANT`）：宣战扣 2 外交点 + 声誉 -12、
   高声望可结盟、战分达标可吞并并写入领土覆盖；
4. era2 神圣罗马帝国：33 个实体、皇冠唯一，`transfer_hre_emperor("HRE_AUT")` 互斥转移；
5. `/api/province/act`：Phase 1 门控 409，Phase 2 三种省份动作推进并刷新聚合，
   `GZipMiddleware` 已挂载。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.middleware.gzip import GZipMiddleware

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.countries import ERA_BACKGROUND_CONFIG  # noqa: E402
from backend.engine import EngineError, SimulationEngine  # noqa: E402
from backend.main import app, engine as api_engine  # noqa: E402
from backend.minor_country_fsm import compute_background_pressure  # noqa: E402
from test_gameplay_ml import set_war_frontline, set_war_warscore  # noqa: E402

# 四时代运行时集成（启动装载 / 背景国压力 / 战争动作 / 省份动作）：分钟级，默认排除在快测之外。
pytestmark = pytest.mark.slow

ERA_IDS = ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")
EXPECTED_MAJORS = {
    "era1_ancient": 8,
    "era2_renaissance": 9,
    "era3_imperial": 9,
    "era4_modern": 8,
}
PLAYER_CODES = {
    "era1_ancient": "ATH",
    "era2_renaissance": "VEN",
    "era3_imperial": "DEU",
    "era4_modern": "KOR",
}
MAP_EXTRA_FIELDS = (
    "color",
    "tier",
    "regime_class",
    "is_hre_emperor",
    "manpower_pool",
    "development_total",
    "technology",
)
HRE_ENTITY_COUNT = 33


@pytest.fixture(autouse=True)
def reset_api_engine():
    api_engine.state = None
    yield
    api_engine.state = None


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _start(client: TestClient, era_id: str) -> dict:
    response = client.post("/api/era/start", json={"era_id": era_id})
    assert response.status_code == 200, response.text
    return response.json()


# --------------------------------------------------------------------------- 1
def test_all_eras_bootstrap_expansion_world(client: TestClient) -> None:
    """四时代启动装载主要国 / 背景国 / 省份聚合，且 `map_states` 携带扩展字段。"""
    for era_id in ERA_IDS:
        body = _start(client, era_id)
        state = api_engine.state
        expansion = state.expansion_config
        assert expansion, f"{era_id} 未加载扩张配置"

        majors = expansion.get("major_countries") or []
        backgrounds = expansion.get("background_countries") or []
        assert len(majors) == EXPECTED_MAJORS[era_id], f"{era_id} 主要国数量异常"
        missing = [c["id"] for c in majors if c["id"] not in state.countries]
        assert not missing, f"{era_id} 主要国缺失：{missing}"
        missing_bg = [c["id"] for c in backgrounds if c["id"] not in state.countries]
        assert not missing_bg, f"{era_id} 背景国缺失：{missing_bg}"
        assert len(state.countries) >= len(majors) + len(backgrounds)

        # 省份索引 + 国家聚合
        assert state.provinces, f"{era_id} 省份索引为空"
        assert len(state.provinces) >= 100, f"{era_id} 省份数量异常"
        player = state.config["player_country"]
        assert player == PLAYER_CODES[era_id]
        aggregate = state.countries[player]
        assert float(aggregate["manpower_pool"]) > 0.0, f"{era_id} 玩家人力聚合为 0"
        assert float(aggregate["development_total"]) > 0.0, f"{era_id} 玩家发展度聚合为 0"
        assert float(aggregate["technology"]) >= 20.0, f"{era_id} 玩家科技聚合越界"
        assert int(aggregate.get("province_count", 0)) > 0
        assert aggregate.get("provinces"), f"{era_id} 玩家省份列表缺失"
        background_aggregate = state.countries[backgrounds[0]["id"]]
        assert "development_total" in background_aggregate

        # v3 §3.2：`state.neighbors` 现在是**全部领土政体**的投影（不再固定 4 个）。
        # 旧的「邻国数量不因国家容器扩张而膨胀」断言已被决策 Q6（每一个国家都可外交）
        # 推翻；这里改为断言「核心外交圈 ⊆ 投影」且「每个领土政体都有可用性」。
        neighbor_codes = [str(n["code"]) for n in state.neighbors]
        core_codes = {str(item["code"]) for item in (state.config.get("neighbors") or [])}
        assert core_codes <= set(neighbor_codes), (
            f"{era_id} 核心外交圈未全部进入注册表投影：缺 {sorted(core_codes - set(neighbor_codes))}"
        )
        assert player in neighbor_codes, f"{era_id} 玩家自身应在注册表投影中"
        assert len(set(neighbor_codes)) == len(neighbor_codes), f"{era_id} 邻国投影有重复码"
        assert set(state.diplomacy_availability) >= set(neighbor_codes), (
            f"{era_id} 存在没有外交可用性的领土政体"
        )

        # map_states 扩展字段
        map_states = body["map_states"]
        for code in [player, *neighbor_codes]:
            node = map_states.get(code)
            assert node is not None, f"{era_id} map_states 缺少 {code}"
            lacking = [field for field in MAP_EXTRA_FIELDS if field not in node]
            assert not lacking, f"{era_id}/{code} map_states 缺少字段 {lacking}"
            assert str(node["color"]).startswith("#")
            assert float(node["technology"]) >= 0.0
            assert float(node["development_total"]) >= 0.0

        # 系统压力容器初始化
        pressure = state.systemic_pressure
        assert {"pressure", "weight", "metric_deltas"} <= set(pressure)
        assert float(pressure["weight"]) == pytest.approx(
            float(ERA_BACKGROUND_CONFIG[era_id]["bg_influence_weight"])
        )


# --------------------------------------------------------------------------- 2
def test_background_pressure_ordering_across_eras() -> None:
    """同一背景动荡样本下，系统压力随时代权重严格递增。"""
    sample = {
        f"BG{index}": {"stance": stance, "gdp": 10.0 + index}
        for index, stance in enumerate(
            ("pressured", "defending", "annexed", "vassal", "guaranteed")
        )
    }
    results = [compute_background_pressure(era_id, sample) for era_id in ERA_IDS]
    pressures = [float(item["pressure"]) for item in results]
    weights = [float(item["weight"]) for item in results]

    assert weights == pytest.approx([0.15, 0.30, 0.55, 0.70])
    assert pressures == sorted(pressures), f"压力未按时代递增：{pressures}"
    assert len({round(value, 6) for value in pressures}) == 4, pressures
    assert pressures[3] > pressures[2] > pressures[1] > pressures[0] > 0.0

    for item in results:
        deltas = item["metric_deltas"]
        assert set(deltas) == {"economy", "military", "society", "diplomacy"}
        assert all(float(value) <= 0.0 for value in deltas.values())
        assert float(deltas["diplomacy"]) <= float(deltas["military"])

    # 压力随动荡程度单调上升
    calm = {code: {"stance": "independent", "gdp": 10.0} for code in sample}
    assert float(compute_background_pressure("era4_modern", calm)["pressure"]) == 0.0
    assert float(compute_background_pressure("era4_modern", sample)["pressure"]) > 0.0


# --------------------------------------------------------------------------- 3
def test_background_country_diplomacy_via_code_aliases(client: TestClient) -> None:
    """经 `code_aliases` 解析背景下，可对背景国宣战 / 结盟 / 吞并。"""
    _start(client, "era2_renaissance")
    state = api_engine.state

    # GeoJSON 码 BYZANT 命中语义国 BYZ，避免重复实体
    from backend.minor_country_fsm import resolve_background_target

    assert (
        resolve_background_target("era2_renaissance", "BYZANT", state.countries, state.minor_states)
        == "BYZ"
    )
    assert resolve_background_target("era2_renaissance", "VEN", state.countries, state.minor_states) is None

    state.diplomacy_points = 6
    reputation_before = float(state.reputation)
    war_response = client.post(
        "/api/diplomacy/act", json={"target_country": "BYZANT", "action": "declare_war"}
    )
    assert war_response.status_code == 200, war_response.text
    body = war_response.json()
    assert body["success"] is True
    assert state.diplomacy_points == 4
    assert float(state.reputation) == pytest.approx(reputation_before - 12.0, abs=1e-6)
    assert state.countries["BYZ"]["stance"] == "defending"
    assert "BYZ" in state.active_wars
    assert body["active_wars"] and any(
        str(war["enemy_code"]) == "BYZ" for war in body["active_wars"]
    )
    assert body["world_dispatches"], "宣战应产生世界调度"

    # 战分达标后吞并
    state.active_wars["BYZ"]["warscore"] = 72.0
    state.diplomacy_points = 5
    peace_response = client.post(
        "/api/diplomacy/act",
        json={"target_country": "BYZ", "action": "sue_peace", "peace_terms": ["annex"]},
    )
    assert peace_response.status_code == 200, peace_response.text
    assert peace_response.json()["success"] is True
    assert state.countries["BYZ"]["stance"] == "annexed"
    assert state.countries["BYZ"]["sphere_owner"] == "VEN"
    assert "BYZ" not in state.active_wars
    override = state.territory_overrides.get("BYZ")
    assert override and override["owner"] == "VEN" and override["status"] == "annexed"

    # 高声望方可结盟（重新开局以避免战争状态干扰）。
    # v3 Q6：语义词码 BYZ 已是注册表领土政体，走主外交路径，且剧本预置了
    # 1345 年「Bosporus Commerce Pact」（VEN—BYZ 同盟），重复提盟会被
    # 「已缔结同盟」硬门槛正确拒绝。改用 GeoJSON 别码 BYZANT：它不在
    # state.neighbors 中，仍路由到背景国 FSM，验证的语义与原目的一致。
    api_engine.state = None
    api_engine.state = None
    _start(client, "era2_renaissance")
    state = api_engine.state
    state.reputation = 70.0
    state.diplomacy_points = 5
    alliance_response = client.post(
        "/api/diplomacy/act", json={"target_country": "BYZANT", "action": "alliance"}
    )
    assert alliance_response.status_code == 200, alliance_response.text
    assert alliance_response.json()["success"] is True
    assert state.countries["BYZ"]["stance"] == "guaranteed"
    assert float(state.relations["VEN"]["BYZ"]) >= 25.0
    assert any(
        str(treaty.get("type")) == "alliance"
        and set(treaty.get("parties") or []) == {"VEN", "BYZ"}
        for treaty in state.treaties
    )


# --------------------------------------------------------------------------- 4
def test_era2_hre_entities_and_emperor_transfer(client: TestClient) -> None:
    """era2 三十三个神罗实体，皇冠唯一且可互斥转移。"""
    _start(client, "era2_renaissance")
    state = api_engine.state

    hre_members = [
        code
        for code, entry in state.countries.items()
        if str(entry.get("hre_member") or "none") != "none"
    ]
    assert len(hre_members) == HRE_ENTITY_COUNT, f"神罗实体数量异常：{len(hre_members)}"
    assert state.hre_system["emperor"] == "HRE_BOH"
    assert sum(1 for entry in state.countries.values() if entry.get("is_hre_emperor")) == 1
    assert state.countries["HRE_BOH"]["is_hre_emperor"] is True
    assert state.countries["HRE_AUT"]["is_hre_emperor"] is False

    countries_before = len(state.countries)
    result = api_engine.transfer_hre_emperor("HRE_AUT")
    assert result["previous_emperor"] == "HRE_BOH"
    assert result["new_emperor"] == "HRE_AUT"
    assert sum(1 for entry in state.countries.values() if entry.get("is_hre_emperor")) == 1
    assert state.countries["HRE_AUT"]["is_hre_emperor"] is True
    assert state.countries["HRE_BOH"]["is_hre_emperor"] is False
    assert state.hre_system["emperor"] == "HRE_AUT"
    assert len(state.countries) == countries_before
    assert len(
        [c for c, e in state.countries.items() if str(e.get("hre_member") or "none") != "none"]
    ) == HRE_ENTITY_COUNT

    with pytest.raises(EngineError):
        api_engine.transfer_hre_emperor("VEN")
    with pytest.raises(EngineError):
        api_engine.transfer_hre_emperor("NO_SUCH_COUNTRY")


# --------------------------------------------------------------------------- 5
def test_province_act_gate_actions_and_gzip(client: TestClient) -> None:
    """/api/province/act 的 Phase 1 门控与 Phase 2 三种动作。"""
    _start(client, "era3_imperial")
    state = api_engine.state
    player = state.config["player_country"]
    owned = sorted(pid for pid, item in state.provinces.items() if item.get("owner_id") == player)
    foreign = sorted(pid for pid, item in state.provinces.items() if item.get("owner_id") != player)
    assert len(owned) >= 2 and foreign, "省份归属样本不足"

    # 显式关弫 phase2_enabled（Phase 1 门控）→ 409
    state.config.setdefault("feature_flags", {})["phase2_enabled"] = False
    gated = client.post(
        "/api/province/act", json={"province_id": owned[0], "action": "develop_invest"}
    )
    assert gated.status_code == 409, gated.text
    assert "phase2_enabled" in gated.json()["detail"]

    # GZip 中间件已挂载
    assert any(middleware.cls is GZipMiddleware for middleware in app.user_middleware)

    # 恢复默认开关（四时代配置现默认 phase2_enabled = True）→ 三种动作开箱即用
    state.config["feature_flags"]["phase2_enabled"] = True
    assert (state.config.get("feature_flags") or {}).get("phase2_enabled") is True

    # develop_invest：三次推进后完成，发展度 +2.0
    development_before = float(state.provinces[owned[0]]["development"])
    response = None
    for _ in range(3):
        response = client.post(
            "/api/province/act", json={"province_id": owned[0], "action": "develop_invest"}
        )
        assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["province_id"] == owned[0]
    assert body["action"] == "develop_invest"
    assert float(body["province"]["development"]) == pytest.approx(development_before + 2.0, abs=1e-6)
    assert float(body["province"]["dev_investment_progress"]) < 1.0
    assert float(body["country_aggregate"]["development_total"]) > 0.0
    assert body["countries"], "响应应回传国家容器"
    assert body["state_metrics"]["economy"] < 100.0

    # _v2_payload 透传：feature_flags / stability_effects / province_overrides
    assert body["feature_flags"]["phase2_enabled"] is True
    effects = body["stability_effects"]
    assert set(effects["drifts"]) == {"economy", "military", "society", "diplomacy"}
    assert set(effects["pos_multipliers"]) == {"economy", "military", "society", "diplomacy"}
    assert effects["tier_pos_mult"] >= 1.0 and effects["tier_neg_mult"] >= 1.0
    assert isinstance(effects["slider_kappas"], dict)
    assert isinstance(body["province_overrides"], dict)
    assert owned[0] in body["province_overrides"], "刚投资的省份必须出现在 province_overrides"
    override = body["province_overrides"][owned[0]]
    assert override["owner_id"] == player and override["controller_id"] == player
    assert float(override["dev_investment_progress"]) > 0.0
    assert {"development", "manpower", "production", "fort_level", "unrest",
            "occupation_progress"} <= set(override)

    # fortify：堡垒 +1，上限 5
    fort_before = int(state.provinces[owned[1]]["fort_level"])
    fort_response = client.post(
        "/api/province/act", json={"province_id": owned[1], "action": "fortify"}
    )
    assert fort_response.status_code == 200, fort_response.text
    assert int(state.provinces[owned[1]]["fort_level"]) == min(5, fort_before + 1)

    # assault：仅允许进攻交战敌方控制的省份，且同省同回合限 1 次。
    assault_target = foreign[0]
    assault_controller = str(
        state.provinces[assault_target].get("controller_id")
        or state.provinces[assault_target].get("owner_id")
    )
    declared = api_engine.act_diplomacy(assault_controller, "declare_war")
    assert declared["success"] is True
    assault_response = client.post(
        "/api/province/act", json={"province_id": assault_target, "action": "assault"}
    )
    assert assault_response.status_code == 200, assault_response.text
    assert float(state.provinces[assault_target]["occupation_progress"]) > 0.0
    # 同省同回合连点：冷却门控 400
    repeated = client.post(
        "/api/province/act", json={"province_id": assault_target, "action": "assault"}
    )
    assert repeated.status_code == 400, repeated.text
    for _ in range(2):
        state.current_turn += 1
        assault_response = client.post(
            "/api/province/act", json={"province_id": assault_target, "action": "assault"}
        )
        assert assault_response.status_code == 200, assault_response.text
    assert float(state.provinces[assault_target]["occupation_progress"]) == pytest.approx(1.0)
    assert state.provinces[assault_target]["controller_id"] == player
    assault_body = assault_response.json()
    assert assault_body["province_overrides"][assault_target]["controller_id"] == player
    assert assault_body["feature_flags"]["phase2_enabled"] is True
    assert "drifts" in assault_body["stability_effects"]

    # 错误分支
    assert (
        client.post(
            "/api/province/act", json={"province_id": "PV_MISSING", "action": "fortify"}
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/province/act", json={"province_id": owned[0], "action": "not_an_action"}
        ).status_code
        == 422
    )


def test_province_actions_reject_unknown_action_in_module_layer() -> None:
    """模块层对未知动作返回 400（HTTP 层由 Pydantic 提前拦截为 422）。"""
    from backend.province_actions import act_province as module_act_province

    engine = SimulationEngine()
    engine.start_era("era3_imperial")
    state = engine.state
    state.config.setdefault("feature_flags", {})["phase2_enabled"] = True
    province_id = sorted(state.provinces)[0]
    with pytest.raises(EngineError) as excinfo:
        module_act_province(state, province_id, "teleport")
    assert getattr(excinfo.value, "status_code", None) == 400


# --------------------------------------------------------------------------- 6
WARTIME_BUTTONS = (
    "war_offensive",
    "war_defensive",
    "war_blockade",
    "war_flank",
    "war_guerrilla",
    "war_call_ally",
    "war_mobilize",
)


def _order_tactic(client: TestClient, target: str, action: str) -> dict:
    """重置本回合战术标记后下达战时指令（避免每回合限一次的门控干扰）。"""
    api_engine.state.active_wars[target]["tactic_ordered_this_turn"] = False
    api_engine.state.diplomacy_points = max(api_engine.state.diplomacy_points, 5)
    response = client.post(
        "/api/diplomacy/act", json={"target_country": target, "action": action}
    )
    assert response.status_code == 200, (
        f"{action} 应返回 200 而非「不支持的外交动作」：{response.text}"
    )
    return response.json()


def test_era4_war_against_prk_supports_all_wartime_actions(client: TestClient) -> None:
    """对扩充主要国 PRK 宣战后，全部 7 项战时按钮 + sue_peace 完全生效。

    回归：旧版把 PRK 视作背景国路由到 FSM，战时按钮全部报
    「不支持的外交动作：war_offensive」。
    """
    body = _start(client, "era4_modern")
    state = api_engine.state
    # v3 §3.2 / 决策 Q6：PRK 是领土政体，开局就在注册表投影中，且携带非空可用性。
    # 旧的「扩充主要国开局不应在初始邻居中」断言已被 Q6 推翻。
    neighbor_codes = [str(n["code"]) for n in state.neighbors]
    assert "PRK" in neighbor_codes, "PRK 是领土政体，开局就应在 state.neighbors 投影中"
    prk_view = next(n for n in state.neighbors if str(n["code"]) == "PRK")
    assert prk_view.get("action_availability"), "PRK 开局就应有非空 action_availability"
    assert "PRK" in state.countries

    # 1) 宣战：进入 active_wars，且战时可用性字典完整生成
    #    v3 §3.3：era4 剧本预置朝鲜停战协定（truce_until_turn=5），停战对玩家
    #    与 AI 同等生效；本测试验证的是战时指令链路，先解除预置停战。
    prk_view["truce_until_turn"] = 0
    prk_view["status"] = "active"
    prk_entry = state.countries.setdefault("PRK", {})
    prk_entry["truce_until_turn"] = 0
    prk_entry["status"] = "active"
    state.diplomacy_points = 20
    state.diplomacy_points = 20
    war_response = client.post(
        "/api/diplomacy/act", json={"target_country": "PRK", "action": "declare_war"}
    )
    assert war_response.status_code == 200, war_response.text
    war_body = war_response.json()
    assert war_body["success"] is True
    assert "PRK" in state.active_wars
    assert any(w["enemy_code"] == "PRK" for w in war_body["active_wars"])
    # PRK 交战状态同步：邻居视图置 at_war；v3 Q6 后 PRK 是注册表政体，
    # 战力/胜率/争夺省写在 state.wars 权威记录里（不再有合成 cinc）
    prk_neighbor = next(n for n in state.neighbors if str(n["code"]) == "PRK")
    assert str(prk_neighbor["status"]) == "at_war"
    prk_record = next(
        (w for w in state.wars.values() if isinstance(w, dict) and "PRK" in (w.get("defenders") or []))
    )
    assert float(prk_record["svm_win_rate"]["KOR"]) > 0.0
    assert prk_record.get("contested_territories")
    availability = war_body["diplomacy_availability"]["PRK"]
    for w_action in ("war_offensive", "war_defensive", "war_blockade", "war_flank", "war_guerrilla", "war_mobilize", "sue_peace"):
        assert w_action in availability, f"PRK 缺少 {w_action} 可用性"
        assert availability[w_action]["allowed"] is True, (
            f"{w_action} 应在交战中可用：{availability[w_action]}"
        )
    assert "war_call_ally" in availability

    # 2) war_offensive：200 且前线 / 战分 / 士气真实变动，战术标记置位
    war = state.active_wars["PRK"]
    frontline_before = float(war["frontline"])
    offensive = _order_tactic(client, "PRK", "war_offensive")
    assert offensive["success"] is True
    assert war["tactic_ordered_this_turn"] is True
    assert float(war["frontline"]) != frontline_before
    assert float(war["warscore"]) != 0.0 or float(war["frontline"]) != frontline_before
    assert "last_battle_report" in war

    # 3) war_defensive：200 且士气回升
    morale_before = float(war["player_morale"])
    defensive = _order_tactic(client, "PRK", "war_defensive")
    assert defensive["success"] is True
    assert float(war["player_morale"]) > morale_before

    # 4) war_blockade：200 且敌补给下降
    supply_before = float(war["enemy_supply"])
    blockade = _order_tactic(client, "PRK", "war_blockade")
    assert blockade["success"] is True
    assert float(war["enemy_supply"]) < supply_before

    # 5) war_flank / war_guerrilla：200 且状态真实写入
    flank = _order_tactic(client, "PRK", "war_flank")
    assert flank["success"] is True
    assert war["stance"] == "flank"
    guerrilla = _order_tactic(client, "PRK", "war_guerrilla")
    assert guerrilla["success"] is True
    assert war["guerrilla_active"] is True

    # 6) war_call_ally：USA 为未参战盟友时 200、可用性解锁并返回号召结算
    #   （临时削弱 PRK 军力抬高真实战局胜率，确保盟友确定性履约）
    prk_neighbor["cinc"] = 0.025
    usa_neighbor = next(n for n in state.neighbors if str(n["code"]) == "USA")
    usa_neighbor["status"] = "allied"
    usa_neighbor["relation"] = 90.0
    call = _order_tactic(client, "PRK", "war_call_ally")
    assert call["success"] is True
    assert isinstance(call.get("call_results"), list) and call["call_results"]
    assert call["call_results"][0]["ally"] == "USA"
    assert call["call_results"][0]["accepted"] is True
    assert "USA" in (war.get("allies_called") or [])
    assert float(war["player_morale"]) > 0.0
    # 履约后无未参战盟友，可用性正确关闭
    assert call["diplomacy_availability"]["PRK"]["war_call_ally"]["allowed"] is False
    frontline_after_call = float(war["frontline"])

    # 7) war_mobilize：200 且动员标记置位、军力上升
    military_before = float(state.metrics["military"])
    mobilize = _order_tactic(client, "PRK", "war_mobilize")
    assert mobilize["success"] is True
    assert war["mobilized"] is True
    assert float(state.metrics["military"]) > military_before
    assert float(war["frontline"]) >= frontline_after_call

    # 8) sue_peace：交战满 2 回合后成功停战，撤出 active_wars 并恢复和平态
    # 8) sue_peace：交战满 2 回合后成功停战，撤出 active_wars 并恢复和平态。
    #    v3 §5.2：和谈走积分预算会议，敌方接受度读的是 state.wars 权威记录的
    #    阶段表（wars.py 的 side_mean），兼容投影上的 turns_at_war 不再参与结算；
    #    这里把长期消耗（战承方厌战升高、士气低落）写穿到记录以确定性通过接受度。
    war["turns_at_war"] = 2
    war_record = next(
        (w for w in state.wars.values() if isinstance(w, dict) and "PRK" in (w.get("defenders") or [])),
        None,
    )
    assert war_record is not None, "对 PRK 的战争应存在 state.wars 权威记录"
    war_record.setdefault("war_exhaustion", {})["PRK"] = 60.0
    war_record.setdefault("morale", {})["PRK"] = 40.0
    state.diplomacy_points = 5
    peace_response = client.post(
        "/api/diplomacy/act",
        json={"target_country": "PRK", "action": "sue_peace", "peace_terms": ["white_peace"]},
    )
    assert peace_response.status_code == 200, peace_response.text
    peace_body = peace_response.json()
    assert peace_body["success"] is True
    assert "PRK" not in state.active_wars
    assert peace_body["active_wars"] == []
    assert str(prk_neighbor["status"]) == "truce"
    assert state.countries["PRK"].get("war_with_player") is False
    # v3 §3.3：停战写入注册表（truce_until_turn 有界，玩家与 AI 同等生效），
    # 不再额外登记 type=='truce' 的条约条目
    assert int(prk_neighbor.get("truce_until_turn") or 0) > state.current_turn

    # 9) 未交战时战时指令不再报「不支持的外交动作」：
    #    已停战的 PRK 走硬门槛拒绝（200 + success=False）；
    #    从未宣战的 RUS 同样走门控拒绝（v3 Q6：领土政体全在注册表投影中，
    #    旧版「合成邻居 400」路径已不存在，但语义仍是明确的「仅限交战」）。
    #    已停战的合成邻居走门控拒绝（200 + success=False）；
    #    从未宣战的扩张国（RUS）给出明确的 400 提示。
    no_war_truce = client.post(
        "/api/diplomacy/act", json={"target_country": "PRK", "action": "war_offensive"}
    )
    assert no_war_truce.status_code == 200, no_war_truce.text
    truce_body = no_war_truce.json()
    assert truce_body["success"] is False
    assert "不支持的外交动作" not in truce_body["message"]

    never_war = client.post(
        "/api/diplomacy/act", json={"target_country": "RUS", "action": "war_offensive"}
    )
    assert never_war.status_code == 200, never_war.text
    never_body = never_war.json()
    assert never_body["success"] is False
    assert "不支持的外交动作" not in never_body["message"]
    assert "仅限交战状态" in never_body["message"]


def test_era2_war_against_expanded_majors_supports_wartime_actions(
    client: TestClient,
) -> None:
    """era2 对扩充主要国（MIL / HRE_BOH）宣战后战时指令全部返回 200 无报错。"""
    _start(client, "era2_renaissance")
    state = api_engine.state
    assert "MIL" in state.countries and "HRE_BOH" in state.countries
    # v3 §3.2 / 决策 Q6：MIL 是领土政体，开局就在注册表投影中，且携带非空可用性。
    # 旧的「扩充主要国不在初始邻居中」断言已被 Q6 推翻。
    mil_view = next(n for n in state.neighbors if str(n["code"]) == "MIL")
    assert mil_view.get("action_availability"), "MIL 开局就应有非空 action_availability"

    state.diplomacy_points = 20
    war_response = client.post(
        "/api/diplomacy/act", json={"target_country": "MIL", "action": "declare_war"}
    )
    assert war_response.status_code == 200, war_response.text
    assert war_response.json()["success"] is True
    assert "MIL" in state.active_wars

    mil_war = state.active_wars["MIL"]
    supply_before = float(mil_war["enemy_supply"])
    for action in ("war_offensive", "war_blockade", "war_defensive", "war_mobilize"):
        result = _order_tactic(client, "MIL", action)
        assert result["success"] is True, f"MIL/{action} 应成功：{result['message']}"
    assert float(mil_war["enemy_supply"]) < supply_before
    assert mil_war["mobilized"] is True
    assert str(next(n for n in state.neighbors if str(n["code"]) == "MIL")["status"]) == "at_war"

    # 割地型大胜和约：省级 owner_id 划归玩家国并撤除战局。
    # v3 §5.2：战分/前线必须写进 state.wars 权威记录（复用 test_gameplay_ml
    # 的写穿辅助），兼容投影上的直接赋值不再被和谈预算会议读到。
    set_war_warscore(state, "MIL", 60.0)
    set_war_frontline(state, "MIL", 60.0)
    player_code = str(state.config["player_country"])
    mil_owned_before = {
        pid for pid, p in state.provinces.items() if str(p.get("owner_id")) == "MIL"
    }
    state.diplomacy_points = 5
    peace_response = client.post(
        "/api/diplomacy/act",
        json={
            "target_country": "MIL",
            "action": "sue_peace",
            "peace_terms": ["white_peace", "cede_territory"],
        },
    )
    assert peace_response.status_code == 200, peace_response.text
    assert peace_response.json()["success"] is True
    assert "MIL" not in state.active_wars
    assert state.countries["MIL"].get("war_with_player") is False
    ceded_to_player = [
        pid
        for pid in mil_owned_before
        if str(state.provinces[pid].get("owner_id")) == player_code
    ]
    assert ceded_to_player or state.territory_overrides, (
        "含割地条款的大胜和约应产生省级 owner_id 划归或领土覆盖"
    )

    # HRE_BOH（神罗皇帝国）同样支持完整战时指令
    state.diplomacy_points = 20
    boh_response = client.post(
        "/api/diplomacy/act",
        json={"target_country": "HRE_BOH", "action": "declare_war"},
    )
    assert boh_response.status_code == 200, boh_response.text
    assert boh_response.json()["success"] is True
    assert "HRE_BOH" in state.active_wars
    offensive = _order_tactic(client, "HRE_BOH", "war_offensive")
    assert offensive["success"] is True
    assert state.active_wars["HRE_BOH"]["tactic_ordered_this_turn"] is True
