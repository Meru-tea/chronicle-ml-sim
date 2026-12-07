"""Milestone 2C + Phase 2 后端运行时集成测试。

覆盖：
1. 四时代启动装载：主要国（8/9/9/8）+ 背景国全部进入 `state.countries`，省份索引与
   国家聚合（人力 / 发展度 / 科技）可用，`map_states` 携带 7 个新增展示字段；
2. 背景国系统压力排序：同一样本下 `era4 > era3 > era2 > era1`（`bg_influence_weight`
   递增），且 `metric_deltas` 与压力同向；
3. 背景国外交（经 `code_aliases` 解析 `BYZ` / `BYZANT`）：宣战扣 2 外交点 + 声誉 -12、
   高声望可结盟、战分达标可吞并并写入领土覆盖；
4. era2 神圣罗马帝国：18 个实体、皇冠唯一，`transfer_hre_emperor("HRE_AUT")` 互斥转移；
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
HRE_ENTITY_COUNT = 18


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

        # 邻国数量不因国家容器扩张而膨胀
        neighbor_codes = [str(n["code"]) for n in state.neighbors]
        assert len(neighbor_codes) == 4, f"{era_id} 邻国数量应为 4，实际 {neighbor_codes}"
        assert len(set(neighbor_codes)) == 4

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

    # 高声望方可结盟（重新开局以避免战争状态干扰）
    api_engine.state = None
    _start(client, "era2_renaissance")
    state = api_engine.state
    state.reputation = 70.0
    state.diplomacy_points = 5
    alliance_response = client.post(
        "/api/diplomacy/act", json={"target_country": "BYZ", "action": "alliance"}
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
    """era2 十八个神罗实体，皇冠唯一且可互斥转移。"""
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

    # 默认 feature_flags 无 phase2_enabled → 409
    assert not (state.config.get("feature_flags") or {}).get("phase2_enabled")
    gated = client.post(
        "/api/province/act", json={"province_id": owned[0], "action": "develop_invest"}
    )
    assert gated.status_code == 409, gated.text
    assert "phase2_enabled" in gated.json()["detail"]

    # GZip 中间件已挂载
    assert any(middleware.cls is GZipMiddleware for middleware in app.user_middleware)

    state.config.setdefault("feature_flags", {})["phase2_enabled"] = True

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

    # fortify：堡垒 +1，上限 5
    fort_before = int(state.provinces[owned[1]]["fort_level"])
    fort_response = client.post(
        "/api/province/act", json={"province_id": owned[1], "action": "fortify"}
    )
    assert fort_response.status_code == 200, fort_response.text
    assert int(state.provinces[owned[1]]["fort_level"]) == min(5, fort_before + 1)

    # assault：占领进度推进，完成后归属玩家
    assault_target = foreign[0]
    assault_response = client.post(
        "/api/province/act", json={"province_id": assault_target, "action": "assault"}
    )
    assert assault_response.status_code == 200, assault_response.text
    assert float(state.provinces[assault_target]["occupation_progress"]) > 0.0
    for _ in range(2):
        assault_response = client.post(
            "/api/province/act", json={"province_id": assault_target, "action": "assault"}
        )
        assert assault_response.status_code == 200, assault_response.text
    assert float(state.provinces[assault_target]["occupation_progress"]) == pytest.approx(1.0)
    assert state.provinces[assault_target]["controller_id"] == player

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
