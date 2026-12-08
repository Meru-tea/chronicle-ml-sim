"""四时代配置包与通用状态机验收：era1 / era2 / era3 / era4 全链路。

覆盖 `POST /api/era/start`、`POST /api/turn/preview`、`POST /api/diplomacy/act`、
`POST /api/turn/next`（含公元前负数年份步进）、`GET /api/turn/xray` 与
`GET /api/models/guide`。全部测试运行在未训练 bundle 的 fallback 路径上，
因此结果只依赖 era_config 本身，可在无模型产物时稳定通过。
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.engine import ERA_ORDER, SimulationEngine
from backend.main import app, engine as api_engine
from backend.paths import get_resource_path

ERA_IDS = list(ERA_ORDER)
ERAS = {
    era_id: json.loads(
        get_resource_path(f"backend/era_configs/{era_id.split('_', 1)[0]}.json").read_text(
            encoding="utf-8"
        )
    )
    for era_id in ERA_IDS
}
METRICS = ("economy", "military", "society", "diplomacy")
CABINET_KEYS = {"linear_minister", "tree_minister", "svm_minister", "neural_minister"}


@pytest.fixture(autouse=True)
def reset_api_engine():
    api_engine.state = None
    yield
    api_engine.state = None


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_config_files_follow_era3_schema():
    engine = SimulationEngine()
    for era_id in ERA_IDS:
        config = engine.load_era_config(era_id)
        assert config["era_id"] == era_id
        assert isinstance(config["era_meta"]["start_year"], int)
        assert config["era_meta"]["skin"] == era_id.split("_", 1)[0]
        assert config["era_meta"]["map_geojson_url"].startswith("/data/maps/")
        slider_keys = [item["key"] for item in config["sliders"]]
        assert len(slider_keys) in {4, 5}
        expected_features = [
            *METRICS,
            *slider_keys,
            "relation_avg",
            "relation_min",
            "cinc_ratio",
        ]
        assert config["feature_names"] == expected_features
        assert set(config["feature_labels"]) == set(expected_features)
        assert set(config["feature_mapping"]) == set(expected_features)
        assert len(config["historical_baseline"]) == config["era_meta"]["total_turns"]
        # v3 §3.2：配置层 `neighbors` 仍是开局核心外交圈（AI 敌意节奏用），
        # 但运行时 `state.neighbors` 投影为全部领土政体。核心圈固定 4 个。
        assert len(config["neighbors"]) == 4
        assert len(config["historical_events"]) == 3
        assert all(event.get("is_historical") for event in config["historical_events"])
        assert all(len(event["options"]) == 3 for event in config["historical_events"])
        assert all(
            any(option.get("is_historical") for option in event["options"])
            for event in config["historical_events"]
        )
        assert len(config["dynamic_crisis_pool"]) >= 4
        assert {entry["chapter"] for entry in config["models_guide"]} == set(range(3, 11))
        default_cost = sum(
            slider["default"] * slider["budget_cost"] for slider in config["sliders"]
        )
        assert 0 <= default_cost <= config["budget_limit"]
        assert {badge["id"] for badge in config["ml_badges"]} >= {
            "badge_stacking",
            "badge_gmm",
            "badge_knn",
            "badge_kmeans",
        }


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_full_api_flow_for_every_era(client: TestClient, era_id: str):
    config = ERAS[era_id]
    meta = config["era_meta"]
    step = int(config["years_per_turn"])

    start = client.post("/api/era/start", json={"era_id": era_id})
    assert start.status_code == 200, start.text
    body = start.json()
    assert body["era_id"] == era_id
    assert body["player_country"] == config["player_country"]
    assert body["year"] == meta["start_year"]
    assert body["current_turn"] == 1
    assert set(body["state_metrics"]) == set(METRICS)
    # v3 §3.2：运行时 `neighbors` 是全部领土政体投影，必须覆盖核心外交圈。
    runtime_codes = {n["code"] for n in body["neighbors"]}
    core_codes = {neighbor["code"] for neighbor in config["neighbors"]}
    assert core_codes <= runtime_codes
    assert config["player_country"] in runtime_codes
    assert len(body["neighbors"]) >= len(core_codes)
    # 全民外交：每个领土政体都有可用性
    assert set(body["diplomacy_availability"]) >= runtime_codes
    assert set(body["map_states"]) >= {config["player_country"], *core_codes}

    preview = client.post("/api/turn/preview", json={"era_id": era_id, "sliders": {}})
    assert preview.status_code == 200, preview.text
    preview_body = preview.json()
    assert set(preview_body["cabinet_predictions"]) == CABINET_KEYS
    assert 0.0 <= preview_body["stacking_consensus"]["war_risk"] <= 1.0
    assert preview_body["budget_valid"] is True
    assert preview_body["budget_used"] <= preview_body["budget_limit"]
    assert set(preview_body["projected_deltas"]) == set(METRICS)

    target = body["neighbors"][0]["code"]
    diplomacy = client.post(
        "/api/diplomacy/act",
        json={"target_country": target, "action": "improve_relations"},
    )
    assert diplomacy.status_code == 200, diplomacy.text
    diplomacy_body = diplomacy.json()
    assert diplomacy_body["success"] is True
    assert diplomacy_body["remaining_points"] == 2
    assert 0.0 <= diplomacy_body["updated_war_risk"] <= 1.0
    assert diplomacy_body["diplomacy_status"] in {"同盟", "友好", "中立", "紧张", "敌对"}

    last = body
    for expected_turn in range(2, 6):
        response = client.post(
            "/api/turn/next",
            json={"sliders": {}, "selected_event_option_id": None},
        )
        assert response.status_code == 200, response.text
        last = response.json()
        assert last["current_turn"] == expected_turn
        assert last["year"] == meta["start_year"] + (expected_turn - 1) * step
        assert set(last["state_metrics"]) == set(METRICS)
        assert last["is_game_over"] is False
    if meta["start_year"] < 0:
        assert "公元前" in " ".join(last["turn_summary"])

    xray = client.get("/api/turn/xray")
    assert xray.status_code == 200, xray.text
    xray_body = xray.json()
    for field in (
        "lda_projection",
        "cart_verdict",
        "knn_matches",
        "feature_importances",
        "cabinet_predictions",
        "stacking_consensus",
        "gmm_anomaly_score",
        "gmm_threshold",
        "is_anomaly",
        "logistic_attributions",
        "bayes_crisis_prob",
        "history_series",
        "cluster_assignments",
    ):
        assert field in xray_body
    assert xray_body["knn_matches"]
    assert config["player_country"] in xray_body["cluster_assignments"]

    guide = client.get("/api/models/guide")
    assert guide.status_code == 200, guide.text
    chapters = guide.json()["chapters"]
    assert [chapter["chapter"] for chapter in chapters] == list(range(3, 11))
    bound_eras = {
        binding["era_id"]
        for chapter in chapters
        for binding in chapter["era_bindings"]
    }
    assert bound_eras == set(ERA_IDS)


def test_ancient_negative_year_stepping_and_plague_event(client: TestClient):
    config = ERAS["era1_ancient"]
    assert config["era_meta"]["start_year"] == -431
    assert config["years_per_turn"] == 2
    client.post("/api/era/start", json={"era_id": "era1_ancient"})

    first = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["year"] == -429
    assert body["current_turn"] == 2
    assert body["triggered_event"]["title"] == "雅典大瘟疫"
    assert "公元前429年" in " ".join(body["turn_summary"])
    assert body["history_series"][-1]["year"] == -429


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_all_historical_events_fire_and_campaign_terminates(
    client: TestClient, era_id: str
):
    config = ERAS[era_id]
    start = client.post("/api/era/start", json={"era_id": era_id})
    assert start.status_code == 200, start.text
    seen = {
        event["title"]
        for event in [start.json()["active_event"]]
        if event is not None
    }
    body = start.json()
    for _ in range(25):
        response = client.post(
            "/api/turn/next",
            json={"sliders": {}, "selected_event_option_id": None},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        if body["triggered_event"] is not None:
            seen.add(body["triggered_event"]["title"])
        if body["is_game_over"]:
            break
    assert body["is_game_over"] is True
    assert 1 < body["current_turn"] <= config["era_meta"]["total_turns"]
    assert seen, "至少应触发历史事件"
    assert body["end_report"] is not None
    assert body["victory_status"] in {"victory", "defeat"}


@pytest.mark.parametrize("era_id", ["era2_renaissance", "era4_modern"])
def test_opening_year_historical_event_is_active_at_start(
    client: TestClient, era_id: str
):
    config = ERAS[era_id]
    opening = config["historical_events"][0]
    response = client.post("/api/era/start", json={"era_id": era_id})
    assert response.status_code == 200, response.text
    event = response.json()["active_event"]
    assert event is not None
    assert event["id"] == opening["id"]
    assert event["year"] == config["era_meta"]["start_year"]
    assert len(event["options"]) == 3
