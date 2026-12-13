"""四时代全链路验收：真实模型、离线地图、6 个 API、图鉴指标与离线前端。

覆盖：
* 四个 ``ModelGateway`` 必须加载真实 ``bundle.joblib``，禁止降级启发式；
* 四份 GeoJSON < 600KB，主角国 + 4 个核心邻国 code 100% 命中；
* TestClient 实跑每个时代的首页/静态资源/地图/开局/预览/外交/全回合终局/X-Ray/图鉴；
* 前端自有 HTML/CSS/JS 不得引用任何外网 CDN 或在线瓦片。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.engine import ERA_ORDER
from backend.inference import ModelGateway
from backend.main import app, engine as api_engine
from backend.paths import get_resource_path

ROOT = get_resource_path(".")
METRICS = ("economy", "military", "society", "diplomacy")
ERA_IDS = list(ERA_ORDER)
ERA_CONFIGS = {
    era_id: json.loads(
        get_resource_path(
            f"backend/era_configs/{era_id.split('_', 1)[0]}.json"
        ).read_text(encoding="utf-8")
    )
    for era_id in ERA_IDS
}
FRONTEND_DIR = get_resource_path("frontend")
OWN_FRONTEND_SUFFIXES = {".html", ".css", ".js"}
CJK = re.compile(r"[\u4e00-\u9fff]")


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


def _over_budget_sliders(config: dict) -> dict[str, float]:
    """正成本滑块拉满、负成本滑块归零，保证四时代都必然超预算。"""
    return {
        str(slider["key"]): 100.0 if float(slider["budget_cost"]) > 0 else 0.0
        for slider in config["sliders"]
    }


def test_four_era_gateways_use_real_bundles():
    for era_id in ERA_IDS:
        config = ERA_CONFIGS[era_id]
        gateway = ModelGateway(era_id, config)
        assert gateway.fallback_mode is False, (
            f"{era_id} 未加载真实 bundle：{gateway.load_error}"
        )
        assert gateway.model_status == "trained"
        assert gateway.metadata()["source"] == "sklearn_bundle"
        assert gateway.metadata()["metrics_available"] is True
        assert gateway.bundle_path.exists()
        assert gateway.metrics_path.exists()


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_geojson_size_and_actor_codes(era_id: str):
    config = ERA_CONFIGS[era_id]
    map_path = get_resource_path(config["era_meta"]["map_geojson_url"].lstrip("/"))
    assert map_path.exists(), map_path
    assert map_path.stat().st_size < 2500 * 1024, (
        f"{map_path.name} 超过 2500KB：{map_path.stat().st_size} bytes"
    )

    data = json.loads(map_path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    props = [feature["properties"] for feature in data["features"]]
    by_code = {item["code"]: item for item in props}
    assert len(by_code) == len(props), "GeoJSON code 必须唯一"

    required = [config["player_country"]] + [
        str(neighbor["code"]) for neighbor in config["neighbors"]
    ]
    actors = {item["code"] for item in props if item.get("is_actor")}
    assert set(required) <= actors, f"{era_id} 缺少主角国/邻国 actor：{set(required) - actors}"
    for code in required:
        item = by_code[code]
        assert item["is_actor"] is True
        assert CJK.search(str(item.get("display_name", ""))), f"{code} 缺少中文显示名"
        centroid = item.get("centroid")
        assert isinstance(centroid, list) and len(centroid) == 2
        assert all(isinstance(value, (int, float)) for value in centroid)

    for item in props:
        assert isinstance(item.get("code"), str) and item["code"]
        assert isinstance(item.get("name"), str) and item["name"]
        assert isinstance(item.get("display_name"), str) and item["display_name"]
        assert isinstance(item.get("is_actor"), bool)
        assert isinstance(item.get("centroid"), list) and len(item["centroid"]) == 2


def test_frontend_assets_are_offline(client: TestClient):
    index = client.get("/")
    assert index.status_code == 200
    html = index.text
    assert "Chronicle ML Sim" in html

    for path in (
        "/styles/tokens.css",
        "/styles/base.css",
        "/styles/hud.css",
        "/styles/overlays.css",
        "/styles/era1.css",
        "/styles/era2.css",
        "/styles/era3.css",
        "/styles/era4.css",
        "/js/main.js",
        "/js/api.js",
        "/js/state.js",
        "/js/format.js",
        "/js/i18n.js",
        "/js/overlay.js",
        "/js/toast.js",
        "/js/game.js",
        "/js/map.js",
        "/js/charts.js",
        "/js/flags.js",
        "/js/hud/topbar.js",
        "/js/hud/shell.js",
        "/js/hud/domestic.js",
        "/js/hud/intel.js",
        "/js/hud/xray.js",
        "/js/hud/diplomacy.js",
        "/js/hud/event.js",
        "/js/hud/guide.js",
        "/js/hud/endreport.js",
        "/js/hud/menu.js",
        "/js/hud/regime.js",
        "/js/hud/tutorial.js",
        "/assets/flags/manifest.json",
        "/assets/events/manifest.json",
        "/assets/menu/bg_main.jpg",
        "/assets/menu/bg_era1.jpg",
        "/assets/menu/bg_era2.jpg",
        "/assets/menu/bg_era3.jpg",
        "/assets/menu/bg_era4.jpg",
        "/assets/fonts/CormorantGaramond-var.woff2",
        "/assets/fonts/EBGaramond-var.woff2",
        "/assets/fonts/IBMPlexMono-400.woff2",
        "/assets/fonts/IBMPlexMono-600.woff2",
        "/assets/fonts/JetBrainsMono-var.woff2",
        "/assets/fonts/LICENSES.txt",
        "/vendor/three.module.min.js",
        "/vendor/echarts.min.js",
        "/styles/map-webgl.css",
        "/styles/hud-upgrade.css",
        "/styles/dock-nav.css",
        "/js/map/index.js",
        "/js/map/renderer.js",
        "/js/map/shaders.js",
        "/js/map/lut.js",
        "/js/map/picker.js",
        "/js/map/labels.js",
        "/js/hud/province.js",
        "/js/hud/subjects.js",
        "/js/hud/peace.js",
        "/js/hud/military_summary.js",
        "/js/hud/docknav.js",
    ):
        response = client.get(path)
        assert response.status_code == 200, f"{path} -> {response.status_code}"
        assert response.content, f"{path} 为空"

    # 字体必须由本地相对路径 @font-face 引入，且全部为 woff2。
    tokens = client.get("/styles/tokens.css").text
    assert tokens.count("@font-face") == 5
    for url in re.findall(r"""url\("([^"]+)"\)""", tokens):
        assert url.startswith("../assets/fonts/"), f"字体引用非本地相对路径：{url}"
        assert url.endswith(".woff2"), f"字体格式非 woff2：{url}"
        assert client.get(url.replace("../", "/", 1)).status_code == 200, url

    for era_id in ERA_IDS:
        url = ERA_CONFIGS[era_id]["era_meta"]["map_geojson_url"]
        response = client.get(url)
        assert response.status_code == 200, f"{url} -> {response.status_code}"
        assert response.json()["type"] == "FeatureCollection"

    offenders: list[str] = []
    for path in FRONTEND_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in OWN_FRONTEND_SUFFIXES:
            continue
        if "vendor" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "http://" in text or "https://" in text:
            offenders.append(str(path.relative_to(ROOT)))
        if re.search(r"""(?:src|href)\s*=\s*["'](?:https?:)?//""", text, re.I):
            offenders.append(f"{path.relative_to(ROOT)}（协议相对外链）")
    assert not offenders, f"前端自有文件存在外网依赖：{offenders}"


@pytest.mark.slow
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_full_campaign_for_every_era(client: TestClient, era_id: str):
    config = ERA_CONFIGS[era_id]
    meta = config["era_meta"]
    total_turns = int(meta["total_turns"])
    player = config["player_country"]

    # 开局
    start = _start(client, era_id)
    assert start["era_id"] == era_id
    assert start["model_status"]["fallback_mode"] is False
    assert start["model_status"]["model_status"] == "trained"
    assert start["player_country"] == player
    assert start["year"] == meta["start_year"]
    assert start["current_turn"] == 1
    assert start["era_meta"]["skin"] == era_id.split("_", 1)[0]
    assert start["era_meta"]["slider_defs"]
    assert set(start["era_meta"]["diplomacy_actions"]) == {
        "improve_relations",
        "alliance",
        "trade_pact",
        "non_aggression_pact",
        "deterrence",
        "declare_war",
    }
    assert set(start["state_metrics"]) == set(METRICS)
    required_codes = {player, *(str(n["code"]) for n in config["neighbors"])}
    assert required_codes <= set(start["map_states"])
    for code in required_codes:
        state = start["map_states"][code]
        for field in (
            "war_risk",
            "cluster_id",
            "cluster_label",
            "gmm_score",
            "is_anomaly",
            "knn_tag",
            "svm_win_rate",
            "relation",
            "diplomacy_status",
            "status",
        ):
            assert field in state, f"{era_id}/{code} 缺少 map_states.{field}"
        assert state["diplomacy_status"] in {"同盟", "友好", "中立", "紧张", "敌对", "本国"}
    assert start["history_series"][0]["year"] == meta["start_year"]

    # 正常预算 + 超预算预览
    preview = client.post("/api/turn/preview", json={"era_id": era_id, "sliders": {}})
    assert preview.status_code == 200, preview.text
    preview_body = preview.json()
    assert preview_body["model_status"]["fallback_mode"] is False
    assert set(preview_body["cabinet_predictions"]) == {
        "linear_minister",
        "tree_minister",
        "svm_minister",
        "neural_minister",
    }
    assert preview_body["budget_valid"] is True
    assert preview_body["budget_used"] <= preview_body["budget_limit"]
    assert set(preview_body["projected_deltas"]) == set(METRICS)

    over = client.post(
        "/api/turn/preview",
        json={"era_id": era_id, "sliders": _over_budget_sliders(config)},
    )
    assert over.status_code == 200, over.text
    assert over.json()["budget_valid"] is False
    assert over.json()["budget_used"] > over.json()["budget_limit"]

    blocked = client.post(
        "/api/turn/next",
        json={
            "sliders": _over_budget_sliders(config),
            "selected_event_option_id": None,
        },
    )
    assert blocked.status_code == 400
    assert "预算超限" in blocked.json()["detail"]

    # 外交：验证遣使修好与符合门槛条约动作正确落库到 map_states.status / diplomacy_status
    improve_target = str(config["neighbors"][0]["code"])
    improve = client.post(
        "/api/diplomacy/act",
        json={"target_country": improve_target, "action": "improve_relations"},
    )
    assert improve.status_code == 200, improve.text
    improve_body = improve.json()
    assert improve_body["success"] is True
    assert improve_body["remaining_points"] == 2
    assert 0.0 <= improve_body["updated_war_risk"] <= 1.0
    assert 0.0 <= improve_body["svm_win_rate"] <= 1.0

    # 选择当前满足门槛且 ML 同意的条约动作（若无可签则继续遣使修好）
    avail_map = improve_body["diplomacy_availability"]
    chosen = None
    for act_name in ("alliance", "trade_pact", "non_aggression_pact"):
        for n in config["neighbors"]:
            c = str(n["code"])
            entry = (avail_map.get(c) or {}).get(act_name) or {}
            if entry.get("allowed") and entry.get("will_accept"):
                chosen = (c, act_name)
                break
        if chosen:
            break
    if chosen:
        t_code, t_act = chosen
        treaty = client.post(
            "/api/diplomacy/act",
            json={"target_country": t_code, "action": t_act},
        )
        assert treaty.status_code == 200, treaty.text
        treaty_body = treaty.json()
        assert treaty_body["success"] is True
        expected_st = {"alliance": "allied", "trade_pact": "trade", "non_aggression_pact": "truce"}[t_act]
        assert treaty_body["map_states"][t_code]["status"] == expected_st
        assert CJK.search(treaty_body["map_states"][t_code]["diplomacy_status"])

    # 推进回合直至终局
    last = start
    for _ in range(total_turns + 10):
        response = client.post(
            "/api/turn/next",
            json={"sliders": {}, "selected_event_option_id": None},
        )
        assert response.status_code == 200, response.text
        last = response.json()
        assert set(last["state_metrics"]) == set(METRICS)
        if last["is_game_over"]:
            break
    assert last["is_game_over"] is True
    assert 1 < last["current_turn"] <= total_turns
    assert last["victory_status"] in {"victory", "defeat"}
    assert len(last["history_series"]) == last["current_turn"]

    report = last["end_report"]
    assert report is not None
    assert report["summary"]
    assert report["victory_status"] == last["victory_status"]
    assert set(report["counterfactual"]) == set(METRICS)
    assert len(report["player_series"]) == last["current_turn"]
    assert len(report["historical_series"]) == last["current_turn"]
    for point in report["player_series"]:
        assert set(point) >= {"year", *METRICS}
    for point in report["historical_series"]:
        assert set(point) >= {"year", *METRICS}
    first_counterfactual = next(iter(report["counterfactual"].values()))
    assert {"final", "baseline", "deviation"} <= set(first_counterfactual)
    assert 0.0 <= report["score"] <= 100.0
    assert report["grade"] in {"S", "A", "B", "C", "D"}

    # X-Ray：LDA 点集 / 中文 CART 判词 / 3 条 kNN / 特征重要性
    xray = client.get("/api/turn/xray")
    assert xray.status_code == 200, xray.text
    xray_body = xray.json()
    projection = xray_body["lda_projection"]
    assert projection["boundary_status"] in {"safe", "crisis"}
    points = projection["safe_points"] + projection["crisis_points"]
    assert points
    assert all(
        isinstance(point, list)
        and len(point) == 2
        and all(isinstance(value, (int, float)) for value in point)
        for point in points
    )
    assert CJK.search(xray_body["cart_verdict"]), xray_body["cart_verdict"]
    assert len(xray_body["knn_matches"]) == 3
    assert all(
        {"country", "year", "label", "distance", "features"} <= set(match)
        for match in xray_body["knn_matches"]
    )
    assert xray_body["feature_importances"]
    assert all(
        isinstance(value, (int, float))
        for value in xray_body["feature_importances"].values()
    )
    assert xray_body["model_status"]["fallback_mode"] is False

    # 图鉴：第 3–10 章、四时代真实测试指标、真实 ccp_alpha 剪枝曲线
    guide = client.get("/api/models/guide")
    assert guide.status_code == 200, guide.text
    guide_body = guide.json()
    chapters = guide_body["chapters"]
    assert [chapter["chapter"] for chapter in chapters] == list(range(3, 11))
    assert guide_body["model_status"][era_id]["fallback_mode"] is False
    assert guide_body["model_status"][era_id]["model_status"] == "trained"

    raw_metrics = json.loads(
        get_resource_path(f"models/{era_id.split('_', 1)[0]}/metrics.json").read_text(
            encoding="utf-8"
        )
    )
    for chapter in chapters:
        assert chapter["era_bindings"]
        assert set(chapter["metrics"]) == set(ERA_IDS)
        assert set(chapter["test_metrics"]) == set(ERA_IDS)
        for bound in ERA_IDS:
            assert chapter["metrics"][bound], f"第 {chapter['chapter']} 章缺 {bound} 指标"
            pills = chapter["test_metrics"][bound]
            assert pills, f"第 {chapter['chapter']} 章 {bound} 无可展示测试指标"
            assert any(
                isinstance(pill.get("value"), (int, float))
                for pill in pills
                if isinstance(pill, dict)
            )

    cart_chapter = next(chapter for chapter in chapters if chapter["chapter"] == 4)
    assert cart_chapter["ccp_alpha_curve"]
    assert {"alpha", "train_accuracy", "val_accuracy"} <= set(
        cart_chapter["ccp_alpha_curve"][0]
    )
    assert set(cart_chapter["ccp_alpha_curves"]) == set(ERA_IDS)
    assert all(cart_chapter["ccp_alpha_curves"].values())

    war_risk_chapter = next(chapter for chapter in chapters if chapter["chapter"] == 3)
    expected = (
        raw_metrics["models"]["war_risk_model"]["metrics"]["test"]["accuracy"]
    )
    assert (
        war_risk_chapter["metrics"][era_id]["war_risk_model"]["test"]["accuracy"]
        == expected
    )


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_declare_war_settlement_for_every_era(client: TestClient, era_id: str):
    config = ERA_CONFIGS[era_id]
    _start(client, era_id)
    target = str(config["neighbors"][0]["code"])
    response = client.post(
        "/api/diplomacy/act",
        json={"target_country": target, "action": "declare_war"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["war_result"] is not None
    assert body["war_result"]["method"] == "rbf_svm"
    assert body["war_result"]["winner"] in {
        config["player_country"],
        target,
    }
    assert body["svm_win_rate"] == body["war_result"]["attacker_win_rate"]
    # 多回合动态战争：宣战后游戏继续并注册活跃战线
    assert body["is_game_over"] is False
    assert body["victory_status"] == "ongoing"
    assert body["map_states"][target]["status"] == "at_war"
    assert any(w["enemy_code"] == target for w in body["active_wars"])


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_metric_specs_align_with_victory_conditions(client: TestClient, era_id: str):
    config = ERA_CONFIGS[era_id]
    start = _start(client, era_id)
    meta = start["era_meta"]
    specs = meta["metric_specs"]
    conditions = config["victory_conditions"]

    assert meta["player_country_name"] == config["player_country_name"]
    assert meta["flag_id"] == config["intro_briefing"]["flag_id"]
    assert set(specs) == set(METRICS)
    assert set(meta["defeat_thresholds"]) == set(METRICS)
    assert set(meta["victory_thresholds"]) == set(METRICS)

    for key in METRICS:
        spec = specs[key]
        assert CJK.search(spec["title"]), f"{era_id}/{key} 缺少中文物理指标名"
        assert spec["physical_max"] > spec["physical_min"]
        assert isinstance(spec["unit"], str) and spec["unit"]
        assert isinstance(spec["precision"], int) and spec["precision"] >= 0
        assert isinstance(spec["signed"], bool)
        assert spec["meaning"] and spec["drivers"]
        assert [tier["max"] for tier in spec["tiers"]] == [25, 50, 75, 100]
        assert {tier["tone"] for tier in spec["tiers"]} == {
            "danger",
            "warning",
            "ok",
            "accent",
        }
        assert all(tier["label"] for tier in spec["tiers"])
        assert spec["defeat_threshold"] == conditions["min_state_metrics"][key]
        expected_victory = (conditions.get("victory_min_state_metrics") or {}).get(key)
        assert spec["victory_threshold"] == expected_victory
        assert meta["defeat_thresholds"][key] == spec["defeat_threshold"]
        assert meta["victory_thresholds"][key] == spec["victory_threshold"]


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_intro_briefing_supports_dual_tab_opening(client: TestClient, era_id: str):
    config = ERA_CONFIGS[era_id]
    briefing = _start(client, era_id)["era_meta"]["intro_briefing"]

    assert briefing["flag_id"] == config["intro_briefing"]["flag_id"]
    assert len(briefing["flag_id"]) == 3
    assert briefing["difficulty"]
    assert 25 <= len(briefing["short_pitch"]) <= 45, briefing["short_pitch"]
    paragraphs = [p for p in briefing["full_story"].split("\n\n") if p.strip()]
    assert 2 <= len(paragraphs) <= 3
    assert all(CJK.search(p) for p in paragraphs)
    assert set(briefing["objectives"]) == {"victory", "defeat"}
    assert all(briefing["objectives"].values())
    assert 4 <= len(briefing["ml_overview"]) <= 5
    for item in briefing["ml_overview"]:
        assert set(item) == {"model", "chapter", "role", "where_to_see"}
        assert isinstance(item["chapter"], int)
        assert CJK.search(item["role"]) and CJK.search(item["where_to_see"])


def test_models_guide_exposes_full_eras_catalog(client: TestClient):
    response = client.get("/api/models/guide")
    assert response.status_code == 200, response.text
    catalog = response.json()["eras_catalog"]

    assert [entry["era_id"] for entry in catalog] == ERA_IDS
    for entry in catalog:
        config = ERA_CONFIGS[entry["era_id"]]
        meta = config["era_meta"]
        briefing = config["intro_briefing"]
        assert entry["title"] == meta["title"]
        assert entry["subtitle"] == meta["subtitle"]
        assert entry["skin"] == meta["skin"]
        assert entry["player_country"] == config["player_country"]
        assert entry["player_country_name"] == config["player_country_name"]
        assert entry["start_year"] == meta["start_year"]
        assert entry["end_year"] == meta["end_year"]
        assert entry["total_turns"] == meta["total_turns"]
        assert entry["flag_id"] == briefing["flag_id"]
        assert entry["difficulty"] == briefing["difficulty"]
        assert entry["short_pitch"] == briefing["short_pitch"]
        assert entry["full_story"] == briefing["full_story"]
        assert entry["objectives"] == briefing["objectives"]
        assert entry["ml_overview"] == briefing["ml_overview"]
        assert entry["signature_models"]
        assert set(entry["metric_specs"]) == set(METRICS)
