"""后端通用引擎与 API 契约测试：覆盖 6 个接口、预算、外交、终局与真实模型路径。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from backend.engine import SimulationEngine
from backend.inference import ModelGateway
from backend.main import app, engine as api_engine
from backend.paths import get_resource_path

ERA_ID = "era3_imperial"
METRICS = ("economy", "military", "society", "diplomacy")


@pytest.fixture(autouse=True)
def reset_api_engine():
    api_engine.state = None
    yield
    api_engine.state = None


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _start(client: TestClient) -> dict:
    response = client.post("/api/era/start", json={"era_id": ERA_ID})
    assert response.status_code == 200, response.text
    return response.json()


def _era_config() -> dict:
    path = get_resource_path("backend/era_configs/era3.json")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# 真实 sklearn bundle fixture：按 CONTRACT.md 第 3 节构造全部键
# --------------------------------------------------------------------------
class _RecordingProba:
    def __init__(self, inner):
        self.inner = inner
        self.classes_ = inner.classes_
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        return self.inner.predict_proba(X)


class _RecordingRegressor:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return self.inner.predict(X)


@pytest.fixture(scope="module")
def trained_bundle(tmp_path_factory):
    config = _era_config()
    feature_names = config["feature_names"]
    rng = np.random.default_rng(42)
    n = 80
    X = rng.normal(50.0, 15.0, size=(n, len(feature_names)))
    score = 0.08 * X[:, 1] + 0.05 * X[:, 10] + 0.03 * X[:, 2] + rng.normal(0, 0.4, n)
    y = (score > np.median(score)).astype(int)
    assert len(set(y.tolist())) == 2

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    cabinet_models = {
        "linear_minister": LogisticRegression(max_iter=200).fit(Xs, y),
        "tree_minister": DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xs, y),
        "svm_minister": SVC(kernel="rbf", probability=True, random_state=0).fit(Xs, y),
        "neural_minister": MLPClassifier(
            hidden_layer_sizes=(6,), max_iter=80, random_state=0
        ).fit(Xs, y),
    }
    stacking_model = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=200)),
            ("dt", DecisionTreeClassifier(max_depth=3, random_state=0)),
            ("nb", GaussianNB()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ],
        final_estimator=LogisticRegression(max_iter=200),
        cv=3,
    ).fit(Xs, y)

    macro_targets = rng.normal(0.0, 2.0, size=(n, 4))
    macro_regressor = {
        metric: Ridge(alpha=1.0).fit(Xs, macro_targets[:, index])
        for index, metric in enumerate(METRICS)
    }

    war_risk_model = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))]
    ).fit(X, y)

    diff = rng.uniform(-0.25, 0.25, size=(n, 1))
    ratio = rng.uniform(0.3, 0.7, size=(n, 1))
    pair = np.hstack([diff, ratio])
    outcome_y = (diff[:, 0] > 0).astype(int)
    war_outcome_model = SVC(kernel="rbf", probability=True, random_state=0).fit(pair, outcome_y)

    event_bayes_model = GaussianNB().fit(Xs, y)
    cart_model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xs, y)
    lda_model = LinearDiscriminantAnalysis(n_components=1).fit(Xs, y)
    lda_threshold = float(np.mean(lda_model.transform(Xs)))
    kmeans_model = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Xs)
    gmm_model = GaussianMixture(n_components=2, random_state=0).fit(Xs)
    gmm_threshold = float(np.percentile(gmm_model.score_samples(Xs), 5))
    knn_model = NearestNeighbors(n_neighbors=3).fit(Xs)
    knn_reference = [
        {
            "country": "德意志帝国",
            "year": 1905 + index % 14,
            "label": "大战危机" if index % 2 else "和平演进",
            "features": {
                name: float(value) for name, value in zip(feature_names, row)
            },
        }
        for index, row in enumerate(X)
    ]

    bundle = {
        "era_id": ERA_ID,
        "feature_names": feature_names,
        "scaler": scaler,
        "cabinet_models": cabinet_models,
        "stacking_model": stacking_model,
        "macro_regressor": macro_regressor,
        "war_risk_model": war_risk_model,
        "war_outcome_model": war_outcome_model,
        "event_bayes_model": event_bayes_model,
        "cart_model": cart_model,
        "lda_model": lda_model,
        "lda_threshold": lda_threshold,
        "kmeans_model": kmeans_model,
        "cluster_labels": {
            0: "工业科技型",
            1: "均势守成型",
            2: "军国扩张型",
            3: "民生福利型",
        },
        "gmm_model": gmm_model,
        "gmm_threshold": gmm_threshold,
        "knn_model": knn_model,
        "knn_reference": knn_reference,
        "feature_importances": {
            name: round(float(value), 4)
            for name, value in zip(feature_names, np.linspace(0.2, 0.02, len(feature_names)))
        },
    }

    root = tmp_path_factory.mktemp("models")
    era_dir = root / ERA_ID
    era_dir.mkdir()
    joblib.dump(bundle, era_dir / "bundle.joblib")
    (era_dir / "metrics.json").write_text(
        json.dumps(
            {
                "era_id": ERA_ID,
                "dataset_summary": {"rows": n},
                "models": {
                    "war_risk_model": {"metrics": {"auc": 0.91}},
                    "stacking_model": {"metrics": {"f1": 0.84}},
                    "cart_model": {"metrics": {"accuracy": 0.8}},
                },
                "ccp_alpha_curve": [{"alpha": 0.0, "leaves": 7}, {"alpha": 0.02, "leaves": 4}],
                "backtest_summary": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return root, bundle, config


# --------------------------------------------------------------------------
# API 契约
# --------------------------------------------------------------------------
def test_start_era_contract(client: TestClient):
    data = _start(client)
    for field in (
        "current_turn",
        "year",
        "player_country",
        "state_metrics",
        "budget_limit",
        "diplomacy_points",
        "neighbors",
        "map_geojson_url",
        "era_id",
        "era_meta",
        "map_states",
        "history_series",
        "active_event",
    ):
        assert field in data
    assert data["era_id"] == ERA_ID
    assert data["player_country"] == "DEU"
    assert data["year"] == 1905
    assert data["current_turn"] == 1
    assert data["diplomacy_points"] == 3
    # v3 §3.2：`neighbors` 现在是**全部**领土政体的投影（不再只 4 个核心邻国）。
    neighbor_codes = {n["code"] for n in data["neighbors"]}
    assert {"GBR", "FRA", "RUS", "AUT"} <= neighbor_codes
    assert len(data["neighbors"]) >= 4
    assert "DEU" in neighbor_codes, "玩家自身也在注册表投影中"
    # 关系降序（注册表投影的排序契约）
    relations = [float(n["relation"]) for n in data["neighbors"]]
    assert relations == sorted(relations, reverse=True)
    # 每个领土政体都必须有可用性计算（全民外交）
    assert set(data["diplomacy_availability"]) >= neighbor_codes
    assert set(data["state_metrics"]) == set(METRICS)
    meta = data["era_meta"]
    assert meta["skin"] == "era3"
    assert meta["start_year"] == 1905 and meta["end_year"] == 1918
    assert meta["total_turns"] == 14
    assert meta["map_center"] == [51.0, 13.0]
    assert meta["map_zoom"] == 4
    assert meta["map_geojson_url"] == "/data/maps/world_1914.geojson"
    assert {slider["key"] for slider in meta["slider_defs"]} == {
        "mobilization",
        "navy_budget",
        "industry",
        "rd_arms",
        "tax",
    }
    assert meta["ml_badges"]
    assert "DEU" in data["map_states"]
    assert all(
        key in data["map_states"]["GBR"]
        for key in ("war_risk", "cluster_id", "cluster_label", "gmm_score", "is_anomaly", "svm_win_rate", "relation", "status")
    )
    assert data["model_status"]["fallback_mode"] is False
    assert data["model_status"]["model_status"] == "trained"
    assert data["history_series"][0]["year"] == 1905


def test_turn_preview_contract_and_budget(client: TestClient):
    _start(client)
    response = client.post("/api/turn/preview", json={"era_id": ERA_ID, "sliders": {}})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["cabinet_predictions"]) == {
        "linear_minister",
        "tree_minister",
        "svm_minister",
        "neural_minister",
    }
    for prediction in body["cabinet_predictions"].values():
        assert 0.0 <= prediction["war_risk"] <= 1.0
    assert 0.0 <= body["stacking_consensus"]["war_risk"] <= 1.0
    assert isinstance(body["gmm_anomaly_score"], float)
    assert isinstance(body["is_anomaly"], bool)
    assert body["budget_limit"] == 60.0
    assert body["budget_valid"] is True
    assert 0 < body["budget_used"] <= 60.0
    assert set(body["projected_deltas"]) == set(METRICS)
    assert 0.0 <= body["bayes_crisis_prob"] <= 1.0

    over = client.post(
        "/api/turn/preview",
        json={"era_id": ERA_ID, "sliders": {key: 100 for key in ("mobilization", "navy_budget", "industry", "rd_arms", "tax")}},
    )
    assert over.status_code == 200
    assert over.json()["budget_valid"] is False
    assert over.json()["budget_used"] > over.json()["budget_limit"]


def test_next_turn_rejects_budget_overrun(client: TestClient):
    _start(client)
    response = client.post(
        "/api/turn/next",
        json={
            "sliders": {key: 100 for key in ("mobilization", "navy_budget", "industry", "rd_arms", "tax")},
            "selected_event_option_id": None,
        },
    )
    assert response.status_code == 400
    assert "预算超限" in response.json()["detail"]


def test_diplomacy_actions_and_point_limit(client: TestClient):
    _start(client)
    # GBR 初始关系 -30，被 trade_pact 关系门槛（>= 0）拒绝且不扣点数
    gated = client.post(
        "/api/diplomacy/act", json={"target_country": "GBR", "action": "trade_pact"}
    )
    assert gated.status_code == 200, gated.text
    assert gated.json()["success"] is False
    assert gated.json()["remaining_points"] == 3

    improve = client.post(
        "/api/diplomacy/act", json={"target_country": "GBR", "action": "improve_relations"}
    )
    assert improve.status_code == 200, improve.text
    body = improve.json()
    for field in ("success", "remaining_points", "updated_relation", "updated_war_risk", "svm_win_rate"):
        assert field in body
    assert body["success"] is True
    assert body["remaining_points"] == 2
    assert body["updated_relation"] > -30
    assert 0.0 <= body["updated_war_risk"] <= 1.0
    assert body["diplomacy_status"] in {"同盟", "友好", "中立", "紧张", "敌对"}

    trade_aut = client.post(
        "/api/diplomacy/act",
        json={"target_country": "AUT", "action": "trade_pact"},
    )
    # v3 §3.2：AUT 开局与玩家有「两国同盟」条约，状态为 allied，
    # 因此商约被「已有商约或同盟」门槛拒绝且不扣点（历史行为已随注册表改变）。
    assert trade_aut.status_code == 200, trade_aut.text
    assert trade_aut.json()["success"] is False
    assert "已有商约或同盟" in trade_aut.json()["message"]
    assert trade_aut.json()["remaining_points"] == 2
    deter = client.post(
        "/api/diplomacy/act", json={"target_country": "RUS", "action": "deterrence"}
    )
    assert deter.json()["remaining_points"] == 1

    # 停战期对玩家生效（§3.3）：RUS 开局与玩家有互不侵犯条约 → 不可宣战。
    # 宣战需 2 点而此时只剩 1 点，因此先补满点数再验证停战门槛本身。
    # 先抬到存续红线之上：默认滑块 6 回合会触发崩溃终局，后续外交调用将 409。
    api_engine.state.metrics.update(
        {"economy": 60.0, "military": 60.0, "society": 60.0, "diplomacy": 60.0}
    )
    for _ in range(3):
        client.post("/api/turn/next", json={"sliders": {}, "selected_event_option_id": None})
    refilled = client.post(
        "/api/diplomacy/act", json={"target_country": "RUS", "action": "declare_war"}
    )
    assert refilled.status_code == 200, refilled.text
    assert refilled.json()["success"] is False
    assert "停战" in refilled.json()["message"] or "互不侵犯" in refilled.json()["message"]
    assert refilled.json()["remaining_points"] >= 3, "停战期宣战不得扣点"
    assert not any(
        w["enemy_code"] == "RUS" for w in refilled.json().get("active_wars") or []
    ), "停战期宣战不得开战"

    # v3 §3.3：外交点数**可累计**（+3/回合，上限 12），不再是每回合清零。
    # 3 回合不操作后应从 1 点涨到 10 点（1 + 3×3），且停战期内宣战不扣点。
    assert refilled.json()["remaining_points"] == 10, "停战期宣战不得扣点"

    # 累计上限 12：直接置 11 点推进 1 回合（+3 但封顶 12），再验证封顶与扣点。
    # 不再依赖「再活 3 回合」，只验证点数规则本身。
    api_engine.state.diplomacy_points = 11
    advanced = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    )
    assert advanced.status_code == 200, advanced.text
    assert advanced.json()["diplomacy_points"] == 12, "点数上限 12"
    capped = client.post(
        "/api/diplomacy/act", json={"target_country": "GBR", "action": "improve_relations"}
    )
    assert capped.json()["success"] is True
    assert capped.json()["remaining_points"] == 11, "点数上限 12，遣使修好扣 1"

    # 点数耗尽后返回 400
    for _ in range(11):
        client.post(
            "/api/diplomacy/act", json={"target_country": "GBR", "action": "improve_relations"}
        )
    over = client.post(
        "/api/diplomacy/act", json={"target_country": "GBR", "action": "improve_relations"}
    )
    assert over.status_code == 400
    assert "外交点数不足" in over.json()["detail"]


def test_declare_war_settlement(client: TestClient):
    _start(client)
    response = client.post(
        "/api/diplomacy/act", json={"target_country": "FRA", "action": "declare_war"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["war_result"] is not None
    assert body["war_result"]["method"] in {"rbf_svm", "heuristic_fallback"}
    assert body["war_result"]["winner"] in {"DEU", "FRA"}
    assert body["svm_win_rate"] == body["war_result"]["attacker_win_rate"]
    # 多回合动态战局：宣战不立即终局，进入 active_wars
    assert body["is_game_over"] is False
    assert body["victory_status"] == "ongoing"
    assert any(w["enemy_code"] == "FRA" for w in body["active_wars"])


@pytest.mark.slow
def test_full_14_turn_run_reaches_end_report(client: TestClient):
    start = _start(client)
    assert start["current_turn"] == 1
    triggered: list[str] = []
    body = start
    for _ in range(20):
        response = client.post(
            "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        if body["triggered_event"]:
            triggered.append(body["triggered_event"]["title"])
        if body["is_game_over"]:
            break
    assert 1 < body["current_turn"] <= 14
    assert body["is_game_over"] is True
    # Anti-AFK：默认滑块零外交挂机必然失败
    assert body["victory_status"] == "defeat"
    assert set(body["historical_diff"]) == set(METRICS)
    assert "波斯尼亚危机" in set(triggered)
    report = body["end_report"]
    assert report is not None
    assert {"summary", "counterfactual", "score", "grade", "average_deviation"} <= set(report)
    assert set(report["counterfactual"]) == set(METRICS)
    assert 0.0 <= report["score"] <= 100.0
    assert report["grade"] in {"S", "A", "B", "C", "D"}
    assert len(body["history_series"]) == body["current_turn"]
    assert len(body["map_states"]) >= 9


def test_event_option_selection_applies_pulses(client: TestClient):
    _start(client)
    for _ in range(3):
        body = client.post(
            "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
        ).json()
    assert body["triggered_event"]["title"] == "波斯尼亚危机"
    before = {n["code"]: n["relation"] for n in body["neighbors"]}
    response = client.post(
        "/api/turn/next",
        json={
            "sliders": {},
            "selected_event_option_id": "bosnia_international_conference",
        },
    )
    assert response.status_code == 200, response.text
    applied = response.json()
    assert applied["selected_event_option_id"] == "bosnia_international_conference"
    assert applied["applied_event_effects"]["relations"]["RUS"] == 10
    after = {n["code"]: n["relation"] for n in applied["neighbors"]}
    assert after["RUS"] > before["RUS"]
    assert applied["applied_event_effects"]["state"]["diplomacy"] == 5


def test_gmm_anomaly_penalty_and_dynamic_crisis(client: TestClient):
    start = _start(client)
    sliders = {
        "mobilization": 70,
        "navy_budget": 90,
        "industry": 20,
        "rd_arms": 0,
        "tax": 0,
    }
    preview = client.post("/api/turn/preview", json={"era_id": ERA_ID, "sliders": sliders})
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["is_anomaly"] is True
    assert body["gmm_penalty_warning"]
    # 新朝宽限：era3 第 1 回合判定异常但不施加惩罚/减半。
    assert body["anomaly_penalty_applied"] is False

    turned = client.post(
        "/api/turn/next", json={"sliders": sliders, "selected_event_option_id": None}
    )
    assert turned.status_code == 200, turned.text
    result = turned.json()
    assert result["anomaly_penalty_applied"] is False
    assert any("GMM" in line for line in result["turn_summary"])
    assert result["triggered_event"] is not None
    assert result["triggered_event"]["source"] in {"gmm_anomaly", "stacking_risk"}

    # 宽限结束后仍异常 → 第 2 回合真正施加异常惩罚（社会指标大幅下滑）。
    second = client.post(
        "/api/turn/next", json={"sliders": sliders, "selected_event_option_id": None}
    )
    assert second.status_code == 200, second.text
    second_result = second.json()
    assert second_result["anomaly_penalty_applied"] is True
    assert second_result["state_metrics"]["society"] < start["state_metrics"]["society"] - 5


def test_xray_endpoint(client: TestClient):
    _start(client)
    client.post("/api/turn/next", json={"sliders": {}, "selected_event_option_id": None})
    response = client.get("/api/turn/xray")
    assert response.status_code == 200, response.text
    body = response.json()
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
    ):
        assert field in body
    projection = body["lda_projection"]
    assert {"x", "y", "boundary_status", "boundary_x", "safe_points", "crisis_points"} <= set(projection)
    assert projection["boundary_status"] in {"safe", "crisis"}
    assert isinstance(body["cart_verdict"], str) and body["cart_verdict"]
    assert len(body["knn_matches"]) == 3
    assert body["feature_importances"]
    assert "DEU" in body["cluster_assignments"]
    assert body["cluster_assignments"]["DEU"]["cluster_label"]


def test_models_guide_endpoint(client: TestClient):
    response = client.get("/api/models/guide")
    assert response.status_code == 200, response.text
    body = response.json()
    chapters = body["chapters"]
    assert [chapter["chapter"] for chapter in chapters] == list(range(3, 11))
    for chapter in chapters:
        assert {"chapter", "model_type", "role", "math_summary", "metrics"} <= set(chapter)
        assert chapter["era_bindings"]
        assert any(binding["era_id"] == ERA_ID for binding in chapter["era_bindings"])
        assert "ccp_alpha_curve" in chapter
    assert body["model_status"][ERA_ID]["fallback_mode"] is False
    assert body["model_status"][ERA_ID]["model_status"] == "trained"


# --------------------------------------------------------------------------
# 真实 bundle：必须走 sklearn，禁止启发式替代
# --------------------------------------------------------------------------
def test_gateway_uses_loaded_sklearn_bundle(trained_bundle):
    root, bundle, config = trained_bundle
    gateway = ModelGateway(ERA_ID, config, models_root=root)
    assert gateway.fallback_mode is False
    assert gateway.model_status == "trained"
    assert gateway.metadata()["source"] == "sklearn_bundle"

    state = dict(config["initial_state"])
    sliders = {item["key"]: item["default"] for item in config["sliders"]}
    neighbors = [
        {
            "code": item["code"],
            "relation": item["initial_relation"],
            "cinc": item["cinc"],
        }
        for item in config["neighbors"]
    ]

    cabinet_recorder = _RecordingProba(bundle["cabinet_models"]["linear_minister"])
    gateway.bundle["cabinet_models"]["linear_minister"] = cabinet_recorder
    prediction = gateway.predict_cabinet_and_stacking(state, sliders, neighbors)
    assert cabinet_recorder.calls == 1
    assert set(prediction["cabinet_predictions"]) == {
        "linear_minister",
        "tree_minister",
        "svm_minister",
        "neural_minister",
    }
    assert 0.0 <= prediction["stacking_consensus"]["war_risk"] <= 1.0
    assert isinstance(prediction["is_anomaly"], bool)

    macro_recorder = _RecordingRegressor(bundle["macro_regressor"]["economy"])
    gateway.bundle["macro_regressor"]["economy"] = macro_recorder
    deltas = gateway.predict_macro_step(state, sliders, neighbors)
    assert macro_recorder.calls == 1
    assert set(deltas) == set(METRICS)

    risk = gateway.predict_war_risk(state, sliders, neighbors, target=neighbors[0])
    assert risk["method"] == "logistic_regression"
    assert risk["attributions"]
    assert risk["coefficients"]

    outcome = gateway.predict_war_outcome(0.2, 0.1)
    assert outcome["method"] == "rbf_svm"
    assert 0.0 <= outcome["attacker_win_rate"] <= 1.0

    xray = gateway.get_xray_payload(state, sliders, neighbors)
    assert xray["lda_projection"]["boundary_status"] in {"safe", "crisis"}
    assert xray["cart_path"], "真实 CART 必须遍历 tree_ 决策路径"
    assert "史官" in xray["cart_verdict"]
    assert len(xray["knn_matches"]) == 3
    assert xray["feature_importances"]
    assert xray["lda_projection"]["safe_points"] or xray["lda_projection"]["crisis_points"]

    clusters = gateway.get_cluster_assignments(state, sliders, neighbors)
    assert "DEU" in clusters and "GBR" in clusters
    assert clusters["DEU"]["cluster_label"]
    assert isinstance(clusters["DEU"]["cluster_id"], int)


def test_engine_consumes_real_gateway(trained_bundle):
    root, _bundle, config = trained_bundle
    gateway = ModelGateway(ERA_ID, config, models_root=root)

    def factory(_era_id, _config):
        return gateway

    engine = SimulationEngine(models_root=root, gateway_factory=factory)
    start = engine.start_era(ERA_ID)
    assert start["model_status"]["fallback_mode"] is False
    assert start["map_states"]["DEU"]["cluster_label"]
    preview = engine.preview_turn(ERA_ID, {})
    assert preview["model_status"]["fallback_mode"] is False
    assert preview["model_status"]["metrics_available"] is True


ALL_ERAS = ["era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern"]


@pytest.mark.parametrize("era_id", ALL_ERAS)
def test_polities_endpoints_cover_every_polity(client: TestClient, era_id: str):
    """`/api/polities` 必须对四个时代都返回 200，且覆盖注册表里的每个政体。

    回归：`get_polities` 曾对不在 `state.neighbors` 里的政体直接调
    `neighbor.get(...)`。`neighbors` 只含**领土**政体，era4 的 IMF / EUU 等
    非领土组织不在其中 → `AttributeError` → `GET /api/polities` 稳定 500
    （其余三个时代因为政体恰好全在 neighbors 里而侥幸通过）。
    """
    start = client.post("/api/era/start", json={"era_id": era_id}).json()
    response = client.get("/api/polities")
    assert response.status_code == 200, response.text
    body = response.json()
    codes = {p["code"] for p in body["polities"]}
    assert codes == set(api_engine.state.polities), f"{era_id} 政体集合不一致"
    assert len(codes) > 1

    non_territorial = [p["code"] for p in body["polities"] if not p["is_territorial"]]
    if non_territorial:
        # 非领土政体必须在详情端点也能取到，且不因缺少 neighbor 条目报错
        detail = client.get(f"/api/polities/{non_territorial[0]}")
        assert detail.status_code == 200, detail.text
        assert detail.json()["polity"]["is_territorial"] is False
    # 每个政体都带外交可用性口径（领土政体必有，非领土可为空）
    for polity in body["polities"]:
        assert isinstance(polity["action_availability"], dict)
        if polity["is_territorial"]:
            assert polity["action_availability"], f"{era_id}/{polity['code']} 缺少外交可用性"
