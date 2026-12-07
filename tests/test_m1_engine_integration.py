"""Milestone 1 引擎集成端到端测试：稳定度 / 外交声誉 / 多国容器 / 号召盟友 v2。

覆盖：
1. 五类响应（start / preview / diplomacy / regime / next）统一暴露 v2 载荷；
2. `next_turn` 真实推进稳定度，且 `s=+3.0` 与 `s=-3.0` 对四维指标呈严格反向极性；
3. 终局稳定度门限：四维达标但 `stability < min_stability` 仍判败，回升后判胜；
4. `war_call_ally` 0 外交点、多盟友逐国结算、低胜率好感消耗绝对值更大；
5. 低胜算拒战：撕毁同盟、双向关系 -25、拒绝方稳定度/声誉与发起方声誉惩罚。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.engine import SimulationEngine  # noqa: E402
from backend.inference import METRIC_KEYS  # noqa: E402
from backend.main import app, engine as api_engine  # noqa: E402

ERA_ID = "era3_imperial"
PLAYER_CODE = "DEU"
V2_KEYS = (
    "stability",
    "stability_score",
    "stability_tier",
    "reputation",
    "countries",
    "call_results",
)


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


def _assert_v2_payload(body: dict, *, label: str) -> None:
    missing = [key for key in V2_KEYS if key not in body]
    assert not missing, f"{label} 缺少 v2 字段：{missing}"
    assert -3.0 <= float(body["stability"]) <= 3.0, f"{label} stability 越界"
    assert 0.0 <= float(body["stability_score"]) <= 100.0, f"{label} stability_score 越界"
    assert isinstance(body["stability_tier"], str) and body["stability_tier"]
    assert 0.0 <= float(body["reputation"]) <= 100.0, f"{label} reputation 越界"
    countries = body["countries"]
    assert isinstance(countries, dict) and PLAYER_CODE in countries, f"{label} 缺少玩家国档案"
    for code, entry in countries.items():
        assert isinstance(entry, dict), f"{label} countries[{code}] 非字典"
        assert "id" in entry and "metrics" in entry
    assert isinstance(body["call_results"], list), f"{label} call_results 非列表"


def _set_allies(codes: list[str], relation: float, status: str = "allied") -> None:
    state = api_engine.state
    for neighbor in state.neighbors:
        if str(neighbor["code"]) in codes:
            neighbor["status"] = status
            neighbor["relation"] = float(relation)
    api_engine._sync_countries_state(state)


def _declare_war(client: TestClient, target: str = "FRA") -> dict:
    response = client.post(
        "/api/diplomacy/act", json={"target_country": target, "action": "declare_war"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True, body["message"]
    return body


# --------------------------------------------------------------------------
# 1. 五类端点均携带 v2 载荷
# --------------------------------------------------------------------------
def test_v2_fields_present_across_all_five_endpoints(client: TestClient):
    start = _start(client)
    _assert_v2_payload(start, label="/api/era/start")

    preview = client.post(
        "/api/turn/preview", json={"era_id": ERA_ID, "sliders": {}}
    )
    assert preview.status_code == 200, preview.text
    _assert_v2_payload(preview.json(), label="/api/turn/preview")

    diplomacy = client.post(
        "/api/diplomacy/act",
        json={"target_country": "AUT", "action": "improve_relations"},
    )
    assert diplomacy.status_code == 200, diplomacy.text
    _assert_v2_payload(diplomacy.json(), label="/api/diplomacy/act")

    regime = client.post(
        "/api/regime/act", json={"action": "germany_imperial_decree"}
    )
    assert regime.status_code == 200, regime.text
    _assert_v2_payload(regime.json(), label="/api/regime/act")

    nxt = client.post(
        "/api/turn/next", json={"sliders": {}, "selected_event_option_id": None}
    )
    assert nxt.status_code == 200, nxt.text
    _assert_v2_payload(nxt.json(), label="/api/turn/next")


# --------------------------------------------------------------------------
# 2. 稳定度演进 + 正负极性严格反向
# --------------------------------------------------------------------------
def test_stability_evolution_and_reverse_polarity():
    engine = SimulationEngine()
    engine.start_era(ERA_ID)
    state = engine.state
    assert state.stability == pytest.approx(0.0, abs=1e-9)

    # next_turn 真实推进稳定度（向 0 均值回归）：把政体仪表与滑块都调到中性 50，
    # 隔离掉 regime_meter=62 叠加默认滑块带来的正向推力。
    neutral_sliders = {
        str(slider["key"]): 50.0 for slider in state.config.get("sliders") or []
    }
    state.stability = 1.0
    state.regime_state["meter_value"] = 50.0
    advanced = engine.next_turn(neutral_sliders, None)
    assert advanced["stability"] == pytest.approx(state.stability, abs=1e-6)
    assert state.stability < 1.0, "稳定度应向 0 均值回归而非停滞"

    # 同一状态仅改变 s，四维投影增量必须严格满足 delta(+3) > delta(-3)
    polarity = SimulationEngine()
    polarity.start_era(ERA_ID)
    polarity.state.stability = 3.0
    plus = polarity.preview_turn(ERA_ID, {})["projected_deltas"]
    polarity.state.stability = -3.0
    minus = polarity.preview_turn(ERA_ID, {})["projected_deltas"]
    for metric in METRIC_KEYS:
        assert plus[metric] > minus[metric], (
            f"{metric} 未呈反向极性：s=+3 → {plus[metric]}, s=-3 → {minus[metric]}"
        )


# --------------------------------------------------------------------------
# 3. 终局稳定度门限
# --------------------------------------------------------------------------
def test_min_stability_final_turn_defeat_gate():
    engine = SimulationEngine()
    engine.start_era(ERA_ID)
    state = engine.state
    total_turns = int(state.config["era_meta"]["total_turns"])
    state.current_turn = total_turns
    for metric in METRIC_KEYS:
        state.metrics[metric] = 100.0

    min_stability = float(state.config["min_stability"])
    state.stability = min_stability - 0.5
    engine._end_check(state)
    assert state.game_over is True
    assert state.victory_status == "defeat"
    assert state.end_report is not None
    assert "稳定度" in state.end_report["reason"]

    # 复原后把稳定度抬回门限之上：四维均达标应判胜
    state.game_over = False
    state.victory_status = "ongoing"
    state.end_report = None
    state.stability = min_stability + 0.5
    for metric in METRIC_KEYS:
        state.metrics[metric] = 100.0
    engine._end_check(state)
    assert state.game_over is True
    assert state.victory_status == "victory"


# --------------------------------------------------------------------------
# 4. 号召盟友：0 外交点 + 多盟友 + 低胜率好感消耗更大
# --------------------------------------------------------------------------
def test_call_to_arms_zero_cost_multi_ally_and_win_rate_relation_cost(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _force_win_rate(win_rate: float) -> None:
        # act_diplomacy 入口会重算 _war_outcome_for 并覆写 war["svm_win_rate"]，
        # 必须从该入口固定胜率才能对比好感消耗。
        monkeypatch.setattr(
            api_engine,
            "_war_outcome_for",
            lambda *args, **kwargs: {
                "attacker_win_rate": win_rate,
                "defender_win_rate": round(1.0 - win_rate, 4),
                "method": "rbf_svm",
            },
        )

    _start(client)
    _set_allies(["AUT", "RUS"], relation=90.0)
    api_engine.state.diplomacy_points = 10

    _declare_war(client)
    _force_win_rate(0.92)  # 高胜率：两位盟友均应履约

    before_points = api_engine.state.diplomacy_points
    call = client.post(
        "/api/diplomacy/act",
        json={
            "target_country": "FRA",
            "action": "war_call_ally",
            "ally_ids": ["AUT", "RUS"],
        },
    )
    assert call.status_code == 200, call.text
    body = call.json()
    assert body["success"] is True, body["message"]
    # 0 外交点消耗
    assert body["remaining_points"] == before_points
    # 两位盟友逐国结算
    results = body["call_results"]
    assert len(results) == 2
    assert {r["ally"] for r in results} == {"AUT", "RUS"}
    assert all(r["accepted"] is True for r in results)
    called = body["active_wars"][0]["allies_called"]
    assert set(called) == {"AUT", "RUS"}

    def _relation_cost(win_rate: float) -> float:
        api_engine.state = None
        _start(client)
        _set_allies(["AUT"], relation=90.0)
        api_engine.state.diplomacy_points = 5
        _declare_war(client)
        _force_win_rate(win_rate)
        pts_after_war = api_engine.state.diplomacy_points
        res = client.post(
            "/api/diplomacy/act",
            json={
                "target_country": "FRA",
                "action": "war_call_ally",
                "ally_ids": ["AUT"],
            },
        ).json()
        assert res["success"] is True, res["message"]
        # 宣战扣 2，号召盟友 0 → 点数不变
        assert res["remaining_points"] == pts_after_war
        entry = res["call_results"][0]
        assert entry["accepted"] is True
        return abs(float(entry["relation_delta"]))

    low_cost = _relation_cost(0.35)
    high_cost = _relation_cost(0.92)
    assert low_cost > high_cost, (
        f"低胜率好感消耗应更大：低胜率 {low_cost} vs 高胜率 {high_cost}"
    )


# --------------------------------------------------------------------------
# 5. 拒战撕盟与惩罚
# --------------------------------------------------------------------------
def test_call_to_arms_refusal_breaks_alliance_and_applies_penalties(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    _start(client)
    state = api_engine.state
    _set_allies(["AUT"], relation=-40.0)
    state.diplomacy_points = 10

    player_reputation_before = float(state.reputation)
    ally_stability_before = float(state.countries["AUT"]["stability"])
    ally_reputation_before = float(state.countries["AUT"]["reputation"])
    relation_before = float(state.relations[PLAYER_CODE]["AUT"])

    _declare_war(client)
    # 胜算不足 → 必然拒战（固定 act_diplomacy 入口的胜率重算）
    monkeypatch.setattr(
        api_engine,
        "_war_outcome_for",
        lambda *args, **kwargs: {
            "attacker_win_rate": 0.15,
            "defender_win_rate": 0.85,
            "method": "rbf_svm",
        },
    )

    response = client.post(
        "/api/diplomacy/act",
        json={
            "target_country": "FRA",
            "action": "war_call_ally",
            "ally_ids": ["AUT"],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True, body["message"]

    results = body["call_results"]
    assert len(results) == 1
    refusal = results[0]
    assert refusal["accepted"] is False
    assert refusal["alliance_broken"] is True
    assert refusal["relation_delta"] == pytest.approx(-25.0)
    assert refusal["refuser_stability_delta"] == pytest.approx(-0.75)
    assert refusal["refuser_reputation_delta"] == pytest.approx(-8.0)

    # 同盟确实被撕毁
    assert "AUT" not in body["active_wars"][0]["allies_called"]
    assert body["countries"]["AUT"]["status"] == "active"
    # 双向关系 -25
    aut_neighbor = next(n for n in body["neighbors"] if n["code"] == "AUT")
    assert aut_neighbor["relation"] == pytest.approx(relation_before - 25.0, abs=0.01)
    assert state.relations[PLAYER_CODE]["AUT"] == pytest.approx(
        relation_before - 25.0, abs=0.01
    )
    assert state.relations["AUT"][PLAYER_CODE] == pytest.approx(
        relation_before - 25.0, abs=0.01
    )
    # 拒绝方：稳定度 -0.75 / 声誉 -8
    assert body["countries"]["AUT"]["stability"] == pytest.approx(
        ally_stability_before - 0.75, abs=1e-4
    )
    assert body["countries"]["AUT"]["reputation"] == pytest.approx(
        ally_reputation_before - 8.0, abs=1e-4
    )
    # 发起方声誉 -2
    assert body["reputation"] == pytest.approx(player_reputation_before - 2.0, abs=1e-4)
    # 保留既有拒战播报
    assert any(
        "撕毁" in str(dispatch.get("title", ""))
        or "拒战" in str(dispatch.get("title", ""))
        for dispatch in body["world_dispatches"]
    )
