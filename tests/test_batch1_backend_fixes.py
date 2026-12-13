"""第 1 批后端修复回归测试（正确性 / 并发锁 / 性能热点 / 响应瘦身）。

覆盖：
1. 省份动作权限与战争门控 + 同省同回合冷却；
2. 附庸朝贡 NaN 防护、限幅与按 ``actual_delta`` 结算忠诚；
3. 属国 / 殖民地 / HRE 动作带锁且同步刷新 ``map_states``；
4. 批量 war_risk 推理与单行结果误差 < 1e-9；
5. ``era4_modern`` ``preview_turn`` 序列化体积 < 50 KB；
6. ``polities`` 与 ``subjects`` 的动作成本单一真源。
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend import polities as P  # noqa: E402
from backend import subjects as S  # noqa: E402
from backend.engine import EngineError, SimulationEngine  # noqa: E402
from backend.province_actions import act_province  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. 省份动作：权限 / 交战门控 / 冷却
# --------------------------------------------------------------------------- #
def _province_state() -> SimpleNamespace:
    provinces = {
        "P_FOREIGN": {
            "province_id": "P_FOREIGN",
            "display_name": "他国省",
            "owner_id": "BBB",
            "controller_id": "BBB",
            "development": 10.0,
            "fort_level": 1,
            "manpower": 5.0,
            "production": 5.0,
            "unrest": 10.0,
            "occupation_progress": 0.0,
        },
        "P_ENEMY": {
            "province_id": "P_ENEMY",
            "display_name": "敌控省",
            "owner_id": "BBB",
            "controller_id": "BBB",
            "development": 10.0,
            "fort_level": 1,
            "manpower": 5.0,
            "production": 5.0,
            "unrest": 10.0,
            "occupation_progress": 0.0,
        },
    }
    return SimpleNamespace(
        config={
            "player_country": "PLAYER",
            "feature_flags": {"phase2_enabled": True},
        },
        provinces=provinces,
        countries={"PLAYER": {}, "BBB": {}},
        metrics={"economy": 50.0},
        current_turn=5,
    )


def test_province_actions_require_player_control() -> None:
    state = _province_state()
    for action in ("develop_invest", "fortify"):
        with pytest.raises(EngineError) as excinfo:
            act_province(state, "P_FOREIGN", action)
        assert excinfo.value.status_code == 403
    # 被拒绝时不得修改省份 / 经济
    assert state.provinces["P_FOREIGN"]["fort_level"] == 1
    assert state.metrics["economy"] == 50.0


def test_assault_requires_active_war_and_cooldown() -> None:
    state = _province_state()
    # 和平态：400
    with pytest.raises(EngineError) as excinfo:
        act_province(state, "P_ENEMY", "assault")
    assert excinfo.value.status_code == 400
    assert "交战" in excinfo.value.message

    # 宣战（兼容投影）后允许强攻
    state.active_wars = {
        "BBB": {
            "status": "active",
            "attackers": ["PLAYER"],
            "defenders": ["BBB"],
        }
    }
    result = act_province(state, "P_ENEMY", "assault")
    assert result["success"] is True
    assert float(state.provinces["P_ENEMY"]["occupation_progress"]) > 0.0

    # 同省同回合第二次：冷却 400
    with pytest.raises(EngineError) as excinfo:
        act_province(state, "P_ENEMY", "assault")
    assert excinfo.value.status_code == 400
    assert "已强攻" in excinfo.value.message

    # 下一回合可再次强攻
    state.current_turn += 1
    assert act_province(state, "P_ENEMY", "assault")["success"] is True


def test_assault_rejects_same_side_province_in_war() -> None:
    state = _province_state()
    state.provinces["P_ALLY"] = {
        "province_id": "P_ALLY",
        "display_name": "盟友省",
        "owner_id": "CCC",
        "controller_id": "CCC",
        "occupation_progress": 0.0,
    }
    state.active_wars = {
        "BBB": {
            "status": "active",
            "attackers": ["PLAYER", "CCC"],
            "defenders": ["BBB"],
        }
    }
    with pytest.raises(EngineError) as excinfo:
        act_province(state, "P_ALLY", "assault")
    assert excinfo.value.status_code == 400


# --------------------------------------------------------------------------- #
# 2. 朝贡：NaN / 限幅 / actual_delta
# --------------------------------------------------------------------------- #
def _subject_state(tribute: float = 30.0, loyalty: float = 60.0) -> dict:
    return {
        "config": {"player_country": "PLAYER"},
        "current_turn": 3,
        "diplomacy_points": 8,
        "subjects": {
            "CHIOS": {
                "code": "CHIOS",
                "display_name": "希俄斯",
                "overlord": "PLAYER",
                "type": "vassal",
                "loyalty": loyalty,
                "tribute_rate": tribute,
                "troops_available": True,
                "history": [],
            }
        },
    }


@pytest.mark.parametrize("delta", [float("nan"), float("inf"), float("-inf")])
def test_adjust_tribute_rejects_non_finite(delta: float) -> None:
    state = _subject_state()
    before = copy.deepcopy(state["subjects"]["CHIOS"])
    with pytest.raises(EngineError) as excinfo:
        S.act_subject(state, "CHIOS", "adjust_tribute", {"delta": delta})
    assert excinfo.value.status_code == 400
    assert state["subjects"]["CHIOS"] == before
    assert state["diplomacy_points"] == 8


def test_adjust_tribute_clamps_delta_and_settles_actual_delta() -> None:
    state = _subject_state()
    # delta=+100 → 限幅 +20：30 → 50，忠诚 -12
    result = S.act_subject(state, "CHIOS", "adjust_tribute", {"delta": 100.0})
    assert result["success"] is True
    subject = state["subjects"]["CHIOS"]
    assert subject["tribute_rate"] == pytest.approx(50.0)
    assert subject["loyalty"] == pytest.approx(60.0 - 20.0 * 0.6)
    assert result["applied"]["actual_delta"] == pytest.approx(20.0)

    # delta=-100 → 限幅 -20：50 → 30，忠诚 +12
    result = S.act_subject(state, "CHIOS", "adjust_tribute", {"delta": -100.0})
    assert result["applied"]["actual_delta"] == pytest.approx(-20.0)
    assert subject["tribute_rate"] == pytest.approx(30.0)
    assert subject["loyalty"] == pytest.approx(48.0 + 12.0)


def test_adjust_tribute_zero_rate_cannot_farm_loyalty() -> None:
    state = _subject_state(tribute=0.0, loyalty=50.0)
    result = S.act_subject(state, "CHIOS", "adjust_tribute", {"delta": -20.0})
    assert result["success"] is True
    subject = state["subjects"]["CHIOS"]
    assert subject["tribute_rate"] == pytest.approx(0.0)
    assert subject["loyalty"] == pytest.approx(50.0)
    assert result["applied"]["actual_delta"] == pytest.approx(0.0)


def test_subjects_clamp_rejects_nan() -> None:
    assert S._clamp(float("nan")) == 0.0
    assert S._clamp(float("inf"), 0.0, 100.0) == 0.0
    assert math.isfinite(S._clamp(float("-inf"), 0.0, 100.0))


# --------------------------------------------------------------------------- #
# 3. 引擎动作带锁 + map_states 同步刷新
# --------------------------------------------------------------------------- #
def test_engine_mutating_actions_are_locked() -> None:
    for name in (
        "act_subject_action",
        "act_colony_action",
        "transfer_hre_emperor",
        "load_era_config",
    ):
        method = getattr(SimulationEngine, name)
        assert getattr(method, "__wrapped__", None) is not None, f"{name} 缺少 @_locked"


def test_subject_and_colony_actions_refresh_map_states(monkeypatch) -> None:
    eng = SimulationEngine()
    start = eng.start_era("era1_ancient")
    assert start["map_states"]
    player = eng.state.config["player_country"]
    subject_code = next(
        code
        for code, subject in eng.state.subjects.items()
        if str(subject.get("overlord")) == player
    )
    eng.state.diplomacy_points = 12

    calls = {"n": 0}
    original = eng._build_map_states

    def _spy(state):
        calls["n"] += 1
        return original(state)

    monkeypatch.setattr(eng, "_build_map_states", _spy)
    result = eng.act_subject_action(subject_code, "send_advisor")
    assert result["success"] is True
    assert calls["n"] >= 1, "属国动作成功后必须重建 map_states"
    assert eng.state.map_states

    # 殖民地动作（era3 有 88 个殖民地）
    eng2 = SimulationEngine()
    eng2.start_era("era3_imperial")
    player2 = eng2.state.config["player_country"]
    colony_id = next(
        cid
        for cid, colony in eng2.state.colonies.items()
        if str(colony.get("owner")) == player2
    )
    eng2.state.diplomacy_points = 12
    calls["n"] = 0
    original2 = eng2._build_map_states

    def _spy2(state):
        calls["n"] += 1
        return original2(state)

    monkeypatch.setattr(eng2, "_build_map_states", _spy2)
    colony_result = eng2.act_colony_action(colony_id, "invest_colony")
    assert colony_result["success"] is True
    assert calls["n"] >= 1, "殖民地动作成功后必须重建 map_states"
    assert eng2.state.map_states


# --------------------------------------------------------------------------- #
# 4. 批量 war_risk 推理一致性
# --------------------------------------------------------------------------- #
def test_batch_war_risk_matches_single_row() -> None:
    eng = SimulationEngine()
    eng.start_era("era4_modern")
    state = eng.state
    gateway = state.gateway
    assert gateway.fallback_mode is False
    neighbors = state.neighbors
    assert len(neighbors) > 1

    batch = gateway.predict_war_risk_pairs_batch(
        state.metrics, state.sliders, neighbors
    )
    assert len(batch) == len(neighbors)
    for index, neighbor in enumerate(neighbors):
        single = gateway.predict_war_risk_pair(
            state.metrics, state.sliders, neighbors, neighbor
        )
        for batch_value, single_value in zip(batch[index], single):
            assert abs(float(batch_value) - float(single_value)) < 1e-9

    # 空集合安全
    assert gateway.predict_war_risk_pairs_batch(state.metrics, state.sliders, []) == []


# --------------------------------------------------------------------------- #
# 5. preview_turn 瘦身
# --------------------------------------------------------------------------- #
def test_era4_preview_payload_is_slim() -> None:
    eng = SimulationEngine()
    eng.start_era("era4_modern")
    preview = eng.preview_turn("era4_modern", {})
    payload = json.dumps(preview, ensure_ascii=False, default=str).encode("utf-8")
    assert len(payload) < 50 * 1024, f"preview 体积 {len(payload) / 1024:.1f} KB ≥ 50 KB"

    # 必要字段仍在
    for key in (
        "cabinet_predictions",
        "stacking_consensus",
        "projected_deltas",
        "budget_used",
        "budget_valid",
        "stability",
        "stability_score",
        "stability_tier",
        "reputation",
        "countries",
    ):
        assert key in preview
    # 大载荷不随预览下发
    for key in ("brewing_situations", "subjects", "colonies", "wars"):
        assert key not in preview
    for entry in preview["countries"].values():
        assert "id" in entry and "metrics" in entry
        assert "provinces" not in entry
        assert "action_availability" not in entry


def test_countries_response_deduplicates_action_availability() -> None:
    eng = SimulationEngine()
    eng.start_era("era4_modern")
    # 内部 countries 保留 action_availability（供 `get_polities` 等内部读取）
    available = [
        code
        for code, entry in eng.state.countries.items()
        if isinstance(entry, dict) and "action_availability" in entry
    ]
    assert available, "夹具要求 countries 上存在 action_availability"
    response_countries = SimulationEngine._countries_response(eng.state)
    assert all(
        "action_availability" not in entry
        for entry in response_countries.values()
        if isinstance(entry, dict)
    )
    # 顶层 diplomacy_availability 与 neighbors 仍各保留一份（前端读取口径）
    assert eng.state.diplomacy_availability
    next_body = eng.next_turn({}, None)
    assert any(
        "action_availability" in neighbor for neighbor in next_body["neighbors"]
    )


# --------------------------------------------------------------------------- #
# 6. 动作成本单一真源
# --------------------------------------------------------------------------- #
def test_polities_reuses_subject_action_costs() -> None:
    assert P.DIPLOMACY_ACTION_COSTS_V3["levy_subject_troops"] == int(
        S.SUBJECT_ACTIONS["levy_subject_troops"]["cost"]
    )
    assert P.DIPLOMACY_ACTION_COSTS_V3["release_subject"] == int(
        S.SUBJECT_ACTIONS["release_subject"]["cost"]
    )
    assert P.NEW_DIPLOMACY_ACTIONS["levy_subject_troops"]["cost"] == int(
        S.SUBJECT_ACTIONS["levy_subject_troops"]["cost"]
    )
    assert P.NEW_DIPLOMACY_ACTIONS["release_subject"]["cost"] == int(
        S.SUBJECT_ACTIONS["release_subject"]["cost"]
    )
    # 别名动作（annex_subject ↔ depose_subject、demand_tribute ↔ requisition_tribute）
    assert P.subject_action_cost("annex_subject") == int(
        S.SUBJECT_ACTIONS["depose_subject"]["cost"]
    )
    assert P.subject_action_cost("demand_tribute") == int(
        S.SUBJECT_ACTIONS["requisition_tribute"]["cost"]
    )
    for action in S.COLONY_ACTIONS:
        assert P.subject_action_cost(action) == int(S.COLONY_ACTIONS[action]["cost"])
