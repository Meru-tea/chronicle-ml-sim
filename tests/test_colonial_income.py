"""动态殖民收入测试：归属/控制过滤、战时行政、成员修剪与非玩家宗主。"""

from __future__ import annotations

import pytest

from backend import subjects as S


def _state(*, owner="VEN", controller="VEN", colony_owner="VEN", production=100.0):
    return {
        "config": {"player_country": "VEN"},
        "current_turn": 1,
        "provinces": {
            "P1": {
                "province_id": "P1",
                "owner_id": owner,
                "controller_id": controller,
                "production": production,
            }
        },
        "countries": {
            "VEN": {"metrics": {"economy": 50.0, "military": 50.0}},
            "FRA": {"metrics": {"economy": 50.0, "military": 50.0}},
        },
        "subjects": {},
        "colonies": {
            "COL1": {
                "colony_id": "COL1",
                "owner": colony_owner,
                "provinces": ["P1"],
                "loyalty": 80.0,
                "investment": 0.0,
                "independence_progress": 0.0,
                "active": True,
            }
        },
        "relations": {},
        "metrics": {"economy": 50.0, "military": 50.0, "society": 50.0, "diplomacy": 50.0},
        "diplomacy_points": 3,
    }


def test_unoccupied_colony_produces_income_for_overlord() -> None:
    state = _state()
    income = S.subject_income(state)
    # 100 * (0.5 + 0/200) / 20 = 2.5
    assert income["economy"] == pytest.approx(2.5)
    assert income["per_subject"]["COL1"]["economy"] == pytest.approx(2.5)


def test_occupied_province_gives_zero_to_overlord_and_half_to_controller() -> None:
    state = _state(controller="FRA")
    income = S.subject_income(state)
    assert income["economy"] == pytest.approx(0.0)
    assert income["per_subject"]["COL1"]["economy"] == pytest.approx(0.0)

    war_admin = S.war_administration_income(state)
    assert war_admin["FRA"]["economy"] == pytest.approx(1.25)
    assert war_admin["FRA"]["per_colony"]["COL1"] == pytest.approx(1.25)

    # 仅被占领（未割让）时殖民地仍在册且 active。
    S.prune_colony_membership(state)
    assert state["colonies"]["COL1"]["provinces"] == ["P1"]
    assert state["colonies"]["COL1"]["active"] is True


def test_prune_after_owner_change_reduces_income_and_marks_empty_inactive() -> None:
    state = _state(production=60.0)
    state["provinces"]["P2"] = {
        "province_id": "P2",
        "owner_id": "VEN",
        "controller_id": "VEN",
        "production": 60.0,
    }
    state["colonies"]["COL1"]["provinces"] = ["P1", "P2"]
    assert S.subject_income(state)["economy"] == pytest.approx(3.0)

    state["provinces"]["P1"]["owner_id"] = "FRA"
    state["provinces"]["P1"]["controller_id"] = "FRA"
    S.prune_colony_membership(state)
    assert state["colonies"]["COL1"]["provinces"] == ["P2"]
    assert state["colonies"]["COL1"]["active"] is True
    assert S.subject_income(state)["economy"] == pytest.approx(1.5)

    state["provinces"]["P2"]["owner_id"] = "FRA"
    state["provinces"]["P2"]["controller_id"] = "FRA"
    S.prune_colony_membership(state)
    assert state["colonies"]["COL1"]["provinces"] == []
    assert state["colonies"]["COL1"]["active"] is False
    assert S.subject_income(state)["economy"] == pytest.approx(0.0)
    serialized = S.serialize_colonies(state)
    assert serialized[0]["active"] is False


def test_subject_income_for_non_player_overlord() -> None:
    state = _state(owner="FRA", controller="FRA", colony_owner="FRA")
    fra_income = S.subject_income(state, "FRA")
    assert fra_income["economy"] == pytest.approx(2.5)
    assert fra_income["per_subject"]["COL1"]["economy"] == pytest.approx(2.5)
    # 玩家（VEN）无此殖民地，默认调用不计入。
    assert S.subject_income(state)["economy"] == pytest.approx(0.0)


def test_apply_colonial_dividends_for_ai_overlord_only() -> None:
    state = _state(owner="FRA", controller="FRA", colony_owner="FRA")
    applied = S.apply_colonial_dividends(state)
    # 25% * 2.5 = 0.625（未触 +1.0 上限），忠诚殖民地军备 +0.05。
    assert applied["FRA"]["economy"] == pytest.approx(0.625)
    assert applied["FRA"]["military"] == pytest.approx(0.05)
    assert "VEN" not in applied
    assert state["countries"]["FRA"]["metrics"]["economy"] == pytest.approx(
        50.625, abs=0.01
    )
