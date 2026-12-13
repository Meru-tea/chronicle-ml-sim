"""``ai_declare_war_candidates`` 惰性不变量缓存回归。

旧实现把 ``_truce_until`` / ``_relation`` / ``_aggression`` 放在 O(N²) 的双重循环
内层；三者都会调用 ``_polity``，而 ``_polity`` 每次都会扫描 ``state.neighbors``。
era4 下候选扫描因此从 ~20ms 膨胀到 ~2.4s。本文件用一份**逐字复刻旧算法**的参考
实现锁定候选列表（pair / score / 排序）完全一致，并给出 4 回合 era4 的时延回归。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend import wars  # noqa: E402
from backend.engine import SimulationEngine  # noqa: E402
from backend.wars import (  # noqa: E402
    SIDE_ATTACKERS,
    SIDE_DEFENDERS,
    _active_wars,
    _aggression,
    _current_turn,
    _player_code,
    _relation,
    _state_codes,
    _truce_until,
    ai_declare_war_candidates,
    side_codes,
)


# 4 回合 era4 时延回归 + 全量候选复刻对比：分钟级，默认排除在快测之外。
pytestmark = pytest.mark.slow


# --------------------------------------------------------------------------- #
# 参考实现：优化前 ``ai_declare_war_candidates`` 的逐字副本
# --------------------------------------------------------------------------- #


def reference_candidates(state):
    player = _player_code(state)
    codes = [code for code in _state_codes(state) if code != player]
    at_war: set[frozenset[str]] = set()
    for _, war in _active_wars(state):
        for a in side_codes(war, SIDE_ATTACKERS):
            for b in side_codes(war, SIDE_DEFENDERS):
                at_war.add(frozenset({a, b}))
    turn = _current_turn(state)
    scored: dict[frozenset[str], dict] = {}
    for attacker in codes:
        for defender in codes:
            if attacker == defender:
                continue
            pair = frozenset({attacker, defender})
            if pair in at_war:
                continue
            if _truce_until(state, attacker) > turn or _truce_until(state, defender) > turn:
                continue
            relation = _relation(state, attacker, defender)
            if relation > -30.0:
                continue
            aggression = _aggression(state, attacker)
            score = round(-relation / 100.0 * 0.6 + aggression * 0.4, 4)
            candidate = {
                "attacker": attacker,
                "defender": defender,
                "relation": round(relation, 2),
                "aggression": round(aggression, 3),
                "score": score,
                "reason": f"关系 {relation:.0f} / 侵略性 {aggression:.2f}",
            }
            previous = scored.get(pair)
            if previous is None or score > float(previous["score"]):
                scored[pair] = candidate
    ordered = sorted(scored.values(), key=lambda item: (-float(item["score"]), item["attacker"]))
    return ordered[:5]


# --------------------------------------------------------------------------- #
# era4 风格合成 state
# --------------------------------------------------------------------------- #

_AI_CODES = ("CHN", "RUS", "EUU", "IND", "JPN", "BRA", "ZAF", "NGA", "SAU", "TUR", "IRN")
_RELATION_TO_PLAYER = {
    "CHN": -55.0,
    "RUS": -60.0,
    "EUU": 15.0,
    "IND": -20.0,
    "JPN": -35.0,
    "BRA": -10.0,
    "ZAF": 5.0,
    "NGA": -25.0,
    "SAU": -40.0,
    "TUR": -15.0,
    "IRN": -70.0,
}
_AGGRESSION = {
    "CHN": 0.62,
    "RUS": 0.8,
    "EUU": 0.35,
    "IND": 0.5,
    "JPN": 0.5,
    "BRA": 0.45,
    "ZAF": 0.7,
    "NGA": 0.55,
    "SAU": 0.5,
    "TUR": 0.4,
    "IRN": 0.65,
}


def _era4_state() -> dict:
    polities: dict[str, dict] = {
        "USA": {
            "code": "USA",
            "display_name": "美国",
            "kind": "state",
            "cinc": 0.18,
            "relation_to_player": 100.0,
            "ai_profile": {"aggression": 0.5},
        }
    }
    for code in _AI_CODES:
        entry = {
            "code": code,
            "display_name": f"政体{code}",
            "kind": "state",
            "cinc": 0.05,
            "relation_to_player": _RELATION_TO_PLAYER[code],
            "ai_profile": {"aggression": _AGGRESSION[code]},
        }
        if code == "SAU":  # polity 自带停战期（neighbors 同名字段不应覆盖它）
            entry["truce_until_turn"] = 4
        polities[code] = entry
    # 非领土政体：必须被 ``_state_codes`` 过滤掉。
    polities["IMF"] = {
        "code": "IMF",
        "display_name": "国际货币基金组织",
        "kind": "organization",
        "cinc": 0.01,
        "relation_to_player": 20.0,
        "ai_profile": {"aggression": 0.9},
    }
    countries = {
        "ASE": {
            "code": "ASE",
            "display_name": "东盟",
            "kind": "aggregate",
            "cinc": 0.02,
            "relation_to_player": 0.0,
            "ai_profile": {"aggression": 0.95},
        }
    }
    # ``neighbors`` 让 ``_polity`` 变成 O(N) 扫描：旧实现每对都扫一次。
    neighbors = [
        {
            "code": code,
            "relation_to_player": _RELATION_TO_PLAYER.get(code, 0.0),
            "truce_until_turn": 0,
            "ai_profile": {"aggression": _AGGRESSION.get(code, 0.5)},
        }
        for code in _AI_CODES
    ]
    relations = {
        "RUS": {"EUU": -55.0},
        "JPN": {"IND": -45.0},  # 只有反向行，必须命中 reverse 分支
        "BRA": {"ZAF": -70.0},
        "SAU": {"TUR": 20.0},  # 显式正值：即使回退值更差也不得成为候选
        "TUR": {"IRN": -50.0},
        "NGA": {"CHN": -50.0},
    }
    return {
        "config": {"player_country": "USA", "player_country_name": "美国", "player_cinc": 0.18},
        "era_id": "era4_modern",
        "current_turn": 10,
        "year": 2025,
        "polities": polities,
        "countries": countries,
        "provinces": {},
        "wars": {
            "w1": {
                "war_id": "w1",
                "status": "active",
                "initiated_by": "ai",
                "attackers": ["CHN"],
                "defenders": ["JPN"],
            },
            "w2": {
                "war_id": "w2",
                "status": "ended",
                "initiated_by": "ai",
                "attackers": ["RUS"],
                "defenders": ["EUU"],
            },
        },
        "active_wars": {},
        "relations": relations,
        "neighbors": neighbors,
        "treaties": [],
        "metrics": {"economy": 50.0},
        "world_dispatches": [],
    }


def test_candidates_match_reference_across_turns():
    """合成 era4 state：pair / score / 排序 / 去重与旧算法完全一致。"""
    state = _era4_state()
    picks = ai_declare_war_candidates(state)
    assert picks, "夹具应产生候选"
    assert len(picks) <= 5

    for turn_offset in range(3):
        state["current_turn"] = 10 + turn_offset
        if turn_offset == 1:
            # 新增停战期 + 显式关系，改变候选集合。
            state["polities"]["IRN"]["truce_until_turn"] = 14
            state["relations"]["TUR"]["CHN"] = -65.0
        elif turn_offset == 2:
            # 新开一场 AI 战争：该对必须从候选中剔除。
            state["wars"]["w3"] = {
                "war_id": "w3",
                "status": "active",
                "initiated_by": "ai",
                "attackers": ["BRA"],
                "defenders": ["ZAF"],
            }
            state["relations"]["RUS"]["EUU"] = -35.0

        expected = reference_candidates(state)
        actual = ai_declare_war_candidates(state)
        assert actual == expected, f"turn {state['current_turn']} 候选列表偏离参考实现"
        if turn_offset == 2:
            assert all(
                frozenset({item["attacker"], item["defender"]}) != frozenset({"BRA", "ZAF"})
                for item in actual
            )


def test_order_ties_break_by_attacker_name():
    """同分候选按 attacker 升序；参考实现即排序契约。"""
    state = _era4_state()
    state["relations"] = {}
    candidates = ai_declare_war_candidates(state)
    keys = [(-candidate["score"], candidate["attacker"]) for candidate in candidates]
    assert keys == sorted(keys)
    assert candidates == reference_candidates(state)


# --------------------------------------------------------------------------- #
# 4 回合 era4 模拟时延
# --------------------------------------------------------------------------- #


def test_era4_4_turn_simulation_latency():
    engine = SimulationEngine()
    engine.start_era("era4_modern")
    assert engine.state is not None

    times: list[float] = []
    for _ in range(4):
        assert not engine.state.game_over
        started = time.perf_counter()
        body = engine.next_turn({}, None)
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        print(f"era4 turn {body['current_turn']}: next_turn={elapsed:.3f}s")

    state = engine.state
    active_ai = [war for wid, war in _active_wars(state) if war.get("initiated_by") == "ai"]
    print(f"era4 4-turn: {[round(t, 3) for t in times]}, active ai wars={len(active_ai)}")
    assert len(active_ai) <= wars.AI_WAR_LIMIT
    # 优化前单回合 ≈3.3s；目标 <2.0s（本机实测 ≈0.8–1.1s）。
    assert max(times) < 2.0, f"era4 next_turn 超时：{[round(t, 3) for t in times]}"
