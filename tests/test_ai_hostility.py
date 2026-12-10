"""AI 邻国敌对行动冷却 / 单回合上限回归测试。

背景：era3 默认滑块下 AI 敌对面每回合可对多个邻国同时开火，4 回合内把外交/社会从
50 压到 7，玩家在没有任何外交动作的情况下被"外交跑步机"拖死。修复后：

* 单个邻国两次敌对行动（最后通牒 / 禁运 / 反玩家包围网）间隔 ≥ ``HOSTILE_COOLDOWN_TURNS + 1``；
* 每回合最多 ``MAX_HOSTILE_ACTIONS_PER_TURN`` 次敌对行动（宣战不计入）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.engine import (  # noqa: E402
    HOSTILE_COOLDOWN_TURNS,
    HOSTILE_DISPATCH_KINDS,
    MAX_HOSTILE_ACTIONS_PER_TURN,
    SimulationEngine,
)
from backend.main import app, engine as api_engine  # noqa: E402

ERA_ID = "era3_imperial"


@pytest.fixture(autouse=True)
def reset_api_engine():
    api_engine.state = None
    yield
    api_engine.state = None


def _hostile_turns(engine: SimulationEngine, turns: int) -> dict[str, list[int]]:
    """推进若干回合，收集每个邻国实际执行敌对行动的回合号。"""
    seen: dict[str, list[int]] = {}
    for _ in range(turns):
        if engine.state is None or engine.state.game_over:
            break
        body = engine.next_turn({}, None)
        turn = int(body["current_turn"])
        hostile = [
            dispatch
            for dispatch in body["world_dispatches"]
            if dispatch.get("kind") in HOSTILE_DISPATCH_KINDS
        ]
        assert len(hostile) <= MAX_HOSTILE_ACTIONS_PER_TURN, (
            f"第 {turn} 回合出现 {len(hostile)} 次敌对行动，超过单回合上限：{hostile}"
        )
        for dispatch in hostile:
            seen.setdefault(str(dispatch.get("actor_code")), []).append(turn)
    return seen


def test_ai_hostility_respects_cooldown_and_turn_cap():
    engine = SimulationEngine()
    engine.start_era(ERA_ID)
    seen = _hostile_turns(engine, 4)

    # 同一邻国在任意 2 回合窗口内最多 1 次敌对行动（冷却 = 当前回合 + 2）。
    min_gap = HOSTILE_COOLDOWN_TURNS + 1
    for actor, turns in seen.items():
        turns.sort()
        for previous, following in zip(turns, turns[1:]):
            assert following - previous >= min_gap, (
                f"{actor} 两次敌对行动仅隔 {following - previous} 回合：{turns}"
            )

    # 冷却表必须与真实落地的敌对行动一致（≤ 触发回合 + 冷却时长）。
    state = engine.state
    assert state is not None
    for actor, turns in seen.items():
        assert state.hostile_cooldowns.get(actor, 0) >= turns[-1]


def test_ai_hostility_still_fires_but_not_every_turn():
    """冷却不应把 AI 压成哑巴：4 回合内至少一次敌对行动，但每回合不超过上限。"""
    engine = SimulationEngine()
    engine.start_era(ERA_ID)
    seen = _hostile_turns(engine, 4)
    assert seen, "4 回合内 AI 邻国一次敌对行动都没有，冷却可能过强"
    assert sum(len(turns) for turns in seen.values()) <= 4
    # 是否终局不写死：era3 默认滑块仍可能崩盘，本测试只约束敌对行动密度。
    assert engine.state is not None
    assert isinstance(engine.state.game_over, bool)


def test_xray_exposes_cart_probability_and_feature_ood():
    api_engine.start_era(ERA_ID)
    client = TestClient(app)
    response = client.get("/api/turn/xray")
    assert response.status_code == 200, response.text
    body = response.json()
    for key in ("cart_leaf_probability", "cart_leaf_probability_label", "feature_ood"):
        assert key in body, f"/api/turn/xray 缺少 {key}"
