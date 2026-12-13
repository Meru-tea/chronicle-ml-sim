"""ED P0 修复回归测试：AI 不得扮演玩家本国（自我同盟 / 自我边境施压）。

背景：`state.neighbors` 是「全部领土政体」投影，玩家本国也在其中（外交页统一取数所需）。
旧实现的 AI 自主行动循环未排除玩家，于是 era4 韩国会给自己发
「盟友韩国重申条约支持」（经济 +1 / 社会 +1 的自输血），并向朝鲜
「施加边境压力」——同一个 actor_code 既是 A 又是 B。

修复后：`_run_ai_neighbors` 与 `_step_minor_polities` 的自主施压循环均跳过
`state.config["player_country"]`，世界速报里不再出现玩家作为 AI actor 的行动。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.engine import SimulationEngine  # noqa: E402

#: 只能由 AI 国家发起的自主行动类型（玩家行动走 act_* 接口，不在此列）。
AI_AUTONOMOUS_KINDS = {
    "alliance",
    "coalition",
    "ultimatum",
    "embargo",
    "war",
    "minor_pressure",
    "minor_repel",
    "minor_defense",
    "vassalage",
    "annexation",
}


def _advance(engine: SimulationEngine, turns: int) -> list[dict]:
    dispatches: list[dict] = []
    for _ in range(turns):
        if engine.state is None or engine.state.game_over:
            break
        body = engine.next_turn({}, None)
        dispatches.extend(body.get("world_dispatches") or [])
    return dispatches


@pytest.mark.parametrize("era_id", ["era4_modern", "era3_imperial", "era1_ancient"])
def test_player_country_never_acts_as_ai_actor(era_id: str):
    engine = SimulationEngine()
    engine.start_era(era_id)
    state = engine.state
    assert state is not None
    player_code = str(state.config.get("player_country"))
    # 前提确认：玩家本国确实在 neighbors 投影内，修复点才有意义。
    assert player_code in {str(n.get("code")) for n in state.neighbors}

    dispatches = _advance(engine, 6)
    offenders = [
        item
        for item in dispatches
        if str(item.get("actor_code")) == player_code
        and str(item.get("kind")) in AI_AUTONOMOUS_KINDS
    ]
    assert not offenders, (
        f"{era_id} 出现玩家本国作为 AI actor 的自主行动："
        + ", ".join(f"{d.get('kind')}::{d.get('title')}" for d in offenders)
    )


def test_player_never_self_supports_as_ally():
    """盟国声援必须来自他国；不得出现「盟友{玩家}重申条约支持」的自我输血。"""
    engine = SimulationEngine()
    engine.start_era("era4_modern")
    state = engine.state
    assert state is not None
    player_code = str(state.config.get("player_country"))
    player_name = str(state.config.get("player_country_name", player_code))

    for dispatch in _advance(engine, 6):
        if str(dispatch.get("kind")) != "alliance":
            continue
        # 他国声援合法；只有「玩家本国给自己发声援」才是自我输血。
        if str(dispatch.get("actor_code")) != player_code:
            continue
        assert str(dispatch.get("title")) != f"盟友{player_name}重申条约支持", dispatch
        assert "向我国提供经贸与民生协作支持" not in str(dispatch.get("detail")), dispatch
