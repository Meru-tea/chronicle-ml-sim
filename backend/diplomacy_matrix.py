"""政体差异化外交权重矩阵、外交声誉与「呼叫盟国（Call to Arms）」（纯 Python 标准库实现）。

外交判断拆解为五个 `[0, 1]` 归一化维度：
**军事威慑 `Mil`**、**经济/贸易依存 `Eco`**、**双边关系 `Rel`**、**地缘邻接压力 `Geo`**、
**外交声誉 `Rep`**；6 种政体 × 5 种动作各有一组严格行和为 `1.00` 的权重。

融合公式（兼容旧引擎的 `breakdown[]` 与 `acceptance_score >= 0` 门限）：
`score = round(100 · Σ w_j x_j - θ_action + Δ_ml + 0.35(rep-50) + 2.0·s)`，
`p_accept = σ(score / 25)`；声誉按 `rep + 0.05(50 - rep) + Σ Δrep_event` 均值回归演进。

「呼叫盟国」按双方好感度非线性消耗 `-(3 + 18(1-p_win)^1.4 + 4(1-relation/100))`，
AI 盟友以 `p_min` 门限与确定性种子抖动（±0.03，防 S/L）判定履约或拒战；
拒战立即撕毁同盟、双向好感 -25，并惩罚拒绝方稳定度 -0.75 / 声誉 -8。

本模块为 Milestone 1 纯域逻辑：不依赖 Pydantic 与全局状态，输入均为标量或普通映射。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from typing import Any

DIPLOMACY_DIMS: tuple[str, ...] = ("Mil", "Eco", "Rel", "Geo", "Rep")

ACTION_THRESHOLDS: dict[str, int] = {
    "alliance": 55,
    "trade_pact": 35,
    "non_aggression": 25,
    "vassal": 65,
    "call_to_arms": 45,
}

ACTION_ALIASES: dict[str, str] = {
    "non_aggression_pact": "non_aggression",
    "demand_vassalage": "vassal",
    "war_call_ally": "call_to_arms",
}

# 6 政体 × 5 动作 × 5 维权重（顺序 Mil / Eco / Rel / Geo / Rep，每组行和 = 1.00）
REGIME_DIPLOMACY_WEIGHTS: dict[str, dict[str, dict[str, float]]] = {
    "direct_democracy": {
        "alliance": {"Mil": 0.20, "Eco": 0.22, "Rel": 0.25, "Geo": 0.18, "Rep": 0.15},
        "trade_pact": {"Mil": 0.12, "Eco": 0.40, "Rel": 0.22, "Geo": 0.16, "Rep": 0.10},
        "non_aggression": {"Mil": 0.18, "Eco": 0.20, "Rel": 0.28, "Geo": 0.24, "Rep": 0.10},
        "vassal": {"Mil": 0.28, "Eco": 0.18, "Rel": 0.16, "Geo": 0.30, "Rep": 0.08},
        "call_to_arms": {"Mil": 0.22, "Eco": 0.16, "Rel": 0.30, "Geo": 0.16, "Rep": 0.16},
    },
    "mercantile_oligarchy": {
        "alliance": {"Mil": 0.16, "Eco": 0.35, "Rel": 0.22, "Geo": 0.14, "Rep": 0.13},
        "trade_pact": {"Mil": 0.08, "Eco": 0.55, "Rel": 0.18, "Geo": 0.12, "Rep": 0.07},
        "non_aggression": {"Mil": 0.14, "Eco": 0.38, "Rel": 0.24, "Geo": 0.16, "Rep": 0.08},
        "vassal": {"Mil": 0.22, "Eco": 0.34, "Rel": 0.14, "Geo": 0.22, "Rep": 0.08},
        "call_to_arms": {"Mil": 0.18, "Eco": 0.30, "Rel": 0.26, "Geo": 0.12, "Rep": 0.14},
    },
    "constitutional_monarchy": {
        "alliance": {"Mil": 0.30, "Eco": 0.16, "Rel": 0.22, "Geo": 0.20, "Rep": 0.12},
        "trade_pact": {"Mil": 0.18, "Eco": 0.38, "Rel": 0.20, "Geo": 0.16, "Rep": 0.08},
        "non_aggression": {"Mil": 0.26, "Eco": 0.18, "Rel": 0.24, "Geo": 0.22, "Rep": 0.10},
        "vassal": {"Mil": 0.34, "Eco": 0.14, "Rel": 0.12, "Geo": 0.30, "Rep": 0.10},
        "call_to_arms": {"Mil": 0.32, "Eco": 0.14, "Rel": 0.24, "Geo": 0.16, "Rep": 0.14},
    },
    "presidential_market": {
        "alliance": {"Mil": 0.22, "Eco": 0.26, "Rel": 0.24, "Geo": 0.14, "Rep": 0.14},
        "trade_pact": {"Mil": 0.10, "Eco": 0.48, "Rel": 0.20, "Geo": 0.14, "Rep": 0.08},
        "non_aggression": {"Mil": 0.20, "Eco": 0.26, "Rel": 0.26, "Geo": 0.18, "Rep": 0.10},
        "vassal": {"Mil": 0.26, "Eco": 0.24, "Rel": 0.14, "Geo": 0.26, "Rep": 0.10},
        "call_to_arms": {"Mil": 0.24, "Eco": 0.22, "Rel": 0.28, "Geo": 0.12, "Rep": 0.14},
    },
    "theocracy": {
        "alliance": {"Mil": 0.18, "Eco": 0.16, "Rel": 0.34, "Geo": 0.12, "Rep": 0.20},
        "trade_pact": {"Mil": 0.10, "Eco": 0.30, "Rel": 0.30, "Geo": 0.14, "Rep": 0.16},
        "non_aggression": {"Mil": 0.20, "Eco": 0.18, "Rel": 0.34, "Geo": 0.16, "Rep": 0.12},
        "vassal": {"Mil": 0.26, "Eco": 0.14, "Rel": 0.22, "Geo": 0.24, "Rep": 0.14},
        "call_to_arms": {"Mil": 0.20, "Eco": 0.14, "Rel": 0.36, "Geo": 0.12, "Rep": 0.18},
    },
    "absolutist": {
        "alliance": {"Mil": 0.38, "Eco": 0.14, "Rel": 0.16, "Geo": 0.22, "Rep": 0.10},
        "trade_pact": {"Mil": 0.22, "Eco": 0.34, "Rel": 0.18, "Geo": 0.18, "Rep": 0.08},
        "non_aggression": {"Mil": 0.34, "Eco": 0.16, "Rel": 0.18, "Geo": 0.24, "Rep": 0.08},
        "vassal": {"Mil": 0.40, "Eco": 0.12, "Rel": 0.08, "Geo": 0.34, "Rep": 0.06},
        "call_to_arms": {"Mil": 0.36, "Eco": 0.12, "Rel": 0.18, "Geo": 0.22, "Rep": 0.12},
    },
}

# 外交声誉事件增量（负项为违约/背信，正项为履约/克制）
REPUTATION_DELTAS: dict[str, float] = {
    "break_alliance": -15.0,
    "refuse_call_to_arms": -8.0,
    "unjustified_war": -12.0,
    "break_truce": -20.0,
    "fail_guarantee": -10.0,
    "honor_call_to_arms": 8.0,
    "mediate_peace": 10.0,
    "honor_truce": 5.0,
    "magnanimous_victory": 6.0,
    "grant_trade_charter": 2.0,
}

REPUTATION_MIN = 0.0
REPUTATION_MAX = 100.0
REPUTATION_MEAN = 50.0
REPUTATION_MEAN_REVERSION = 0.05

CALL_TO_ARMS_REFUSAL_RELATION_DELTA = -25.0
CALL_TO_ARMS_REFUSAL_STABILITY_DELTA = -0.75
CALL_TO_ARMS_REFUSAL_REPUTATION_DELTA = -8.0
CALL_TO_ARMS_CALLER_REPUTATION_DELTA = -2.0
CALL_TO_ARMS_SEED_JITTER = 0.03


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def normalize_action(action: str) -> str:
    """把动作 ID 归一化（兼容旧引擎行为别名）。"""
    key = str(action)
    return ACTION_ALIASES.get(key, key)


def regime_diplomacy_weights(regime_class: str, action: str) -> dict[str, float]:
    """返回指定政体与动作的五维权重（未知政体回退直接民主，未知动作抛 `ValueError`）。"""
    action_key = normalize_action(action)
    if action_key not in ACTION_THRESHOLDS:
        raise ValueError(f"未知外交动作：{action!r}")
    regime = REGIME_DIPLOMACY_WEIGHTS.get(str(regime_class)) or REGIME_DIPLOMACY_WEIGHTS["direct_democracy"]
    return dict(regime[action_key])


def _factor_value(factors: Mapping[str, float], dim: str) -> float:
    """按 `Mil` / `mil` / `MIL` 三种写法查找因子，缺失记 0。"""
    if not factors:
        return 0.0
    for key in (dim, dim.lower(), dim.upper()):
        if key in factors:
            return _clamp(float(factors[key]), 0.0, 1.0)
    return 0.0


def compute_diplomacy_score(
    regime_class: str,
    action: str,
    factors: Mapping[str, float],
    ml_delta_sum: float = 0.0,
    reputation: float = REPUTATION_MEAN,
    stability: float = 0.0,
) -> dict[str, Any]:
    """政体差异化外交评估：返回 score / will_accept / accept_probability / 权重明细。"""
    action_key = normalize_action(action)
    weights = regime_diplomacy_weights(regime_class, action_key)
    weighted_base = 100.0 * sum(weight * _factor_value(factors, dim) for dim, weight in weights.items())
    threshold = float(ACTION_THRESHOLDS[action_key])
    score = int(
        round(
            weighted_base
            - threshold
            + float(ml_delta_sum)
            + 0.35 * (float(reputation) - REPUTATION_MEAN)
            + 2.0 * float(stability)
        )
    )
    accept_probability = _sigmoid(_clamp(score / 25.0, -500.0, 500.0))
    return {
        "score": score,
        "will_accept": score >= 0,
        "accept_probability": accept_probability,
        "weighted_base": round(weighted_base, 4),
        "weights": weights,
    }


def _event_delta_sum(event_deltas: Any) -> float:
    """把事件增量的多种形态（None / 数字 / 数字序列 / 事件名序列 / 映射）归一化为总和。"""
    if event_deltas is None:
        return 0.0
    if isinstance(event_deltas, bool):
        return 0.0
    if isinstance(event_deltas, (int, float)):
        return float(event_deltas)
    if isinstance(event_deltas, str):
        return float(REPUTATION_DELTAS.get(event_deltas, 0.0))
    if isinstance(event_deltas, Mapping):
        return sum(_event_delta_sum(item) for item in event_deltas.values())
    if isinstance(event_deltas, Iterable):
        total = 0.0
        for item in event_deltas:
            if isinstance(item, str):
                total += float(REPUTATION_DELTAS.get(item, 0.0))
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                total += float(item)
        return total
    return 0.0


def step_reputation(rep: float, event_deltas: Any = None) -> float:
    """外交声誉单回合演进：均值回归至 50 + 事件增量，限幅 `[0, 100]`，保留 4 位小数。"""
    current = float(rep)
    delta_sum = _event_delta_sum(event_deltas)
    rep_next = current + REPUTATION_MEAN_REVERSION * (REPUTATION_MEAN - current) + delta_sum
    return round(_clamp(rep_next, REPUTATION_MIN, REPUTATION_MAX), 4)


def call_to_arms_relation_cost(p_win: float, relation: float) -> float:
    """发起方好感度消耗：`-(3 + 18(1-p_win)^1.4 + 4(1-relation/100))`。"""
    p = _clamp(p_win, 0.0, 1.0)
    rel = _clamp(relation, -100.0, 100.0)
    return -(3.0 + 18.0 * ((1.0 - p) ** 1.4) + 4.0 * (1.0 - rel / 100.0))


def _seed_jitter(seed_key: str) -> float:
    """确定性种子抖动 ∈ [-0.03, +0.03]（`seed_key` 为空时为 0）。"""
    if not seed_key:
        return 0.0
    digest = hashlib.sha256(str(seed_key).encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return raw * (2.0 * CALL_TO_ARMS_SEED_JITTER) - CALL_TO_ARMS_SEED_JITTER


def evaluate_call_to_arms(
    p_win: float,
    relation: float,
    ally_exhaustion: float = 0.0,
    ally_at_war: bool = False,
    target_same_bloc: bool = False,
    player_reputation: float = REPUTATION_MEAN,
    same_culture: bool = False,
    seed_key: str = "",
) -> dict[str, Any]:
    """AI 盟友履约/拒战判定（确定性 + 种子抖动），并给出好感消耗与拒战惩罚。"""
    rel_norm = _clamp((float(relation) + 100.0) / 200.0, 0.0, 1.0)
    exh_norm = _clamp(float(ally_exhaustion) / 100.0, 0.0, 1.0)
    rep_norm = _clamp(float(player_reputation) / 100.0, 0.0, 1.0)

    p_min = _clamp(
        0.30
        + 0.30 * (1.0 - rel_norm)
        + 0.10 * exh_norm
        + (0.12 if ally_at_war else 0.0)
        + (0.15 if target_same_bloc else 0.0)
        - 0.10 * rep_norm
        - (0.05 if same_culture else 0.0),
        0.0,
        1.0,
    )

    jitter = _seed_jitter(seed_key)
    effective_p_win = _clamp(float(p_win) + jitter, 0.0, 1.0)
    accepted = effective_p_win >= p_min

    if accepted:
        relation_delta = call_to_arms_relation_cost(p_win, relation)
        refusal_penalties: dict[str, Any] | None = None
    else:
        relation_delta = CALL_TO_ARMS_REFUSAL_RELATION_DELTA
        refusal_penalties = {
            "alliance_broken": True,
            "relation_delta": CALL_TO_ARMS_REFUSAL_RELATION_DELTA,
            "refuser_stability_delta": CALL_TO_ARMS_REFUSAL_STABILITY_DELTA,
            "refuser_reputation_delta": CALL_TO_ARMS_REFUSAL_REPUTATION_DELTA,
            "caller_reputation_delta": CALL_TO_ARMS_CALLER_REPUTATION_DELTA,
        }

    return {
        "accepted": bool(accepted),
        "p_min": round(p_min, 6),
        "effective_p_win": round(effective_p_win, 6),
        "relation_delta": round(relation_delta, 4),
        "refusal_penalties": refusal_penalties,
    }
