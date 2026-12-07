"""全剧本通用「稳定度（Stability）」体系（纯 Python 标准库实现）。

稳定度为持久化的 `s ∈ [-3.0, +3.0]` 标量，前端同步投影为 `stability_score ∈ [0, 100]`：
- 7 个档位控制正面政策收益乘数、负面/危机效果乘数、政体计量条每回合额外漂移，
  以及「黄金时代」每局一次的额外政体决议额度；
- 每回合由驱动方程演化（单回合变化限幅 `[-1.2, +1.2]`，总限幅 `[-3.0, +3.0]`）：
  `Δs = clamp(-0.08 s + Σ κ_k (x_k-50)/50 + 0.25 (regime-50)/50 + Δs_event
              + Δs_war + Δs_refusal + 0.05 (rep-50)/50 - 0.03 (unrest-50)/50, -1.2, 1.2)`；
- 稳定度每回合对四个关键指标施加直接漂移 `α_era,m · s`（`s < 0` 时惩罚放大 1.25×），
  并对正向政策增量施加乘数 `max(0.5, 1 + (α_era,m / 8) · s)`。

本模块为 Milestone 1 纯域逻辑：不依赖 Pydantic、不读写任何全局状态，输入对象（战局、
省份、背景国）全部按鸭子类型兼容 `dict` 与属性对象，便于后续引擎无痛接入。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

METRIC_KEYS = ("economy", "military", "society", "diplomacy")

# 持久化范围与演化限幅
STABILITY_MIN = -3.0
STABILITY_MAX = 3.0
STABILITY_STEP_LIMIT = 1.2
STABILITY_MEAN_REVERSION = 0.08
STABILITY_WAR_EXHAUSTION_COEF = 0.15
STABILITY_WAR_LOSS_PENALTY = 0.25
STABILITY_REGIME_COEF = 0.25
STABILITY_REPUTATION_COEF = 0.05
STABILITY_UNREST_COEF = -0.03

# 7 档位：按升序排列，`max` 为区间上限（最后一档为 +3.0，超出范围同样归入该档）
STABILITY_TIERS: tuple[dict[str, Any], ...] = (
    {
        "id": "collapse_edge",
        "label": "崩溃边缘",
        "max": -2.5,
        "pos_mult": 1.0,
        "neg_mult": 1.35,
        "regime_meter_drift": -1.0,
        "unlock_extra_decree": False,
    },
    {
        "id": "turbulent",
        "label": "动荡",
        "max": -1.5,
        "pos_mult": 1.0,
        "neg_mult": 1.25,
        "regime_meter_drift": 0.0,
        "unlock_extra_decree": False,
    },
    {
        "id": "unstable",
        "label": "不稳",
        "max": -0.5,
        "pos_mult": 1.0,
        "neg_mult": 1.1,
        "regime_meter_drift": 0.0,
        "unlock_extra_decree": False,
    },
    {
        "id": "normal",
        "label": "常态",
        "max": 0.5,
        "pos_mult": 1.0,
        "neg_mult": 1.0,
        "regime_meter_drift": 0.0,
        "unlock_extra_decree": False,
    },
    {
        "id": "solid",
        "label": "稳固",
        "max": 1.5,
        "pos_mult": 1.08,
        "neg_mult": 1.0,
        "regime_meter_drift": 0.0,
        "unlock_extra_decree": False,
    },
    {
        "id": "prosperous",
        "label": "兴盛",
        "max": 2.5,
        "pos_mult": 1.15,
        "neg_mult": 1.0,
        "regime_meter_drift": 0.0,
        "unlock_extra_decree": False,
    },
    {
        "id": "golden_age",
        "label": "黄金时代",
        "max": 3.0,
        "pos_mult": 1.2,
        "neg_mult": 1.0,
        "regime_meter_drift": 0.0,
        "unlock_extra_decree": True,
    },
)

# 各剧本四维直接漂移系数 α（对应设计方案 2.3 表格）
ERA_STABILITY_ALPHA: dict[str, dict[str, float]] = {
    "era1_ancient": {
        "economy": 0.35,
        "military": 0.20,
        "society": 0.45,
        "diplomacy": 0.30,
    },
    "era2_renaissance": {
        "economy": 0.40,
        "military": 0.15,
        "society": 0.50,
        "diplomacy": 0.45,
    },
    "era3_imperial": {
        "economy": 0.30,
        "military": 0.25,
        "society": 0.55,
        "diplomacy": 0.35,
    },
    "era4_modern": {
        "economy": 0.45,
        "military": 0.30,
        "society": 0.40,
        "diplomacy": 0.50,
    },
}

# 各剧本稳定度红线（低于该值时由引擎触发剧本级危机事件）
ERA_MIN_STABILITY: dict[str, float] = {
    "era1_ancient": -1.0,
    "era2_renaissance": -1.5,
    "era3_imperial": -1.5,
    "era4_modern": -1.0,
}


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(value)))


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """鸭子类型字段读取：同时支持 `Mapping` 与属性对象。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key)
        return default if value is None else value
    value = getattr(obj, key, None)
    return default if value is None else value


def _iter_wars(active_wars: Any) -> list[Any]:
    """把 `active_wars` 归一化为战局序列：兼容 `None` / `list` / `tuple` / `dict`。"""
    if not active_wars:
        return []
    if isinstance(active_wars, Mapping):
        return list(active_wars.values())
    if isinstance(active_wars, (list, tuple)):
        return list(active_wars)
    if isinstance(active_wars, Iterable) and not isinstance(active_wars, (str, bytes)):
        return list(active_wars)
    return [active_wars]


def stability_to_score(s: float) -> float:
    """稳定度 → 前端 0–100 投影分（`s=-3 → 0`、`s=0 → 50`、`s=+3 → 100`）。"""
    return round(_clamp(50.0 + 16.667 * float(s), 0.0, 100.0), 3)


def stability_tier(s: float) -> dict[str, Any]:
    """返回稳定度所属档位字典（副本，调用方可自由修改）。"""
    value = float(s)
    for tier in STABILITY_TIERS:
        bound = tier["max"]
        if bound is None or value <= float(bound):
            return dict(tier)
    return dict(STABILITY_TIERS[-1])


def stability_macro_multipliers(s: float) -> dict[str, Any]:
    """返回当前档位的宏观乘数与政体计量条漂移。"""
    tier = stability_tier(s)
    return {
        "pos_mult": float(tier["pos_mult"]),
        "neg_mult": float(tier["neg_mult"]),
        "regime_meter_drift": float(tier["regime_meter_drift"]),
        "unlock_extra_decree": bool(tier["unlock_extra_decree"]),
    }


def step_stability(
    current_s: float,
    sliders: Mapping[str, float],
    kappa_map: Mapping[str, float],
    regime_meter: float = 50.0,
    event_delta: float = 0.0,
    active_wars: Any = None,
    refusal_delta: float = 0.0,
    reputation: float = 50.0,
    province_unrest_mean: float = 50.0,
) -> float:
    """推进 1 回合稳定度：均值回归 + 滑块/政体/事件/战争/声誉/地方动荡合成驱动。

    单回合变化量限幅 `[-1.2, +1.2]`，返回值限幅 `[-3.0, +3.0]` 并保留 4 位小数。
    零输入（全部滑块 50、政体 50、声誉 50、动荡 50、无战无事件）时严格按 `-0.08 s` 向 0 回归。
    """
    s = _clamp(float(current_s), STABILITY_MIN, STABILITY_MAX)

    war_delta = 0.0
    for war in _iter_wars(active_wars):
        exhaustion = float(_field(war, "war_exhaustion", _field(war, "exhaustion", 0.0)))
        warscore = float(_field(war, "warscore", 0.0))
        war_delta += -STABILITY_WAR_EXHAUSTION_COEF * exhaustion / 100.0
        if warscore < 0.0:
            war_delta -= STABILITY_WAR_LOSS_PENALTY

    slider_map = sliders or {}
    slider_delta = 0.0
    for key, kappa in (kappa_map or {}).items():
        level = float(slider_map.get(key, 50.0))
        slider_delta += float(kappa) * (level - 50.0) / 50.0

    delta = (
        -STABILITY_MEAN_REVERSION * s
        + slider_delta
        + STABILITY_REGIME_COEF * (float(regime_meter) - 50.0) / 50.0
        + float(event_delta)
        + war_delta
        + float(refusal_delta)
        + STABILITY_REPUTATION_COEF * (float(reputation) - 50.0) / 50.0
        + STABILITY_UNREST_COEF * (float(province_unrest_mean) - 50.0) / 50.0
    )
    delta = _clamp(delta, -STABILITY_STEP_LIMIT, STABILITY_STEP_LIMIT)
    return round(_clamp(s + delta, STABILITY_MIN, STABILITY_MAX), 4)


def stability_metric_drifts(s: float, alpha_map: Mapping[str, float]) -> dict[str, float]:
    """稳定度对四维指标的直接漂移：`α · s`，`s < 0` 时惩罚放大 1.25×。"""
    value = _clamp(float(s), STABILITY_MIN, STABILITY_MAX)
    sign_factor = 1.25 if value < 0 else 1.0
    return {
        metric: round(float(alpha) * value * sign_factor, 4)
        for metric, alpha in (alpha_map or {}).items()
    }


def stability_positive_metric_multipliers(s: float, alpha_map: Mapping[str, float]) -> dict[str, float]:
    """稳定度对正向政策增量的乘数：`max(0.5, 1 + (α / 8) · s)`。"""
    value = _clamp(float(s), STABILITY_MIN, STABILITY_MAX)
    return {
        metric: round(max(0.5, 1.0 + (float(alpha) / 8.0) * value), 6)
        for metric, alpha in (alpha_map or {}).items()
    }
