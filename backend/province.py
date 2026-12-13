"""省份 → 国家两级聚合（Phase 1 只读聚合模型，纯 Python 标准库实现）。

把 `data/maps/eraN/provinces.index.json` 的静态省份表按归属国聚合为国家级派生量：
- **战争人力** `M_nat`：核心省 ×1.15，沦陷未控省仅保留 ×0.45；
- **地方自治度** `autonomy_p = clamp(0.35 + 0.30·I[非核心] + 0.25·I[沦陷], 0, 0.90)`；
- **财政收入** `Revenue = Σ production_p·(1-autonomy_p)·taxRate·(1 + 0.02·Dev_nat/100)`；
- **科技进步** `Tech = floor + (cap-floor)(1 - exp(-0.02(0.6·Dev_nat + 0.4·prod_sum/Prod_ref)))`；
- **地方动荡均值** `unrest_mean`（[0, 100]）。

本模块为 Milestone 1 纯域逻辑，`Province` 输入按鸭子类型兼容 `dict` 与属性对象（Pydantic
模型在 `Engine` 侧传入即可），调用方无需依赖 `backend.schemas`。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from backend.state_utils import clamp

CORE_MANPOWER_BONUS = 1.15
OCCUPIED_MANPOWER_RATIO = 0.45
AUTONOMY_BASE = 0.35
AUTONOMY_NON_CORE_PENALTY = 0.30
AUTONOMY_OCCUPIED_PENALTY = 0.25
AUTONOMY_CAP = 0.90
REVENUE_DEV_BONUS = 0.02
TECH_DEV_WEIGHT = 0.6
TECH_PROD_WEIGHT = 0.4
TECH_SATURATION = 0.02


# 限幅统一走 `backend.state_utils.clamp`（含 NaN / ±Inf 防护）；
# 保留模块内 `_clamp` 别名，既有内部与测试调用零改动。
_clamp = clamp


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """鸭子类型字段读取：同时支持 `Mapping` 与属性对象。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key)
        return default if value is None else value
    value = getattr(obj, key, None)
    return default if value is None else value


def _iter_provinces(provinces: Any) -> list[Any]:
    """把省份集合归一化为序列：兼容 `dict`（取 values）与任意可迭代对象。"""
    if not provinces:
        return []
    if isinstance(provinces, Mapping):
        return list(provinces.values())
    if isinstance(provinces, Iterable) and not isinstance(provinces, (str, bytes)):
        return list(provinces)
    return []


def province_autonomy(is_core: bool, is_occupied: bool) -> float:
    """地方自治度：非核心 +0.30、被占领 +0.25，上限 0.90。"""
    autonomy = AUTONOMY_BASE
    if not is_core:
        autonomy += AUTONOMY_NON_CORE_PENALTY
    if is_occupied:
        autonomy += AUTONOMY_OCCUPIED_PENALTY
    return _clamp(autonomy, 0.0, AUTONOMY_CAP)


def aggregate_country_provinces(
    country_id: str,
    provinces: Any,
    tax_rate: float = 0.5,
    tech_floor: float = 20.0,
    tech_cap: float = 100.0,
    prod_ref: float = 10.0,
) -> dict[str, Any]:
    """按归属国聚合省份，返回人力池 / 财政收入 / 总发展度 / 科技 / 动荡均值。

    只统计 `owner_id == country_id` 的省份；`controller_id` 缺省视作 `owner_id`，
    与控制国不一致的省份视为沦陷（人力 ×0.45、自治度 +0.25）。
    无归属省时返回零值占位（`technology = tech_floor`）。
    """
    owned = [p for p in _iter_provinces(provinces) if _field(p, "owner_id") == country_id]
    return _aggregate_owned(
        country_id,
        owned,
        tax_rate=tax_rate,
        tech_floor=tech_floor,
        tech_cap=tech_cap,
        prod_ref=prod_ref,
    )


def _empty_aggregate(country_id: str, tech_floor: float = 20.0) -> dict[str, Any]:
    """无归属省时的零值占位（``technology = tech_floor``）。"""
    return {
        "country_id": country_id,
        "manpower_pool": 0.0,
        "revenue": 0.0,
        "development_total": 0.0,
        "technology": float(tech_floor),
        "unrest_mean": 0.0,
        "province_count": 0,
    }


def _aggregate_owned(
    country_id: str,
    owned: list[Any],
    *,
    tax_rate: float = 0.5,
    tech_floor: float = 20.0,
    tech_cap: float = 100.0,
    prod_ref: float = 10.0,
) -> dict[str, Any]:
    """对**已按 owner 分组**的省份列表做聚合（`aggregate_country_provinces` 的内核）。"""
    if not owned:
        return _empty_aggregate(country_id, tech_floor)

    manpower_pool = 0.0
    dev_total = 0.0
    prod_sum = 0.0
    effective_prod_sum = 0.0
    unrest_sum = 0.0

    for province in owned:
        core_ids = _field(province, "core_ids", []) or []
        is_core = country_id in list(core_ids)
        controller_id = _field(province, "controller_id", None) or _field(province, "owner_id")
        is_controlled = controller_id == country_id
        is_occupied = not is_controlled

        manpower = max(0.0, float(_field(province, "manpower", 0.0)))
        manpower_pool += (
            manpower
            * (CORE_MANPOWER_BONUS if is_core else 1.0)
            * (1.0 if is_controlled else OCCUPIED_MANPOWER_RATIO)
        )

        autonomy = province_autonomy(is_core, is_occupied)
        development = max(0.0, float(_field(province, "development", 0.0)))
        production = max(0.0, float(_field(province, "production", 0.0)))
        dev_total += development
        prod_sum += production
        effective_prod_sum += production * (1.0 - autonomy)
        unrest_sum += _clamp(float(_field(province, "unrest", 0.0)), 0.0, 100.0)

    province_count = len(owned)
    revenue = effective_prod_sum * max(0.0, float(tax_rate)) * (1.0 + REVENUE_DEV_BONUS * dev_total / 100.0)
    saturation_input = TECH_DEV_WEIGHT * dev_total + TECH_PROD_WEIGHT * (
        prod_sum / max(1e-9, float(prod_ref))
    )
    technology = float(tech_floor) + (float(tech_cap) - float(tech_floor)) * (
        1.0 - math.exp(-TECH_SATURATION * saturation_input)
    )
    unrest_mean = unrest_sum / province_count

    return {
        "country_id": country_id,
        "manpower_pool": manpower_pool,
        "revenue": revenue,
        "development_total": dev_total,
        "technology": technology,
        "unrest_mean": unrest_mean,
        "province_count": province_count,
    }


def aggregate_provinces_by_owner(
    provinces: Any,
    tax_rate: float = 0.5,
    tech_floor: float = 20.0,
    tech_cap: float = 100.0,
    prod_ref: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """单次 O(P) 遍历按 ``owner_id`` 分组后逐国聚合。

    这是 `sync_country_province_aggregates` 的热路径：原实现按国家重复全表扫描
    （O(C × P)）。返回值 ``{country_id: aggregate}``，与逐国调用
    `aggregate_country_provinces` 的结果逐字段一致。
    """
    grouped: dict[str, list[Any]] = {}
    for province in _iter_provinces(provinces):
        owner = _field(province, "owner_id")
        if owner is None:
            continue
        grouped.setdefault(str(owner), []).append(province)
    return {
        country_id: _aggregate_owned(
            country_id,
            owned,
            tax_rate=tax_rate,
            tech_floor=tech_floor,
            tech_cap=tech_cap,
            prod_ref=prod_ref,
        )
        for country_id, owned in grouped.items()
    }
