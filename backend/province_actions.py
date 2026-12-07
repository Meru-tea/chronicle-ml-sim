"""省份交互动作（Phase 2 运行时）：省份索引加载、国家级聚合回写与玩家动作结算。

`provinces.index.json` 的顶层结构已经是 `{province_id: {...}}`，本模块负责：

- `load_era_provinces(era_id)`：按时代前缀读取并**深拷贝**静态省份表（缺失返回 `{}`）；
- `sync_country_province_aggregates(countries, provinces, tax_rate=0.5)`：调用
  `backend.province.aggregate_country_provinces` 把人力池 / 财政 / 总发展度 / 科技 /
  动荡均值 / 省份清单回写到国家容器；
- `act_province(state, province_id, action)`：`develop_invest` / `fortify` / `assault`
  三类玩家动作（默认被 `feature_flags.phase2_enabled` 门控为 409）。

本模块为 Milestone 2C 纯域逻辑：`state` 按鸭子类型读取（`config` / `provinces` /
`metrics` / `countries`），不依赖 Pydantic 与 FastAPI。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from backend.paths import get_resource_path
from backend.province import aggregate_country_provinces

PROVINCE_ACTIONS: tuple[str, ...] = ("develop_invest", "fortify", "assault")

# —— develop_invest ——
DEV_INVEST_PROGRESS = 0.35
DEV_INVEST_COMPLETION_DEVELOPMENT = 2.0
DEV_INVEST_ECONOMY_COST = 1.5
DEV_INVEST_ECONOMY_FLOOR = 2.0

# —— fortify ——
FORTIFY_ECONOMY_COST = 2.0
FORTIFY_MAX_LEVEL = 5

# —— assault ——
ASSAULT_PROGRESS = 0.40
ASSAULT_PROGRESS_CAP = 1.0

_PROVINCE_CACHE: dict[str, dict[str, dict[str, Any]]] = {}


def _engine_error(message: str, status_code: int = 400) -> Exception:
    """延迟导入 `EngineError`，避免 `backend.engine` ↔ 本模块的循环导入。"""
    from backend.engine import EngineError

    return EngineError(message, status_code)


def _era_prefix(era_id: str) -> str:
    return str(era_id or "").split("_", 1)[0]


def _provinces_path(era_id: str):
    return get_resource_path(f"data/maps/{_era_prefix(era_id)}/provinces.index.json")


def load_era_provinces(era_id: str) -> dict[str, dict[str, Any]]:
    """读取 `data/maps/{era_prefix}/provinces.index.json`，返回深拷贝的省份字典。"""
    prefix = _era_prefix(era_id)
    if not prefix:
        return {}
    cached = _PROVINCE_CACHE.get(prefix)
    if cached is not None:
        return copy.deepcopy(cached)
    path = _provinces_path(era_id)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):  # pragma: no cover - 数据损坏时降级为空表
        return {}
    if not isinstance(raw, dict):
        return {}
    provinces: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        entry = copy.deepcopy(value)
        entry.setdefault("province_id", str(key))
        entry.setdefault("id", str(key))
        provinces[str(key)] = entry
    _PROVINCE_CACHE[prefix] = provinces
    return copy.deepcopy(provinces)


def _owned_province_ids(country_id: str, provinces: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for pid, province in provinces.items():
        if str((province or {}).get("owner_id")) == country_id:
            ids.append(str(pid))
    return sorted(ids)


def sync_country_province_aggregates(
    countries: dict[str, dict[str, Any]],
    provinces: Mapping[str, Any] | None,
    *,
    tax_rate: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """把省份聚合回写国家容器（`manpower_pool`/`revenue`/`development_total`/`technology`…）。

    仅对拥有省份的国家覆写派生量，无省份国家保留原有字段（避免抹平配置层军备档案）。
    返回 `{country_id: aggregate}`，便于调用方直接回传前端或断言。
    """
    aggregates: dict[str, dict[str, Any]] = {}
    if not isinstance(countries, dict) or not provinces:
        return aggregates
    for country_id, entry in countries.items():
        if not isinstance(entry, dict):
            continue
        aggregate = aggregate_country_provinces(str(country_id), provinces, tax_rate=tax_rate)
        aggregates[str(country_id)] = aggregate
        if int(aggregate.get("province_count", 0)) <= 0:
            entry.setdefault("province_count", 0)
            continue
        entry["manpower_pool"] = round(float(aggregate["manpower_pool"]), 4)
        entry["revenue"] = round(float(aggregate["revenue"]), 4)
        entry["development_total"] = round(float(aggregate["development_total"]), 4)
        entry["technology"] = round(float(aggregate["technology"]), 4)
        entry["unrest_mean"] = round(float(aggregate["unrest_mean"]), 4)
        entry["province_count"] = int(aggregate["province_count"])
        entry["provinces"] = _owned_province_ids(str(country_id), provinces)
    return aggregates


def _feature_enabled(state: Any) -> bool:
    config = getattr(state, "config", None) or {}
    flags = config.get("feature_flags") or {}
    return bool(flags.get("phase2_enabled", False))


def _player_code(state: Any) -> str:
    config = getattr(state, "config", None) or {}
    return str(config.get("player_country") or "PLAYER")


def _spend_economy(state: Any, amount: float) -> None:
    metrics = getattr(state, "metrics", None)
    if not isinstance(metrics, dict):
        return
    metrics["economy"] = round(max(0.0, float(metrics.get("economy", 0.0)) - float(amount)), 2)


def act_province(state: Any, province_id: str, action: str) -> dict[str, Any]:
    """结算一个省份动作并同步国家级聚合。

    门控：`state.config["feature_flags"]["phase2_enabled"]` 为假 → 409；
    省份缺失 → 404；动作非法 → 400。
    """
    if not _feature_enabled(state):
        raise _engine_error(
            "Phase 2 省份交互尚未启用（feature_flags.phase2_enabled 为假）", 409
        )
    provinces = getattr(state, "provinces", None)
    if not isinstance(provinces, dict) or not provinces:
        provinces = {}
        setattr(state, "provinces", provinces)
    pid = str(province_id or "").strip()
    province = provinces.get(pid)
    if not isinstance(province, dict):
        raise _engine_error(f"省份不存在：{province_id}", 404)
    action_key = str(action or "").strip()
    if action_key not in PROVINCE_ACTIONS:
        raise _engine_error(
            f"不支持的省份动作：{action}（可选 {'/'.join(PROVINCE_ACTIONS)}）", 400
        )

    metrics = getattr(state, "metrics", None) or {}
    economy = float(metrics.get("economy", 0.0))
    player = _player_code(state)
    message = ""
    completed = False

    if action_key == "develop_invest":
        if economy < DEV_INVEST_ECONOMY_FLOOR:
            raise _engine_error(
                f"经济指标过低（{economy:.1f} < {DEV_INVEST_ECONOMY_FLOOR:.1f}），无法投资开发", 400
            )
        progress = float(province.get("dev_investment_progress", 0.0) or 0.0) + DEV_INVEST_PROGRESS
        _spend_economy(state, DEV_INVEST_ECONOMY_COST)
        if progress >= 1.0:
            province["development"] = round(
                float(province.get("development", 0.0) or 0.0)
                + DEV_INVEST_COMPLETION_DEVELOPMENT,
                2,
            )
            progress = round(progress - 1.0, 3)
            completed = True
            message = (
                f"{province.get('display_name') or pid} 开发完成：发展度 "
                f"+{DEV_INVEST_COMPLETION_DEVELOPMENT:.1f}，经济 -{DEV_INVEST_ECONOMY_COST:.1f}。"
            )
        else:
            province["development"] = round(float(province.get("development", 0.0) or 0.0), 2)
            message = (
                f"{province.get('display_name') or pid} 开发投资推进至 {progress:.2f}"
                f"（经济 -{DEV_INVEST_ECONOMY_COST:.1f}）。"
            )
        province["dev_investment_progress"] = round(progress, 3)
    elif action_key == "fortify":
        level = int(province.get("fort_level", 0) or 0)
        if level >= FORTIFY_MAX_LEVEL:
            raise _engine_error(
                f"{province.get('display_name') or pid} 堡垒已达上限 {FORTIFY_MAX_LEVEL} 级", 400
            )
        if economy < FORTIFY_ECONOMY_COST:
            raise _engine_error(
                f"经济指标过低（{economy:.1f} < {FORTIFY_ECONOMY_COST:.1f}），无法修筑堡垒", 400
            )
        province["fort_level"] = level + 1
        _spend_economy(state, FORTIFY_ECONOMY_COST)
        message = (
            f"{province.get('display_name') or pid} 堡垒升至 {level + 1} 级"
            f"（经济 -{FORTIFY_ECONOMY_COST:.1f}）。"
        )
    else:  # assault
        controller = str(province.get("controller_id") or province.get("owner_id") or "")
        if controller == player and float(province.get("occupation_progress", 0.0) or 0.0) <= 0.0:
            raise _engine_error(f"{province.get('display_name') or pid} 已由我方控制，无需强攻", 400)
        progress = min(
            ASSAULT_PROGRESS_CAP,
            float(province.get("occupation_progress", 0.0) or 0.0) + ASSAULT_PROGRESS,
        )
        province["occupation_progress"] = round(progress, 3)
        if progress >= ASSAULT_PROGRESS_CAP:
            province["controller_id"] = player
            completed = True
            message = f"{province.get('display_name') or pid} 强攻得手，已由我方军事控制。"
        else:
            message = (
                f"{province.get('display_name') or pid} 强攻推进至 {progress:.2f}"
                f"（占领上限 {ASSAULT_PROGRESS_CAP:.0f}）。"
            )

    countries = getattr(state, "countries", None)
    aggregates = (
        sync_country_province_aggregates(countries, provinces)
        if isinstance(countries, dict)
        else {}
    )
    owner = str(province.get("owner_id") or "")
    return {
        "success": True,
        "province_id": pid,
        "action": action_key,
        "message": message,
        "completed": bool(completed),
        "province": copy.deepcopy(province),
        "country_aggregate": copy.deepcopy(aggregates.get(owner) or {}),
        "country_aggregates": aggregates,
        "state_metrics": dict(metrics),
        "countries": countries if isinstance(countries, dict) else {},
    }
