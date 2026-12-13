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
import math
from collections.abc import Mapping
from typing import Any

from backend.errors import EngineError
from backend.paths import get_resource_path
from backend.province import aggregate_country_provinces, aggregate_provinces_by_owner
from backend.state_utils import clamp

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
    """构造 `EngineError`；错误类型已抽到 `backend.errors`，不再延迟导入 engine。"""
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
    # 单次 O(P) 遍历按 owner_id 分组，再逐国聚合（原实现为 O(C × P) 全表扫描）。
    by_owner = aggregate_provinces_by_owner(provinces, tax_rate=tax_rate)
    for country_id, entry in countries.items():
        if not isinstance(entry, dict):
            continue
        aggregate = by_owner.get(str(country_id))
        if aggregate is None:
            aggregate = aggregate_country_provinces(str(country_id), {}, tax_rate=tax_rate)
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


def _num(value: Any, default: float = 0.0) -> float:
    """安全浮点读取：非有限值（NaN/Inf）抬回默认值，避免污染聚合量。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _requires_player_control(state: Any, province: Mapping[str, Any], province_id: str) -> None:
    """`develop_invest` / `fortify` 只能作用于玩家自己所有且自己控制的省份。"""
    player = _player_code(state)
    owner = str(province.get("owner_id") or "")
    controller = str(province.get("controller_id") or owner or "")
    if owner == player and controller == player:
        return
    name = province.get("display_name") or province_id
    raise _engine_error(
        f"{name} 并非我国完全控制的领土（归属 {owner or '无'}，控制 {controller or '无'}），无法执行该动作",
        403,
    )


def _war_side(war: Mapping[str, Any], code: str) -> str | None:
    """返回 `code` 在该战争记录中的阵营（attackers / defenders）。"""
    for side in ("attackers", "defenders"):
        members = {str(item).strip().upper() for item in (war.get(side) or [])}
        if code in members:
            return side
    return None


def _is_at_war_with(state: Any, code: str) -> bool:
    """玩家与 `code` 是否处于一场活跃战争的对立阵营（`state.wars` / `active_wars`）。"""
    player = _player_code(state).strip().upper()
    target = str(code or "").strip().upper()
    if not target:
        return False

    def _active(war: Any) -> bool:
        if not isinstance(war, Mapping):
            return False
        status = str(war.get("status") or "active").strip().lower()
        return status in {"active", "ongoing"}

    def _opposed(war: Mapping[str, Any]) -> bool:
        player_side = _war_side(war, player)
        target_side = _war_side(war, target)
        return bool(player_side and target_side and player_side != target_side)

    wars = getattr(state, "wars", None)
    entries = wars.values() if isinstance(wars, Mapping) else (wars or [])
    for war in entries:
        if _active(war) and _opposed(war):
            return True

    active_wars = getattr(state, "active_wars", None)
    if isinstance(active_wars, Mapping):
        for enemy_code, war in active_wars.items():
            if not _active(war):
                continue
            if str(enemy_code).strip().upper() == target or _opposed(war):
                return True
    return False


def _spend_economy(state: Any, amount: float) -> None:
    metrics = getattr(state, "metrics", None)
    if not isinstance(metrics, dict):
        return
    metrics["economy"] = round(
        clamp(float(metrics.get("economy", 0.0)) - float(amount), 0.0, 100.0), 2
    )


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
        _requires_player_control(state, province, pid)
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
        _requires_player_control(state, province, pid)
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
        if not _is_at_war_with(state, controller):
            raise _engine_error("只能进攻交战敌方控制的省份", 400)
        last_assault = province.get("last_assault_turn")
        if last_assault is not None and int(_num(last_assault, -1)) == int(
            _num(getattr(state, "current_turn", 0), 0)
        ):
            raise _engine_error(
                f"{province.get('display_name') or pid} 本回合已强攻过，无法重复进攻", 400
            )
        province["last_assault_turn"] = int(_num(getattr(state, "current_turn", 0), 0))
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
