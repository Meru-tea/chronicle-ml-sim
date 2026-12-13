"""跨时代「多维数值 + 外交全链路」动态事件引擎（纯 Python 标准库实现）。

本模块是 E1 的核心域逻辑，负责把 **扮演国内政四维 / 外交记忆 / 他国状态 /
第三方大国博弈 / ML 风险信号** 组合成声明式事件条件，并完成：

* :func:`load_era_event_catalog` —— 通用模板 + 时代专属事件库 + 历史事件兜底合并；
* :func:`record_diplomacy_memory` —— 最近 4 回合高烈度外交行为记忆；
* :func:`evaluate_event_conditions` —— 全维度条件求值、目标国绑定、动态权重与归因；
* :func:`select_turn_event` —— 事件链优先 + SHA-256 确定性防 S/L 抽取；
* :func:`materialize_event` —— 模板插值、条件化选项解锁徽章；
* :func:`compute_brewing_situations` —— 酝酿局势 Top 3 预警；
* :func:`apply_event_option_effects` —— 完整大战略选项后果执行器。

设计约束：不依赖 Pydantic、不读写全局状态；`GameState` 与测试替身全部按
鸭子类型兼容（同时支持 `Mapping` 与属性对象），因此引擎可无痛接入或被单测替换。
"""

from __future__ import annotations

import copy
import contextvars
import hashlib
import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from backend.paths import get_resource_path

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

METRIC_KEYS: tuple[str, ...] = ("economy", "military", "society", "diplomacy")

EVENT_CATEGORIES: tuple[str, ...] = (
    "crisis",
    "opportunity",
    "diplomacy",
    "chain",
    "misc",
)

#: 需要写入 ``diplomacy_memory`` 的高烈度外交行为（与外交矩阵动作对齐）。
TRACKED_DIPLOMACY_ACTIONS: frozenset[str] = frozenset(
    {
        "declare_war",
        "alliance",
        "trade_pact",
        "deterrence",
        "break_alliance",
        "annex",
        "sue_peace_cede",
        "refuse_call_to_arms",
        "guarantee_independence",
        "demand_vassalage",
        "hre_emperor_transfer",
    }
)

DIPLOMACY_MEMORY_WINDOW_TURNS = 4
RECENT_DIPLOMACY_WINDOW_TURNS = 3
DEFAULT_CHAIN_DELAY_TURNS = 2

FIRED_ONCE_DEFAULT = True
MIN_FIRE_PROBABILITY = 0.72
MAX_FIRE_PROBABILITY = 0.96
NO_EVENT_STREAK_FLOOR = 0.92

TRIGGER_PROBABILITY_FLOOR = 0.72
TRIGGER_PROBABILITY_CEIL = 0.96

ACTION_CN: dict[str, str] = {
    "declare_war": "宣战",
    "alliance": "缔结同盟",
    "trade_pact": "签订商约",
    "deterrence": "武力威慑",
    "break_alliance": "撕毁同盟",
    "annex": "吞并",
    "sue_peace_cede": "割地求和",
    "refuse_call_to_arms": "拒绝盟约召唤",
    "guarantee_independence": "保障独立",
    "demand_vassalage": "要求附庸",
    "hre_emperor_transfer": "帝位转移",
}

RELATION_STATUSES: tuple[str, ...] = ("allied", "at_war", "hostile", "neutral", "trade")

TREATY_ACTION_ALIASES: dict[str, str] = {
    "form_alliance": "form_alliance",
    "alliance": "form_alliance",
    "break_alliance": "break_alliance",
    "trade_pact": "trade_pact",
    "trade": "trade_pact",
    "declare_war": "declare_war",
    "war": "declare_war",
    "force_peace": "force_peace",
    "peace": "force_peace",
}

TREATY_MEMORY_ACTION: dict[str, str] = {
    "form_alliance": "alliance",
    "break_alliance": "break_alliance",
    "trade_pact": "trade_pact",
    "declare_war": "declare_war",
}

PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

_COMPARATOR_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_min", "min"),
    ("_max", "max"),
    ("_lt", "lt"),
    ("_gt", "gt"),
    ("_le", "le"),
    ("_ge", "ge"),
)

#: 顶层条件键（`event` 与 `event["conditions"]` 均支持）。
_CONDITION_KEYS: tuple[str, ...] = (
    "year_min",
    "year_max",
    "turn_min",
    "turn_max",
    "player_metrics",
    "has_flags",
    "not_flags",
    "recent_diplomacy",
    "ml_risk_gt",
    "ml_risk_lt",
    "ml_bayes_gt",
    "ml_bayes_lt",
    "ml_anomaly",
    "target",
    "third_party_pair",
    "any_of",
    "all_of",
    "stability_lt",
    "stability_gt",
    "reputation_lt",
    "reputation_gt",
    "manpower_lt",
    "manpower_gt",
    "regime_meter_lt",
    "regime_meter_gt",
    "active_wars_min",
    "active_wars_max",
    "ally_count_min",
    "ally_count_max",
    "unrest_gt",
    "unrest_lt",
)

_UNLOCK_LABELS: dict[str, str] = {
    "reputation_gt": "需外交声誉 > {value}",
    "stability_gt": "需稳定度 > {value}",
    "has_ally": "需存在同盟盟友",
    "allied_with": "需与 {value} 保持同盟",
    "economy_gt": "需经济 > {value}",
    "military_gt": "需军力 > {value}",
    "has_flags": "需完成前序铺垫",
    "reputation_lt": "需外交声誉 < {value}",
}

_ACTION_TEXT: dict[str, str] = ACTION_CN


class EventEngineError(RuntimeError):
    """事件引擎通用错误。"""


class EventOptionLockedError(EventEngineError):
    """选项尚未解锁却被执行。"""


# --------------------------------------------------------------------------- #
# 通用鸭子类型工具
# --------------------------------------------------------------------------- #


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """鸭子类型字段读取：同时支持 ``Mapping`` 与属性对象（``None`` 视为缺失）。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key)
        return default if value is None else value
    value = getattr(obj, key, None)
    return default if value is None else value


def _set_field(obj: Any, key: str, value: Any) -> None:
    if isinstance(obj, MutableMapping):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return list(value.values())
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(value)))


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _hash_unit(*parts: Any) -> float:
    """SHA-256 确定性哈希 → ``[0, 1)`` 均匀分布（防 S/L 用）。"""
    payload = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _interp(value: Any, bindings: Mapping[str, Any]) -> Any:
    """把 ``{target}`` / ``{target_name}`` 等占位符替换为绑定值（未知占位符原样保留）。"""
    if not isinstance(value, str):
        return value

    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in bindings and bindings[key] is not None:
            return str(bindings[key])
        return match.group(0)

    return PLACEHOLDER_RE.sub(repl, value)


def _interp_obj(value: Any, bindings: Mapping[str, Any], *, map_keys: bool = False) -> Any:
    """递归插值容器（列表 / 映射 / 字符串）。"""
    if isinstance(value, str):
        return _interp(value, bindings)
    if isinstance(value, list):
        return [_interp_obj(item, bindings, map_keys=map_keys) for item in value]
    if isinstance(value, tuple):
        return tuple(_interp_obj(item, bindings, map_keys=map_keys) for item in value)
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            new_key = _interp(key, bindings) if map_keys and isinstance(key, str) else key
            result[new_key] = _interp_obj(item, bindings, map_keys=map_keys)
        return result
    return value


def _player_code(state: Any) -> str:
    code = _field(state, "player_country", None)
    if code:
        return str(code).strip().upper()
    config = _as_mapping(_field(state, "config", {}))
    return str(config.get("player_country", "PLAYER")).strip().upper()


def _player_name(state: Any) -> str:
    config = _as_mapping(_field(state, "config", {}))
    name = config.get("player_country_name")
    if name:
        return str(name)
    entry = _player_entry(state)
    return str(_field(entry, "display_name", _player_code(state)) or _player_code(state))


def _player_metrics(state: Any) -> dict[str, float]:
    raw = _field(state, "metrics", {}) or {}
    if not isinstance(raw, Mapping):
        raw = _field(state, "state_metrics", {}) or {}
    metrics: dict[str, float] = {}
    for key in METRIC_KEYS:
        metrics[key] = _as_float(raw.get(key, 0.0) if isinstance(raw, Mapping) else 0.0)
    return metrics


def _countries(state: Any) -> dict[str, dict[str, Any]]:
    raw = _field(state, "countries", {}) or {}
    if not isinstance(raw, Mapping):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for code, entry in raw.items():
        if isinstance(entry, Mapping):
            item = dict(entry)
        else:
            item = {
                key: getattr(entry, key)
                for key in ("name", "display_name", "tier", "metrics", "stability")
                if hasattr(entry, key)
            }
        result[str(code).strip().upper()] = item
    return result


def _player_entry(state: Any) -> dict[str, Any]:
    return _countries(state).get(_player_code(state), {})


def _neighbors(state: Any) -> list[dict[str, Any]]:
    raw = _field(state, "neighbors", []) or []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _active_wars(state: Any) -> dict[str, dict[str, Any]]:
    raw = _field(state, "active_wars", {}) or {}
    if isinstance(raw, Mapping):
        return {str(code).upper(): dict(war) for code, war in raw.items() if isinstance(war, Mapping)}
    result: dict[str, dict[str, Any]] = {}
    for war in _as_list(raw):
        if isinstance(war, Mapping) and war.get("enemy_code"):
            result[str(war["enemy_code"]).upper()] = dict(war)
    return result


def _treaties(state: Any) -> list[dict[str, Any]]:
    return [dict(item) for item in _as_list(_field(state, "treaties", [])) if isinstance(item, Mapping)]


def _player_manpower(state: Any) -> float:
    entry = _player_entry(state)
    pool = _field(entry, "manpower_pool", None)
    if pool is not None:
        return _as_float(pool)
    return _as_float(_field(state, "manpower", 0.0))


def _regime_meter(state: Any) -> float:
    regime = _as_mapping(_field(state, "regime_state", {}))
    for key in ("meter_value", "meter", "regime_meter"):
        if key in regime:
            return _as_float(regime[key], 50.0)
    return _as_float(_field(state, "regime_meter", 50.0), 50.0)


def _ally_codes(state: Any) -> list[str]:
    player = _player_code(state)
    codes: set[str] = set()
    for treaty in _treaties(state):
        kind = str(treaty.get("type") or treaty.get("action") or "").lower()
        if kind != "alliance":
            continue
        parties = [str(item).upper() for item in _as_list(treaty.get("parties"))]
        if player in parties:
            codes.update(code for code in parties if code != player)
    for neighbor in _neighbors(state):
        if str(neighbor.get("status", "")).lower() == "allied":
            codes.add(str(neighbor.get("code", "")).upper())
    codes.discard("")
    codes.discard(player)
    return sorted(codes)


def _player_provinces(state: Any) -> list[dict[str, Any]]:
    player = _player_code(state)
    raw = _field(state, "provinces", {}) or {}
    provinces: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        iterable = raw.values()
    else:
        iterable = _as_list(raw)
    for item in iterable:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("owner_id", "")).upper() != player:
            continue
        provinces.append(dict(item))
    provinces.sort(key=lambda p: str(p.get("province_id") or p.get("id") or ""))
    return provinces


def _mean_unrest(state: Any) -> float:
    provinces = _player_provinces(state)
    if not provinces:
        return 0.0
    return sum(_as_float(p.get("unrest", 0.0)) for p in provinces) / len(provinces)


def _prediction_risk(prediction: Any) -> float:
    value = _field(prediction, "stacking_consensus", None)
    if isinstance(value, Mapping):
        risk = _field(value, "war_risk", None)
        if risk is not None:
            return _as_float(risk, 0.0)
    elif value is not None:
        risk = getattr(value, "war_risk", None)
        if risk is not None:
            return _as_float(risk, 0.0)
    for key in ("war_risk", "stacking_risk"):
        raw = _field(prediction, key, None)
        if raw is not None:
            return _as_float(raw, 0.0)
    return 0.0


def _prediction_bayes(prediction: Any) -> float:
    return _as_float(_field(prediction, "bayes_crisis_prob", 0.0), 0.0)


def _prediction_anomaly(prediction: Any) -> bool:
    return bool(_field(prediction, "is_anomaly", False))


# --------------------------------------------------------------------------- #
# (A) 事件库加载与合并
# --------------------------------------------------------------------------- #


def _extract_events(payload: Any) -> list[dict[str, Any]]:
    """兼容 ``list`` / ``{"events": [...]}`` / ``{"templates": [...]}`` 三种写法。"""
    if isinstance(payload, Mapping):
        for key in ("events", "templates", "catalog", "items"):
            if key in payload:
                return _extract_events(payload[key])
        return []
    if isinstance(payload, list):
        return [dict(event) for event in payload if isinstance(event, Mapping) and event.get("id")]
    return []


def _load_json_events(relative_path: str) -> list[dict[str, Any]]:
    try:
        path = get_resource_path(relative_path)
    except Exception:  # pragma: no cover - 资源路径损坏时优雅降级
        logger.warning("事件资源路径解析失败：%s", relative_path, exc_info=True)
        return []
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return _extract_events(payload)


def _era_prefix(era_id: str) -> str:
    key = str(era_id or "").strip().lower()
    return key.split("_", 1)[0] or "era1"


def load_era_event_catalog(era_id: str, state: Any = None) -> list[dict[str, Any]]:
    """加载并合并跨时代事件库。

    优先级（后者覆写前者同 ``id`` 事件）：

    1. ``state.config["historical_events"]`` —— 旧版固定年份史实事件兜底；
    2. ``backend/era_configs/events_common.json`` —— 跨时代动态模板；
    3. ``backend/era_configs/events_eraN.json`` —— 时代专属条件化事件。

    任何文件缺失 / 解析失败都优雅降级为空列表，绝不阻断回合推进。
    """
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def _merge(events: Iterable[dict[str, Any]]) -> None:
        for event in events:
            event_id = str(event.get("id") or "").strip()
            if not event_id:
                continue
            if event_id not in merged:
                order.append(event_id)
            merged[event_id] = event

    historical: list[dict[str, Any]] = []
    if state is not None:
        config = _as_mapping(_field(state, "config", {}))
        historical = _extract_events({"events": config.get("historical_events") or []})
    _merge(historical)

    _merge(_load_json_events("backend/era_configs/events_common.json"))
    _merge(_load_json_events(f"backend/era_configs/events_{_era_prefix(era_id)}.json"))

    return [copy.deepcopy(merged[event_id]) for event_id in order]


# --------------------------------------------------------------------------- #
# (B) 外交记忆
# --------------------------------------------------------------------------- #


def _diplomacy_memory(state: Any) -> list[dict[str, Any]]:
    raw = _field(state, "diplomacy_memory", None)
    if raw is None:
        raw = []
        _set_field(state, "diplomacy_memory", raw)
    if isinstance(raw, list):
        return raw
    converted = [dict(item) for item in _as_list(raw) if isinstance(item, Mapping)]
    _set_field(state, "diplomacy_memory", converted)
    return converted


def _country_name(state: Any, code: str) -> str:
    """O(1) 国家名查询：先查 `state.countries` / `state.polities`，再回退到邻国。

    旧实现每次都调 `_build_country_pool`（逐事件重建全场国家池），
    是事件评估与预警计算的头号热点。现在只做字典直查；如需完整名称回退，
    才走当前作用域内已构建的国家池 / 邻国列表。
    """
    key = str(code or "").strip().upper()
    if not key:
        return ""
    if key == _player_code(state):
        return _player_name(state)
    for container in ("countries", "polities"):
        table = _field(state, container, None)
        if isinstance(table, Mapping):
            entry = table.get(key)
            if isinstance(entry, Mapping):
                name = entry.get("display_name") or entry.get("name")
                if name:
                    return str(name)
    for neighbor in _neighbors(state):
        if str(neighbor.get("code") or "").strip().upper() == key:
            name = neighbor.get("display_name") or neighbor.get("name")
            if name:
                return str(name)
    active = _ACTIVE_COUNTRY_POOL.get()
    if active is not None and active[0] == id(state):
        entry = active[1].get(key) or {}
        return str(entry.get("display_name") or entry.get("name") or key)
    return key


def record_diplomacy_memory(
    state: Any,
    action: str,
    target_code: str,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """记录最近 4 回合高烈度外交行为，并自动裁剪过期记录。"""
    turn = _as_int(_field(state, "current_turn", 0))
    year = _as_int(_field(state, "year", 0))
    memory = _diplomacy_memory(state)
    entry = {
        "turn": turn,
        "year": year,
        "action": str(action),
        "target_code": str(target_code or "").strip().upper(),
        "target_name": _country_name(state, target_code),
        "extra": dict(extra or {}),
    }
    memory.append(entry)
    # 保留最近 4 回合（含当前回合）的记录。
    memory[:] = [
        item
        for item in memory
        if turn - _as_int(item.get("turn", turn)) < DIPLOMACY_MEMORY_WINDOW_TURNS
    ]
    return entry


def _recent_diplomacy_hits(state: Any, actions: Iterable[str]) -> list[dict[str, Any]]:
    wanted = {str(action) for action in actions}
    turn = _as_int(_field(state, "current_turn", 0))
    hits: list[dict[str, Any]] = []
    for item in _diplomacy_memory(state):
        if not isinstance(item, Mapping):
            continue
        if str(item.get("action")) not in wanted:
            continue
        if turn - _as_int(item.get("turn", turn)) >= RECENT_DIPLOMACY_WINDOW_TURNS:
            continue
        hits.append(dict(item))
    hits.sort(key=lambda item: (-_as_int(item.get("turn", 0)), str(item.get("action", ""))))
    return hits


# --------------------------------------------------------------------------- #
# 旗标存储（兼容 `event_flags` 集合与旧 `flags` 列表）
# --------------------------------------------------------------------------- #


def _flags(state: Any) -> set[str]:
    flags: set[str] = set()
    event_flags = _field(state, "event_flags", None)
    if isinstance(event_flags, (set, list, tuple)):
        flags.update(str(item) for item in event_flags if str(item))
    legacy = _field(state, "flags", None)
    if isinstance(legacy, (set, list, tuple)):
        flags.update(str(item) for item in legacy if str(item))
    return flags


def _set_flag(state: Any, flag: str) -> None:
    name = str(flag or "").strip()
    if not name:
        return
    event_flags = _field(state, "event_flags", None)
    if event_flags is None:
        try:
            _set_field(state, "event_flags", set())
            event_flags = _field(state, "event_flags", set())
        except Exception:  # pragma: no cover - 不可写对象
            logger.warning("写入 event_flags 失败，退化为只读判断", exc_info=True)
            event_flags = None
    if isinstance(event_flags, set):
        event_flags.add(name)
    elif isinstance(event_flags, list):
        if name not in event_flags:
            event_flags.append(name)
    legacy = _field(state, "flags", None)
    if isinstance(legacy, list) and name not in legacy:
        legacy.append(name)
    elif isinstance(legacy, set):
        legacy.add(name)


def _clear_flag(state: Any, flag: str) -> None:
    name = str(flag or "").strip()
    for key in ("event_flags", "flags"):
        store = _field(state, key, None)
        if isinstance(store, set):
            store.discard(name)
        elif isinstance(store, list):
            store[:] = [item for item in store if str(item) != name]


# --------------------------------------------------------------------------- #
# 他国候选池与外交状态
# --------------------------------------------------------------------------- #


def _matrix_relation(state: Any, code_a: str, code_b: str, default: float = 0.0) -> float:
    relations = _field(state, "relations", {}) or {}
    if not isinstance(relations, Mapping):
        return default
    row = relations.get(str(code_a).upper())
    if isinstance(row, Mapping):
        value = row.get(str(code_b).upper())
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return default


def _set_matrix_relation(state: Any, code_a: str, code_b: str, value: float) -> None:
    relations = _field(state, "relations", None)
    if not isinstance(relations, MutableMapping):
        relations = {}
        _set_field(state, "relations", relations)
    a, b = str(code_a).upper(), str(code_b).upper()
    row_a = relations.get(a)
    if not isinstance(row_a, MutableMapping):
        row_a = {}
        relations[a] = row_a
    row_a[b] = round(value, 2)
    row_b = relations.get(b)
    if not isinstance(row_b, MutableMapping):
        row_b = {}
        relations[b] = row_b
    row_b[a] = round(value, 2)


def _diplomatic_status(state: Any, code: str, relation: float, entry: Mapping[str, Any]) -> str:
    player = _player_code(state)
    if code in _active_wars(state):
        return "at_war"
    neighbor_status = str(entry.get("status") or "").lower()
    if neighbor_status == "at_war":
        return "at_war"
    has_alliance = False
    has_trade = False
    for treaty in _treaties(state):
        kind = str(treaty.get("type") or treaty.get("action") or "").lower()
        parties = {str(item).upper() for item in _as_list(treaty.get("parties"))}
        if not {player, code}.issubset(parties):
            continue
        if kind == "alliance":
            has_alliance = True
        elif kind in {"trade", "trade_pact", "financial"}:
            has_trade = True
    if has_alliance or neighbor_status == "allied":
        return "allied"
    if has_trade or neighbor_status == "trade":
        return "trade"
    if neighbor_status in {"hostile", "enemy"}:
        return "hostile"
    if relation <= -20.0:
        return "hostile"
    return "neutral"


def _build_country_pool(state: Any, *, include_player: bool = False) -> dict[str, dict[str, Any]]:
    """合并 ``state.countries`` 与 ``state.neighbors``，返回 ``code -> 视图``。"""
    player = _player_code(state)
    pool: dict[str, dict[str, Any]] = {}
    for code, entry in _countries(state).items():
        tier = str(entry.get("tier") or "minor")
        if tier in {"aggregate", "non_territorial"}:
            continue
        metrics = _as_mapping(entry.get("metrics"))
        pool[code] = {
            "code": code,
            "name": str(entry.get("name") or code),
            "display_name": str(entry.get("display_name") or entry.get("name") or code),
            "tier": tier,
            "metrics": {key: _as_float(metrics.get(key, 50.0), 50.0) for key in METRIC_KEYS},
            "stability": _as_float(entry.get("stability", 0.0)),
            "reputation": _as_float(entry.get("reputation", 50.0), 50.0),
            "cinc": _as_float(entry.get("cinc", 0.0)),
            "standing_army": _as_float(entry.get("standing_army", 0.0)),
            "manpower_pool": _as_float(entry.get("manpower_pool", 0.0)),
            "is_hre_emperor": bool(entry.get("is_hre_emperor", False)),
            "hre_member": entry.get("hre_member", "none"),
            "status": str(entry.get("status") or "active").lower(),
            "capital_province": entry.get("capital_province"),
        }
    for neighbor in _neighbors(state):
        code = str(neighbor.get("code") or "").strip().upper()
        if not code:
            continue
        base = pool.get(code, {})
        base.update(
            {
                "code": code,
                "name": str(neighbor.get("name") or base.get("name") or code),
                "display_name": str(
                    neighbor.get("display_name") or base.get("display_name") or code
                ),
                "cinc": _as_float(neighbor.get("cinc", base.get("cinc", 0.0))),
                "status": str(neighbor.get("status") or base.get("status") or "active").lower(),
                "relation_neighbor": _as_float(neighbor.get("relation", 0.0)),
            }
        )
        base.setdefault("tier", "major")
        pool[code] = base

    relations = _field(state, "relations", {}) or {}
    player_row = relations.get(player) if isinstance(relations, Mapping) else None
    for code, entry in pool.items():
        relation = entry.get("relation_neighbor")
        if relation is None:
            relation = (
                player_row.get(code)
                if isinstance(player_row, Mapping)
                else None
            )
        relation = _as_float(relation, 0.0)
        entry["relation"] = relation
        entry["diplomacy_status"] = _diplomatic_status(state, code, relation, entry)

    if not include_player:
        pool.pop(player, None)
    return pool


#: 当前调用作用域内的国家池（避免 `select_turn_event` / `compute_brewing_situations`
#: 每评估一个事件就全量重建一次）。ContextVar 保证多线程下的隔离。
_ACTIVE_COUNTRY_POOL: contextvars.ContextVar[
    tuple[int, dict[str, dict[str, Any]]] | None
] = contextvars.ContextVar("chronicle_event_country_pool", default=None)


def _country_pool_scope(state: Any):
    """构建一次包含玩家的国家池，并在 `with` 作用域内复用。"""
    import contextlib

    @contextlib.contextmanager
    def _scope():
        token = _ACTIVE_COUNTRY_POOL.set(
            (id(state), _build_country_pool(state, include_player=True))
        )
        try:
            yield
        finally:
            _ACTIVE_COUNTRY_POOL.reset(token)

    return _scope()


def _country_pool(
    state: Any, *, include_player: bool = False
) -> dict[str, dict[str, Any]]:
    """优先复用当前作用域已构建的国家池，否则现构。"""
    active = _ACTIVE_COUNTRY_POOL.get()
    if active is not None and active[0] == id(state):
        pool = active[1]
    else:
        return _build_country_pool(state, include_player=include_player)
    if include_player:
        return pool
    player = _player_code(state)
    return {code: entry for code, entry in pool.items() if code != player}


def _military_strength(entry: Mapping[str, Any], metrics: Mapping[str, float]) -> float:
    """目标军力近似：常备军优先，其次国力 CINC，最后回退军力指标。"""
    military_metric = _as_float(metrics.get("military", 50.0), 50.0)
    standing = _as_float(entry.get("standing_army", 0.0))
    cinc = _as_float(entry.get("cinc", 0.0))
    if standing > 0:
        base = standing
    elif cinc > 0:
        base = cinc * 100.0
    else:
        base = max(1.0, military_metric)
    return max(0.5, base * (0.5 + military_metric / 100.0))


def _player_military_strength(state: Any) -> float:
    entry = _player_entry(state)
    metrics = _player_metrics(state)
    config = _as_mapping(_field(state, "config", {}))
    if not entry:
        entry = {"cinc": _as_float(config.get("player_cinc", 0.1), 0.1)}
    return _military_strength(entry, metrics)


def _resolve_code_variants(era_id: str, raw: str) -> set[str]:
    variants = {str(raw or "").strip().upper()}
    try:  # 别名表只做增强，加载失败不影响主流程
        from backend.code_aliases import resolve_actor_code, resolve_geo_code

        variants.add(str(resolve_geo_code(era_id, raw)).upper())
        variants.add(str(resolve_actor_code(era_id, raw)).upper())
    except Exception:
        logger.warning("解析国码别名失败：era=%s raw=%s", era_id, raw, exc_info=True)
    variants.discard("")
    return variants


# 事件条件里常见「条约类型」写法（alliance / trade_pact），外交状态用「阵营」写法
# （allied / trade）。两种词汇双向归一，否则 status_not_in: ["alliance"] 永远命中不了。
_STATUS_ALIASES = {
    "alliance": "allied",
    "trade_pact": "trade",
    "non_aggression_pact": "truce",
    "war": "at_war",
}


def _status_variants(values: Any) -> set[str]:
    """把状态词展开为等价集合（alliance <-> allied 等），保持原词以便向后兼容。"""
    variants: set[str] = set()
    for item in _as_list(values):
        key = str(item or "").strip().lower()
        if not key:
            continue
        variants.add(key)
        alias = _STATUS_ALIASES.get(key)
        if alias:
            variants.add(alias)
        for canonical, equivalent in _STATUS_ALIASES.items():
            if key == equivalent:
                variants.add(canonical)
    return variants


def _relation_match(value: float, block: Mapping[str, Any], prefix: str = "relation") -> bool:
    low = block.get(f"{prefix}_lt")
    high = block.get(f"{prefix}_gt")
    if low is not None and not value < _as_float(low):
        return False
    if high is not None and not value > _as_float(high):
        return False
    return True


def _candidate_matches_target(entry: Mapping[str, Any], block: Mapping[str, Any], state: Any) -> bool:
    relation = _as_float(entry.get("relation", 0.0))
    if not _relation_match(relation, block, "relation"):
        return False
    status = str(entry.get("diplomacy_status", "neutral"))
    if "status_in" in block:
        allowed = _status_variants(block.get("status_in"))
        if allowed and status.lower() not in allowed:
            return False
    if "status_not_in" in block:
        denied = _status_variants(block.get("status_not_in"))
        if status.lower() in denied:
            return False
    metrics = _as_mapping(entry.get("metrics"))
    if "economy_lt" in block and not _as_float(metrics.get("economy", 50.0)) < _as_float(
        block.get("economy_lt")
    ):
        return False
    if "economy_gt" in block and not _as_float(metrics.get("economy", 50.0)) > _as_float(
        block.get("economy_gt")
    ):
        return False
    if "stability_lt" in block and not _as_float(entry.get("stability", 0.0)) < _as_float(
        block.get("stability_lt")
    ):
        return False
    if "stability_gt" in block and not _as_float(entry.get("stability", 0.0)) > _as_float(
        block.get("stability_gt")
    ):
        return False
    if "is_hre_emperor" in block and bool(entry.get("is_hre_emperor", False)) != bool(
        block.get("is_hre_emperor")
    ):
        return False
    if "hre_member" in block:
        expected = block.get("hre_member")
        actual = str(entry.get("hre_member", "none"))
        if isinstance(expected, bool):
            if (actual != "none") != expected:
                return False
        elif isinstance(expected, (list, tuple, set)):
            if actual not in {str(item) for item in expected}:
                return False
        elif actual != str(expected):
            return False
    ratio_low = block.get("military_ratio_gt")
    ratio_high = block.get("military_ratio_lt")
    if ratio_low is not None or ratio_high is not None:
        player_strength = _player_military_strength(state)
        ratio = _military_strength(entry, metrics) / max(1e-6, player_strength)
        if ratio_low is not None and not ratio > _as_float(ratio_low):
            return False
        if ratio_high is not None and not ratio < _as_float(ratio_high):
            return False
    return True


def _evaluate_target(
    block: Mapping[str, Any],
    state: Any,
    preset_bindings: Mapping[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    """他国状态匹配：返回 ``(ok, reason, bindings)``。"""
    if not isinstance(block, Mapping) or not block:
        return True, "", {}

    prefix = str(block.get("bind_as") or "target")
    pool = _country_pool(state)
    if not pool:
        return False, "境内尚无可用他国情报", {}

    explicit = block.get("code")
    candidate_codes: list[str] = []
    if explicit:
        variants = _resolve_code_variants(str(_field(state, "era_id", "")), str(explicit))
        candidate_codes = sorted(code for code in pool if code in variants)
        if not candidate_codes:
            return False, f"未能找到目标国 {explicit}", {}
    else:
        preset_code = str(preset_bindings.get(prefix) or "").strip().upper()
        if preset_code and preset_code in pool:
            candidate_codes = [preset_code]
        elif block.get("any_major"):
            candidate_codes = sorted(
                code for code, entry in pool.items() if str(entry.get("tier")) == "major"
            )
        else:
            candidate_codes = sorted(pool)
        if not candidate_codes:
            return False, "未找到满足条件的主要国家", {}

    matches: list[tuple[tuple[float, ...], str, dict[str, Any]]] = []
    for code in candidate_codes:
        entry = pool[code]
        if not _candidate_matches_target(entry, block, state):
            continue
        relation = _as_float(entry.get("relation", 0.0))
        if "military_ratio_gt" in block:
            ratio = _military_strength(entry, _as_mapping(entry.get("metrics"))) / max(
                1e-6, _player_military_strength(state)
            )
            sort_key: tuple[float, ...] = (-ratio, relation, 0.0)
        elif "relation_lt" in block:
            sort_key = (relation, 0.0, 0.0)
        else:
            sort_key = (relation, -_as_float(entry.get("cinc", 0.0)), 0.0)
        matches.append((sort_key, code, entry))

    if not matches:
        return False, "周边暂无满足条件的他国", {}

    matches.sort(key=lambda item: (item[0], item[1]))
    _, code, entry = matches[0]
    name = str(entry.get("display_name") or entry.get("name") or code)
    relations = {
        prefix: code,
        f"{prefix}_name": name,
        "target_code": code,
        "target_name": name,
    }
    if prefix != "target":
        relations.setdefault("target", code)
        relations.setdefault("target_name", name)

    reason = _target_reason(block, code, name, entry, state)
    return True, reason, relations


def _target_reason(
    block: Mapping[str, Any],
    code: str,
    name: str,
    entry: Mapping[str, Any],
    state: Any,
) -> str:
    relation = _as_float(entry.get("relation", 0.0))
    status = str(entry.get("diplomacy_status", "neutral"))
    if "relation_lt" in block:
        return f"{name} 对我方好感已降至 {relation:.0f}"
    if "relation_gt" in block:
        return f"{name} 与我方商路与使节往来密切（好感 {relation:.0f}）"
    if status == "allied":
        return f"盟友 {name} 正等待我国履行盟约"
    if status == "at_war":
        return f"{name} 与我方仍处于交战状态"
    if status == "trade":
        return f"{name} 的商约正进入重审程序"
    if block.get("any_major"):
        return f"主要强国 {name} 正在关注我国动向"
    return f"{name} 已进入外交接触窗口（好感 {relation:.0f}）"


def _evaluate_third_party(
    block: Mapping[str, Any],
    state: Any,
    preset_bindings: Mapping[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(block, Mapping) or not block:
        return True, "", {}

    pool = _country_pool(state)
    if len(pool) < 2:
        return False, "第三方情报不足，无法判断大国博弈", {}

    pair: tuple[str, str] | None = None
    explicit_codes = [_str(x) for x in _as_list(block.get("codes")) if _str(x)]
    if explicit_codes:
        resolved: list[str] = []
        for raw in explicit_codes[:2]:
            variants = _resolve_code_variants(str(_field(state, "era_id", "")), raw)
            hit = sorted(code for code in pool if code in variants)
            if not hit:
                return False, f"未能找到第三方国家 {raw}", {}
            resolved.append(hit[0])
        if len(resolved) < 2 or resolved[0] == resolved[1]:
            return False, "第三方双国指定无效", {}
        pair = (resolved[0], resolved[1])
    else:
        preset_a = str(preset_bindings.get("third_a") or "").strip().upper()
        preset_b = str(preset_bindings.get("third_b") or "").strip().upper()
        if preset_a in pool and preset_b in pool and preset_a != preset_b:
            pair = (preset_a, preset_b)
        else:
            majors = sorted(code for code, entry in pool.items() if str(entry.get("tier")) == "major")
            candidates = majors if len(majors) >= 2 else sorted(pool)
            best: tuple[float, str, str] | None = None
            for index, code_a in enumerate(candidates):
                for code_b in candidates[index + 1 :]:
                    relation = _matrix_relation(
                        state, code_a, code_b, default=_as_float(pool[code_b].get("relation", 0.0))
                    )
                    key = (relation, code_a, code_b)
                    if best is None or key < best:
                        best = key
            if best is None:
                return False, "未能找到适合斡旋的第三方双国", {}
            pair = (best[1], best[2])

    code_a, code_b = pair
    if code_a not in pool or code_b not in pool:
        return False, "第三方国家不存在", {}

    relation = _matrix_relation(
        state,
        code_a,
        code_b,
        default=min(
            _as_float(pool[code_a].get("relation", 0.0)),
            _as_float(pool[code_b].get("relation", 0.0)),
        ),
    )
    if "relation_lt" in block and not relation < _as_float(block.get("relation_lt")):
        return False, "第三方双国尚未走到剑拔弩张", {}
    if "relation_gt" in block and not relation > _as_float(block.get("relation_gt")):
        return False, "第三方双国关系已缓和", {}
    expected_war = block.get("at_war")
    if expected_war is not None:
        at_war = relation <= -55.0
        if bool(expected_war) != at_war:
            return False, "第三方双国并未爆发直接冲突", {}

    name_a = str(pool[code_a].get("display_name") or pool[code_a].get("name") or code_a)
    name_b = str(pool[code_b].get("display_name") or pool[code_b].get("name") or code_b)
    bindings = {
        "third_a": code_a,
        "third_a_name": name_a,
        "third_b": code_b,
        "third_b_name": name_b,
    }
    reason = f"{name_a} 与 {name_b} 关系降至 {relation:.0f}，周边格局正在撕裂"
    return True, reason, bindings


def _str(value: Any) -> str:
    return str(value or "").strip()


# --------------------------------------------------------------------------- #
# 条件求值
# --------------------------------------------------------------------------- #


def _event_conditions(event: Mapping[str, Any]) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    nested = event.get("conditions")
    if isinstance(nested, Mapping):
        conditions.update(nested)
    for key in _CONDITION_KEYS:
        if key in event:
            conditions[key] = event[key]
    return conditions


def _parse_metric_key(key: str) -> tuple[str, str] | None:
    """把 ``ml_risk_gt`` / ``active_wars_min`` 拆成 ``(base, comparator)``。"""
    for suffix, comparator in _COMPARATOR_SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix):
            return key[: -len(suffix)], comparator
    return None


def _condition_actual(key: str, state: Any, prediction: Any) -> float | None:
    base = key.split(".", 1)[1] if key.startswith("player_metrics.") else key
    if base in METRIC_KEYS:
        return _player_metrics(state).get(base, 0.0)
    if base == "stability":
        return _as_float(_field(state, "stability", 0.0))
    if base == "reputation":
        return _as_float(_field(state, "reputation", 50.0), 50.0)
    if base == "manpower":
        return _player_manpower(state)
    if base in {"regime_meter", "regime"}:
        return _regime_meter(state)
    if base == "active_wars":
        return float(len(_active_wars(state)))
    if base == "ally_count":
        return float(len(_ally_codes(state)))
    if base == "unrest":
        return _mean_unrest(state)
    if base == "year":
        return float(_as_int(_field(state, "year", 0)))
    if base == "turn":
        return float(_as_int(_field(state, "current_turn", 0)))
    if base == "ml_risk":
        return _prediction_risk(prediction)
    if base == "ml_bayes":
        return _prediction_bayes(prediction)
    if base in {"budget", "budget_limit"}:
        return _as_float(_field(state, "budget_limit", 0.0))
    if base == "diplomacy_points":
        return _as_float(_field(state, "diplomacy_points", 0))
    return None


def _compare(actual: float, comparator: str, expected: float) -> bool:
    if comparator == "lt":
        return actual < expected
    if comparator == "gt":
        return actual > expected
    if comparator == "le":
        return actual <= expected
    if comparator == "ge":
        return actual >= expected
    if comparator == "min":
        return actual >= expected
    if comparator == "max":
        return actual <= expected
    return False


_METRIC_CN = {
    "economy": "经济",
    "military": "军力",
    "society": "社会",
    "diplomacy": "外交",
}


def _condition_reason(key: str, expected: Any, actual: float) -> str:
    base = key.split(".", 1)[1] if key.startswith("player_metrics.") else key
    parsed = _parse_metric_key(base)
    metric = parsed[0] if parsed else base
    if metric in _METRIC_CN:
        label = _METRIC_CN[metric]
        if parsed and parsed[1] == "lt":
            return f"{label}指标仅 {actual:.0f}，低于 {_as_float(expected):.0f}"
        return f"{label}指标达 {actual:.0f}，高于 {_as_float(expected):.0f}"
    if metric == "stability":
        return f"稳定度 {actual:+.1f}（阈值 {_as_float(expected):+.1f}）"
    if metric == "reputation":
        return f"外交声誉 {actual:.0f}（阈值 {_as_float(expected):.0f}）"
    if metric == "manpower":
        return f"可动员人力 {actual:.0f}"
    if metric in {"regime_meter", "regime"}:
        return f"政体稳固度 {actual:.0f}"
    if metric == "active_wars":
        return f"同时进行 {int(actual)} 场战争"
    if metric == "ally_count":
        return f"现有 {int(actual)} 个同盟盟友"
    if metric == "unrest":
        return f"地方平均动荡 {actual:.0f}"
    if metric == "ml_risk":
        return f"ML 战争风险升至 {actual:.2f}"
    if metric == "ml_bayes":
        return f"贝叶斯危机后验 {actual:.2f}"
    if metric == "year":
        return f"时局已至 {int(actual)} 年"
    if metric == "turn":
        return f"回合推进至第 {int(actual)} 回合"
    if metric == "budget":
        return f"可用预算 {actual:.0f}"
    if metric == "diplomacy_points":
        return f"外交点数 {actual:.0f}"
    return f"{key} = {actual:.2f}"


def _check_single(key: str, expected: Any, state: Any, prediction: Any) -> tuple[bool, str]:
    if key == "ml_anomaly":
        actual = _prediction_anomaly(prediction)
        ok = bool(actual) == bool(expected)
        return ok, "GMM 侦测到黑天鹅异常" if actual else "局势流形保持稳定"
    parsed = _parse_metric_key(key)
    if parsed is None:
        return False, f"未知条件 {key}"
    base, comparator = parsed
    actual = _condition_actual(base, state, prediction)
    if actual is None:
        return False, f"未知条件 {key}"
    value = _as_float(expected)
    ok = _compare(actual, comparator, value)
    reason = _condition_reason(key, expected, actual) if ok else ""
    return ok, reason


def _scalar_bindings(state: Any, prediction: Any) -> dict[str, str]:
    metrics = _player_metrics(state)
    bindings: dict[str, str] = {
        "year": str(_as_int(_field(state, "year", 0))),
        "turn": str(_as_int(_field(state, "current_turn", 0))),
        "player": _player_code(state),
        "player_name": _player_name(state),
        "stability": f"{_as_float(_field(state, 'stability', 0.0)):+.1f}",
        "reputation": f"{_as_float(_field(state, 'reputation', 50.0), 50.0):.0f}",
        "manpower": f"{_player_manpower(state):.0f}",
        "regime_meter": f"{_regime_meter(state):.0f}",
        "active_wars": str(len(_active_wars(state))),
        "ally_count": str(len(_ally_codes(state))),
        "unrest": f"{_mean_unrest(state):.0f}",
        "ml_risk": f"{_prediction_risk(prediction):.2f}",
        "ml_bayes": f"{_prediction_bayes(prediction):.2f}",
    }
    for key, value in metrics.items():
        bindings[key] = f"{value:.0f}"
    return bindings


def _evaluate_weight_factors(
    event: Mapping[str, Any],
    state: Any,
    prediction: Any,
    bindings: Mapping[str, Any],
) -> tuple[float, list[str]]:
    factors = _as_list(event.get("weight_factors"))
    multiplier = 1.0
    reasons: list[str] = []
    for factor in factors:
        if not isinstance(factor, Mapping):
            continue
        checks: list[tuple[str, Any]] = []
        when = factor.get("when")
        if isinstance(when, Mapping):
            checks.extend((str(k), v) for k, v in when.items())
        elif "metric" in factor:
            op = str(factor.get("op") or factor.get("comparator") or "gt")
            checks.append((f"{factor['metric']}_{op}", factor.get("value", factor.get("threshold"))))
        elif "key" in factor:
            checks.append((str(factor["key"]), factor.get("value", factor.get("threshold"))))
        elif "condition" in factor:
            checks.append(
                (str(factor["condition"]), factor.get("value", factor.get("threshold")))
            )
        if not checks:
            continue
        matched = all(_check_single(key, value, state, prediction)[0] for key, value in checks)
        if not matched:
            continue
        multiplier *= _as_float(factor.get("mult", factor.get("multiplier", 1.0)), 1.0)
        reason = factor.get("reason")
        if reason:
            reasons.append(str(_interp(str(reason), bindings)))
    return round(multiplier, 6), reasons


def _ml_weight_boost(event: Mapping[str, Any], state: Any, prediction: Any) -> float:
    """危机类随 ML 风险提权，机遇类随稳定度 / 声誉提权。"""
    risk = _prediction_risk(prediction)
    bayes = _prediction_bayes(prediction)
    anomaly = _prediction_anomaly(prediction)
    tone = str(event.get("tone") or event.get("category") or "").lower()
    category = str(event.get("category") or "").lower()
    if tone in {"crisis", "war", "diplomacy_backlash", "chain"} or category in {
        "crisis",
        "chain",
    }:
        boost = 1.0 + 0.55 * risk + 0.45 * bayes + (0.30 if anomaly else 0.0)
    elif tone in {"opportunity", "prosperity", "boom"} or category == "opportunity":
        stability = _as_float(_field(state, "stability", 0.0))
        reputation = _as_float(_field(state, "reputation", 50.0), 50.0)
        boost = (
            1.0
            + 0.12 * max(0.0, stability)
            + 0.35 * max(0.0, (reputation - 50.0) / 50.0)
        )
    else:
        boost = 1.0 + 0.15 * risk
    return round(max(0.85, boost), 6)


def _finalize_reasons(
    reasons: list[str],
    event: Mapping[str, Any],
    bindings: Mapping[str, Any],
    eligible: bool,
) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        text = str(_interp(str(reason), bindings)).strip()
        if text and text not in seen:
            seen.add(text)
            cleaned.append(text)
    if eligible:
        for fallback in _as_list(event.get("trigger_reasons")):
            if len(cleaned) >= 4:
                break
            text = str(_interp(str(fallback), bindings)).strip()
            if text and text not in seen:
                seen.add(text)
                cleaned.append(text)
        if not cleaned:
            cleaned.append("多维局势同时抵达事件触发阈值")
        if len(cleaned) == 1:
            cleaned.append("内政与外交条件同时成立")
    elif not cleaned:
        cleaned.append("尚未满足任何触发条件")
    return cleaned[:4]


def evaluate_event_conditions(
    event: Mapping[str, Any],
    state: Any,
    prediction: Any = None,
    *,
    preset_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """声明式条件求值器。

    返回 ``{"eligible", "satisfied", "total", "bindings", "reasons", "weight"}``。
    """
    event = dict(event or {})
    conditions = _event_conditions(event)
    bindings: dict[str, Any] = _scalar_bindings(state, prediction)
    bindings.update(dict(preset_bindings or {}))
    checks: list[tuple[bool, str]] = []

    def add(ok: bool, reason: str = "") -> None:
        checks.append((bool(ok), reason))

    # 1) 年份 / 回合窗口 ---------------------------------------------------
    year = _as_int(_field(state, "year", 0))
    if "year_min" in conditions:
        add(year >= _as_int(conditions["year_min"]), _condition_reason("year", conditions["year_min"], year))
    if "year_max" in conditions:
        add(year <= _as_int(conditions["year_max"]), _condition_reason("year", conditions["year_max"], year))
    if event.get("is_historical") and "year" in event and "year_min" not in conditions and "year_max" not in conditions:
        exact = _as_int(event.get("year", 0))
        add(year == exact, f"时局已至 {exact} 年")
    turn = _as_int(_field(state, "current_turn", 0))
    if "turn_min" in conditions:
        add(turn >= _as_int(conditions["turn_min"]), _condition_reason("turn", conditions["turn_min"], turn))
    if "turn_max" in conditions:
        add(turn <= _as_int(conditions["turn_max"]), _condition_reason("turn", conditions["turn_max"], turn))

    # 2) 扮演国四维指标 ----------------------------------------------------
    player_metrics = conditions.get("player_metrics")
    if isinstance(player_metrics, Mapping):
        for raw_key, expected in player_metrics.items():
            key = f"player_metrics.{raw_key}"
            ok, reason = _check_single(key, expected, state, prediction)
            add(ok, reason)

    # 3) 内政 / 综合标量 ---------------------------------------------------
    for key in (
        "stability_lt",
        "stability_gt",
        "reputation_lt",
        "reputation_gt",
        "manpower_lt",
        "manpower_gt",
        "regime_meter_lt",
        "regime_meter_gt",
        "active_wars_min",
        "active_wars_max",
        "ally_count_min",
        "ally_count_max",
        "unrest_gt",
        "unrest_lt",
        "ml_risk_gt",
        "ml_risk_lt",
        "ml_bayes_gt",
        "ml_bayes_lt",
        "ml_anomaly",
    ):
        if key in conditions:
            ok, reason = _check_single(key, conditions[key], state, prediction)
            add(ok, reason)

    # 4) 旗标与外交记忆 ---------------------------------------------------
    flags = _flags(state)
    if "has_flags" in conditions:
        wanted = [str(item) for item in _as_list(conditions["has_flags"]) if str(item)]
        missing = [flag for flag in wanted if flag not in flags]
        add(not missing, "前序事件标记：" + "、".join(wanted) if not missing else "")
    if "not_flags" in conditions:
        denied = [str(item) for item in _as_list(conditions["not_flags"]) if str(item)]
        present = [flag for flag in denied if flag in flags]
        add(not present, "旧有事件标记已不再生效" if not present else "")

    if "recent_diplomacy" in conditions:
        actions = [str(item) for item in _as_list(conditions["recent_diplomacy"]) if str(item)]
        hits = _recent_diplomacy_hits(state, actions)
        if hits:
            hit = hits[0]
            bindings.setdefault("target", str(hit.get("target_code") or ""))
            bindings.setdefault("target_name", str(hit.get("target_name") or hit.get("target_code") or ""))
            bindings.setdefault("recent_action", str(hit.get("action")))
            labels = "、".join(_ACTION_TEXT.get(action, action) for action in actions)
            target_name = bindings.get("target_name") or bindings.get("target")
            add(True, f"近 3 回合的{labels}已记录在案" + (f"（{target_name}）" if target_name else ""))
        else:
            add(False)

    # 5) 他国状态匹配 -----------------------------------------------------
    target_block = conditions.get("target")
    if isinstance(target_block, Mapping) and target_block:
        ok, reason, extra = _evaluate_target(target_block, state, bindings)
        add(ok, reason)
        if ok:
            bindings.update(extra)

    # 6) 第三方双国博弈 ---------------------------------------------------
    third_block = conditions.get("third_party_pair")
    if isinstance(third_block, Mapping) and third_block:
        ok, reason, extra = _evaluate_third_party(third_block, state, bindings)
        add(ok, reason)
        if ok:
            bindings.update(extra)

    # 7) 任意条件组（OR 语义）-------------------------------------------
    if "any_of" in conditions:
        groups = [group for group in _as_list(conditions["any_of"]) if isinstance(group, Mapping)]
        group_reason = ""
        group_ok = False
        for group in groups:
            sub_reasons: list[str] = []
            sub_ok = True
            # 依序求值，任一组全满足即通过
            for group_key, expected in group.items():
                if group_key in {"target", "third_party_pair"}:
                    continue
                ok, reason = _check_single(str(group_key), expected, state, prediction)
                if not ok:
                    sub_ok = False
                    break
                if reason:
                    sub_reasons.append(reason)
            if sub_ok and group:
                group_ok = True
                group_reason = sub_reasons[0] if sub_reasons else "任一危机路径已成立"
                break
        add(group_ok, group_reason)

    if "all_of" in conditions:  # 兼容显式 AND 块
        for group in _as_list(conditions["all_of"]):
            if not isinstance(group, Mapping):
                continue
            for group_key, expected in group.items():
                ok, reason = _check_single(str(group_key), expected, state, prediction)
                add(ok, reason)

    # 外交战局默认绑定：{enemy} / {enemy_name}
    wars = _active_wars(state)
    if wars and "enemy" not in bindings:
        enemy_code = sorted(wars)[0]
        bindings["enemy"] = enemy_code
        bindings["enemy_name"] = str(
            wars[enemy_code].get("enemy_name") or _country_name(state, enemy_code)
        )

    # 默认盟友绑定：{ally} / {ally_name}
    allies = _ally_codes(state)
    if allies and "ally" not in bindings:
        best = max(
            allies,
            key=lambda code: (_matrix_relation(state, _player_code(state), code, 0.0), code),
        )
        bindings["ally"] = best
        bindings["ally_name"] = _country_name(state, best)

    # 动态权重 ------------------------------------------------------------
    base_weight = _as_float(event.get("base_weight", event.get("weight", 1.0)), 1.0)
    factor_mult, factor_reasons = _evaluate_weight_factors(event, state, prediction, bindings)
    ml_boost = _ml_weight_boost(event, state, prediction)
    weight = round(max(0.01, base_weight * factor_mult * ml_boost), 4)

    eligible = all(ok for ok, _ in checks)
    satisfied = sum(1 for ok, _ in checks if ok)
    total = len(checks)

    reasons = [reason for ok, reason in checks if ok and reason]
    reasons.extend(factor_reasons)
    reasons = _finalize_reasons(reasons, event, bindings, eligible)

    return {
        "eligible": eligible,
        "satisfied": satisfied,
        "total": total,
        "bindings": bindings,
        "reasons": reasons,
        "weight": weight,
    }


# --------------------------------------------------------------------------- #
# (D) 确定性抽取与事件实例化
# --------------------------------------------------------------------------- #


def _fired_events(state: Any) -> list[str]:
    raw = _field(state, "fired_events", None)
    if isinstance(raw, list):
        return raw
    if raw is None:
        _set_field(state, "fired_events", [])
        return _field(state, "fired_events", [])
    converted = [str(item) for item in _as_list(raw)]
    _set_field(state, "fired_events", converted)
    return converted


def _event_cooldowns(state: Any) -> dict[str, int]:
    raw = _field(state, "event_cooldowns", None)
    if isinstance(raw, MutableMapping):
        return raw
    store: dict[str, int] = {}
    _set_field(state, "event_cooldowns", store)
    return store


def _category_cooldowns(state: Any) -> dict[str, int]:
    raw = _field(state, "event_category_last_turn", None)
    if isinstance(raw, MutableMapping):
        return raw
    store: dict[str, int] = {}
    _set_field(state, "event_category_last_turn", store)
    return store


def _event_history(state: Any) -> list[dict[str, Any]]:
    raw = _field(state, "event_history", None)
    if isinstance(raw, list):
        return raw
    store: list[dict[str, Any]] = []
    _set_field(state, "event_history", store)
    return store


def _pending_chains(state: Any) -> list[dict[str, Any]]:
    raw = _field(state, "pending_event_chains", None)
    if isinstance(raw, list):
        return raw
    store: list[dict[str, Any]] = []
    _set_field(state, "pending_event_chains", store)
    return store


def _last_event_turn(state: Any) -> int:
    explicit = _field(state, "event_last_turn", None)
    if explicit is not None:
        return _as_int(explicit, -10)
    history = _event_history(state)
    turns = [_as_int(item.get("turn", -10)) for item in history if isinstance(item, Mapping)]
    turns.extend(_as_int(value) for value in _event_cooldowns(state).values())
    return max(turns) if turns else _as_int(_field(state, "current_turn", 0)) - 10


def _is_on_cooldown(state: Any, event: Mapping[str, Any]) -> bool:
    event_id = str(event.get("id") or "")
    if not event_id:
        return True
    turn = _as_int(_field(state, "current_turn", 0))
    fired = {str(item) for item in _fired_events(state)}
    once = bool(event.get("once", FIRED_ONCE_DEFAULT))
    if once and event_id in fired:
        return True
    cooldown = _as_int(event.get("cooldown_turns", 0))
    last = _event_cooldowns(state).get(event_id)
    if cooldown > 0 and last is not None and turn - _as_int(last) < cooldown:
        return True
    category_cooldown = _as_int(event.get("category_cooldown_turns", 0))
    category = str(event.get("category") or "")
    if category_cooldown > 0 and category:
        category_last = _category_cooldowns(state).get(category)
        if category_last is not None and turn - _as_int(category_last) < category_cooldown:
            return True
    return False


def estimate_fire_probability(
    state: Any,
    prediction: Any = None,
    pool_size: int = 1,
    pool_weight: float = 1.0,
) -> float:
    """本回合事件触发概率 ``p_fire ∈ [0.72, 0.96]``。

    - 候选池越大 / 总权重越高，触发概率越高；
    - 连续 1 回合未出事件时强制抬升至 ``>= 0.92``；
    - ML 危机后验（stacking risk / bayes / GMM anomaly）平滑提权。
    """
    turn = _as_int(_field(state, "current_turn", 0))
    base = 0.74
    base += min(0.06, 0.015 * max(0, pool_size - 1))
    base += min(0.05, 0.02 * math.log1p(max(0.0, pool_weight)))
    base += 0.10 * _prediction_risk(prediction)
    base += 0.06 * _prediction_bayes(prediction)
    if _prediction_anomaly(prediction):
        base += 0.04

    gap = turn - _last_event_turn(state)
    if gap <= 1:
        base = max(NO_EVENT_STREAK_FLOOR, base + 0.14)
    elif gap == 2:
        base += 0.05
    return round(_clamp(base, MIN_FIRE_PROBABILITY, MAX_FIRE_PROBABILITY), 4)


def _seed_parts(state: Any) -> tuple[str, ...]:
    era_id = str(_field(state, "era_id", "era1"))
    turn = _as_int(_field(state, "current_turn", 0))
    year = _as_int(_field(state, "year", 0))
    fired = len(_fired_events(state))
    stability = round(_as_float(_field(state, "stability", 0.0)), 1)
    reputation = round(_as_float(_field(state, "reputation", 50.0), 50.0))
    return (
        era_id,
        str(turn),
        str(year),
        str(fired),
        f"{stability:.1f}",
        f"{reputation:.0f}",
    )


def _catalog_index(catalog: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for event in catalog:
        if isinstance(event, Mapping) and event.get("id"):
            index[str(event["id"])] = dict(event)
    return index


def _select_pending_chain(
    state: Any,
    catalog: Iterable[Mapping[str, Any]],
    prediction: Any,
) -> dict[str, Any] | None:
    pending = _pending_chains(state)
    if not pending:
        return None
    index = _catalog_index(catalog)
    turn = _as_int(_field(state, "current_turn", 0))
    due = sorted(
        (item for item in pending if isinstance(item, MutableMapping)),
        key=lambda item: (_as_int(item.get("due_turn", 0)), str(item.get("event_id", ""))),
    )
    for entry in due:
        if _as_int(entry.get("due_turn", 0)) > turn:
            continue
        event_id = str(entry.get("event_id") or "")
        event = index.get(event_id)
        if event is None:
            pending.remove(entry)  # type: ignore[arg-type]
            continue
        result = evaluate_event_conditions(
            event,
            state,
            prediction,
            preset_bindings=_as_mapping(entry.get("bindings")),
        )
        if not result["eligible"]:
            pending.remove(entry)  # type: ignore[arg-type]
            continue
        card = materialize_event(
            event,
            result["bindings"],
            state,
            prediction,
            reasons=result["reasons"],
        )
        card["from_chain"] = True
        card["_consumed_chain_event"] = event_id
        return card
    return None


def select_turn_event(
    state: Any,
    prediction: Any = None,
    catalog: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """确定性筛选并实例化本回合事件；未触发时返回 ``None``。

    国家池在此**只构建一次**并在整个评估过程（条件求值 / 目标绑定）复用。
    """
    if state is None:
        return None
    with _country_pool_scope(state):
        return _select_turn_event_impl(state, prediction, catalog)


def _select_turn_event_impl(
    state: Any,
    prediction: Any = None,
    catalog: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """确定性筛选并实例化本回合事件；未触发时返回 ``None``。"""
    if state is None:
        return None
    if bool(_field(state, "game_over", False)):
        return None
    if catalog is None:
        catalog = load_era_event_catalog(str(_field(state, "era_id", "era1")), state)
    catalog = [dict(event) for event in catalog if isinstance(event, Mapping)]

    # 事件链优先：到期且仍满足条件的下一步无条件抢占本回合。
    chain_card = _select_pending_chain(state, catalog, prediction)
    if chain_card is not None:
        return chain_card

    pool: list[dict[str, Any]] = []
    for event in catalog:
        if _as_int(event.get("chain_step", 1)) > 1:
            continue
        if _is_on_cooldown(state, event):
            continue
        result = evaluate_event_conditions(event, state, prediction)
        if not result["eligible"]:
            continue
        pool.append({"event": event, "result": result})
    if not pool:
        return None

    pool_weight = sum(float(item["result"]["weight"]) for item in pool)
    probability = estimate_fire_probability(state, prediction, len(pool), pool_weight)
    seed = _seed_parts(state)
    if _hash_unit("fire", *seed) > probability:
        return None

    total = max(1e-9, pool_weight)
    target = _hash_unit("pick", *seed) * total
    cumulative = 0.0
    chosen = pool[-1]
    for item in pool:
        cumulative += float(item["result"]["weight"])
        if target <= cumulative:
            chosen = item
            break

    event = chosen["event"]
    result = chosen["result"]
    card = materialize_event(
        event,
        result["bindings"],
        state,
        prediction,
        reasons=result["reasons"],
    )
    card["fire_probability"] = probability
    card["weight"] = result["weight"]
    return card


def _evaluate_unlock_leaf(
    key: str, expected: Any, state: Any, bindings: Mapping[str, Any]
) -> bool | None:
    """解析解锁 DSL 的复合写法（``any_of`` / ``all_of``）与关系映射（``relations_gt``）。

    返回 ``None`` 表示该键交给通用条件解析器 ``_check_single`` 处理。
    """
    key = str(key)
    if key in {"any_of", "all_of"}:
        branches = [item for item in _as_list(expected) if isinstance(item, Mapping)]
        if not branches:
            return False
        results: list[bool] = []
        for branch in branches:
            branch_ok = True
            for sub_key, sub_expected in branch.items():
                leaf = _evaluate_unlock_leaf(str(sub_key), sub_expected, state, bindings)
                if leaf is None:
                    leaf = _check_single(str(sub_key), sub_expected, state, {})[0]
                if not leaf:
                    branch_ok = False
                    break
            results.append(branch_ok)
        return any(results) if key == "any_of" else all(results)
    if key in {"relations_gt", "relations_lt", "relation_gt", "relation_lt"} and isinstance(
        expected, Mapping
    ):
        player = _player_code(state)
        relations = _field(state, "relations", {}) or {}
        row = relations.get(player) if isinstance(relations, Mapping) else None
        if not isinstance(row, Mapping):
            return False
        want_greater = key.endswith("_gt")
        for code, threshold in expected.items():
            actual = _as_float(row.get(str(code).upper(), row.get(str(code), 0.0)), 0.0)
            limit = _as_float(threshold)
            if want_greater and not actual > limit:
                return False
            if not want_greater and not actual < limit:
                return False
        return True
    return None


def evaluate_option_unlock(
    option: Mapping[str, Any],
    state: Any,
    bindings: Mapping[str, Any] | None = None,
) -> tuple[bool, str, bool]:
    """评估条件化选项，返回 ``(unlocked, unlock_badge, is_diplomatic_unlock)``。"""
    bindings = dict(bindings or {})
    conditions = option.get("unlock_conditions")
    if not isinstance(conditions, Mapping) or not conditions:
        # 无条件选项同样给出统一徽章，前端无需再做格式分支。
        label = str(_interp(str(option.get("badge_label") or "可选"), bindings))
        return True, "✦ " + label, bool(option.get("is_diplomatic_unlock", False))
    conditions = _interp_obj(conditions, bindings)
    checks: list[bool] = []
    labels: list[str] = []
    reputation = _as_float(_field(state, "reputation", 50.0), 50.0)
    stability = _as_float(_field(state, "stability", 0.0))
    metrics = _player_metrics(state)
    flags = _flags(state)
    allies = set(_ally_codes(state))
    for raw_key, expected in conditions.items():
        key = str(raw_key)
        if key == "badge_label":
            continue
        if key == "reputation_gt":
            checks.append(reputation > _as_float(expected))
            labels.append(_UNLOCK_LABELS[key].format(value=f"{_as_float(expected):.0f}"))
        elif key == "reputation_lt":
            checks.append(reputation < _as_float(expected))
            labels.append(_UNLOCK_LABELS[key].format(value=f"{_as_float(expected):.0f}"))
        elif key == "stability_gt":
            checks.append(stability > _as_float(expected))
            labels.append(_UNLOCK_LABELS[key].format(value=f"{_as_float(expected):+.1f}"))
        elif key == "economy_gt":
            checks.append(metrics.get("economy", 0.0) > _as_float(expected))
            labels.append(_UNLOCK_LABELS[key].format(value=f"{_as_float(expected):.0f}"))
        elif key == "military_gt":
            checks.append(metrics.get("military", 0.0) > _as_float(expected))
            labels.append(_UNLOCK_LABELS[key].format(value=f"{_as_float(expected):.0f}"))
        elif key == "has_ally":
            ok = bool(allies)
            checks.append(ok == bool(expected))
            labels.append(_UNLOCK_LABELS[key])
        elif key == "allied_with":
            target = str(_interp(str(expected), bindings)).upper()
            checks.append(target in allies)
            labels.append(_UNLOCK_LABELS[key].format(value=bindings.get("target_name", target)))
        elif key == "has_flags":
            wanted = [str(item) for item in _as_list(expected)]
            checks.append(all(flag in flags for flag in wanted))
            labels.append(_UNLOCK_LABELS[key])
        else:
            leaf = _evaluate_unlock_leaf(key, expected, state, bindings)
            if leaf is None:
                ok, _ = _check_single(key, expected, state, {})
            else:
                ok = leaf
            checks.append(ok)
            labels.append(str(expected) if key in {"any_of", "all_of"} else key)

    unlocked = all(checks)
    badge_label = str(
        option.get("badge_label")
        or conditions.get("badge_label")
        or (labels[0] if labels else "条件选项")
    )
    badge_label = str(_interp(badge_label, bindings))
    badge = ("✦ " if unlocked else "🔒 ") + badge_label
    diplomatic = bool(option.get("is_diplomatic_unlock")) or any(
        key in {"reputation_gt", "has_ally", "allied_with"}
        or key.startswith(("relations_", "relation_", "any_of", "all_of"))
        for key in conditions
    )
    return unlocked, badge, diplomatic


def materialize_event(
    event: Mapping[str, Any],
    bindings: Mapping[str, Any] | None = None,
    state: Any = None,
    prediction: Any = None,
    *,
    reasons: Iterable[str] | None = None,
) -> dict[str, Any]:
    """把模板实例化为前端可直接渲染的事件卡（完成全部占位符插值）。"""
    bindings = dict(bindings or {})
    card = copy.deepcopy(dict(event))
    card["bindings"] = dict(bindings)
    if state is not None:
        card["year"] = _as_int(_field(state, "year", card.get("year", 0)))

    for key in ("title", "subtitle", "description", "trigger_hint", "mitigation_hint", "art_key"):
        if key in card:
            card[key] = _interp(card.get(key), bindings)

    trigger_reasons: list[str] = []
    if reasons is not None:
        trigger_reasons = [str(_interp(str(item), bindings)) for item in reasons]
    else:
        trigger_reasons = [
            str(_interp(str(item), bindings)) for item in _as_list(card.get("trigger_reasons"))
        ]
    if trigger_reasons:
        card["trigger_reasons"] = trigger_reasons

    options_out: list[dict[str, Any]] = []
    for option in _as_list(card.get("options")):
        if not isinstance(option, Mapping):
            continue
        rendered = copy.deepcopy(dict(option))
        for key in ("text", "description", "outcome_hint", "badge_label", "art_key"):
            if key in rendered:
                rendered[key] = _interp(rendered.get(key), bindings)
        if "effects" in rendered:
            rendered["effects"] = _interp_obj(rendered["effects"], bindings, map_keys=True)
        unlocked, badge, diplomatic = evaluate_option_unlock(rendered, state, bindings)
        rendered["unlocked"] = unlocked
        rendered["is_diplomatic_unlock"] = diplomatic
        rendered["unlock_badge"] = badge
        options_out.append(rendered)
    card["options"] = options_out
    card.setdefault("once", FIRED_ONCE_DEFAULT)
    card.setdefault("category", "diplomacy")
    return card


# --------------------------------------------------------------------------- #
# (E) 酝酿局势 Top 3 预警
# --------------------------------------------------------------------------- #


def compute_brewing_situations(
    state: Any,
    prediction: Any = None,
    catalog: list[dict[str, Any]] | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """扫描未触发事件，返回满足度 ``>= 60%`` 的高权重 Top K 预警。

    国家池在此**只构建一次**并在整个扫描过程复用（原实现每个事件重建一次）。
    """
    if state is None or top_k <= 0:
        return []
    with _country_pool_scope(state):
        return _compute_brewing_situations_impl(state, prediction, catalog, top_k)


def _compute_brewing_situations_impl(
    state: Any,
    prediction: Any = None,
    catalog: list[dict[str, Any]] | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """扫描未触发事件，返回满足度 ``>= 60%`` 的高权重 Top K 预警。"""
    if state is None or top_k <= 0:
        return []
    if catalog is None:
        catalog = load_era_event_catalog(str(_field(state, "era_id", "era1")), state)

    fired = {str(item) for item in _fired_events(state)}
    brewing: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()

    for event in catalog:
        if not isinstance(event, Mapping) or not event.get("id"):
            continue
        event_id = str(event["id"])
        if event_id in fired or event_id in seen_ids:
            continue
        if _as_int(event.get("chain_step", 1)) > 1:
            continue
        category = str(event.get("category") or "")
        if category in {"misc", "random"} or event.get("random") is True:
            continue
        result = evaluate_event_conditions(event, state, prediction)
        total = int(result["total"])
        satisfied = int(result["satisfied"])
        progress = 100 if total <= 0 or result["eligible"] else round(100 * satisfied / total)
        if not result["eligible"] and progress < 60:
            continue
        progress = max(60, min(100, int(progress)))
        bindings = result["bindings"]
        target_code = str(bindings.get("target") or bindings.get("third_a") or "")
        target_name = str(bindings.get("target_name") or bindings.get("third_a_name") or "")
        dedupe_key = (category, target_code)
        if target_code and dedupe_key in seen_keys:
            continue
        title = str(_interp(event.get("title", event_id), bindings))
        trigger_hint = event.get("trigger_hint")
        if not trigger_hint:
            trigger_hint = result["reasons"][0] if result["reasons"] else "局势正在逼近临界点"
        trigger_hint = str(_interp(str(trigger_hint), bindings))
        mitigation_hint = event.get("mitigation_hint")
        if not mitigation_hint:
            mitigation_hint = "调整内政滑块或外交姿态可降低触发概率"
        mitigation_hint = str(_interp(str(mitigation_hint), bindings))
        brewing.append(
            {
                "id": event_id,
                "title": title,
                "category": category,
                "progress_pct": progress,
                "trigger_hint": trigger_hint,
                "mitigation_hint": mitigation_hint,
                "target_code": target_code,
                "target_name": target_name,
                "_weight": float(result["weight"]),
            }
        )
        seen_ids.add(event_id)
        if target_code:
            seen_keys.add(dedupe_key)

    brewing.sort(key=lambda item: (-int(item["progress_pct"]), -float(item["_weight"]), str(item["id"])))
    trimmed: list[dict[str, Any]] = []
    for item in brewing[: max(0, top_k)]:
        item.pop("_weight", None)
        trimmed.append(item)
    return trimmed


# --------------------------------------------------------------------------- #
# (F) 后果执行器
# --------------------------------------------------------------------------- #


def _ensure_neighbor(state: Any, code: str) -> dict[str, Any]:
    code = str(code).strip().upper()
    neighbors = _field(state, "neighbors", None)
    if not isinstance(neighbors, list):
        neighbors = []
        _set_field(state, "neighbors", neighbors)
    for neighbor in neighbors:
        if isinstance(neighbor, MutableMapping) and str(neighbor.get("code", "")).upper() == code:
            return neighbor
    entry = _country_pool(state, include_player=True).get(code, {})
    name = str(entry.get("name") or entry.get("display_name") or code)
    neighbor = {
        "code": code,
        "name": name,
        "display_name": str(entry.get("display_name") or name),
        "relation": 0.0,
        "cinc": _as_float(entry.get("cinc", 0.05), 0.05),
        "war_risk": 0.35,
        "diplomacy_status": "中立",
        "historical_relations": [],
        "status": "active",
    }
    neighbors.append(neighbor)
    return neighbor


def _apply_relation_delta(state: Any, code: str, delta: float) -> float:
    code = str(code or "").strip().upper()
    if not code or not delta:
        return 0.0
    player = _player_code(state)
    current = _matrix_relation(state, player, code, default=None)  # type: ignore[arg-type]
    neighbor = None
    for item in _neighbors(state):
        if str(item.get("code", "")).upper() == code:
            neighbor = item
            break
    if current is None or current == 0.0:
        if neighbor is not None:
            current = _as_float(neighbor.get("relation", 0.0))
        else:
            current = 0.0
    updated = round(_clamp(current + float(delta), -100.0, 100.0), 2)
    if neighbor is not None:
        neighbor["relation"] = updated
    _set_matrix_relation(state, player, code, updated)
    countries = _field(state, "countries", None)
    if isinstance(countries, MutableMapping):
        entry = countries.get(code)
        if isinstance(entry, MutableMapping):
            entry["relation_to_player"] = updated
            if "relation" in entry:
                entry["relation"] = updated
    return updated


def _apply_state_metric_delta(state: Any, deltas: Mapping[str, Any]) -> dict[str, float]:
    metrics = _field(state, "metrics", None)
    if not isinstance(metrics, MutableMapping):
        metrics = {}
        _set_field(state, "metrics", metrics)
    applied: dict[str, float] = {}
    for key, raw in deltas.items():
        if key not in METRIC_KEYS:
            continue
        delta = _as_float(raw)
        before = _as_float(metrics.get(key, 0.0))
        after = round(_clamp(before + delta), 2)
        metrics[key] = after
        applied[key] = round(after - before, 2)
    if applied:
        countries = _field(state, "countries", None)
        if isinstance(countries, MutableMapping):
            entry = countries.get(_player_code(state))
            if isinstance(entry, MutableMapping):
                target_metrics = entry.get("metrics")
                if not isinstance(target_metrics, MutableMapping):
                    target_metrics = {}
                    entry["metrics"] = target_metrics
                for key in applied:
                    target_metrics[key] = metrics[key]
    return applied


def _pick_capital_province(state: Any, provinces: list[dict[str, Any]]) -> dict[str, Any]:
    if not provinces:
        return {}
    entry = _player_entry(state)
    capital_id = str(_field(entry, "capital_province", "") or "")
    if capital_id:
        for province in provinces:
            if str(province.get("province_id") or province.get("id")) == capital_id:
                return province
    return max(
        provinces,
        key=lambda p: (_as_float(p.get("development", 0.0)), str(p.get("province_id") or "")),
    )


def _pick_border_province(state: Any, provinces: list[dict[str, Any]]) -> dict[str, Any]:
    player = _player_code(state)
    owned_ids = {
        str(p.get("province_id") or p.get("id"))
        for p in provinces
    }
    raw = _field(state, "provinces", {}) or {}
    owner_by_id: dict[str, str] = {}
    if isinstance(raw, Mapping):
        for key, province in raw.items():
            if isinstance(province, Mapping):
                owner_by_id[str(key)] = str(province.get("owner_id", "")).upper()
    for province in provinces:
        for adjacency in _as_list(province.get("adjacency")):
            adj_id = str(adjacency)
            if adj_id in owned_ids:
                continue
            if owner_by_id.get(adj_id, player) != player:
                return province
    return provinces[0] if provinces else {}


def _apply_province_effects(
    state: Any,
    effect: Any,
    bindings: Mapping[str, Any],
    event: Mapping[str, Any],
    option: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if effect in (None, {}, 0):
        return []
    provinces = _player_provinces(state)
    if not provinces:
        return []

    raw_store = _field(state, "provinces", None)
    if not isinstance(raw_store, MutableMapping):
        raw_store = {str(p.get("province_id") or p.get("id")): p for p in provinces}
        _set_field(state, "provinces", raw_store)

    if isinstance(effect, (int, float)) and not isinstance(effect, bool):
        effect = {
            "target": "random_owned",
            "development": float(effect) if effect > 0 else 0.0,
            "unrest": 0.0 if effect > 0 else -float(effect),
        }
    if not isinstance(effect, Mapping):
        return []

    target = str(_interp(str(effect.get("target", "random_owned")), bindings) or "random_owned")
    count = max(1, _as_int(effect.get("count", 1), 1))
    chosen: list[dict[str, Any]] = []
    if target in {"capital", "capital_province"}:
        chosen = [_pick_capital_province(state, provinces)]
    elif target == "border":
        chosen = [_pick_border_province(state, provinces)]
    elif target in {"random_owned", "random", "any"}:
        index = int(_hash_unit("province", _field(state, "current_turn", 0), event.get("id"), option.get("id")) * len(provinces))
        chosen = [provinces[index % len(provinces)]]
    elif target in raw_store and isinstance(raw_store[target], Mapping):
        chosen = [dict(raw_store[target])]
    else:
        chosen = [provinces[0]]

    if count > 1:
        start = provinces.index(chosen[0]) if chosen and chosen[0] in provinces else 0
        chosen = [provinces[(start + offset) % len(provinces)] for offset in range(min(count, len(provinces)))]

    applied: list[dict[str, Any]] = []
    deltas = {
        "development": _as_float(effect.get("development", 0.0)),
        "unrest": _as_float(effect.get("unrest", 0.0)),
        "production": _as_float(effect.get("production", 0.0)),
    }
    for province in chosen:
        if not province:
            continue
        province_id = str(province.get("province_id") or province.get("id"))
        stored = raw_store.get(province_id)
        if not isinstance(stored, MutableMapping):
            stored = province
            raw_store[province_id] = stored
        before = {
            "development": _as_float(stored.get("development", 0.0)),
            "unrest": _as_float(stored.get("unrest", 0.0)),
            "production": _as_float(stored.get("production", 0.0)),
        }
        for key, delta in deltas.items():
            if not delta:
                continue
            stored[key] = round(_clamp(before[key] + delta), 2)
        applied.append(
            {
                "province_id": province_id,
                "development": before["development"] != stored.get("development", before["development"]),
                "unrest": before["unrest"] != stored.get("unrest", before["unrest"]),
                "production": before["production"] != stored.get("production", before["production"]),
                "development_value": _as_float(stored.get("development", 0.0)),
                "unrest_value": _as_float(stored.get("unrest", 0.0)),
                "production_value": _as_float(stored.get("production", 0.0)),
            }
        )
    return applied


def _append_treaty(state: Any, kind: str, target: str, *, name: str = "") -> dict[str, Any]:
    player = _player_code(state)
    treaties = _field(state, "treaties", None)
    if not isinstance(treaties, list):
        treaties = []
        _set_field(state, "treaties", treaties)
    treaty = {
        "type": kind,
        "parties": [player, target],
        "start_year": _as_int(_field(state, "year", 0)),
        "name": name or f"{player}—{target} {kind}",
    }
    treaties.append(treaty)
    return treaty


def _remove_treaties(state: Any, kinds: set[str], target: str) -> list[dict[str, Any]]:
    player = _player_code(state)
    treaties = _field(state, "treaties", None)
    if not isinstance(treaties, list):
        return []
    removed: list[dict[str, Any]] = []
    kept: list[Any] = []
    for treaty in treaties:
        if not isinstance(treaty, Mapping):
            kept.append(treaty)
            continue
        kind = str(treaty.get("type") or treaty.get("action") or "").lower()
        parties = {str(item).upper() for item in _as_list(treaty.get("parties"))}
        if kind in kinds and {player, target}.issubset(parties):
            removed.append(dict(treaty))
            continue
        kept.append(treaty)
    treaties[:] = kept
    return removed


def _apply_treaty_effect(
    state: Any,
    treaty: Mapping[str, Any],
    bindings: Mapping[str, Any],
    event: Mapping[str, Any],
    option: Mapping[str, Any],
    callbacks: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    action = TREATY_ACTION_ALIASES.get(
        str(_interp(str(treaty.get("action", "")), bindings)).lower()
    )
    if not action:
        return None
    target = str(_interp(str(treaty.get("target", "")), bindings) or "").strip().upper()
    if not target:
        return None
    player = _player_code(state)
    if target == player:
        return None

    callback = None
    if callbacks:
        callback = callbacks.get(action) or callbacks.get("treaty")
    if callable(callback):
        result = callback(state, target, event, option)
        return {"action": action, "target": target, "callback": True, "result": result}

    neighbor = _ensure_neighbor(state, target)
    summary: dict[str, Any] = {"action": action, "target": target, "callback": False}
    if action == "form_alliance":
        _remove_treaties(state, {"war", "truce"}, target)
        _append_treaty(state, "alliance", target, name=f"{player}—{target} 攻守同盟")
        neighbor["status"] = "allied"
        neighbor["diplomacy_status"] = "同盟"
        _apply_relation_delta(state, target, 15.0)
        summary["name"] = "攻守同盟"
    elif action == "break_alliance":
        summary["removed"] = _remove_treaties(state, {"alliance"}, target)
        neighbor["status"] = "active"
        neighbor["diplomacy_status"] = "敌对"
        _apply_relation_delta(state, target, -25.0)
        summary["name"] = "撕毁同盟"
    elif action == "trade_pact":
        if str(neighbor.get("status")) not in {"at_war"}:
            _append_treaty(state, "trade", target, name=f"{player}—{target} 通商条约")
            if str(neighbor.get("status")) not in {"allied"}:
                neighbor["status"] = "trade"
                neighbor["diplomacy_status"] = "通商"
        _apply_relation_delta(state, target, 8.0)
        summary["name"] = "通商条约"
    elif action == "declare_war":
        _remove_treaties(state, {"alliance", "trade", "truce", "peace", "non_aggression"}, target)
        neighbor["status"] = "at_war"
        neighbor["diplomacy_status"] = "交战"
        _apply_relation_delta(state, target, -100.0)
        wars = _field(state, "active_wars", None)
        if not isinstance(wars, MutableMapping):
            wars = {}
            _set_field(state, "active_wars", wars)
        wars.setdefault(
            target,
            {
                "enemy_code": target,
                "enemy_name": str(neighbor.get("display_name") or target),
                "warscore": 0.0,
                "frontline": 0.0,
                "enemy_supply": 85.0,
                "player_morale": 76.0,
                "turns_at_war": 0,
                "war_exhaustion": 5.0,
                "stance": "balanced",
                "enemy_stance": "counter_offensive",
                "initiated_by": "event",
            },
        )
        summary["name"] = "战争爆发"
    elif action == "force_peace":
        wars = _field(state, "active_wars", None)
        if isinstance(wars, MutableMapping):
            summary["removed_war"] = wars.pop(target, None) is not None
        _remove_treaties(state, {"war"}, target)
        _append_treaty(state, "truce", target, name=f"{player}—{target} 停战协定")
        neighbor["status"] = "truce"
        neighbor["diplomacy_status"] = "停战"
        neighbor["truce_until_turn"] = _as_int(_field(state, "current_turn", 0)) + 4
        _apply_relation_delta(state, target, 10.0)
        summary["name"] = "停战协定"

    summary["relation"] = _matrix_relation(state, player, target, 0.0)
    return summary


def _queue_chain(
    state: Any,
    effect: Any,
    bindings: Mapping[str, Any],
    event: Mapping[str, Any],
    option: Mapping[str, Any],
) -> list[dict[str, Any]]:
    pending = _pending_chains(state)
    entries: list[Any]
    if effect is True:
        next_id = option.get("chain_next") or event.get("chain_next")
        entries = [{"event_id": next_id}] if next_id else []
    elif isinstance(effect, Mapping):
        entries = [dict(effect)]
    elif isinstance(effect, list):
        entries = [dict(item) for item in effect if isinstance(item, Mapping)]
    else:
        entries = []
    queued: list[dict[str, Any]] = []
    turn = _as_int(_field(state, "current_turn", 0))
    for entry in entries:
        event_id = str(entry.get("event_id") or entry.get("id") or "").strip()
        if not event_id:
            continue
        due_turn = _as_int(entry.get("due_turn", turn + _as_int(entry.get("due_in_turns", DEFAULT_CHAIN_DELAY_TURNS), DEFAULT_CHAIN_DELAY_TURNS)))
        chain_bindings = entry.get("bindings")
        if not isinstance(chain_bindings, Mapping):
            chain_bindings = dict(bindings)
        record = {
            "event_id": event_id,
            "due_turn": due_turn,
            "bindings": dict(chain_bindings),
        }
        if any(
            isinstance(item, Mapping) and str(item.get("event_id")) == event_id
            for item in pending
        ):
            continue
        pending.append(record)
        queued.append(record)
    return queued


def _record_event_fired(state: Any, event: Mapping[str, Any]) -> None:
    event_id = str(event.get("id") or "").strip()
    turn = _as_int(_field(state, "current_turn", 0))
    fired = _fired_events(state)
    if event_id and event_id not in fired:
        fired.append(event_id)
    if event_id:
        _event_cooldowns(state)[event_id] = turn
    category = str(event.get("category") or "")
    if category:
        _category_cooldowns(state)[category] = turn
    _set_field(state, "event_last_turn", turn)
    _event_history(state).append(
        {
            "id": event_id,
            "turn": turn,
            "year": _as_int(_field(state, "year", 0)),
            "category": category,
            "chain_id": event.get("chain_id"),
            "chain_step": _as_int(event.get("chain_step", 1), 1),
        }
    )


def apply_event_option_effects(
    state: Any,
    event: Mapping[str, Any],
    option: Mapping[str, Any],
    *,
    callbacks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """执行选项后果并返回结构化 ``applied`` 摘要（供战报播报）。"""
    if state is None:
        raise EventEngineError("缺少战局状态，无法执行事件选项")
    if option.get("unlocked") is False:
        raise EventOptionLockedError(
            f"选项「{option.get('text') or option.get('id')}」尚未解锁，无法执行"
        )
    if isinstance(option.get("effects"), Mapping) and option.get("effects", {}).get("unlocked") is False:
        raise EventOptionLockedError("选项效果声明显式不可用")

    bindings = dict(event.get("bindings") or {})
    # 兜底：用事件级绑定补全选项内可能出现的占位符。
    for key in ("target", "target_name", "ally", "ally_name", "third_a", "third_b",
                "third_a_name", "third_b_name", "enemy", "enemy_name"):
        if key not in bindings and event.get(key) is not None:
            bindings[key] = event[key]

    effects = _as_mapping(option.get("effects"))
    effects = _interp_obj(effects, bindings, map_keys=True)

    applied: dict[str, Any] = {
        "event_id": str(event.get("id") or ""),
        "option_id": str(option.get("id") or ""),
        "option_text": str(_interp(option.get("text") or "", bindings)),
        "state": {},
        "state_deltas": {},
        "stability": {},
        "reputation": {},
        "manpower": {},
        "diplomacy_points": {},
        "budget": {},
        "relations": {},
        "provinces": [],
        "treaties": [],
        "flags_set": [],
        "flags_cleared": [],
        "chains_queued": [],
        "messages": [],
    }

    # 1) 四维指标 ---------------------------------------------------------
    state_effects = _as_mapping(effects.get("state"))
    if state_effects:
        deltas = _apply_state_metric_delta(state, state_effects)
        applied["state_deltas"] = deltas
        applied["state"] = {
            key: _as_float(_field(state, "metrics", {}).get(key, 0.0))  # type: ignore[union-attr]
            for key in METRIC_KEYS
        }

    # 2) 稳定度 / 声誉 / 人力 --------------------------------------------
    if effects.get("stability") is not None:
        before = _as_float(_field(state, "stability", 0.0))
        after = round(_clamp(before + _as_float(effects.get("stability")), -3.0, 3.0), 4)
        _set_field(state, "stability", after)
        applied["stability"] = {"before": before, "after": after, "delta": round(after - before, 4)}
        applied["messages"].append(f"稳定度 {after - before:+.2f}")

    if effects.get("reputation") is not None:
        before = _as_float(_field(state, "reputation", 50.0), 50.0)
        after = round(_clamp(before + _as_float(effects.get("reputation")), 0.0, 100.0), 2)
        _set_field(state, "reputation", after)
        applied["reputation"] = {"before": before, "after": after, "delta": round(after - before, 2)}
        applied["messages"].append(f"外交声誉 {after - before:+.1f}")

    if effects.get("manpower") is not None:
        delta = _as_float(effects.get("manpower"))
        entry = _player_entry(state)
        before = _as_float(entry.get("manpower_pool", _field(state, "manpower", 0.0)))
        after = max(0.0, round(before + delta, 2))
        countries = _field(state, "countries", None)
        if isinstance(countries, MutableMapping):
            target_entry = countries.get(_player_code(state))
            if isinstance(target_entry, MutableMapping):
                target_entry["manpower_pool"] = after
        if _field(state, "manpower", None) is not None:
            _set_field(state, "manpower", after)
        applied["manpower"] = {"before": before, "after": after, "delta": round(after - before, 2)}
        applied["messages"].append(f"可动员人力 {after - before:+.0f}")

    if effects.get("diplomacy_points") is not None:
        before = _as_int(_field(state, "diplomacy_points", 0))
        after = max(0, before + _as_int(effects.get("diplomacy_points")))
        _set_field(state, "diplomacy_points", after)
        applied["diplomacy_points"] = {"before": before, "after": after, "delta": after - before}
        applied["messages"].append(f"外交点数 {after - before:+d}")

    budget_delta = effects.get("budget_bonus", effects.get("budget_delta"))
    if budget_delta is not None:
        before = _as_float(_field(state, "budget_limit", 0.0))
        after = max(0.0, round(before + _as_float(budget_delta), 2))
        _set_field(state, "budget_limit", after)
        applied["budget"] = {"before": before, "after": after, "delta": round(after - before, 2)}
        applied["messages"].append(f"预算上限 {after - before:+.1f}")

    # 3) 外交关系 ---------------------------------------------------------
    relations = _as_mapping(effects.get("relations"))
    for code, delta in relations.items():
        if str(code).startswith("_"):
            continue
        if not isinstance(delta, (int, float)) or isinstance(delta, bool):
            continue
        after = _apply_relation_delta(state, str(code), float(delta))
        applied["relations"][str(code).upper()] = {"delta": round(float(delta), 2), "after": after}
    if applied["relations"]:
        applied["messages"].append(
            "、".join(f"{code} {item['delta']:+.0f}" for code, item in applied["relations"].items())
        )

    # 4) 省份 -------------------------------------------------------------
    if "province" in effects:
        applied["provinces"] = _apply_province_effects(
            state, effects.get("province"), bindings, event, option
        )
        if applied["provinces"]:
            applied["messages"].append(f"影响 {len(applied['provinces'])} 个省份")

    # 5) 条约 -------------------------------------------------------------
    treaty_effect = effects.get("treaty")
    treaty_entries = (
        [treaty_effect]
        if isinstance(treaty_effect, Mapping)
        else [item for item in _as_list(treaty_effect) if isinstance(item, Mapping)]
    )
    for treaty in treaty_entries:
        summary = _apply_treaty_effect(state, treaty, bindings, event, option, callbacks)
        if not summary:
            continue
        applied["treaties"].append(summary)
        applied["messages"].append(f"{summary['action']} · {summary['target']}")
        memory_action = TREATY_MEMORY_ACTION.get(str(summary["action"]))
        if memory_action:
            record_diplomacy_memory(
                state,
                memory_action,
                str(summary["target"]),
                extra={"source": "event", "event_id": event.get("id"), "option_id": option.get("id")},
            )

    # 6) 旗标 -------------------------------------------------------------
    set_flags = list(effects.get("set_flags") or []) + list(effects.get("flags") or [])
    for flag in set_flags:
        if not flag:
            continue
        _set_flag(state, str(flag))
        applied["flags_set"].append(str(flag))
    for flag in effects.get("clear_flags") or []:
        if not flag:
            continue
        _clear_flag(state, str(flag))
        applied["flags_cleared"].append(str(flag))

    # 7) 事件链 -----------------------------------------------------------
    applied["chains_queued"] = _queue_chain(
        state, effects.get("queue_chain"), bindings, event, option
    )
    if applied["chains_queued"]:
        applied["messages"].append(
            "触发后续事件链：" + "、".join(item["event_id"] for item in applied["chains_queued"])
        )

    # 8) 消费事件链 + 记录冷却 -------------------------------------------
    consumed_event = event.get("_consumed_chain_event")
    if consumed_event:
        pending = _pending_chains(state)
        pending[:] = [
            item
            for item in pending
            if not (
                isinstance(item, Mapping)
                and str(item.get("event_id")) == str(consumed_event)
                and _as_int(item.get("due_turn", 0)) <= _as_int(_field(state, "current_turn", 0))
            )
        ]
    _record_event_fired(state, event)
    applied["summary"] = "；".join(applied["messages"]) or "无直接数值影响"
    return applied


__all__ = [
    "EVENT_CATEGORIES",
    "TRACKED_DIPLOMACY_ACTIONS",
    "EventEngineError",
    "EventOptionLockedError",
    "apply_event_option_effects",
    "compute_brewing_situations",
    "estimate_fire_probability",
    "evaluate_event_conditions",
    "evaluate_option_unlock",
    "load_era_event_catalog",
    "materialize_event",
    "record_diplomacy_memory",
    "select_turn_event",
]
