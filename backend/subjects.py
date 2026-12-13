"""属国（附庸 / 朝贡国）与殖民地系统（v3 契约 §4）。

设计约束：
* 纯标准库 + 鸭子类型（`_field` / `_set_field` / `_as_mapping` / `_as_list` /
  `_clamp`），同时支持 `Mapping` 与属性对象两种 state；
* **不 import `backend.engine` / `backend.schemas` / `backend.peace`**，避免循环依赖，
  因此可与 B1/B3 并行；
* 属国是**有国家码的政体**（写 `state.subjects[code]`）；殖民地**不是政体**
  （写 `state.colonies[colony_id]`，指向一组省份）。

字段与 `backend/peace.py` 的读写点严格一致：
* Subject: `code, display_name, overlord, type, loyalty, tribute_rate,
  created_turn, integration_progress, troops_available, garrison,
  provinces, history`
* Colony: `colony_id, display_name, region, owner, provinces, loyalty,
  investment, governor, garrison, unrest, independence_progress,
  created_turn, history`
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from backend.paths import get_resource_path
from backend.state_utils import clamp

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

SUBJECT_TYPES: tuple[str, ...] = ("vassal", "tributary")

LOYALTY_REBEL = 25.0
LOYALTY_OBEDIENT = 75.0
LOYALTY_MIN = 0.0
LOYALTY_MAX = 100.0

INTEGRATION_TURNS = 10
INTEGRATION_RELATION_MIN = 100.0
INTEGRATION_LOYALTY_MIN = 80.0

#: 单次朝贡调整的限幅（防止一次点击把贡率拉满 / 清零）
TRIBUTE_DELTA_MIN = -20.0
TRIBUTE_DELTA_MAX = 20.0

COLONY_INDEPENDENCE_REBEL = 100.0

#: 属国动作元数据：id -> (中文 label, 外交点代价)
SUBJECT_ACTIONS: dict[str, dict[str, Any]] = {
    "adjust_tribute": {"label": "调整朝贡", "cost": 1},
    "send_advisor": {"label": "派驻顾问", "cost": 1},
    "levy_subject_troops": {"label": "征召军队", "cost": 0},
    "integrate_subject": {"label": "整合属国", "cost": 1},
    "release_subject": {"label": "释放属国", "cost": 1},
    "depose_subject": {"label": "废黜属国", "cost": 1},
    "demand_audience": {"label": "要求觐见", "cost": 0},
    "requisition_tribute": {"label": "征用贡金", "cost": 1},
}

#: 殖民地动作元数据
COLONY_ACTIONS: dict[str, dict[str, Any]] = {
    "invest_colony": {"label": "投资基建", "cost": 1},
    "appoint_governor": {"label": "任命总督", "cost": 1},
    "garrison_colony": {"label": "驻军镇压", "cost": 1},
    "suppress_independence": {"label": "镇压独立运动", "cost": 1},
    "cede_colony": {"label": "割让殖民地", "cost": 1},
}

SUBJECT_ACTION_IDS: tuple[str, ...] = tuple(SUBJECT_ACTIONS)
COLONY_ACTION_IDS: tuple[str, ...] = tuple(COLONY_ACTIONS)


# --------------------------------------------------------------------------- #
# 鸭子类型工具
# --------------------------------------------------------------------------- #


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        value = obj.get(key, default)
    else:
        value = getattr(obj, key, default)
    return default if value is None else value


def _set_field(obj: Any, key: str, value: Any) -> None:
    if isinstance(obj, MutableMapping):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _has_field(obj: Any, key: str) -> bool:
    if isinstance(obj, Mapping):
        return key in obj
    return hasattr(obj, key)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _as_float(value: Any, default: float = 0.0) -> float:
    """安全浮点转换：非法输入与 ``NaN`` / ``±Inf`` 一律返回默认值。"""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number):
        return default
    try:
        return int(number)
    except (TypeError, ValueError, OverflowError):
        return default


# 限幅统一走 `backend.state_utils.clamp`（含 NaN / ±Inf 防护）；
# 保留模块内 `_clamp` 别名，既有内部与测试调用零改动。
_clamp = clamp


def _finite_or_none(value: Any) -> float | None:
    """把外部浮点参数归一化为有限浮点数；非数值 / ``NaN`` / ``Inf`` 返回 ``None``。"""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _engine_error(message: str, status_code: int = 400) -> Exception:
    """延迟导入 `EngineError`，保持本模块「不 import engine」的解耦约束。"""
    from backend.engine import EngineError

    return EngineError(message, status_code)


def _turn(state: Any) -> int:
    return _as_int(_field(state, "current_turn", 0), 0)


def _player_code(state: Any) -> str:
    config = _as_mapping(_field(state, "config", {}))
    return str(config.get("player_country", "PLAYER") or "PLAYER").strip().upper()


def _provinces(state: Any) -> dict[str, Any]:
    raw = _field(state, "provinces", {})
    return dict(raw) if isinstance(raw, Mapping) else {}


def _relation_to_player(state: Any, code: str) -> float:
    relations = _field(state, "relations", {}) or {}
    if not isinstance(relations, Mapping):
        return 0.0
    player = _player_code(state)
    row = relations.get(player)
    if isinstance(row, Mapping) and code in row:
        return _as_float(row.get(code), 0.0)
    row = relations.get(code)
    if isinstance(row, Mapping) and player in row:
        return _as_float(row.get(player), 0.0)
    return 0.0


def _shift_relation(state: Any, code: str, delta: float) -> float:
    relations = _field(state, "relations", None)
    if not isinstance(relations, MutableMapping):
        return _relation_to_player(state, code)
    player = _player_code(state)
    for a, b in ((player, code), (code, player)):
        row = relations.get(a)
        if not isinstance(row, MutableMapping):
            row = {}
            relations[a] = row
        row[b] = round(_clamp(_as_float(row.get(b), 0.0) + delta, -100.0, 100.0), 2)
    return _relation_to_player(state, code)


def _ensure_container(state: Any, name: str) -> dict[str, Any]:
    raw = _field(state, name, None)
    if isinstance(raw, MutableMapping):
        return raw
    container: dict[str, Any] = {}
    _set_field(state, name, container)
    return container


def _display_name(state: Any, code: str) -> str:
    for container in ("polities", "countries", "map_states", "minor_states"):
        table = _field(state, container, None)
        if not isinstance(table, Mapping):
            continue
        entry = table.get(code)
        if isinstance(entry, Mapping):
            name = entry.get("display_name") or entry.get("name")
            if name:
                return str(name)
    return str(code)


# --------------------------------------------------------------------------- #
# 名册加载
# --------------------------------------------------------------------------- #


def _load_json(relative_path: str) -> dict[str, Any]:
    try:
        path = get_resource_path(relative_path)
    except Exception:  # pragma: no cover - 资源路径异常时优雅降级
        logger.warning("属国资源路径解析失败：%s", relative_path, exc_info=True)
        return {}
    try:
        import json

        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        logger.warning("属国名册读取失败：%s", relative_path, exc_info=True)
        return {}
    return payload if isinstance(payload, dict) else {}


def load_era_subjects(era_id: str) -> dict[str, Any]:
    """读取 `backend/era_configs/subjects_era{N}.json` 开局名册。

    缺失或损坏时返回空名册（不抛异常），保证旧配置也能启动。
    """

    key = str(era_id or "").strip().lower()
    prefix = key.split("_", 1)[0] or "era1"
    payload = _load_json(f"backend/era_configs/subjects_{prefix}.json")
    subjects = payload.get("subjects")
    colonies = payload.get("colonies")
    return {
        "era_id": str(payload.get("era_id") or era_id),
        "subjects": list(subjects) if isinstance(subjects, list) else [],
        "colonies": list(colonies) if isinstance(colonies, list) else [],
        "note": str(payload.get("_note") or ""),
    }


# --------------------------------------------------------------------------- #
# 省份匹配
# --------------------------------------------------------------------------- #


def _norm(text: Any) -> str:
    return "".join(str(text or "").strip().lower().split())


def match_provinces(state: Any, entry: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """按 `region` / `display_name` / `owner_id` 匹配省份。

    返回 `(province_ids, unmatched_regions)`。匹配不到**不报错**——省份数据会被
    D1/D2 重做，旧数据下宁可暴露「待映射」也不要崩。
    """

    provinces = _provinces(state)
    wanted_regions = [_norm(r) for r in _as_list(entry.get("regions")) if _norm(r)]
    wanted_names = [_norm(n) for n in _as_list(entry.get("province_names")) if _norm(n)]
    owner = str(entry.get("owner") or entry.get("code") or "").strip().upper()

    matched: list[str] = []
    seen: set[str] = set()
    for pid, province in provinces.items():
        if not isinstance(province, Mapping):
            continue
        region = _norm(province.get("region"))
        name = _norm(province.get("display_name") or province.get("name"))
        province_owner = str(province.get("owner_id") or "").strip().upper()
        hit = False
        if wanted_regions and region and region in wanted_regions:
            hit = True
        elif wanted_names and name and name in wanted_names:
            hit = True
        elif not wanted_regions and not wanted_names and owner and province_owner == owner:
            hit = True
        if hit and str(pid) not in seen:
            seen.add(str(pid))
            matched.append(str(pid))

    unmatched = [r for r in _as_list(entry.get("regions")) if _norm(r)]
    if matched:
        matched_regions = {
            _norm(_provinces(state).get(pid, {}).get("region"))
            for pid in matched
            if isinstance(_provinces(state).get(pid), Mapping)
        }
        unmatched = [r for r in unmatched if _norm(r) not in matched_regions]
    return matched, unmatched


# --------------------------------------------------------------------------- #
# 初始化
# --------------------------------------------------------------------------- #


def init_subjects(state: Any) -> None:
    """开局填充 `state.subjects` 与 `state.colonies`（§4.1 / §4.2）。"""

    catalog = load_era_subjects(_field(state, "era_id", ""))
    turn = _turn(state)
    subjects = _ensure_container(state, "subjects")
    colonies = _ensure_container(state, "colonies")

    for row in catalog["subjects"]:
        if not isinstance(row, Mapping):
            continue
        code = str(row.get("code") or "").strip().upper()
        if not code:
            continue
        province_ids, unmatched = match_provinces(state, row)
        subjects[code] = {
            "code": code,
            "display_name": str(row.get("display_name") or code),
            "overlord": str(row.get("overlord") or _player_code(state)).strip().upper(),
            "type": str(row.get("type") or "vassal"),
            "loyalty": round(_clamp(_as_float(row.get("loyalty"), 60.0)), 1),
            "tribute_rate": round(_clamp(_as_float(row.get("tribute_rate"), 30.0)), 1),
            "created_turn": turn,
            "integration_progress": 0.0,
            "troops_available": str(row.get("type") or "vassal") == "vassal",
            "garrison": round(_as_float(row.get("garrison"), 0.0), 2),
            "provinces": province_ids,
            "unmatched_regions": unmatched,
            "historical_note": str(row.get("historical_note") or ""),
            "history": [f"turn{turn}: 开局册封"],
        }

    for row in catalog["colonies"]:
        if not isinstance(row, Mapping):
            continue
        colony_id = str(row.get("colony_id") or row.get("id") or "").strip()
        if not colony_id:
            continue
        province_ids, unmatched = match_provinces(state, row)
        colonies[colony_id] = {
            "colony_id": colony_id,
            "display_name": str(row.get("display_name") or colony_id),
            "region": str(row.get("region") or ""),
            "owner": str(row.get("owner") or _player_code(state)).strip().upper(),
            "provinces": province_ids,
            "unmatched_regions": unmatched,
            "loyalty": round(_clamp(_as_float(row.get("loyalty"), 55.0)), 1),
            "investment": round(_clamp(_as_float(row.get("investment"), 20.0)), 1),
            "governor": row.get("governor"),
            "garrison": round(_as_float(row.get("garrison"), 0.0), 2),
            "unrest": round(_clamp(_as_float(row.get("unrest"), 15.0)), 1),
            "independence_progress": 0.0,
            "active": True,
            "created_turn": turn,
            "historical_note": str(row.get("historical_note") or ""),
            "history": [f"turn{turn}: 开局设立"],
        }
        for pid in province_ids:
            province = _provinces(state).get(pid)
            if isinstance(province, MutableMapping):
                province["is_colonial"] = True
                province["colonial_owner"] = colonies[colony_id]["owner"]


# --------------------------------------------------------------------------- #
# 可用性
# --------------------------------------------------------------------------- #


def _subject(state: Any, code: str) -> dict[str, Any] | None:
    subjects = _field(state, "subjects", None)
    if not isinstance(subjects, Mapping):
        return None
    entry = subjects.get(str(code).strip().upper())
    return dict(entry) if isinstance(entry, Mapping) else None


def _colony(state: Any, colony_id: str) -> dict[str, Any] | None:
    colonies = _field(state, "colonies", None)
    if not isinstance(colonies, Mapping):
        return None
    entry = colonies.get(str(colony_id))
    return dict(entry) if isinstance(entry, Mapping) else None


def subject_action_availability(state: Any, code: str, action: str) -> dict[str, Any]:
    """返回 `{allowed, gate_reason, cost, effect_preview}`。"""

    meta = SUBJECT_ACTIONS.get(action)
    if meta is None:
        return {"allowed": False, "gate_reason": f"未知属国动作：{action}", "cost": 0, "effect_preview": ""}
    subject = _subject(state, code)
    if subject is None:
        return {"allowed": False, "gate_reason": "该国不是我国属国", "cost": meta["cost"], "effect_preview": ""}
    player = _player_code(state)
    if str(subject.get("overlord") or "") != player:
        return {"allowed": False, "gate_reason": "该国不是我国属国", "cost": meta["cost"], "effect_preview": ""}

    loyalty = _as_float(subject.get("loyalty"), 50.0)
    relation = _relation_to_player(state, code)
    subject_type = str(subject.get("type") or "vassal")
    points = _as_int(_field(state, "diplomacy_points", 0), 0)

    gate_reason: str | None = None
    preview = ""
    if action == "adjust_tribute":
        preview = "贡率 +10 / 忠诚 -6"
    elif action == "send_advisor":
        preview = "忠诚 +8"
    elif action == "levy_subject_troops":
        if subject_type != "vassal":
            gate_reason = "朝贡国不出兵"
        elif loyalty < LOYALTY_OBEDIENT:
            gate_reason = f"需忠诚 ≥ {LOYALTY_OBEDIENT:.0f}（当前 {loyalty:.0f}）"
        elif not subject.get("troops_available", True):
            gate_reason = "本回合已征召"
        else:
            preview = "抽调属国军队参战，忠诚 -5"
    elif action == "integrate_subject":
        if subject_type != "vassal":
            gate_reason = "只有附庸可整合"
        elif relation < INTEGRATION_RELATION_MIN:
            gate_reason = f"需关系 ≥ {INTEGRATION_RELATION_MIN:.0f}（当前 {relation:+.0f}）"
        elif loyalty < INTEGRATION_LOYALTY_MIN:
            gate_reason = f"需忠诚 ≥ {INTEGRATION_LOYALTY_MIN:.0f}（当前 {loyalty:.0f}）"
        else:
            preview = f"整合进度 +{100.0 / INTEGRATION_TURNS:.0f}（{INTEGRATION_TURNS} 回合完成）"
    elif action == "release_subject":
        preview = "属国独立，关系 +20"
    elif action == "depose_subject":
        if loyalty >= LOYALTY_REBEL:
            gate_reason = f"需忠诚 < {LOYALTY_REBEL:.0f} 才可废黜（当前 {loyalty:.0f}）"
        else:
            preview = "属国独立并敌对，关系 -40"
    elif action == "demand_audience":
        preview = "忠诚 +3，关系 +4"
    elif action == "requisition_tribute":
        if loyalty < LOYALTY_REBEL:
            gate_reason = "忠诚过低，征用将引发叛乱"
        else:
            preview = "一次性贡金，忠诚 -10"

    if gate_reason is None and points < int(meta["cost"]):
        gate_reason = f"外交点数不足：需要 {meta['cost']}，剩余 {points}"

    return {
        "allowed": gate_reason is None,
        "gate_reason": gate_reason,
        "cost": int(meta["cost"]),
        "effect_preview": preview,
    }


def colony_action_availability(state: Any, colony_id: str, action: str) -> dict[str, Any]:
    meta = COLONY_ACTIONS.get(action)
    if meta is None:
        return {"allowed": False, "gate_reason": f"未知殖民地动作：{action}", "cost": 0, "effect_preview": ""}
    colony = _colony(state, colony_id)
    if colony is None:
        return {"allowed": False, "gate_reason": "殖民地不存在", "cost": meta["cost"], "effect_preview": ""}
    if str(colony.get("owner") or "") != _player_code(state):
        return {"allowed": False, "gate_reason": "非我国殖民地", "cost": meta["cost"], "effect_preview": ""}
    points = _as_int(_field(state, "diplomacy_points", 0), 0)
    gate_reason: str | None = None
    preview = ""
    unrest = _as_float(colony.get("unrest"), 0.0)
    independence = _as_float(colony.get("independence_progress"), 0.0)
    if action == "invest_colony":
        preview = "投资 +10，产出提升"
    elif action == "appoint_governor":
        preview = "忠诚 +6，独立性 -4"
    elif action == "garrison_colony":
        preview = "动荡 -12，独立性 -6"
    elif action == "suppress_independence":
        if independence < 20.0:
            gate_reason = "独立运动尚未成形"
        else:
            preview = "独立性 -20，动荡 +8"
    elif action == "cede_colony":
        preview = "殖民地转交他国"

    if gate_reason is None and points < int(meta["cost"]):
        gate_reason = f"外交点数不足：需要 {meta['cost']}，剩余 {points}"
    return {
        "allowed": gate_reason is None,
        "gate_reason": gate_reason,
        "cost": int(meta["cost"]),
        "effect_preview": preview,
    }


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #


def _spend(state: Any, cost: int) -> None:
    if cost <= 0:
        return
    _set_field(state, "diplomacy_points", max(0, _as_int(_field(state, "diplomacy_points", 0), 0) - cost))


def gate_error_code(gate_reason: Any) -> str:
    """把门控原因归一化为**结构化错误码**（HTTP 层不再依赖中文子串匹配）。

    与既有人类可读 `message` 共存，前端/测试可同时消费两者。
    """
    text = str(gate_reason or "")
    if "外交点数不足" in text:
        return "insufficient_diplomacy_points"
    if "未知属国动作" in text or "未知殖民地动作" in text:
        return "unknown_action"
    if "不是我国属国" in text or "非我国殖民地" in text:
        return "not_owned"
    if "不存在" in text:
        return "not_found"
    return "action_not_allowed"


def _failure(gate_reason: Any, label: str, *, prefix: str = "无法执行") -> dict[str, Any]:
    """统一的失败载荷：`success=False` + 人类可读消息 + 结构化 `error_code`。"""
    return {
        "success": False,
        "message": f"{prefix}「{label}」：{gate_reason}",
        "error_code": gate_error_code(gate_reason),
        "gate_reason": str(gate_reason or ""),
        "applied": {},
    }


def act_subject(state: Any, code: str, action: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """执行属国动作。失败时**不改 state**。"""

    availability = subject_action_availability(state, code, action)
    if not availability["allowed"]:
        return _failure(
            availability["gate_reason"],
            str(SUBJECT_ACTIONS.get(action, {}).get("label", action)),
        )
    params = _as_mapping(params)
    subjects = _ensure_container(state, "subjects")
    key = str(code).strip().upper()
    subject = subjects.get(key)
    if not isinstance(subject, MutableMapping):
        return _failure("属国不存在", str(SUBJECT_ACTIONS.get(action, {}).get("label", action)))
    params = _as_mapping(params)
    subjects = _ensure_container(state, "subjects")
    key = str(code).strip().upper()
    subject = subjects.get(key)
    if not isinstance(subject, MutableMapping):
        return {"success": False, "message": "属国不存在", "applied": {}}

    turn = _turn(state)
    loyalty = _as_float(subject.get("loyalty"), 50.0)
    applied: dict[str, Any] = {"action": action, "code": key}
    message = ""

    if action == "adjust_tribute":
        raw_delta = params.get("delta", 10.0)
        delta = _finite_or_none(raw_delta)
        if delta is None:
            raise _engine_error(
                f"朝贡调整量必须为有限数值（收到 {raw_delta!r}）", 400
            )
        delta = max(TRIBUTE_DELTA_MIN, min(TRIBUTE_DELTA_MAX, delta))
        old_rate = round(_clamp(_as_float(subject.get("tribute_rate"), 30.0)), 1)
        new_rate = round(_clamp(old_rate + delta), 1)
        actual_delta = new_rate - old_rate
        subject["tribute_rate"] = new_rate
        subject["loyalty"] = round(_clamp(loyalty - actual_delta * 0.6), 1)
        applied.update(
            {
                "tribute_rate": subject["tribute_rate"],
                "loyalty": subject["loyalty"],
                "requested_delta": round(delta, 3),
                "actual_delta": round(actual_delta, 3),
            }
        )
        message = f"对 {_display_name(state, key)} 调整朝贡至 {subject['tribute_rate']:.0f}%"
    elif action == "send_advisor":
        subject["loyalty"] = round(_clamp(loyalty + 8.0), 1)
        applied["loyalty"] = subject["loyalty"]
        message = f"向 {_display_name(state, key)} 派驻顾问，忠诚升至 {subject['loyalty']:.0f}"
    elif action == "levy_subject_troops":
        subject["troops_available"] = False
        subject["loyalty"] = round(_clamp(loyalty - 5.0), 1)
        applied["loyalty"] = subject["loyalty"]
        message = f"征召 {_display_name(state, key)} 的军队参战"
    elif action == "integrate_subject":
        step = 100.0 / INTEGRATION_TURNS
        subject["integration_progress"] = round(
            _clamp(_as_float(subject.get("integration_progress"), 0.0) + step), 1
        )
        applied["integration_progress"] = subject["integration_progress"]
        message = f"整合 {_display_name(state, key)}：进度 {subject['integration_progress']:.0f}%"
    elif action == "release_subject":
        _release_subject(state, key, relation_delta=20.0, hostile=False)
        applied["released"] = key
        message = f"释放 {_display_name(state, key)} 独立"
    elif action == "depose_subject":
        _release_subject(state, key, relation_delta=-40.0, hostile=True)
        applied["deposed"] = key
        message = f"废黜 {_display_name(state, key)}，其转而敌对"
    elif action == "demand_audience":
        subject["loyalty"] = round(_clamp(loyalty + 3.0), 1)
        _shift_relation(state, key, 4.0)
        applied["loyalty"] = subject["loyalty"]
        message = f"{_display_name(state, key)} 遣使觐见"
    elif action == "requisition_tribute":
        subject["loyalty"] = round(_clamp(loyalty - 10.0), 1)
        metrics = _field(state, "metrics", None)
        if isinstance(metrics, MutableMapping):
            metrics["economy"] = round(_clamp(_as_float(metrics.get("economy"), 50.0) + 2.0), 2)
        applied["loyalty"] = subject["loyalty"]
        message = f"征用 {_display_name(state, key)} 贡金"

    _spend(state, availability["cost"])
    history = subject.get("history")
    if isinstance(history, list):
        history.append(f"turn{turn}: {message}")
    return {"success": True, "message": message, "applied": applied}


def _release_subject(state: Any, code: str, *, relation_delta: float, hostile: bool) -> None:
    subjects = _ensure_container(state, "subjects")
    subject = subjects.pop(str(code).strip().upper(), None)
    if isinstance(subject, MutableMapping):
        _shift_relation(state, code, relation_delta)
        for container in ("polities", "countries", "map_states", "minor_states"):
            table = _field(state, container, None)
            if isinstance(table, Mapping):
                entry = table.get(code)
                if isinstance(entry, MutableMapping):
                    entry["sovereign_of"] = None
                    entry["subject_type"] = None
                    if hostile:
                        entry["status_to_player"] = "active"
                    entry["released_from"] = _player_code(state)


def act_colony(state: Any, colony_id: str, action: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    availability = colony_action_availability(state, colony_id, action)
    if not availability["allowed"]:
        return _failure(
            availability["gate_reason"],
            str(COLONY_ACTIONS.get(action, {}).get("label", action)),
        )
    params = _as_mapping(params)
    colonies = _ensure_container(state, "colonies")
    colony = colonies.get(str(colony_id))
    if not isinstance(colony, MutableMapping):
        return _failure("殖民地不存在", str(COLONY_ACTIONS.get(action, {}).get("label", action)))

    turn = _turn(state)
    applied: dict[str, Any] = {"action": action, "colony_id": str(colony_id)}
    message = ""
    if action == "invest_colony":
        colony["investment"] = round(_clamp(_as_float(colony.get("investment"), 0.0) + 10.0), 1)
        applied["investment"] = colony["investment"]
        message = f"投资 {colony.get('display_name', colony_id)} 基建"
    elif action == "appoint_governor":
        colony["governor"] = str(params.get("governor") or "总督")
        colony["loyalty"] = round(_clamp(_as_float(colony.get("loyalty"), 50.0) + 6.0), 1)
        colony["independence_progress"] = round(
            max(0.0, _as_float(colony.get("independence_progress"), 0.0) - 4.0), 1
        )
        applied["loyalty"] = colony["loyalty"]
        message = f"为 {colony.get('display_name', colony_id)} 任命总督"
    elif action == "garrison_colony":
        colony["garrison"] = round(_as_float(colony.get("garrison"), 0.0) + 1.0, 2)
        colony["unrest"] = round(_clamp(_as_float(colony.get("unrest"), 0.0) - 12.0), 1)
        colony["independence_progress"] = round(
            max(0.0, _as_float(colony.get("independence_progress"), 0.0) - 6.0), 1
        )
        applied["unrest"] = colony["unrest"]
        message = f"向 {colony.get('display_name', colony_id)} 增派驻军"
    elif action == "suppress_independence":
        colony["independence_progress"] = round(
            max(0.0, _as_float(colony.get("independence_progress"), 0.0) - 20.0), 1
        )
        colony["unrest"] = round(_clamp(_as_float(colony.get("unrest"), 0.0) + 8.0), 1)
        applied["independence_progress"] = colony["independence_progress"]
        message = f"镇压 {colony.get('display_name', colony_id)} 独立运动"
    elif action == "cede_colony":
        target = str(params.get("target") or "").strip().upper()
        if not target:
            return {
                "success": False,
                "message": "需指定割让对象",
                "error_code": "missing_target",
                "applied": {},
            }
        colony["owner"] = target
        colony["loyalty"] = round(_clamp(_as_float(colony.get("loyalty"), 50.0) - 25.0), 1)
        colony["active"] = True
        _sync_colony_provinces(state, colony, target)
        applied["owner"] = target
        message = f"将 {colony.get('display_name', colony_id)} 割让给 {target}"

    _spend(state, availability["cost"])
    history = colony.get("history")
    if isinstance(history, list):
        history.append(f"turn{turn}: {message}")
    return {"success": True, "message": message, "applied": applied}


def _sync_colony_provinces(state: Any, colony: Mapping[str, Any], owner: str) -> None:
    provinces = _provinces(state)
    for pid in _as_list(colony.get("provinces")):
        province = provinces.get(str(pid))
        if isinstance(province, MutableMapping):
            province["owner_id"] = owner
            province["controller_id"] = owner
            province["colonial_owner"] = owner
            cores = province.get("core_ids")
            if isinstance(cores, list) and owner not in cores:
                cores.append(owner)


# --------------------------------------------------------------------------- #
# 回合演化
# --------------------------------------------------------------------------- #


def step_subjects(state: Any) -> dict[str, Any]:
    """每回合演化忠诚度、独立运动与整合进度。返回本回合事件摘要。"""

    events: list[str] = []
    turn = _turn(state)
    player = _player_code(state)
    metrics = _as_mapping(_field(state, "metrics", {}))
    stability = _as_float(_field(state, "stability", 0.0), 0.0)
    reputation = _as_float(_field(state, "reputation", 50.0), 50.0)
    sliders = _as_mapping(_field(state, "sliders", {}))
    league_tribute = _as_float(sliders.get("league_tribute"), 50.0)

    subjects = _field(state, "subjects", None)
    if isinstance(subjects, MutableMapping):
        for code in list(subjects):
            subject = subjects.get(code)
            if not isinstance(subject, MutableMapping):
                continue
            loyalty = _as_float(subject.get("loyalty"), 50.0)
            tribute = _as_float(subject.get("tribute_rate"), 30.0)
            subject_type = str(subject.get("type") or "vassal")

            # 忠诚漂移：贡率越高越离心；宗主稳定度/声誉越高越向心。
            drift = 0.0
            drift -= max(0.0, tribute - 35.0) * 0.12
            drift += max(0.0, 35.0 - tribute) * 0.06
            drift += stability * 1.2
            drift += (reputation - 50.0) * 0.05
            if subject_type == "tributary":
                # era1：同盟赋税滑块直接驱动朝贡国忠诚（§4.3）。
                drift -= max(0.0, league_tribute - 50.0) * 0.18
                drift += max(0.0, 50.0 - league_tribute) * 0.10
            loyalty = _clamp(loyalty + drift)
            subject["loyalty"] = round(loyalty, 1)

            if loyalty < LOYALTY_REBEL:
                _release_subject(state, code, relation_delta=-40.0, hostile=True)
                events.append(f"{_display_name(state, code)} 忠诚崩溃，脱离我国并转而敌对")
                continue

            # 整合进度：仅在关系与忠诚双达标时推进；满 100 则并入宗主。
            relation = _relation_to_player(state, code)
            if (
                subject_type == "vassal"
                and relation >= INTEGRATION_RELATION_MIN
                and loyalty >= INTEGRATION_LOYALTY_MIN
            ):
                progress = _as_float(subject.get("integration_progress"), 0.0) + 100.0 / INTEGRATION_TURNS
                subject["integration_progress"] = round(_clamp(progress), 1)
                if progress >= 100.0:
                    _integrate(state, code, subject)
                    events.append(f"{_display_name(state, code)} 正式并入我国版图")
                    continue
            elif subject_type == "vassal":
                subject["integration_progress"] = round(
                    max(0.0, _as_float(subject.get("integration_progress"), 0.0) - 5.0), 1
                )

            subject["troops_available"] = subject_type == "vassal" and loyalty >= LOYALTY_OBEDIENT
            history = subject.get("history")
            if isinstance(history, list) and turn % 5 == 0:
                history.append(f"turn{turn}: 忠诚 {loyalty:.0f}")

    colonies = _field(state, "colonies", None)
    if isinstance(colonies, MutableMapping):
        for colony_id in list(colonies):
            colony = colonies.get(colony_id)
            if not isinstance(colony, MutableMapping):
                continue
            if str(colony.get("owner") or "") != player:
                continue
            loyalty = _as_float(colony.get("loyalty"), 50.0)
            investment = _as_float(colony.get("investment"), 0.0)
            unrest = _as_float(colony.get("unrest"), 0.0)
            garrison = _as_float(colony.get("garrison"), 0.0)

            drift = (investment - 40.0) * 0.05 - unrest * 0.06 + garrison * 1.5
            loyalty = _clamp(loyalty + drift)
            colony["loyalty"] = round(loyalty, 1)
            colony["unrest"] = round(_clamp(unrest + (40.0 - loyalty) * 0.05), 1)
            if loyalty < LOYALTY_REBEL:
                colony["independence_progress"] = round(
                    _clamp(_as_float(colony.get("independence_progress"), 0.0) + 12.0), 1
                )
            if _as_float(colony.get("independence_progress"), 0.0) >= COLONY_INDEPENDENCE_REBEL:
                events.append(f"{colony.get('display_name', colony_id)} 爆发独立运动")
                colony["independence_progress"] = 0.0
                colony["loyalty"] = round(_clamp(loyalty + 15.0), 1)

    return {"events": events, "turn": turn}


def _integrate(state: Any, code: str, subject: Mapping[str, Any]) -> None:
    """整合：属国省份变本土省（`owner_id` 改宗主、`core_ids` 加宗主）。"""

    player = _player_code(state)
    provinces = _provinces(state)
    for pid in _as_list(subject.get("provinces")):
        province = provinces.get(str(pid))
        if isinstance(province, MutableMapping):
            province["owner_id"] = player
            province["controller_id"] = player
            cores = province.get("core_ids")
            if isinstance(cores, list) and player not in cores:
                cores.append(player)
    subjects = _ensure_container(state, "subjects")
    subjects.pop(str(code).strip().upper(), None)
    overrides = _ensure_container(state, "territory_overrides")
    overrides[str(code).strip().upper()] = {
        "owner": player,
        "owner_name": _display_name(state, player),
        "status": "annexed",
        "year": _as_int(_field(state, "year", 0), 0),
        "territory_name": str(subject.get("display_name") or code),
    }
    for container in ("polities", "countries", "map_states"):
        table = _field(state, container, None)
        if isinstance(table, Mapping):
            entry = table.get(code)
            if isinstance(entry, MutableMapping):
                entry["sovereign_of"] = None
                entry["subject_type"] = None
                entry["status_to_player"] = "annexed"


# --------------------------------------------------------------------------- #
# 经济与军事贡献
# --------------------------------------------------------------------------- #


def _code_upper(value: Any) -> str:
    return str(value or "").strip().upper()


def _province_value(province: Any, key: str, default: Any = None) -> Any:
    if isinstance(province, Mapping):
        value = province.get(key, default)
    else:
        value = getattr(province, key, default)
    return default if value is None else value


def _valid_colony_production(state: Any, colony: Mapping[str, Any], overlord_code: str) -> float:
    """仅统计归宗主所有且未被他国实际控制的殖民省份产出。"""

    provinces = _provinces(state)
    production = 0.0
    for pid in _as_list(colony.get("provinces")):
        province = provinces.get(str(pid))
        if province is None:
            continue
        owner_id = _code_upper(_province_value(province, "owner_id", ""))
        controller_id = _code_upper(_province_value(province, "controller_id", ""))
        # owner_id 缺失时按殖民地成员关系归宗主（兼容最小夹具）；显式异主则不计。
        if owner_id and owner_id != overlord_code:
            continue
        if controller_id and controller_id != overlord_code:
            continue
        production += _as_float(_province_value(province, "production", 0.0), 0.0)
    return production


def _country_entry(state: Any, code: str) -> Any:
    for container_name in ("countries", "polities"):
        table = _field(state, container_name, None)
        if isinstance(table, Mapping):
            entry = table.get(code)
            if entry is not None:
                return entry
    return None


def _country_metrics_economy(state: Any, code: str) -> float:
    entry = _country_entry(state, str(code))
    if entry is None:
        return 40.0
    metrics = _field(entry, "metrics", None)
    if isinstance(metrics, Mapping):
        return _as_float(metrics.get("economy"), 40.0)
    return _as_float(_field(entry, "economy", 40.0), 40.0)


def _colony_income_share(production: float, investment: float) -> float:
    return float(production) * (0.5 + float(investment) / 200.0) / 20.0


def subject_income(state: Any, overlord: str | None = None) -> dict[str, Any]:
    """属国 / 殖民地对宗主的每回合收入。**取代** engine 的固定分红。

    ``overlord`` 为 None 时使用玩家码（向后兼容）。殖民地只统计
    ``owner_id == overlord`` 且控制方为空或宗主本人的省份；被占领省份
    给宗主零收入。显式 ``active=False`` 的殖民地（已由
    `prune_colony_membership` 判亡）被忽略。
    """

    target = _code_upper(overlord) if overlord is not None else _player_code(state)
    per_subject: dict[str, Any] = {}
    economy = 0.0
    military = 0.0
    diplomacy = 0.0

    subjects = _field(state, "subjects", None)
    if isinstance(subjects, Mapping):
        for code, subject in subjects.items():
            if not isinstance(subject, Mapping):
                continue
            if _code_upper(subject.get("overlord")) != target:
                continue
            loyalty = _as_float(subject.get("loyalty"), 50.0)
            tribute = _as_float(subject.get("tribute_rate"), 30.0) / 100.0
            base_economy = _country_metrics_economy(state, str(code))
            tribute_income = tribute * base_economy * (0.5 + loyalty / 200.0) / 10.0
            troops = 0.0
            if str(subject.get("type") or "vassal") == "vassal" and loyalty >= LOYALTY_OBEDIENT:
                troops = _as_float(subject.get("garrison"), 1.0) * (loyalty / 100.0)
            per_subject[str(code)] = {
                "economy": round(tribute_income, 3),
                "military": round(troops, 3),
                "loyalty": round(loyalty, 1),
                "tribute_rate": round(tribute * 100.0, 1),
            }
            economy += tribute_income
            military += troops
            diplomacy += 0.2 if loyalty >= LOYALTY_OBEDIENT else 0.0

    colonies = _field(state, "colonies", None)
    if isinstance(colonies, Mapping):
        for colony_id, colony in colonies.items():
            if not isinstance(colony, Mapping):
                continue
            if _code_upper(colony.get("owner")) != target:
                continue
            if colony.get("active", True) is False:
                continue
            investment = _as_float(colony.get("investment"), 0.0)
            independence = _as_float(colony.get("independence_progress"), 0.0)
            production = _valid_colony_production(state, colony, target)
            income = _colony_income_share(production, investment)
            if independence >= COLONY_INDEPENDENCE_REBEL:
                income = 0.0
            per_subject[str(colony_id)] = {
                "economy": round(income, 3),
                "military": 0.0,
                "loyalty": round(_as_float(colony.get("loyalty"), 50.0), 1),
                "is_colony": True,
                "active": bool(colony.get("active", True)),
            }
            economy += income

    return {
        "economy": round(economy, 3),
        "military": round(military, 3),
        "diplomacy": round(diplomacy, 3),
        "per_subject": per_subject,
    }


def war_administration_income(state: Any) -> dict[str, dict[str, Any]]:
    """占领者对异主殖民省份的战时行政收入（该省殖民收入份额的 50%）。

    返回 ``{controller: {"economy": total, "per_colony": {colony_id: amount}}}``。
    """

    colonies = _field(state, "colonies", None)
    if not isinstance(colonies, Mapping):
        return {}
    provinces = _provinces(state)
    result: dict[str, dict[str, Any]] = {}
    for colony_id, colony in colonies.items():
        if not isinstance(colony, Mapping):
            continue
        if colony.get("active", True) is False:
            continue
        owner = _code_upper(colony.get("owner"))
        if not owner:
            continue
        investment = _as_float(colony.get("investment"), 0.0)
        independence = _as_float(colony.get("independence_progress"), 0.0)
        for pid in _as_list(colony.get("provinces")):
            province = provinces.get(str(pid))
            if province is None:
                continue
            owner_id = _code_upper(_province_value(province, "owner_id", "")) or owner
            if owner_id != owner:
                continue
            controller = _code_upper(_province_value(province, "controller_id", ""))
            if not controller or controller == owner:
                continue
            production = _as_float(_province_value(province, "production", 0.0), 0.0)
            share = _colony_income_share(production, investment) * 0.5
            if independence >= COLONY_INDEPENDENCE_REBEL:
                share = 0.0
            bucket = result.setdefault(controller, {"economy": 0.0, "per_colony": {}})
            bucket["economy"] = float(bucket["economy"]) + share
            per_colony = bucket["per_colony"]
            per_colony[str(colony_id)] = float(per_colony.get(str(colony_id), 0.0)) + share
    for bucket in result.values():
        bucket["economy"] = round(float(bucket["economy"]), 3)
        bucket["per_colony"] = {
            str(cid): round(float(amount), 3) for cid, amount in dict(bucket["per_colony"]).items()
        }
    return result


def prune_colony_membership(state: Any) -> dict[str, Any]:
    """移除已不归殖民地宗主所有的省份；成员为空时标记殖民地 inactive。

    仅按 ``owner_id`` 修剪：仍归宗主但被他国占领（``controller_id`` 异主）
    的省份保留在册（宗主收入为 0，但殖民地仍可作为和谈条款）。
    省份条目缺失时谨慎保留，避免夹具/未加载省份被误判亡。
    """

    colonies = _field(state, "colonies", None)
    if not isinstance(colonies, MutableMapping):
        return {}
    provinces = _provinces(state)
    summary: dict[str, Any] = {}
    for colony_id, colony in list(colonies.items()):
        if not isinstance(colony, MutableMapping):
            continue
        owner = _code_upper(colony.get("owner"))
        kept: list[Any] = []
        removed: list[Any] = []
        for pid in _as_list(colony.get("provinces")):
            province = provinces.get(str(pid))
            if province is None:
                kept.append(pid)
                continue
            owner_id = _code_upper(_province_value(province, "owner_id", ""))
            if owner_id and owner and owner_id != owner:
                removed.append(pid)
            else:
                kept.append(pid)
        colony["provinces"] = kept
        if kept:
            colony["active"] = True
        else:
            colony["active"] = False
        summary[str(colony_id)] = {
            "removed": removed,
            "provinces": list(kept),
            "active": bool(colony.get("active", True)),
        }
    return summary


def apply_colonial_dividends(state: Any) -> dict[str, dict[str, float]]:
    """把 AI 宗主的殖民红利落账到其国家指标（玩家走 engine 分红，不重复计）。

    每位非玩家殖民宗主：``min(1.0, 25% * subject_income.economy)`` 计入经济，
    有忠诚殖民地时军备 +0.05；作为占领者时另计战时行政收入全额。
    """

    player = _player_code(state)
    colonies = _field(state, "colonies", None)
    overlords: set[str] = set()
    loyal_overlords: set[str] = set()
    if isinstance(colonies, Mapping):
        for colony in colonies.values():
            if not isinstance(colony, Mapping):
                continue
            if colony.get("active", True) is False:
                continue
            owner = _code_upper(colony.get("owner"))
            if not owner or owner == player:
                continue
            overlords.add(owner)
            if _as_float(colony.get("loyalty"), 50.0) >= 50.0:
                loyal_overlords.add(owner)

    war_admin = war_administration_income(state)
    codes = sorted((overlords | set(war_admin.keys())) - {player})
    applied: dict[str, dict[str, float]] = {}
    for code in codes:
        entry = _country_entry(state, code)
        metrics = _field(entry, "metrics", None) if entry is not None else None
        economy_delta = 0.0
        if code in overlords:
            income = subject_income(state, code)
            economy_delta += min(1.0, 0.25 * _as_float(income.get("economy"), 0.0))
        war_bucket = war_admin.get(code) or {}
        economy_delta += _as_float(war_bucket.get("economy"), 0.0) if isinstance(war_bucket, Mapping) else 0.0
        military_delta = 0.05 if code in loyal_overlords else 0.0
        if isinstance(metrics, MutableMapping):
            metrics["economy"] = round(
                _clamp(_as_float(metrics.get("economy"), 50.0) + economy_delta, 0.0, 100.0), 2
            )
            if military_delta:
                metrics["military"] = round(
                    _clamp(_as_float(metrics.get("military"), 50.0) + military_delta, 0.0, 100.0), 2
                )
        applied[code] = {
            "economy": round(float(economy_delta), 3),
            "military": round(float(military_delta), 3),
        }
    return applied


def subject_military_contribution(state: Any, overlord: str) -> float:
    """忠诚 >75 的附庸按 `standing_army` 计入；朝贡国不计；殖民地只提供补给。"""

    total = 0.0
    subjects = _field(state, "subjects", None)
    if not isinstance(subjects, Mapping):
        return 0.0
    countries = _as_mapping(_field(state, "countries", {}))
    for code, subject in subjects.items():
        if not isinstance(subject, Mapping):
            continue
        if str(subject.get("overlord") or "") != str(overlord).strip().upper():
            continue
        if str(subject.get("type") or "vassal") != "vassal":
            continue
        loyalty = _as_float(subject.get("loyalty"), 50.0)
        if loyalty < LOYALTY_OBEDIENT:
            continue
        army = _as_float(
            _as_mapping(countries.get(code, {})).get("standing_army"),
            _as_float(subject.get("garrison"), 0.0),
        )
        total += army * (loyalty / 100.0)
    return round(total, 4)


def colony_provinces(state: Any) -> dict[str, list[str]]:
    colonies = _field(state, "colonies", None)
    if not isinstance(colonies, Mapping):
        return {}
    return {
        str(colony_id): [str(pid) for pid in _as_list(colony.get("provinces"))]
        for colony_id, colony in colonies.items()
        if isinstance(colony, Mapping)
    }


def is_colonial_province(state: Any, province_id: str) -> bool:
    province = _provinces(state).get(str(province_id))
    if isinstance(province, Mapping) and province.get("is_colonial"):
        return True
    return any(str(province_id) in ids for ids in colony_provinces(state).values())


def colonial_owner_of(state: Any, province_id: str) -> str | None:
    for colony_id, colony in (_field(state, "colonies", None) or {}).items():
        if not isinstance(colony, Mapping):
            continue
        if str(province_id) in {str(pid) for pid in _as_list(colony.get("provinces"))}:
            return str(colony.get("owner") or "") or None
    province = _provinces(state).get(str(province_id))
    if isinstance(province, Mapping) and province.get("colonial_owner"):
        return str(province["colonial_owner"])
    return None


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #


def serialize_subjects(state: Any) -> list[dict[str, Any]]:
    subjects = _field(state, "subjects", None)
    if not isinstance(subjects, Mapping):
        return []
    return [
        {**dict(subject), "code": str(code)}
        for code, subject in subjects.items()
        if isinstance(subject, Mapping)
    ]


def serialize_colonies(state: Any) -> list[dict[str, Any]]:
    colonies = _field(state, "colonies", None)
    if not isinstance(colonies, Mapping):
        return []
    rows: list[dict[str, Any]] = []
    for colony_id, colony in colonies.items():
        if not isinstance(colony, Mapping):
            continue
        row = dict(colony)
        row.setdefault("active", True)
        row["colony_id"] = str(colony_id)
        rows.append(row)
    return rows


__all__ = [
    "COLONY_ACTIONS",
    "COLONY_ACTION_IDS",
    "COLONY_INDEPENDENCE_REBEL",
    "INTEGRATION_LOYALTY_MIN",
    "INTEGRATION_RELATION_MIN",
    "INTEGRATION_TURNS",
    "LOYALTY_MAX",
    "LOYALTY_MIN",
    "LOYALTY_OBEDIENT",
    "LOYALTY_REBEL",
    "SUBJECT_ACTIONS",
    "SUBJECT_ACTION_IDS",
    "SUBJECT_TYPES",
    "TRIBUTE_DELTA_MAX",
    "TRIBUTE_DELTA_MIN",
    "act_colony",
    "act_subject",
    "apply_colonial_dividends",
    "colonial_owner_of",
    "colony_action_availability",
    "colony_provinces",
    "gate_error_code",
    "init_subjects",
    "is_colonial_province",
    "load_era_subjects",
    "match_provinces",
    "prune_colony_membership",
    "serialize_colonies",
    "serialize_subjects",
    "step_subjects",
    "subject_action_availability",
    "subject_income",
    "subject_military_contribution",
    "war_administration_income",
]
