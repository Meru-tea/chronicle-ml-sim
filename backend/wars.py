"""泛化多方战争记录（契约 §5.1 / §5.2）：玩家战争与 AI 战争共用同一份状态。

本模块把原先「玩家 ↔ 单个敌国」的 ``state.active_wars`` 泛化成
``state.wars: dict[str, War]``：任意数量攻方 / 守方、每方独立的
战分 / 前线 / 士气 / 补给 / 厌战 / 胜率，以及省份级占领表
``provinces_occupied``。旧的 ``active_wars`` 由 :func:`active_wars_compat`
投影出**字段名完全一致**的视图，因此旧前端与旧测试无需改动。

设计约束（与 ``backend/event_engine.py`` 相同的纯域逻辑风格）：

* 只依赖标准库与 ``backend.paths``；**不 import** ``backend.engine`` /
  ``backend.schemas``，避免与 5600 行单体产生循环依赖；
* ``state`` 全按鸭子类型读取（同时支持 ``Mapping`` 与属性对象，
  字段缺失一律走默认值），因此可直接用 ``SimpleNamespace`` / ``dict`` 驱动单测；
* 不改写任何指标数值（经济 / 外交 / 社会扣减仍由引擎负责），只推进战争记录、
  省份控制权与停战期。

对外公开 API 见 ``__all__``。
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from backend.state_utils import clamp

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

WAR_STATUS_ACTIVE = "active"
WAR_STATUS_ENDED = "ended"

SIDE_ATTACKERS = "attackers"
SIDE_DEFENDERS = "defenders"
SIDES: tuple[str, str] = (SIDE_ATTACKERS, SIDE_DEFENDERS)

#: 每时代同时存在的 AI 战争上限（§3.4）。
AI_WAR_LIMIT = 2
#: 每回合最多新增的 AI 宣战数（§3.4）。
AI_DECLARATION_LIMIT_PER_TURN = 1

#: 外交点代价（§3.3）。
JOIN_WAR_COST = 2
MEDIATE_COST = 2
MEDIATE_REPUTATION_COST = 2.0
MEDIATE_TRUCE_TURNS = 4
MEDIATE_RELATION_BONUS = 10.0
#: 加入战争的关系门槛（§5.2）：relation >= 40 或已有 alliance 条约。
JOIN_WAR_RELATION_GATE = 40.0

#: 玩家战争占领阈值（迁移自 ``engine._sync_war_occupation``）。
OCCUPY_WARSCORE = 25.0
OCCUPY_FRONTLINE = 20.0
FULL_OCCUPY_WARSCORE = 50.0
FULL_OCCUPY_FRONTLINE = 40.0
FULL_OCCUPY_ENEMY_SUPPLY = 55.0
COLLAPSE_WARSCORE = -55.0
COLLAPSE_FRONTLINE = -45.0

#: AI 战争按战分推进的简单占领阈值。
AI_OCCUPY_WARSCORE = 30.0
AI_OCCUPY_FULL_WARSCORE = 55.0

#: AI 自动和谈阈值。
AI_SETTLE_WARSCORE = 35.0
AI_WHITE_PEACE_WARSCORE = 5.0
AI_WHITE_PEACE_MIN_TURNS = 3
#: 僵持白和：前线长期贴 0 时，战分被补给/士气边拉偏也不会无限拖下去。
AI_WHITE_PEACE_STALEMATE_TURNS = 5
AI_WHITE_PEACE_STALEMATE_FRONTLINE = 5.0
AI_WHITE_PEACE_STALEMATE_WARSCORE = 10.0
AI_CEDE_COUNT = 2

WAR_EXHAUSTION_START = 5.0
#: 战分与前线偏离超过此值时，以后者为准重锚前线（沿用旧 `_resolve_active_wars`）。
FRONTLINE_REANCHOR_GAP = 25.0
SUPPLY_START = 82.0
SUPPLY_START_SUPERPOWER = 90.0
MORALE_START = 76.0
MORALE_START_WEAK = 66.0
SUPERPOWER_CINC = 0.14
#: 敌国自动总动员的最低国力份额（沿用旧 `_resolve_active_wars` 的 `cinc >= 0.07`）。
DEFENDER_MOBILIZATION_CINC = 0.07

#: 敌方 AI 战术（沿用引擎既有枚举）。
DEFENDER_STANCES: tuple[str, ...] = (
    "counter_offensive",
    "fortify",
    "encircle",
    "attrition_raid",
)

STANCE_CN: dict[str, str] = {
    "offensive": "正面强攻",
    "flank": "侧翼穿插",
    "defensive": "纵深固守",
    "blockade": "破交封锁",
    "balanced": "均衡布阵",
    "counter_offensive": "反攻突击",
    "fortify": "坚壁清野",
    "encircle": "钳形包抄",
    "attrition_raid": "破交袭扰",
}

STANCE_SWING_MULT: dict[str, float] = {
    "offensive": 1.15,
    "flank": 1.10,
    "defensive": 0.55,
    "blockade": 0.85,
    "balanced": 1.0,
}

STANCE_EXHAUSTION_ADD: dict[str, float] = {
    "offensive": 7.5,
    "flank": 6.0,
    "defensive": 2.0,
    "blockade": 4.5,
    "balanced": 5.0,
}

#: 战术克制矩阵（-9..+9 前线加成）。
COUNTER_TABLE: dict[tuple[str, str], tuple[float, str]] = {
    ("defensive", "counter_offensive"): (+9.0, "我方「纵深固守」成功克制敌军「反攻突击」"),
    ("flank", "fortify"): (+8.0, "我方「侧翼穿插」绕过敌军「坚壁清野」防线"),
    ("offensive", "attrition_raid"): (+8.0, "我方「正面强攻」击溃敌军「破交袭扰」"),
    ("blockade", "counter_offensive"): (+6.0, "我方「破交封锁」切断敌军「反攻突击」补给"),
    ("flank", "encircle"): (-9.0, "我方「侧翼穿插」落入敌军「钳形包抄」陷阱"),
    ("offensive", "fortify"): (-8.0, "我方「正面强攻」撞上敌军「坚壁清野」铁壁"),
    ("blockade", "encircle"): (-5.0, "敌军「钳形包抄」压制我方外线封锁"),
    ("defensive", "attrition_raid"): (-4.0, "敌军「破交袭扰」持续消耗我方固守阵地"),
}

#: 非领土政体：不可被宣战 / 不可加入战争。
NON_TERRITORIAL_KINDS: frozenset[str] = frozenset({"organization", "aggregate"})

#: 拒绝原因码（``WarRejected.reason``）。
REJECT_EMPTY_SIDE = "empty_side"
REJECT_OVERLAP = "overlapping_sides"
REJECT_NON_TERRITORIAL = "non_territorial"
REJECT_TRUCE = "truce"
REJECT_DUPLICATE = "duplicate_war"
REJECT_AI_LIMIT = "ai_war_limit"
REJECT_AI_DECLARATION_LIMIT = "ai_declaration_limit"

__all__ = [
    "AI_CEDE_COUNT",
    "AI_DECLARATION_LIMIT_PER_TURN",
    "AI_OCCUPY_FULL_WARSCORE",
    "AI_OCCUPY_WARSCORE",
    "AI_SETTLE_WARSCORE",
    "AI_WAR_LIMIT",
    "AI_WHITE_PEACE_MIN_TURNS",
    "AI_WHITE_PEACE_STALEMATE_FRONTLINE",
    "AI_WHITE_PEACE_STALEMATE_TURNS",
    "AI_WHITE_PEACE_STALEMATE_WARSCORE",
    "AI_WHITE_PEACE_WARSCORE",
    "COUNTER_TABLE",
    "DEFENDER_STANCES",
    "JOIN_WAR_COST",
    "JOIN_WAR_RELATION_GATE",
    "MEDIATE_COST",
    "MEDIATE_RELATION_BONUS",
    "MEDIATE_REPUTATION_COST",
    "MEDIATE_TRUCE_TURNS",
    "NON_TERRITORIAL_KINDS",
    "OCCUPY_FRONTLINE",
    "OCCUPY_WARSCORE",
    "SIDES",
    "SIDE_ATTACKERS",
    "SIDE_DEFENDERS",
    "STANCE_CN",
    "WAR_STATUS_ACTIVE",
    "WAR_STATUS_ENDED",
    "WarRejected",
    "active_player_wars",
    "active_wars_compat",
    "ai_declare_war_candidates",
    "end_war",
    "get_war",
    "join_war",
    "lanchester_prior",
    "mediate",
    "new_war_record",
    "other_side",
    "peace_options",
    "recalc_warscore",
    "run_ai_wars",
    "serialize_wars",
    "side_codes",
    "standalone_war",
    "start_war",
    "step_wars",
    "sync_player_active_wars",
    "war_side_of",
    "warscore_for_side",
]


class WarRejected(ValueError):
    """宣战 / 加入战争被规则拒绝。``reason`` 为机器可读原因码。"""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = str(reason)
        self.detail = str(detail)
        super().__init__(f"{self.reason}: {self.detail}" if self.detail else self.reason)


# --------------------------------------------------------------------------- #
# 鸭子类型工具（与 backend/event_engine.py 同风格）
# --------------------------------------------------------------------------- #


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """读取字段：同时支持 ``Mapping`` 与属性对象（``None`` 视为缺失）。"""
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


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# 限幅统一走 `backend.state_utils.clamp`（含 NaN / ±Inf 防护）；
# 保留模块内 `_clamp` 别名，既有内部与测试调用零改动。
_clamp = clamp


def _hash_unit(*parts: Any) -> float:
    """SHA-256 确定性哈希 → ``[0, 1)``（防 S/L）。"""
    payload = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


def _ensure_map(obj: Any, key: str) -> dict[str, Any]:
    """确保 ``obj[key]`` 是可变 dict 并返回它（缺失时写入空 dict）。"""
    current = _field(obj, key, None)
    if isinstance(current, dict):
        return current
    if isinstance(current, MutableMapping):
        return current  # type: ignore[return-value]
    fresh: dict[str, Any] = {}
    _set_field(obj, key, fresh)
    return fresh


def _ensure_list(obj: Any, key: str) -> list[Any]:
    current = _field(obj, key, None)
    if isinstance(current, list):
        return current
    fresh: list[Any] = []
    _set_field(obj, key, fresh)
    return fresh


def _normalize_codes(value: Any) -> list[str]:
    codes: list[str] = []
    for item in _as_list(value):
        code = str(item or "").strip()
        if code and code not in codes:
            codes.append(code)
    return codes


# --------------------------------------------------------------------------- #
# state 读取器
# --------------------------------------------------------------------------- #


def _current_turn(state: Any) -> int:
    return _as_int(_field(state, "current_turn", 0), 0)


def _current_year(state: Any) -> int:
    return _as_int(_field(state, "year", 0), 0)


def _player_code(state: Any) -> str:
    config = _as_mapping(_field(state, "config", {}))
    return str(config.get("player_country") or "PLAYER")


def _player_name(state: Any) -> str:
    config = _as_mapping(_field(state, "config", {}))
    return str(config.get("player_country_name") or _player_code(state))


def _polity(state: Any, code: str) -> dict[str, Any]:
    """合并视图：``polities`` 优先，其次 ``countries`` / ``map_states`` / ``neighbors``。"""
    merged: dict[str, Any] = {}
    for container in ("minor_states", "map_states", "countries", "polities"):
        table = _field(state, container, None)
        if not isinstance(table, Mapping):
            continue
        entry = table.get(code)
        if isinstance(entry, Mapping):
            merged.update(dict(entry))
    for neighbor in _as_list(_field(state, "neighbors", [])):
        if isinstance(neighbor, Mapping) and str(neighbor.get("code")) == code:
            for key, value in neighbor.items():
                merged.setdefault(key, value)
            break
    if code == _player_code(state) and "cinc" not in merged:
        config = _as_mapping(_field(state, "config", {}))
        if "player_cinc" in config:
            merged["cinc"] = config["player_cinc"]
    return merged


def _polity_kind(state: Any, code: str) -> str:
    entry = _polity(state, code)
    kind = str(entry.get("kind") or "").strip().lower()
    tier = str(entry.get("tier") or "").strip().lower()
    if kind:
        return kind
    if tier in NON_TERRITORIAL_KINDS:
        return tier
    return "state"


def _display_name(state: Any, code: str) -> str:
    entry = _polity(state, code)
    return str(entry.get("display_name") or entry.get("name") or code)


def _cinc(state: Any, code: str) -> float:
    entry = _polity(state, code)
    return max(0.005, _as_float(entry.get("cinc"), 0.05))


def _is_superpower_code(state: Any, code: str) -> bool:
    entry = _polity(state, code)
    if str(entry.get("strategic_depth") or "") == "superpower":
        return True
    return _cinc(state, code) >= SUPERPOWER_CINC


def _relation(state: Any, a: str, b: str) -> float:
    if a == b:
        return 100.0
    matrix = _field(state, "relations", None)
    if isinstance(matrix, Mapping):
        row = matrix.get(a)
        if isinstance(row, Mapping) and b in row:
            return _as_float(row.get(b), 0.0)
        reverse = matrix.get(b)
        if isinstance(reverse, Mapping) and a in reverse:
            return _as_float(reverse.get(a), 0.0)
    entry = _polity(state, a)
    if b == _player_code(state):
        return _as_float(entry.get("relation_to_player"), 0.0)
    neighbor = _polity(state, b)
    return _as_float(neighbor.get("relation_to_player"), 0.0)


def _set_relation(state: Any, a: str, b: str, value: float) -> None:
    if a == b:
        return
    matrix = _ensure_map(state, "relations")
    matrix.setdefault(a, {})[b] = round(float(value), 2)
    matrix.setdefault(b, {})[a] = round(float(value), 2)
    if b == _player_code(state):
        for item in _as_list(_field(state, "neighbors", [])):
            if isinstance(item, MutableMapping) and str(item.get("code")) == a:
                item["relation"] = round(float(value), 2)


def _truce_until(state: Any, code: str) -> int:
    return _as_int(_polity(state, code).get("truce_until_turn"), 0)


def _each_polity_entry(state: Any, code: str) -> list[MutableMapping[str, Any]]:
    """返回所有持有该政体的可变容器条目（用于批量写状态）。"""
    entries: list[MutableMapping[str, Any]] = []
    for container in ("polities", "countries", "map_states", "minor_states"):
        table = _field(state, container, None)
        if not isinstance(table, Mapping):
            continue
        entry = table.get(code)
        if isinstance(entry, MutableMapping):
            entries.append(entry)
    for neighbor in _as_list(_field(state, "neighbors", [])):
        if isinstance(neighbor, MutableMapping) and str(neighbor.get("code")) == code:
            entries.append(neighbor)
    return entries


def _set_truce(state: Any, code: str, until_turn: int) -> None:
    for entry in _each_polity_entry(state, code):
        entry["truce_until_turn"] = int(until_turn)
        entry["status"] = "truce"
        if "status_to_player" in entry or code != _player_code(state):
            entry["status_to_player"] = "truce"


def _set_status(state: Any, code: str, status: str) -> None:
    for entry in _each_polity_entry(state, code):
        entry["status"] = status
        entry["status_to_player"] = status


def _has_alliance(state: Any, a: str, b: str) -> bool:
    for treaty in _as_list(_field(state, "treaties", [])):
        if not isinstance(treaty, Mapping):
            continue
        kind = str(treaty.get("type") or treaty.get("action") or "").lower()
        parties = {str(item).upper() for item in _as_list(treaty.get("parties"))}
        if kind == "alliance" and {a.upper(), b.upper()}.issubset(parties):
            return True
    for code in (a, b):
        if str(_polity(state, code).get("status") or "") == "allied":
            if code == _player_code(state) or a == _player_code(state) or b == _player_code(state):
                return True
    return False


def _provinces(state: Any) -> dict[str, Any]:
    provinces = _field(state, "provinces", None)
    return provinces if isinstance(provinces, dict) else {}


def _province_owner(state: Any, province_id: str) -> str:
    province = _provinces(state).get(province_id)
    if isinstance(province, Mapping):
        return str(province.get("owner_id") or "")
    return ""


def _sync_province_aggregates(state: Any) -> None:
    """省份易主后重算国家级聚合（懒导入，避免与 engine 产生循环）。"""
    countries = _field(state, "countries", None)
    provinces = _field(state, "provinces", None)
    if not isinstance(countries, dict) or not provinces:
        return
    try:
        from backend.province_actions import sync_country_province_aggregates
    except Exception:  # pragma: no cover - 依赖缺失时静默降级
        logger.warning("省份聚合同步不可用，跳过本次回写", exc_info=True)
        return
    sync_country_province_aggregates(countries, provinces)


def _dispatch(
    state: Any,
    dispatches: list[dict[str, Any]] | None,
    *,
    actor_code: str,
    actor_name: str,
    kind: str,
    title: str,
    detail: str,
    model_driver: str = "War Engine",
) -> dict[str, Any] | None:
    """写入世界快讯；``dispatches`` 为 None 时落到 ``state.world_dispatches``。"""
    target = dispatches
    if target is None:
        target = _ensure_list(state, "world_dispatches")
    seq = _as_int(_field(state, "dispatch_seq", 0), 0) + 1
    _set_field(state, "dispatch_seq", seq)
    item = {
        "id": f"disp_{_current_turn(state)}_{seq}",
        "turn": _current_turn(state),
        "year": _current_year(state),
        "actor_code": str(actor_code),
        "actor_name": str(actor_name),
        "kind": str(kind),
        "title": str(title),
        "detail": str(detail),
        "model_driver": str(model_driver),
    }
    target.append(item)
    return item


# --------------------------------------------------------------------------- #
# 战分公式（迁移自 ``engine._recalc_warscore`` 并按方泛化）
# --------------------------------------------------------------------------- #


def lanchester_prior(attacker_strength: float, defender_strength: float) -> float:
    """兰彻斯特先验胜率（与 ``inference.predict_war_outcome`` 同式）。"""
    att = max(1e-6, float(attacker_strength))
    dfn = max(1e-6, float(defender_strength))
    diff = att - dfn
    ratio = att / (att + dfn)
    z = 5.6 * (ratio - 0.5) + 4.5 * diff
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def warscore_for_side(frontline: float, enemy_supply: float, morale: float) -> float:
    """单方战分：``clamp(frontline + supply_edge + morale_edge, -100, 100)``。

    * ``supply_edge = (70 - enemy_supply) * (0.24 if frontline >= -10 else 0.08)``
    * ``morale_edge = (morale - 65) * 0.12``

    与旧 ``_recalc_warscore`` 完全同式；旧实现固定「玩家视角」，此处改为
    「本方视角」——传入对方的补给补给值即得本方战分。
    """
    fl = _as_float(frontline, 0.0)
    e_sup = _as_float(enemy_supply, 80.0)
    mor = _as_float(morale, 78.0)
    supply_edge = (70.0 - e_sup) * (0.24 if fl >= -10.0 else 0.08)
    morale_edge = (mor - 65.0) * 0.12
    return round(_clamp(fl + supply_edge + morale_edge, -100.0, 100.0), 1)


def _mean(values: Iterable[float], default: float) -> float:
    items = [float(v) for v in values]
    return sum(items) / len(items) if items else float(default)


def side_codes(war: Mapping[str, Any], side: str) -> list[str]:
    return [str(code) for code in _as_list(war.get(side))]


def other_side(side: str) -> str:
    return SIDE_DEFENDERS if side == SIDE_ATTACKERS else SIDE_ATTACKERS


def side_mean(war: Mapping[str, Any], field: str, side: str, default: float = 0.0) -> float:
    """``war[field]``（按政体码的映射）在该侧的平均值。"""
    table = _as_mapping(war.get(field))
    codes = side_codes(war, side)
    return _mean((_as_float(table.get(code), default) for code in codes), default)


def side_first_text(war: Mapping[str, Any], field: str, side: str, default: str) -> str:
    table = _as_mapping(war.get(field))
    for code in side_codes(war, side):
        value = table.get(code)
        if value:
            return str(value)
    return default


def _set_side(war: dict[str, Any], field: str, side: str, value: Any) -> None:
    table = war.get(field)
    if not isinstance(table, dict):
        table = {}
        war[field] = table
    for code in side_codes(war, side):
        table[code] = value


def war_side_of(war: Mapping[str, Any], code: str) -> str | None:
    """返回该政体在战争中的阵营（``attackers`` / ``defenders`` / ``None``）。"""
    if code in side_codes(war, SIDE_ATTACKERS):
        return SIDE_ATTACKERS
    if code in side_codes(war, SIDE_DEFENDERS):
        return SIDE_DEFENDERS
    return None


#: 攻占敌方首都的战分加成（占领首都省一方 warscore +12，钳制在 ±100 内）。
CAPITAL_OCCUPATION_BONUS = 12.0


def capital_map(state: Any) -> dict[str, str]:
    """{政体码: 首都 province_id}：优先注册表 ``capital_province``，回退省份 ``is_capital`` 标记。"""

    out: dict[str, str] = {}
    polities = _as_mapping(_field(state, "polities", {}))
    for code, polity in polities.items():
        pid = str(_field(polity, "capital_province", "") or "")
        if pid:
            out[str(code).upper()] = pid
    if not out:
        for pid, province in _provinces(state).items():
            if isinstance(province, Mapping) and province.get("is_capital"):
                out[str(province.get("owner_id") or "").upper()] = str(pid)
    return out


def recalc_warscore(war: dict[str, Any], capitals: Mapping[str, str] | None = None) -> None:
    """按方重算 ``warscore`` / ``frontline`` 镜像值（就地修改）。

    攻占敌方首都省（``provinces_occupied`` 中敌方首都由本方占领）时，
    本方战分额外 ``+CAPITAL_OCCUPATION_BONUS``。
    """
    fl_att = side_mean(war, "frontline", SIDE_ATTACKERS, 0.0)
    att_supply = side_mean(war, "supply", SIDE_ATTACKERS, SUPPLY_START)
    def_supply = side_mean(war, "supply", SIDE_DEFENDERS, SUPPLY_START)
    att_morale = side_mean(war, "morale", SIDE_ATTACKERS, MORALE_START)
    def_morale = side_mean(war, "morale", SIDE_DEFENDERS, MORALE_START)

    att_ws = warscore_for_side(fl_att, def_supply, att_morale)
    def_ws = warscore_for_side(-fl_att, att_supply, def_morale)
    if capitals:
        occupied = _as_mapping(war.get("provinces_occupied"))

        def _captured(own_side: str, enemy_side: str) -> bool:
            own = {str(c).upper() for c in side_codes(war, own_side)}
            for code in side_codes(war, enemy_side):
                pid = str(capitals.get(str(code).upper(), "") or "")
                if pid and str(occupied.get(pid) or "").upper() in own:
                    return True
            return False

        if _captured(SIDE_ATTACKERS, SIDE_DEFENDERS):
            att_ws = round(_clamp(att_ws + CAPITAL_OCCUPATION_BONUS, -100.0, 100.0), 1)
        if _captured(SIDE_DEFENDERS, SIDE_ATTACKERS):
            def_ws = round(_clamp(def_ws + CAPITAL_OCCUPATION_BONUS, -100.0, 100.0), 1)

    _set_side(war, "frontline", SIDE_ATTACKERS, round(fl_att, 1))
    _set_side(war, "frontline", SIDE_DEFENDERS, round(-fl_att, 1))
    _set_side(war, "warscore", SIDE_ATTACKERS, att_ws)
    _set_side(war, "warscore", SIDE_DEFENDERS, def_ws)


# --------------------------------------------------------------------------- #
# 战争记录构造
# --------------------------------------------------------------------------- #


def _contested_provinces(
    state: Any, attackers: list[str], defenders: list[str], *, limit: int = 3
) -> list[str]:
    """争议省 = 守方所有且与攻方领土相邻的省份（无邻接数据时按序回退）。"""
    provinces = _provinces(state)
    if provinces:
        attacker_owned = {
            pid
            for pid, entry in provinces.items()
            if isinstance(entry, Mapping) and str(entry.get("owner_id") or "") in attackers
        }
        border: list[str] = []
        inland: list[str] = []
        for pid, entry in provinces.items():
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("owner_id") or "") not in defenders:
                continue
            adjacency = {str(item) for item in _as_list(entry.get("adjacency"))}
            if adjacency & attacker_owned:
                border.append(str(pid))
            else:
                inland.append(str(pid))
        # 守方首都优先列为争议省：攻占首都可触发战分加成（见 recalc_warscore）。
        capitals = capital_map(state)
        capital_picks = [
            str(capitals[str(code).upper()])
            for code in defenders
            if str(capitals.get(str(code).upper(), "") or "") in provinces
            and str(provinces[str(capitals[str(code).upper()])].get("owner_id") or "") in defenders
        ]
        picks = (capital_picks + [pid for pid in border + inland if pid not in capital_picks])[:limit]
        if picks:
            return picks
    # 回退：扩张配置里的争议领土（旧 ``_select_contested_territories``）
    config = _as_mapping(_field(state, "config", {}))
    expand_map = _as_mapping(config.get("expandable_territories"))
    candidates: list[str] = []
    for code in defenders:
        for territory in _as_list(expand_map.get(code)):
            key = str(territory)
            if key not in candidates:
                candidates.append(key)
    for code in attackers:
        for territory in _as_list(expand_map.get(code)):
            key = str(territory)
            if key not in candidates:
                candidates.append(key)
    return candidates[:limit]


def _legacy_contested_territories(state: Any, defenders: list[str]) -> list[str]:
    """旧 ``contested_territories`` 语义（领土码）——仅供兼容投影使用。"""
    config = _as_mapping(_field(state, "config", {}))
    expand_map = _as_mapping(config.get("expandable_territories"))
    out: list[str] = []
    overrides = _as_mapping(_field(state, "territory_overrides", {}))
    for code, override in overrides.items():
        if not isinstance(override, Mapping):
            continue
        if str(override.get("status") or "").strip().lower() != "annexed":
            continue
        if str(override.get("owner") or "") in defenders:
            out.append(str(code))
    for code in defenders:
        for territory in _as_list(expand_map.get(code)):
            key = str(territory)
            if key not in out:
                out.append(key)
    return out[:2]


def _stored_win_rate(state: Any, code: str) -> float | None:
    entry = _polity(state, code)
    for key in ("svm_win_rate", "win_rate"):
        if key in entry:
            value = entry.get(key)
            if isinstance(value, (int, float)):
                return _clamp(float(value), 0.0, 1.0)
    return None


def _prediction_rate(prediction: Any) -> float | None:
    if not isinstance(prediction, Mapping):
        return None
    for key in ("war_win_rate", "attacker_win_rate", "p_win"):
        value = prediction.get(key)
        if isinstance(value, (int, float)):
            return _clamp(float(value), 0.0, 1.0)
    return None


def attacker_win_rate(
    state: Any, war: Mapping[str, Any], prediction: Any = None
) -> tuple[float, str]:
    """攻方胜率与其来源标签（``svm`` / ``lanchester_prior``）。"""
    attackers = side_codes(war, SIDE_ATTACKERS)
    defenders = side_codes(war, SIDE_DEFENDERS)

    rate = _prediction_rate(prediction)
    if rate is not None:
        return rate, "svm"
    last = _field(state, "last_prediction", None)
    rate = _prediction_rate(last)
    if rate is not None:
        return rate, "svm"
    stored = _as_mapping(war.get("svm_win_rate"))
    if stored:
        vals = [_as_float(stored.get(code), -1.0) for code in attackers]
        vals = [v for v in vals if 0.0 <= v <= 1.0]
        if vals:
            method = str(_as_mapping(war.get("svm_method")).get("attackers") or "svm")
            return _mean(vals, 0.5), method
    player = _player_code(state)
    if attackers and attackers[0] == player:
        for code in attackers:
            value = _stored_win_rate(state, code)
            if value is not None:
                return value, "svm"
    att_strength = sum(_cinc(state, code) for code in attackers) or 0.05
    def_strength = sum(_cinc(state, code) for code in defenders) or 0.05
    return lanchester_prior(att_strength, def_strength), "lanchester_prior"


def new_war_record(
    state: Any,
    attackers: Any,
    defenders: Any,
    initiated_by: str = "player",
    name: str | None = None,
    war_id: str | None = None,
) -> dict[str, Any]:
    """构造一条 §5.1 契约的战争记录（不做规则校验，见 :func:`start_war`）。"""
    att = _normalize_codes(attackers)
    dfn = _normalize_codes(defenders)
    start_turn = _current_turn(state)
    wid = war_id or f"war_{start_turn}_{len(_as_mapping(_field(state, 'wars', {}))) + 1}"
    att_super = any(_is_superpower_code(state, code) for code in att)
    def_super = any(_is_superpower_code(state, code) for code in dfn)
    contested = _contested_provinces(state, att, dfn)
    war: dict[str, Any] = {
        "war_id": str(wid),
        "name": name
        or f"{_display_name(state, att[0]) if att else '?'}—{_display_name(state, dfn[0]) if dfn else '?'}战争",
        "initiated_by": str(initiated_by),
        "attackers": att,
        "defenders": dfn,
        "start_turn": start_turn,
        "start_year": _current_year(state),
        "turn_count": 0,
        "warscore": {},
        "frontline": {},
        "provinces_occupied": {},
        "stance": {},
        "mobilized": {},
        "war_exhaustion": {},
        "morale": {},
        "supply": {},
        "svm_win_rate": {},
        "svm_method": {},
        "contested_provinces": contested,
        "contested_territories": _legacy_contested_territories(state, dfn) or list(contested),
        "peace_proposals": [],
        "province_transfers": [],
        "last_battle_report": "",
        "status": WAR_STATUS_ACTIVE,
    }
    win_rate, method = attacker_win_rate(state, war)
    initial_fl = round(_clamp((win_rate - 0.5) * 24.0, -24.0, 18.0), 1)
    for code in att:
        war["stance"][code] = "balanced"
        war["mobilized"][code] = False
        war["war_exhaustion"][code] = WAR_EXHAUSTION_START
        war["morale"][code] = MORALE_START if win_rate >= 0.4 else MORALE_START_WEAK
        war["supply"][code] = (
            SUPPLY_START_SUPERPOWER if _is_superpower_code(state, code) else SUPPLY_START
        )
        war["svm_win_rate"][code] = round(win_rate, 4)
        war["svm_method"][code] = method
        war["frontline"][code] = initial_fl
    for code in dfn:
        war["stance"][code] = "counter_offensive" if win_rate < 0.45 else "fortify"
        war["mobilized"][code] = False
        war["war_exhaustion"][code] = WAR_EXHAUSTION_START
        war["morale"][code] = MORALE_START if (1.0 - win_rate) >= 0.4 else MORALE_START_WEAK
        war["supply"][code] = (
            SUPPLY_START_SUPERPOWER if _is_superpower_code(state, code) else SUPPLY_START
        )
        war["svm_win_rate"][code] = round(1.0 - win_rate, 4)
        war["svm_method"][code] = method
        war["frontline"][code] = -initial_fl
    war["svm_method"]["attackers"] = method
    war["svm_method"]["defenders"] = method
    recalc_warscore(war, capital_map(state))
    war["last_battle_report"] = (
        f"战争爆发！{_display_name(state, att[0]) if att else '?'} 对阵 "
        f"{_display_name(state, dfn[0]) if dfn else '?'}"
        f"（首轮前线 {initial_fl:+.1f}%，胜率来源 {'RBF SVM' if method == 'svm' else 'Lanchester 先验'}）。"
    )
    return war


def standalone_war(
    attackers: Any,
    defenders: Any,
    *,
    war_id: str = "war_test",
    warscore: Mapping[str, float] | None = None,
    turn_count: int = 0,
    enemy_exhaustion: float = 0.0,
    enemy_morale: float = MORALE_START,
    status: str = WAR_STATUS_ACTIVE,
    initiated_by: str = "player",
    stance: str = "balanced",
) -> dict[str, Any]:
    """构造一条**不依赖 state** 的战争记录（供 ``backend.peace`` 与单测使用）。"""
    att = _normalize_codes(attackers)
    dfn = _normalize_codes(defenders)
    war: dict[str, Any] = {
        "war_id": str(war_id),
        "name": f"{att[0] if att else '?'}—{dfn[0] if dfn else '?'}战争",
        "initiated_by": str(initiated_by),
        "attackers": att,
        "defenders": dfn,
        "start_turn": 0,
        "start_year": 0,
        "turn_count": int(turn_count),
        "warscore": {},
        "frontline": {},
        "provinces_occupied": {},
        "stance": {},
        "mobilized": {},
        "war_exhaustion": {},
        "morale": {},
        "supply": {},
        "svm_win_rate": {},
        "svm_method": {},
        "contested_provinces": [],
        "contested_territories": [],
        "peace_proposals": [],
        "province_transfers": [],
        "last_battle_report": "",
        "status": str(status),
    }
    att_ws = _as_float((warscore or {}).get(att[0]) if att else 0.0, 0.0)
    for code in att:
        war["warscore"][code] = att_ws
        war["frontline"][code] = att_ws
        war["stance"][code] = str(stance)
        war["mobilized"][code] = False
        war["war_exhaustion"][code] = 0.0
        war["morale"][code] = MORALE_START
        war["supply"][code] = SUPPLY_START
        war["svm_win_rate"][code] = 0.5
    for code in dfn:
        war["warscore"][code] = -att_ws
        war["frontline"][code] = -att_ws
        war["stance"][code] = "fortify"
        war["mobilized"][code] = False
        war["war_exhaustion"][code] = float(enemy_exhaustion)
        war["morale"][code] = float(enemy_morale)
        war["supply"][code] = SUPPLY_START
        war["svm_win_rate"][code] = 1.0 - 0.5
    return war


# --------------------------------------------------------------------------- #
# 宣战
# --------------------------------------------------------------------------- #


def _wars(state: Any) -> dict[str, Any]:
    return _ensure_map(state, "wars")


def get_war(state: Any, war_id: str) -> dict[str, Any] | None:
    war = _wars(state).get(str(war_id))
    return war if isinstance(war, dict) else None


def _active_wars(state: Any) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(wid), war)
        for wid, war in _wars(state).items()
        if isinstance(war, dict) and str(war.get("status")) == WAR_STATUS_ACTIVE
    ]


def _ai_wars(state: Any) -> list[tuple[str, dict[str, Any]]]:
    """纯 AI 之间的活跃战争（**玩家参与的战争一律排除**）。

    §3.4 的「同时 ≤2 场 AI 战争 / 每回合 ≤1 场新 AI 宣战」约束的是 AI 之间的
    战争。旧实现只按 ``initiated_by != "player"`` 过滤，于是 AI 对**玩家**宣战
    的战争也被算进 AI 名额：

    - 并发上限被玩家战争占用 → 真正的 AI-vs-AI 宣战被 ``ai_war_limit`` 误杀；
    - ``run_ai_wars`` 的自动和谈循环会对玩家战争按 AI 阈值强制结算
      （实测：玩家被宣战后战分胶着满 3 回合即被自动「白色和平」并写 4 回合停战），
      玩家被剥夺和谈会议的控制权。

    玩家参与的战争只能由玩家（``sue_peace`` 会议 / ``mediate``）或
    ``step_wars`` 的溃败判定结束。
    """
    return [
        (wid, war)
        for wid, war in _active_wars(state)
        if str(war.get("initiated_by")) != "player" and not _touches_player(state, war)
    ]


def player_war_side(war: Mapping[str, Any], player: str) -> str | None:
    return war_side_of(war, player)


def _touches_player(state: Any, war: Mapping[str, Any]) -> bool:
    return war_side_of(war, _player_code(state)) is not None


def active_player_wars(state: Any) -> list[dict[str, Any]]:
    """玩家参与且仍活跃的战争记录列表。"""
    return [war for _, war in _active_wars(state) if _touches_player(state, war)]


def start_war(
    state: Any,
    attackers: Any,
    defenders: Any,
    initiated_by: str = "player",
    name: str | None = None,
    *,
    dispatches: list[dict[str, Any]] | None = None,
) -> str:
    """登记一场泛化战争，返回 ``war_id``；任何规则拒绝都抛 :class:`WarRejected`。

    拒绝路径（**全部在修改 state 之前判定**，失败时 state 保持原状）：

    1. 任一方为空 / 双方重叠 → ``empty_side`` / ``overlapping_sides``；
    2. 任一参与者是 ``organization`` / ``aggregate`` 政体 → ``non_territorial``；
    3. 任一参与者仍在停战期（``truce_until_turn > current_turn``）→ ``truce``；
    4. 同一对攻守组合已在一场战争（同一战争或同一对对手）中 → ``duplicate_war``；
       不同对手可并开多线（旧系统本就支持 ``active_wars`` 多键）；
    5. AI 发起时：同时 ≤2 场 AI 战争、每回合 ≤1 场新 AI 宣战 →
       ``ai_war_limit`` / ``ai_declaration_limit``。
    """
    att = _normalize_codes(attackers)
    dfn = _normalize_codes(defenders)
    if not att or not dfn:
        raise WarRejected(REJECT_EMPTY_SIDE, "攻守双方都必须至少包含一个政体")
    if set(att) & set(dfn):
        raise WarRejected(REJECT_OVERLAP, "同一政体不能同时在攻守双方")

    for code in att + dfn:
        kind = _polity_kind(state, code)
        if kind in NON_TERRITORIAL_KINDS:
            raise WarRejected(
                REJECT_NON_TERRITORIAL, f"{_display_name(state, code)}（{kind}）不可被卷入战争"
            )

    turn = _current_turn(state)
    for code in att + dfn:
        if _truce_until(state, code) > turn:
            raise WarRejected(
                REJECT_TRUCE,
                f"{_display_name(state, code)} 停战期至第 {_truce_until(state, code)} 回合",
            )

    for _, war in _active_wars(state):
        existing_att = set(side_codes(war, SIDE_ATTACKERS))
        existing_def = set(side_codes(war, SIDE_DEFENDERS))
        proposed_att, proposed_def = set(att), set(dfn)
        if (proposed_att & existing_att and proposed_def & existing_def) or (
            proposed_att & existing_def and proposed_def & existing_att
        ):
            raise WarRejected(REJECT_DUPLICATE, f"同一方已在该战争（{war.get('war_id')}）中")

    if str(initiated_by) != "player":
        if len(_ai_wars(state)) >= AI_WAR_LIMIT:
            raise WarRejected(
                REJECT_AI_LIMIT, f"AI 战争已达上限 {AI_WAR_LIMIT} 场"
            )
        declared_this_turn = sum(
            1
            for _, war in _ai_wars(state)
            if _as_int(war.get("start_turn"), -1) == turn
        )
        if declared_this_turn >= AI_DECLARATION_LIMIT_PER_TURN:
            raise WarRejected(
                REJECT_AI_DECLARATION_LIMIT,
                f"本回合 AI 宣战已达上限 {AI_DECLARATION_LIMIT_PER_TURN} 场",
            )

    war = new_war_record(state, att, dfn, initiated_by=initiated_by, name=name)
    _wars(state)[war["war_id"]] = war
    for code in att + dfn:
        flags = _ensure_list(state, "flags")
        flag = f"war_{war['war_id']}"
        if flag not in flags:
            flags.append(flag)
        _set_status(state, code, "at_war")
    if str(initiated_by) != "player":
        _dispatch(
            state,
            dispatches,
            actor_code=att[0],
            actor_name=_display_name(state, att[0]),
            kind="war",
            title=f"{_display_name(state, att[0])}向{_display_name(state, dfn[0])}宣战",
            detail=(
                f"{_display_name(state, att[0])} 与 {_display_name(state, dfn[0])} 爆发战争"
                f"（首轮前线 {side_mean(war, 'frontline', SIDE_ATTACKERS, 0.0):+.1f}%）。"
            ),
            model_driver="Logistic" if war["svm_method"].get("attackers") == "svm" else "Lanchester",
        )
    return str(war["war_id"])


# --------------------------------------------------------------------------- #
# 每回合推进
# --------------------------------------------------------------------------- #


def _tactical_counter_bonus(att_stance: str, def_stance: str) -> tuple[float, str]:
    return COUNTER_TABLE.get((att_stance, def_stance), (0.0, "双方前线正面拉锯"))


def _pick_defender_stance(war: Mapping[str, Any], att_win: float) -> str:
    """敌方 AI 指挥官：按胜率 / 补给 / 前线挑选反制战术。"""
    def_win = 1.0 - att_win
    def_supply = side_mean(war, "supply", SIDE_DEFENDERS, SUPPLY_START)
    fl_def = side_mean(war, "frontline", SIDE_DEFENDERS, 0.0)
    turns = _as_int(war.get("turn_count"), 0)
    if def_win >= 0.58 and def_supply >= 45.0:
        return "counter_offensive" if turns % 2 == 1 else "encircle"
    if fl_def <= -22.0 or def_win < 0.44:
        return "fortify" if turns % 3 != 0 else "attrition_raid"
    if def_supply < 50.0:
        return "fortify"
    return DEFENDER_STANCES[turns % 3]


def _stance_supply_drain(
    stance: str, win: float, enemy_super: bool, enemy_stance: str
) -> float:
    """本方战术对**敌方**补给的削减量（负值代表额外补充）。"""
    if stance == "offensive":
        return 6.0 if win >= 0.48 else 2.0
    if stance == "flank":
        return 12.0 if win >= 0.46 else 2.0
    if stance == "defensive":
        return 6.0 if enemy_stance == "counter_offensive" else 2.0
    if stance == "blockade":
        return 10.0 if enemy_super else 15.0
    if stance == "counter_offensive":
        return 4.0
    if stance == "fortify":
        return -6.0
    if stance == "attrition_raid":
        return 8.0
    if stance == "encircle":
        return 5.0
    return 0.0


def _player_stance_override(state: Any, war: Mapping[str, Any], side: str) -> str | None:
    """玩家战术指令经由 ``state.active_wars`` 兼容投影下发（引擎侧写入）。

    兼容投影里 ``stance`` 是**玩家本方**的战术，因此只在玩家所在阵营生效。
    """
    player = _player_code(state)
    if war_side_of(war, player) != side:
        return None
    compat = _as_mapping(_field(state, "active_wars", {}))
    for enemy in side_codes(war, other_side(side)):
        entry = compat.get(enemy)
        if isinstance(entry, Mapping):
            stance = str(entry.get("stance") or "")
            if stance:
                return stance
    return None


def _player_flag(state: Any, war: Mapping[str, Any], side: str, flag: str) -> bool:
    player = _player_code(state)
    if war_side_of(war, player) != side:
        return bool(_as_mapping(war.get(flag)).get(side_codes(war, side)[0] if side_codes(war, side) else ""))
    compat = _as_mapping(_field(state, "active_wars", {}))
    for enemy in side_codes(war, other_side(side)):
        entry = compat.get(enemy)
        if isinstance(entry, Mapping) and flag in entry:
            return bool(entry.get(flag))
    return bool(side_mean(war, flag, side, 0.0) > 0.5)


def _sync_side_flags(war: dict[str, Any], side: str, *, stance: str, mobilized: bool) -> None:
    _set_side(war, "stance", side, stance)
    _set_side(war, "mobilized", side, mobilized)


def _province_pools(
    state: Any, war: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """返回 (守方省份池, 攻方省份池)——仅含争议省。"""
    provinces = _provinces(state)
    attackers = set(side_codes(war, SIDE_ATTACKERS))
    defenders = set(side_codes(war, SIDE_DEFENDERS))
    contested = [str(pid) for pid in _as_list(war.get("contested_provinces"))]
    enemy_pool: list[str] = []
    own_pool: list[str] = []
    for pid in contested:
        owner = _province_owner(state, pid)
        if owner in defenders:
            enemy_pool.append(pid)
        elif owner in attackers:
            own_pool.append(pid)
    if not provinces:
        # 无省份数据时仍保留占领字典语义（按争议省顺序占位）
        return contested, contested
    return enemy_pool, own_pool


def _occupation_targets(
    war: Mapping[str, Any], enemy_pool: list[str], own_pool: list[str]
) -> dict[str, str]:
    """按阈值算出本回合「应当被占领」的 ``{province_id: 占领方}``。"""
    attackers = side_codes(war, SIDE_ATTACKERS)
    defenders = side_codes(war, SIDE_DEFENDERS)
    att_ws = side_mean(war, "warscore", SIDE_ATTACKERS, 0.0)
    att_fl = side_mean(war, "frontline", SIDE_ATTACKERS, 0.0)
    def_supply = side_mean(war, "supply", SIDE_DEFENDERS, SUPPLY_START)
    player_war = str(war.get("initiated_by")) == "player"

    if player_war:
        att_target = 0
        if att_ws >= OCCUPY_WARSCORE and att_fl >= OCCUPY_FRONTLINE:
            if (
                att_ws >= FULL_OCCUPY_WARSCORE
                and att_fl >= FULL_OCCUPY_FRONTLINE
                and def_supply <= FULL_OCCUPY_ENEMY_SUPPLY
            ):
                att_target = len(enemy_pool)
            else:
                att_target = 1
        def_target = 0
        if att_ws <= -OCCUPY_WARSCORE and att_fl <= -OCCUPY_FRONTLINE:
            def_target = 2 if (att_ws <= COLLAPSE_WARSCORE and att_fl <= COLLAPSE_FRONTLINE) else 1
    else:
        att_target = 0
        if att_ws >= AI_OCCUPY_WARSCORE:
            att_target = 1 if att_ws < AI_OCCUPY_FULL_WARSCORE else min(2, len(enemy_pool))
        def_target = 0
        if att_ws <= -AI_OCCUPY_WARSCORE:
            def_target = 1 if att_ws > -AI_OCCUPY_FULL_WARSCORE else min(2, len(own_pool))

    desired: dict[str, str] = {}
    att_code = attackers[0] if attackers else ""
    def_code = defenders[0] if defenders else ""
    for pid in enemy_pool[:att_target]:
        desired[pid] = att_code
    for pid in own_pool[:def_target]:
        desired[pid] = def_code
    return desired


def _apply_occupation(state: Any, war: dict[str, Any]) -> tuple[list[str], list[str]]:
    """把阈值态势映射到 ``provinces_occupied`` 与真实省份控制权。"""
    enemy_pool, own_pool = _province_pools(state, war)
    desired = _occupation_targets(war, enemy_pool, own_pool)
    occupied = war.get("provinces_occupied")
    if not isinstance(occupied, dict):
        occupied = {}
        war["provinces_occupied"] = occupied
    provinces = _provinces(state)
    newly: list[str] = []
    released: list[str] = []
    changed = False

    for pid in list(occupied.keys()):
        if pid in desired:
            continue
        occupier = str(occupied.pop(pid))
        released.append(str(pid))
        province = provinces.get(pid)
        if isinstance(province, dict):
            owner_id = str(province.get("owner_id") or "")
            controller_id = str(province.get("controller_id") or owner_id)
            province.pop("war_occupation_war_id", None)
            if controller_id == occupier and occupier != owner_id:
                province["controller_id"] = owner_id
                province["occupation_progress"] = 0.0
                changed = True

    war_id = str(war.get("war_id"))
    for pid, occupier in desired.items():
        if pid in occupied:
            continue
        occupied[pid] = occupier
        newly.append(pid)
        province = provinces.get(pid)
        if isinstance(province, dict):
            controller_id = str(province.get("controller_id") or province.get("owner_id") or "")
            if controller_id != occupier:
                province["controller_id"] = occupier
                province["war_occupation_war_id"] = war_id
                province["occupation_progress"] = round(
                    max(_as_float(province.get("occupation_progress"), 0.0), 0.5), 3
                )
                changed = True
    if changed:
        _sync_province_aggregates(state)
    return newly, released


def _release_occupation(state: Any, war: dict[str, Any]) -> list[str]:
    """释放本战争的全部占领（白色和平 / 战争结束）。"""
    occupied = war.get("provinces_occupied")
    if not isinstance(occupied, dict):
        return []
    provinces = _provinces(state)
    released: list[str] = []
    changed = False
    for pid, occupier in list(occupied.items()):
        released.append(str(pid))
        province = provinces.get(pid)
        if isinstance(province, dict):
            owner_id = str(province.get("owner_id") or "")
            controller_id = str(province.get("controller_id") or owner_id)
            province.pop("war_occupation_war_id", None)
            if controller_id == str(occupier) and controller_id != owner_id:
                province["controller_id"] = owner_id
                province["occupation_progress"] = 0.0
                changed = True
    occupied.clear()
    if changed:
        _sync_province_aggregates(state)
    return released


def _release_legacy_territory_occupation(state: Any, war: Mapping[str, Any]) -> list[str]:
    """清除本战争在旧 ``state.occupied_territories`` 上留下的**领土级**占领标记。

    省级占领由 :func:`_release_occupation` 归还，但地图的 `occupied_by` /
    `display_name_suffix` 读的是领土级字典，而该字典只在
    ``engine._sync_legacy_territory_occupation`` 里累积（只增不减），旧
    ``engine._clear_war_occupation`` 又只在遗留战局路径调用。结果：记录式战争
    和谈后 `occupied_territories` 仍留着 ``{BELGIU: DEU}``，地图在停战期继续
    显示「被德意志帝国占领」并给玩家加占领斜纹（实测 era3 和约后仍在）。
    这里在 ``end_war`` 里按参战方清掉本战争写下的全部标记。
    """
    current = _field(state, "occupied_territories", None)
    if not isinstance(current, MutableMapping):
        return []
    participants = set(side_codes(war, SIDE_ATTACKERS)) | set(side_codes(war, SIDE_DEFENDERS))
    # 只清**本战争**可能写下的键：争议领土 + 参战方本土（见
    # ``engine._sync_legacy_territory_occupation``）。玩家可同时打两场仗，
    # 按「占领方是参战方」清会把另一场战争的标记一并抹掉。
    scoped = {str(item) for item in _as_list(war.get("contested_territories"))} | participants
    cleared: list[str] = []
    for code in list(current.keys()):
        key = str(code)
        # 占领方也必须是本战争参战方：AI-vs-AI 战争（如 FRA—MOROCC）结束时，
        # 玩家对 FRA 的占领标记（`{"FRA": "DEU"}`）不能被顺带清掉。
        if key in scoped and str(current.get(key) or "") in participants:
            current.pop(key, None)
            cleared.append(key)
    return cleared


def _advance_war(
    state: Any,
    war: dict[str, Any],
    prediction: Any,
    dispatches: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """推进单场战争一个回合。"""
    attackers = side_codes(war, SIDE_ATTACKERS)
    defenders = side_codes(war, SIDE_DEFENDERS)
    war["turn_count"] = _as_int(war.get("turn_count"), 0) + 1
    att_win, method = attacker_win_rate(state, war, prediction)
    _set_side(war, "svm_win_rate", SIDE_ATTACKERS, round(att_win, 4))
    _set_side(war, "svm_win_rate", SIDE_DEFENDERS, round(1.0 - att_win, 4))
    war["svm_method"] = {
        "attackers": method,
        "defenders": method,
        **{code: method for code in attackers + defenders},
    }

    att_super = any(_is_superpower_code(state, code) for code in attackers)
    def_super = any(_is_superpower_code(state, code) for code in defenders)

    # 1) 大国遇险自动总动员（沿用旧逻辑：仅敌方，基于上回合态势判定）
    def_mobilized = side_mean(war, "mobilized", SIDE_DEFENDERS, 0.0) > 0.5
    # 前线在 `wars` 里按方镜像存储：守方视角为负。旧引擎只有玩家单视角，
    # `frontline >= 25` 表示「攻方压到守方境内 → 守方告急」。此处必须取攻方视角，
    # 否则 `fl_def >= 25` 永远为假，敌国总动员不会触发。
    fl_att = side_mean(war, "frontline", SIDE_ATTACKERS, 0.0)
    def_supply = side_mean(war, "supply", SIDE_DEFENDERS, SUPPLY_START)
    # 敌国总动员门槛沿用旧 `_resolve_active_wars`：`cinc >= 0.07` 且
    # （攻方前线 ≥ 25 或守方补给 ≤ 48）。早期实现误用了「超级大国」判定（cinc ≥ 0.14）
    # 且读错了前线符号，导致法国（cinc 0.085）、英国（0.135）永远不触发总动员。
    def_leader = defenders[0] if defenders else ""
    def_major = def_super or _cinc(state, def_leader) >= DEFENDER_MOBILIZATION_CINC
    if not def_mobilized and def_major and (fl_att >= 25.0 or def_supply <= 48.0):
        def_mobilized = True
        # 必须写回战争记录：旧实现只改了局部变量，`mobilized` 从未持久化，
        # 兼容投影里的 `enemy_mobilized` 因此恒为 False。
        _set_side(war, "mobilized", SIDE_DEFENDERS, True)
        _set_side(war, "supply", SIDE_DEFENDERS, round(_clamp(def_supply + 22.0, 10.0, 100.0), 1))
        def_supply = side_mean(war, "supply", SIDE_DEFENDERS, SUPPLY_START)
        _dispatch(
            state,
            dispatches,
            actor_code=defenders[0] if defenders else "",
            actor_name=_display_name(state, defenders[0]) if defenders else "",
            kind="war",
            title=f"【敌国总动员】{_display_name(state, defenders[0]) if defenders else '敌国'}启动全国战时动员",
            detail="敌军动员预备役与后勤产能，补给回升，战力大涨。",
            model_driver="RBF SVM" if method == "svm" else "Lanchester",
        )

    # 2) 战术与前线推力
    att_stance = _player_stance_override(state, war, SIDE_ATTACKERS) or side_first_text(
        war, "stance", SIDE_ATTACKERS, "balanced"
    )
    att_mobilized = _player_flag(state, war, SIDE_ATTACKERS, "mobilized")
    def_stance = _pick_defender_stance(war, att_win)
    _sync_side_flags(war, SIDE_ATTACKERS, stance=att_stance, mobilized=att_mobilized)
    _set_side(war, "stance", SIDE_DEFENDERS, def_stance)

    counter, counter_note = _tactical_counter_bonus(att_stance, def_stance)
    base_swing = (att_win - 0.50) * 52.0
    swing = base_swing * STANCE_SWING_MULT.get(att_stance, 1.0) + counter
    if att_stance == "defensive":
        swing = max(-14.0, swing)
    att_morale_delta = -3.0 if att_win < 0.45 else -1.0
    if att_stance == "offensive":
        att_morale_delta += -5.0 if att_win < 0.50 else 1.0
    elif att_stance == "flank":
        att_morale_delta += 2.0 if counter > 0.0 else -5.0
    elif att_stance == "defensive":
        att_morale_delta += 6.0
    if def_stance == "counter_offensive" and att_win < 0.50:
        swing -= 4.0
        att_morale_delta -= 4.0
    elif def_stance == "attrition_raid":
        att_morale_delta -= 3.0

    exh_add = STANCE_EXHAUSTION_ADD.get(att_stance, 5.0)
    if att_mobilized:
        exh_add += 3.5

    # 3) 补给：每方本土后勤自然恢复，再受对方战术削减
    att_supply = side_mean(war, "supply", SIDE_ATTACKERS, SUPPLY_START)
    att_regen = 8.0 if att_super else 5.0
    def_regen = 8.0 if def_super else 5.0
    new_def_supply = _clamp(
        def_supply
        + def_regen
        - _stance_supply_drain(att_stance, att_win, def_super, def_stance),
        8.0,
        100.0,
    )
    new_att_supply = _clamp(
        att_supply
        + att_regen
        - _stance_supply_drain(def_stance, 1.0 - att_win, att_super, att_stance),
        8.0,
        100.0,
    )
    _set_side(war, "supply", SIDE_DEFENDERS, round(new_def_supply, 1))
    _set_side(war, "supply", SIDE_ATTACKERS, round(new_att_supply, 1))

    # 4) 士气 / 厌战
    att_morale = side_mean(war, "morale", SIDE_ATTACKERS, MORALE_START)
    def_morale = side_mean(war, "morale", SIDE_DEFENDERS, MORALE_START)
    if def_stance == "fortify":
        def_morale_delta = 6.0
    elif def_stance == "counter_offensive" and (1.0 - att_win) >= 0.5:
        def_morale_delta = -4.0
    else:
        def_morale_delta = -1.5
    if def_stance == "encircle":
        def_morale_delta += 2.0
    _set_side(war, "morale", SIDE_ATTACKERS, round(_clamp(att_morale + att_morale_delta, 10.0, 100.0), 1))
    _set_side(war, "morale", SIDE_DEFENDERS, round(_clamp(def_morale + def_morale_delta, 10.0, 100.0), 1))

    att_exh = side_mean(war, "war_exhaustion", SIDE_ATTACKERS, WAR_EXHAUSTION_START)
    def_exh = side_mean(war, "war_exhaustion", SIDE_DEFENDERS, WAR_EXHAUSTION_START)
    _set_side(war, "war_exhaustion", SIDE_ATTACKERS, round(_clamp(att_exh + exh_add, 0.0, 100.0), 1))
    def_exh_add = 4.0 + (3.5 if def_mobilized else 0.0)
    _set_side(war, "war_exhaustion", SIDE_DEFENDERS, round(_clamp(def_exh + def_exh_add, 0.0, 100.0), 1))

    # 5) 前线推进（攻方为正），守方取镜像
    #
    # 沿用旧引擎 `_resolve_active_wars` 的「战分锚定」规则：当上一回合战分与
    # 前线值偏离超过 25 时，以后者为准重锚前线。缺少这一条时，外部写入的战分
    # （和约结算、事件效果、测试夹具）会在下一回合被前线值覆盖，
    # 「战分 ≤ -100 触发全面溃败」因此永远达不到。
    prev_ws = side_mean(war, "warscore", SIDE_ATTACKERS, 0.0)
    prev_fl = side_mean(war, "frontline", SIDE_ATTACKERS, 0.0)
    base_fl = prev_fl
    if abs(prev_ws - base_fl) > FRONTLINE_REANCHOR_GAP:
        base_fl = prev_ws
    new_fl = round(_clamp(base_fl + swing, -100.0, 100.0), 1)
    _set_side(war, "frontline", SIDE_ATTACKERS, new_fl)
    _set_side(war, "frontline", SIDE_DEFENDERS, round(-new_fl, 1))
    recalc_warscore(war, capital_map(state))

    newly, released = _apply_occupation(state, war)
    # 占领结算后重算：攻占敌方都城的战分加成在同一回合生效。
    recalc_warscore(war, capital_map(state))

    att_ws = side_mean(war, "warscore", SIDE_ATTACKERS, 0.0)
    report = (
        f"第 {war['turn_count']} 回合交锋：{_display_name(state, attackers[0]) if attackers else '我方'}"
        f"「{STANCE_CN.get(att_stance, att_stance)}」 vs "
        f"{_display_name(state, defenders[0]) if defenders else '敌军'}"
        f"「{STANCE_CN.get(def_stance, def_stance)}」——{counter_note}"
        f"（胜率 {att_win * 100:.0f}%，前线变动 {swing:+.1f}%，综合战分 {att_ws:+.1f}%）。"
    )
    war["last_battle_report"] = report
    return {
        "war_id": str(war.get("war_id")),
        "status": str(war.get("status")),
        "turn_count": int(war["turn_count"]),
        "initiated_by": str(war.get("initiated_by")),
        "attacker_win_rate": round(att_win, 4),
        "method": method,
        "swing": round(swing, 1),
        "warscore": dict(_as_mapping(war.get("warscore"))),
        "frontline": dict(_as_mapping(war.get("frontline"))),
        "provinces_occupied": dict(_as_mapping(war.get("provinces_occupied"))),
        "newly_occupied": newly,
        "released": released,
        "report": report,
    }


def _write_compat_entry(state: Any, war: Mapping[str, Any]) -> None:
    """把玩家战争的派生数值回写到 ``state.active_wars`` 兼容投影（保留战术字段）。"""
    player = _player_code(state)
    side = war_side_of(war, player)
    if side is None:
        return
    projection = active_wars_compat(state).get(
        side_codes(war, other_side(side))[0] if side_codes(war, other_side(side)) else ""
    )
    if not projection:
        return
    compat = _ensure_map(state, "active_wars")
    entry = compat.get(projection["enemy_code"])
    if isinstance(entry, MutableMapping):
        stance = entry.get("stance")
        compat[projection["enemy_code"]] = {**projection, **({"stance": stance} if stance else {})}
    else:
        compat[projection["enemy_code"]] = projection


def step_wars(
    state: Any,
    prediction: Any = None,
    *,
    dispatches: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """推进所有 ``status=="active"`` 的战争一个回合。

    返回 ``{"wars": [...], "ended": [...], "player_war_ids": [...]}``；
    每条 war 结果含 ``method``（``svm`` / ``lanchester_prior``）、战分 / 前线快照、
    新增与恢复的占领省，以及中文战报。
    """
    results: list[dict[str, Any]] = []
    ended: list[str] = []
    for war_id, war in _active_wars(state):
        result = _advance_war(state, war, prediction, dispatches)
        results.append(result)
        if _touches_player(state, war):
            _write_compat_entry(state, war)
        if str(war.get("status")) != WAR_STATUS_ACTIVE:
            ended.append(war_id)
    return {
        "wars": results,
        "ended": ended,
        "player_war_ids": [
            str(war.get("war_id")) for _, war in _active_wars(state) if _touches_player(state, war)
        ],
    }


# --------------------------------------------------------------------------- #
# 玩家干预：加入战争 / 调停
# --------------------------------------------------------------------------- #


def _side_leader(war: Mapping[str, Any], side: str) -> str:
    codes = side_codes(war, side)
    return codes[0] if codes else ""


def join_war(
    state: Any,
    war_id: str,
    side: str,
    code: str,
    *,
    dispatches: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """加入既有战争的一方（§5.2）：需同盟或 ``relation >= 40``，代价 2 外交点。"""
    war = get_war(state, war_id)
    if war is None or str(war.get("status")) != WAR_STATUS_ACTIVE:
        return {"ok": False, "reason": "no_active_war", "war_id": str(war_id)}
    side_key = str(side or "").strip().lower()
    if side_key not in SIDES:
        return {"ok": False, "reason": "invalid_side", "war_id": str(war_id)}
    joiner = str(code or "").strip()
    if not joiner:
        return {"ok": False, "reason": "invalid_code", "war_id": str(war_id)}
    if war_side_of(war, joiner) is not None:
        return {"ok": False, "reason": "already_involved", "war_id": str(war_id)}
    if _polity_kind(state, joiner) in NON_TERRITORIAL_KINDS:
        return {"ok": False, "reason": "non_territorial", "war_id": str(war_id)}
    turn = _current_turn(state)
    if _truce_until(state, joiner) > turn:
        return {"ok": False, "reason": "truce", "war_id": str(war_id)}

    leader = _side_leader(war, side_key)
    relation = _relation(state, joiner, leader)
    allied = _has_alliance(state, joiner, leader)
    if not allied and relation < JOIN_WAR_RELATION_GATE:
        return {
            "ok": False,
            "reason": "relation_gate",
            "war_id": str(war_id),
            "relation": round(relation, 2),
            "required": JOIN_WAR_RELATION_GATE,
            "allied": False,
        }
    points = _as_int(_field(state, "diplomacy_points", 0), 0)
    if points < JOIN_WAR_COST:
        return {
            "ok": False,
            "reason": "insufficient_diplomacy_points",
            "war_id": str(war_id),
            "cost": JOIN_WAR_COST,
            "diplomacy_points": points,
        }

    _set_field(state, "diplomacy_points", points - JOIN_WAR_COST)
    war[side_key] = side_codes(war, side_key) + [joiner]
    _set_side(war, "stance", side_key, "balanced")
    _set_side(war, "mobilized", side_key, False)
    _set_side(war, "war_exhaustion", side_key, WAR_EXHAUSTION_START)
    _set_side(war, "morale", side_key, MORALE_START)
    _set_side(war, "supply", side_key, SUPPLY_START)
    rate, method = attacker_win_rate(state, war)
    _set_side(war, "svm_win_rate", SIDE_ATTACKERS, round(rate, 4))
    _set_side(war, "svm_win_rate", SIDE_DEFENDERS, round(1.0 - rate, 4))
    war["svm_method"] = {
        "attackers": method,
        "defenders": method,
        **{c: method for c in side_codes(war, SIDE_ATTACKERS) + side_codes(war, SIDE_DEFENDERS)},
    }
    recalc_warscore(war, capital_map(state))
    _set_status(state, joiner, "at_war")
    dispatch = _dispatch(
        state,
        dispatches,
        actor_code=joiner,
        actor_name=_display_name(state, joiner),
        kind="war",
        title=f"{_display_name(state, joiner)}加入{'攻方' if side_key == SIDE_ATTACKERS else '守方'}阵营",
        detail=(
            f"{_display_name(state, joiner)}以 {'同盟' if allied else f'关系 {relation:.0f}'} 为由"
            f"加入「{war.get('name')}」（外交点 -{JOIN_WAR_COST}）。"
        ),
        model_driver="Diplomacy",
    )
    return {
        "ok": True,
        "war_id": str(war_id),
        "side": side_key,
        "code": joiner,
        "cost": JOIN_WAR_COST,
        "diplomacy_points": points - JOIN_WAR_COST,
        "dispatch": dispatch,
    }


def mediation_probability(state: Any, war: Mapping[str, Any], mediator: str | None = None) -> float:
    """调停成功率 = f(调停方声誉, 双方厌战, 双方与调停方关系)。"""
    who = str(mediator or _player_code(state))
    reputation = _as_float(_field(state, "reputation", 50.0), 50.0)
    exh_att = side_mean(war, "war_exhaustion", SIDE_ATTACKERS, WAR_EXHAUSTION_START)
    exh_def = side_mean(war, "war_exhaustion", SIDE_DEFENDERS, WAR_EXHAUSTION_START)
    rel_att = _relation(state, who, _side_leader(war, SIDE_ATTACKERS))
    rel_def = _relation(state, who, _side_leader(war, SIDE_DEFENDERS))
    raw = (
        0.25
        + (reputation - 50.0) / 200.0
        + (exh_att + exh_def) / 400.0
        + (rel_att + rel_def) / 400.0
    )
    return round(_clamp(raw, 0.05, 0.95), 4)


def mediate(
    state: Any,
    war_id: str,
    *,
    roll: float | None = None,
    dispatches: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """调停（§5.2）：2 外交点 + 声誉消耗；成功后双方白和并进入 4 回合停战。"""
    war = get_war(state, war_id)
    if war is None or str(war.get("status")) != WAR_STATUS_ACTIVE:
        return {"success": False, "reason": "no_active_war", "war_id": str(war_id)}
    points = _as_int(_field(state, "diplomacy_points", 0), 0)
    if points < MEDIATE_COST:
        return {
            "success": False,
            "reason": "insufficient_diplomacy_points",
            "war_id": str(war_id),
            "cost": MEDIATE_COST,
            "diplomacy_points": points,
        }
    mediator = _player_code(state)
    p_success = mediation_probability(state, war, mediator)
    _set_field(state, "diplomacy_points", points - MEDIATE_COST)
    _set_field(
        state,
        "reputation",
        round(_clamp(_as_float(_field(state, "reputation", 50.0), 50.0) - MEDIATE_REPUTATION_COST, 0.0, 100.0), 2),
    )
    actual_roll = (
        float(roll)
        if roll is not None
        else _hash_unit(_field(state, "era_id", ""), _current_turn(state), war_id, mediator)
    )
    result: dict[str, Any] = {
        "war_id": str(war_id),
        "p_success": p_success,
        "roll": round(actual_roll, 4),
        "cost": MEDIATE_COST,
        "reputation_cost": MEDIATE_REPUTATION_COST,
        "diplomacy_points": points - MEDIATE_COST,
    }
    if actual_roll >= p_success:
        result.update({"success": False, "reason": "refused", "war_continues": True})
        _dispatch(
            state,
            dispatches,
            actor_code=mediator,
            actor_name=_player_name(state),
            kind="peace",
            title=f"{_player_name(state)}调停{war.get('name')}失败",
            detail=f"调停方案被拒（成功概率 {p_success * 100:.0f}%），战事继续。",
            model_driver="Diplomacy",
        )
        return result

    settled = end_war(
        state,
        war_id,
        "white_peace",
        truce_turns=MEDIATE_TRUCE_TURNS,
        dispatches=dispatches,
        reason="mediated",
    )
    att_leader = _side_leader(war, SIDE_ATTACKERS)
    def_leader = _side_leader(war, SIDE_DEFENDERS)
    _set_relation(state, att_leader, def_leader, _relation(state, att_leader, def_leader) + MEDIATE_RELATION_BONUS)
    result.update(
        {
            "success": True,
            "reason": "mediated",
            "war_continues": False,
            "truce_until_turn": settled.get("truce_until_turn"),
            "settlement": settled,
        }
    )
    _dispatch(
        state,
        dispatches,
        actor_code=mediator,
        actor_name=_player_name(state),
        kind="peace",
        title=f"{_player_name(state)}成功调停{war.get('name')}",
        detail=(
            f"双方接受调停，白色和平生效并停战至第 {settled.get('truce_until_turn')} 回合"
            f"（关系 +{MEDIATE_RELATION_BONUS:.0f}）。"
        ),
        model_driver="Diplomacy",
    )
    return result


# --------------------------------------------------------------------------- #
# 结束战争 / 领土结算
# --------------------------------------------------------------------------- #


def _cede_border_provinces(
    state: Any, loser_code: str, winner_code: str, *, count: int = AI_CEDE_COUNT
) -> list[str]:
    """把失败方 1–2 个边境省的归属永久划归胜方。"""
    provinces = _provinces(state)
    if not provinces or count <= 0:
        return []
    winner_owned = {
        pid
        for pid, entry in provinces.items()
        if isinstance(entry, Mapping) and str(entry.get("owner_id") or "") == winner_code
    }
    candidates: list[tuple[str, Mapping[str, Any], bool]] = []
    for pid, entry in provinces.items():
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("owner_id") or "") != loser_code:
            continue
        adjacency = {str(item) for item in _as_list(entry.get("adjacency"))}
        candidates.append((str(pid), entry, bool(adjacency & winner_owned)))
    if not candidates:
        return []
    candidates.sort(key=lambda item: (0 if item[2] else 1, item[0]))
    ceded: list[str] = []
    for pid, province, _ in candidates[: int(count)]:
        if not isinstance(province, dict):
            continue
        province["owner_id"] = winner_code
        province["controller_id"] = winner_code
        province["occupation_progress"] = 0.0
        province.pop("war_occupation_war_id", None)
        cores = province.get("core_ids")
        if isinstance(cores, list):
            if winner_code not in cores:
                cores.append(winner_code)
        else:
            province["core_ids"] = [winner_code]
        ceded.append(pid)
    if ceded:
        _sync_province_aggregates(state)
    return ceded


# 公开名称：`backend.peace` / `backend.engine` 通过它结算边境割让。
cede_border_provinces = _cede_border_provinces


def _transfer_province(state: Any, province_id: str, to_code: str) -> dict[str, Any] | None:
    province = _provinces(state).get(str(province_id))
    if not isinstance(province, dict):
        return None
    from_code = str(province.get("owner_id") or "")
    if not from_code or from_code == to_code:
        return None
    province["owner_id"] = to_code
    province["controller_id"] = to_code
    province["occupation_progress"] = 0.0
    province.pop("war_occupation_war_id", None)
    cores = province.get("core_ids")
    if isinstance(cores, list):
        if to_code not in cores:
            cores.append(to_code)
    else:
        province["core_ids"] = [to_code]
    return {"province_id": str(province_id), "from": from_code, "to": to_code}


def _write_territory_overrides(
    state: Any, transfers: list[Mapping[str, Any]], *, status: str = "ceded"
) -> None:
    """写 ``state.territory_overrides``：键沿用国家码，附省份级 ``province_transfers``。

    有省份地图数据时区分局部割省与整国吞并：

    - 割让后 ``from_code`` 仍有剩余省份 → 仅记 ``status="ceded"`` + ``province_transfers``，
      不写国家级 ``owner``（省级易主以 ``provinceOverrides`` 为准，避免整国被误判易主/占领）；
    - ``from_code`` 已无任何省份（真正全吞）→ 写国家级 ``owner`` 且 ``status="annexed"``；
    - 无省份数据（旧存档 / 鸭子类型夹具）→ 保持旧结构兼容。
    """
    if not transfers:
        return
    overrides = _ensure_map(state, "territory_overrides")
    by_from: dict[str, list[dict[str, Any]]] = {}
    for item in transfers:
        from_code = str(item.get("from") or "")
        to_code = str(item.get("to") or "")
        if not from_code or not to_code:
            continue
        by_from.setdefault(from_code, []).append(
            {"province_id": str(item.get("province_id")), "from": from_code, "to": to_code}
        )
    provinces = _provinces(state)
    for from_code, items in by_from.items():
        to_code = items[0]["to"]
        remaining = sum(
            1
            for province in provinces.values()
            if isinstance(province, Mapping)
            and str(province.get("owner_id") or "") == from_code
        )
        full_annex = bool(provinces) and remaining == 0
        entry: dict[str, Any] = {
            "year": _current_year(state),
            "territory_name": _display_name(state, from_code),
            "province_transfers": items,
        }
        if provinces and not full_annex:
            entry["status"] = "ceded"
        elif full_annex:
            # 整国吞并：不保留 province_transfers，避免被前端/引擎误判为局部割省。
            entry.pop("province_transfers", None)
            entry["owner"] = to_code
            entry["owner_name"] = _display_name(state, to_code)
            entry["status"] = "annexed"
        else:
            entry["owner"] = to_code
            entry["owner_name"] = _display_name(state, to_code)
            entry["status"] = str(status)
        overrides[from_code] = entry


def end_war(
    state: Any,
    war_id: str,
    outcome: Any = "white_peace",
    *,
    winner: str | None = None,
    province_transfers: list[Mapping[str, Any]] | None = None,
    truce_turns: int = 4,
    dispatches: list[dict[str, Any]] | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """结束战争：结算占领、设置停战、写 ``territory_overrides`` / ``province_transfers``。

    ``outcome`` 可为条款 id 字符串或 ``{"winner", "terms", "province_transfers"}`` 映射；
    ``province_transfers`` 显式给出省份移交时按省结算，否则 ``cede_territory`` /
    ``humiliate_concede`` 会按边境自动割 1–2 省。
    """
    war = get_war(state, war_id)
    if war is None:
        return {"war_id": str(war_id), "status": "missing", "province_transfers": []}
    spec = dict(outcome) if isinstance(outcome, Mapping) else {"terms": [str(outcome)]}
    terms = [str(item) for item in _as_list(spec.get("terms"))]
    winner_code = winner or spec.get("winner")
    if winner_code is None:
        att_ws = side_mean(war, "warscore", SIDE_ATTACKERS, 0.0)
        if "humiliate_concede" in terms:
            winner_code = _side_leader(war, SIDE_DEFENDERS)
        elif any(term in {"cede_territory", "war_reparations", "puppet", "cede_colony"} for term in terms):
            winner_code = _side_leader(war, SIDE_ATTACKERS) if att_ws >= 0 else _side_leader(war, SIDE_DEFENDERS)
    loser_code = ""
    if winner_code:
        side = war_side_of(war, str(winner_code))
        if side is not None:
            loser_side = other_side(side)
            loser_codes = side_codes(war, loser_side)
            loser_code = loser_codes[0] if loser_codes else ""

    transfers: list[dict[str, Any]] = [
        {k: v for k, v in dict(item).items() if k in {"province_id", "from", "to"}}
        for item in _as_list(province_transfers)
        if isinstance(item, Mapping)
    ]
    if not transfers and winner_code and loser_code:
        if "cede_territory" in terms or "humiliate_concede" in terms:
            count = 1 if "humiliate_concede" in terms and "cede_territory" not in terms else AI_CEDE_COUNT
            ceded = _cede_border_provinces(state, loser_code, str(winner_code), count=count)
            transfers = [
                {"province_id": pid, "from": loser_code, "to": str(winner_code)} for pid in ceded
            ]
    for item in transfers:
        _transfer_province(state, str(item.get("province_id")), str(item.get("to")))

    released = _release_occupation(state, war)
    _write_territory_overrides(state, transfers)
    _release_legacy_territory_occupation(state, war)

    turn = _current_turn(state)
    truce_until = turn + max(0, int(truce_turns))
    participants = side_codes(war, SIDE_ATTACKERS) + side_codes(war, SIDE_DEFENDERS)
    for code in participants:
        _set_truce(state, code, truce_until)
    war["status"] = WAR_STATUS_ENDED
    war["ended_turn"] = turn
    war["outcome"] = terms or ["white_peace"]
    war["winner"] = str(winner_code) if winner_code else None
    war["province_transfers"] = transfers
    war["peace_proposals"] = list(_as_list(war.get("peace_proposals"))) + [
        {"outcome": terms or ["white_peace"], "turn": turn, "winner": winner_code, "reason": reason}
    ]
    war["last_battle_report"] = (
        f"战争结束（{'、'.join(terms) if terms else 'white_peace'}）"
        + (f"，胜方 {_display_name(state, str(winner_code))}" if winner_code else "，双方白和")
    )
    _dispatch(
        state,
        dispatches,
        actor_code=str(winner_code or _side_leader(war, SIDE_ATTACKERS)),
        actor_name=_display_name(state, str(winner_code or _side_leader(war, SIDE_ATTACKERS))),
        kind="peace",
        title=f"「{war.get('name')}」结束",
        detail=(
            f"停战协定生效（{'、'.join(terms) if terms else 'white_peace'}），"
            f"停战期至第 {truce_until} 回合；移交省份 {len(transfers)} 个，恢复占领 {len(released)} 个。"
        ),
        model_driver="Peace Conference",
    )
    return {
        "war_id": str(war_id),
        "status": WAR_STATUS_ENDED,
        "outcome": terms or ["white_peace"],
        "winner": str(winner_code) if winner_code else None,
        "loser": loser_code or None,
        "province_transfers": transfers,
        "released": released,
        "truce_until_turn": truce_until,
        "truce_turns": int(truce_turns),
        "participants": participants,
    }


# --------------------------------------------------------------------------- #
# 旧格式兼容投影
# --------------------------------------------------------------------------- #

#: ``ActiveWar``（backend/schemas.py）字段全集——兼容投影必须逐一给出。
ACTIVE_WAR_FIELDS: tuple[str, ...] = (
    "enemy_code",
    "enemy_name",
    "warscore",
    "frontline",
    "enemy_supply",
    "player_morale",
    "turns_at_war",
    "war_exhaustion",
    "stance",
    "enemy_stance",
    "enemy_mobilized",
    "tactic_ordered_this_turn",
    "strategic_depth",
    "last_battle_report",
    "svm_win_rate",
    "initiated_by",
    "contested_territories",
    "allies_called",
    "mobilized",
    "guerrilla_active",
    "peace_options",
)


def peace_options(state: Any, war_id: str | None = None, side: str | None = None) -> list[dict[str, Any]]:
    """和约条款选项（旧 ``_war_peace_options`` 结构：id/label/cost/description/available/reason）。"""
    from backend import peace  # 局部导入：peace 依赖本模块，避免循环导入

    if war_id is None:
        return [
            {
                "id": term["id"],
                "label": term["label"],
                "cost": float(term.get("cost", 0)),
                "description": term.get("description", ""),
                "available": False,
                "reason": "尚无进行中的战争",
            }
            for term in peace.PEACE_TERMS.values()
        ]
    war = get_war(state, war_id)
    if war is None:
        return []
    return peace.peace_options_for_war(state, war, side)


def active_wars_compat(state: Any) -> dict[str, dict[str, Any]]:
    """``state.wars`` → 旧 ``active_wars`` 投影（键 = 敌国码，字段名与 ``ActiveWar`` 一致）。"""
    player = _player_code(state)
    out: dict[str, dict[str, Any]] = {}
    for _, war in _active_wars(state):
        side = war_side_of(war, player)
        if side is None:
            continue
        enemy_side = other_side(side)
        enemies = side_codes(war, enemy_side)
        if not enemies:
            continue
        allies = [code for code in side_codes(war, side) if code != player]
        own_ws = side_mean(war, "warscore", side, 0.0)
        own_fl = side_mean(war, "frontline", side, 0.0)
        own_morale = side_mean(war, "morale", side, MORALE_START)
        own_exh = side_mean(war, "war_exhaustion", side, WAR_EXHAUSTION_START)
        enemy_supply = side_mean(war, "supply", enemy_side, SUPPLY_START)
        enemy_stance = side_first_text(war, "stance", enemy_side, "fortify")
        own_stance = side_first_text(war, "stance", side, "balanced")
        win_rate = side_mean(war, "svm_win_rate", side, 0.5)
        options = peace_options(state, str(war.get("war_id")), side)
        for enemy in enemies:
            out[enemy] = {
                "enemy_code": enemy,
                "enemy_name": _display_name(state, enemy),
                "warscore": round(own_ws, 1),
                "frontline": round(own_fl, 1),
                "enemy_supply": round(enemy_supply, 1),
                "player_morale": round(own_morale, 1),
                "turns_at_war": int(war.get("turn_count", 0)),
                "war_exhaustion": round(own_exh, 1),
                "stance": own_stance,
                "enemy_stance": enemy_stance,
                "enemy_mobilized": side_mean(war, "mobilized", enemy_side, 0.0) > 0.5,
                "tactic_ordered_this_turn": False,
                "strategic_depth": (
                    "superpower" if any(_is_superpower_code(state, code) for code in enemies) else "standard"
                ),
                "last_battle_report": str(war.get("last_battle_report") or ""),
                "svm_win_rate": round(win_rate, 4),
                "initiated_by": str(war.get("initiated_by") or "player"),
                "contested_territories": [str(item) for item in _as_list(war.get("contested_territories"))],
                "allies_called": allies,
                "mobilized": side_mean(war, "mobilized", side, 0.0) > 0.5,
                "guerrilla_active": bool(_as_mapping(war.get("guerrilla")).get(player, False)),
                "peace_options": options,
            }
    return out


def sync_player_active_wars(state: Any) -> dict[str, dict[str, Any]]:
    """用兼容投影刷新 ``state.active_wars``（保留非本模块的旧战局条目）。"""
    current = dict(_as_mapping(_field(state, "active_wars", {})))
    player = _player_code(state)
    for _, war in _wars(state).items():
        if not isinstance(war, Mapping) or str(war.get("status")) == WAR_STATUS_ACTIVE:
            continue
        side = war_side_of(war, player)
        if side is None:
            continue
        for code in side_codes(war, other_side(side)):
            current.pop(code, None)
    for code, entry in active_wars_compat(state).items():
        merged = dict(entry)
        old = current.get(code)
        if isinstance(old, Mapping):
            for key in ("stance", "mobilized", "guerrilla_active", "tactic_ordered_this_turn"):
                if old.get(key) not in (None, False, ""):
                    merged[key] = old.get(key)
        current[code] = merged
    _set_field(state, "active_wars", current)
    return current


# --------------------------------------------------------------------------- #
# AI 战争
# --------------------------------------------------------------------------- #


def _state_codes(state: Any) -> list[str]:
    codes: list[str] = []
    for container in ("polities", "countries", "map_states"):
        table = _field(state, container, None)
        if isinstance(table, Mapping):
            for code in table:
                if str(code) not in codes:
                    codes.append(str(code))
    for neighbor in _as_list(_field(state, "neighbors", [])):
        if isinstance(neighbor, Mapping):
            code = str(neighbor.get("code") or "")
            if code and code not in codes:
                codes.append(code)
    return [code for code in codes if _polity_kind(state, code) not in NON_TERRITORIAL_KINDS]


def _aggression(state: Any, code: str) -> float:
    entry = _polity(state, code)
    profile = _as_mapping(entry.get("ai_profile"))
    return _as_float(profile.get("aggression"), 0.5)


def ai_declare_war_candidates(state: Any) -> list[dict[str, Any]]:
    """AI 对 AI 宣战候选（排除玩家、非领土政体、停战期与既有战场）。"""
    player = _player_code(state)
    codes = [code for code in _state_codes(state) if code != player]
    # ``_polity`` merges several containers *and* scans ``state.neighbors``, so it
    # is O(len(neighbors)) per call.  The pairwise scan below must not repeat it
    # O(N^2) times: snapshot every invariant once per polity instead.
    views = {code: _polity(state, code) for code in codes}
    truce_until = {code: _as_int(views[code].get("truce_until_turn"), 0) for code in codes}
    aggression_by_code = {
        code: _as_float(_as_mapping(views[code].get("ai_profile")).get("aggression"), 0.5)
        for code in codes
    }
    relation_matrix = _field(state, "relations", None)
    relation_rows: dict[str, Any] = {
        code: relation_matrix.get(code) if isinstance(relation_matrix, Mapping) else None
        for code in codes
    }
    at_war: set[frozenset[str]] = set()
    for _, war in _active_wars(state):
        for a in side_codes(war, SIDE_ATTACKERS):
            for b in side_codes(war, SIDE_DEFENDERS):
                at_war.add(frozenset({a, b}))
    turn = _current_turn(state)
    scored: dict[frozenset[str], dict[str, Any]] = {}
    for attacker in codes:
        att_truce = truce_until[attacker]
        att_aggression = aggression_by_code[attacker]
        att_row = relation_rows[attacker]
        for defender in codes:
            if attacker == defender:
                continue
            pair = frozenset({attacker, defender})
            if pair in at_war:
                continue
            if att_truce > turn or truce_until[defender] > turn:
                continue
            relation: float | None = None
            if isinstance(att_row, Mapping) and defender in att_row:
                relation = _as_float(att_row.get(defender), 0.0)
            else:
                reverse_row = relation_rows[defender]
                if isinstance(reverse_row, Mapping) and attacker in reverse_row:
                    relation = _as_float(reverse_row.get(attacker), 0.0)
            if relation is None:
                # Same fallback as ``_relation`` for a non-player pair.
                relation = _as_float(views[defender].get("relation_to_player"), 0.0)
            if relation > -30.0:
                continue
            aggression = att_aggression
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


def run_ai_wars(
    state: Any,
    *,
    dispatches: list[dict[str, Any]] | None = None,
    max_declarations: int = AI_DECLARATION_LIMIT_PER_TURN,
) -> dict[str, Any]:
    """AI 战争回合：宣战（受双上限约束）+ 按战分自动和谈。"""
    declared: list[str] = []
    declined: list[dict[str, Any]] = []
    if max_declarations > 0:
        for candidate in ai_declare_war_candidates(state):
            if len(declared) >= max_declarations:
                break
            try:
                war_id = start_war(
                    state,
                    [candidate["attacker"]],
                    [candidate["defender"]],
                    initiated_by="ai",
                    dispatches=dispatches,
                )
            except WarRejected as exc:
                declined.append({**candidate, "rejected": exc.reason})
                continue
            declared.append(war_id)

    settled: list[dict[str, Any]] = []
    for war_id, war in _ai_wars(state):
        att_ws = side_mean(war, "warscore", SIDE_ATTACKERS, 0.0)
        att_fl = side_mean(war, "frontline", SIDE_ATTACKERS, 0.0)
        turns = _as_int(war.get("turn_count"), 0)
        stalemate = (
            turns >= AI_WHITE_PEACE_STALEMATE_TURNS
            and abs(att_fl) <= AI_WHITE_PEACE_STALEMATE_FRONTLINE
            and abs(att_ws) <= AI_WHITE_PEACE_STALEMATE_WARSCORE
        )
        if (abs(att_ws) <= AI_WHITE_PEACE_WARSCORE and turns >= AI_WHITE_PEACE_MIN_TURNS) or stalemate:
            result = end_war(state, war_id, "white_peace", truce_turns=4, dispatches=dispatches)
            settled.append({**result, "auto": "white_peace"})
            continue
        if att_ws >= AI_SETTLE_WARSCORE:
            winner = _side_leader(war, SIDE_ATTACKERS)
            result = end_war(
                state,
                war_id,
                {"winner": winner, "terms": ["war_reparations", "cede_territory"]},
                truce_turns=4,
                dispatches=dispatches,
            )
            _apply_economy(state, winner, 8.0)
            _apply_cinc(state, _side_leader(war, SIDE_DEFENDERS), 0.94)
            settled.append({**result, "auto": "victory", "terms": ["war_reparations", "cede_territory"]})
        elif att_ws <= -AI_SETTLE_WARSCORE:
            winner = _side_leader(war, SIDE_DEFENDERS)
            result = end_war(
                state,
                war_id,
                {"winner": winner, "terms": ["war_reparations", "cede_territory"]},
                truce_turns=4,
                dispatches=dispatches,
            )
            _apply_economy(state, winner, 8.0)
            _apply_cinc(state, _side_leader(war, SIDE_ATTACKERS), 0.94)
            settled.append({**result, "auto": "defeat", "terms": ["war_reparations", "cede_territory"]})
    return {"declared": declared, "declined": declined, "settled": settled}


def _apply_economy(state: Any, code: str, delta: float) -> None:
    """经济增减：玩家走 ``state.metrics``，其余政体走自身 ``metrics`` / ``economy``。"""
    if code == _player_code(state):
        metrics = _ensure_map(state, "metrics")
        metrics["economy"] = round(_clamp(_as_float(metrics.get("economy"), 50.0) + delta, 0.0, 100.0), 2)
        return
    for entry in _each_polity_entry(state, code):
        metrics = entry.get("metrics")
        if isinstance(metrics, MutableMapping):
            metrics["economy"] = round(
                _clamp(_as_float(metrics.get("economy"), 50.0) + delta, 0.0, 100.0), 2
            )
            return
        if "economy" in entry:
            entry["economy"] = round(_clamp(_as_float(entry.get("economy"), 50.0) + delta, 0.0, 100.0), 2)
            return


def _apply_cinc(state: Any, code: str, multiplier: float) -> None:
    for entry in _each_polity_entry(state, code):
        if "cinc" in entry:
            entry["cinc"] = round(max(0.015, _as_float(entry.get("cinc"), 0.05) * float(multiplier)), 4)
        if code == _player_code(state):
            break


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #


def serialize_wars(state: Any, *, player_only: bool = False) -> list[dict[str, Any]]:
    """前端可渲染的战争列表（含阵营名、战分、占领统计与玩家视角字段）。"""
    player = _player_code(state)
    out: list[dict[str, Any]] = []
    for _, war in _wars(state).items():
        if not isinstance(war, Mapping):
            continue
        side = war_side_of(war, player)
        if player_only and side is None:
            continue
        occupied = _as_mapping(war.get("provinces_occupied"))
        out.append(
            {
                "war_id": str(war.get("war_id")),
                "name": str(war.get("name") or ""),
                "initiated_by": str(war.get("initiated_by") or "player"),
                "status": str(war.get("status") or WAR_STATUS_ACTIVE),
                "start_turn": _as_int(war.get("start_turn"), 0),
                "start_year": _as_int(war.get("start_year"), 0),
                "turn_count": _as_int(war.get("turn_count"), 0),
                "attackers": side_codes(war, SIDE_ATTACKERS),
                "defenders": side_codes(war, SIDE_DEFENDERS),
                "attacker_names": [_display_name(state, c) for c in side_codes(war, SIDE_ATTACKERS)],
                "defender_names": [_display_name(state, c) for c in side_codes(war, SIDE_DEFENDERS)],
                "attacker_warscore": round(side_mean(war, "warscore", SIDE_ATTACKERS, 0.0), 1),
                "defender_warscore": round(side_mean(war, "warscore", SIDE_DEFENDERS, 0.0), 1),
                "player_side": side,
                "is_player_war": side is not None,
                "player_warscore": (
                    round(side_mean(war, "warscore", side, 0.0), 1) if side else None
                ),
                "warscore": dict(_as_mapping(war.get("warscore"))),
                "frontline": dict(_as_mapping(war.get("frontline"))),
                "war_exhaustion": dict(_as_mapping(war.get("war_exhaustion"))),
                "morale": dict(_as_mapping(war.get("morale"))),
                "supply": dict(_as_mapping(war.get("supply"))),
                "svm_win_rate": dict(_as_mapping(war.get("svm_win_rate"))),
                "svm_method": dict(_as_mapping(war.get("svm_method"))),
                "provinces_occupied": dict(occupied),
                "occupied_count": len(occupied),
                "contested_provinces": [str(pid) for pid in _as_list(war.get("contested_provinces"))],
                "province_transfers": list(_as_list(war.get("province_transfers"))),
                "battle_report": str(war.get("last_battle_report") or ""),
            }
        )
    return out

