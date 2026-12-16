"""和谈会议（契约 §5.3）：单轮积分预算 + 条款叠加 + 省级割让结算。

模型：

* 进攻方（或任一发起方）在会议中拥有一个**积分预算**
  ``base = warscore_advantage·1.0 + min(turn_count, 8)·2.5``（``base ≤ 0`` 时预算为 0），
  其中 ``warscore_advantage = warscore[proposer_side] - warscore[enemy_side]``；
  再乘以由胜率 / 敌厌战 / 敌补给计算的温和倍率（总倍率 clamp 到 ``[0.75, 1.25]``），
  最后 clamp 到 ``[0, 200]``；战争分数是主基准，低厌战 / 高补给不再导致预算雪崩；
* 每条条款与每个省份都有确定价格；``spent = Σ province_prices + Σ term_prices``；
* 敌国接受度
  ``enemy_acceptance = clamp(50 + (budget - spent)·0.8 + enemy_war_exhaustion·0.25 - enemy_morale·0.15, 0, 100)``；
  ``will_accept = spent <= budget and enemy_acceptance >= 50``；
* 超预算 → 敌国拒绝、战争继续、**state 不被修改**。

本模块与 ``backend/wars.py`` 同风格：纯标准库 + 鸭子类型 ``state``，
不 import ``backend.engine`` / ``backend.schemas``。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from backend.paths import get_resource_path
from backend.state_utils import clamp

from backend import subjects as subjects_module
from backend import wars
from backend.wars import (
    SIDE_ATTACKERS,
    SIDE_DEFENDERS,
    WAR_STATUS_ACTIVE,
    other_side,
    side_codes,
    side_mean,
    war_side_of,
)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

#: 预算上下限。
BUDGET_MIN = 0.0
BUDGET_MAX = 200.0

#: 预算公式系数（写成常量便于单测与调参）。
BUDGET_WARSCORE_WEIGHT = 1.0
BUDGET_TURN_WEIGHT = 2.5
BUDGET_TURN_CAP = 8
#: 三个修正倍率的合理区间：单个指标偏低不再让预算雪崩。
BUDGET_MODIFIER_MIN = 0.75
BUDGET_MODIFIER_MAX = 1.25
BUDGET_SVM_BASE = 0.85
BUDGET_SVM_SPAN = 0.30  # 我方胜率 0→1 映射到 0.85→1.15
BUDGET_EXHAUSTION_BASE = 0.85
BUDGET_EXHAUSTION_SPAN = 0.25  # 敌厌战 0→100 映射到 0.85→1.10
BUDGET_SUPPLY_BASE = 1.10
BUDGET_SUPPLY_SPAN = -0.20  # 敌补给 0→100 映射到 1.10→0.90

#: 接受度公式系数。
ACCEPTANCE_BASE = 50.0
ACCEPTANCE_BUDGET_WEIGHT = 0.8
ACCEPTANCE_EXHAUSTION_WEIGHT = 0.25
ACCEPTANCE_MORALE_WEIGHT = 0.15
ACCEPTANCE_ACCEPT_THRESHOLD = 50.0

#: 省份定价系数。
PROVINCE_BASE_PRICE = 4.0
PROVINCE_DEVELOPMENT_WEIGHT = 0.16
PROVINCE_MANPOWER_WEIGHT = 0.08
PROVINCE_CORE_MULTIPLIER = 1.6
PROVINCE_COLONIAL_MULTIPLIER = 0.6
PROVINCE_OCCUPIED_MULTIPLIER = 0.8

#: 割地条款（省份级）的战分门槛。
PROVINCE_CESSION_MIN_WARSCORE = 45.0

#: 停战回合数。
DEFAULT_TRUCE_TURNS = 4
DISARMAMENT_TRUCE_TURNS = 6

#: 条款 id 的历史别名（旧引擎 / 旧前端的 naming）。
TERM_ALIASES: dict[str, str] = {
    "liberate_minor": "release_subject",
    "cede_territory": "cede_territory",
}

#: 省割条款（价格按省计，不占固定价）的伪条款 id。
PROVINCE_TERM_ID = "cede_territory"

PEACE_TERMS_PATH = "backend/era_configs/peace_terms.json"


# --------------------------------------------------------------------------- #
# 条款表
# --------------------------------------------------------------------------- #


def load_peace_terms(path: str | None = None) -> dict[str, dict[str, Any]]:
    """从 ``backend/era_configs/peace_terms.json`` 读取条款表（按 id 建索引、保序）。"""
    raw_path = path or PEACE_TERMS_PATH
    resolved = get_resource_path(raw_path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    terms: dict[str, dict[str, Any]] = {}
    for item in payload.get("terms") or []:
        if not isinstance(item, Mapping):
            continue
        term_id = str(item.get("id") or "").strip()
        if not term_id:
            continue
        terms[term_id] = dict(item)
    return terms


def _load_province_cession_gate() -> float:
    try:
        payload = json.loads(get_resource_path(PEACE_TERMS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # pragma: no cover - 文件缺失时用默认值
        return PROVINCE_CESSION_MIN_WARSCORE
    return float(payload.get("province_cession_min_warscore", PROVINCE_CESSION_MIN_WARSCORE))


PEACE_TERMS: dict[str, dict[str, Any]] = load_peace_terms()
PROVINCE_CESSION_MIN_WARSCORE = _load_province_cession_gate()

__all__ = [
    "ACCEPTANCE_ACCEPT_THRESHOLD",
    "BUDGET_EXHAUSTION_BASE",
    "BUDGET_EXHAUSTION_SPAN",
    "BUDGET_MAX",
    "BUDGET_MIN",
    "BUDGET_MODIFIER_MAX",
    "BUDGET_MODIFIER_MIN",
    "BUDGET_SUPPLY_BASE",
    "BUDGET_SUPPLY_SPAN",
    "BUDGET_SVM_BASE",
    "BUDGET_SVM_SPAN",
    "BUDGET_TURN_CAP",
    "BUDGET_TURN_WEIGHT",
    "BUDGET_WARSCORE_WEIGHT",
    "DEFAULT_TRUCE_TURNS",
    "DISARMAMENT_TRUCE_TURNS",
    "PEACE_TERMS",
    "PEACE_TERMS_PATH",
    "PROVINCE_CESSION_MIN_WARSCORE",
    "PROVINCE_TERM_ID",
    "TERM_ALIASES",
    "apply_proposal",
    "budget_for",
    "conference_for",
    "enemy_code_for",
    "evaluate_proposal",
    "load_peace_terms",
    "open_conference",
    "peace_options_for_war",
    "price_province",
    "price_term",
    "proposer_side",
    "serialize_conference",
    "valid_provinces_for_war",
]


# --------------------------------------------------------------------------- #
# 鸭子类型工具
# --------------------------------------------------------------------------- #


def _field(obj: Any, key: str, default: Any = None) -> Any:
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
    return dict(value) if isinstance(value, Mapping) else {}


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


def _player_code(state: Any) -> str:
    config = _as_mapping(_field(state, "config", {}))
    return str(config.get("player_country") or "PLAYER")


def _provinces(state: Any) -> dict[str, Any]:
    provinces = _field(state, "provinces", None)
    return provinces if isinstance(provinces, dict) else {}


def _subjects(state: Any) -> dict[str, Any] | None:
    subjects = _field(state, "subjects", None)
    return subjects if isinstance(subjects, dict) else None


def _colonies(state: Any) -> dict[str, Any] | None:
    colonies = _field(state, "colonies", None)
    return colonies if isinstance(colonies, dict) else None


def _conference_store(state: Any) -> dict[str, Any]:
    store = _field(state, "peace_conference", None)
    if isinstance(store, dict):
        return store
    fresh: dict[str, Any] = {}
    _set_field(state, "peace_conference", fresh)
    return fresh


def _metric_delta(state: Any, key: str, delta: float) -> None:
    metrics = _field(state, "metrics", None)
    if not isinstance(metrics, MutableMapping):
        return
    metrics[key] = round(_clamp(_as_float(metrics.get(key), 50.0) + float(delta), 0.0, 100.0), 2)


def _adjust_cinc(state: Any, code: str, multiplier: float) -> None:
    """按系数削减政体国力（玩家走 config.player_cinc + 全部容器）。"""
    touched = False
    for container in ("polities", "countries", "map_states", "minor_states"):
        table = _field(state, container, None)
        if not isinstance(table, Mapping):
            continue
        entry = table.get(code)
        if isinstance(entry, MutableMapping) and "cinc" in entry:
            entry["cinc"] = round(max(0.015, _as_float(entry.get("cinc"), 0.05) * float(multiplier)), 4)
            touched = True
    for neighbor in _as_list(_field(state, "neighbors", [])):
        if isinstance(neighbor, MutableMapping) and str(neighbor.get("code")) == code and "cinc" in neighbor:
            neighbor["cinc"] = round(
                max(0.015, _as_float(neighbor.get("cinc"), 0.05) * float(multiplier)), 4
            )
            touched = True
    config = _field(state, "config", None)
    if code == _player_code(state) and isinstance(config, MutableMapping) and "player_cinc" in config:
        config["player_cinc"] = round(
            max(0.015, _as_float(config.get("player_cinc"), 0.05) * float(multiplier)), 4
        )
        touched = True
    if not touched:  # 无国力字段时仍写入容器，保证幂等
        for container in ("countries", "polities"):
            table = _field(state, container, None)
            if isinstance(table, dict) and isinstance(table.get(code), dict):
                table[code].setdefault("cinc", 0.05)


def _set_relation(state: Any, a: str, b: str, value: float) -> None:
    if a == b:
        return
    matrix = _field(state, "relations", None)
    if not isinstance(matrix, dict):
        matrix = {}
        _set_field(state, "relations", matrix)
    matrix.setdefault(a, {})[b] = round(float(value), 2)
    matrix.setdefault(b, {})[a] = round(float(value), 2)
    if b == _player_code(state):
        for neighbor in _as_list(_field(state, "neighbors", [])):
            if isinstance(neighbor, MutableMapping) and str(neighbor.get("code")) == a:
                neighbor["relation"] = round(float(value), 2)


def _relation(state: Any, a: str, b: str) -> float:
    matrix = _field(state, "relations", None)
    if isinstance(matrix, Mapping):
        row = matrix.get(a)
        if isinstance(row, Mapping) and b in row:
            return _as_float(row.get(b), 0.0)
        reverse = matrix.get(b)
        if isinstance(reverse, Mapping) and a in reverse:
            return _as_float(reverse.get(a), 0.0)
    return 0.0


def _display_name(state: Any, code: str) -> str:
    for container in ("polities", "countries", "map_states", "minor_states"):
        table = _field(state, container, None)
        if isinstance(table, Mapping):
            entry = table.get(code)
            if isinstance(entry, Mapping):
                name = entry.get("display_name") or entry.get("name")
                if name:
                    return str(name)
    for neighbor in _as_list(_field(state, "neighbors", [])):
        if isinstance(neighbor, Mapping) and str(neighbor.get("code")) == code:
            return str(neighbor.get("display_name") or neighbor.get("name") or code)
    return str(code)


# --------------------------------------------------------------------------- #
# 阵营辅助
# --------------------------------------------------------------------------- #


def _resolve_side(war: Mapping[str, Any], side: Any) -> str:
    """把 ``"attackers"`` / ``"defenders"`` / 政体码统一解析成阵营键。"""
    key = str(side or "").strip()
    if key in (SIDE_ATTACKERS, SIDE_DEFENDERS):
        return key
    resolved = war_side_of(war, key)
    return resolved or SIDE_ATTACKERS


def proposer_side(war: Mapping[str, Any], proposer: str | None = None) -> str:
    return _resolve_side(war, proposer or "")


def enemy_code_for(war: Mapping[str, Any], proposer: str | None = None) -> str:
    """会议中的「敌国」= 对方阵营首席政体。"""
    side = proposer_side(war, proposer)
    enemies = side_codes(war, other_side(side))
    return enemies[0] if enemies else ""


def side_warscore(war: Mapping[str, Any], side: Any) -> float:
    return side_mean(war, "warscore", _resolve_side(war, side), 0.0)


# --------------------------------------------------------------------------- #
# 预算
# --------------------------------------------------------------------------- #


def budget_for(war: Mapping[str, Any], side: Any = SIDE_ATTACKERS) -> float:
    """会议预算：战分差 / 回合数为主基准，其余指标只做温和倍率修正。

    ``base = warscore_advantage·1.0 + min(turn_count, 8)·2.5``（``base ≤ 0`` 时预算为 0），
    其中 ``warscore_advantage = warscore[proposer_side] - warscore[enemy_side]``；
    修正倍率（各项均限制在合理区间，乘积再 clamp 到 ``[0.75, 1.25]``）：

    * 我方 SVM 胜率：``0.85 + 0.30 · svm_win_rate``（0→0.85，1→1.15）
    * 敌方厌战度：``0.85 + 0.25 · enemy_exhaustion / 100``（0→0.85，100→1.10）
    * 敌方补给：``1.10 - 0.20 · enemy_supply / 100``（100→0.90，0→1.10）

    最终结果 clamp 到 ``[0, 200]``。
    """
    side_key = _resolve_side(war, side)
    enemy_key = other_side(side_key)
    own_ws = _clamp(side_mean(war, "warscore", side_key, 0.0), -100.0, 100.0)
    enemy_ws = _clamp(side_mean(war, "warscore", enemy_key, 0.0), -100.0, 100.0)
    advantage = own_ws - enemy_ws
    turn_count = min(_as_int(war.get("turn_count"), 0), BUDGET_TURN_CAP)
    enemy_exhaustion = _clamp(side_mean(war, "war_exhaustion", enemy_key, 0.0), 0.0, 100.0)
    enemy_supply = _clamp(side_mean(war, "supply", enemy_key, 80.0), 0.0, 100.0)
    svm_win_rate = _clamp(side_mean(war, "svm_win_rate", side_key, 0.5), 0.0, 1.0)
    base = advantage * BUDGET_WARSCORE_WEIGHT + turn_count * BUDGET_TURN_WEIGHT
    if base <= 0.0:
        return float(BUDGET_MIN)
    svm_modifier = BUDGET_SVM_BASE + BUDGET_SVM_SPAN * svm_win_rate
    exhaustion_modifier = BUDGET_EXHAUSTION_BASE + BUDGET_EXHAUSTION_SPAN * (enemy_exhaustion / 100.0)
    supply_modifier = BUDGET_SUPPLY_BASE + BUDGET_SUPPLY_SPAN * (enemy_supply / 100.0)
    modifier = _clamp(
        svm_modifier * exhaustion_modifier * supply_modifier,
        BUDGET_MODIFIER_MIN,
        BUDGET_MODIFIER_MAX,
    )
    raw = base * modifier
    return round(_clamp(raw, BUDGET_MIN, BUDGET_MAX), 2)


# --------------------------------------------------------------------------- #
# 定价
# --------------------------------------------------------------------------- #


def price_province(
    state: Any,
    province: Any,
    enemy_code: str | None = None,
    *,
    proposer: str | None = None,
) -> dict[str, Any]:
    """省份定价。

    ``base = 4 + development·0.16 + manpower·0.08``；敌国核心 ×1.6、殖民地 ×0.6、
    已被发起方占领 ×0.8（多因子相乘）。
    """
    provinces = _provinces(state)
    province_id = ""
    record: dict[str, Any] = {}
    if isinstance(province, Mapping):
        record = dict(province)
        province_id = str(record.get("province_id") or record.get("id") or "")
    elif province is not None:
        province_id = str(province)
    if province_id and province_id in provinces and isinstance(provinces[province_id], Mapping):
        merged = dict(provinces[province_id])
        merged.update(record)
        record = merged
    proposer_code = str(proposer or _player_code(state))
    owner_id = str(record.get("owner_id") or "")
    enemy = str(enemy_code or owner_id)
    core_ids = {str(item) for item in _as_list(record.get("core_ids"))}
    development = _as_float(record.get("development"), 0.0)
    manpower = _as_float(record.get("manpower"), 0.0)
    controller_id = str(record.get("controller_id") or owner_id)
    is_core_of_enemy = bool(enemy) and enemy in core_ids
    colonial_owner = str(record.get("colonial_owner") or "")
    is_colonial = bool(record.get("is_colonial")) or bool(
        colonial_owner and enemy and colonial_owner == enemy
    )
    occupied_by_proposer = bool(proposer_code) and controller_id == proposer_code and controller_id != owner_id

    price = (
        PROVINCE_BASE_PRICE
        + development * PROVINCE_DEVELOPMENT_WEIGHT
        + manpower * PROVINCE_MANPOWER_WEIGHT
    )
    if is_core_of_enemy:
        price *= PROVINCE_CORE_MULTIPLIER
    if is_colonial:
        price *= PROVINCE_COLONIAL_MULTIPLIER
    if occupied_by_proposer:
        price *= PROVINCE_OCCUPIED_MULTIPLIER
    return {
        "province_id": province_id,
        "display_name": str(record.get("display_name") or record.get("name") or province_id),
        "owner_id": owner_id,
        "enemy_code": enemy,
        "price": round(price, 2),
        "occupied_by_proposer": occupied_by_proposer,
        "is_core_of_enemy": is_core_of_enemy,
        "is_colonial": is_colonial,
    }


def _resolve_term(term_id: str) -> str:
    key = str(term_id or "").strip()
    return TERM_ALIASES.get(key, key)


def price_term(
    term_id: str,
    state: Any,
    war: Mapping[str, Any],
    side: Any = None,
) -> dict[str, Any]:
    """条款固定价 + 战分门槛可用性（可叠加）。"""
    raw_id = str(term_id or "").strip()
    resolved = _resolve_term(raw_id)
    side_key = _resolve_side(war, side if side is not None else "")
    warscore = side_mean(war, "warscore", side_key, 0.0)
    if resolved == PROVINCE_TERM_ID:
        available = warscore >= PROVINCE_CESSION_MIN_WARSCORE
        return {
            "term_id": resolved,
            "label": "割让省份",
            "price": 0.0,
            "available": available,
            "min_warscore": PROVINCE_CESSION_MIN_WARSCORE,
            "reason": None
            if available
            else f"需战分 ≥ +{PROVINCE_CESSION_MIN_WARSCORE:.0f}%",
            "description": "按省份逐项计价的领土割让（价格见 province_prices）。",
            "effect_summary": "省份易主（1 省起）",
            "historical_note": "1815 维也纳会议、1919 凡尔赛条约均以省份为单位重划边界。",
            "kind": "territory",
        }
    term = PEACE_TERMS.get(resolved)
    if term is None:
        return {
            "term_id": resolved,
            "label": resolved,
            "price": None,
            "available": False,
            "min_warscore": None,
            "reason": "未知条款",
            "description": "",
            "effect_summary": "",
            "historical_note": "",
            "kind": "unknown",
        }
    min_warscore = _as_float(term.get("min_warscore"), 0.0)
    if str(resolved) == "humiliate_concede":
        available = warscore <= min_warscore
        reason = None if available else f"仅在战分 ≤ {min_warscore:+.0f}% 时可割地求和"
    elif str(resolved) == "white_peace":
        available = True
        reason = None
    else:
        available = warscore >= min_warscore
        reason = None if available else f"需战分 ≥ +{min_warscore:.0f}%"
    return {
        "term_id": str(resolved),
        "label": str(term.get("label") or resolved),
        "price": float(term.get("cost", 0.0)),
        "available": bool(available),
        "min_warscore": min_warscore,
        "reason": reason,
        "description": str(term.get("description") or ""),
        "effect_summary": str(term.get("effect_summary") or ""),
        "historical_note": str(term.get("historical_note") or ""),
        "kind": str(term.get("kind") or "diplomacy"),
    }


def peace_options_for_war(
    state: Any, war: Mapping[str, Any], side: Any = None
) -> list[dict[str, Any]]:
    """前端 / 旧引擎可用的条款清单（含伪条款 ``cede_territory``）。"""
    side_key = _resolve_side(war, side if side is not None else "")
    options: list[dict[str, Any]] = []
    for term_id in PEACE_TERMS:
        priced = price_term(term_id, state, war, side_key)
        options.append(
            {
                "id": priced["term_id"],
                "label": priced["label"],
                "cost": priced["price"],
                "description": priced["description"],
                "available": priced["available"],
                "reason": priced["reason"],
                "effect_summary": priced["effect_summary"],
                "historical_note": priced["historical_note"],
            }
        )
    cession = price_term(PROVINCE_TERM_ID, state, war, side_key)
    options.insert(
        4,
        {
            "id": PROVINCE_TERM_ID,
            "label": cession["label"],
            "cost": 0.0,
            "description": cession["description"],
            "available": cession["available"],
            "reason": cession["reason"],
            "effect_summary": cession["effect_summary"],
            "historical_note": cession["historical_note"],
        },
    )
    return options


def valid_provinces_for_war(
    state: Any, war: Mapping[str, Any], proposer: str | None = None, *, limit: int = 12
) -> list[str]:
    """会议可索取省份池：已占领省 → 争议省 → 敌方全部省份（去重、限量）。"""
    proposer_code = str(proposer or _player_code(state))
    side_key = proposer_side(war, proposer_code)
    enemy_side = other_side(side_key)
    enemies = set(side_codes(war, enemy_side))
    provinces = _provinces(state)
    if not provinces:
        return [str(pid) for pid in _as_list(war.get("contested_provinces"))][:limit]

    occupied = _as_mapping(war.get("provinces_occupied"))
    ordered: list[str] = []
    for pid, occupier in occupied.items():
        if str(occupier) == proposer_code:
            ordered.append(str(pid))
    for pid in _as_list(war.get("contested_provinces")):
        if str(pid) not in ordered:
            ordered.append(str(pid))
    for pid, entry in provinces.items():
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("owner_id") or "") in enemies and str(pid) not in ordered:
            ordered.append(str(pid))
    return [pid for pid in ordered if pid in provinces][:limit]


# --------------------------------------------------------------------------- #
# 会议
# --------------------------------------------------------------------------- #


def open_conference(state: Any, war_id: str, proposer: str | None = None) -> dict[str, Any] | None:
    """开启（或重置）一场和谈会议，返回 §5.3 契约的 ``Conference`` dict。"""
    war = wars.get_war(state, war_id)
    if war is None:
        return None
    proposer_code = str(proposer or _player_code(state))
    side_key = proposer_side(war, proposer_code)
    enemy = enemy_code_for(war, proposer_code)
    candidates = valid_provinces_for_war(state, war, proposer_code)
    province_prices = {
        pid: price_province(state, pid, enemy, proposer=proposer_code)["price"] for pid in candidates
    }
    term_prices = {
        term_id: float(price_term(term_id, state, war, side_key)["price"] or 0.0)
        for term_id in PEACE_TERMS
    }
    term_prices[PROVINCE_TERM_ID] = 0.0
    conference = {
        "war_id": str(war_id),
        "proposer": proposer_code,
        "side": side_key,
        "enemy_code": enemy,
        "budget": budget_for(war, side_key),
        "spent": 0.0,
        "selected_provinces": [],
        "selected_terms": [],
        "province_prices": province_prices,
        "term_prices": term_prices,
        "enemy_acceptance": 0.0,
        "will_accept": False,
        "refusal_reason": "",
        "rounds": 0,
        "status": str(war.get("status") or WAR_STATUS_ACTIVE),
        "updated_turn": _as_int(_field(state, "current_turn", 0), 0),
    }
    _conference_store(state)[str(war_id)] = conference
    return conference


def conference_for(state: Any, war_id: str) -> dict[str, Any] | None:
    return _as_mapping(_field(state, "peace_conference", {})).get(str(war_id)) or None


def evaluate_proposal(
    state: Any,
    war_id: str,
    selected_provinces: Any = None,
    selected_terms: Any = None,
    *,
    proposer: str | None = None,
) -> dict[str, Any]:
    """按当前选择重算 ``spent`` / ``enemy_acceptance`` / ``will_accept``（写入会议）。"""
    war = wars.get_war(state, war_id)
    conference = conference_for(state, war_id)
    if war is None or conference is None:
        conference = open_conference(state, war_id, proposer)
    if war is None or conference is None:
        return {
            "war_id": str(war_id),
            "budget": 0.0,
            "spent": 0.0,
            "enemy_acceptance": 0.0,
            "will_accept": False,
            "refusal_reason": "no_active_war",
            "selected_provinces": [],
            "selected_terms": [],
            "province_prices": {},
            "term_prices": {},
            "rounds": 0,
        }

    side_key = str(conference.get("side") or proposer_side(war, proposer))
    proposer_code = str(conference.get("proposer") or proposer or _player_code(state))
    enemy = str(conference.get("enemy_code") or enemy_code_for(war, proposer_code))
    provinces_sel = [str(pid) for pid in _as_list(selected_provinces)]
    terms_sel = [str(_resolve_term(item)) for item in _as_list(selected_terms)]
    terms_sel = list(dict.fromkeys(terms_sel))

    province_prices: dict[str, float] = {}
    for pid in provinces_sel:
        province_prices[pid] = price_province(state, pid, enemy, proposer=proposer_code)["price"]
    term_prices: dict[str, float] = {}
    for term_id in terms_sel:
        priced = price_term(term_id, state, war, side_key)
        term_prices[term_id] = float(priced["price"] or 0.0)

    spent = round(sum(province_prices.values()) + sum(term_prices.values()), 2)
    budget = budget_for(war, side_key)
    enemy_key = other_side(side_key)
    enemy_exhaustion = side_mean(war, "war_exhaustion", enemy_key, 0.0)
    enemy_morale = side_mean(war, "morale", enemy_key, 0.0)
    acceptance = round(
        _clamp(
            ACCEPTANCE_BASE
            + (budget - spent) * ACCEPTANCE_BUDGET_WEIGHT
            + enemy_exhaustion * ACCEPTANCE_EXHAUSTION_WEIGHT
            - enemy_morale * ACCEPTANCE_MORALE_WEIGHT,
            0.0,
            100.0,
        ),
        2,
    )
    will_accept = bool(spent <= budget and acceptance >= ACCEPTANCE_ACCEPT_THRESHOLD)
    if will_accept:
        refusal_reason = ""
    elif spent > budget:
        refusal_reason = "over_budget"
    else:
        refusal_reason = "enemy_refuses"

    conference.update(
        {
            "budget": budget,
            "spent": spent,
            "selected_provinces": provinces_sel,
            "selected_terms": terms_sel,
            "province_prices": province_prices,
            "term_prices": term_prices,
            "enemy_acceptance": acceptance,
            "will_accept": will_accept,
            "refusal_reason": refusal_reason,
            "rounds": _as_int(conference.get("rounds"), 0) + 1,
            "updated_turn": _as_int(_field(state, "current_turn", 0), 0),
        }
    )
    return conference


# --------------------------------------------------------------------------- #
# 履约
# --------------------------------------------------------------------------- #


def _ceded_provinces(
    state: Any, pids: list[str], proposer: str
) -> list[dict[str, Any]]:
    transfers: list[dict[str, Any]] = []
    for pid in pids:
        transfer = wars._transfer_province(state, pid, proposer)  # noqa: SLF001 - 同一交付包内部协作
        if transfer:
            transfers.append(transfer)
    return transfers


def _release_subjects(state: Any, enemy: str, applied: dict[str, Any]) -> list[str]:
    subjects = _subjects(state)
    if not subjects:
        applied["skipped"].append("release_subject:no_subjects")
        return []
    released: list[str] = []
    for code, subject in list(subjects.items()):
        if not isinstance(subject, MutableMapping):
            continue
        overlord = str(subject.get("overlord") or "")
        if overlord != enemy:
            continue
        subject["overlord"] = None
        subject["type"] = None
        subject["loyalty"] = round(min(100.0, _as_float(subject.get("loyalty"), 50.0) + 20.0), 1)
        history = subject.get("history")
        if isinstance(history, list):
            history.append(f"turn{_as_int(_field(state, 'current_turn', 0), 0)}: 和约释放")
        released.append(str(code))
    if not released:
        applied["skipped"].append("release_subject:no_enemy_subject")
    return released


def _cede_colony(state: Any, enemy: str, proposer: str, applied: dict[str, Any]) -> str | None:
    colonies = _colonies(state)
    if not colonies:
        applied["skipped"].append("cede_colony:no_colonies")
        return None
    for colony_id, colony in colonies.items():
        if not isinstance(colony, MutableMapping):
            continue
        if str(colony.get("owner") or "") != enemy:
            continue
        colony["owner"] = proposer
        colony["active"] = True
        colony["loyalty"] = round(max(20.0, _as_float(colony.get("loyalty"), 50.0) - 25.0), 1)
        history = colony.get("history")
        if isinstance(history, list):
            history.append(f"turn{_as_int(_field(state, 'current_turn', 0), 0)}: 割让给{proposer}")
        _sync_colony_provinces(state, colony_id, proposer)
        return str(colony_id)
    applied["skipped"].append("cede_colony:no_enemy_colony")
    return None


def _sync_colony_provinces(state: Any, colony_id: str, proposer: str) -> None:
    colonies = _colonies(state)
    if not colonies:
        return
    colony = colonies.get(colony_id)
    if not isinstance(colony, Mapping):
        return
    provinces = _provinces(state)
    for pid in _as_list(colony.get("provinces")):
        province = provinces.get(str(pid))
        if isinstance(province, dict):
            province["owner_id"] = proposer
            province["controller_id"] = proposer
            cores = province.get("core_ids")
            if isinstance(cores, list) and proposer not in cores:
                cores.append(proposer)


def _puppet(state: Any, enemy: str, proposer: str, applied: dict[str, Any]) -> None:
    subjects = _subjects(state)
    if subjects is None:
        # 无属国系统 → 降级为强迫裁军 + 关系 -60
        _adjust_cinc(state, enemy, 0.86)
        _metric_delta(state, "diplomacy", 6.0)
        relation = _relation(state, enemy, proposer)
        _set_relation(state, enemy, proposer, relation - 60.0)
        applied["degraded"].append("puppet:force_disarmament")
        applied["notes"].append("傀儡化降级为强迫裁军 + 关系 -60（无 state.subjects）")
        return
    enemy_provinces: list[str] = []
    provinces = _provinces(state)
    for pid, entry in provinces.items():
        if isinstance(entry, Mapping) and str(entry.get("owner_id") or "") == enemy:
            enemy_provinces.append(str(pid))
    subjects[enemy] = {
        "code": enemy,
        "display_name": _display_name(state, enemy),
        "overlord": proposer,
        "type": "vassal",
        "loyalty": 45.0,
        "tribute_rate": 30.0,
        "created_turn": _as_int(_field(state, "current_turn", 0), 0),
        "integration_progress": 0.0,
        "troops_available": True,
        "garrison": 0.0,
        "provinces": enemy_provinces,
        "history": [f"turn{_as_int(_field(state, 'current_turn', 0), 0)}: 被{proposer}傀儡化"],
    }
    for container in ("countries", "polities", "map_states", "minor_states"):
        table = _field(state, container, None)
        if isinstance(table, Mapping):
            entry = table.get(enemy)
            if isinstance(entry, MutableMapping):
                entry["status_to_player"] = "vassal"
                entry["sovereign_of"] = proposer
                entry["subject_type"] = "vassal"
    applied["notes"].append(f"{_display_name(state, enemy)} 成为附庸")


def _sync_subject_status(state: Any) -> None:
    """停战状态写入后，把仍是属国的政体的 ``status_to_player`` 改回属国类型。"""
    subjects = _subjects(state)
    if not subjects:
        return
    for code, subject in subjects.items():
        if not isinstance(subject, Mapping):
            continue
        overlord = subject.get("overlord")
        if not overlord:
            continue
        label = str(subject.get("type") or "vassal")
        for entry in wars._each_polity_entry(state, str(code)):  # noqa: SLF001
            entry["status_to_player"] = label
            entry["sovereign_of"] = str(overlord)


def apply_proposal(
    state: Any,
    war_id: str,
    proposal: Any = None,
    *,
    dispatches: list[dict[str, Any]] | None = None,
    truce_turns: int | None = None,
) -> dict[str, Any]:
    """履约：超预算 → 敌国拒绝且 **不改任何 state**；通过 → 逐条执行并结束战争。"""
    war = wars.get_war(state, war_id)
    spec = _as_mapping(proposal)
    if war is None:
        return {
            "success": False,
            "war_id": str(war_id),
            "refusal_reason": "no_active_war",
            "war_continues": True,
        }
    if str(war.get("status")) != WAR_STATUS_ACTIVE:
        return {
            "success": False,
            "war_id": str(war_id),
            "refusal_reason": "war_already_ended",
            "war_continues": False,
        }

    conference = conference_for(state, war_id) or {}
    proposer = str(spec.get("proposer") or conference.get("proposer") or _player_code(state))
    side_key = _resolve_side(war, spec.get("side") or conference.get("side") or proposer)
    enemy_key = other_side(side_key)
    enemy = enemy_code_for(war, proposer)
    selected_provinces = [str(pid) for pid in _as_list(spec.get("selected_provinces") or conference.get("selected_provinces"))]
    selected_terms = [
        _resolve_term(item)
        for item in _as_list(spec.get("selected_terms") or conference.get("selected_terms"))
    ]
    selected_terms = list(dict.fromkeys(selected_terms))

    # —— 定价（纯读取，不改 state）——
    province_prices = {
        pid: price_province(state, pid, enemy, proposer=proposer)["price"]
        for pid in selected_provinces
    }
    term_prices = {
        term_id: float(price_term(term_id, state, war, side_key)["price"] or 0.0)
        for term_id in selected_terms
    }
    spent = round(sum(province_prices.values()) + sum(term_prices.values()), 2)
    budget = budget_for(war, side_key)
    if spent > budget:
        result = {
            "success": False,
            "war_id": str(war_id),
            "refusal_reason": "over_budget",
            "war_continues": True,
            "spent": spent,
            "budget": budget,
            "shortfall": round(spent - budget, 2),
            "selected_provinces": selected_provinces,
            "selected_terms": selected_terms,
            "province_transfers": [],
        }
        return result

    # —— 履约 ——
    applied: dict[str, Any] = {
        "terms": [],
        "provinces": [],
        "skipped": [],
        "degraded": [],
        "notes": [],
        "released_subjects": [],
        "ceded_colony": None,
    }
    transfers = _ceded_provinces(state, selected_provinces, proposer)
    applied["provinces"] = [item["province_id"] for item in transfers]
    # 割省后同步殖民地成员：省份已异主者移出原殖民地，空殖民地标记 inactive。
    subjects_module.prune_colony_membership(state)
    budget_share = min(1.0, spent / budget) if budget > 0 else 1.0
    effective_truce = int(truce_turns if truce_turns is not None else DEFAULT_TRUCE_TURNS)

    for term_id in selected_terms:
        priced = price_term(term_id, state, war, side_key)
        if not priced["available"]:
            applied["skipped"].append(f"{term_id}:{priced['reason']}")
            continue
        if term_id == "war_reparations":
            gain = round(8.0 * budget_share, 2)
            wars._apply_economy(state, proposer, gain)  # noqa: SLF001
            _adjust_cinc(state, enemy, 0.94)
            applied["notes"].append(f"战争赔款：经济 +{gain:.1f}")
        elif term_id == "force_disarmament":
            _adjust_cinc(state, enemy, 0.86)
            _metric_delta(state, "diplomacy", 6.0)
            effective_truce = max(effective_truce, DISARMAMENT_TRUCE_TURNS)
            applied["notes"].append("强迫裁军：敌国力 -14%、外交 +6，停战 6 回合")
        elif term_id == "release_subject":
            released = _release_subjects(state, enemy, applied)
            applied["released_subjects"] = released
            if released:
                _metric_delta(state, "diplomacy", 9.0)
                _metric_delta(state, "society", 4.0)
                applied["notes"].append(f"释放属国：{'、'.join(released)}")
        elif term_id == "puppet":
            _puppet(state, enemy, proposer, applied)
        elif term_id == "cede_colony":
            colony_id = _cede_colony(state, enemy, proposer, applied)
            applied["ceded_colony"] = colony_id
            if colony_id:
                applied["notes"].append(f"殖民地易主：{colony_id}")
        elif term_id == "humiliate_concede":
            _metric_delta(state, "economy", -8.0)
            _metric_delta(state, "diplomacy", -6.0)
            relation = _relation(state, enemy, proposer)
            _set_relation(state, enemy, proposer, relation - 35.0)
            ceded = wars.cede_border_provinces(state, proposer, enemy, count=2)
            applied["provinces"].extend(ceded)
            for pid in ceded:
                transfers.append({"province_id": str(pid), "from": proposer, "to": enemy})
            applied["notes"].append(f"屈辱割地求和：割让 {len(ceded)} 省，经济 -8、外交 -6、关系 -35")
        elif term_id == "white_peace":
            _metric_delta(state, "society", 2.0)
            effective_truce = int(truce_turns if truce_turns is not None else DEFAULT_TRUCE_TURNS)
            applied["notes"].append("白色和平：社会 +2，恢复全部占领")
        applied["terms"].append(term_id)

    winner = enemy if "humiliate_concede" in selected_terms else proposer
    outcome = {
        "winner": winner,
        "terms": selected_terms or ["white_peace"],
        "reason": spec.get("reason") or "conference",
    }
    settlement = wars.end_war(
        state,
        war_id,
        outcome,
        winner=winner,
        province_transfers=transfers,
        truce_turns=effective_truce,
        dispatches=dispatches,
        reason="conference",
    )
    # 条款（割让殖民地/屈辱割地）与战争结算均可能改省份归属，最终再修剪一次。
    subjects_module.prune_colony_membership(state)
    _sync_subject_status(state)

    updated = conference_for(state, war_id) or {}
    if updated:
        updated.update(
            {
                "budget": budget,
                "spent": spent,
                "selected_provinces": selected_provinces,
                "selected_terms": selected_terms,
                "province_prices": province_prices,
                "term_prices": term_prices,
                "enemy_acceptance": max(
                    ACCEPTANCE_ACCEPT_THRESHOLD, _as_float(updated.get("enemy_acceptance"), ACCEPTANCE_ACCEPT_THRESHOLD)
                ),
                "will_accept": True,
                "refusal_reason": "",
                "rounds": _as_int(updated.get("rounds"), 0) + 1,
                "status": str(war.get("status")),
                "updated_turn": _as_int(_field(state, "current_turn", 0), 0),
            }
        )

    return {
        "success": True,
        "war_id": str(war_id),
        "outcome": outcome,
        "proposer": proposer,
        "enemy_code": enemy,
        "spent": spent,
        "budget": budget,
        "remaining": round(budget - spent, 2),
        "applied": applied,
        "province_transfers": transfers,
        "truce_until_turn": settlement.get("truce_until_turn"),
        "truce_turns": effective_truce,
        "war_continues": False,
        "settlement": settlement,
        "conference": updated,
    }


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #


def serialize_conference(state: Any, war_id: str) -> dict[str, Any]:
    """前端可渲染的会议视图：会议状态 + 条款目录 + 可选省份价目。"""
    war = wars.get_war(state, war_id)
    conference = conference_for(state, war_id)
    if war is None:
        return {"war_id": str(war_id), "status": "missing", "conference": conference, "terms": [], "provinces": []}
    if conference is None:
        conference = open_conference(state, war_id) or {}
    side_key = str(conference.get("side") or proposer_side(war))
    proposer = str(conference.get("proposer") or _player_code(state))
    enemy = str(conference.get("enemy_code") or enemy_code_for(war, proposer))
    # 会议在宣战/首次打开时创建，但战争分数、厌战与补给会随回合推进：
    # 序列化必须返回**实时预算**，不能展示创建时的旧快照（旧快照会让高战分玩家只看到 3.4）。
    budget = budget_for(war, side_key)
    spent = _as_float(conference.get("spent"), 0.0)
    province_entries = []
    for pid in valid_provinces_for_war(state, war, proposer):
        priced = price_province(state, pid, enemy, proposer=proposer)
        priced["selected"] = pid in _as_list(conference.get("selected_provinces"))
        province_entries.append(priced)
    snapshot = copy.deepcopy(conference)
    snapshot["budget"] = budget
    return {
        "war_id": str(war_id),
        "status": str(war.get("status") or WAR_STATUS_ACTIVE),
        "conference": snapshot,
        "budget": budget,
        "spent": spent,
        "remaining": round(budget - spent, 2),
        "shortfall": round(max(0.0, spent - budget), 2),
        "warscore": dict(_as_mapping(war.get("warscore"))),
        "turn_count": _as_int(war.get("turn_count"), 0),
        "terms": peace_options_for_war(state, war, side_key),
        "provinces": province_entries,
        "enemy_acceptance": _as_float(conference.get("enemy_acceptance"), 0.0),
        "will_accept": bool(conference.get("will_accept")),
        "refusal_reason": str(conference.get("refusal_reason") or ""),
    }
