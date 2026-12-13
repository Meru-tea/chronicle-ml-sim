"""政体注册表（v3 契约 §3）。

单一真相源：`state.polities: dict[str, Polity]`。由
`countries ∪ minor_states` 按 `code_aliases` 双向别名去重合并而成，
`state.countries` / `state.neighbors` / `state.minor_states` 都是它的投影。

设计约束：
* 只依赖标准库与鸭子类型（`:func:`_field` / :func:`_as_mapping`），
  **不 import engine / event_engine**，避免循环依赖；
* 返回的政体字典同时携带 v3 字段与既有兼容键（`id` / `relation` / `status`），
  因此 `state.countries` 的旧读取方（事件引擎 / 背景国 FSM / 前端）无需改造；
* `tier` 收敛为 ``great | regional | minor | organization | aggregate``，
  `kind` 取值 ``state | organization | hre_entity | city_state``。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.state_utils import clamp

# ---------------------------------------------------------------- 枚举与常量
TIER_VALUES: tuple[str, ...] = (
    "great",
    "regional",
    "minor",
    "organization",
    "aggregate",
)
KIND_VALUES: tuple[str, ...] = ("state", "organization", "hre_entity", "city_state")
# 可拥有省份、可被宣战 / 占领的政体类型
TERRITORIAL_KINDS: tuple[str, ...] = ("state", "hre_entity", "city_state")
# 非领土实体：可谈判但不可宣战、不可占领
NON_TERRITORIAL_KINDS: tuple[str, ...] = ("organization",)

# 旧 tier -> 新 tier（`background` / `non_territorial` / `major` 全部删除）
LEGACY_TIER_MAP: dict[str, str] = {
    "great": "great",
    "major": "great",
    "emperor": "great",
    "regional": "regional",
    "background": "regional",
    "minor": "minor",
    "organization": "organization",
    "non_territorial": "organization",
    "aggregate": "aggregate",
}

METRIC_KEYS: tuple[str, ...] = ("economy", "military", "society", "diplomacy")
AI_PROFILE_KEYS: tuple[str, ...] = ("aggression", "risk_aversion", "trade_bias")

# 外交点数：每回合 +3，上限 12，可累计（§3.3）
DIPLOMACY_POINTS_PER_TURN = 3
DIPLOMACY_POINTS_CAP = 12

# §3.3 动作代价（配置层 `diplomacy_actions` 缺失这些键时由引擎回落到本表）
DIPLOMACY_ACTION_COSTS_V3: dict[str, int] = {
    "improve_relations": 1,
    "alliance": 2,
    "trade_pact": 1,
    "non_aggression_pact": 1,
    "deterrence": 1,
    "declare_war": 2,
    "demand_vassalage": 3,
    "join_war": 2,
    "mediate": 2,
    "send_advisor": 1,
    "demand_tribute": 1,
    "adjust_tribute": 1,
    "levy_subject_troops": 1,
    "integrate_subject": 1,
    "release_subject": 0,
    "annex_subject": 1,
    "invest_colony": 1,
    "appoint_governor": 1,
    "garrison_colony": 1,
    "cede_colony": 1,
}

# §3.3 新增动作元数据（`GET /api/era/start` 的 `era_meta.diplomacy_actions` 用）
NEW_DIPLOMACY_ACTIONS: dict[str, dict[str, Any]] = {
    "join_war": {"label": "加入战争", "cost": 2, "category": "war", "description": "以盟友身份加入一场既有战争，需同盟或关系门槛"},
    "mediate": {"label": "调停", "cost": 2, "category": "war", "description": "消耗外交点与声誉，促成交战双方白和"},
    "demand_tribute": {"label": "要求朝贡", "cost": 1, "category": "subject", "description": "向属国 / 弱国索取一次性贡金"},
    "adjust_tribute": {"label": "调整朝贡", "cost": 1, "category": "subject", "description": "上调或下调属国朝贡比例"},
    "send_advisor": {"label": "派驻顾问", "cost": 1, "category": "subject", "description": "派驻顾问提升属国忠诚"},
    "levy_subject_troops": {"label": "征召属国军队", "cost": 1, "category": "subject", "description": "征用属国驻军补充本国人力"},
    "integrate_subject": {"label": "整合属国", "cost": 1, "category": "subject", "description": "推进属国整合进度"},
    "release_subject": {"label": "释放属国", "cost": 0, "category": "subject", "description": "放弃宗主权，换取声誉"},
    "annex_subject": {"label": "废黜属国", "cost": 1, "category": "subject", "description": "强行吞并属国领土"},
    "invest_colony": {"label": "投资殖民地", "cost": 1, "category": "colony", "description": "提升殖民地投资与产出"},
    "appoint_governor": {"label": "任命总督", "cost": 1, "category": "colony", "description": "任命总督降低殖民地动荡"},
    "garrison_colony": {"label": "殖民地驻军", "cost": 1, "category": "colony", "description": "驻军镇压殖民地叛乱"},
    "suppress_independence": {"label": "镇压独立运动", "cost": 1, "category": "colony", "description": "压制殖民地独立进度"},
    "cede_colony": {"label": "割让殖民地", "cost": 1, "category": "colony", "description": "在和谈中割让殖民地"},
}


# ---------------------------------------------------------------- 动作成本真源
# 属国 / 殖民地动作的**唯一真相源**是 `backend.subjects` 的 `SUBJECT_ACTIONS` /
# `COLONY_ACTIONS`。本模块只做别名归一与透传，避免两处成本各自漂移
# （历史上 `levy_subject_troops` = 1/0、`release_subject` = 0/1 两套值并存）。
_SUBJECT_ACTION_ALIASES: dict[str, str] = {
    "annex_subject": "depose_subject",
    "demand_tribute": "requisition_tribute",
}

#: 本模块沿用、但 `subjects` 里没有同名键的殖民地动作（保持既有成本）。
_EXTRA_COLONY_COSTS: dict[str, int] = {
    "suppress_independence": 1,
    "garrison_colony": 1,
}


def _load_subject_action_meta() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """容错导入 `subjects` 的动作元数据（循环导入 / 缺失时返回空表）。"""
    try:
        from backend.subjects import COLONY_ACTIONS, SUBJECT_ACTIONS
    except Exception:  # pragma: no cover - 仅在循环导入异常时降级
        return {}, {}
    return dict(SUBJECT_ACTIONS), dict(COLONY_ACTIONS)


def _subject_action_meta() -> dict[str, dict[str, Any]]:
    """合并属国 + 殖民地动作元数据，并注入别名键。"""
    subject_actions, colony_actions = _load_subject_action_meta()
    merged: dict[str, dict[str, Any]] = {**subject_actions, **colony_actions}
    for alias, target in _SUBJECT_ACTION_ALIASES.items():
        if target in merged:
            merged[alias] = dict(merged[target])
    for action, cost in _EXTRA_COLONY_COSTS.items():
        merged.setdefault(action, {"label": action, "cost": cost})
    return merged


def subject_action_cost(action: str, default: int | None = None) -> int | None:
    """返回 `subjects` 定义的动作成本（未定义时回退 `default`）。"""
    meta = _subject_action_meta().get(str(action))
    if isinstance(meta, Mapping):
        try:
            return int(meta.get("cost"))
        except (TypeError, ValueError):
            return default
    return default


# 用真源覆写成本表与新动作元数据里的 subject / colony 条目。
for _action, _meta in NEW_DIPLOMACY_ACTIONS.items():
    _canonical_cost = subject_action_cost(_action)
    if _canonical_cost is not None:
        _meta["cost"] = int(_canonical_cost)
        DIPLOMACY_ACTION_COSTS_V3[_action] = int(_canonical_cost)
for _action, _meta in _subject_action_meta().items():
    DIPLOMACY_ACTION_COSTS_V3.setdefault(_action, int(_meta.get("cost", 1)))


# ------------------------------------------------------------------ 基础工具
def _field(entity: Any, key: str, default: Any = None) -> Any:
    """鸭子类型取字段：支持 dict / 对象属性。"""
    if isinstance(entity, Mapping):
        return entity.get(key, default)
    return getattr(entity, key, default)


def _as_mapping(value: Any) -> dict[str, Any]:
    """把任意容器视图收敛为 dict（None / 非法类型 → 空 dict）。"""
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if isinstance(value, bool):
            return float(value)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


# 限幅统一走 `backend.state_utils.clamp`（含 NaN / ±Inf 防护）；
# 保留模块内 `_clamp` 别名，既有内部与测试调用零改动。
_clamp = clamp


def normalize_tier(value: Any, kind: str | None = None) -> str:
    """把任意历史 tier（`major` / `background` / `non_territorial`…）收敛到 v3 枚举。"""
    raw = str(value or "").strip().lower()
    if raw == "aggregate" or kind == "aggregate":
        return "aggregate"
    if kind in NON_TERRITORIAL_KINDS or raw in {"organization", "non_territorial"}:
        return "organization"
    return LEGACY_TIER_MAP.get(raw, "regional")


def infer_kind(code: str, entry: Any = None) -> str:
    """按旧 tier / HRE 标记推断 v3 `kind`。"""
    raw = str(_field(entry, "tier", "") or "").strip().lower()
    if raw == "aggregate":
        return "organization"
    if raw in {"non_territorial", "organization"}:
        return "organization"
    upper = str(code or "").strip().upper()
    if upper.startswith("HRE_"):
        return "hre_entity"
    if str(_field(entry, "hre_member", "none") or "none") == "member":
        return "hre_entity"
    return "state"


def is_territorial(polity: Any) -> bool:
    """是否可拥有省份 / 可被宣战（领土政体）。"""
    return str(_field(polity, "kind", "state")) in TERRITORIAL_KINDS


def is_state(polity: Any) -> bool:
    """契约意义上的「国家」：`kind == "state"`。"""
    return str(_field(polity, "kind", "state")) == "state"


# ------------------------------------------------------------------ 别名解析
def _normalized_aliases(code_aliases: Any) -> dict[str, str]:
    mapping = _as_mapping(code_aliases)
    return {
        str(actor).strip().upper(): str(geo).strip().upper()
        for actor, geo in mapping.items()
        if str(actor).strip() and str(geo).strip()
    }


def reverse_aliases(code_aliases: Any) -> dict[str, str]:
    """GeoJSON 码 -> 语义码（同一 geo 多 actor 时取字典序最小者，保证确定性）。"""
    reverse: dict[str, str] = {}
    for actor, geo in sorted(_normalized_aliases(code_aliases).items()):
        reverse.setdefault(geo, actor)
    return reverse


def alias_candidates(code: str, code_aliases: Any) -> list[str]:
    """返回政体码的全部等价写法（原码 / 语义码 / GeoJSON 码），按优先级排列。"""
    raw = str(code or "").strip().upper()
    if not raw:
        return []
    mapping = _normalized_aliases(code_aliases)
    reverse = reverse_aliases(mapping)
    candidates = [raw]
    for extra in (mapping.get(raw), reverse.get(raw)):
        if extra and extra not in candidates:
            candidates.append(extra)
    return candidates


def resolve_polity_code(
    polities: Mapping[str, Any], code: str, code_aliases: Any = None
) -> str | None:
    """把任意写法解析为注册表中的真实政体码；无法解析返回 ``None``。

    `test_polities.py` 用它验证 `HUN↔KINGDO`、`CAR↔CARTHA` 等别名双向可解析。
    """
    pool = _as_mapping(polities) if not isinstance(polities, Mapping) else polities
    for candidate in alias_candidates(code, code_aliases):
        if candidate in pool:
            return str(candidate)
    return None


# --------------------------------------------------------------- 政体条目构造
def _default_regime(entry: Any, fallback: str) -> str:
    return str(
        _field(entry, "regime_class")
        or _field(entry, "regime_id")
        or fallback
        or "constitutional_monarchy"
    )


def _treaty_types_for(code: str, treaties: Iterable[Any] | None) -> set[str]:
    types: set[str] = set()
    for treaty in treaties or []:
        if not isinstance(treaty, Mapping):
            continue
        parties = treaty.get("parties") or []
        if not isinstance(parties, (list, tuple, set)):
            continue
        if str(code) in {str(party) for party in parties}:
            types.add(str(treaty.get("type", "")))
    return types


def derive_status_to_player(
    relation: float,
    *,
    at_war: bool = False,
    treaty_types: Iterable[str] | None = None,
    stance: str | None = None,
) -> str:
    """把交战 / 条约 / 立场折算为对玩家状态（沿用引擎既有 status 词表）。"""
    if at_war:
        return "at_war"
    normalized_stance = str(stance or "").strip().lower()
    if normalized_stance in {"annexed", "vassal", "defending", "pressured"}:
        return normalized_stance
    types = {str(item) for item in (treaty_types or ())}
    if "alliance" in types:
        return "allied"
    if "trade" in types:
        return "trade"
    if types & {"truce", "non_aggression", "peace"}:
        return "truce"
    return "active"


def _base_polity(
    code: str,
    entry: Any,
    *,
    tier: str,
    kind: str,
    default_regime_class: str,
) -> dict[str, Any]:
    """由国家条目（或小国视图）构造完整政体字典，兼容旧字段名。"""
    entry_map = entry if isinstance(entry, Mapping) else {}
    display_name = str(
        _field(entry_map, "display_name")
        or _field(entry_map, "name")
        or code
    )
    name = str(_field(entry_map, "name") or display_name)
    metrics_raw = _as_mapping(_field(entry_map, "metrics", {}))
    metrics = {key: _as_float(metrics_raw.get(key), 50.0) for key in METRIC_KEYS}
    ai_raw = _as_mapping(_field(entry_map, "ai_profile", {}))
    ai_profile = {
        key: _as_float(ai_raw.get(key), 0.0) for key in AI_PROFILE_KEYS
    }
    regime_class = _default_regime(entry_map, default_regime_class)
    provinces = list(_field(entry_map, "provinces", []) or [])
    polity: dict[str, Any] = {
        "code": code,
        "id": code,
        "name": name,
        "display_name": display_name,
        "flag_id": str(_field(entry_map, "flag_id") or code),
        "color": str(_field(entry_map, "color") or ""),
        "tier": tier,
        "kind": kind,
        "regime_class": regime_class,
        "regime_id": str(_field(entry_map, "regime_id") or regime_class),
        "metrics": metrics,
        "stability": _as_float(_field(entry_map, "stability"), 0.0),
        "reputation": _as_float(_field(entry_map, "reputation"), 50.0),
        "cinc": _as_float(_field(entry_map, "cinc"), 0.05),
        "provinces": provinces,
        "capital_province": _field(entry_map, "capital_province"),
        "is_player": bool(_field(entry_map, "is_player", False)),
        "is_hre_emperor": bool(_field(entry_map, "is_hre_emperor", False)),
        "hre_member": str(_field(entry_map, "hre_member", "none") or "none"),
        "ai_profile": ai_profile,
        "discipline": _as_float(_field(entry_map, "discipline"), 0.55),
        "morale": _as_float(_field(entry_map, "morale"), 0.65),
        "technology": _as_float(_field(entry_map, "technology"), 50.0),
        "manpower_pool": _as_float(_field(entry_map, "manpower_pool"), 0.0),
        "standing_army": _as_float(_field(entry_map, "standing_army"), 0.0),
        "centroid": list(_field(entry_map, "centroid", [0.0, 0.0]) or [0.0, 0.0]),
        "relation_to_player": round(
            _as_float(_field(entry_map, "relation"), 0.0), 2
        ),
        "status_to_player": "active",
        "sovereign_of": None,
        "subject_type": None,
        "treaties": [],
        "truce_until_turn": int(_as_float(_field(entry_map, "truce_until_turn"), 0.0)),
        "war_risk": _as_float(_field(entry_map, "war_risk"), 0.0),
        "svm_win_rate": _as_float(_field(entry_map, "svm_win_rate"), 0.5),
        "knn_tag": str(_field(entry_map, "knn_tag") or ""),
        "cluster_id": int(_as_float(_field(entry_map, "cluster_id"), -1.0)),
        "cluster_label": str(_field(entry_map, "cluster_label") or ""),
        "gmm_score": _as_float(_field(entry_map, "gmm_score"), 0.0),
        "is_anomaly": bool(_field(entry_map, "is_anomaly", False)),
        "action_availability": dict(
            _as_mapping(_field(entry_map, "action_availability", {}))
        ),
        # —— 兼容键：旧引擎按这些名字读取邻居 / 国家条目 ——
        "relation": round(_as_float(_field(entry_map, "relation"), 0.0), 2),
        "status": str(_field(entry_map, "status", "active") or "active"),
        "diplomacy_status": str(_field(entry_map, "diplomacy_status") or "中立"),
        "historical_relations": list(
            _field(entry_map, "historical_relations", []) or []
        ),
        "war_with_player": bool(_field(entry_map, "war_with_player", False)),
    }
    # 透传国家条目独有的附加字段（treasury / 军备档案 / 扩张层元数据等）
    for key, value in entry_map.items():
        polity.setdefault(key, value)
    return polity


def _minor_tier_and_kind(code: str, minor: Any, great_codes: set[str]) -> tuple[str, str]:
    """小国条目：已属大国集合者沿用大国层级，其余一律 `minor`。"""
    if str(code).upper() in great_codes:
        return "great", "state"
    return "minor", "state"


def _initial_relation(
    code: str,
    entry: Any,
    relations: Mapping[str, Any] | None,
    player_code: str,
) -> float:
    value = None
    if isinstance(relations, Mapping):
        row = relations.get(code)
        if isinstance(row, Mapping) and player_code in row:
            value = row[player_code]
    if value is None:
        value = _field(entry, "relation", None)
    if value is None:
        value = _field(entry, "inclination", 0.0)
    return round(_as_float(value, 0.0), 2)


def build_polities(
    config: Any,
    countries: Any,
    neighbors: Any = None,
    minor_states: Any = None,
    relations: Any = None,
    code_aliases: Any = None,
    *,
    treaties: Any = None,
    great_codes: Iterable[str] | None = None,
    organization_codes: Iterable[str] | None = None,
    aggregate_codes: Iterable[str] | None = None,
    default_regime_class: str = "constitutional_monarchy",
) -> dict[str, dict[str, Any]]:
    """合并 `countries ∪ minor_states` 为唯一政体注册表（按别名去重）。

    * `countries` 为权威来源（含配置码 / 扩张层 / HRE 实体）；
    * `minor_states` 中的 GeoJSON 码（如 `KINGDO`、`CARTHA`）解析到既有语义码
      后并入同一政体，并在政体上记 `minor_key` 供背景国 FSM 路由；
    * 只在 `minor_states` 出现的政体（既非国家档也非扩张层）以原码注册，
      `tier="minor"`，供 §3.2 的 `project_minor_states` 投影。
    """
    config_map = config if isinstance(config, Mapping) else {}
    player_code = str(config_map.get("player_country", "PLAYER") or "PLAYER")
    aliases = _normalized_aliases(code_aliases)

    org_set = {str(code or "").strip().upper() for code in (organization_codes or ())}
    agg_set = {str(code or "").strip().upper() for code in (aggregate_codes or ())}
    great_set = {str(code or "").strip().upper() for code in (great_codes or ())}
    polities: dict[str, dict[str, Any]] = {}

    # 1) 国家档（玩家 / 邻国 / 扩张层主要国 / 背景国 / HRE 实体）
    for raw_code, entry in (_as_mapping(countries)).items():
        code = str(raw_code).strip().upper()
        if not code:
            continue
        kind = infer_kind(code, entry)
        if code in agg_set or code in org_set:
            kind = "organization"
        tier = normalize_tier(_field(entry, "tier"), kind)
        if code in agg_set:
            tier = "aggregate"
        elif code in org_set:
            tier = "organization"
        elif kind in NON_TERRITORIAL_KINDS:
            tier = normalize_tier(_field(entry, "tier"), kind)
        elif code in great_set:
            tier = "great"
        polity = _base_polity(
            code,
            entry,
            tier=tier,
            kind=kind,
            default_regime_class=default_regime_class,
        )
        relation = _initial_relation(code, entry, relations, player_code)
        polity["relation"] = relation
        polity["relation_to_player"] = relation
        polity["status_to_player"] = derive_status_to_player(
            relation,
            at_war=False,
            treaty_types=_treaty_types_for(code, treaties),
            stance=_field(entry, "stance"),
        )
        polity["status"] = polity["status_to_player"]
        polity["treaties"] = sorted(_treaty_types_for(code, treaties))
        polities[code] = polity

    # 2) 自主小国（去重并入）
    for raw_key, minor in (_as_mapping(minor_states)).items():
        key = str(raw_key).strip().upper()
        if not key:
            continue
        existing = resolve_polity_code(polities, key, aliases)
        if existing is not None:
            polity = polities[existing]
            polity["minor_key"] = key
            polity["resistance_will"] = _as_float(
                _field(minor, "resistance_will"), 65.0
            )
            polity["inclination"] = round(
                _as_float(_field(minor, "inclination"), 0.0), 1
            )
            polity["military_strength"] = _as_float(
                _field(minor, "military_strength"), 0.0
            )
            polity["sphere_owner"] = _field(minor, "sphere_owner")
            polity["sphere_owner_name"] = _field(minor, "sphere_owner_name")
            polity["guaranteed_by_player"] = bool(
                _field(minor, "guaranteed_by_player", False)
            )
            polity["trade_charter"] = bool(_field(minor, "trade_charter", False))
            polity["minor_view"] = dict(_as_mapping(minor))
            # 背景国 FSM 与既有和约语义依赖 `is_synthetic` 分支
            polity["is_synthetic"] = True
            continue

        kind = "state"
        tier, kind = _minor_tier_and_kind(key, minor, great_set)
        polity = _base_polity(
            key,
            minor,
            tier=tier,
            kind=kind,
            default_regime_class=default_regime_class,
        )
        polity["minor_key"] = key
        polity["is_synthetic"] = True
        polity["cinc"] = round(
            _clamp(_as_float(_field(minor, "military_strength"), 0.03), 0.02, 0.3), 4
        )
        polity["military_strength"] = _as_float(
            _field(minor, "military_strength"), polity["cinc"]
        )
        polity["resistance_will"] = _as_float(
            _field(minor, "resistance_will"), 65.0
        )
        polity["inclination"] = round(_as_float(_field(minor, "inclination"), 0.0), 1)
        polity["stance"] = str(_field(minor, "stance", "independent") or "independent")
        polity["sphere_owner"] = _field(minor, "sphere_owner")
        polity["sphere_owner_name"] = _field(minor, "sphere_owner_name")
        polity["guaranteed_by_player"] = bool(
            _field(minor, "guaranteed_by_player", False)
        )
        polity["trade_charter"] = bool(_field(minor, "trade_charter", False))
        polity["minor_view"] = dict(_as_mapping(minor))
        relation = _initial_relation(key, minor, relations, player_code)
        polity["relation"] = relation
        polity["relation_to_player"] = relation
        polity["status_to_player"] = derive_status_to_player(
            relation,
            at_war=False,
            treaty_types=_treaty_types_for(key, treaties),
            stance=polity["stance"],
        )
        polity["status"] = polity["status_to_player"]
        polity["treaties"] = sorted(_treaty_types_for(key, treaties))
        polities[key] = polity

    return polities


# -------------------------------------------------------------------- 投影视图
def project_countries(polities: Any) -> dict[str, dict[str, Any]]:
    """`state.countries` 投影：字段名不变，对象即政体本身（原地可写）。"""
    return {
        str(code): polity
        for code, polity in (_as_mapping(polities)).items()
        if isinstance(polity, Mapping)
    }


def project_neighbors(polities: Any) -> list[dict[str, Any]]:
    """`state.neighbors` 投影：**全部领土政体**，关系降序。

    v3 §3.2 / 决策 Q6：不再按 `tier` 过滤。旧实现排除 `tier == "minor"`，
    导致省份重做后大量底图国家（加拿大、丹麦、清国…）既不在 `neighbors`
    里也拿不到 `action_availability`，与「每一个国家都可以进行外交活动」相悖。
    非领土实体（`organization` / `aggregate`，如 IMF、EUU）仍由
    `SimulationEngine._polities_for_diplomacy` 单独补入外交目标。
    """

    items = [
        polity
        for code, polity in (_as_mapping(polities)).items()
        if isinstance(polity, Mapping) and is_territorial(polity)
    ]
    items.sort(
        key=lambda item: (
            -_as_float(_field(item, "relation_to_player"), 0.0),
            str(_field(item, "code", "")),
        )
    )
    return items


def project_minor_states(polities: Any) -> dict[str, dict[str, Any]]:
    """`state.minor_states` 投影：全部 `tier=="minor"` 政体。"""
    return {
        str(code): polity
        for code, polity in (_as_mapping(polities)).items()
        if isinstance(polity, Mapping) and str(_field(polity, "tier")) == "minor"
    }


def all_state_codes(polities: Any) -> set[str]:
    """全部 `kind=="state"` 政体码（地图 `is_actor` 判定口径）。"""
    return {
        str(code)
        for code, polity in (_as_mapping(polities)).items()
        if isinstance(polity, Mapping) and is_state(polity)
    }


def territorial_codes(polities: Any) -> set[str]:
    """全部可占领政体码（state / hre_entity / city_state）。"""
    return {
        str(code)
        for code, polity in (_as_mapping(polities)).items()
        if isinstance(polity, Mapping) and is_territorial(polity)
    }


# ---------------------------------------------------------------- 首都分配
#: 各时代主要政体的首都治所中文名提示（按 era 前缀 -> 政体码 -> 名称子串，
#: 与省份 ``seat`` / ``display_name`` 匹配）。未列出的政体回落到发展度最高省，
#: 保证每个有领土的政体都有一省首都（地图星标与攻占首都战分加成的依据）。
CAPITAL_SEAT_HINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "era1": {
        "ATH": ("雅典",), "SPA": ("斯巴达",), "COR": ("科林斯",), "THE": ("底比斯",),
        "MAC": ("佩拉",), "PER": ("波斯波利斯", "苏萨"), "CAR": ("迦太基",),
        "ROMANR": ("罗马",), "SYR": ("叙拉古",), "MAGADH": ("华氏城", "王舍城"),
        "ZHOUST": ("洛邑", "镐京"), "ETRURI": ("塔尔奎尼亚", "凯勒"),
    },
    "era2": {
        "VEN": ("威尼斯",), "GEN": ("热那亚",), "PAP": ("罗马",), "MIL": ("米兰",),
        "OTT": ("布尔萨", "埃迪尔内"), "BYZ": ("君士坦丁堡",), "HUN": ("布达",),
        "FRANCE": ("巴黎",), "CASTIL": ("托莱多",), "ARAGN": ("萨拉戈萨",),
        "POLAND": ("克拉科夫",), "MAM": ("开罗",), "SERBIA": ("拉斯", "克拉列沃"),
        "BULGAR": ("特尔诺沃",), "GREATK": ("大都",), "VOLGAB": ("保加尔",),
        "BOSNIA": ("亚伊采",), "PRINCI": ("特尔戈维什泰",), "MOLDOV": ("苏恰波", "苏恰瓦"),
        "HRE_BOH": ("布拉格",), "HRE_AUT": ("维也纳",), "HRE_BRA": ("柏林",),
        "HRE_PAL": ("海德堡",), "HRE_BAV": ("慕尼黑",), "HRE_SAX": ("德累斯顿",),
        "HRE_MAI": ("美因茨",), "HRE_TRI": ("特里尔",), "HRE_COL": ("科隆",),
        "CYPRUS": ("尼科西亚",), "SICILY": ("巴勒莫",), "PORTUG": ("里斯本",),
        "ENGLIS": ("伦敦",), "NAVARR": ("潘普洛纳",), "GRANAD": ("格拉纳达",),
    },
    "era3": {
        "DEU": ("柏林",), "GBR": ("伦敦",), "FRA": ("巴黎",), "RUS": ("圣彼得堡",),
        "AUT": ("维也纳",), "ITA": ("罗马",), "OTT": ("君士坦丁堡",), "JPN": ("东京",),
        "QNG": ("北京",), "USA": ("华盛顿",), "SPAIN": ("马德里",), "PORTUG": ("里斯本",),
        "BELGIU": ("布鲁塞尔",), "NETHER": ("阿姆斯特丹",), "SWITZE": ("伯尔尼",),
        "SWEDEN": ("斯德哥尔摩",), "NORWAY": ("奥斯陆",), "DENMAR": ("哥本哈根",),
        "SERBIA": ("贝尔格莱德",), "BULGAR": ("索非亚",), "ROMANI": ("布加勒斯特",),
        "GREECE": ("雅典",), "ALBANI": ("地拉那",), "LUXEMB": ("卢森堡",),
        "PERSIA": ("德黑兰",), "MOROCC": ("拉巴特", "非斯"), "MEXICO": ("墨西哥城",),
        "BRAZIL": ("里约热内卢",),
    },
    "era4": {
        "KOR": ("京畿",), "PRK": ("平安道", "平壤"), "CHN": ("北京",),
        "USA": ("华盛顿",), "RUS": ("莫斯科",), "JPN": ("东京",),
        "INDIA": ("新德里", "德里"), "INDONE": ("雅加达",), "THAILA": ("曼谷",),
        "VIETNA": ("河内",), "PHILIP": ("马尼拉",), "MALAYS": ("吉隆坡",),
        "MONGOL": ("乌兰巴托",), "KAZAKH": ("阿斯塔纳", "阿拉木图"),
        "PAKIST": ("伊斯兰堡",), "BANGLA": ("达卡",), "BURMA": ("仰光",),
        "CAMBOD": ("金边",), "LAOS": ("万象",), "AFGHAN": ("喀布尔",),
        "SERBIA": ("贝尔格莱德",),
    },
}


#: 首都坐标吸附结果（由 ``data_pipeline.geo.build_capital_seats`` 生成）。
#: 文件缺失或损坏时静默回退到治所名/发展度规则，不影响开局。
CAPITAL_SEAT_DIR = Path(__file__).resolve().parent / "era_configs"

#: WebGL 贴图等距圆柱投影边界（与 ``provinces_meta.json`` 一致）。
CAPITAL_UV_BOUNDS: tuple[float, float, float, float] = (-180.0, -60.0, 180.0, 82.0)

#: 首都坐标距本政体最近省超过该值（度）时，星标改画在该省标签锚点，
#: 避免底图简化/飞地导致星标落到邻国境内。草原汗国等简化较大的边界
#: （如白帐汗国 Sighnaq）放宽到 2.5°。
CAPITAL_ANCHOR_MAX_DISTANCE = 2.5

#: 首都坐标落在别国省份内、且距本政体省份不超过该值（度）时，星标改用
#: 本省标签锚点，修正底图边界简化造成的「星标画进邻国」；位移更大说明
#: 领土本身与首都分离（底图归属问题），仍保留真实首都坐标。
CAPITAL_FOREIGN_FALLBACK_MAX_DISTANCE = 0.6


@lru_cache(maxsize=4)
def capital_seats_for_era(era_key: str) -> dict[str, dict[str, Any]]:
    """加载 ``era_configs/capital_seats_{era}.json``（按时代缓存）。"""

    path = CAPITAL_SEAT_DIR / f"capital_seats_{era_key}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(code).strip().upper(): item
        for code, item in raw.items()
        if isinstance(item, dict)
    }


def capital_uv(lon: float, lat: float) -> list[float]:
    """经纬度 -> WebGL 等距圆柱 UV（与烘焙省份 ``polylabel_uv`` 同口径）。"""

    west, south, east, north = CAPITAL_UV_BOUNDS
    u = (float(lon) - west) / (east - west)
    v = (north - float(lat)) / (north - south)
    return [round(min(max(u, 0.0), 1.0), 6), round(min(max(v, 0.0), 1.0), 6)]


def assign_capital_provinces(state: Any) -> dict[str, str]:
    """为每个有领土的政体指定首都省（幂等）：写回 ``capital_province`` 并在省份上标 ``is_capital``。

    优先级：首都坐标表 ``capital_seats_{era}.json``（按真实首都经纬度吸附到本政体省份）
    → 已有合法 ``capital_province`` → ``CAPITAL_SEAT_HINTS`` 按治所/省名匹配 →
    本政体发展度（其次生产/人力）最高省。返回 ``{政体码: province_id}``。

    坐标表命中的政体同时写入 ``capital_name`` / ``capital_anchor`` / ``capital_uv``，
    供地图星标与前端首都卡片使用。
    """

    polities = _as_mapping(_field(state, "polities", {}))
    provinces = _field(state, "provinces", None)
    if not isinstance(provinces, dict) or not polities:
        return {}
    era_key = str(_field(state, "era_id", "") or "").split("_", 1)[0].lower()
    hints_by_era = CAPITAL_SEAT_HINTS.get(era_key, {})
    seats = capital_seats_for_era(era_key)

    by_owner: dict[str, list[str]] = {}
    for pid, province in provinces.items():
        if isinstance(province, dict):
            province["is_capital"] = False
            owner = str(province.get("owner_id") or "").strip().upper()
            if owner:
                by_owner.setdefault(owner, []).append(str(pid))

    result: dict[str, str] = {}
    for code, polity in polities.items():
        if not isinstance(polity, dict) or not is_territorial(polity):
            continue
        key = str(code).strip().upper()
        owned = sorted(by_owner.get(key, ()))
        if not owned:
            continue
        chosen: str | None = None
        capital_name: str = ""
        capital_anchor: list[float] | None = None

        seat = seats.get(key)
        if seat:
            seat_pid = str(seat.get("province_id") or "")
            if seat_pid in owned:
                chosen = seat_pid
                capital_name = str(seat.get("name") or "")
                try:
                    lon = float(seat.get("lon"))
                    lat = float(seat.get("lat"))
                    distance = float(seat.get("distance") or 0.0)
                except (TypeError, ValueError):
                    lon = lat = None
                    distance = 0.0
                if lon is not None and lat is not None:
                    # 底图边界简化导致坐标落进邻国省份时，星标退回本省锚点；
                    # 位移过大则说明是底图归属问题，仍以真实首都坐标为准。
                    foreign_misplaced = (
                        bool(seat.get("foreign"))
                        and distance <= CAPITAL_FOREIGN_FALLBACK_MAX_DISTANCE
                    )
                    if distance <= CAPITAL_ANCHOR_MAX_DISTANCE and not foreign_misplaced:
                        capital_anchor = [round(lon, 4), round(lat, 4)]
                    else:
                        anchor = provinces[chosen].get("label_anchor")
                        if isinstance(anchor, (list, tuple)) and len(anchor) >= 2:
                            capital_anchor = [float(anchor[0]), float(anchor[1])]

        if chosen is None:
            existing = str(_field(polity, "capital_province", "") or "")
            if existing in owned:
                chosen = existing
        if chosen is None:
            for hint in hints_by_era.get(key, ()):
                exact = [
                    pid for pid in owned
                    if hint in (
                        str(provinces[pid].get("display_name") or ""),
                        str(provinces[pid].get("seat") or ""),
                    )
                ]
                partial = [
                    pid for pid in owned
                    if hint in str(provinces[pid].get("display_name") or "")
                    or hint in str(provinces[pid].get("seat") or "")
                ]
                picked = exact or partial
                if picked:
                    chosen = sorted(picked)[0]
                    break
        if chosen is None:
            chosen = max(
                owned,
                key=lambda pid: (
                    _as_float(provinces[pid].get("development"), 0.0),
                    _as_float(provinces[pid].get("production"), 0.0),
                    _as_float(provinces[pid].get("manpower"), 0.0),
                    pid,
                ),
            )
        polity["capital_province"] = chosen
        if capital_name:
            polity["capital_name"] = capital_name
        else:
            polity.pop("capital_name", None)
        if capital_anchor is None:
            anchor = provinces[chosen].get("label_anchor")
            if isinstance(anchor, (list, tuple)) and len(anchor) >= 2:
                capital_anchor = [float(anchor[0]), float(anchor[1])]
        if capital_anchor is not None:
            polity["capital_anchor"] = capital_anchor
            polity["capital_uv"] = capital_uv(capital_anchor[0], capital_anchor[1])
        else:
            polity.pop("capital_anchor", None)
            polity.pop("capital_uv", None)
        provinces[chosen]["is_capital"] = True
        result[key] = chosen
    return result


# ---------------------------------------------------------------- API 载荷组装
def _compact_polity(code: str, polity: Any) -> dict[str, Any]:
    availability = _as_mapping(_field(polity, "action_availability", {}))
    return {
        "code": code,
        "name": str(_field(polity, "name", code)),
        "display_name": str(_field(polity, "display_name", code)),
        "flag_id": str(_field(polity, "flag_id", code)),
        "color": str(_field(polity, "color", "") or ""),
        "tier": normalize_tier(_field(polity, "tier"), _field(polity, "kind")),
        "kind": str(_field(polity, "kind", "state")),
        "regime_class": str(_field(polity, "regime_class", "")),
        "is_player": bool(_field(polity, "is_player", False)),
        "relation_to_player": round(
            _as_float(_field(polity, "relation_to_player"), 0.0), 2
        ),
        "status_to_player": str(_field(polity, "status_to_player", "active")),
        "sovereign_of": _field(polity, "sovereign_of"),
        "subject_type": _field(polity, "subject_type"),
        "cinc": round(_as_float(_field(polity, "cinc"), 0.0), 4),
        "capital_province": _field(polity, "capital_province"),
        "capital_name": _field(polity, "capital_name"),
        "provinces": len(list(_field(polity, "provinces", []) or [])),
        "treaties": list(_field(polity, "treaties", []) or []),
        "available_actions": sorted(
            action
            for action, spec in availability.items()
            if isinstance(spec, Mapping) and spec.get("allowed")
        ),
    }


def polities_overview(state: Any) -> dict[str, Any]:
    """`GET /api/polities` 载荷：全部政体精简视图 + 玩家外交点 / 声望。"""
    polities = _as_mapping(_field(state, "polities", {}))
    config = _as_mapping(_field(state, "config", {}))
    player_code = str(config.get("player_country", "PLAYER"))
    items = [
        _compact_polity(str(code), polity)
        for code, polity in sorted(polities.items())
        if isinstance(polity, Mapping)
    ]
    return {
        "era_id": str(_field(state, "era_id", "")),
        "current_turn": int(_as_float(_field(state, "current_turn"), 1.0)),
        "player_country": player_code,
        "player_display_name": str(
            config.get("player_country_name", player_code)
        ),
        "diplomacy_points": int(_as_float(_field(state, "diplomacy_points"), 0.0)),
        "diplomacy_points_cap": DIPLOMACY_POINTS_CAP,
        "diplomacy_points_per_turn": DIPLOMACY_POINTS_PER_TURN,
        "reputation": round(_as_float(_field(state, "reputation"), 0.0), 2),
        "counts": {
            "total": len(items),
            "state": sum(1 for item in items if item["kind"] == "state"),
            "organization": sum(
                1 for item in items if item["kind"] == "organization"
            ),
            "hre_entity": sum(1 for item in items if item["kind"] == "hre_entity"),
            "minor": sum(1 for item in items if item["tier"] == "minor"),
        },
        "polities": items,
    }


def polity_detail(state: Any, code: str) -> dict[str, Any] | None:
    """`GET /api/polities/{code}` 载荷：单国政体 + 条约 / 属国 / 殖民地 / 战争 / 关系。

    属国、殖民地、战争三块由 B2 / B3 填充；缺失时返回空列表（本模块不依赖它们）。
    """
    polities = _as_mapping(_field(state, "polities", {}))
    resolved = resolve_polity_code(polities, code) or str(code).strip().upper()
    polity = polities.get(resolved)
    if not isinstance(polity, Mapping):
        return None

    relations_row = _as_mapping(
        (_as_mapping(_field(state, "relations", {}))).get(resolved, {})
    )
    neighbours: list[dict[str, Any]] = []
    for other_code, value in relations_row.items():
        other = polities.get(str(other_code))
        if not isinstance(other, Mapping):
            continue
        neighbours.append(
            {
                "code": str(other_code),
                "display_name": str(_field(other, "display_name", other_code)),
                "tier": normalize_tier(_field(other, "tier"), _field(other, "kind")),
                "kind": str(_field(other, "kind", "state")),
                "relation": round(_as_float(value, 0.0), 2),
            }
        )
    neighbours.sort(key=lambda item: (-item["relation"], item["code"]))

    def _filter_collection(attr: str, key: str = "overlord") -> list[dict[str, Any]]:
        pool = _as_mapping(_field(state, attr, {}))
        out: list[dict[str, Any]] = []
        for item_id, item in pool.items():
            if not isinstance(item, Mapping):
                continue
            if str(_field(item, key, "")) == resolved or str(item_id) == resolved:
                out.append({"id": str(item_id), **dict(item)})
        return out

    subjects = _filter_collection("subjects")
    colonies = _filter_collection("colonies", key="owner")
    wars = _filter_collection("wars", key="war_id")
    wars = [
        war
        for war in wars
        if resolved
        in {
            *[str(code) for code in (war.get("attackers") or [])],
            *[str(code) for code in (war.get("defenders") or [])],
        }
    ]
    action_availability = dict(
        _as_mapping(_field(polity, "action_availability", {}))
    )
    return {
        "era_id": str(_field(state, "era_id", "")),
        "current_turn": int(_as_float(_field(state, "current_turn"), 1.0)),
        "polity": dict(polity),
        "tier": normalize_tier(_field(polity, "tier"), _field(polity, "kind")),
        "kind": str(_field(polity, "kind", "state")),
        "can_be_attacked": is_territorial(polity),
        "treaties": [
            dict(treaty)
            for treaty in (_field(state, "treaties", []) or [])
            if isinstance(treaty, Mapping)
            and resolved in {str(party) for party in (treaty.get("parties") or [])}
        ],
        "subjects": subjects,
        "colonies": colonies,
        "wars": wars,
        "relations": neighbours,
        "action_availability": action_availability,
        "minor_state": (
            dict(_as_mapping((_as_mapping(_field(state, "minor_states", {}))).get(
                str(_field(polity, "minor_key", resolved))
            )))
            if _field(polity, "minor_key")
            else None
        ),
    }
