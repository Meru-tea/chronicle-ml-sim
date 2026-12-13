"""背景国家自主状态机（Minor Country FSM）与玩家互动结算（纯 Python 标准库实现）。

背景国家（`expansion_config.background_countries` 与 `minor_states` 里的次要国）不再
只是静态装饰，而由一组**规则驱动、无随机种子**的状态迁移自主演化：

- `BACKGROUND_STANCES`：`independent → trade_charter / guaranteed → pressured →
  defending → vassal → annexed` 七档立场；
- `step_background_states`：每回合按经济增速、抵抗意志 `resistance_will ∈ [10, 95]`
  与压力 `pressure = σ(2.2·(p_agg/p_def − 1) + 0.8·hostility − 0.05·will)` 推进立场；
- `compute_background_pressure`：`P_t = Σ w_era·(gdp_b/Σgdp)·severity(stance_b)` 及四维
  传导 `metric_deltas = {m: κ_m·P_t}`（与 `backend.countries.compute_systemic_pressure` 对齐）；
- `resolve_background_target`：语义国码（`BYZ`/`CAR`/`MAM`）与 GeoJSON 码（`BYZANT`/
  `CARTHA`/`MAMLUK`）双向解析，精确定位背景国 / 次要国 ID；
- `act_on_background_country`：玩家对背景国宣战 / 结盟 / 和约吞并的结算（外交点消耗、
  关系与声誉变化、战局与条约写入），供 `SimulationEngine.act_diplomacy` 路由调用。

本模块为 Milestone 2C 纯域逻辑：不依赖 Pydantic 与引擎全局状态，输入输出均为普通映射，
引擎侧负责把结果写回 `GameState` 并刷新响应载荷。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from typing import Any

from backend.code_aliases import resolve_actor_code, resolve_geo_code
from backend.countries import (
    ERA_BACKGROUND_CONFIG,
    STANCE_SEVERITY,
    adjust_relation,
    compute_systemic_pressure,
    get_relation,
)
from backend.state_utils import clamp

logger = logging.getLogger(__name__)

BACKGROUND_STANCES: tuple[str, ...] = (
    "independent",
    "trade_charter",
    "guaranteed",
    "pressured",
    "defending",
    "vassal",
    "annexed",
)

BACKGROUND_ACTIONS: tuple[str, ...] = ("declare_war", "alliance", "sue_peace", "annex")
FSM_ACTIONS: tuple[str, ...] = ("declare_war", "alliance", "sue_peace")

METRIC_KEYS: tuple[str, ...] = ("economy", "military", "society", "diplomacy")

# —— 压力公式系数（与设计方案 2.1(3) 严格一致）——
PRESSURE_AGGRESSION_COEFF = 2.2
PRESSURE_HOSTILITY_COEFF = 0.8
PRESSURE_WILL_COEFF = 0.05

WILL_FLOOR = 10.0
WILL_CEIL = 95.0
DEFAULT_WILL = 65.0

# —— 立场迁移阈值（全部为确定性规则，无随机数）——
PRESSURED_THRESHOLD = 0.70
DEFENDING_THRESHOLD = 0.80
HOSTILITY_FLOOR = 0.45
HOSTILITY_FIRM = 0.55
AGGRESSION_RATIO_FLOOR = 1.25
TRADE_DRIFT_INTERVAL = 3
TRADE_INCLINATION_FLOOR = 25.0
RELEASE_THRESHOLD = 0.42
RELEASE_HOSTILITY = 0.35
VASSAL_PRESSURE = 0.88
VASSAL_WILL = 22.0
ANNEX_PRESSURE = 0.94
ANNEX_WILL = 15.0

# —— 玩家互动经济参数 ——
WAR_DIPLOMACY_COST = 2
ALLIANCE_DIPLOMACY_COST = 2
PEACE_DIPLOMACY_COST = 1
UNJUSTIFIED_WAR_REPUTATION = -12.0
WAR_RELATION_TARGET = -80.0
WAR_RELATION_DROP = 60.0
ALLY_REPUTATION_FLOOR = 40.0
ALLY_WILL_FLOOR = 60.0
ALLY_INCLINATION_FLOOR = 25.0
ALLIANCE_RELATION_GAIN = 25.0
WHITE_PEACE_RELATION_GAIN = 15.0
ANNEX_WARSCORE_FLOOR = 60.0
WAR_START_WILL_GAIN = 8.0

ACTION_COSTS: dict[str, int] = {
    "declare_war": WAR_DIPLOMACY_COST,
    "alliance": ALLIANCE_DIPLOMACY_COST,
    "sue_peace": PEACE_DIPLOMACY_COST,
}


# --------------------------------------------------------------- 基础工具
# 限幅统一走 `backend.state_utils.clamp`（含 NaN / ±Inf 防护）；
# 保留模块内 `_clamp` 别名，既有内部与测试调用零改动。
_clamp = clamp


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key)
        return default if value is None else value
    value = getattr(obj, key, None)
    return default if value is None else value


def _sigmoid(value: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-float(value)))
    except OverflowError:  # pragma: no cover - 极值保护
        return 0.0 if value < 0 else 1.0


def _iter_states(background_states: Any) -> list[tuple[str, Any]]:
    """把背景国集合归一化为 `[(code, entry)]`，兼容字典 / 任意可迭代对象。"""
    if not background_states:
        return []
    if isinstance(background_states, Mapping):
        items: list[tuple[str, Any]] = []
        for key, value in background_states.items():
            code = str(_field(value, "code", None) or key)
            items.append((code, value))
        return items
    if isinstance(background_states, Iterable) and not isinstance(background_states, (str, bytes)):
        items = []
        for idx, value in enumerate(background_states):
            items.append((str(_field(value, "code", None) or f"BG_{idx}"), value))
        return items
    return [(str(_field(background_states, "code", None) or "BG_0"), background_states)]


def _era_settings(era_id: str, config: Any = None) -> tuple[float, dict[str, float]]:
    """返回 `(bg_influence_weight, kappa)`；`config` 可覆盖配置层的 `background_system`。"""
    conf: dict[str, Any] | None = None
    era = str(era_id or "")
    if era in ERA_BACKGROUND_CONFIG:
        conf = ERA_BACKGROUND_CONFIG[era]
    else:
        for key, item in ERA_BACKGROUND_CONFIG.items():
            if era.startswith(key.split("_", 1)[0]):
                conf = item
                break
    if conf is None:
        conf = ERA_BACKGROUND_CONFIG["era1_ancient"]
    weight = float(conf.get("bg_influence_weight", 0.15))
    kappa = {str(k): float(v) for k, v in dict(conf.get("kappa") or {}).items()}

    override = config
    if isinstance(override, Mapping) and "background_system" in override:
        override = override.get("background_system") or {}
    if isinstance(override, Mapping):
        if override.get("bg_influence_weight") is not None:
            weight = float(override["bg_influence_weight"])
        if isinstance(override.get("systemic_kappa"), Mapping):
            kappa = {str(k): float(v) for k, v in override["systemic_kappa"].items()}
    return weight, kappa


def _power(entry: Any) -> float:
    """省域/军备口径的粗粒度国力（常备军 + 人力池 + 经济），仅用于压力比值。"""
    army = _as_float(_field(entry, "standing_army", None), 0.0)
    manpower = _as_float(_field(entry, "manpower_pool", None), 0.0)
    military_strength = _as_float(_field(entry, "military_strength", None), 0.0)
    tech = _clamp(_as_float(_field(entry, "technology", None), 50.0), 0.0, 100.0)
    metrics = _field(entry, "metrics", None) or {}
    economy = _as_float(_field(metrics, "economy", None), 35.0)
    if army > 0.0 or manpower > 0.0:
        base = army + 0.25 * manpower
    elif military_strength > 0.0:
        base = military_strength * 100.0
    else:
        base = 0.0
    return max(0.0, base * (0.75 + 0.25 * tech / 100.0) + 0.05 * economy)


def _gdp(entry: Any) -> float:
    gdp = _field(entry, "gdp", None)
    if gdp is None:
        metrics = _field(entry, "metrics", None) or {}
        economy = _as_float(_field(metrics, "economy", None), 0.0)
        development = _as_float(_field(entry, "development_total", None), 0.0)
        gdp = economy if economy > 0.0 else max(0.1, development)
    if gdp is None:
        gdp = _field(entry, "military_strength", None)
    if gdp is None:
        gdp = 1.0
    return max(0.0, _as_float(gdp, 1.0))


# ------------------------------------------------------- 目标国码解析 / 定位
def resolve_background_target(
    era_id: str,
    code: str,
    countries: Mapping[str, Any] | None,
    minor_states: Mapping[str, Any] | None = None,
) -> str | None:
    """把语义词码 / GeoJSON 码解析为背景国（或次要国）在容器中的真实 ID。

    解析顺序：`resolve_actor_code`（语义码，如 `BYZ`）→ 原样 → `resolve_geo_code`
    （GeoJSON 码，如 `BYZANT`）→ 两者交叉解析；`countries` 未命中时再回落到
    `minor_states`。玩家国与纯经济聚合体（`non_territorial` / `aggregate`）返回
    `None`；4 个主要邻国由 `act_diplomacy` 在更早的分支处理，不会进入本函数。
    """
    raw = str(code or "").strip()
    if not raw:
        return None

    pools: list[Mapping[str, Any]] = []
    for pool in (countries, minor_states):
        if isinstance(pool, Mapping) and pool:
            pools.append(pool)
    if not pools:
        return None

    upper = raw.upper()
    country_map: Mapping[str, Any] = countries if isinstance(countries, Mapping) else {}
    minor_map: Mapping[str, Any] = minor_states if isinstance(minor_states, Mapping) else {}

    def _geo(code_text: str) -> str:
        try:
            return str(resolve_geo_code(era_id, code_text))
        except Exception:  # pragma: no cover - 别名表异常不应阻断外交
            logger.warning(
                "GeoJSON 码解析失败：era=%s code=%s", era_id, code_text, exc_info=True
            )
            return code_text

    def _eligible(entry: Any) -> bool:
        tier = str(_field(entry, "tier", "background") or "background").lower()
        if tier in {"non_territorial", "aggregate"}:
            return False
        return not bool(_field(entry, "is_player", False))

    def _match_country(code_text: str) -> str | None:
        """在 `countries` 中按语义码或反向 GeoJSON 别名匹配一个可交互国家。"""
        if code_text in country_map and _eligible(country_map[code_text]):
            return code_text
        for cid, entry in country_map.items():
            if _geo(str(cid)) == code_text and _eligible(entry):
                return str(cid)
        return None

    semantic = upper
    try:
        semantic = str(resolve_actor_code(era_id, upper))
    except Exception:  # pragma: no cover
        logger.warning("语义国码解析失败：era=%s code=%s", era_id, upper, exc_info=True)
        semantic = upper

    for code_text in (semantic, upper, _geo(upper), _geo(semantic)):
        found = _match_country(code_text)
        if found is not None:
            return found
        if code_text in minor_map:
            return code_text
    return None


# ------------------------------------------------------------- 系统压力计算
def compute_background_pressure(
    era_id: str,
    background_states: Any,
    config: Any = None,
) -> dict[str, Any]:
    """`P_t = Σ w_era·(gdp_b/Σgdp)·severity(stance_b)` 与四维传导 `metric_deltas`。"""
    weight, kappa = _era_settings(era_id, config)
    items = _iter_states(background_states)
    gdp_values: list[float] = []
    severities: list[float] = []
    for _code, entry in items:
        gdp_values.append(_gdp(entry))
        stance = str(_field(entry, "stance", "independent") or "independent").strip().lower()
        severities.append(float(STANCE_SEVERITY.get(stance, 0.0)))

    total_gdp = sum(gdp_values)
    if not items or total_gdp <= 0.0:
        pressure = 0.0
    else:
        pressure = sum(
            weight * (gdp / total_gdp) * severity
            for gdp, severity in zip(gdp_values, severities)
        )
    metric_deltas = {
        metric: round(float(kappa.get(metric, 0.0)) * pressure, 4) for metric in METRIC_KEYS
    }
    return {
        "pressure": round(pressure, 6),
        "weight": weight,
        "metric_deltas": metric_deltas,
        "entities": len(items),
        "total_gdp": round(total_gdp, 4),
    }


# --------------------------------------------------------- 背景国状态机推进
def _hostility_context(
    code: str,
    entry: Any,
    countries: Mapping[str, Any] | None,
    relations: Mapping[str, Mapping[str, float]] | None,
) -> tuple[float, str | None, float]:
    """返回 `(hostility ∈ [0,1], aggressor_code, aggressor_power)`。"""
    hostility = 0.0
    aggressor: str | None = None
    aggressor_power = 0.0
    if relations:
        for other in list(relations.keys()):
            other_code = str(other)
            if other_code == code:
                continue
            relation = get_relation(relations, code, other_code, default=0.0)
            if relation >= -25.0:
                continue
            candidate = min(1.0, (-relation) / 100.0)
            hostility = max(hostility, candidate)
            power = _power((countries or {}).get(other_code))
            if candidate >= HOSTILITY_FLOOR and power > aggressor_power:
                aggressor_power = power
                aggressor = other_code
    recorded = _field(entry, "aggressor_code", None)
    if recorded:
        hostility = max(hostility, 0.8)
        if aggressor is None:
            aggressor = str(recorded)
            aggressor_power = _power((countries or {}).get(str(recorded)))
    return _clamp(hostility, 0.0, 1.0), aggressor, aggressor_power


def _next_stance(
    stance: str,
    *,
    pressure: float,
    hostility: float,
    will: float,
    inclination: float,
    turn: int,
) -> str:
    """确定性立场迁移规则（无随机数）。"""
    if stance == "annexed":
        return "annexed"
    if stance == "independent":
        if pressure >= DEFENDING_THRESHOLD and hostility >= HOSTILITY_FIRM:
            return "defending"
        if pressure >= PRESSURED_THRESHOLD and hostility >= HOSTILITY_FLOOR:
            return "pressured"
        if (
            pressure < RELEASE_THRESHOLD
            and hostility <= 0.15
            and inclination >= TRADE_INCLINATION_FLOOR
            and turn % TRADE_DRIFT_INTERVAL == 0
        ):
            return "trade_charter"
        return "independent"
    if stance == "trade_charter":
        if pressure >= PRESSURED_THRESHOLD and hostility >= HOSTILITY_FLOOR:
            return "pressured"
        return "trade_charter"
    if stance == "guaranteed":
        if pressure >= DEFENDING_THRESHOLD + 0.06:
            return "defending"
        return "guaranteed"
    if stance == "pressured":
        if pressure >= DEFENDING_THRESHOLD:
            return "defending"
        if pressure < RELEASE_THRESHOLD and hostility < RELEASE_HOSTILITY:
            return "independent"
        return "pressured"
    if stance == "defending":
        if will <= VASSAL_WILL and pressure >= VASSAL_PRESSURE:
            return "vassal"
        if pressure < RELEASE_HOSTILITY and hostility < RELEASE_HOSTILITY:
            return "independent"
        return "defending"
    if stance == "vassal":
        if will <= ANNEX_WILL and pressure >= ANNEX_PRESSURE:
            return "annexed"
        return "vassal"
    return "independent"


def step_background_states(
    era_id: str,
    background_states: Any,
    countries: Mapping[str, Any] | None = None,
    relations: Mapping[str, Mapping[str, float]] | None = None,
    turn: int = 1,
    config: Any = None,
) -> dict[str, Any]:
    """推进一回合背景国演化，返回压力、传导与立场迁移事件。

    每国按 `gdp` 经济增速、`resistance_will`（clamp 到 `[10, 95]`）与压力公式更新自身
    数值并迁移立场；`countries` / `background_states` 中同一国家的条目会被同步写回
    （引擎传入国家容器后，`/api/*` 载荷即可直接反映最新立场）。
    """
    try:
        turn_no = int(turn)
    except (TypeError, ValueError):
        turn_no = 1

    snapshot: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    pressure_by_country: dict[str, float] = {}

    for code, entry in _iter_states(background_states):
        country_entry = (countries or {}).get(code) if isinstance(countries, Mapping) else None
        source = country_entry if isinstance(country_entry, Mapping) else entry
        stance = str(_field(source, "stance", None) or _field(entry, "stance", "independent"))
        stance = stance.strip().lower()
        if stance not in BACKGROUND_STANCES:
            stance = "independent"
        gdp = _gdp(source)
        will = _clamp(_as_float(_field(source, "resistance_will", None), DEFAULT_WILL), WILL_FLOOR, WILL_CEIL)
        inclination = _as_float(_field(source, "inclination", None), 0.0)
        hostility, aggressor, aggressor_power = _hostility_context(code, source, countries, relations)
        own_power = _power(source)
        p_def = max(1.0, own_power * (0.55 + 0.45 * will / 100.0))
        p_agg = max(0.0, aggressor_power)

        pressure = _sigmoid(
            PRESSURE_AGGRESSION_COEFF * (p_agg / p_def - 1.0)
            + PRESSURE_HOSTILITY_COEFF * hostility
            - PRESSURE_WILL_COEFF * will
        )

        severity = float(STANCE_SEVERITY.get(stance, 0.0))
        growth = 0.015 * (1.0 - severity) - 0.02 * pressure
        new_gdp = round(max(0.1, gdp * (1.0 + growth)), 4)
        will_delta = (
            1.6 * (1.0 - hostility)
            - 3.0 * pressure
            + (0.5 if stance in {"trade_charter", "guaranteed"} else 0.0)
        )
        new_will = round(_clamp(will + will_delta, WILL_FLOOR, WILL_CEIL), 2)
        new_stance = _next_stance(
            stance,
            pressure=pressure,
            hostility=hostility,
            will=new_will,
            inclination=inclination,
            turn=turn_no,
        )

        payload = {
            "stance": new_stance,
            "gdp": new_gdp,
            "resistance_will": new_will,
            "pressure": round(pressure, 4),
            "hostility": round(hostility, 4),
            "aggressor_code": aggressor,
            "turn": turn_no,
        }
        written: set[int] = set()
        for holder in (entry, country_entry):
            if not isinstance(holder, dict) or id(holder) in written:
                continue
            written.add(id(holder))
            for key, value in payload.items():
                holder[key] = value
            if holder.get("stance") != new_stance:  # pragma: no cover - 已写入
                holder["stance"] = new_stance

        snapshot[code] = {"stance": new_stance, "gdp": new_gdp}
        pressure_by_country[code] = round(pressure, 4)
        if new_stance != stance:
            events.append(
                {
                    "code": code,
                    "type": "stance_change",
                    "from": stance,
                    "to": new_stance,
                    "stance": new_stance,
                    "turn": turn_no,
                    "pressure": round(pressure, 4),
                    "hostility": round(hostility, 4),
                    "aggressor_code": aggressor,
                }
            )

    result = compute_background_pressure(era_id, snapshot, config)
    systemic = compute_systemic_pressure(era_id, snapshot)
    result.update(
        {
            "events": events,
            "states": snapshot,
            "pressure_by_country": pressure_by_country,
            "systemic_pressure": systemic["pressure"],
            "systemic_metric_deltas": systemic["metric_deltas"],
            "turn": turn_no,
        }
    )
    return result


# ----------------------------------------------------- 玩家对背景国的外交动作
def _entry_for(
    code: str,
    display_name: str,
    countries: dict[str, dict[str, Any]] | None,
    minor_states: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """取得（或补齐）目标国条目，保证字段完整可写。"""
    entry: dict[str, Any] | None = None
    if isinstance(countries, dict):
        candidate = countries.get(code)
        if isinstance(candidate, dict):
            entry = candidate
    minor = (minor_states or {}).get(code) if isinstance(minor_states, Mapping) else None
    if entry is None and isinstance(minor, Mapping):
        entry = {}
        if isinstance(countries, dict):
            countries[code] = entry
        for key in (
            "id",
            "name",
            "display_name",
            "tier",
            "regime_class",
            "inclination",
            "military_strength",
            "resistance_will",
            "stance",
            "sphere_owner",
        ):
            if minor.get(key) is not None:
                entry[key] = minor[key]
    if entry is None:
        entry = {}
        if isinstance(countries, dict):
            countries[code] = entry
    entry.setdefault("id", code)
    entry.setdefault("name", display_name or code)
    entry.setdefault("display_name", display_name or code)
    entry.setdefault("tier", "background")
    entry.setdefault("stance", "independent")
    entry.setdefault("gdp", max(0.1, _gdp(entry) or 1.0))
    entry.setdefault("resistance_will", DEFAULT_WILL)
    return entry


def _mirror_to_minor(
    code: str,
    minor_states: Mapping[str, Any] | None,
    *,
    stance: str | None = None,
    will: float | None = None,
    sphere_owner: str | None = None,
    sphere_owner_name: str | None = None,
    guaranteed: bool | None = None,
    aggressor_code: str | None = None,
    aggressor_name: str | None = None,
) -> None:
    if not isinstance(minor_states, Mapping):
        return
    minor = minor_states.get(code)
    if not isinstance(minor, dict):
        return
    if stance is not None:
        minor["stance"] = stance
    if will is not None:
        minor["resistance_will"] = round(_clamp(will, WILL_FLOOR, WILL_CEIL), 1)
    if sphere_owner is not None:
        minor["sphere_owner"] = sphere_owner
        minor["sphere_owner_name"] = sphere_owner_name
    if guaranteed is not None:
        minor["guaranteed_by_player"] = bool(guaranteed)
    if aggressor_code is not None:
        minor["aggressor_code"] = aggressor_code
        minor["aggressor_name"] = aggressor_name


def _failure(message: str, code: int, target: str | None = None) -> dict[str, Any]:
    return {
        "success": False,
        "error_code": int(code),
        "message": message,
        "target_code": target,
        "cost": 0,
        "reputation_delta": 0.0,
        "relation_delta": 0.0,
        "annexed": False,
    }


def act_on_background_country(
    era_id: str,
    player_code: str,
    target_code: str,
    action: str,
    countries: dict[str, dict[str, Any]] | None = None,
    relations: dict[str, dict[str, float]] | None = None,
    minor_states: Mapping[str, Any] | None = None,
    active_wars: dict[str, dict[str, Any]] | None = None,
    treaties: list[dict[str, Any]] | None = None,
    reputation: float = 50.0,
    warscore: float = 0.0,
    force_annex: bool = False,
    peace_terms: Iterable[str] | None = None,
    year: int | None = None,
    turn: int = 1,
) -> dict[str, Any]:
    """玩家对背景国执行 `declare_war` / `alliance` / `sue_peace`（`annex` 为强吞别名）。

    结算内容：外交点消耗、双边关系与声誉变化、立场迁移、战局与条约写入，返回统一结果字典；
    `active_wars` / `treaties` 由调用方传入（引擎传 `GameState` 的容器以原位写入）。
    """
    normalized = str(action or "").strip()
    if normalized == "annex":
        normalized = "sue_peace"
        force_annex = True
    if normalized not in FSM_ACTIONS:
        return _failure(f"背景国不支持该外交动作：{action}", 400)
    if not isinstance(countries, dict):
        return _failure("缺少国家容器，无法结算背景国外交", 500)

    player_key = str(player_code or "")
    resolved = resolve_background_target(era_id, target_code, countries, minor_states)
    if resolved is None:
        return _failure(f"未找到可互动的背景国/次要国：{target_code}", 404)
    if resolved == player_key:
        return _failure("不能对本国执行背景国外交动作", 400)

    entry = _entry_for(resolved, str(target_code), countries, minor_states)
    display_name = str(entry.get("display_name") or entry.get("name") or resolved)
    current_relation = get_relation(relations or {}, player_key, resolved, default=0.0)
    stance = str(entry.get("stance", "independent")).strip().lower()
    if stance not in BACKGROUND_STANCES:
        stance = "independent"
    will = _clamp(_as_float(entry.get("resistance_will", None), DEFAULT_WILL), WILL_FLOOR, WILL_CEIL)
    ter_year = int(year) if year is not None else 0

    # —— 宣战 ——
    if normalized == "declare_war":
        if stance == "annexed":
            return _failure(f"{display_name} 已被并入版图，无法再次宣战", 400, resolved)
        if isinstance(active_wars, dict) and resolved in active_wars:
            return _failure(f"已与{display_name}处于战争状态", 400, resolved)
        casus_belli = stance in {"pressured", "defending", "vassal"} or current_relation <= -40.0
        reputation_delta = 0.0 if casus_belli else UNJUSTIFIED_WAR_REPUTATION
        target_relation = _clamp(
            min(current_relation - WAR_RELATION_DROP, WAR_RELATION_TARGET), -100.0, WAR_RELATION_TARGET
        )
        updated_relation = adjust_relation(
            relations if isinstance(relations, dict) else {},
            player_key,
            resolved,
            target_relation - current_relation,
        )
        new_will = _clamp(will + WAR_START_WILL_GAIN, WILL_FLOOR, WILL_CEIL)
        entry["stance"] = "defending"
        entry["resistance_will"] = round(new_will, 2)
        entry["war_with_player"] = True
        entry["aggressor_code"] = player_key
        _mirror_to_minor(
            resolved,
            minor_states,
            stance="defending",
            will=new_will,
            aggressor_code=player_key,
            aggressor_name=None,
        )
        war: dict[str, Any] | None = None
        if isinstance(active_wars, dict):
            war = {
                "enemy_code": resolved,
                "enemy_name": display_name,
                "warscore": round(float(warscore), 1),
                "frontline": round(float(warscore), 1),
                "enemy_supply": 82.0,
                "player_morale": 76.0,
                "turns_at_war": 0,
                "war_exhaustion": 4.0,
                "stance": "balanced",
                "enemy_stance": "fortify",
                "enemy_mobilized": False,
                "tactic_ordered_this_turn": False,
                "strategic_depth": "standard",
                "last_battle_report": f"{player_key} 对 {display_name} 宣战，边境摩擦升级为正规战。",
                "svm_win_rate": 0.5,
                "initiated_by": "player",
                "contested_territories": [],
                "allies_called": [],
                "mobilized": False,
                "guerrilla_active": False,
            }
            active_wars[resolved] = war
        message = (
            f"已对{display_name}宣战（战分 {float(warscore):+.0f}%），"
            f"抵抗意志升至 {new_will:.0f}。"
        )
        if reputation_delta < 0:
            message += f"缺乏宣战理由，外交声誉 {reputation_delta:+.0f}。"
        return {
            "success": True,
            "error_code": 200,
            "message": message,
            "action": normalized,
            "target_code": resolved,
            "target_name": display_name,
            "stance": "defending",
            "relation": round(updated_relation, 2),
            "relation_delta": round(updated_relation - current_relation, 2),
            "reputation_delta": float(reputation_delta),
            "cost": WAR_DIPLOMACY_COST,
            "casus_belli": bool(casus_belli),
            "war": war,
            "annexed": False,
            "sphere_owner": entry.get("sphere_owner"),
            "treaty": None,
            "territory_change": None,
            "dispatch": {
                "kind": "war",
                "title": f"对{display_name}宣战",
                "detail": message,
                "model_driver": "Logistic",
            },
            "year": ter_year,
            "turn": int(turn),
        }

    # —— 结盟 / 保证 ——
    if normalized == "alliance":
        if stance == "annexed":
            return _failure(f"{display_name} 已被并入版图，无法结盟", 400, resolved)
        at_war = stance == "defending" or (
            isinstance(active_wars, dict) and resolved in active_wars
        )
        if at_war:
            return _failure(f"{display_name} 正处战争状态，无法缔结同盟", 409, resolved)
        if float(reputation) < ALLY_REPUTATION_FLOOR:
            return _failure(
                f"外交声誉不足（{float(reputation):.0f} < {ALLY_REPUTATION_FLOOR:.0f}），对方拒绝结盟",
                400,
                resolved,
            )
        inclination = _as_float(entry.get("inclination", None), current_relation)
        if will < ALLY_WILL_FLOOR and max(current_relation, inclination) < ALLY_INCLINATION_FLOOR:
            return _failure(
                f"{display_name} 抵抗意志 {will:.0f} 且好感不足，暂不接受同盟", 400, resolved
            )
        updated_relation = adjust_relation(
            relations if isinstance(relations, dict) else {},
            player_key,
            resolved,
            ALLIANCE_RELATION_GAIN,
        )
        entry["stance"] = "guaranteed"
        entry["guaranteed_by_player"] = True
        _mirror_to_minor(
            resolved,
            minor_states,
            stance="guaranteed",
            guaranteed=True,
        )
        treaty = {
            "type": "alliance",
            "parties": [player_key, resolved],
            "start_year": ter_year,
            "name": f"{player_key}—{resolved} 同盟",
        }
        if isinstance(treaties, list):
            treaties.append(treaty)
        message = f"与{display_name}缔结同盟（好感 +{ALLIANCE_RELATION_GAIN:.0f}）。"
        return {
            "success": True,
            "error_code": 200,
            "message": message,
            "action": normalized,
            "target_code": resolved,
            "target_name": display_name,
            "stance": "guaranteed",
            "relation": round(updated_relation, 2),
            "relation_delta": ALLIANCE_RELATION_GAIN,
            "reputation_delta": 0.0,
            "cost": ALLIANCE_DIPLOMACY_COST,
            "casus_belli": False,
            "war": None,
            "annexed": False,
            "sphere_owner": entry.get("sphere_owner"),
            "treaty": treaty,
            "territory_change": None,
            "dispatch": {
                "kind": "diplomacy",
                "title": f"与{display_name}结盟",
                "detail": message,
                "model_driver": "Logistic",
            },
            "year": ter_year,
            "turn": int(turn),
        }

    # —— 和约：白和 / 吞并 ——
    terms = {str(t).strip().lower() for t in (peace_terms or [])}
    annex_requested = bool(
        force_annex
        or {"annex", "annex_country", "annexation"} & terms
    )
    current_ws = max(
        float(warscore),
        float((active_wars or {}).get(resolved, {}).get("warscore", 0.0))
        if isinstance(active_wars, dict)
        else 0.0,
    )
    at_war = isinstance(active_wars, dict) and resolved in active_wars
    if not at_war and not annex_requested:
        return _failure(f"当前未与{display_name}交战，无需和谈", 400, resolved)

    if not annex_requested:
        updated_relation = adjust_relation(
            relations if isinstance(relations, dict) else {},
            player_key,
            resolved,
            WHITE_PEACE_RELATION_GAIN,
        )
        if at_war:
            active_wars.pop(resolved, None)  # type: ignore[union-attr]
        entry["stance"] = "pressured" if stance == "defending" else stance
        entry["war_with_player"] = False
        entry["truce_until_turn"] = int(turn) + 4
        _mirror_to_minor(resolved, minor_states, stance=entry["stance"])
        treaty = {
            "type": "truce",
            "parties": [player_key, resolved],
            "start_year": ter_year,
            "name": f"{player_key}—{resolved} 停战协定",
        }
        if isinstance(treaties, list):
            treaties.append(treaty)
        message = f"与{display_name}签署白色和平（停战 4 回合，好感 +{WHITE_PEACE_RELATION_GAIN:.0f}）。"
        return {
            "success": True,
            "error_code": 200,
            "message": message,
            "action": normalized,
            "target_code": resolved,
            "target_name": display_name,
            "stance": entry["stance"],
            "relation": round(updated_relation, 2),
            "relation_delta": WHITE_PEACE_RELATION_GAIN,
            "reputation_delta": 0.0,
            "cost": PEACE_DIPLOMACY_COST,
            "casus_belli": False,
            "war": None,
            "annexed": False,
            "sphere_owner": entry.get("sphere_owner"),
            "treaty": treaty,
            "territory_change": None,
            "dispatch": {
                "kind": "diplomacy",
                "title": f"与{display_name}停战",
                "detail": message,
                "model_driver": "Logistic",
            },
            "year": ter_year,
            "turn": int(turn),
        }

    if current_ws < ANNEX_WARSCORE_FLOOR and not force_annex:
        return _failure(
            f"战分不足（{current_ws:+.0f}% < {ANNEX_WARSCORE_FLOOR:+.0f}%），无法强制吞并{display_name}",
            400,
            resolved,
        )

    if at_war:
        active_wars.pop(resolved, None)  # type: ignore[union-attr]
    entry["stance"] = "annexed"
    entry["sphere_owner"] = player_key
    entry["sphere_owner_name"] = None
    entry["war_with_player"] = False
    entry["resistance_will"] = round(WILL_FLOOR, 2)
    entry["province_owner_override"] = player_key
    _mirror_to_minor(
        resolved,
        minor_states,
        stance="annexed",
        will=WILL_FLOOR,
        sphere_owner=player_key,
    )
    territory_change = {
        "code": resolved,
        "owner": player_key,
        "status": "annexed",
        "year": ter_year,
        "territory_name": display_name,
    }
    treaty = {
        "type": "annexation",
        "parties": [player_key, resolved],
        "start_year": ter_year,
        "name": f"{player_key} 吞并 {resolved}",
    }
    if isinstance(treaties, list):
        treaties.append(treaty)
    message = (
        f"依据战分 {current_ws:+.0f}%，{display_name} 被并入版图，"
        f"其人力与税基纳入中央直辖。"
    )
    return {
        "success": True,
        "error_code": 200,
        "message": message,
        "action": normalized,
        "target_code": resolved,
        "target_name": display_name,
        "stance": "annexed",
        "relation": round(get_relation(relations or {}, player_key, resolved, default=0.0), 2),
        "relation_delta": 0.0,
        "reputation_delta": 0.0,
        "cost": PEACE_DIPLOMACY_COST,
        "casus_belli": False,
        "war": None,
        "annexed": True,
        "sphere_owner": player_key,
        "treaty": treaty,
        "territory_change": territory_change,
        "dispatch": {
            "kind": "war",
            "title": f"吞并{display_name}",
            "detail": message,
            "model_driver": "Logistic",
        },
        "year": ter_year,
        "turn": int(turn),
    }
