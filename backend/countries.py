"""多国容器、N×N 关系矩阵与背景国系统压力辅助（纯 Python 标准库实现）。

Milestone 1 的 `CountryState` 容器尚未进入 `backend/schemas.py`，因此本模块以普通
`dict` 构造国家条目（后续 Pydantic 模型可直接 `model_validate`）：

- `build_initial_countries(config)`：把 `eraN.json`（玩家国 + `neighbors` + 可选
  `minor_polities` / `countries`）展开为 `{country_id: {...}}` 多国字典；
- `build_relations_matrix` / `get_relation` / `adjust_relation`：全图 N×N 对称关系矩阵
  （`-100..+100`，自关系恒为 `100.0`）；
- `compute_systemic_pressure`：把背景国按时代影响力权重与立场严重度折算为系统压力
  `P_t` 及四维传导 `Δm_sys = κ_m · P_t`（对应设计方案 2.1(3) 的公式与权重表）。

本模块为 Milestone 1 纯域逻辑：不依赖 Pydantic，输入对象（省份 / 背景国 / 配置）全部
按鸭子类型兼容 `dict` 与属性对象。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from backend.palette import country_color
from backend.regime import REGIME_SPECS

METRIC_KEYS: tuple[str, ...] = ("economy", "military", "society", "diplomacy")

RELATION_MIN = -100.0
RELATION_MAX = 100.0
RELATION_SELF = 100.0
INITIAL_REPUTATION = 50.0
INITIAL_STABILITY = 0.0

# 背景国时代差异化配置：密度、系统影响力权重、目标实体数与四维传导系数 κ
ERA_BACKGROUND_CONFIG: dict[str, dict[str, Any]] = {
    "era1_ancient": {
        "bg_density": 0.35,
        "bg_influence_weight": 0.15,
        "target_entity_range": (6, 9),
        "kappa": {"economy": -0.6, "military": -0.2, "society": -0.5, "diplomacy": -1.0},
    },
    "era2_renaissance": {
        "bg_density": 0.55,
        "bg_influence_weight": 0.30,
        "target_entity_range": (10, 14),
        "kappa": {"economy": -1.0, "military": -0.3, "society": -0.7, "diplomacy": -1.4},
    },
    "era3_imperial": {
        "bg_density": 0.75,
        "bg_influence_weight": 0.55,
        "target_entity_range": (14, 20),
        "kappa": {"economy": -1.4, "military": -0.9, "society": -1.2, "diplomacy": -2.0},
    },
    "era4_modern": {
        "bg_density": 0.90,
        "bg_influence_weight": 0.70,
        "target_entity_range": (12, 18),
        "kappa": {"economy": -1.2, "military": -0.6, "society": -1.0, "diplomacy": -1.8},
    },
}

# 背景国立场严重度系数（用于系统压力折算）
STANCE_SEVERITY: dict[str, float] = {
    "independent": 0.0,
    "trade_charter": 0.0,
    "guaranteed": 0.1,
    "pressured": 0.45,
    "defending": 0.85,
    "vassal": 0.55,
    "annexed": 1.0,
}

NEUTRAL_METRICS: dict[str, float] = {key: 50.0 for key in METRIC_KEYS}


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(value)))


def _clamp_relation(value: float) -> float:
    return _clamp(value, RELATION_MIN, RELATION_MAX)


def _as_float(value: Any, default: float = 0.0) -> float:
    """`None` 安全浮点转换（避免 `0.0 or default` 把合法的 0 吞掉）。"""
    if value is None:
        return float(default)
    return float(value)


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """鸭子类型字段读取：同时支持 `Mapping` 与属性对象。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key)
        return default if value is None else value
    value = getattr(obj, key, None)
    return default if value is None else value


def _era_background_config(era_id: str) -> dict[str, Any]:
    """按完整 era_id 或时代前缀（`era1`..`era4`）解析背景国配置。"""
    era = str(era_id)
    if era in ERA_BACKGROUND_CONFIG:
        return ERA_BACKGROUND_CONFIG[era]
    for key, conf in ERA_BACKGROUND_CONFIG.items():
        if era.startswith(key.split("_", 1)[0]):
            return conf
    return ERA_BACKGROUND_CONFIG["era1_ancient"]


def _regime_class_for(era_id: str) -> str:
    spec = REGIME_SPECS.get(era_id) or REGIME_SPECS["era1_ancient"]
    return str(spec["regime_id"])


def _country_entry(
    era_id: str,
    country_id: str,
    *,
    name: str | None = None,
    display_name: str | None = None,
    tier: str = "major",
    regime_class: str | None = None,
    metrics: Mapping[str, Any] | None = None,
    stability: float = INITIAL_STABILITY,
    reputation: float = INITIAL_REPUTATION,
    cinc: float = 0.0,
    provinces: Iterable[str] | None = None,
    is_player: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造单个国家条目（统一字段名，便于后续 `CountryState.model_validate`）。"""
    entry: dict[str, Any] = {
        "id": country_id,
        "name": name or country_id,
        "display_name": display_name or name or country_id,
        "tier": tier,
        "regime_class": regime_class or _regime_class_for(era_id),
        "regime_id": regime_class or _regime_class_for(era_id),
        "metrics": dict(metrics) if metrics else dict(NEUTRAL_METRICS),
        "stability": float(stability),
        "reputation": float(reputation),
        "cinc": float(cinc),
        "color": country_color(era_id, country_id),
        "provinces": list(provinces or []),
        "is_player": bool(is_player),
    }
    if extra:
        for key, value in extra.items():
            entry.setdefault(key, value)
    return entry


def build_initial_countries(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """从 `eraN.json` 配置构造 `{country_id: CountryState 字典}`。

    - 玩家国：`tier="major"`，读取 `initial_state`、`player_cinc`、政体分类与确定性主色；
    - `neighbors`：全部 `tier="major"`（`code` 为国家 ID，`display_name` 为中文名）；
    - 可选的 `minor_polities`（默认 `tier="minor"`）与 `countries`（默认沿用条目自身
      `tier`，缺省 `major`）在不存在重名时合并进来。

    输入缺少字段时使用中性缺省（指标 50、稳定度 0、声誉 50、cinc 0），不会抛异常。
    """
    era_id = str(config.get("era_id") or "era1_ancient")
    player_regime = _regime_class_for(era_id)
    player_id = str(config.get("player_country") or "PLAYER")
    player_name = str(config.get("player_country_name") or player_id)
    initial_state = config.get("initial_state") or {}

    countries: dict[str, dict[str, Any]] = {
        player_id: _country_entry(
            era_id,
            player_id,
            name=player_name,
            display_name=player_name,
            tier="major",
            regime_class=player_regime,
            metrics=initial_state,
            stability=float(config.get("player_stability", INITIAL_STABILITY)),
            reputation=float(config.get("player_reputation", INITIAL_REPUTATION)),
            cinc=float(config.get("player_cinc", 0.0)),
            provinces=config.get("player_provinces") or [],
            is_player=True,
        )
    }

    for neighbor in config.get("neighbors") or []:
        code = str(_field(neighbor, "code", _field(neighbor, "id", "")) or "")
        if not code:
            continue
        countries.setdefault(
            code,
            _country_entry(
                era_id,
                code,
                name=str(_field(neighbor, "name", code) or code),
                display_name=str(_field(neighbor, "display_name", _field(neighbor, "name", code)) or code),
                tier=str(_field(neighbor, "tier", "major") or "major"),
                regime_class=_field(neighbor, "regime_class", None),
                metrics=_field(neighbor, "metrics", None),
                stability=_as_float(_field(neighbor, "stability", None), INITIAL_STABILITY),
                reputation=_as_float(_field(neighbor, "reputation", None), INITIAL_REPUTATION),
                cinc=_as_float(_field(neighbor, "cinc", None), 0.0),
                provinces=_field(neighbor, "provinces", None),
            ),
        )

    for section, default_tier in (("minor_polities", "minor"), ("countries", "major")):
        payload = config.get(section) or {}
        if isinstance(payload, Mapping):
            items = []
            for key, value in payload.items():
                entry = dict(value) if isinstance(value, Mapping) else {"id": str(key)}
                entry.setdefault("id", str(key))
                items.append(entry)
        else:
            items = list(payload)
        for item in items:
            code = str(_field(item, "code", _field(item, "id", "")) or "")
            if not code or code in countries:
                continue
            tier = str(_field(item, "tier", default_tier) or default_tier)
            countries[code] = _country_entry(
                era_id,
                code,
                name=str(_field(item, "name", code) or code),
                display_name=str(_field(item, "display_name", _field(item, "name", code)) or code),
                tier=tier,
                regime_class=_field(item, "regime_class", None),
                metrics=_field(item, "metrics", None),
                stability=_as_float(_field(item, "stability", None), INITIAL_STABILITY),
                reputation=_as_float(_field(item, "reputation", None), INITIAL_REPUTATION),
                cinc=_as_float(_field(item, "cinc", None), 0.0),
                provinces=_field(item, "provinces", None),
            )

    return countries


def build_relations_matrix(
    country_ids: Iterable[str],
    initial_pairs: Mapping[tuple[str, str], float] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    default_relation: float = 0.0,
) -> dict[str, dict[str, float]]:
    """构造对称 N×N 关系矩阵（自关系 `100.0`，其余初始化为 `default_relation`）。

    - 传入 `config` 时自动补齐 `player_country` 与各 `neighbor["code"]`，并写入其
      `initial_relation`；
    - 传入 `initial_pairs` 时按 `(a, b)` 对称写入（限幅 `[-100, 100]`）。
    """
    ids: list[str] = []
    for cid in country_ids or []:
        key = str(cid)
        if key and key not in ids:
            ids.append(key)

    if config:
        player = config.get("player_country")
        if player:
            player_id = str(player)
            if player_id not in ids:
                ids.append(player_id)
        for neighbor in config.get("neighbors") or []:
            code = _field(neighbor, "code", _field(neighbor, "id", None))
            if code is None:
                continue
            code_str = str(code)
            if code_str and code_str not in ids:
                ids.append(code_str)

    base = _clamp_relation(default_relation)
    matrix: dict[str, dict[str, float]] = {
        a: {b: (RELATION_SELF if a == b else base) for b in ids} for a in ids
    }

    if config:
        player = config.get("player_country")
        if player:
            player_id = str(player)
            for neighbor in config.get("neighbors") or []:
                code = _field(neighbor, "code", _field(neighbor, "id", None))
                if code is None or str(code) == player_id:
                    continue
                relation = _clamp_relation(_field(neighbor, "initial_relation", default_relation))
                _write_relation(matrix, player_id, str(code), relation)

    if initial_pairs:
        for (a, b), value in initial_pairs.items():
            a_key, b_key = str(a), str(b)
            if a_key == b_key:
                continue
            relation = _clamp_relation(value)
            _write_relation(matrix, a_key, b_key, relation)

    return matrix


def _write_relation(matrix: dict[str, dict[str, float]], a: str, b: str, relation: float) -> None:
    """对称写入关系值（按需创建缺失的行，保证矩阵可扩展）。"""
    matrix.setdefault(a, {})[b] = relation
    matrix.setdefault(b, {})[a] = relation
    matrix[a].setdefault(a, RELATION_SELF)
    matrix[b].setdefault(b, RELATION_SELF)


def get_relation(
    matrix: Mapping[str, Mapping[str, float]],
    a: str,
    b: str,
    default: float = 0.0,
) -> float:
    """读取关系值：自关系恒为 `100.0`，缺失时回退反向关系再回退 `default`。"""
    a_key, b_key = str(a), str(b)
    if a_key == b_key:
        return RELATION_SELF
    row = matrix.get(a_key) if matrix else None
    if row and b_key in row:
        return float(row[b_key])
    reverse = matrix.get(b_key) if matrix else None
    if reverse and a_key in reverse:
        return float(reverse[a_key])
    return float(default)


def adjust_relation(
    matrix: dict[str, dict[str, float]],
    a: str,
    b: str,
    delta: float,
    symmetric: bool = True,
) -> float:
    """叠加关系增量并限幅 `[-100, 100]`；`symmetric=True` 时同步更新反向关系。"""
    a_key, b_key = str(a), str(b)
    if a_key == b_key:
        return RELATION_SELF
    current = get_relation(matrix, a_key, b_key)
    updated = _clamp_relation(current + float(delta))
    matrix.setdefault(a_key, {})[b_key] = updated
    if symmetric:
        matrix.setdefault(b_key, {})[a_key] = updated
    matrix[a_key].setdefault(a_key, RELATION_SELF)
    matrix[b_key].setdefault(b_key, RELATION_SELF)
    return updated


def compute_systemic_pressure(era_id: str, background_states: Any) -> dict[str, Any]:
    """背景国系统压力：`P_t = Σ w_era · (gdp_b / Σgdp) · severity(stance_b)`。

    `background_states` 兼容列表或字典（取 `.values()`）；每项读取 `stance` 与 `gdp`
    （缺失回退 `military_strength`，再回退 `1.0`）。返回值包含时代权重与四维传导
    `metric_deltas = {m: round(κ_m · P_t, 4)}`。
    """
    conf = _era_background_config(era_id)
    weight = float(conf["bg_influence_weight"])
    kappa = dict(conf["kappa"])

    if not background_states:
        return {"pressure": 0.0, "weight": weight, "metric_deltas": {m: 0.0 for m in METRIC_KEYS}}

    if isinstance(background_states, Mapping):
        states = list(background_states.values())
    elif isinstance(background_states, Iterable) and not isinstance(background_states, (str, bytes)):
        states = list(background_states)
    else:
        states = [background_states]

    gdp_values: list[float] = []
    severities: list[float] = []
    for state in states:
        gdp = _field(state, "gdp", None)
        if gdp is None:
            gdp = _field(state, "military_strength", None)
        if gdp is None:
            gdp = 1.0
        gdp_values.append(max(0.0, float(gdp)))
        stance = str(_field(state, "stance", "independent")).strip().lower()
        severities.append(float(STANCE_SEVERITY.get(stance, 0.0)))

    total_gdp = sum(gdp_values)
    if total_gdp <= 0.0:
        pressure = 0.0
    else:
        pressure = sum(
            weight * (gdp / total_gdp) * severity
            for gdp, severity in zip(gdp_values, severities)
        )

    metric_deltas = {metric: round(float(kappa.get(metric, 0.0)) * pressure, 4) for metric in METRIC_KEYS}
    return {"pressure": round(pressure, 6), "weight": weight, "metric_deltas": metric_deltas}
