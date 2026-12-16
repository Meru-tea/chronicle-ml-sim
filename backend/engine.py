"""通用跨时代状态机：完全由 era_config + ModelGateway 驱动，无时代分支。"""

from __future__ import annotations

import copy
import functools
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# `EngineError` 已迁移到 `backend.errors`，此处 re-export 保证
# `backend.engine.EngineError is backend.errors.EngineError`，旧调用方无需改动。
from .errors import EngineError
from .inference import METRIC_KEYS, ModelGateway
from .paths import get_resource_path
from .regime import (
    REGIME_COOLDOWN_TURNS,
    REGIME_SPECS,
    find_regime_action,
    get_regime_summary,
    init_regime_state,
    refresh_regime_view,
    regime_macro_multiplier,
    tick_regime_turn,
)

from .countries import (
    adjust_relation,
    build_initial_countries,
    build_relations_matrix,
    get_relation,
)
from .code_aliases import resolve_actor_code
from .minor_country_fsm import (
    ACTION_COSTS,
    FSM_ACTIONS,
    act_on_background_country,
    compute_background_pressure,
    resolve_background_target,
    step_background_states,
)
from .province_actions import (
    act_province as apply_province_action,
    load_era_provinces,
    sync_country_province_aggregates,
)
from .diplomacy_matrix import (
    call_to_arms_relation_cost,
    compute_diplomacy_score,
    evaluate_call_to_arms,
    step_reputation,
)
from .military import combat_power, strength_to_cinc
from .palette import country_color
from .stability import (
    ERA_STABILITY_ALPHA,
    stability_macro_multipliers,
    stability_metric_drifts,
    stability_positive_metric_multipliers,
    stability_tier,
    stability_to_score,
    step_stability,
)

from . import event_engine
# [OWNER:B1] 政体注册表（v3 §3）：单一真相源 + 兼容投影
from . import polities as polity_registry
# [OWNER:B2] 属国 / 殖民地系统（v3 §4）
from . import subjects as subjects_module
# [OWNER:B3] 泛化战争 / 积分预算和谈（v3 §5）
from . import peace as peace_module
from . import wars as wars_module
from .code_aliases import load_code_aliases

logger = logging.getLogger(__name__)

ERA_ORDER = ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")
VALID_DIFFICULTIES = ("standard", "hardcore")
MAX_CRISIS_TURNS = 2
# 单个 AI 邻国两次敌对行动（最后通牒 / 禁运 / 反玩家包围网）之间至少间隔的回合数。
HOSTILE_COOLDOWN_TURNS = 2
# 邻国聚类缓存的容量上限：超限即整体清空，防止长局内存无限增长。
NEIGHBOR_CLUSTER_CACHE_LIMIT = 512
# 每回合允许的敌对行动总数（宣战不计入，保持原有宣战节奏）。
MAX_HOSTILE_ACTIONS_PER_TURN = 1
HOSTILE_DISPATCH_KINDS = frozenset({"ultimatum", "embargo", "coalition"})


def _locked(method: Callable[..., Any]) -> Callable[..., Any]:
    """用引擎级 RLock 串行化公开的状态读写方法（RLock 允许 `_require_state` 重入 `start_era`）。"""

    @functools.wraps(method)
    def wrapper(self: "SimulationEngine", *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


# Phase 2：背景国系统压力传导的温和缩放（保护四时代玩法基线）
SYSTEMIC_PRESSURE_SCALE = 0.05

# E4：事件库目录缓存（每个时代只解析一次 JSON）
_EVENT_CATALOG_CACHE: dict[str, list[dict[str, Any]]] = {}

# E4：事件选项对四维/稳定度/条约的振幅校准系数（默认 1.0 = 完全采用事件库数值）
EVENT_EFFECT_SCALE = 1.0


def _event_catalog(era_id: str) -> list[dict[str, Any]]:
    """返回当前时代的事件库（每时代 20 个 + 14 个通用模板，全库 94 个）。

    旧版 `config["historical_events"]` 继续由 `_maybe_trigger_event` 优先按年份抢占，
    因此这里不传 `state`，避免史实事件在动态事件池里重复竞争。
    """
    key = str(era_id or "")
    catalog = _EVENT_CATALOG_CACHE.get(key)
    if catalog is None:
        try:
            catalog = event_engine.load_era_event_catalog(key)
        except Exception:  # pragma: no cover - 事件库缺失时优雅降级
            logger.warning("加载事件库失败，回退空目录：%s", key, exc_info=True)
            catalog = []
        _EVENT_CATALOG_CACHE[key] = catalog
    return catalog


def _neutral_prediction() -> dict[str, Any]:
    """无最新 ML 预测时的中性投影（仅供无副作用的预警计算）。"""
    return {
        "stacking_consensus": {"war_risk": 0.35, "label": "中等风险", "weight_note": ""},
        "bayes_crisis_prob": 0.25,
        "is_anomaly": False,
    }


def _dynamic_event_catalog(state: Any) -> list[dict[str, Any]]:
    """事件库中剔除旧版史实事件 ID 后的动态候选池（避免与年份脚本重复竞争）。"""
    config = getattr(state, "config", None) or {}
    historical_ids = {
        str(event.get("id"))
        for event in (config.get("historical_events") or [])
        if isinstance(event, dict) and event.get("id")
    }
    return [
        event
        for event in _event_catalog(getattr(state, "era_id", ""))
        if str(event.get("id")) not in historical_ids
    ]


_EVENT_PASSTHROUGH_KEYS = {
    "treaty",
    "queue_chain",
    "province",
    "set_flags",
    "flags",
    "clear_flags",
}


def _scale_event_effects(value: Any, factor: float) -> Any:
    """按 ``factor`` 缩放事件效果的数值振幅（用于平衡校准，结构化字段保持原样）。"""
    if isinstance(value, dict):
        return {
            key: (
                item
                if key in _EVENT_PASSTHROUGH_KEYS
                else _scale_event_effects(item, factor)
            )
            for key, item in value.items()
        }
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value) * float(factor), 4)
    return value

RELATION_BANDS = (
    (60.0, "同盟"),
    (25.0, "友好"),
    (-10.0, "中立"),
    (-40.0, "紧张"),
    (-100.0, "敌对"),
)

# 外交动作 -> map_states.status，供前端贝塞尔连线枚举着色。
ACTION_STATUS = {
    "improve_relations": "active",
    "alliance": "allied",
    "trade_pact": "trade",
    "non_aggression_pact": "truce",
    "deterrence": "deterrence",
    "declare_war": "at_war",
}

RELATION_GATES = {
    "alliance": 35.0,
    "trade_pact": 0.0,
    "non_aggression_pact": -25.0,
}

TREATY_ACTIONS = ("alliance", "trade_pact", "non_aggression_pact")
#: 构成「停战期」的条约类型（v3 §3.3：停战必须对玩家与 AI 同等生效，且必须有界）。
TRUCE_TREATY_TYPES: frozenset[str] = frozenset({"truce", "non_aggression", "peace"})
#: 开局条约未带到期回合时合成的停战期限（回合）。
TRUCE_TREATY_TURNS = 4
# 外交动作 -> state.treaties.type（事件引擎据此判定 allied / trade / truce 状态）
TREATY_KIND = {
    "alliance": "alliance",
    "trade_pact": "trade",
    "non_aggression_pact": "truce",
}
PEACE_ACTIONS = (
    "improve_relations",
    "alliance",
    "trade_pact",
    "non_aggression_pact",
    "deterrence",
    "declare_war",
)
WARTIME_ACTIONS: dict[str, dict[str, Any]] = {
    "war_offensive": {"label": "正面强攻", "cost": 1},
    "war_flank": {"label": "侧翼穿插", "cost": 1},
    "war_defensive": {"label": "纵深固守", "cost": 1},
    "war_blockade": {"label": "破交封锁", "cost": 1},
    "war_guerrilla": {"label": "资助敌后游击", "cost": 1},
    "war_call_ally": {
        "label": "号召盟友参战",
        "cost": 0,
        "hint": "0 外交点 · 按战局胜率消耗盟国好感度，低胜算可能拒战并撕盟",
    },
    "war_mobilize": {"label": "战时总动员", "cost": 1},
    "sue_peace": {"label": "停战和谈", "cost": 1},
}

TACTICAL_STANCE_ACTIONS = frozenset(
    {"war_offensive", "war_flank", "war_defensive", "war_blockade"}
)

ENEMY_STANCE_CN = {
    "counter_offensive": "反攻突击",
    "fortify": "坚壁清野",
    "encircle": "钳形包抄",
    "attrition_raid": "破交袭扰",
}

PLAYER_STANCE_CN = {
    "offensive": "正面强攻",
    "flank": "侧翼穿插",
    "defensive": "纵深固守",
    "blockade": "破交封锁",
    "balanced": "均衡布阵",
}

MINOR_ACTIONS: dict[str, dict[str, Any]] = {
    "guarantee_independence": {"label": "担保独立", "cost": 1},
    "court_minor": {"label": "拉拢建交", "cost": 1},
    "aid_resistance": {"label": "军援抵抗", "cost": 1},
    "minor_trade": {"label": "贸易特许", "cost": 1},
    "demand_vassalage": {"label": "要求朝贡 / 纳入势力范围", "cost": 2},
}

MINOR_STANCE_CN = {
    "independent": "独立自主",
    "pressured": "遭受施压",
    "defending": "保卫战中",
    "vassal": "势力附庸",
    "annexed": "已被吞并",
}

METRIC_CN_FALLBACK = {
    "economy": "经济",
    "military": "军备",
    "society": "社会",
    "diplomacy": "外交",
}

MODEL_LABELS = {
    "war_risk_model": "开战风险",
    "macro_regressor": "宏观回归",
    "cart_model": "CART",
    "war_outcome_model": "SVM 决算",
    "neural_minister": "神经网络大臣",
    "linear_minister": "线性大臣",
    "tree_minister": "树模型大臣",
    "svm_minister": "SVM 大臣",
    "event_bayes_model": "朴素贝叶斯",
    "stacking_model": "Stacking",
    "cabinet_models": "四顾问内阁",
    "kmeans_model": "KMeans",
    "gmm_model": "GMM",
    "lda_model": "LDA",
    "knn_model": "kNN",
}


def _year_label(year: int) -> str:
    """把历史年份格式化为中文标签，公元前用负数年份表示。"""
    return f"公元前{abs(int(year))}年" if int(year) < 0 else f"{int(year)}年"


def relation_status(relation: float) -> str:
    for threshold, label in RELATION_BANDS:
        if relation >= threshold:
            return label
    return "敌对"


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _interpolate_series(
    series: list[dict[str, Any]], year: int, key: str, default: float
) -> float:
    if not series:
        return default
    ordered = sorted(series, key=lambda item: int(item.get("year", 0)))
    if year <= int(ordered[0].get("year", 0)):
        return float(ordered[0].get(key, default))
    if year >= int(ordered[-1].get("year", 0)):
        return float(ordered[-1].get(key, default))
    for left, right in zip(ordered, ordered[1:]):
        y0, y1 = int(left.get("year", 0)), int(right.get("year", 0))
        if y0 <= year <= y1 and y1 > y0:
            ratio = (year - y0) / (y1 - y0)
            v0, v1 = float(left.get(key, default)), float(right.get(key, default))
            return v0 + (v1 - v0) * ratio
    return float(ordered[-1].get(key, default))


def _resolve_metric_entry(
    models_metrics: dict[str, Any], key: str
) -> dict[str, Any] | None:
    """按契约键取指标；新脚本把四顾问指标收在 cabinet_models.metrics 下时回退查找。"""
    item = models_metrics.get(key)
    if isinstance(item, dict):
        return item
    if item is not None:
        return {"metrics": item}
    cabinet = models_metrics.get("cabinet_models")
    if isinstance(cabinet, dict):
        nested = cabinet.get("metrics") if isinstance(cabinet.get("metrics"), dict) else cabinet
        value = nested.get(key) if isinstance(nested, dict) else None
        if isinstance(value, dict):
            return {"metrics": value}
    return None


def _metric_digest(key: str, value: dict[str, Any]) -> list[dict[str, Any]]:
    """把 metrics.json 的嵌套指标压成图鉴可直接渲染的测试集指标胶囊。"""
    if not isinstance(value, dict):
        return []
    label = MODEL_LABELS.get(key, key)
    pills: list[dict[str, Any]] = []

    def add(text: str, raw: Any) -> None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            return
        if isinstance(raw, float):
            raw = round(raw, 4)
        pills.append({"label": text, "value": raw, "model": key})

    if key == "cabinet_models" and isinstance(value.get("linear_minister"), dict):
        for minister in (
            "linear_minister",
            "tree_minister",
            "svm_minister",
            "neural_minister",
        ):
            entry = value.get(minister)
            if isinstance(entry, dict):
                pills.extend(_metric_digest(minister, entry))
        return pills

    test = value.get("test")
    if isinstance(test, dict):
        if isinstance(test.get("accuracy"), (int, float)):
            add(f"{label} 测试准确率", test["accuracy"])
        if isinstance(test.get("roc_auc"), (int, float)):
            add(f"{label} ROC-AUC", test["roc_auc"])
        if isinstance(test.get("silhouette"), (int, float)):
            add(f"{label} 测试轮廓系数", test["silhouette"])
        nested_r2 = []
        for stats in test.values():
            if not isinstance(stats, dict):
                continue
            r2 = stats.get("r2")
            if r2 is None and isinstance(stats.get("test"), dict):
                r2 = stats["test"].get("r2")
            if isinstance(r2, (int, float)):
                nested_r2.append(float(r2))
        if nested_r2:
            add(f"{label} 测试平均 R²", sum(nested_r2) / len(nested_r2))

    for field, text in (
        ("test_boundary_accuracy", "LDA 测试边界准确率"),
        ("val_boundary_accuracy", "LDA 验证边界准确率"),
        ("gmm_threshold", "GMM 阈值"),
        ("n_clusters", "KMeans 簇数"),
        ("reference_rows", "kNN 参考切片"),
    ):
        if field in value:
            add(text, value[field])
    if "leaves" in value and "depth" in value:
        add("CART 叶数/深度", f"{value['leaves']} / {value['depth']}")
    return pills


@dataclass
class GameState:
    era_id: str
    config: dict[str, Any]
    gateway: ModelGateway
    current_turn: int
    year: int
    metrics: dict[str, float]
    sliders: dict[str, float]
    budget_limit: float
    diplomacy_points: int
    neighbors: list[dict[str, Any]]
    difficulty: str = "standard"
    # [OWNER:B1] 外交点累计上限（§3.3：每回合 +3，上限 12）
    diplomacy_points_cap: int = 12
    # [OWNER:B1] 政体注册表：唯一真相源，countries / neighbors / minor_states 均为投影
    polities: dict[str, dict[str, Any]] = field(default_factory=dict)
    # [OWNER:B1] 配置层初始外交圈（AI 敌对行动仍按核心圈节奏结算，避免全局 AI 同时施压）
    core_neighbor_codes: list[str] = field(default_factory=list)
    # [OWNER:B2] 属国（附庸 / 朝贡国，有国家码）与殖民地（无国家码，指向省份集）
    subjects: dict[str, dict[str, Any]] = field(default_factory=dict)
    colonies: dict[str, dict[str, Any]] = field(default_factory=dict)
    # [OWNER:B3] 泛化战争记录与和谈会议
    wars: dict[str, dict[str, Any]] = field(default_factory=dict)
    peace_conference: dict[str, dict[str, Any]] = field(default_factory=dict)
    map_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    history_series: list[dict[str, Any]] = field(default_factory=list)
    active_event: dict[str, Any] | None = None
    fired_events: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    action_log: list[str] = field(default_factory=list)
    game_over: bool = False
    endless_mode: bool = False
    victory_status: str = "ongoing"
    end_report: dict[str, Any] | None = None
    dynamic_last_turn: int = -10
    last_turn_summary: list[str] = field(default_factory=list)
    active_wars: dict[str, dict[str, Any]] = field(default_factory=dict)
    territory_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    occupied_territories: dict[str, str] = field(default_factory=dict)
    minor_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    world_dispatches: list[dict[str, Any]] = field(default_factory=list)
    dispatch_seq: int = 0
    crisis_turns: int = 0
    breached_metrics: list[str] = field(default_factory=list)
    diplomacy_availability: dict[str, dict[str, Any]] = field(default_factory=dict)
    base_budget_limit: float = 60.0
    regime_state: dict[str, Any] = field(default_factory=dict)
    # —— v2 架构升级：稳定度 / 外交声誉 / 多国容器 / 关系矩阵 / 条约 ——
    stability: float = 0.0
    reputation: float = 50.0
    countries: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: dict[str, dict[str, float]] = field(default_factory=dict)
    treaties: list[dict[str, Any]] = field(default_factory=list)
    # —— Phase 2 运行时：省份表 / 扩张配置 / HRE 系统 / 背景国系统压力 ——
    provinces: dict[str, dict[str, Any]] = field(default_factory=dict)
    # 省份静态初始值快照（用于判定「发生过状态变更」并下发 province_overrides）
    province_baseline: dict[str, dict[str, Any]] = field(default_factory=dict)
    expansion_config: dict[str, Any] = field(default_factory=dict)
    hre_system: dict[str, Any] = field(default_factory=dict)
    systemic_pressure: dict[str, Any] = field(default_factory=dict)
    # 本回合待结算的外交声誉事件（由外交动作写入，next_turn 统一演进后清空）
    reputation_events: list[str] = field(default_factory=list)
    # —— E4 事件引擎：外交记忆 / 旗标 / 事件链 / 冷却与最近 ML 预测 ——
    diplomacy_memory: list[dict[str, Any]] = field(default_factory=list)
    event_flags: set[str] = field(default_factory=set)
    pending_event_chains: list[dict[str, Any]] = field(default_factory=list)
    event_cooldowns: dict[str, int] = field(default_factory=dict)
    event_category_last_turn: dict[str, int] = field(default_factory=dict)
    event_history: list[dict[str, Any]] = field(default_factory=list)
    event_last_fired_turn: dict[str, int] = field(default_factory=dict)
    category_last_fired_turn: dict[str, int] = field(default_factory=dict)
    event_last_turn: int = 0
    last_event_turn: int = 0
    last_prediction: dict[str, Any] | None = None
    # AI 邻国敌对行动冷却：code → 最早可再次采取敌对行动的回合（含该回合之前均跳过）
    hostile_cooldowns: dict[str, int] = field(default_factory=dict)

    def ml_state(self) -> dict[str, float]:
        """推理用状态视图：四维指标 + v2 玩法特征（stability/reputation/technology/manpower_ratio）。

        ``technology`` 取玩家军事科技（0–100，缺失时 50）；``manpower_ratio`` 取
        现役军 / 兵源池比值（0–1，缺失或兵源池为 0 时 0.5），与 ``train_v2`` 的
        派生口径及推理侧中性缺省值一致。所有 gateway 调用都应传入本视图，避免
        只用 ``metrics`` 导致 v2 特征永远走缺省值。
        """
        payload: dict[str, float] = {
            key: float(self.metrics.get(key, 0.0)) for key in METRIC_KEYS
        }
        payload["stability"] = float(self.stability)
        payload["reputation"] = float(self.reputation)
        player_code = str(self.config.get("player_country", "PLAYER"))
        player = self.countries.get(player_code) or {}

        def _number(value: Any, fallback: float) -> float:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            return fallback

        payload["technology"] = _number(player.get("technology"), 50.0)
        pool = _number(player.get("manpower_pool"), 0.0)
        standing = _number(player.get("standing_army"), 0.0)
        ratio = standing / pool if pool > 0.0 else 0.5
        payload["manpower_ratio"] = max(0.0, min(1.0, ratio))
        return payload


class SimulationEngine:
    """跨时代状态机服务。单进程内持有一个活动对局。"""

    def __init__(
        self,
        models_root: str | Path | None = None,
        config_root: str | Path | None = None,
        gateway_factory: Callable[[str, dict[str, Any]], ModelGateway] | None = None,
    ) -> None:
        self.config_root = (
            Path(config_root) if config_root is not None else get_resource_path("backend/era_configs")
        )
        self.models_root = (
            Path(models_root) if models_root is not None else get_resource_path("models")
        )
        self.gateway_factory = gateway_factory
        self.state: GameState | None = None
        self._lock = threading.RLock()
        self._configs: dict[str, dict[str, Any]] = {}
        self._gateways: dict[str, ModelGateway] = {}
        self._map_features_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._neighbor_cluster_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    # --------------------------------------------------------------- config io
    @_locked
    def load_era_config(self, era_id: str) -> dict[str, Any]:
        if era_id in self._configs:
            return self._configs[era_id]
        stem = era_id.split("_", 1)[0]
        candidates = [self.config_root / f"{stem}.json", self.config_root / f"{era_id}.json"]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            raise EngineError(f"时代配置不存在：{stem}.json / {era_id}.json", 404)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EngineError(f"时代配置解析失败：{era_id}: {exc}", 500) from exc
        if config.get("era_id") != era_id:
            raise EngineError(f"时代配置 era_id 不匹配：{era_id}", 500)
        self._configs[era_id] = config
        return config

    def _try_load_config(self, era_id: str) -> dict[str, Any] | None:
        try:
            return self.load_era_config(era_id)
        except EngineError:
            return None

    def _gateway(self, era_id: str, config: dict[str, Any]) -> ModelGateway:
        if era_id not in self._gateways:
            if self.gateway_factory is not None:
                self._gateways[era_id] = self.gateway_factory(era_id, config)
            else:
                self._gateways[era_id] = ModelGateway(era_id, config, models_root=self.models_root)
        return self._gateways[era_id]

    # ------------------------------------------------------------------ state
    def _default_sliders(self, config: dict[str, Any]) -> dict[str, float]:
        return {
            str(item["key"]): float(item.get("default", 0.0))
            for item in config.get("sliders", [])
        }

    def _require_state(self, era_id: str | None = None) -> GameState:
        if self.state is None:
            if era_id:
                self.start_era(era_id)
                return self.state  # type: ignore[return-value]
            raise EngineError("尚未开始任何时代，请先调用 /api/era/start", 409)
        if era_id is not None and self.state.era_id != era_id:
            raise EngineError(
                f"当前活动时代为 {self.state.era_id}，与请求的 {era_id} 不一致", 409
            )
        return self.state

    @_locked
    def start_era(self, era_id: str, difficulty: str = "standard") -> dict[str, Any]:
        if era_id not in ERA_ORDER:
            raise EngineError(f"未知时代：{era_id}", 404)
        if difficulty not in VALID_DIFFICULTIES:
            raise EngineError(f"不支持的难度：{difficulty}", 400)
        config = self.load_era_config(era_id)
        gateway = self._gateway(era_id, config)
        self._neighbor_cluster_cache.clear()
        meta = config["era_meta"]
        sliders = self._default_sliders(config)
        neighbors: list[dict[str, Any]] = []
        for item in config.get("neighbors", []):
            neighbors.append(
                {
                    "code": str(item["code"]),
                    "name": str(item.get("name", item["code"])),
                    "display_name": str(item.get("display_name", item["code"])),
                    "centroid": list(item.get("centroid", [0.0, 0.0])),
                    "relation": float(item.get("initial_relation", 0.0)),
                    "cinc": float(item.get("cinc", 0.05)),
                    "historical_relations": list(item.get("historical_relations") or []),
                    "status": "active",
                    "diplomacy_status": relation_status(float(item.get("initial_relation", 0.0))),
                    "war_risk": 0.0,
                    "truce_until_turn": 0,
                    "action_availability": {},
                }
            )
        state = GameState(
            era_id=era_id,
            config=config,
            gateway=gateway,
            current_turn=1,
            year=int(meta["start_year"]),
            metrics={key: float(config["initial_state"].get(key, 0.0)) for key in METRIC_KEYS},
            sliders=sliders,
            budget_limit=float(config.get("budget_limit", 100.0)),
            base_budget_limit=float(config.get("budget_limit", 100.0)),
            diplomacy_points=int(config.get("diplomacy_points_per_turn", 3)),
            diplomacy_points_cap=int(config.get("diplomacy_points_cap", 12) or 12),
            neighbors=neighbors,
            difficulty=difficulty,
            stability=float(config.get("stability_init", 0.0)),
            reputation=float(config.get("reputation_init", 50.0)),
        )
        # v2 多国容器 + 军事档案 + N×N 关系矩阵（先于 _build_map_states 初始化，_strength 需要读取）
        state.countries = build_initial_countries(config)
        # Phase 2：并入扩张配置层（主要国 / 背景国 / era2 的 18 个 HRE 实体）
        state.expansion_config = self._load_expansion_config(era_id)
        self._merge_expansion_countries(state)
        self._apply_military_profiles(state)
        state.relations = build_relations_matrix(state.countries.keys(), config=config)
        for neighbor in state.neighbors:
            relation = float(neighbor.get("relation", 0.0))
            player_code = str(config.get("player_country", "PLAYER"))
            state.relations.setdefault(player_code, {})[str(neighbor["code"])] = relation
            state.relations.setdefault(str(neighbor["code"]), {})[player_code] = relation
        self._merge_expansion_relations(state)
        self._sync_countries_state(state)
        state.hre_system = copy.deepcopy(state.expansion_config.get("hre_system") or {}) if state.expansion_config else {}
        state.treaties = (
            copy.deepcopy(state.expansion_config.get("initial_treaties") or [])
            if state.expansion_config
            else []
        )
        state.provinces = load_era_provinces(era_id)
        state.province_baseline = self._snapshot_province_baseline(state.provinces)
        if state.provinces:
            sync_country_province_aggregates(state.countries, state.provinces)
        state.minor_states = self._init_minor_states(state)
        # [OWNER:B1] 构建政体注册表，并把 countries / neighbors / minor_states 投影为视图
        state.core_neighbor_codes = [str(n["code"]) for n in state.neighbors]
        self._rebuild_polities(state)
        # HRE 皇帝开局轻效果（声誉 +5、选侯关系 +10）；无皇帝系统时为空操作。
        self._apply_hre_emperor_init_bonus(state)
        # [OWNER:B2] 开局属国 / 殖民地名册（省份匹配失败不报错，记 unmatched_regions）
        subjects_module.init_subjects(state)
        # [OWNER:B3] v3 §5：开战场清空泛化战争与和谈会议（保证全新一局无残留）
        state.wars = {}
        state.peace_conference = {}
        state.systemic_pressure = self._init_systemic_pressure(state)
        state.map_states = self._build_map_states(state)
        init_pred = state.gateway.predict_cabinet_and_stacking(
            state.ml_state(), state.sliders, state.neighbors
        )
        init_lda = state.gateway.predict_lda_scalar(
            state.ml_state(), state.sliders, state.neighbors
        )
        cluster_matches = self._count_same_cluster_neighbors(state)
        state.regime_state = init_regime_state(
            era_id,
            prediction=init_pred,
            metrics=state.metrics,
            lda_scalar=init_lda,
            cluster_match_count=cluster_matches,
        )
        state.last_prediction = copy.deepcopy(init_pred)
        state.event_last_turn = 0
        state.history_series = [self._history_point(state)]
        for event in config.get("historical_events", []):
            if int(event.get("year", 0)) == state.year:
                state.active_event = copy.deepcopy(event)
                break
        diff_label = "铁人硬核" if difficulty == "hardcore" else "历史标准"
        state.action_log.append(
            f"{_year_label(state.year)}，{config.get('player_country_name', state.era_id)} 进入《{meta['title']}》剧本（{diff_label}）。"
        )
        self.state = state
        return self._start_payload(state)

    def _init_minor_states(self, state: GameState) -> dict[str, dict[str, Any]]:
        """初始化所有自主背景小国：赋予独立军力、抵抗意志与对玩家倾向，拒绝“无主荒地”。"""
        geo_index = self._map_feature_index(state)
        player_code = str(state.config.get("player_country", ""))
        major_codes = {player_code} | {str(n["code"]) for n in state.neighbors}
        expand_map = state.config.get("expandable_territories") or {}
        player_cinc = max(0.02, float(state.config.get("player_cinc", 0.1)))

        ordered_codes: list[str] = []
        for targets in expand_map.values():
            for c in targets or []:
                sc = str(c)
                if sc and sc not in major_codes and sc not in ordered_codes:
                    ordered_codes.append(sc)
        for bg in state.config.get("background_polities") or []:
            sc = str(bg.get("code", ""))
            if sc and sc not in major_codes and sc not in ordered_codes and sc in geo_index:
                ordered_codes.append(sc)

        minors: dict[str, dict[str, Any]] = {}
        bg_lookup = {str(bg.get("code", "")): bg for bg in state.config.get("background_polities") or []}
        for idx, code in enumerate(ordered_codes):
            feat = geo_index.get(code) or {}
            bg = bg_lookup.get(code) or {}
            seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(code)) + idx * 13
            mil_ratio = 0.24 + (seed % 26) * 0.014  # 约玩家军力的 24%~60%
            mil = round(max(0.018, min(0.095, player_cinc * mil_ratio)), 4)
            will = round(58.0 + (seed % 26), 1)  # 58~83 抵抗意志，小国默认顽强自保
            incl = round(float(bg.get("relation", (seed % 31) - 10)), 1)  # -10 ~ +20
            display_name = str(feat.get("display_name") or bg.get("display_name") or code)
            name = str(feat.get("name") or bg.get("name") or display_name)
            centroid = list(feat.get("centroid") or bg.get("centroid") or [0.0, 0.0])
            minors[code] = {
                "code": code,
                "name": name,
                "display_name": display_name,
                "centroid": centroid,
                "military_strength": mil,
                "resistance_will": will,
                "inclination": incl,
                "stance": "independent",
                "guaranteed_by_player": False,
                "trade_charter": False,
                "sphere_owner": None,
                "sphere_owner_name": None,
                "aggressor_code": None,
                "aggressor_name": None,
                "defense_progress": 0.0,
                "pressure_turns": 0,
                "defense_turns": 0,
                "aided_this_turn": False,
                "cooldown_until_turn": 0,
                "cluster_id": -1,
                "cluster_label": "",
                "war_risk": 0.15,
                "action_availability": {},
            }
        return minors

    # =============================================== [OWNER:B1] 政体注册表
    def _polity_code_aliases(self, state: GameState) -> dict[str, str]:
        """当前时代的 `code_aliases.json` 映射（语义码 -> GeoJSON 码）。"""
        try:
            table = load_code_aliases()
        except Exception:  # pragma: no cover - 别名表缺失时优雅降级
            logger.warning("加载 code_aliases 失败，回退空别名表", exc_info=True)
            return {}
        era_id = str(state.era_id or "").strip().lower()
        if era_id in table:
            return dict(table[era_id])
        head = era_id.split("_", 1)[0]
        for key, mapping in table.items():
            if key.split("_", 1)[0] == head:
                return dict(mapping)
        return {}

    def _great_power_codes(self, state: GameState) -> set[str]:
        """大国集合：玩家 + 核心外交圈 + 扩张层主要国（决定 `tier="great"`）。"""
        codes = {str(state.config.get("player_country", "PLAYER")).upper()}
        codes.update(str(code).upper() for code in state.core_neighbor_codes)
        expansion = state.expansion_config or {}
        for item in expansion.get("major_countries") or []:
            code = str(item.get("code") or item.get("id") or "").strip().upper()
            if code:
                codes.add(code)
        return codes

    def _rebuild_polities(self, state: GameState) -> None:
        """由 `countries ∪ minor_states` 重建注册表（别名去重），再投影三个兼容容器。"""
        state.polities = polity_registry.build_polities(
            state.config,
            state.countries,
            state.neighbors,
            state.minor_states,
            state.relations,
            self._polity_code_aliases(state),
            treaties=state.treaties,
            great_codes=self._great_power_codes(state),
            default_regime_class=self._default_regime_class(state.era_id),
        )
        self._sync_polities(state)

    def _sync_polities(self, state: GameState) -> None:
        """校准注册表动态字段并把 `countries / neighbors` 重投影为视图。

        `minor_states` 保持原键（背景国 FSM 以 GeoJSON 码索引），仅在政体上记
        `minor_key` 供路由；因此视图投影不重建 `minor_states` 本身。
        """
        polities = state.polities
        if not polities:
            return
        player_code = str(state.config.get("player_country", "PLAYER"))
        aliases = self._polity_code_aliases(state)

        # 1) 吸收运行时新增条目（合成邻居 / 事件新增国家 / FSM 镜像条目）
        for code, entry in list(state.countries.items()):
            key = str(code).strip().upper()
            if key in polities or not isinstance(entry, dict):
                continue
            kind = polity_registry.infer_kind(key, entry)
            polities[key] = polity_registry._base_polity(
                key,
                entry,
                tier=polity_registry.normalize_tier(entry.get("tier"), kind),
                kind=kind,
                default_regime_class=self._default_regime_class(state.era_id),
            )
            polities[key]["is_synthetic"] = True
        # 1b) 吸收**拥有省份但未注册**的底图政体（§2.1 要求 owner_id 必须可解析；
        #     决策 Q6 要求每一个国家都可外交）。省份重做后底图国家（加拿大、丹麦、
        #     清国等）会拥有省份，必须自动入册，否则它们在地图上不可点、不可外交。
        geo_index = self._map_feature_index(state)
        province_owners: dict[str, int] = {}
        for province in (state.provinces or {}).values():
            if not isinstance(province, dict):
                continue
            owner = str(province.get("owner_id") or "").strip().upper()
            if owner and not owner.startswith("BG"):
                province_owners[owner] = province_owners.get(owner, 0) + 1
        # 扩张配置可声明省份归属别名（如 era3 的 HUN 省归并 AUT），
        # 避免为已合并政体再合成一个新的底图政体。
        configured_owner_aliases: dict[str, str] = {}
        raw_owner_aliases = (state.expansion_config or {}).get("province_owner_aliases") or {}
        if isinstance(raw_owner_aliases, dict):
            for raw_from, raw_to in raw_owner_aliases.items():
                from_code = str(raw_from or "").strip().upper()
                to_code = str(raw_to or "").strip().upper()
                if from_code and to_code and from_code != to_code:
                    configured_owner_aliases[from_code] = to_code
        for owner, count in province_owners.items():
            if owner in polities:
                continue
            configured_target = configured_owner_aliases.get(owner)
            if configured_target and configured_target in polities:
                resolved = configured_target
            else:
                resolved = polity_registry.resolve_polity_code(polities, owner, aliases)
            if resolved is not None:
                # 别名命中：把省份归属改写到规范码，避免出现「同一政体两个码」。
                for province in (state.provinces or {}).values():
                    if (
                        isinstance(province, dict)
                        and str(province.get("owner_id") or "").strip().upper() == owner
                    ):
                        province["owner_id"] = resolved
                        province["controller_id"] = resolved
                        cores = province.get("core_ids")
                        if isinstance(cores, list):
                            province["core_ids"] = [
                                resolved if str(c).strip().upper() == owner else c for c in cores
                            ]
                continue
            feat = geo_index.get(owner) or {}
            polities[owner] = polity_registry._base_polity(
                owner,
                {
                    "id": owner,
                    "name": str(feat.get("name") or owner),
                    "display_name": str(feat.get("display_name") or owner),
                    "centroid": list(feat.get("centroid") or [0.0, 0.0]),
                    "tier": "regional" if count >= 3 else "minor",
                    "metrics": {"economy": 40.0, "military": 35.0, "society": 40.0, "diplomacy": 40.0},
                    "cinc": 0.03,
                },
                tier="regional" if count >= 3 else "minor",
                kind="state",
                default_regime_class=self._default_regime_class(state.era_id),
            )
            polities[owner]["from_provinces"] = True
            polities[owner]["province_count"] = count
        for neighbor in state.neighbors:
            if not isinstance(neighbor, dict):
                continue
            code = str(neighbor.get("code", "")).strip().upper()
            if not code or code in polities:
                continue
            kind = polity_registry.infer_kind(code, neighbor)
            polities[code] = polity_registry._base_polity(
                code,
                neighbor,
                tier=polity_registry.normalize_tier(neighbor.get("tier"), kind),
                kind=kind,
                default_regime_class=self._default_regime_class(state.era_id),
            )
            polities[code]["is_synthetic"] = True

        # 1b2) 底图/剧本显示名覆盖（避免把伏尔加保加尔与第二保加利亚帝国混淆）
        owner_name_overrides = (state.expansion_config or {}).get("province_owner_names") or {}
        if isinstance(owner_name_overrides, dict):
            for raw_code, raw_name in owner_name_overrides.items():
                polity = polities.get(str(raw_code).strip().upper())
                if isinstance(polity, dict) and str(raw_name or "").strip():
                    polity["display_name"] = str(raw_name).strip()

        # 1c) 首都分配（地图星标 + 攻占首都战分加成的依据；幂等，已有首都保留）
        polity_registry.assign_capital_provinces(state)

        # 2) 刷新动态字段：关系 / 条约 / 停战 / 交战 / 领土 / 小国 FSM 视图
        at_war_codes = {
            str(code)
            for code in list(state.active_wars.keys())
            if isinstance(state.active_wars.get(code), dict)
        }
        for code, polity in polities.items():
            relation = get_relation(
                state.relations, player_code, code, default=polity.get("relation", 0.0)
            )
            polity["relation"] = round(float(relation), 2)
            polity["relation_to_player"] = polity["relation"]
            # 对玩家状态只认**玩家本人参与**的条约。第三方条约（GBR–FRA、GBR–JPN 等）
            # 不得让英国显示成「同盟」，否则 trade_pact / alliance 门槛会全线误关。
            treaty_types = {
                str(t.get("type", ""))
                for t in (state.treaties or [])
                if isinstance(t, dict)
                and player_code in {str(p).upper() for p in (t.get("parties") or [])}
                and str(code).upper() in {str(p).upper() for p in (t.get("parties") or [])}
            }
            # 供 UI 展示的完整条约清单（第三方条约也保留，便于外交页呈现国际格局）。
            all_treaty_types = {
                str(t.get("type", ""))
                for t in (state.treaties or [])
                if isinstance(t, dict)
                and str(code).upper() in {str(p).upper() for p in (t.get("parties") or [])}
            }
            truce_until = int(polity.get("truce_until_turn") or 0)
            # §3.3：停战状态必须**有界**。开局互不侵犯 / 和约类条约没有显式到期回合，
            # 这里按当前回合合成一个固定期限，否则 `_truce_until_turn` 恒为 0，
            # 「停战期对玩家与 AI 同等生效」就永远不会触发。
            if not truce_until and (treaty_types & TRUCE_TREATY_TYPES):
                truce_until = int(state.current_turn) + TRUCE_TREATY_TURNS
                polity["truce_until_turn"] = truce_until
            expired_truce = bool(truce_until) and int(state.current_turn) > truce_until
            if expired_truce:
                treaty_types -= TRUCE_TREATY_TYPES
                all_treaty_types -= TRUCE_TREATY_TYPES
                if str(polity.get("status")) == "truce":
                    polity["status"] = "active"
                    polity["diplomacy_status"] = "中立"
                polity["truce_until_turn"] = 0
            polity["treaties"] = sorted(all_treaty_types)
            polity["player_treaties"] = sorted(treaty_types)
            minor_status = ""
            minor_key = str(polity.get("minor_key") or "")
            minor_row = state.minor_states.get(minor_key) if minor_key else None
            if isinstance(minor_row, dict):
                polity["minor_view"] = dict(minor_row)
                polity["stance"] = str(minor_row.get("stance", polity.get("stance", "independent")))
                polity["resistance_will"] = float(minor_row.get("resistance_will", 0.0))
                polity["inclination"] = float(minor_row.get("inclination", 0.0))
                polity["guaranteed_by_player"] = bool(minor_row.get("guaranteed_by_player"))
                polity["trade_charter"] = bool(minor_row.get("trade_charter"))
                polity["sphere_owner"] = minor_row.get("sphere_owner")
                polity["sphere_owner_name"] = minor_row.get("sphere_owner_name")
                polity["military_strength"] = float(minor_row.get("military_strength", 0.0))
                minor_status = str(minor_row.get("stance", ""))
                if minor_row.get("truce_until_turn"):
                    polity["truce_until_turn"] = max(
                        int(polity.get("truce_until_turn") or 0),
                        int(minor_row["truce_until_turn"]),
                    )
            at_war = code in at_war_codes or bool(polity.get("war_with_player"))
            status = polity_registry.derive_status_to_player(
                float(polity["relation"]),
                at_war=at_war,
                treaty_types=treaty_types,
                stance=minor_status or str(polity.get("stance") or ""),
            )
            if str(polity.get("status")) in {"truce", "annexed"} and not at_war and not expired_truce:
                status = str(polity["status"])
            polity["status_to_player"] = status
            polity["status"] = status
            polity["war_with_player"] = at_war
            polity["diplomacy_status"] = self._status_label(status)
            if isinstance(state.territory_overrides.get(code), dict):
                polity["territory_status"] = str(
                    state.territory_overrides[code].get("status", "")
                )

        # 3) 重投影（对象同一性保留，旧读取方无需改造）
        state.countries = polity_registry.project_countries(polities)
        state.neighbors = polity_registry.project_neighbors(polities)

    @staticmethod
    def _status_label(status: str) -> str:
        return {
            "at_war": "交战",
            "allied": "同盟",
            "trade": "通商",
            "truce": "停战",
            "annexed": "已被吞并",
            "vassal": "附庸",
            "defending": "抵抗中",
            "pressured": "受压迫",
            "active": "中立",
        }.get(str(status), "中立")

    def _polities_for_diplomacy(self, state: GameState) -> list[dict[str, Any]]:
        """外交目标全集：领土政体 + 非领土组织（IMF 等可谈判实体）。"""
        targets = [item for item in state.neighbors if isinstance(item, dict)]
        seen = {str(item.get("code")) for item in targets}
        for code, polity in state.polities.items():
            if not isinstance(polity, dict) or code in seen:
                continue
            if str(polity.get("kind")) == "organization":
                targets.append(polity)
        return targets

    def _polity_for_code(self, state: GameState, code: str) -> dict[str, Any] | None:
        resolved = polity_registry.resolve_polity_code(
            state.polities, code, self._polity_code_aliases(state)
        )
        if resolved is None:
            return None
        polity = state.polities.get(resolved)
        return polity if isinstance(polity, dict) else None

    def _truce_until_turn(self, state: GameState, code: str) -> int:
        """停战到期回合：注册表 / 小国 FSM / 国家条目取最大值。"""
        until = 0
        polity = self._polity_for_code(state, code)
        if isinstance(polity, dict):
            until = max(until, int(polity.get("truce_until_turn") or 0))
            minor_key = str(polity.get("minor_key") or "")
            row = state.minor_states.get(minor_key) if minor_key else None
            if isinstance(row, dict):
                until = max(until, int(row.get("truce_until_turn") or 0))
        entry = state.countries.get(str(code))
        if isinstance(entry, dict):
            until = max(until, int(entry.get("truce_until_turn") or 0))
        return until

    # ------------------------------------------- Phase 2 扩张 / 省份 / HRE 集成
    def _load_expansion_config(self, era_id: str) -> dict[str, Any]:
        """读取 `eraN_expansion.json`（缺失或损坏时优雅降级为空配置）。"""
        stem = str(era_id).split("_", 1)[0]
        path = self.config_root / f"{stem}_expansion.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):  # pragma: no cover - 配置损坏时降级
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _default_regime_class(era_id: str) -> str:
        spec = REGIME_SPECS.get(era_id) or REGIME_SPECS.get("era1_ancient") or {}
        return str(spec.get("regime_id") or "constitutional_monarchy")

    def _merge_expansion_countries(self, state: GameState) -> None:
        """把扩张配置层的主要国 / 背景国 / HRE 实体并入 `state.countries`。

        已有条目（玩家与邻国）只补缺失字段，绝不覆盖玩家指标 / cinc / 稳定度 / 声誉；
        新条目按 `CountryState` 必填字段补齐，供 `/api/*` 直接序列化。
        """
        expansion = state.expansion_config or {}
        if not expansion:
            return
        player_code = str(state.config.get("player_country", "PLAYER"))
        default_regime = self._default_regime_class(state.era_id)
        payloads: list[Any] = []
        for key in ("major_countries", "background_countries", "hre_entities"):
            payloads.extend(expansion.get(key) or [])
        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            code = str(payload.get("code") or payload.get("id") or "").strip()
            if not code:
                continue
            existing = state.countries.get(code)
            entry: dict[str, Any] = existing if isinstance(existing, dict) else {}
            display_name = str(
                payload.get("display_name")
                or payload.get("name")
                or entry.get("display_name")
                or code
            )
            name = str(payload.get("name") or entry.get("name") or display_name)
            regime_class = str(
                payload.get("regime_class")
                or payload.get("regime_id")
                or entry.get("regime_class")
                or default_regime
            )
            military = payload.get("military_profile") or {}
            metrics_payload = payload.get("initial_metrics") or {}
            metrics: dict[str, float] = {}
            if isinstance(metrics_payload, dict):
                for m_key, m_value in metrics_payload.items():
                    if isinstance(m_value, (int, float)) and not isinstance(m_value, bool):
                        metrics[str(m_key)] = float(m_value)
            ai_profile: dict[str, float] = {}
            raw_ai = payload.get("ai_profile") or {}
            if isinstance(raw_ai, dict):
                for a_key, a_value in raw_ai.items():
                    if isinstance(a_value, (int, float)) and not isinstance(a_value, bool):
                        ai_profile[str(a_key)] = float(a_value)
            defaults: dict[str, Any] = {
                "id": code,
                "name": name,
                "display_name": display_name,
                "tier": str(payload.get("tier") or entry.get("tier") or "background"),
                "regime_class": regime_class,
                "regime_id": regime_class,
                "is_hre_emperor": bool(payload.get("is_hre_emperor", False)),
                "hre_member": str(payload.get("hre_member") or "none"),
                "capital_province": payload.get("capital_province"),
                "metrics": metrics or {key: 50.0 for key in METRIC_KEYS},
                "stability": float(payload.get("stability", 0.0) or 0.0),
                "reputation": float(payload.get("reputation", 50.0) or 50.0),
                "cinc": float(payload.get("cinc", 0.0) or 0.0),
                "color": country_color(state.era_id, code),
                "provinces": list(payload.get("provinces") or []),
                "is_player": code == player_code,
                "ai_profile": ai_profile,
            }
            if isinstance(military, dict):
                for m_key in ("discipline", "morale", "technology", "manpower_pool", "standing_army"):
                    if isinstance(military.get(m_key), (int, float)) and not isinstance(
                        military.get(m_key), bool
                    ):
                        defaults[m_key] = float(military[m_key])
            for key, value in defaults.items():
                entry.setdefault(key, value)
            if not entry.get("provinces"):
                entry.setdefault("provinces", [])
            state.countries[code] = entry

    def _merge_expansion_relations(self, state: GameState) -> None:
        """写入扩张配置层的对称 `initial_relations`（不覆盖玩家↔邻国的既有初始关系）。"""
        expansion = state.expansion_config or {}
        relations = state.relations
        for code in list(state.countries.keys()):
            relations.setdefault(code, {})
            relations[code].setdefault(code, 100.0)
        if not expansion:
            return
        player_code = str(state.config.get("player_country", "PLAYER"))
        protected = {str(n["code"]) for n in state.neighbors}
        initial = expansion.get("initial_relations") or {}
        if not isinstance(initial, dict):
            return
        for raw_a, row in initial.items():
            a_key = str(raw_a)
            if a_key not in state.countries or not isinstance(row, dict):
                continue
            for raw_b, value in row.items():
                b_key = str(raw_b)
                if b_key not in state.countries or b_key == a_key:
                    continue
                if (a_key == player_code and b_key in protected) or (
                    b_key == player_code and a_key in protected
                ):
                    continue
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                current = relations.get(a_key, {}).get(b_key, 0.0)
                if abs(float(current)) > 1e-9:
                    continue
                relation = round(max(-100.0, min(100.0, float(value))), 2)
                relations.setdefault(a_key, {})[b_key] = relation
                relations.setdefault(b_key, {})[a_key] = relation

    @staticmethod
    def _background_state_view(state: GameState) -> dict[str, dict[str, Any]]:
        """背景国视野：仅 `tier=background/aggregate/non_territorial` 的国家条目。"""
        view: dict[str, dict[str, Any]] = {}
        for code, entry in (state.countries or {}).items():
            if not isinstance(entry, dict):
                continue
            tier = str(entry.get("tier", "")).lower()
            if tier in {"background", "aggregate", "non_territorial"}:
                view[str(code)] = entry
        return view

    def _init_systemic_pressure(self, state: GameState) -> dict[str, Any]:
        """开局系统压力快照（背景国立场全为 independent 时为 0）。"""
        view = self._background_state_view(state)
        result = compute_background_pressure(state.era_id, view, state.config)
        result["entities"] = len(view)
        result["events"] = []
        return result

    def _step_systemic_pressure(
        self, state: GameState, summary: list[str] | None = None
    ) -> None:
        """回合推进：背景国 FSM → 系统压力，并按温和比例传导四维指标。"""
        view = self._background_state_view(state)
        result = step_background_states(
            state.era_id,
            view,
            countries=state.countries,
            relations=state.relations,
            turn=state.current_turn,
            config=state.config,
        )
        state.systemic_pressure = result
        pressure = float(result.get("pressure", 0.0) or 0.0)
        deltas = result.get("metric_deltas") or {}
        if pressure <= 0.0:
            return
        applied: dict[str, float] = {}
        for key in METRIC_KEYS:
            delta = round(float(deltas.get(key, 0.0) or 0.0) * SYSTEMIC_PRESSURE_SCALE, 3)
            if abs(delta) < 0.005:
                continue
            applied[key] = delta
            state.metrics[key] = round(
                _clamp(float(state.metrics.get(key, 0.0)) + delta), 2
            )
        if summary is None:
            return
        events = result.get("events") or []
        if events:
            summary.append(f"背景格局变动：{len(events)} 个背景国立场发生迁移。")
        if applied:
            parts = "、".join(f"{METRIC_CN_FALLBACK.get(k, k)}{v:+.2f}" for k, v in applied.items())
            summary.append(f"背景国系统压力传导（P={pressure:.3f}）：{parts}")

    def _player_province_unrest(self, state: GameState, blend: float = 0.5) -> float:
        """玩家辖下省份动荡均值的温和取值（与基线 50 混合，避免既有基线漂移）。"""
        provinces = state.provinces or {}
        player_code = str(state.config.get("player_country", "PLAYER"))
        values = [
            float(p.get("unrest", 0.0) or 0.0)
            for p in provinces.values()
            if isinstance(p, dict) and str(p.get("owner_id")) == player_code
        ]
        if not values:
            return 50.0
        mean = sum(values) / len(values)
        return round(blend * mean + (1.0 - blend) * 50.0, 4)

    # ------------------------------------------------- v2 state sync / payload
    # ------------------------------------------------- v2 state sync / payload
    def _apply_military_profiles(self, state: GameState) -> None:
        """把 `military_profile` 合并进多国容器，保证 `CountryState` 字段完备且配色确定。"""
        profiles = state.config.get("military_profile") or {}
        for code, entry in state.countries.items():
            profile = profiles.get(str(code)) or {}
            for key in (
                "discipline",
                "morale",
                "technology",
                "manpower_pool",
                "standing_army",
            ):
                if key in profile:
                    entry[key] = float(profile[key])
            entry["color"] = country_color(state.era_id, str(code))
            # 缺失档案时按客观国力（cinc）与军备指标推算，避免字段空缺
            if float(entry.get("standing_army", 0.0)) <= 0.0:
                army = max(0.5, float(entry.get("cinc", 0.0)) * 1000.0)
                entry["standing_army"] = round(army, 2)
                entry["manpower_pool"] = round(army * 2.0, 2)

    def _sync_countries_state(self, state: GameState) -> None:
        """把玩家指标/稳定度/声誉与邻国关系回写到 `countries` 与 `relations`。"""
        player_code = str(state.config.get("player_country", "PLAYER"))
        player = state.countries.setdefault(player_code, {})
        player["metrics"] = dict(state.metrics)
        player["stability"] = round(float(state.stability), 4)
        player["reputation"] = round(float(state.reputation), 4)
        player["cinc"] = float(state.config.get("player_cinc", player.get("cinc", 0.0)))
        state.relations.setdefault(player_code, {})[player_code] = 100.0
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            relation = round(float(neighbor.get("relation", 0.0)), 2)
            entry = state.countries.get(code)
            if entry is not None:
                entry["cinc"] = float(neighbor.get("cinc", entry.get("cinc", 0.0)))
                entry["relation"] = relation
            state.relations.setdefault(player_code, {})[code] = relation
            state.relations.setdefault(code, {})[player_code] = relation
            state.relations.setdefault(code, {})[code] = 100.0

    # 预览专用国家字段（足够驱动前端预览面板 / 测试校验，不携带 provinces /
    # action_availability / 历史等大字段）。
    _PREVIEW_COUNTRY_KEYS = (
        "id",
        "name",
        "display_name",
        "metrics",
        "relation_to_player",
        "status_to_player",
    )

    @classmethod
    def _preview_countries_payload(cls, state: GameState) -> dict[str, dict[str, Any]]:
        """预览响应的国家轻量投影（era4 实测：~760 KB → ~30 KB）。"""
        out: dict[str, dict[str, Any]] = {}
        for code, entry in (state.countries or {}).items():
            if not isinstance(entry, dict):
                continue
            out[str(code)] = {
                key: entry[key] for key in cls._PREVIEW_COUNTRY_KEYS if key in entry
            }
            out[str(code)].setdefault("id", str(code))
            out[str(code)].setdefault("name", str(code))
            out[str(code)].setdefault("display_name", out[str(code)]["name"])
            out[str(code)].setdefault("metrics", {})
        return out

    @classmethod
    def _countries_response(cls, state: GameState) -> dict[str, Any]:
        """响应体里的 `countries`：去掉与顶层 `diplomacy_availability` 重复的副本。

        `action_availability` 已由 `diplomacy_availability[code]` 与
        `neighbors[i].action_availability` 各提供一份（前端只读这两处），
        同份数据第三次挂在 `countries` 上纯属重复序列化。内部 `state.countries`
        仍保留该字段，仅响应投影不携带。
        """
        out: dict[str, Any] = {}
        for code, entry in (state.countries or {}).items():
            if isinstance(entry, dict) and "action_availability" in entry:
                out[str(code)] = {
                    key: value
                    for key, value in entry.items()
                    if key != "action_availability"
                }
            else:
                out[str(code)] = entry
        return out

    @staticmethod
    def _v2_payload(
        state: GameState, call_results: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """5 类响应共享的 v2 统一载荷（稳定度投影 + 多国容器 + 号召盟友结算）。

        Phase 2 起额外透传三个只读向后兼容字段（`ResponseModel` 为 `extra="allow"`）：
        - `feature_flags`：特性开关原样下发，前端据此自动解锁 Phase 2 按钮；
        - `stability_effects`：当前稳定度对本时代四维指标的精确影响；
        - `province_overrides`：发生过状态变更的省份紧凑快照（供 WebGL 地图 / 浮卡即时刷新）。
        """
        tier = stability_tier(state.stability)
        return {
            "stability": round(float(state.stability), 4),
            "stability_score": stability_to_score(state.stability),
            "stability_tier": str(tier["label"]),
            "reputation": round(float(state.reputation), 4),
            "countries": SimulationEngine._countries_response(state),
            "call_results": list(call_results or []),
            "feature_flags": dict(state.config.get("feature_flags") or {}),
            "stability_effects": SimulationEngine._stability_effects_payload(state),
            "province_overrides": SimulationEngine._province_overrides_payload(state),
            "brewing_situations": SimulationEngine._brewing_situations_payload(state),
            # v3 §4：属国与殖民地注册表（前端外交页 / 属国管理页消费）
            "subjects": subjects_module.serialize_subjects(state),
            "colonies": subjects_module.serialize_colonies(state),
            "subject_income": subjects_module.subject_income(state),
            # v3 §5：泛化战争列表 + 和谈会议视图（前端战争页 / 和谈面板消费）
            "wars": wars_module.serialize_wars(state),
            "peace_conference": SimulationEngine._peace_conference_payload(state),
        }

    @staticmethod
    def _peace_conference_payload(state: GameState) -> dict[str, Any] | None:
        """当前活跃的玩家和谈会议视图（契约 §5.3，无会议时为 None）。"""
        war_id = SimulationEngine._player_conference_war_id(state)
        if not war_id:
            return None
        return peace_module.serialize_conference(state, war_id)

    @staticmethod
    def _player_conference_war_id(state: GameState) -> str | None:
        """返回玩家可继续操作的最近一场活跃战争 id（供会议视图与和谈请求共用）。"""
        for war_id in reversed(list(wars_module._active_wars(state))):
            war = war_id[1]
            if wars_module.player_war_side(war, str(state.config.get("player_country", ""))) is not None:
                return str(war.get("war_id"))
        return None

    @staticmethod
    def _brewing_situations_payload(state: GameState) -> list[dict[str, Any]]:
        """实时计算 Top 3 酝酿局势（由双方数值驱动，供事件预警卡透传）。

        `start_era` / `next_turn` / `diplomacy_act` / `regime_act` 全部走 `_v2_payload`，
        因此外交动作后无需推进回合即可看到预警变化。
        """
        try:
            prediction = state.last_prediction or _neutral_prediction()
            return event_engine.compute_brewing_situations(
                state,
                prediction,
                catalog=_dynamic_event_catalog(state),
                top_k=3,
            )
        except Exception:  # pragma: no cover - 预警计算永不阻断主流程
            logger.warning("预警计算失败，回退空列表", exc_info=True)
            return []

    @staticmethod
    def _stability_effects_payload(state: GameState) -> dict[str, Any]:
        """当前 `state.stability` 对本时代四维指标的全量影响投影。"""
        tier = stability_tier(state.stability)
        alpha_map = state.config.get("stability_alpha") or ERA_STABILITY_ALPHA.get(
            state.era_id, {}
        )
        macro = stability_macro_multipliers(state.stability)
        return {
            "stability": round(float(state.stability), 4),
            "tier_id": str(tier["id"]),
            "tier_label": str(tier["label"]),
            "drifts": stability_metric_drifts(state.stability, alpha_map),
            "pos_multipliers": stability_positive_metric_multipliers(state.stability, alpha_map),
            "tier_pos_mult": float(macro["pos_mult"]),
            "tier_neg_mult": float(macro["neg_mult"]),
            "tier_regime_meter_drift": float(macro["regime_meter_drift"]),
            "unlock_extra_decree": bool(macro["unlock_extra_decree"]),
            "slider_kappas": dict(state.config.get("stability_kappa") or {}),
        }

    # 省份快照提取的字段（province_overrides / 静态基线共用）
    _PROVINCE_SNAPSHOT_KEYS = (
        "owner_id",
        "controller_id",
        "development",
        "manpower",
        "production",
        "fort_level",
        "unrest",
        "dev_investment_progress",
        "occupation_progress",
    )

    @classmethod
    def _snapshot_province_baseline(
        cls, provinces: dict[str, dict[str, Any]] | None
    ) -> dict[str, dict[str, Any]]:
        """开局时冻结省份静态初始值（用于后续判定状态变更）。"""
        baseline: dict[str, dict[str, Any]] = {}
        for pid, province in (provinces or {}).items():
            if not isinstance(province, dict):
                continue
            baseline[str(pid)] = {
                key: province.get(key) for key in cls._PROVINCE_SNAPSHOT_KEYS
            }
        return baseline

    @staticmethod
    def _province_compact_snapshot(province: dict[str, Any]) -> dict[str, Any]:
        """单省紧凑快照：归属 / 控制 / 三大指标 / 堡垒 / 动荡 / 两类进度。"""
        owner_id = str(province.get("owner_id") or "")
        controller_id = str(province.get("controller_id") or owner_id or "")
        return {
            "owner_id": owner_id,
            "controller_id": controller_id,
            "development": round(float(province.get("development", 0.0) or 0.0), 2),
            "manpower": round(float(province.get("manpower", 0.0) or 0.0), 2),
            "production": round(float(province.get("production", 0.0) or 0.0), 2),
            "fort_level": int(float(province.get("fort_level", 0) or 0)),
            "unrest": round(float(province.get("unrest", 0.0) or 0.0), 2),
            "dev_investment_progress": round(
                float(province.get("dev_investment_progress", 0.0) or 0.0), 3
            ),
            "occupation_progress": round(
                float(province.get("occupation_progress", 0.0) or 0.0), 3
            ),
        }

    @classmethod
    def _province_overrides_payload(cls, state: GameState) -> dict[str, dict[str, Any]]:
        """扫描 `state.provinces`，仅输出发生过状态变更（或被占领 / 投资中 / 围城中）的省份。"""
        overrides: dict[str, dict[str, Any]] = {}
        provinces = state.provinces or {}
        if not provinces:
            return overrides
        baseline = state.province_baseline or {}
        for pid, province in provinces.items():
            if not isinstance(province, dict):
                continue
            owner_id = str(province.get("owner_id") or "")
            controller_id = str(province.get("controller_id") or owner_id or "")
            dev_progress = float(province.get("dev_investment_progress", 0.0) or 0.0)
            occ_progress = float(province.get("occupation_progress", 0.0) or 0.0)
            changed = (
                controller_id != owner_id or dev_progress > 1e-9 or occ_progress > 1e-9
            )
            if not changed:
                initial = baseline.get(str(pid))
                if isinstance(initial, dict):
                    initial_owner = str(initial.get("owner_id") or "")
                    if owner_id != initial_owner:
                        changed = True  # 割地和约永久划归（owner 偏离静态基线）
                    else:
                        for key in ("development", "fort_level", "unrest"):
                            try:
                                if abs(
                                    float(province.get(key, 0.0) or 0.0)
                                    - float(initial.get(key, 0.0) or 0.0)
                                ) > 1e-6:
                                    changed = True
                                    break
                            except (TypeError, ValueError):
                                continue
                else:
                    # 无基线（如热载旧对局）时退化为非零检测，保证不漏报
                    changed = (
                        int(float(province.get("fort_level", 0) or 0)) > 0
                        or abs(float(province.get("unrest", 0.0) or 0.0)) > 1e-6
                    )
            if changed:
                overrides[str(pid)] = cls._province_compact_snapshot(province)
        return overrides

    def _map_feature_index(self, state: GameState) -> dict[str, dict[str, Any]]:
        if state.era_id in self._map_features_cache:
            return self._map_features_cache[state.era_id]
        url = str((state.config.get("era_meta") or {}).get("map_geojson_url", ""))
        index: dict[str, dict[str, Any]] = {}
        if url:
            path = get_resource_path(url.lstrip("/"))
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    for feat in raw.get("features") or []:
                        props = feat.get("properties") or {}
                        code = str(props.get("code", ""))
                        if code:
                            index[code] = {
                                "code": code,
                                "name": str(props.get("name", code)),
                                "display_name": str(props.get("display_name", code)),
                                "centroid": list(props.get("centroid", [0.0, 0.0])),
                            }
                except Exception:
                    logger.warning("解析地图要素索引失败，回退空表", exc_info=True)
                    index = {}
        self._map_features_cache[state.era_id] = index
        return index

    def _territory_display_name(self, state: GameState, code: str) -> str:
        overrides = (state.expansion_config or {}).get("province_owner_names") or {}
        if isinstance(overrides, dict) and overrides.get(code):
            return str(overrides[code])
        feat = self._map_feature_index(state).get(code)
        if feat:
            return str(feat.get("display_name", code))
        for p in state.config.get("background_polities") or []:
            if str(p.get("code")) == code:
                return str(p.get("display_name", code))
        return code

    def _actor_display_name(self, state: GameState, code: str) -> str:
        if code == str(state.config.get("player_country")):
            return str(state.config.get("player_country_name", code))
        for n in state.neighbors:
            if str(n["code"]) == code:
                return str(n["display_name"])
        return self._territory_display_name(state, code)

    def _emit_dispatch(
        self,
        state: GameState,
        dispatches: list[dict[str, Any]],
        *,
        actor_code: str,
        actor_name: str,
        kind: str,
        title: str,
        detail: str,
        model_driver: str,
    ) -> dict[str, Any]:
        state.dispatch_seq += 1
        item = {
            "id": f"disp_{state.current_turn}_{state.dispatch_seq}",
            "turn": state.current_turn,
            "year": state.year,
            "actor_code": actor_code,
            "actor_name": actor_name,
            "kind": kind,
            "title": title,
            "detail": detail,
            "model_driver": model_driver,
        }
        dispatches.append(item)
        return item

    # -------------------------------------------------------------- sliders
    def _validate_sliders(
        self, state: GameState, sliders: dict[str, Any] | None
    ) -> tuple[dict[str, float], float, bool, dict[str, float]]:
        definitions = {
            str(item["key"]): item for item in state.config.get("sliders", [])
        }
        merged = self._default_sliders(state.config)
        merged.update({k: float(v) for k, v in (sliders or {}).items() if k in definitions})
        unknown = sorted(set(sliders or {}) - set(definitions))
        if unknown:
            raise EngineError(f"未知内政滑块：{', '.join(unknown)}", 400)
        breakdown: dict[str, float] = {}
        for key, value in merged.items():
            definition = definitions[key]
            low, high = float(definition.get("min", 0.0)), float(definition.get("max", 100.0))
            value = _clamp(value, low, high)
            merged[key] = round(value, 2)
            breakdown[key] = round(value * float(definition.get("budget_cost", 0.0)), 2)
        used = round(sum(breakdown.values()), 2)
        return merged, used, used <= state.budget_limit + 1e-9, breakdown

    # -------------------------------------------------- ML bilateral helpers
    def _neighbor_war_risk(self, state: GameState, neighbor: dict[str, Any]) -> float:
        if neighbor.get("status") == "at_war":
            return 1.0
        pair = state.gateway.predict_war_risk_pair(
            state.ml_state(), state.sliders, state.neighbors, neighbor
        )
        return self._war_risk_from_pair(state, neighbor, pair)

    def _war_risk_from_pair(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        pair: tuple[float, float],
    ) -> float:
        """把批量算出的 ``(双边, 全局)`` 概率落成与单行完全一致的 war_risk。"""
        bilateral, global_risk = pair
        # 70% 双边 LogisticRegression 概率 + 30% 全局局势概率，体现邻国差异
        risk = 0.70 * float(bilateral) + 0.30 * float(global_risk)
        # 关系越恶劣额外抬升局部风险，避免极低基线时代全部趋近 0
        rel = float(neighbor.get("relation", 0.0))
        if rel < -10.0:
            risk = min(0.98, risk + (-rel - 10.0) * 0.0022)
        if neighbor.get("status") == "allied":
            risk = max(0.02, risk - 0.22)
        elif neighbor.get("status") == "truce":
            risk = max(0.03, risk - 0.12)
        elif neighbor.get("status") == "trade":
            risk = max(0.03, risk - 0.06)
        if state.difficulty == "hardcore":
            risk = min(0.99, risk + 0.07)
        return round(_clamp(risk, 0.01, 0.99), 4)

    def _neighbor_war_risks(self, state: GameState) -> dict[str, float]:
        """批量计算所有邻国 war_risk（单次 ``predict_proba``，替代 N 次单行推理）。"""
        risks: dict[str, float] = {}
        batch_targets = [
            n for n in state.neighbors if n.get("status") != "at_war"
        ]
        if batch_targets:
            pairs = state.gateway.predict_war_risk_pairs_batch(
                state.ml_state(), state.sliders, state.neighbors
            )
        else:
            pairs = []
        if len(pairs) == len(state.neighbors):
            pair_by_code = {
                str(n["code"]): pair for n, pair in zip(state.neighbors, pairs)
            }
        else:  # pragma: no cover - 批量不可用时安全回退
            pair_by_code = {
                str(n["code"]): state.gateway.predict_war_risk_pair(
                    state.ml_state(), state.sliders, state.neighbors, n
                )
                for n in batch_targets
            }
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            if neighbor.get("status") == "at_war":
                risks[code] = 1.0
                continue
            pair = pair_by_code.get(code)
            if pair is None:  # pragma: no cover - 防御性回退
                risks[code] = self._neighbor_war_risk(state, neighbor)
                continue
            risks[code] = self._war_risk_from_pair(state, neighbor, pair)
        return risks

    def _neighbor_risk_channels(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        global_channels: dict[str, dict[str, Any]] | None = None,
        legacy_risk: float | None = None,
    ) -> dict[str, float]:
        """按语义拆分邻国风险：``war_onset`` 走 AI 宣战，``crisis`` 走动态危机。

        地图热路径的不变式：每邻国只算一次 ``_neighbor_war_risk``（即该时代的
        原生语义通道），另一条通道免费得到——era3 的 crisis 用每张图共享一次的
        Stacking 共识；era1/2/4 的 war_onset 用确定性规则。绝不在此处调用
        ``predict_risk_channels``。
        """
        legacy = (
            float(legacy_risk)
            if legacy_risk is not None
            else self._neighbor_war_risk(state, neighbor)
        )
        gateway = state.gateway
        if gateway.risk_semantics == "war_onset":
            war_onset = legacy
            if global_channels is None:
                global_channels = self._player_risk_channels(state)
            crisis = float(global_channels["crisis"]["probability"])
        else:
            crisis = legacy
            war_onset = gateway.rules_war_onset(neighbor, state.neighbors)
        return {
            "war_onset": round(_clamp(war_onset, 0.01, 0.99), 4),
            "crisis": round(_clamp(crisis, 0.01, 0.99), 4),
        }

    def _player_risk_channels(self, state: GameState) -> dict[str, dict[str, Any]]:
        """玩家全局风险通道（era3 双模型；era1/2/4 crisis 模型 + 开战规则）。"""
        return state.gateway.predict_risk_channels(
            state.ml_state(), state.sliders, state.neighbors
        )

    @staticmethod
    def _outcome_method_label(source: dict[str, Any]) -> str:
        """战报里对胜率来源的诚实称呼：未融合时写“先验估算”。"""
        used = source.get("svm_used")
        if used is None:
            detail = str(source.get("method_detail") or source.get("method") or "")
            used = detail == "rbf_svm_fused"
        return "RBF SVM" if used else "先验估算"

    def _neighbor_cluster(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        index: int,
        base_assignment: dict[str, Any],
    ) -> dict[str, Any]:
        """用真实 KMeans 为每个邻国计算流派簇，体现各国发展路线差异。

        代理输入只取决于邻国 code / relation / cinc / index，同一回合内多次重建
        地图（以及 AI 判定）可复用结果；关系漂移后 key 变化自动重算。
        """
        player_cinc = max(0.01, float(state.config.get("player_cinc", 0.1)))
        rel_cinc = float(neighbor.get("cinc", 0.05)) / player_cinc
        rel = float(neighbor.get("relation", 0.0))
        cache_key = (
            str(neighbor.get("code", "")),
            round(rel, 2),
            round(float(neighbor.get("cinc", 0.05)), 6),
            int(index),
        )
        cached = self._neighbor_cluster_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        proxy_metrics = {
            "economy": _clamp(50.0 + (rel_cinc - 0.8) * 28.0 + (index % 2) * 14.0),
            "military": _clamp(50.0 + (rel_cinc - 0.7) * 35.0 - rel * 0.22),
            "society": _clamp(52.0 + rel * 0.25 + ((index + 1) % 2) * 10.0),
            "diplomacy": _clamp(50.0 + rel * 0.35),
        }
        proxy_sliders: dict[str, float] = {}
        for s_idx, sd in enumerate(state.config.get("sliders") or []):
            key = str(sd["key"])
            base_val = float(sd.get("default", 50.0))
            shift = ((index * 19 + s_idx * 17) % 50) - 25
            proxy_sliders[key] = _clamp(base_val + shift + (12.0 if rel < -15 and s_idx == 0 else 0.0))
        try:
            assigned = state.gateway.get_cluster_assignments(
                proxy_metrics, proxy_sliders, [neighbor]
            )
            entry = assigned.get(str(neighbor["code"])) or next(iter(assigned.values()), base_assignment)
            merged = dict(base_assignment)
            merged["cluster_id"] = int(entry.get("cluster_id", base_assignment.get("cluster_id", -1)))
            merged["cluster_label"] = str(
                entry.get("cluster_label", base_assignment.get("cluster_label", ""))
            )
            if len(self._neighbor_cluster_cache) >= NEIGHBOR_CLUSTER_CACHE_LIMIT:
                self._neighbor_cluster_cache.clear()
            self._neighbor_cluster_cache[cache_key] = dict(merged)
            return merged
        except Exception:
            logger.warning("邻国聚类缓存计算失败，回退基础分配", exc_info=True)
            return dict(base_assignment)

    def _compute_diplomacy_availability(
        self,
        state: GameState,
        player_cluster_id: int,
        neighbor_clusters: dict[str, int],
        svm_rates: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        """硬关系门槛 + 4 源 ML（relation / Logistic / RBF SVM / KMeans）接受度拆解。"""
        all_avail: dict[str, dict[str, Any]] = {}
        # 未受信时代的胜负模型只输出兰彻斯特先验，不得继续标注 RBF SVM。
        svm_label = "RBF SVM" if state.gateway.war_outcome_trusted else "先验估算"
        logistic_center = 0.44 if state.difficulty == "standard" else 0.36
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            rel = float(neighbor.get("relation", 0.0))
            status = str(neighbor.get("status", "active"))
            war_risk = float(neighbor.get("war_risk", 0.5))
            svm_win = float(svm_rates.get(code, 0.5))
            same_cluster = (
                player_cluster_id >= 0
                and neighbor_clusters.get(code, -1) == player_cluster_id
            )
            at_war = status == "at_war" or code in state.active_wars
            avail: dict[str, Any] = {}

            for action in PEACE_ACTIONS:
                if action in TREATY_ACTIONS:
                    if action == "alliance":
                        rel_delta = int(round((rel - 42.0) * 0.65))
                        log_weight = 40.0
                    elif action == "trade_pact":
                        rel_delta = int(round((rel - 8.0) * 0.55))
                        log_weight = 30.0
                    else:
                        rel_delta = int(round((rel + 16.0) * 0.50))
                        log_weight = 26.0
                    log_delta = int(round((logistic_center - war_risk) * log_weight))
                    svm_delta = int(round((svm_win - 0.45) * 28.0))
                    kmeans_delta = 10 if same_cluster else -4
                    breakdown = [
                        {"label": f"双边关系（{rel:+.0f}）", "delta": rel_delta, "source": "relation"},
                        {
                            "label": f"Logistic 开战猜疑（{war_risk * 100:.0f}%）",
                            "delta": log_delta,
                            "source": "Logistic",
                        },
                        {
                            "label": f"{svm_label} 实力威慑（胜率 {svm_win * 100:.0f}%）",
                            "delta": svm_delta,
                            "source": svm_label,
                        },
                        {
                            "label": "KMeans 流派共鸣" if same_cluster else "KMeans 流派分歧",
                            "delta": kmeans_delta,
                            "source": "KMeans",
                        },
                    ]
                    score = sum(item["delta"] for item in breakdown)
                    gate_min = RELATION_GATES[action]
                    if at_war:
                        allowed = False
                        gate_reason = "交战中，请先停战和谈"
                    elif action == "alliance" and status == "allied":
                        allowed = False
                        gate_reason = "已缔结同盟"
                    elif action == "trade_pact" and status in {"trade", "allied"}:
                        allowed = False
                        gate_reason = "已有商约或同盟"
                    elif rel < gate_min:
                        allowed = False
                        gate_reason = (
                            "需关系 ≥ 0" if gate_min == 0 else f"需关系 ≥ {gate_min:+.0f}"
                        )
                    else:
                        allowed = True
                        gate_reason = None
                    # 政体差异化五维评估（Mil / Eco / Rel / Geo / Rep）：
                    # 仅补充 accept_probability 与「非负」政体修正，绝不颠覆既有 will_accept 门限。
                    regime_id = str(
                        state.regime_state.get("regime_id") or "direct_democracy"
                    )
                    factors = {
                        "Mil": _clamp(svm_win, 0.0, 1.0),
                        "Eco": _clamp(
                            float(state.metrics.get("economy", 50.0)) / 100.0, 0.0, 1.0
                        ),
                        "Rel": _clamp((rel + 100.0) / 200.0, 0.0, 1.0),
                        "Geo": _clamp(1.0 - war_risk, 0.0, 1.0),
                        "Rep": _clamp(float(state.reputation) / 100.0, 0.0, 1.0),
                    }
                    dip_eval = compute_diplomacy_score(
                        regime_id,
                        action,
                        factors,
                        ml_delta_sum=0.0,
                        reputation=state.reputation,
                        stability=state.stability,
                    )
                    if allowed:
                        # 只追加正向微调：score >= 0 时更应接受、score < 0 时保持原判负
                        regime_delta = max(0, int(round(float(dip_eval["score"]) * 0.08)))
                        if regime_delta:
                            score += regime_delta
                            breakdown.append(
                                {
                                    "label": (
                                        f"政体/声誉/稳定度修正（{regime_id} · "
                                        f"接受概率 {float(dip_eval['accept_probability']) * 100:.0f}%）"
                                    ),
                                    "delta": regime_delta,
                                    "source": "政体矩阵",
                                }
                            )
                    avail[action] = {
                        "allowed": allowed,
                        "gate_reason": gate_reason,
                        "acceptance_score": score,
                        "will_accept": bool(allowed and score >= 0),
                        "breakdown": breakdown,
                        "accept_probability": round(
                            float(dip_eval["accept_probability"]), 4
                        ),
                    }
                elif action == "declare_war":
                    # v3 §3.3：停战期对玩家与 AI 同等生效（原实现只拦 AI）。
                    truce_until = self._truce_until_turn(state, code)
                    in_truce = truce_until > 0 and int(state.current_turn) <= truce_until
                    non_territorial = not polity_registry.is_territorial(neighbor)
                    if at_war:
                        gate_reason = "已在交战状态"
                    elif in_truce:
                        gate_reason = f"停战期至第 {truce_until} 回合"
                    elif non_territorial:
                        gate_reason = "非领土组织不可宣战"
                    else:
                        gate_reason = None
                    avail[action] = {
                        "allowed": gate_reason is None,
                        "gate_reason": gate_reason,
                        "acceptance_score": None,
                        "will_accept": None,
                        "breakdown": [],
                    }
                else:
                    # improve_relations / deterrence：无正向关系门槛，仅交战中锁定
                    avail[action] = {
                        "allowed": not at_war,
                        "gate_reason": "交战中不可执行和平外交" if at_war else None,
                        "acceptance_score": None,
                        "will_accept": None,
                        "breakdown": [],
                    }

            # 7 项战时指挥动作 + 停战和谈
            war = state.active_wars.get(code)
            allies_available = [
                str(n["code"])
                for n in state.neighbors
                if str(n["code"]) != code
                and str(n.get("status")) == "allied"
                and str(n["code"]) not in (war.get("allies_called") or [] if war else [])
            ]
            for w_action in WARTIME_ACTIONS:
                if not at_war or war is None:
                    avail[w_action] = {
                        "allowed": False,
                        "gate_reason": "仅限交战状态下使用",
                        "acceptance_score": None,
                        "will_accept": None,
                        "breakdown": [],
                    }
                elif w_action == "war_call_ally":
                    if allies_available:
                        avail[w_action] = {
                            "allowed": True,
                            "gate_reason": None,
                            "acceptance_score": None,
                            "will_accept": True,
                            "breakdown": [],
                        }
                    else:
                        avail[w_action] = {
                            "allowed": False,
                            "gate_reason": "需先缔结未参战的同盟国",
                            "acceptance_score": None,
                            "will_accept": False,
                            "breakdown": [],
                        }
                elif w_action == "war_mobilize":
                    if war.get("mobilized"):
                        avail[w_action] = {
                            "allowed": False,
                            "gate_reason": "本场战争已启动总动员",
                            "acceptance_score": None,
                            "will_accept": False,
                            "breakdown": [],
                        }
                    else:
                        avail[w_action] = {
                            "allowed": True,
                            "gate_reason": None,
                            "acceptance_score": None,
                            "will_accept": True,
                            "breakdown": [],
                        }
                elif w_action == "war_guerrilla":
                    if war.get("guerrilla_active"):
                        avail[w_action] = {
                            "allowed": False,
                            "gate_reason": "敌后游击网已全面激活",
                            "acceptance_score": None,
                            "will_accept": False,
                            "breakdown": [],
                        }
                    else:
                        avail[w_action] = {
                            "allowed": True,
                            "gate_reason": None,
                            "acceptance_score": None,
                            "will_accept": True,
                            "breakdown": [],
                        }
                elif w_action == "sue_peace":
                    ws = float(war["warscore"])
                    turns_w = int(war["turns_at_war"])
                    exh = float(war["war_exhaustion"])
                    can_peace = ws >= 55.0 or ws <= -30.0 or turns_w >= 2 or ws >= 15.0
                    ws_delta = int(round(ws * 0.6))
                    turn_delta = turns_w * 8 - 10
                    svm_delta = int(round((svm_win - 0.5) * 20.0))
                    peace_breakdown = [
                        {"label": f"战场分数（{ws:+.0f}%）", "delta": ws_delta, "source": svm_label},
                        {"label": f"交战时长与厌战（{turns_w}回合/{exh:.0f}%）", "delta": turn_delta, "source": "relation"},
                        {"label": f"{svm_label} 局势评估（{svm_win * 100:.0f}%）", "delta": svm_delta, "source": svm_label},
                    ]
                    p_score = (
                        max(10, sum(x["delta"] for x in peace_breakdown))
                        if can_peace
                        else min(-5, sum(x["delta"] for x in peace_breakdown))
                    )
                    avail[w_action] = {
                        "allowed": True,
                        "gate_reason": None,
                        "acceptance_score": p_score,
                        "will_accept": can_peace,
                        "breakdown": peace_breakdown,
                    }
                elif w_action in TACTICAL_STANCE_ACTIONS:
                    if war.get("tactic_ordered_this_turn"):
                        avail[w_action] = {
                            "allowed": False,
                            "gate_reason": "本回合已下达战术指令，推进回合后结算交锋",
                            "acceptance_score": None,
                            "will_accept": False,
                            "breakdown": [],
                        }
                    else:
                        avail[w_action] = {
                            "allowed": True,
                            "gate_reason": None,
                            "acceptance_score": None,
                            "will_accept": True,
                            "breakdown": [],
                        }
                else:
                    avail[w_action] = {
                        "allowed": True,
                        "gate_reason": None,
                        "acceptance_score": None,
                        "will_accept": None,
                        "breakdown": [],
                    }

            neighbor["action_availability"] = avail
            all_avail[code] = avail

        # 自主背景小国 5 项外交可用性写入 minor_states[code].action_availability，保持顶层 diplomacy_availability 专属于主要邻国
        self._compute_minor_availability(state, player_cluster_id)
        state.diplomacy_availability = all_avail
        return all_avail

    def _compute_minor_availability(
        self,
        state: GameState,
        player_cluster_id: int,
    ) -> None:
        player_code = str(state.config.get("player_country"))
        player_strength = self._strength(state, float(state.config.get("player_cinc", 0.1)))
        for code, minor in state.minor_states.items():
            stance = str(minor.get("stance", "independent"))
            incl = float(minor.get("inclination", 0.0))
            will = float(minor.get("resistance_will", 65.0))
            mil = float(minor.get("military_strength", 0.03))
            outcome = state.gateway.predict_war_outcome(player_strength, max(0.012, mil * 0.9))
            svm_win = float(outcome["attacker_win_rate"])
            svm_label = self._outcome_method_label(outcome)
            same_cluster = player_cluster_id >= 0 and int(minor.get("cluster_id", -1)) == player_cluster_id
            annexed = stance == "annexed"
            own_vassal = stance == "vassal" and minor.get("sphere_owner") == player_code
            other_vassal = stance == "vassal" and minor.get("sphere_owner") not in (None, player_code)

            avail: dict[str, Any] = {}
            # 1. 担保独立
            if annexed or own_vassal or other_vassal:
                avail["guarantee_independence"] = {
                    "allowed": False,
                    "gate_reason": "该政体已失去完全独立状态",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            elif minor.get("guaranteed_by_player"):
                avail["guarantee_independence"] = {
                    "allowed": False,
                    "gate_reason": "我国已担保其独立",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            else:
                avail["guarantee_independence"] = {
                    "allowed": True,
                    "gate_reason": None,
                    "acceptance_score": None,
                    "will_accept": True,
                    "breakdown": [],
                }

            # 2. 拉拢建交
            avail["court_minor"] = {
                "allowed": not annexed,
                "gate_reason": "已被吞并，需通过战争解放" if annexed else None,
                "acceptance_score": None,
                "will_accept": not annexed,
                "breakdown": [],
            }

            # 3. 军援抵抗
            if annexed:
                avail["aid_resistance"] = {
                    "allowed": False,
                    "gate_reason": "已被吞并，无法军援",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            elif minor.get("aided_this_turn"):
                avail["aid_resistance"] = {
                    "allowed": False,
                    "gate_reason": "本回合已送达一批军援",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            else:
                avail["aid_resistance"] = {
                    "allowed": True,
                    "gate_reason": None,
                    "acceptance_score": None,
                    "will_accept": True,
                    "breakdown": [],
                }

            # 4. 贸易特许
            if annexed or other_vassal:
                avail["minor_trade"] = {
                    "allowed": False,
                    "gate_reason": "受制于他国势力范围，无法签商约",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            elif minor.get("trade_charter"):
                avail["minor_trade"] = {
                    "allowed": False,
                    "gate_reason": "已签署贸易特许",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            elif incl < 10.0:
                avail["minor_trade"] = {
                    "allowed": False,
                    "gate_reason": "需对我国倾向 ≥ +10",
                    "acceptance_score": None,
                    "will_accept": False,
                    "breakdown": [],
                }
            else:
                avail["minor_trade"] = {
                    "allowed": True,
                    "gate_reason": None,
                    "acceptance_score": None,
                    "will_accept": True,
                    "breakdown": [],
                }

            # 5. 要求朝贡 / 纳入势力范围（ML 接受度拆解）
            incl_delta = int(round((incl - 15.0) * 0.7))
            svm_delta = int(round((svm_win - 0.50) * 65.0))
            will_delta = -int(round((will - 45.0) * 0.45))
            kmeans_delta = 10 if same_cluster else -4
            v_breakdown = [
                {"label": f"对我国倾向（{incl:+.0f}）", "delta": incl_delta, "source": "relation"},
                {"label": f"{svm_label} 实力威慑（{svm_win * 100:.0f}%）", "delta": svm_delta, "source": svm_label},
                {"label": f"小国自主抵抗意志（{will:.0f}）", "delta": will_delta, "source": "Logistic"},
                {"label": "KMeans 发展流派共鸣" if same_cluster else "KMeans 流派差异", "delta": kmeans_delta, "source": "KMeans"},
            ]
            v_score = sum(item["delta"] for item in v_breakdown)
            if annexed:
                v_allowed, v_reason = False, "已被吞并，须通过和约解放"
            elif own_vassal:
                v_allowed, v_reason = False, "已纳入我国势力范围"
            elif other_vassal:
                v_allowed, v_reason = False, f"当前为{minor.get('sphere_owner_name', '他国')}附庸"
            elif incl < 15.0 and svm_win < 0.62:
                v_allowed, v_reason = False, f"需倾向 ≥ +15 或 {svm_label} 实力压制 ≥ 62%"
            else:
                v_allowed, v_reason = True, None
            avail["demand_vassalage"] = {
                "allowed": v_allowed,
                "gate_reason": v_reason,
                "acceptance_score": v_score,
                "will_accept": bool(v_allowed and v_score >= 0),
                "breakdown": v_breakdown,
            }

            minor["action_availability"] = avail

    # -------------------------------------------------------------- map states
    def _ensure_all_war_neighbors(self, state: GameState) -> None:
        """确保所有活跃战局的敌国都已进入 `state.neighbors` 邻居视图。"""
        for war_code in list(state.active_wars):
            self._ensure_war_neighbor(state, str(war_code))

    @staticmethod
    def _is_annexed_override(override: Any) -> bool:
        """国家级吞并覆盖：仅 ``status="annexed"`` 且不是带省级移交的局部割省。"""
        if not isinstance(override, dict):
            return False
        if str(override.get("status") or "").strip().lower() != "annexed":
            return False
        transfers = override.get("province_transfers")
        if isinstance(transfers, list) and transfers:
            return False
        return bool(override.get("owner") or override.get("owner_code"))

    def _build_map_states(self, state: GameState) -> dict[str, dict[str, Any]]:
        gateway = state.gateway
        config = state.config
        # 交战中的任何敌国（无论是否原本在 state.neighbors）都必须先进入邻居视图：
        # 保证地图节点、WARTIME_ACTIONS 可用性与回合战局推演全部生效
        self._ensure_all_war_neighbors(state)
        assignments = gateway.get_cluster_assignments(
            state.ml_state(), state.sliders, state.neighbors
        )
        player_code = str(config.get("player_country", "PLAYER"))
        risks = self._neighbor_war_risks(state)
        player_channels = self._player_risk_channels(state)
        channels = {
            str(neighbor["code"]): self._neighbor_risk_channels(
                state,
                neighbor,
                player_channels,
                legacy_risk=risks[str(neighbor["code"])],
            )
            for neighbor in state.neighbors
        }
        svm_rates: dict[str, float] = {}
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            neighbor["war_risk"] = risks[code]
            neighbor["war_onset_risk"] = channels[code]["war_onset"]
            neighbor["crisis_risk"] = channels[code]["crisis"]
            neighbor["diplomacy_status"] = (
                "交战" if neighbor.get("status") == "at_war" else relation_status(neighbor["relation"])
            )
            outcome = gateway.predict_war_outcome(
                self._strength(state, float(config.get("player_cinc", 0.1))),
                self._strength(state, float(neighbor.get("cinc", 0.05))),
            )
            svm_rates[code] = float(outcome["attacker_win_rate"])

        player_assignment = assignments.get(player_code, {})
        player_cluster_id = int(player_assignment.get("cluster_id", -1))
        gmm_threshold = round(gateway.gmm_cutoff, 4)

        neighbor_clusters: dict[str, int] = {}
        map_states: dict[str, dict[str, Any]] = {
            player_code: {
                "code": player_code,
                "name": str(config.get("player_country_name", player_code)),
                "display_name": str(config.get("player_country_name", player_code)),
                "is_actor": True,
                "centroid": list(config.get("era_meta", {}).get("map_center", [0.0, 0.0])),
                "war_risk": round(max(risks.values()), 4) if risks else 0.0,
                "war_onset_risk": (
                    round(max(item["war_onset"] for item in channels.values()), 4)
                    if channels
                    else 0.0
                ),
                "crisis_risk": round(
                    float(player_channels["crisis"]["probability"]), 4
                ),
                "cluster_id": player_cluster_id,
                "cluster_label": str(player_assignment.get("cluster_label", "")),
                "gmm_score": float(player_assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": bool(player_assignment.get("is_anomaly", False)),
                "knn_tag": str(player_assignment.get("knn_tag", "")),
                "svm_win_rate": float(player_assignment.get("svm_win_rate", 0.5)),
                "relation": 0.0,
                "diplomacy_status": "本国",
                "status": "player",
                "owner_code": player_code,
                "occupied_by": state.occupied_territories.get(player_code),
                "display_name_suffix": "",
            }
        }
        for idx, neighbor in enumerate(state.neighbors):
            code = str(neighbor["code"])
            raw_assign = assignments.get(code, {})
            assignment = self._neighbor_cluster(state, neighbor, idx, raw_assign)
            neighbor_clusters[code] = int(assignment.get("cluster_id", -1))
            occ = state.occupied_territories.get(code)
            suffix = (
                f"（被{self._actor_display_name(state, occ)}占领）" if occ else ""
            )
            map_states[code] = {
                "code": code,
                "name": str(neighbor["name"]),
                "display_name": str(neighbor["display_name"]),
                "is_actor": True,
                "centroid": list(neighbor.get("centroid", [0.0, 0.0])),
                "war_risk": float(neighbor["war_risk"]),
                "war_onset_risk": float(channels[code]["war_onset"]),
                "crisis_risk": float(channels[code]["crisis"]),
                "cluster_id": int(assignment.get("cluster_id", -1)),
                "cluster_label": str(assignment.get("cluster_label", "")),
                "gmm_score": float(assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": bool(assignment.get("is_anomaly", False)),
                "knn_tag": str(assignment.get("knn_tag", "")),
                "svm_win_rate": svm_rates.get(code, float(assignment.get("svm_win_rate", 0.5))),
                "relation": round(float(neighbor["relation"]), 2),
                "diplomacy_status": str(neighbor["diplomacy_status"]),
                "status": str(neighbor.get("status", "active")),
                "owner_code": code,
                "occupied_by": occ,
                "display_name_suffix": suffix,
            }
        # 自主背景小国：全部写入 map_states 并标记 is_minor=True，供地图点击交互与保卫战高亮
        for idx, (code, minor) in enumerate(state.minor_states.items()):
            # v3 §3.2 / 决策 Q6：已入注册表的领土政体**不得**被小国分支覆盖。
            # 旧实现无条件写入，导致同时出现在 `polities` 与 `minor_states` 的政体
            # （era3 实测 13 个：BELGIU / LUXEMB / NETHER / SERBIA …）被标成
            # `is_actor: false`，在地图上点不到、也拿不到外交入口。
            if code in state.polities and map_states.get(code, {}).get("is_actor"):
                continue
            override = state.territory_overrides.get(code)
            if not self._is_annexed_override(override):
                override = None
            occ = state.occupied_territories.get(code)
            stance = str(minor.get("stance", "independent"))
            owner_code = str(override["owner"]) if override else (
                str(minor["sphere_owner"]) if stance == "vassal" and minor.get("sphere_owner") else None
            )
            owner_name = (
                str(override.get("owner_name", ""))
                if override
                else (str(minor.get("sphere_owner_name", "")) if owner_code else "")
            )
            suffix = ""
            if occ:
                suffix = f"（被{self._actor_display_name(state, occ)}占领）"
            elif stance == "annexed" and owner_name:
                suffix = f"（已被{owner_name}吞并）"
            elif stance == "vassal" and owner_name:
                suffix = f"（{owner_name}势力附庸）"
            elif stance == "defending" and minor.get("aggressor_name"):
                suffix = f"（正遭{minor['aggressor_name']}进攻 · 保卫战）"
            elif stance == "pressured" and minor.get("aggressor_name"):
                suffix = f"（正受{minor['aggressor_name']}施压）"

            minor_cluster = (player_cluster_id + (idx % 2)) % 3 if player_cluster_id >= 0 else 0
            minor["cluster_id"] = minor_cluster
            minor["cluster_label"] = str(player_assignment.get("cluster_label", "自主城邦"))
            agg_risk = 0.78 if stance == "defending" else (0.52 if stance == "pressured" else 0.16)
            minor["war_risk"] = agg_risk
            m_status = (
                "annexed"
                if stance == "annexed" or (override and override.get("status") == "annexed")
                else ("occupied" if occ else ("vassal" if stance == "vassal" else stance))
            )
            map_states[code] = {
                "code": code,
                "name": str(minor.get("name", code)),
                "display_name": str(minor.get("display_name", code)),
                "is_actor": False,
                "is_minor": True,
                "centroid": list(minor.get("centroid", [0.0, 0.0])),
                "war_risk": agg_risk,
                "war_onset_risk": agg_risk,
                "crisis_risk": 0.0,
                "cluster_id": minor_cluster,
                "cluster_label": str(minor["cluster_label"]),
                "gmm_score": float(player_assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": False,
                "knn_tag": MINOR_STANCE_CN.get(stance, "独立自主"),
                "svm_win_rate": 0.0,
                "relation": round(float(minor.get("inclination", 0.0)), 1),
                "diplomacy_status": MINOR_STANCE_CN.get(stance, "独立自主"),
                "status": m_status,
                "owner_code": owner_code,
                "owner_name": owner_name,
                "occupied_by": occ,
                "display_name_suffix": suffix,
                "minor_stance": stance,
                "resistance_will": round(float(minor.get("resistance_will", 65.0)), 1),
                "inclination": round(float(minor.get("inclination", 0.0)), 1),
                "guaranteed_by_player": bool(minor.get("guaranteed_by_player", False)),
                "aggressor_code": minor.get("aggressor_code"),
                "aggressor_name": minor.get("aggressor_name"),
                "defense_progress": round(float(minor.get("defense_progress", 0.0)), 1),
            }

        for polity in config.get("background_polities", []):
            code = str(polity.get("code"))
            if code in map_states:
                continue
            override = state.territory_overrides.get(code)
            if not self._is_annexed_override(override):
                override = None
            occ = state.occupied_territories.get(code)
            owner_code = str(override["owner"]) if override else None
            suffix = ""
            if override:
                suffix = f"（已被{override['owner_name']}吞并）"
            elif occ:
                suffix = f"（被{self._actor_display_name(state, occ)}占领）"
            map_states[code] = {
                "code": code,
                "name": str(polity.get("name", code)),
                "display_name": str(polity.get("display_name", code)),
                "is_actor": False,
                "is_minor": False,
                "centroid": list(polity.get("centroid", [0.0, 0.0])),
                "war_risk": 0.0,
                "war_onset_risk": 0.0,
                "crisis_risk": 0.0,
                "cluster_id": player_cluster_id,
                "cluster_label": str(player_assignment.get("cluster_label", "")),
                "gmm_score": float(player_assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": bool(player_assignment.get("is_anomaly", False)),
                "knn_tag": str(player_assignment.get("knn_tag", "")),
                "svm_win_rate": 0.0,
                "relation": float(polity.get("relation", 0.0)),
                "diplomacy_status": relation_status(float(polity.get("relation", 0.0))),
                "status": "annexed" if override else ("occupied" if occ else str(polity.get("status", "neutral"))),
                "owner_code": owner_code,
                "occupied_by": occ,
                "display_name_suffix": suffix,
            }

        # 动态吞并或战时占领的地图小国：补入 map_states 以驱动 Leaflet 原地变色与斜线占领纹
        geo_index = self._map_feature_index(state)
        dynamic_codes = {
            code
            for code, ov in state.territory_overrides.items()
            if self._is_annexed_override(ov)
        } | set(state.occupied_territories.keys())
        for code in sorted(dynamic_codes):
            if code in map_states:
                continue
            override = state.territory_overrides.get(code)
            if not self._is_annexed_override(override):
                override = None
            occ = state.occupied_territories.get(code)
            feat = geo_index.get(code) or {}
            owner_code = str(override["owner"]) if override else None
            suffix = ""
            if occ:
                suffix = f"（被{self._actor_display_name(state, occ)}占领）"
            elif override:
                suffix = f"（已被{override['owner_name']}吞并）"
            map_states[code] = {
                "code": code,
                "name": str(feat.get("name", code)),
                "display_name": str(feat.get("display_name", code)),
                "is_actor": False,
                "centroid": list(feat.get("centroid", [0.0, 0.0])),
                "war_risk": 0.0,
                "war_onset_risk": 0.0,
                "crisis_risk": 0.0,
                "cluster_id": player_cluster_id,
                "cluster_label": str(player_assignment.get("cluster_label", "")),
                "gmm_score": float(player_assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": False,
                "knn_tag": "",
                "svm_win_rate": 0.0,
                "relation": 0.0,
                "diplomacy_status": "已吞并" if override else "战区",
                "status": "occupied" if occ else ("annexed" if override else "neutral"),
                "owner_code": owner_code,
                "occupied_by": occ,
                "display_name_suffix": suffix,
            }

        # 首都省 id / 名称 / 坐标（地图星标）：注册表已在 _sync_polities 中分配。
        _polities = state.polities if isinstance(state.polities, dict) else {}
        _owner_names = (state.expansion_config or {}).get("province_owner_names") or {}
        for _code, _item in map_states.items():
            if not isinstance(_item, dict):
                continue
            if isinstance(_owner_names, dict) and _owner_names.get(str(_code)):
                _item["display_name"] = str(_owner_names[str(_code)])
            _polity = _polities.get(str(_code))
            if not isinstance(_polity, dict):
                _resolved = resolve_actor_code(state.era_id, str(_code))
                _polity = _polities.get(_resolved) if _resolved else None
            if not isinstance(_polity, dict) or not _polity.get("capital_province"):
                continue
            _item["capital_province"] = _polity["capital_province"]
            for _key in ("capital_name", "capital_anchor", "capital_uv"):
                if _polity.get(_key) is not None:
                    _item[_key] = _polity[_key]

        self._attach_country_attributes(state, map_states)
        self._compute_diplomacy_availability(state, player_cluster_id, neighbor_clusters, svm_rates)
        return map_states

    def _attach_country_attributes(
        self, state: GameState, map_states: dict[str, dict[str, Any]]
    ) -> None:
        """给 `map_states` 各节点挂载国家属性（配色 / 层级 / 政体 / HRE / 军备 / 科技）。"""
        for code, item in map_states.items():
            if not isinstance(item, dict):
                continue
            entry = state.countries.get(str(code))
            if not isinstance(entry, dict):
                resolved = resolve_actor_code(state.era_id, str(code))
                candidate = state.countries.get(resolved) if resolved else None
                entry = candidate if isinstance(candidate, dict) else None
            if not isinstance(entry, dict):
                minor = state.minor_states.get(str(code))
                if isinstance(minor, dict):
                    item.setdefault("color", country_color(state.era_id, str(code)))
                    item.setdefault("tier", "background")
                    item.setdefault("regime_class", self._default_regime_class(state.era_id))
                    item.setdefault("is_hre_emperor", False)
                    item.setdefault("manpower_pool", 0.0)
                    item.setdefault("development_total", 0.0)
                    item.setdefault("technology", 50.0)
                continue
            item["color"] = str(entry.get("color") or country_color(state.era_id, str(code)))
            item["tier"] = str(entry.get("tier", "major"))
            item["regime_class"] = str(
                entry.get("regime_class") or self._default_regime_class(state.era_id)
            )
            item["is_hre_emperor"] = bool(entry.get("is_hre_emperor", False))
            item["manpower_pool"] = float(entry.get("manpower_pool", 0.0) or 0.0)
            item["development_total"] = float(entry.get("development_total", 0.0) or 0.0)
            item["technology"] = float(entry.get("technology", 50.0) or 50.0)

    # ------------------------------------------------- effective macro step
    def _compute_effective_deltas(
        self,
        state: GameState,
        sliders: dict[str, float],
        prediction: dict[str, Any],
    ) -> dict[str, float]:
        """融合真实 macro_regressor、滑块施政杠杆、历史逆风、外交红利与 Stacking 风险拖累。"""
        ml_deltas = state.gateway.predict_macro_step(state.ml_state(), sliders, state.neighbors)
        scale = float(state.config.get("slider_effect_scale", 1.2))
        headwind = state.config.get("structural_headwind") or {}
        diff_mult = 1.28 if state.difficulty == "hardcore" else 1.0

        # 滑块政策推力（相对中位值 50 生效，调整滑块即有清晰回报与取舍）
        slider_deltas = {key: 0.0 for key in METRIC_KEYS}
        for sd in state.config.get("sliders") or []:
            key = str(sd["key"])
            val = float(sliders.get(key, sd.get("default", 50.0)))
            effects = sd.get("macro_effects") or {}
            for metric in METRIC_KEYS:
                slider_deltas[metric] += float(effects.get(metric, 0.0)) * (val - 50.0) * scale

        # 外交条约红利：同盟 / 商约 / 互不侵犯带来真实长期收益，激励积极外交
        dividends = {key: 0.0 for key in METRIC_KEYS}
        dip_now = float(state.metrics.get("diplomacy", 50.0))
        dip_scale = 0.25 if dip_now >= 62.0 else (0.6 if dip_now >= 52.0 else 1.0)
        for n in state.neighbors:
            st = str(n.get("status", "active"))
            if st == "allied":
                dividends["diplomacy"] += 0.9 * dip_scale
                dividends["military"] += 0.65
                dividends["economy"] += 0.65
                dividends["society"] += 0.8
            elif st == "trade":
                dividends["economy"] += 1.2
                dividends["diplomacy"] += 0.5 * dip_scale
                dividends["society"] += 0.55
            elif st == "truce":
                dividends["diplomacy"] += 0.4 * dip_scale
                dividends["society"] += 0.45

        # 玩家吞并领土与贸易特许小国的红利（v3 §4.1：属国/殖民地红利改由
        # `backend.subjects.subject_income` 按忠诚度与贡率计算，不再用固定分红）。
        player_code = str(state.config.get("player_country"))
        owned_extras = sum(
            1
            for ov in state.territory_overrides.values()
            if isinstance(ov, dict)
            and ov.get("owner") == player_code
            and self._is_annexed_override(ov)
        )
        if owned_extras:
            dividends["economy"] += 0.6 * owned_extras
            dividends["military"] += 0.4 * owned_extras
        for minor in state.minor_states.values():
            if minor.get("trade_charter") and minor.get("stance") != "annexed":
                dividends["economy"] += 0.7
            # 旧「势力附庸」固定分红（+0.8/+0.6）已由属国注册表接管；
            # 若该小国已进入 `state.subjects`，此处不再重复计。
            if (
                minor.get("stance") == "vassal"
                and minor.get("sphere_owner") == player_code
                and str(minor.get("code") or "").upper() not in (state.subjects or {})
            ):
                dividends["economy"] += 0.8
                dividends["military"] += 0.6
        if state.subjects or state.colonies:
            subject_dividends = subjects_module.subject_income(state)
            # 战时行政：玩家占领他国殖民省份时，50% 份额计入经济分红；
            # 玩家殖民省被占则已由 subject_income 的控制过滤归零。
            player_war_admin = (
                subjects_module.war_administration_income(state).get(player_code) or {}
            )
            raw_sub_econ = max(
                0.0,
                float(subject_dividends["economy"])
                + float(player_war_admin.get("economy", 0.0) or 0.0),
            )
            # 属国/殖民地原始产值按边际递减映射到 0–100 经济评分增量（上限 +2.8/回合），
            # 防止 era3 德意志等多殖民地大国单回合工业产值暴涨 +40+。
            dividends["economy"] += (
                2.8 * raw_sub_econ / (raw_sub_econ + 28.0) if raw_sub_econ > 0 else 0.0
            )
            dividends["military"] += min(2.0, float(subject_dividends["military"]))
            dividends["diplomacy"] += min(2.0, float(subject_dividends["diplomacy"]))

        # Stacking 共识高危时的内政与外交拖累（滚雪球效应）
        stacking_risk = float(prediction["stacking_consensus"]["war_risk"])
        excess_risk = max(0.0, stacking_risk - 0.52)
        risk_drag = {
            "economy": -2.2 * excess_risk * diff_mult,
            "military": -0.6 * excess_risk * diff_mult,
            "society": -2.4 * excess_risk * diff_mult,
            "diplomacy": -2.6 * excess_risk * diff_mult,
        }

        combined: dict[str, float] = {}
        for metric in METRIC_KEYS:
            val = (
                float(ml_deltas.get(metric, 0.0))
                + slider_deltas[metric]
                + float(headwind.get(metric, 0.0)) * diff_mult
                + dividends[metric]
                + risk_drag[metric]
            )
            combined[metric] = round(val, 3)

        # 稳定度耦合：正向增量乘政体乘数、负向增量乘危机乘数，并叠加四维直接漂移。
        # s == 0.0 时 pos_mult = neg_mult = 1.0、drift = 0.0，严格保持开局基线不变。
        if (state.config.get("feature_flags") or {}).get("stability", False):
            alpha_map = state.config.get("stability_alpha") or ERA_STABILITY_ALPHA.get(
                state.era_id, {}
            )
            drifts = stability_metric_drifts(state.stability, alpha_map)
            pos_mults = stability_positive_metric_multipliers(state.stability, alpha_map)
            macro = stability_macro_multipliers(state.stability)
            pos_mult = float(macro["pos_mult"])
            neg_mult = float(macro["neg_mult"])
            for metric in METRIC_KEYS:
                val = float(combined.get(metric, 0.0))
                if val > 0:
                    val = val * float(pos_mults.get(metric, 1.0)) * pos_mult
                elif val < 0:
                    val = val * neg_mult
                val += float(drifts.get(metric, 0.0))
                combined[metric] = round(val, 3)
        return combined

    # --------------------------------------------------------------- preview
    def _apply_turn_multipliers(
        self, state: GameState, deltas: dict[str, float], is_anomaly: bool
    ) -> dict[str, float]:
        """把异常惩罚缩放与政体宏观乘数应用到四维增量上（next_turn / preview_turn 共用）。"""
        penalty = state.config.get("anomaly_penalty") or {}
        multiplier = (
            float(penalty.get("macro_effect_multiplier", 1.0)) if is_anomaly else 1.0
        )
        regime_mult = regime_macro_multiplier(state.regime_state)
        applied: dict[str, float] = {}
        for key in METRIC_KEYS:
            raw_d = float(deltas.get(key, 0.0)) * multiplier
            if raw_d > 0:
                raw_d *= regime_mult
            applied[key] = round(raw_d, 3)
        return applied

    @_locked
    def preview_turn(self, era_id: str, sliders: dict[str, Any]) -> dict[str, Any]:
        state = self._require_state(era_id)
        merged, used, valid, breakdown = self._validate_sliders(state, sliders)
        prediction = state.gateway.predict_cabinet_and_stacking(
            state.ml_state(), merged, state.neighbors
        )
        deltas = self._compute_effective_deltas(state, merged, prediction)
        penalty = state.config.get("anomaly_penalty") or {}
        grace = int(state.config.get("anomaly_grace_turns", 1))
        anomaly_penalty_applied = bool(prediction["is_anomaly"]) and (
            state.current_turn > grace
        )
        return {
            "cabinet_predictions": prediction["cabinet_predictions"],
            "stacking_consensus": prediction["stacking_consensus"],
            "gmm_anomaly_score": prediction["gmm_anomaly_score"],
            "is_anomaly": prediction["is_anomaly"],
            "anomaly_penalty_applied": anomaly_penalty_applied,
            "budget_used": used,
            "budget_limit": state.budget_limit,
            "budget_valid": valid,
            "budget_breakdown": breakdown,
            "gmm_threshold": prediction["gmm_threshold"],
            "gmm_penalty_warning": (
                penalty.get("message") if prediction["is_anomaly"] else None
            ),
            "projected_deltas": self._apply_turn_multipliers(
                state, deltas, anomaly_penalty_applied
            ),
            "projected_deltas_raw": {
                key: round(float(deltas.get(key, 0.0)), 3) for key in METRIC_KEYS
            },
            "bayes_crisis_prob": prediction["bayes_crisis_prob"],
            "risk_channels": self._player_risk_channels(state),
            "model_status": state.gateway.metadata(),
            # 预览只需轻量 v2 标量 + 精简国家投影；不携带 countries 全量、
            # brewing_situations / subjects / colonies / wars / province_overrides，
            # 避免同一份大载荷在推演热路径上重复序列化（era4 ~830 KB → < 50 KB）。
            "stability": round(float(state.stability), 4),
            "stability_score": stability_to_score(state.stability),
            "stability_tier": str(stability_tier(state.stability)["label"]),
            "reputation": round(float(state.reputation), 4),
            "countries": self._preview_countries_payload(state),
            "call_results": [],
            "feature_flags": dict(state.config.get("feature_flags") or {}),
            "stability_effects": self._stability_effects_payload(state),
        }

    # ------------------------------------------------------------- diplomacy
    def _select_contested_territories(self, state: GameState, enemy_code: str) -> list[str]:
        expand_map = state.config.get("expandable_territories") or {}
        player_code = str(state.config.get("player_country"))
        candidates: list[str] = []
        # 优先选择敌国已吞并或其势力范围内的真实地图小国
        for code, ov in state.territory_overrides.items():
            if (
                self._is_annexed_override(ov)
                and ov.get("owner") == enemy_code
                and code not in candidates
            ):
                candidates.append(code)
        for code in expand_map.get(enemy_code) or []:
            c = str(code)
            if c not in candidates:
                candidates.append(c)
        for code in expand_map.get(player_code) or []:
            c = str(code)
            if c not in candidates:
                candidates.append(c)
        return candidates[:2]

    def _war_outcome_for(
        self, state: GameState, neighbor: dict[str, Any], war: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        player_cinc = float(state.config.get("player_cinc", 0.1))
        ally_cinc_bonus = 0.0
        mob_bonus = 1.0
        morale_bonus = 1.0
        supply_penalty = 1.0
        enemy_mob_bonus = 1.0
        e_supply = 80.0
        if war is not None:
            # 盟友参战提供真实盟友军力支援（按盟友实际 cinc 的 45% 计入联军）
            for ally_code in war.get("allies_called") or []:
                ally = next((n for n in state.neighbors if str(n["code"]) == str(ally_code)), None)
                if ally:
                    ally_cinc_bonus += float(ally.get("cinc", 0.05)) * 0.45
            if war.get("mobilized"):
                mob_bonus = 1.18
            if war.get("enemy_mobilized"):
                enemy_mob_bonus = 1.16
            morale = float(war.get("player_morale", 78.0))
            morale_bonus = 0.80 + (morale / 100.0) * 0.28
            e_supply = float(war.get("enemy_supply", 80.0))
            supply_penalty = 0.66 + (e_supply / 100.0) * 0.38
        player_code = str(state.config.get("player_country", "PLAYER"))
        enemy_code = str(neighbor["code"])
        player_supply = 0.85
        player_str = (
            self._strength(state, player_cinc + ally_cinc_bonus, player_code, supply=player_supply)
            * mob_bonus
            * morale_bonus
        )
        enemy_cinc = float(neighbor.get("cinc", 0.05))
        # 敌军军力按其客观国力基数计算（不受玩家自身低军备拖累），并叠加补给与敌国总动员
        enemy_str = max(
            0.01,
            self._strength(state, enemy_cinc * 1.05, enemy_code, supply=e_supply / 100.0),
        ) * supply_penalty * enemy_mob_bonus
        outcome = state.gateway.predict_war_outcome(player_str, enemy_str)
        if war is not None:
            # 模型只吃静态国力/士气/补给；把已经打出来的战局（战分 / 前线 / 占领省）
            # 作为有界动量修正折进来，避免「战分 +86.9 但胜率仍停在宣战瞬间」。
            ws = _clamp(float(war.get("warscore", 0.0) or 0.0), -100.0, 100.0)
            fl = _clamp(float(war.get("frontline", ws) or 0.0), -100.0, 100.0)
            occupied_share = _clamp(float(war.get("occupied_share", 0.0) or 0.0), -1.0, 1.0)
            progress = _clamp(
                0.10 * (ws / 100.0) + 0.04 * (fl / 100.0) + 0.06 * occupied_share,
                -0.15,
                0.15,
            )
            if abs(progress) > 1e-9:
                base_rate = float(outcome["attacker_win_rate"])
                adjusted = _clamp(base_rate + progress, 0.03, 0.97)
                outcome = dict(outcome)
                outcome["attacker_win_rate"] = round(adjusted, 4)
                outcome["defender_win_rate"] = round(1.0 - adjusted, 4)
                features = dict(outcome.get("features") or {})
                features["war_progress_adjustment"] = round(progress, 4)
                outcome["features"] = features
        if int(state.regime_state.get("general_staff_turns", 0)) > 0:
            boosted = round(_clamp(float(outcome["attacker_win_rate"]) + 0.06, 0.02, 0.98), 4)
            outcome = dict(outcome)
            outcome["attacker_win_rate"] = boosted
            outcome["defender_win_rate"] = round(1.0 - boosted, 4)
        return outcome

    def _refresh_player_war_win_rates(self, state: GameState) -> None:
        """回合推进后按当前战分 / 前线 / 占领省重算玩家战争的 SVM 胜率。

        ``wars.step_wars`` 只读取记录里既有的 ``svm_win_rate``；若不在回合后刷新，
        胜率会一直停在宣战瞬间，无法反映已占领省份与战分优势。这里用兼容投影
        （玩家视角）调用 :meth:`_war_outcome_for` 并把新胜率写回权威记录。
        """
        player = str(state.config.get("player_country", ""))
        if not player:
            return
        changed = False
        for code, compat in list(state.active_wars.items()):
            if not isinstance(compat, dict):
                continue
            war_id = self._player_war_id_for(state, str(code))
            if war_id is None:
                continue
            record = wars_module.get_war(state, war_id)
            neighbor = next((n for n in state.neighbors if str(n["code"]) == str(code)), None)
            if record is None or neighbor is None:
                continue
            side = wars_module.player_war_side(record, player) or "attackers"
            enemy_side = wars_module.other_side(side)
            own_codes = {str(c) for c in wars_module.side_codes(record, side)}
            enemy_codes = {str(c) for c in wars_module.side_codes(record, enemy_side)}
            occupied = record.get("provinces_occupied")
            occupied_map = occupied if isinstance(occupied, dict) else {}
            own_occ = sum(1 for occ in occupied_map.values() if str(occ) in own_codes)
            enemy_occ = sum(1 for occ in occupied_map.values() if str(occ) in enemy_codes)
            contested = len(record.get("contested_provinces") or [])
            occupied_share = _clamp((own_occ - enemy_occ) / max(1, contested), -1.0, 1.0)
            view = dict(compat)
            view["occupied_share"] = occupied_share
            outcome = self._war_outcome_for(state, neighbor, view)
            rate = round(float(outcome["attacker_win_rate"]), 4)
            wars_module._set_side(record, "svm_win_rate", side, rate)
            wars_module._set_side(record, "svm_win_rate", enemy_side, round(1.0 - rate, 4))
            record.setdefault("svm_win_rate", {})["attackers"] = round(rate if side == "attackers" else 1.0 - rate, 4)
            record["svm_win_rate"]["defenders"] = round(1.0 - record["svm_win_rate"]["attackers"], 4)
            method = str(outcome.get("method") or "lanchester_prior")
            methods = record.setdefault("svm_method", {})
            for member in own_codes | enemy_codes:
                methods[str(member)] = method
            methods["attackers"] = method
            methods["defenders"] = method
            changed = True
        if changed:
            wars_module.sync_player_active_wars(state)

    def _count_same_cluster_neighbors(self, state: GameState) -> int:
        """统计与玩家同一聚类簇的邻国数量（直接读聚类缓存 / 实时分配，不依赖 map_states）。

        旧实现读 `state.map_states`，迫使 `next_turn` 在回合中途先全量重建地图。
        这里改用 `_neighbor_cluster`（内部带缓存），语义完全一致。
        """
        p_code = str(state.config.get("player_country", ""))
        assignments = state.gateway.get_cluster_assignments(
            state.ml_state(), state.sliders, state.neighbors
        )
        p_cid = int((assignments.get(p_code) or {}).get("cluster_id", -1))
        if p_cid < 0:
            return 0
        count = 0
        for idx, neighbor in enumerate(state.neighbors):
            code = str(neighbor["code"])
            assignment = self._neighbor_cluster(
                state, neighbor, idx, assignments.get(code) or {}
            )
            if int(assignment.get("cluster_id", -2)) == p_cid:
                count += 1
        return count

    def _sync_regime_budget_limit(self, state: GameState) -> None:
        bonus = (
            float(state.regime_state.get("budget_bonus", 0.0))
            if int(state.regime_state.get("budget_turns", 0)) > 0
            else 0.0
        )
        state.budget_limit = round(max(10.0, float(state.base_budget_limit) + bonus), 2)

    @_locked
    def act_regime(self, action_id: str) -> dict[str, Any]:
        """执行当前政体专属大决议（3 回合冷却，不占外交点数，含清晰收益与 ML 代价）。"""
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法颁布政体决议", 409)
        action_def = find_regime_action(state.era_id, str(action_id))
        if action_def is None:
            raise EngineError(f"当前政体不支持决议：{action_id}", 400)

        regime = state.regime_state
        refresh_regime_view(regime)
        cd = int(regime.get("cooldown_remaining", 0))
        if cd > 0:
            self._sync_countries_state(state)
            return {
                "success": False,
                "message": f"政体大决议冷却中，还需等待 {cd} 个回合后方可再次颁布。",
                "regime_state": copy.deepcopy(regime),
                "budget_limit": state.budget_limit,
                "state_metrics": dict(state.metrics),
                "neighbors": self._neighbors_payload(state),
                "map_states": state.map_states,
                "active_wars": self._active_wars_payload(state),
                "world_dispatches": list(state.world_dispatches),
                "diplomacy_availability": state.diplomacy_availability,
                **self._v2_payload(state),
            }

        regime["cooldown_remaining"] = REGIME_COOLDOWN_TURNS
        for key, delta in (action_def.get("effects") or {}).items():
            if key in METRIC_KEYS:
                state.metrics[key] = round(_clamp(float(state.metrics[key]) + float(delta)), 2)

        # 和平/战时条件奖励（如德意志总参谋部）
        if action_def.get("war_boost") and state.active_wars:
            fl_add = float(action_def["war_boost"].get("frontline", 0.0))
            mo_add = float(action_def["war_boost"].get("morale", 0.0))
            for war in state.active_wars.values():
                war["frontline"] = round(_clamp(float(war.get("frontline", 0.0)) + fl_add, -100.0, 100.0), 1)
                war["player_morale"] = round(_clamp(float(war.get("player_morale", 78.0)) + mo_add, 10.0, 100.0), 1)
                self._recalc_warscore(war)
                self._sync_war_occupation(state, war)
        elif action_def.get("peace_bonus"):
            for key, delta in action_def["peace_bonus"].items():
                if key in METRIC_KEYS:
                    state.metrics[key] = round(_clamp(float(state.metrics[key]) + float(delta)), 2)

        meter_delta = float(action_def.get("meter_delta", 0.0))
        regime["meter_value"] = round(_clamp(float(regime.get("meter_value", 60.0)) + meter_delta), 1)

        buff = action_def.get("buff") or {}
        if buff.get("budget_turns"):
            regime["budget_bonus"] = float(buff.get("budget_bonus", 0.0))
            regime["budget_turns"] = int(buff["budget_turns"])
        if buff.get("general_staff_turns"):
            regime["general_staff_turns"] = int(buff["general_staff_turns"])
            for w_code, war in state.active_wars.items():
                nb = next((n for n in state.neighbors if str(n["code"]) == w_code), None)
                if nb:
                    out = self._war_outcome_for(state, nb, war)
                    war["svm_win_rate"] = round(float(out["attacker_win_rate"]), 4)
        if buff.get("gmm_shield_turns"):
            regime["gmm_shield_turns"] = int(buff["gmm_shield_turns"])
        if buff.get("crisis_shield_turns"):
            regime["crisis_shield_turns"] = int(buff["crisis_shield_turns"])

        rel_delta = float(action_def.get("neighbor_rel_delta", 0.0))
        same_bonus = float(action_def.get("same_cluster_bonus", 0.0))
        if rel_delta or same_bonus:
            p_code = str(state.config.get("player_country", ""))
            p_cid = (state.map_states.get(p_code) or {}).get("cluster_id", -1)
            for nb in state.neighbors:
                if nb.get("status") == "at_war":
                    continue
                extra = same_bonus if (p_cid >= 0 and (state.map_states.get(str(nb["code"])) or {}).get("cluster_id", -2) == p_cid) else 0.0
                nb["relation"] = round(_clamp(float(nb["relation"]) + rel_delta + extra, -100.0, 100.0), 2)

        self._sync_regime_budget_limit(state)
        pred = state.gateway.predict_cabinet_and_stacking(state.ml_state(), state.sliders, state.neighbors)
        lda_val = state.gateway.predict_lda_scalar(state.ml_state(), state.sliders, state.neighbors)
        from .regime import ml_diagnostics
        diag, readings = ml_diagnostics(
            state.era_id,
            float(regime["meter_value"]),
            pred,
            state.metrics,
            lda_val,
            self._count_same_cluster_neighbors(state),
        )
        regime["ml_diagnosis"] = diag
        regime["ml_readings"] = readings
        msg = f"颁布政体决议「{action_def['title']}」：{action_def['benefit']}（代价：{action_def['cost']}；冷却 {REGIME_COOLDOWN_TURNS} 回合）。"
        regime["last_decree_note"] = msg
        refresh_regime_view(regime)

        player_code = str(state.config.get("player_country", "PLAYER"))
        player_name = str(state.config.get("player_country_name", player_code))
        dispatches = list(state.world_dispatches)
        self._emit_dispatch(
            state,
            dispatches,
            actor_code=player_code,
            actor_name=player_name,
            kind="alliance" if meter_delta >= 0 else "ultimatum",
            title=str(action_def.get("dispatch_title") or action_def["title"]),
            detail=msg,
            model_driver=str(action_def.get("ml_tag") or "政体中枢"),
        )
        state.world_dispatches = dispatches
        state.action_log.append(f"{_year_label(state.year)}{msg}")
        state.map_states = self._build_map_states(state)
        self._sync_countries_state(state)

        return {
            "success": True,
            "message": msg,
            "regime_state": copy.deepcopy(regime),
            "budget_limit": state.budget_limit,
            "state_metrics": dict(state.metrics),
            "neighbors": self._neighbors_payload(state),
            "map_states": state.map_states,
            "active_wars": self._active_wars_payload(state),
            "world_dispatches": dispatches,
            "diplomacy_availability": state.diplomacy_availability,
            **self._v2_payload(state),
        }

    @staticmethod
    def _is_superpower_enemy(state: GameState, neighbor: dict[str, Any]) -> bool:
        p_cinc = max(0.01, float(state.config.get("player_cinc", 0.1)))
        e_cinc = float(neighbor.get("cinc", 0.05))
        return e_cinc >= 0.14 or (e_cinc / p_cinc) >= 2.2

    @staticmethod
    def _recalc_warscore(war: dict[str, Any]) -> None:
        frontline = float(war.get("frontline", war.get("warscore", 0.0)))
        e_supply = float(war.get("enemy_supply", 80.0))
        morale = float(war.get("player_morale", 78.0))
        # 补给优势只有在未全面溃败时才按比例折算，杜绝靠纯压补给凭空获得正战分
        supply_edge = (70.0 - e_supply) * (0.24 if frontline >= -10.0 else 0.08)
        morale_edge = (morale - 65.0) * 0.12
        war["warscore"] = round(_clamp(frontline + supply_edge + morale_edge, -100.0, 100.0), 1)

    def _war_peace_options(self, state: GameState, war: dict[str, Any]) -> list[dict[str, Any]]:
        enemy_code = str(war["enemy_code"])
        ws = float(war.get("warscore", 0.0))
        turns_w = int(war.get("turns_at_war", 0))
        contested = list(war.get("contested_territories") or [])
        enemy_minors = [
            m
            for m in state.minor_states.values()
            if m.get("sphere_owner") == enemy_code and m.get("stance") in {"vassal", "annexed"}
        ]
        can_white = turns_w >= 2 or ws >= 15.0
        options: list[dict[str, Any]] = [
            {
                "id": "white_peace",
                "label": "停战协定（白色和平）",
                "cost": 0,
                "description": "双方立即停火并进入 4 回合停战期（社会 +2）。",
                "available": can_white,
                "reason": None if can_white else "需交战满 2 回合或战分 ≥ +15%",
            },
            {
                "id": "war_reparations",
                "label": "战争赔款",
                "cost": 20,
                "description": "敌方支付战时赔款：我国经济 +8，敌方国力 -6%。",
                "available": ws >= 20.0,
                "reason": None if ws >= 20.0 else "需战分 ≥ +20%",
            },
            {
                "id": "force_disarmament",
                "label": "强迫裁军与停战延长",
                "cost": 30,
                "description": "强制敌国裁撤军备（国力 -14%），停战延至 6 回合，外交 +6。",
                "available": ws >= 30.0,
                "reason": None if ws >= 30.0 else "需战分 ≥ +30%",
            },
            {
                "id": "cede_territory",
                "label": "割让争议领土",
                "cost": 45,
                "description": (
                    f"永久割让【{self._territory_display_name(state, contested[0])}】并获经济 +6、外交 +5。"
                    if contested
                    else "无可用争议领土，改为高额战略赔偿（经济 +10、外交 +6）。"
                ),
                "available": ws >= 45.0,
                "reason": None if ws >= 45.0 else "需战分 ≥ +45%",
            },
            {
                "id": "liberate_minor",
                "label": (
                    f"解放被控小国（{enemy_minors[0]['display_name']}）"
                    if enemy_minors
                    else "解放敌控附庸/小国"
                ),
                "cost": 25,
                "description": "恢复该背景小国完全独立并大幅倒向我国，外交 +9、社会 +4。",
                "available": bool(enemy_minors) and ws >= 25.0,
                "reason": (
                    None
                    if (enemy_minors and ws >= 25.0)
                    else ("敌国当前未控制任何小国" if not enemy_minors else "需战分 ≥ +25%")
                ),
            },
            {
                "id": "humiliate_concede",
                "label": "割地赔款求和（止损保命）",
                "cost": 0,
                "description": "战局不利时紧急停战（经济 -8、外交 -6），避免 -100% 全线溃败。",
                "available": ws <= -30.0,
                "reason": None if ws <= -30.0 else "仅在战分 ≤ -30% 时需要割地求和",
            },
        ]
        return options

    def _start_war(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        *,
        initiated_by: str,
        outcome: dict[str, Any],
        dispatches: list[dict[str, Any]],
    ) -> dict[str, Any]:
        code = str(neighbor["code"])
        win_rate = float(outcome["attacker_win_rate"])
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))
        # [OWNER:B3] v3 §5.1：先在泛化战争注册表走全部规则校验。
        # 玩家路径：WarRejected 原样上抛（act_diplomacy 捕获后友好提示、不扣点）；
        # AI / 事件路径：规则拒绝时沿用旧路径（保持既有 AI 行为不变）。
        try:
            # [OWNER:B3] v3 §5.2 兼容：旧引擎仅以**目标国**停战期作为宣战门槛；泛化规则
            # 会检查所有参战方。开局互不侵犯条约会在 `_reproject_polities` 中给玩家本体
            # 也合成 truce_until_turn，导致无法向任何非停战国宣战——临时清零玩家自身
            # 停战、调用后恢复（目标国停战仍由上方门槛拦截，平衡语义不变）。
            truce_backup = (
                SimulationEngine._stash_player_truce(state)
                if initiated_by == "player"
                else None
            )
            try:
                record_war_id = wars_module.start_war(
                    state,
                    [player_code],
                    [code],
                    initiated_by="player" if initiated_by == "player" else "ai",
                    dispatches=[],  # 战报由旧路径下发，避免重复卡片
                )
            finally:
                if truce_backup is not None:
                    SimulationEngine._restore_player_truce(state, truce_backup)
        except wars_module.WarRejected:
            if initiated_by == "player":
                raise
            # v3 §5.1：AI / 事件路径**不得**再回落到「无记录遗留战局」。
            # 旧回落会绕过泛化规则（同时 ≤2 场玩家战争、停战期、每回合 ≤1 场新宣战），
            # 实测 era3 会在玩家进攻法国时额外冒出对英、对比荷卢两场无记录战争，
            # 社会指标三倍流失直接崩盘。规则拒绝时 AI 本回合不宣战。
            return {}
        else:
            record = wars_module.get_war(state, record_war_id)
            if record is not None:
                # 用主战时引擎的 SVM 评估覆盖 Lanchester 先验，保证 UI / 战报口径一致
                record["svm_win_rate"][player_code] = round(win_rate, 4)
                record["svm_win_rate"][code] = round(1.0 - win_rate, 4)
                record["svm_win_rate"]["attackers"] = round(win_rate, 4)
                record["svm_win_rate"]["defenders"] = round(1.0 - win_rate, 4)
                method = str(outcome.get("method") or "lanchester_prior")
                for side_key in (player_code, code, "attackers", "defenders"):
                    record["svm_method"][side_key] = method
                wars_module.recalc_warscore(record, wars_module.capital_map(state))
        neighbor["relation"] = -100.0
        neighbor["status"] = "at_war"
        neighbor["diplomacy_status"] = "交战"
        contested = self._select_contested_territories(state, code)
        is_super = self._is_superpower_enemy(state, neighbor)
        initial_fl = round(_clamp((win_rate - 0.5) * 24.0, -24.0, 18.0), 1)
        init_enemy_stance = "counter_offensive" if win_rate < 0.45 else "fortify"
        war = {
            "enemy_code": code,
            "enemy_name": str(neighbor["display_name"]),
            "warscore": initial_fl,
            "frontline": initial_fl,
            "enemy_supply": 90.0 if is_super else 82.0,
            "player_morale": 76.0 if win_rate >= 0.4 else 66.0,
            "turns_at_war": 0,
            "war_exhaustion": 5.0,
            "stance": "balanced",
            "enemy_stance": init_enemy_stance,
            "enemy_mobilized": False,
            "tactic_ordered_this_turn": False,
            "strategic_depth": "superpower" if is_super else "standard",
            "last_battle_report": (
                f"战争爆发！敌军预备采取「{ENEMY_STANCE_CN[init_enemy_stance]}」"
                + ("（大国纵深：单挑极难动摇其本土，务必联合盟友或稳守破交）" if is_super else "")
            ),
            "svm_win_rate": round(win_rate, 4),
            "svm_method_detail": str(
                outcome.get("method_detail") or outcome.get("method") or ""
            ),
            "svm_used": bool(outcome.get("svm_used", False)),
            "initiated_by": initiated_by,
            "contested_territories": contested,
            "allies_called": [],
            "mobilized": False,
            "guerrilla_active": False,
        }
        self._recalc_warscore(war)
        state.active_wars[code] = war
        if f"war_{code}" not in state.flags:
            state.flags.append(f"war_{code}")
        wars_module.sync_player_active_wars(state)
        war = dict(state.active_wars.get(code) or war)
        if initiated_by == "player":
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=player_code,
                actor_name=player_name,
                kind="war",
                title=f"{player_name}向{neighbor['display_name']}正式宣战",
                detail=(
                    f"{self._outcome_method_label(outcome)} 评估首轮战局胜率 "
                    f"{win_rate * 100:.0f}%，双方围绕前线、补给与士气进入多回合战局。"
                ),
                model_driver=self._outcome_method_label(outcome),
            )
        else:
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=code,
                actor_name=str(neighbor["display_name"]),
                kind="war",
                title=f"{neighbor['display_name']}主动向我国宣战！",
                detail=f"开战风险突破红线（{float(neighbor.get('war_onset_risk', 0.8)) * 100:.0f}%），{neighbor['display_name']}越境进攻！",
                model_driver="Logistic",
            )
        return war

    def _act_minor_diplomacy(
        self, state: GameState, minor: dict[str, Any], action: str
    ) -> dict[str, Any]:
        action_def = MINOR_ACTIONS.get(action)
        if action_def is None:
            raise EngineError(f"背景小国不支持该外交动作：{action}", 400)
        cost = int(action_def.get("cost", 1))
        if state.diplomacy_points < cost:
            raise EngineError(
                f"外交点数不足：需要 {cost}，剩余 {state.diplomacy_points}", 400
            )

        code = str(minor["code"])
        name = str(minor["display_name"])
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))

        state.map_states = self._build_map_states(state)
        avail = (minor.get("action_availability") or {}).get(action) or {
            "allowed": True,
            "gate_reason": None,
            "acceptance_score": None,
            "will_accept": True,
        }
        outcome = state.gateway.predict_war_outcome(
            self._strength(state, float(state.config.get("player_cinc", 0.1))),
            max(0.012, float(minor.get("military_strength", 0.03))),
        )
        svm_win = float(outcome["attacker_win_rate"])

        if not avail.get("allowed", True):
            reason = avail.get("gate_reason") or "当前不满足条件"
            return self._minor_diplomacy_payload(
                state,
                minor,
                success=False,
                svm_win_rate=svm_win,
                message=f"无法对 {name} 执行「{action_def['label']}」：{reason}（未扣除外交点）。",
                dispatches=[],
            )
        if action == "demand_vassalage" and not avail.get("will_accept", False):
            score = avail.get("acceptance_score", 0)
            return self._minor_diplomacy_payload(
                state,
                minor,
                success=False,
                svm_win_rate=svm_win,
                message=f"{name} 拒绝纳入势力范围（ML 接受度 {score:+d} < 0，建议先拉拢建交或提升军力威慑，未扣除外交点）。",
                dispatches=[],
            )

        state.diplomacy_points -= cost
        dispatches: list[dict[str, Any]] = []
        if action == "guarantee_independence":
            minor["guaranteed_by_player"] = True
            minor["resistance_will"] = round(_clamp(float(minor["resistance_will"]) + 15.0, 20.0, 100.0), 1)
            minor["inclination"] = round(_clamp(float(minor["inclination"]) + 18.0, -100.0, 100.0), 1)
            state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 1.2), 2)
            if minor.get("stance") == "pressured":
                minor["stance"] = "independent"
                minor["aggressor_code"] = None
                minor["aggressor_name"] = None
                minor["pressure_turns"] = 0
                minor["cooldown_until_turn"] = state.current_turn + 3
            message = f"我国正式担保【{name}】独立！其抵抗意志提升至 {minor['resistance_will']:.0f}，大幅威慑他国吞并企图。"
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=player_code,
                actor_name=player_name,
                kind="guarantee",
                title=f"{player_name}宣布担保{name}独立主权",
                detail=message,
                model_driver="Logistic",
            )
        elif action == "court_minor":
            minor["inclination"] = round(_clamp(float(minor["inclination"]) + 22.0, -100.0, 100.0), 1)
            minor["resistance_will"] = round(_clamp(float(minor["resistance_will"]) + 6.0, 20.0, 100.0), 1)
            state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 0.8), 2)
            message = f"遣使拉拢【{name}】：对我国倾向升至 {minor['inclination']:+.0f}，外交声望小幅提升。"
        elif action == "aid_resistance":
            minor["aided_this_turn"] = True
            minor["resistance_will"] = round(_clamp(float(minor["resistance_will"]) + 18.0, 20.0, 100.0), 1)
            minor["inclination"] = round(_clamp(float(minor["inclination"]) + 15.0, -100.0, 100.0), 1)
            state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 1.5), 2)
            agg_code = minor.get("aggressor_code")
            agg_note = ""
            if minor.get("stance") == "defending":
                minor["defense_progress"] = round(
                    _clamp(float(minor.get("defense_progress", 0.0)) + 28.0, -100.0, 100.0), 1
                )
                agg_neighbor = next((n for n in state.neighbors if str(n["code"]) == str(agg_code)), None)
                if agg_neighbor:
                    agg_neighbor["cinc"] = round(max(0.015, float(agg_neighbor["cinc"]) * 0.96), 4)
                    agg_neighbor["relation"] = round(_clamp(float(agg_neighbor["relation"]) - 8.0, -100.0, 100.0), 2)
                    agg_note = f"，保卫战进度跃升至 {minor['defense_progress']:+.0f}%，并消耗了{agg_neighbor['display_name']}的军力"
            elif minor.get("stance") == "pressured":
                minor["pressure_turns"] = max(0, int(minor.get("pressure_turns", 0)) - 1)
                agg_note = "，有效顶住了外部施压"
            message = f"向【{name}】输送军援装备（经济 -1.5）：抵抗意志升至 {minor['resistance_will']:.0f}{agg_note}。"
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=code,
                actor_name=name,
                kind="minor_aid",
                title=f"{player_name}秘密军援{name}抵抗外敌",
                detail=message,
                model_driver="RBF SVM",
            )
        elif action == "minor_trade":
            minor["trade_charter"] = True
            minor["inclination"] = round(_clamp(float(minor["inclination"]) + 10.0, -100.0, 100.0), 1)
            state.metrics["economy"] = round(_clamp(state.metrics["economy"] + 1.5), 2)
            message = f"与【{name}】签署贸易特许协定：即刻经济 +1.5，此后每回合提供 +0.7 商路红利。"
        else:  # demand_vassalage
            minor["stance"] = "vassal"
            minor["sphere_owner"] = player_code
            minor["sphere_owner_name"] = player_name
            minor["aggressor_code"] = None
            minor["aggressor_name"] = None
            minor["defense_progress"] = 0.0
            minor["inclination"] = round(_clamp(float(minor["inclination"]) + 10.0, -100.0, 100.0), 1)
            state.territory_overrides[code] = {
                "owner": player_code,
                "owner_name": player_name,
                "status": "vassal",
                "year": state.year,
                "territory_name": name,
            }
            # 积极扩张代价：周边大国关系恶化并抬升 Logistic 开战风险
            for n in state.neighbors:
                if n.get("status") != "allied":
                    n["relation"] = round(_clamp(float(n["relation"]) - 10.0, -100.0, 100.0), 2)
            state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 3.0), 2)
            message = (
                f"【{name}】接受朝贡并纳入我国势力范围（每回合经济 +0.8、军事 +0.6）；"
                "此举引发非同盟大国警觉（关系 -10，外交 -3）。"
            )
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=player_code,
                actor_name=player_name,
                kind="vassalage",
                title=f"{name}归附{player_name}势力范围",
                detail=message,
                model_driver="KMeans",
            )

        # E4：高烈度小国外交写入 4 回合外交记忆（驱动「背信宣战 / 包围网」类事件）
        self._record_diplomacy_memory(state, action, code, extra={"source": "minor"})
        state.action_log.append(f"{_year_label(state.year)}{message}")
        state.world_dispatches = list(dispatches)
        state.map_states = self._build_map_states(state)
        return self._minor_diplomacy_payload(
            state,
            minor,
            success=True,
            svm_win_rate=svm_win,
            message=message,
            dispatches=dispatches,
        )

    def _minor_diplomacy_payload(
        self,
        state: GameState,
        minor: dict[str, Any],
        *,
        success: bool,
        svm_win_rate: float,
        message: str,
        dispatches: list[dict[str, Any]],
    ) -> dict[str, Any]:
        self._sync_countries_state(state)
        return {
            "success": success,
            "remaining_points": state.diplomacy_points,
            "updated_relation": round(float(minor.get("inclination", 0.0)), 2),
            "updated_war_risk": round(float(minor.get("war_risk", 0.16)), 4),
            "svm_win_rate": round(float(svm_win_rate), 4),
            "message": message,
            "diplomacy_status": MINOR_STANCE_CN.get(str(minor.get("stance", "independent")), "独立自主"),
            "war_result": None,
            "neighbors": self._neighbors_payload(state),
            "map_states": state.map_states,
            "state_metrics": dict(state.metrics),
            "victory_status": state.victory_status,
            "is_game_over": state.game_over,
            "end_report": state.end_report,
            "difficulty": state.difficulty,
            "diplomacy_availability": state.diplomacy_availability,
            "active_wars": self._active_wars_payload(state),
            "world_dispatches": list(dispatches),
            "territory_overrides": copy.deepcopy(state.territory_overrides),
            "minor_states": self._minor_states_payload(state),
            "crisis_countdown": self._crisis_countdown_payload(state),
            "regime_state": copy.deepcopy(state.regime_state),
            **self._v2_payload(state),
        }

    # ------------------------------------------------ Phase 2 公共动作入口
    @_locked
    def act_province(self, province_id: str, action: str) -> dict[str, Any]:
        """Phase 2 省份动作入口（门控 / 校验在 `province_actions` 内，错误已映射 HTTP 状态）。"""
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法继续省份动作", 409)
        result = apply_province_action(state, province_id, action)
        self._sync_countries_state(state)
        # 省份动作只改单省属性（发展度 / 堡垒 / 占领进度），不影响国家级外交可用性、
        # 聚类或 war_risk。全量 `_build_map_states`（当天数百个政体）属于不必要的
        # 热路径开销；前端靠 `province_overrides` 做即时地图刷新，下一回合末会统一重建。
        state.action_log.append(
            f"{_year_label(state.year)}，{action} 作用于省份 {result.get('province_id')}："
            f"{result.get('message', '')}"
        )
        # Phase 2：响应透传实时省级状态 / 特性开关 / 稳定度影响（ResponseModel extra=allow）
        result["state_metrics"] = dict(state.metrics)
        result["feature_flags"] = dict(state.config.get("feature_flags") or {})
        result["stability_effects"] = self._stability_effects_payload(state)
        result["province_overrides"] = self._province_overrides_payload(state)
        return result

    def _apply_hre_emperor_init_bonus(self, state: GameState) -> None:
        """开局皇帝轻效果：声誉 +5、选侯对皇帝关系 +10（对称，限幅）。"""

        hre_system = state.hre_system
        if not isinstance(hre_system, dict):
            return
        emperor = str(hre_system.get("emperor") or "").strip()
        if not emperor:
            return
        if emperor not in (state.countries or {}):
            emperor = next(
                (
                    str(code)
                    for code in (state.countries or {})
                    if str(code).strip().upper() == emperor.upper()
                ),
                emperor,
            )
        electors = hre_system.get("electors") or hre_system.get("emperor_candidates") or []

        seen: set[int] = set()
        for container in (state.countries or {}, state.polities or {}):
            for code, entry in list(container.items()):
                if not isinstance(entry, dict) or id(entry) in seen:
                    continue
                seen.add(id(entry))
                entry["is_hre_emperor"] = str(code) == emperor
                if str(code) == emperor:
                    entry["reputation"] = round(
                        _clamp(float(entry.get("reputation", 50.0) or 50.0) + 5.0, 0.0, 100.0),
                        2,
                    )

        player_code = str(state.config.get("player_country", "PLAYER"))
        if emperor == player_code:
            state.reputation = round(_clamp(float(state.reputation) + 5.0, 0.0, 100.0), 2)

        relations = state.relations
        if not isinstance(relations, dict):
            relations = {}
            state.relations = relations
        for raw_elector in electors or []:
            elector = str(raw_elector or "").strip()
            if elector not in (state.countries or {}):
                elector = next(
                    (
                        str(code)
                        for code in (state.countries or {})
                        if str(code).strip().upper() == elector.upper()
                    ),
                    elector,
                )
            if not elector or elector == emperor:
                continue
            for a, b in ((elector, emperor), (emperor, elector)):
                row = relations.get(a)
                if not isinstance(row, dict):
                    row = {}
                    relations[a] = row
                row[b] = round(
                    _clamp(float(row.get(b, 0.0) or 0.0) + 10.0, -100.0, 100.0), 2
                )

        hre_system["emperor_bonus"] = {"reputation": 5, "elector_relation": 10}
        state.hre_system = hre_system

    @_locked
    def transfer_hre_emperor(self, new_emperor_id: str) -> dict[str, Any]:
        """神圣罗马帝国皇位转移：校验成员身份，保证皇冠唯一，并回写 `map_states`。"""
        state = self._require_state()
        code = str(new_emperor_id or "").strip()
        entry = state.countries.get(code)
        if not isinstance(entry, dict):
            raise EngineError(f"神圣罗马帝国无此成员：{new_emperor_id}", 404)
        member = str(entry.get("hre_member") or "none")
        if member == "none":
            raise EngineError(f"{new_emperor_id} 并非神圣罗马帝国成员，无法当选皇帝", 400)
        previous = next(
            (
                str(cid)
                for cid, item in state.countries.items()
                if isinstance(item, dict) and bool(item.get("is_hre_emperor", False))
            ),
            None,
        )
        for cid, item in state.countries.items():
            if isinstance(item, dict):
                item["is_hre_emperor"] = str(cid) == code
        state.hre_system = dict(state.hre_system or {})
        state.hre_system["emperor"] = code
        state.hre_system["previous_emperor"] = previous
        state.map_states = self._build_map_states(state)
        state.action_log.append(
            f"{_year_label(state.year)}，神圣罗马帝国皇位由 {previous or '空缺'} 转至 {code}。"
        )
        self._record_diplomacy_memory(
            state, "hre_emperor_transfer", code, extra={"previous": previous}
        )
        emperor_count = sum(
            1
            for item in state.countries.values()
            if isinstance(item, dict) and bool(item.get("is_hre_emperor", False))
        )
        return {
            "previous_emperor": previous,
            "new_emperor": code,
            "emperor_count": emperor_count,
            "hre_system": copy.deepcopy(state.hre_system),
        }

    def _background_diplomacy_stub(self, state: GameState, code: str) -> dict[str, Any]:
        """为背景国构造与 `_diplomacy_payload` 兼容的邻国视图。"""
        player_code = str(state.config.get("player_country", "PLAYER"))
        entry = state.countries.get(code) or {}
        relation = round(get_relation(state.relations, player_code, code, default=0.0), 2)
        at_war = code in state.active_wars
        return {
            "code": code,
            "name": str(entry.get("name", code)),
            "display_name": str(entry.get("display_name", code)),
            "centroid": [0.0, 0.0],
            "relation": relation,
            "cinc": float(entry.get("cinc", 0.03) or 0.03),
            "historical_relations": [],
            "status": "at_war" if at_war else "active",
            "diplomacy_status": "交战" if at_war else relation_status(relation),
            "war_risk": 0.78 if str(entry.get("stance")) == "defending" else 0.2,
            "truce_until_turn": int(entry.get("truce_until_turn", 0) or 0),
            "action_availability": {},
        }

    def _background_neighbor_cinc(self, state: GameState, entry: dict[str, Any]) -> float:
        """为扩张配置国折算客观国力：优先显式 cinc，否则按军事画像推导。"""
        cinc = float(entry.get("cinc") or 0.0)
        if cinc > 0.0:
            return max(0.02, min(0.30, cinc))
        cp = combat_power(
            standing_army=float(entry.get("standing_army", 0.0) or 0.0),
            manpower_pool=float(entry.get("manpower_pool", 0.0) or 0.0),
            discipline=float(entry.get("discipline", 0.55)),
            tech=float(entry.get("technology", 50.0)),
        )
        if cp <= 0.0:
            return 0.05
        # 与 `_strength` 相同的 k_ref=18 折算口径，保证与既有邻国强度可比
        return round(max(0.02, min(0.30, strength_to_cinc(cp, k_ref=18.0))), 4)

    def _ensure_war_neighbor(
        self, state: GameState, target_code: str
    ) -> dict[str, Any] | None:
        """把不在 `state.neighbors` 中的扩充主要国 / 背景国同步为邻居兼容视图。

        战时指挥条（`war_*` / `sue_peace`）、`_compute_diplomacy_availability` 与
        `_resolve_active_wars` 都只遍历 `state.neighbors`：对 PRK / MIL / HRE_BOH
        这类扩张国宣战后必须为其构造并挂载完整邻居字典，否则战时按钮会错误
        路由到背景国 FSM 而抛出「不支持的外交动作」。

        返回值：可直接进入主战时引擎路径的邻居字典；无法构造时返回 `None`
        （调用方回落到背景国 FSM 分支）。
        """
        resolved = resolve_background_target(
            state.era_id, str(target_code), state.countries, state.minor_states
        )
        if resolved is None or resolved in state.minor_states:
            return None
        existing = next(
            (n for n in state.neighbors if str(n["code"]) == resolved), None
        )
        if existing is not None:
            return existing
        entry = state.countries.get(resolved)
        at_war = resolved in state.active_wars
        if entry is None and not at_war:
            return None
        entry = entry if isinstance(entry, dict) else {}
        player_code = str(state.config.get("player_country", "PLAYER"))
        relation = round(
            get_relation(state.relations, player_code, resolved, default=0.0), 2
        )
        name = str(entry.get("name") or resolved)
        display_name = str(entry.get("display_name") or name)
        neighbor: dict[str, Any] = {
            "code": resolved,
            "name": name,
            "display_name": display_name,
            "centroid": [0.0, 0.0],
            "relation": relation,
            "cinc": self._background_neighbor_cinc(state, entry),
            "historical_relations": [],
            "status": "at_war" if at_war else "active",
            "diplomacy_status": "交战" if at_war else relation_status(relation),
            "war_risk": 1.0 if at_war else 0.2,
            "truce_until_turn": int(entry.get("truce_until_turn", 0) or 0),
            "action_availability": {},
            # 内部标记：战局结束 / 吞并后需把状态同步回 `state.countries`
            "is_synthetic": True,
        }
        state.neighbors.append(neighbor)
        return neighbor

    def _sync_synthetic_neighbor_after_war(
        self,
        state: GameState,
        code: str,
        neighbor: dict[str, Any],
        *,
        annexed: bool,
    ) -> None:
        """战局结束（主战时引擎和约）后，把合成邻居视图同步回背景国容器与条约。"""
        entry = state.countries.setdefault(code, {})
        if annexed:
            neighbor["status"] = "annexed"
            neighbor["diplomacy_status"] = "已吞并"
            entry["stance"] = "annexed"
        else:
            neighbor["status"] = "truce"
            neighbor["diplomacy_status"] = "停战"
            truce_until = state.current_turn + 4
            neighbor["truce_until_turn"] = truce_until
            entry["stance"] = (
                "pressured"
                if str(entry.get("stance", "independent")) == "defending"
                else str(entry.get("stance", "independent"))
            )
            entry["truce_until_turn"] = truce_until
            # 与背景国 FSM 的和约保持一致：登记停战条约供后续外交前置校验
            player_code = str(state.config.get("player_country", "PLAYER"))
            state.treaties.append(
                {
                    "type": "truce",
                    "parties": [player_code, code],
                    "start_year": int(state.year),
                    "name": f"{player_code}—{code} 停战协定",
                }
            )
        entry["war_with_player"] = False
        entry["aggressor_code"] = None
        relation = round(
            get_relation(
                state.relations,
                str(state.config.get("player_country", "PLAYER")),
                code,
                default=float(neighbor.get("relation", 0.0)),
            ),
            2,
        )
        neighbor["relation"] = relation

    def _act_background_diplomacy(
        self,
        state: GameState,
        target_code: str,
        action: str,
        peace_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """把宣战 / 结盟 / 和约吞并路由到背景国 FSM，并收敛为统一外交载荷。"""
        player_code = str(state.config.get("player_country", "PLAYER"))
        player_name = str(state.config.get("player_country_name", player_code))
        resolved = resolve_background_target(
            state.era_id, str(target_code), state.countries, state.minor_states
        )
        if resolved is None:
            raise EngineError(f"未知外交对象：{target_code}", 404)
        normalized = "sue_peace" if str(action) == "annex" else str(action)
        if normalized not in FSM_ACTIONS:
            raise EngineError(f"不支持的外交动作：{action}", 400)
        cost = int(ACTION_COSTS.get(normalized, 1))
        if state.diplomacy_points < cost:
            raise EngineError(
                f"外交点数不足：需要 {cost}，剩余 {state.diplomacy_points}", 400
            )
        war = state.active_wars.get(resolved) or {}
        entry = state.countries.get(resolved) or {}
        stub = self._background_diplomacy_stub(state, resolved)
        svm_win_rate = 0.5
        try:
            outcome = state.gateway.predict_war_outcome(
                self._strength(state, float(state.config.get("player_cinc", 0.1))),
                self._strength(state, float(entry.get("cinc", 0.03) or 0.03)),
            )
            svm_win_rate = float(outcome["attacker_win_rate"])
        except Exception:  # pragma: no cover - 模型不可用时回退中性胜率
            logger.warning("战争结果模型不可用，回退中性胜率", exc_info=True)
            svm_win_rate = 0.5

        result = act_on_background_country(
            state.era_id,
            player_code,
            resolved,
            normalized,
            countries=state.countries,
            relations=state.relations,
            minor_states=state.minor_states,
            active_wars=state.active_wars,
            treaties=state.treaties,
            reputation=state.reputation,
            warscore=float(war.get("warscore", 0.0) or 0.0),
            peace_terms=peace_terms,
            year=state.year,
            turn=state.current_turn,
        )
        stub = self._background_diplomacy_stub(state, resolved)
        if not result.get("success"):
            message = f"{result.get('message', '外交动作被拒绝')}（未扣除外交点）。"
            state.map_states = self._build_map_states(state)
            return self._diplomacy_payload(
                state,
                stub,
                success=False,
                svm_win_rate=svm_win_rate,
                message=message,
                war_result=None,
                dispatches=[],
            )

        state.diplomacy_points = max(0, int(state.diplomacy_points) - cost)
        # v3 Q6 回归修复：背景国 FSM 的关系变动必须镜像回政体投影。
        # 背景国（如 era2 的 BYZ）现在同时是注册表领土政体——`state.neighbors`
        # 与 `state.polities` 共享同一 dict，而 `_diplomacy_payload →
        # _sync_countries_state` 会用投影上的 `relation` 回写 `state.relations`。
        # 若不同步，FSM 结算的关系增量（结盟 +25 / 宣战跌落）会被投影旧值覆盖。
        fsm_relation = result.get("relation")
        target_view = next(
            (n for n in state.neighbors if str(n["code"]) == resolved), None
        )
        pass
        fsm_relation = result.get("relation")
        target_view = next(
            (n for n in state.neighbors if str(n["code"]) == resolved), None
        )
        if target_view is not None and fsm_relation is not None:
            mirrored = round(float(fsm_relation), 2)
            target_view["relation"] = mirrored
            target_view["relation_to_player"] = mirrored
        reputation_delta = float(result.get("reputation_delta", 0.0) or 0.0)
        if reputation_delta:
            state.reputation = round(
                _clamp(float(state.reputation) + reputation_delta, 0.0, 100.0), 4
            )
        change = result.get("territory_change")
        if isinstance(change, dict) and change.get("status") == "annexed":
            state.territory_overrides[str(change["code"])] = {
                "owner": str(change["owner"]),
                "owner_name": player_name,
                "status": "annexed",
                "year": int(change.get("year") or state.year),
            }
            # 吞并导致省归属变化后，同步殖民地成员名册。
            subjects_module.prune_colony_membership(state)
        war_dict = state.active_wars.get(resolved)
        if isinstance(war_dict, dict):
            war_dict["svm_win_rate"] = round(svm_win_rate, 4)
        if normalized == "declare_war":
            # 宣战成功后立即为扩张国 / 背景国构造邻居视图：
            # 让 `diplomacy_availability` 生成全部 WARTIME_ACTIONS、
            # `_resolve_active_wars` 逐回合格斗算，且战时按钮可直达主战时引擎。
            war_neighbor = self._ensure_war_neighbor(state, resolved)
            if war_neighbor is not None:
                war_neighbor["status"] = "at_war"
                war_neighbor["diplomacy_status"] = "交战"
                war_neighbor["war_risk"] = 1.0
                war_neighbor["relation"] = round(
                    get_relation(state.relations, player_code, resolved, default=-100.0), 2
                )
        elif normalized == "sue_peace":
            # 经背景国 FSM 和约 / 吞并后，同步已存在的合成邻居视图，避免残留交战状态
            synthetic = next(
                (
                    n
                    for n in state.neighbors
                    if n.get("is_synthetic") and str(n["code"]) == resolved
                ),
                None,
            )
            if synthetic is not None and resolved not in state.active_wars:
                self._sync_synthetic_neighbor_after_war(
                    state, resolved, synthetic, annexed=bool(result.get("annexed"))
                )
        dispatches: list[dict[str, Any]] = []
        dispatch_spec = result.get("dispatch") or {}
        if dispatch_spec:
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=player_code,
                actor_name=player_name,
                kind=str(dispatch_spec.get("kind", "diplomacy")),
                title=str(dispatch_spec.get("title", "背景国外交")),
                detail=str(dispatch_spec.get("detail", "")),
                model_driver=str(dispatch_spec.get("model_driver", "Logistic")),
            )
        state.map_states = self._build_map_states(state)
        message = str(result.get("message") or "")
        if "action" in result and str(result.get("action")) != normalized:  # pragma: no cover
            message = f"{message}"
        memory_action = "annex" if str(action) == "annex" else normalized
        self._record_diplomacy_memory(
            state, memory_action, resolved, extra={"source": "background"}
        )
        successor = None
        if result.get("annexed"):
            successor = self._hre_successor(state, resolved)
        if successor:
            message = f"{message} 皇位由 {successor} 继任。"
        return self._diplomacy_payload(
            state,
            self._background_diplomacy_stub(state, resolved),
            success=True,
            svm_win_rate=svm_win_rate,
            message=message,
            war_result=None,
            dispatches=dispatches,
        )

    def _hre_successor(self, state: GameState, annexed_code: str) -> str | None:
        """若吞并的是神圣罗马帝国皇帝，则按候选人顺位自动转移皇位。"""
        if not state.hre_system:
            return None
        entry = state.countries.get(annexed_code) or {}
        if not bool(entry.get("is_hre_emperor", False)):
            return None
        candidates = [
            str(c)
            for c in (state.hre_system.get("emperor_candidates") or state.hre_system.get("electors") or [])
            if str(c) != annexed_code and str(c) in state.countries
        ]
        if not candidates:
            return None
        try:
            return str(self.transfer_hre_emperor(candidates[0])["new_emperor"])
        except EngineError:  # pragma: no cover - 候选人不合格时保持原状
            return None

    @_locked
    def act_diplomacy(
        self,
        target_country: str,
        action: str,
        peace_terms: list[str] | None = None,
        ally_ids: list[str] | None = None,
        peace_provinces: list[str] | None = None,
    ) -> dict[str, Any]:
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法继续外交动作", 409)
        target_key = str(target_country)
        neighbor = next(
            (n for n in state.neighbors if str(n["code"]) == target_key), None
        )
        # v3 §3.3：注册表里的领土政体一律走主外交路径（含完整 `action_availability`）。
        # 旧顺序先查 `minor_states` 并路由到背景国 FSM，而 FSM 只认 3 个动作
        # （declare_war / alliance / sue_peace），导致既是政体又在 minor_states 的国家
        # （如 era1 的 ROMANR）在 trade_pact 上直接 400。
        #
        # 但 5 个**小国专属动作**（担保独立 / 拉拢建交 / 军援抵抗 / 贸易特许 /
        # 要求朝贡）只在 `_act_minor_diplomacy` 里实现，主外交路径没有它们的
        # `action_def`，会落到「不支持的外交动作」400。因此这 5 个动作仍然
        # 委托给小国 FSM —— 它们针对的本来就是背景国语义。
        if target_key in state.minor_states and action in MINOR_ACTIONS:
            return self._act_minor_diplomacy(state, state.minor_states[target_key], action)
        if neighbor is None and target_key in state.minor_states and action not in FSM_ACTIONS:
            return self._act_minor_diplomacy(state, state.minor_states[target_key], action)
        annex_terms = {
            "annex",
            "annex_country",
            "annexation",
        } & {
            str(term).strip().lower() for term in (peace_terms or [])
        }
        if (
            neighbor is not None
            and neighbor.get("is_synthetic")
            and action == "sue_peace"
            and annex_terms
        ):
            # 吞并式和约（annex）属于背景国 FSM 语义，保持原路由不变
            return self._act_background_diplomacy(
                state, str(neighbor["code"]), action, peace_terms
            )
        if neighbor is None:
            # Phase 2：语义码 / GeoJSON 码解析到背景国或次要国后，走背景国 FSM 结算
            resolved = resolve_background_target(
                state.era_id, target_key, state.countries, state.minor_states
            )
            at_war_with_target = bool(resolved) and resolved in state.active_wars
            if action in WARTIME_ACTIONS and not (action == "sue_peace" and annex_terms):
                # 对扩张国 / 背景国的 7 项战时指令与停战和谈：
                # 只有已宣战才可执行；此时构造邻居兼容视图并走主战时引擎，
                # 绝不再落入仅认 FSM_ACTIONS 的背景国分支（旧版直接 400）。
                if not at_war_with_target:
                    target_name = str(
                        (state.countries.get(str(resolved)) or {}).get("display_name")
                        or resolved
                        or target_key
                    )
                    label = WARTIME_ACTIONS[action]["label"]
                    raise EngineError(
                        f"当前未与 {target_name} 交战，无法执行「{label}」", 400
                    )
                neighbor = self._ensure_war_neighbor(state, str(resolved))
                if neighbor is None:  # pragma: no cover - 解析成功但无法构造时回落 FSM
                    return self._act_background_diplomacy(
                        state, target_key, action, peace_terms
                    )
            else:
                return self._act_background_diplomacy(state, target_key, action, peace_terms)
        diplomacy_defs = state.config.get("diplomacy_actions") or {}
        action_def = diplomacy_defs.get(action) or WARTIME_ACTIONS.get(action)
        if action_def is None:
            raise EngineError(f"不支持的外交动作：{action}", 400)
        cost = int(action_def.get("cost", 1))
        if state.diplomacy_points < cost:
            raise EngineError(
                f"外交点数不足：需要 {cost}，剩余 {state.diplomacy_points}", 400
            )

        code = str(neighbor["code"])
        # 先刷新当前可用性与 ML 接受度，校验硬门槛与拒绝条件（拒绝不扣外交点）
        state.map_states = self._build_map_states(state)
        avail = (state.diplomacy_availability.get(code) or {}).get(action) or {
            "allowed": True,
            "gate_reason": None,
            "acceptance_score": None,
            "will_accept": True,
            "breakdown": [],
        }
        existing_war = state.active_wars.get(code)
        outcome = self._war_outcome_for(state, neighbor, existing_war)
        if not avail.get("allowed", True):
            reason = avail.get("gate_reason") or "当前不满足外交前置条件"
            return self._diplomacy_payload(
                state,
                neighbor,
                success=False,
                svm_win_rate=float(outcome["attacker_win_rate"]),
                message=f"无法对 {neighbor['display_name']} 执行「{action_def.get('label', action)}」：{reason}（未扣除外交点）。",
                war_result=None,
                dispatches=[],
            )
        if action in TREATY_ACTIONS and not avail.get("will_accept", False):
            score = avail.get("acceptance_score", 0)
            return self._diplomacy_payload(
                state,
                neighbor,
                success=False,
                svm_win_rate=float(outcome["attacker_win_rate"]),
                message=(
                    f"{neighbor['display_name']} 拒绝了「{action_def.get('label', action)}」"
                    f"（ML 接受度 {score:+d} < 0，建议先遣使修好或降低开战风险，未扣除外交点）。"
                ),
                war_result=None,
                dispatches=[],
            )
        if action == "sue_peace":
            war = state.active_wars.get(code)
            war_id_sp = self._player_war_id_for(state, code)
            peace_evaluation: dict[str, Any] | None = None
            if war_id_sp is not None and action == "sue_peace":
                # [OWNER:B3] v3 §5.2：积分预算和谈（open_conference → evaluate_proposal）
                # 前置校验纯读不改 state；任何拒绝都不扣外交点。
                # 记录式战争一律走积分预算会议；未指定条款时默认白色和平，
                # 避免旧自动档位路径留下永不结束的"幽灵战争"记录。
                effective_terms = list(peace_terms) if peace_terms else ["white_peace"]
                player_code0 = str(state.config.get("player_country"))
                record = wars_module.get_war(state, war_id_sp)
                side_key = (
                    wars_module.player_war_side(record, player_code0) if record else None
                ) or "attackers"
                valid_pids = peace_module.valid_provinces_for_war(state, record, player_code0)
                bad_pids = [str(p) for p in (peace_provinces or []) if str(p) not in valid_pids]
                if bad_pids:
                    raise EngineError(f"非可谈判省份：{', '.join(bad_pids)}", 400)
                opts = {
                    o["id"]: o
                    for o in peace_module.peace_options_for_war(state, record, side_key)
                }
                requested_ids = [
                    peace_module._resolve_term(t) for t in effective_terms  # noqa: SLF001
                ]
                invalid = [t for t in effective_terms if peace_module._resolve_term(t) not in opts]  # noqa: SLF001
                if invalid:
                    raise EngineError(f"未知和约条款：{', '.join(invalid)}", 400)
                unavailable = [
                    opts[t]["label"] for t in requested_ids if not opts[t]["available"]
                ]
                if unavailable:
                    return self._diplomacy_payload(
                        state,
                        neighbor,
                        success=False,
                        svm_win_rate=float(outcome["attacker_win_rate"]),
                        message=f"和约条款暂不可选：{', '.join(unavailable)}（未扣除外交点）。",
                        war_result=None,
                        dispatches=[],
                    )
                peace_evaluation = peace_module.evaluate_proposal(
                    state, war_id_sp, peace_provinces, requested_ids
                )
                # §5.2：战分 ≤ -30% 时「割地求和」为保命条款，不受敌方接受度否决
                humiliate_escape = (
                    not peace_evaluation.get("will_accept")
                    and "humiliate_concede" in requested_ids
                    and wars_module.side_warscore(record, side_key) <= -30.0
                )
                if not peace_evaluation.get("will_accept") and not humiliate_escape:
                    reason = str(peace_evaluation.get("refusal_reason") or "enemy_refuses")
                    spent_v = float(peace_evaluation.get("spent", 0.0))
                    budget_v = float(peace_evaluation.get("budget", 0.0))
                    if reason == "over_budget":
                        refusal_message = (
                            f"{neighbor['display_name']} 拒绝该和约方案：所选条款/省份总代价 "
                            f"{spent_v:.0f} 超过和谈预算 {budget_v:.0f}（缺口 {spent_v - budget_v:+.0f}，未扣除外交点）。"
                        )
                    else:
                        refusal_message = (
                            f"{neighbor['display_name']} 拒绝停战和谈：敌方接受度 "
                            f"{float(peace_evaluation.get('enemy_acceptance', 0.0)):.0f}% < 50%"
                            "（可减少所求条款，或在战分 ≤ -30% 时割地求和，未扣除外交点）。"
                        )
                    return self._diplomacy_payload(
                        state,
                        neighbor,
                        success=False,
                        svm_win_rate=float(outcome["attacker_win_rate"]),
                        message=refusal_message,
                        war_result=None,
                        dispatches=[],
                    )
            elif peace_terms:
                opts = {o["id"]: o for o in self._war_peace_options(state, war)}
                invalid = [t for t in peace_terms if t not in opts]
                if invalid:
                    raise EngineError(f"未知和约条款：{', '.join(invalid)}", 400)
                unavailable = [opts[t]["label"] for t in peace_terms if not opts[t]["available"]]
                if unavailable:
                    return self._diplomacy_payload(
                        state,
                        neighbor,
                        success=False,
                        svm_win_rate=float(outcome["attacker_win_rate"]),
                        message=f"和约条款暂不可选：{', '.join(unavailable)}（未扣除外交点）。",
                        war_result=None,
                        dispatches=[],
                    )
                total_cost = sum(int(opts[t]["cost"]) for t in peace_terms)
                ws_now = float(war["warscore"])
                if "humiliate_concede" not in peace_terms and total_cost > max(0.0, ws_now + 0.5):
                    return self._diplomacy_payload(
                        state,
                        neighbor,
                        success=False,
                        svm_win_rate=float(outcome["attacker_win_rate"]),
                        message=f"{neighbor['display_name']} 拒绝该和约方案：所选条款总分 {total_cost} 超过当前战分 {ws_now:+.0f}%（未扣除外交点）。",
                        war_result=None,
                        dispatches=[],
                    )
            elif not avail.get("will_accept", False):
                return self._diplomacy_payload(
                    state,
                    neighbor,
                    success=False,
                    svm_win_rate=float(outcome["attacker_win_rate"]),
                    message=(
                        f"{neighbor['display_name']} 拒绝停战和谈：需交战满 2 回合或战争分数 ≥ +15%"
                        "（或在战分 ≤ -30% 时割地求和，未扣除外交点）。"
                    ),
                    war_result=None,
                    dispatches=[],
                )

        if action in {"join_war", "mediate"}:
            # [OWNER:B3] v3 §5.2：加入战争 / 调停（点数由 wars 模块内扣，拒绝不扣点）
            return self._act_war_intervention(
                state, neighbor, action, code=code, cost=cost, outcome=outcome
            )

        # 通过门槛与接受度校验，扣除点数并执行
        state.diplomacy_points -= cost
        dispatches: list[dict[str, Any]] = []
        war_result: dict[str, Any] | None = None
        call_results: list[dict[str, Any]] = []
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))

        if action == "declare_war":
            try:
                war = self._start_war(
                    state, neighbor, initiated_by="player", outcome=outcome, dispatches=dispatches
                )
            except wars_module.WarRejected as exc:
                # [OWNER:B3] v3 §5.2：规则拒绝 → 不扣外交点，友好提示返回
                state.diplomacy_points = max(0, int(state.diplomacy_points) + cost)
                reason = str(getattr(exc, "reason", "") or "")
                detail = str(getattr(exc, "detail", "") or "")
                gate_messages = {
                    "already_at_war": f"已与 {neighbor['display_name']} 处于交战状态",
                    "truce_active": (
                        f"与 {neighbor['display_name']} 的停战期尚未结束"
                        f"（至第 {self._truce_until_turn(state, code)} 回合）"
                    ),
                    "non_territorial": f"{neighbor['display_name']} 是非领土组织，无法宣战",
                    "no_provinces": f"{neighbor['display_name']} 无可争夺领土，无法宣战",
                }
                message = (
                    f"无法向 {neighbor['display_name']} 宣战："
                    + (gate_messages.get(reason) or detail or reason or "宣战被驳回")
                    + "（未扣除外交点）。"
                )
                state.world_dispatches = list(dispatches)
                state.map_states = self._build_map_states(state)
                return self._diplomacy_payload(
                    state,
                    neighbor,
                    success=False,
                    svm_win_rate=float(outcome["attacker_win_rate"]),
                    message=message,
                    war_result=None,
                    dispatches=[],
                )
            for key, delta in (action_def.get("state_effects") or {}).items():
                if key in METRIC_KEYS:
                    state.metrics[key] = round(
                        _clamp(float(state.metrics.get(key, 0.0)) + float(delta)), 2
                    )
            winner = player_code if outcome["attacker_win_rate"] >= 0.5 else code
            war_result = {
                "attacker": player_code,
                "defender": code,
                "attacker_win_rate": outcome["attacker_win_rate"],
                "defender_win_rate": outcome["defender_win_rate"],
                "winner": winner,
                "decisive": False,
                "method": outcome["method"],
            }
            state.action_log.append(
                f"{_year_label(state.year)}对 {neighbor['display_name']} 宣战，进入多回合三维战局（首轮战分 {war['warscore']:+.0f}%）。"
            )
            message = (
                f"已向 {neighbor['display_name']} 宣战！战局进入多回合三维推演"
                f"（{self._outcome_method_label(outcome)} 胜率 {outcome['attacker_win_rate'] * 100:.0f}%，当前战争分数 {war['warscore']:+.0f}%）。"
            )
        elif action in WARTIME_ACTIONS:
            war = state.active_wars[code]
            win_rate = float(outcome["attacker_win_rate"])
            war["svm_win_rate"] = round(win_rate, 4)
            war["svm_method_detail"] = str(
                outcome.get("method_detail") or outcome.get("method") or ""
            )
            war["svm_used"] = bool(outcome.get("svm_used", False))
            method_label = self._outcome_method_label(outcome)
            is_super = war.get("strategic_depth") == "superpower" or self._is_superpower_enemy(state, neighbor)
            if action == "war_offensive":
                war["stance"] = "offensive"
                war["tactic_ordered_this_turn"] = True
                if win_rate >= 0.52:
                    delta_fl = round(6.0 + (win_rate - 0.50) * 26.0, 1)
                    morale_d = -3.0
                    clash_note = f"先头部队打开突破口（前线 {delta_fl:+.1f}%）"
                elif win_rate >= 0.40:
                    delta_fl = round((win_rate - 0.46) * 22.0, 1)
                    morale_d = -6.0
                    clash_note = f"正面强攻陷入苦战（前线 {delta_fl:+.1f}%）"
                else:
                    # 实力悬殊还硬冲大国防线 → 立即遭猛烈迎头痛击！
                    delta_fl = round(-(0.50 - win_rate) * 30.0, 1)
                    morale_d = -10.0
                    clash_note = f"实力悬殊硬冲防线遭惨烈击退（前线 {delta_fl:+.1f}%，士气 -10%）"
                war["frontline"] = round(_clamp(float(war["frontline"]) + delta_fl, -100.0, 100.0), 1)
                war["player_morale"] = round(_clamp(float(war["player_morale"]) + morale_d, 10.0, 100.0), 1)
                war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) + 7.5, 0.0, 100.0), 1)
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 2.5), 2)
                state.metrics["society"] = round(_clamp(state.metrics["society"] - 2.0), 2)
                state.metrics["military"] = round(_clamp(state.metrics["military"] - (2.2 if win_rate < 0.40 else 1.2)), 2)
                self._recalc_warscore(war)
                self._sync_war_occupation(state, war)
                message = (
                    f"已下达本回合战术「正面强攻」（{method_label} 胜率 {win_rate * 100:.0f}%）：{clash_note}，"
                    f"综合战分 {war['warscore']:+.1f}%；回合推进时将与敌军正面决算。"
                )
            elif action == "war_flank":
                war["stance"] = "flank"
                war["tactic_ordered_this_turn"] = True
                e_supply = float(war.get("enemy_supply", 80.0))
                if win_rate >= 0.50 or (win_rate >= 0.38 and e_supply <= 52.0):
                    fl_gain = round(7.0 + max(0.0, (win_rate - 0.45) * 24.0), 1)
                    sup_cut = 10.0 if is_super else 15.0
                    war["frontline"] = round(_clamp(float(war["frontline"]) + fl_gain, -100.0, 100.0), 1)
                    war["enemy_supply"] = round(_clamp(e_supply - sup_cut, 8.0, 100.0), 1)
                    war["player_morale"] = round(_clamp(float(war["player_morale"]) + 4.0, 10.0, 100.0), 1)
                    state.metrics["military"] = round(_clamp(state.metrics["military"] - 1.2), 2)
                    self._recalc_warscore(war)
                    self._sync_war_occupation(state, war)
                    message = (
                        f"已下达本回合战术「侧翼穿插」：迂回奇袭切断部分补给（敌补给降至 {war['enemy_supply']:.0f}%），"
                        f"前线 {fl_gain:+.0f}%（综合战分 {war['warscore']:+.1f}%）。"
                    )
                else:
                    fl_loss = round(-8.0 - max(0.0, (0.45 - win_rate) * 20.0), 1)
                    war["frontline"] = round(_clamp(float(war["frontline"]) + fl_loss, -100.0, 100.0), 1)
                    war["player_morale"] = round(_clamp(float(war["player_morale"]) - 10.0, 10.0, 100.0), 1)
                    war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) + 6.0, 0.0, 100.0), 1)
                    state.metrics["military"] = round(_clamp(state.metrics["military"] - 2.2), 2)
                    self._recalc_warscore(war)
                    self._sync_war_occupation(state, war)
                    message = (
                        f"「侧翼穿插」遭 {neighbor['display_name']} 纵深重兵反包围（{method_label} 胜率仅 {win_rate * 100:.0f}%）："
                        f"前线后退 {fl_loss:.0f}%，士气骤降至 {war['player_morale']:.0f}%。"
                    )
            elif action == "war_defensive":
                war["stance"] = "defensive"
                war["tactic_ordered_this_turn"] = True
                war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) - 10.0, 0.0, 100.0), 1)
                war["player_morale"] = round(_clamp(float(war["player_morale"]) + 10.0, 10.0, 100.0), 1)
                war["enemy_supply"] = round(_clamp(float(war["enemy_supply"]) - 4.0, 8.0, 100.0), 1)
                # 固守仅止跌稳线，不会把前线推进到敌国本土
                if float(war["frontline"]) < 10.0:
                    war["frontline"] = round(min(10.0, float(war["frontline"]) + 2.0), 1)
                state.metrics["society"] = round(_clamp(state.metrics["society"] + 1.8), 2)
                state.metrics["military"] = round(_clamp(state.metrics["military"] + 1.2), 2)
                self._recalc_warscore(war)
                message = (
                    f"已下达本回合战术「纵深固守」：构筑防线并克制敌军反攻突击，士气回升至 {war['player_morale']:.0f}%，"
                    f"厌战度降至 {war['war_exhaustion']:.0f}%（综合战分 {war['warscore']:+.1f}%）。"
                )
            elif action == "war_blockade":
                war["stance"] = "blockade"
                war["tactic_ordered_this_turn"] = True
                # 大陆型超级大国（中国/俄国/美国等）拥有庞大内陆纵深，单靠弱国封锁效果显著衰减
                sup_cut = round(6.0 + win_rate * (8.0 if is_super else 16.0), 1)
                cinc_mult = 0.985 if is_super else 0.95
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * cinc_mult), 4)
                war["enemy_supply"] = round(_clamp(float(war["enemy_supply"]) - sup_cut, 10.0, 100.0), 1)
                fl_gain = 3.0 if win_rate >= 0.50 else 0.0
                war["frontline"] = round(_clamp(float(war["frontline"]) + fl_gain, -100.0, 100.0), 1)
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 1.5), 2)
                outcome = self._war_outcome_for(state, neighbor, war)
                war["svm_win_rate"] = round(float(outcome["attacker_win_rate"]), 4)
                self._recalc_warscore(war)
                self._sync_war_occupation(state, war)
                message = (
                    f"已下达本回合战术「破交封锁」：敌军补给降至 {war['enemy_supply']:.0f}%（-{sup_cut:.0f}%）"
                    + ("；敌国纵深庞大，单国封锁收效有限" if is_super else "")
                    + f"，综合战分 {war['warscore']:+.1f}%。"
                )
            elif action == "war_guerrilla":
                war["guerrilla_active"] = True
                sup_cut = 8.0 if is_super else 14.0
                war["enemy_supply"] = round(_clamp(float(war["enemy_supply"]) - sup_cut, 10.0, 100.0), 1)
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * (0.98 if is_super else 0.96)), 4)
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 1.5), 2)
                outcome = self._war_outcome_for(state, neighbor, war)
                war["svm_win_rate"] = round(float(outcome["attacker_win_rate"]), 4)
                self._recalc_warscore(war)
                self._sync_war_occupation(state, war)
                message = (
                    f"激活 {neighbor['display_name']} 敌后游击网：敌军补给降至 {war['enemy_supply']:.0f}%，"
                    f"今后每回合持续消耗敌军补给（综合战分 {war['warscore']:+.1f}%）。"
                )
                self._emit_dispatch(
                    state,
                    dispatches,
                    actor_code=player_code,
                    actor_name=player_name,
                    kind="war",
                    title=f"{player_name}策动{neighbor['display_name']}敌后游击战",
                    detail=message,
                    model_driver="Logistic",
                )
            elif action == "war_call_ally":
                # 0 外交点：按当前战局胜率消耗盟国好感度，低胜算可能拒战并撕毁同盟
                requested = [str(a) for a in ally_ids] if ally_ids is not None else None
                already_called = {str(c) for c in (war.get("allies_called") or [])}
                candidates: list[dict[str, Any]] = []
                seen_codes: set[str] = set()
                for n in state.neighbors:
                    n_code = str(n["code"])
                    if n_code == code or n_code in seen_codes or n_code in already_called:
                        continue
                    if str(n.get("status")) != "allied":
                        continue
                    if requested is not None and n_code not in requested:
                        continue
                    seen_codes.add(n_code)
                    candidates.append(n)
                if requested is not None:
                    order = {aid: idx for idx, aid in enumerate(requested)}
                    candidates.sort(key=lambda n: order.get(str(n["code"]), len(order)))
                if not candidates:
                    raise EngineError("当前无未参战的同盟国可号召", 400)

                accepted_names: list[str] = []
                refused_names: list[str] = []
                for ally in candidates:
                    p_win = float(war.get("svm_win_rate", outcome["attacker_win_rate"]))
                    ally_code = str(ally["code"])
                    ally_entry = state.countries.get(ally_code) or {}
                    ally_at_war = (
                        ally_code in state.active_wars
                        or str(ally.get("status")) == "war"
                    )
                    ally_exhaustion = float(
                        (state.active_wars.get(ally_code) or {}).get(
                            "war_exhaustion", ally_entry.get("war_exhaustion", 0.0)
                        )
                    )
                    cta = evaluate_call_to_arms(
                        p_win=p_win,
                        relation=float(ally["relation"]),
                        ally_exhaustion=ally_exhaustion,
                        ally_at_war=ally_at_war,
                        target_same_bloc=False,
                        player_reputation=state.reputation,
                        same_culture=False,
                        seed_key=(
                            f"{state.era_id}:{state.current_turn}:{code}:{ally_code}"
                        ),
                    )
                    if cta["accepted"]:
                        war.setdefault("allies_called", []).append(ally_code)
                        rel_delta = round(
                            call_to_arms_relation_cost(p_win, float(ally["relation"])), 4
                        )
                        ally["relation"] = round(
                            _clamp(
                                float(ally["relation"]) + rel_delta, -100.0, 100.0
                            ),
                            2,
                        )
                        adjust_relation(state.relations, player_code, ally_code, rel_delta)
                        war["player_morale"] = round(
                            _clamp(float(war["player_morale"]) + 12.0, 10.0, 100.0), 1
                        )
                        war["frontline"] = round(
                            _clamp(float(war["frontline"]) + 8.0, -100.0, 100.0), 1
                        )
                        accepted_names.append(str(ally["display_name"]))
                        call_results.append(
                            {
                                "ally": ally_code,
                                "accepted": True,
                                "relation_delta": round(rel_delta, 4),
                                "accept_prob": float(cta["effective_p_win"]),
                                "p_min": float(cta["p_min"]),
                                "reason": "履约参战",
                                "alliance_broken": False,
                                "refuser_stability_delta": 0.0,
                                "refuser_reputation_delta": 0.0,
                            }
                        )
                        self._emit_dispatch(
                            state,
                            dispatches,
                            actor_code=ally_code,
                            actor_name=str(ally["display_name"]),
                            kind="alliance",
                            title=f"盟友{ally['display_name']}出兵驰援{player_name}！",
                            detail=(
                                f"{ally['display_name']}响应号召参战（胜算 {float(cta['effective_p_win']) * 100:.0f}% ≥ "
                                f"门限 {float(cta['p_min']) * 100:.0f}%），好感度消耗 {abs(rel_delta):.1f}。"
                            ),
                            model_driver="Call to Arms",
                        )
                    else:
                        pen = cta["refusal_penalties"] or {}
                        # 拒战：同盟撕毁 + 双向好感 -25
                        ally["status"] = "active"
                        state.treaties = [
                            treaty
                            for treaty in state.treaties
                            if not (
                                str(treaty.get("action") or treaty.get("type") or "")
                                == "alliance"
                                and ally_code in {str(v) for v in treaty.values()}
                            )
                        ]
                        rel_delta = float(pen["relation_delta"])
                        ally["relation"] = round(
                            _clamp(
                                float(ally["relation"]) + rel_delta, -100.0, 100.0
                            ),
                            2,
                        )
                        adjust_relation(state.relations, player_code, ally_code, rel_delta)
                        if ally_entry is not None:
                            ally_entry["status"] = "active"
                            ally_entry["stability"] = round(
                                _clamp(
                                    float(ally_entry.get("stability", 0.0))
                                    + float(pen["refuser_stability_delta"]),
                                    -3.0,
                                    3.0,
                                ),
                                4,
                            )
                            ally_entry["reputation"] = round(
                                _clamp(
                                    float(ally_entry.get("reputation", 50.0))
                                    + float(pen["refuser_reputation_delta"]),
                                    0.0,
                                    100.0,
                                ),
                                4,
                            )
                        state.reputation = round(
                            _clamp(
                                state.reputation + float(pen["caller_reputation_delta"]),
                                0.0,
                                100.0,
                            ),
                            4,
                        )
                        refused_names.append(str(ally["display_name"]))
                        call_results.append(
                            {
                                "ally": ally_code,
                                "accepted": False,
                                "relation_delta": float(pen["relation_delta"]),
                                "accept_prob": float(cta["effective_p_win"]),
                                "p_min": float(cta["p_min"]),
                                "reason": "胜算不足拒绝参战并撕毁同盟",
                                "alliance_broken": True,
                                "refuser_stability_delta": float(
                                    pen["refuser_stability_delta"]
                                ),
                                "refuser_reputation_delta": float(
                                    pen["refuser_reputation_delta"]
                                ),
                            }
                        )
                        self._emit_dispatch(
                            state,
                            dispatches,
                            actor_code=ally_code,
                            actor_name=str(ally["display_name"]),
                            kind="ultimatum",
                            title=f"{ally['display_name']}拒战并撕毁与{player_name}的同盟",
                            detail=(
                                f"{ally['display_name']}认为当前胜算不足（p≈{float(cta['effective_p_win']) * 100:.0f}% < "
                                f"门限 {float(cta['p_min']) * 100:.0f}%），拒绝履行同盟义务："
                                "双方好感 -25、同盟瓦解。"
                            ),
                            model_driver="Call to Arms",
                        )

                if call_results:
                    outcome = self._war_outcome_for(state, neighbor, war)
                    war["svm_win_rate"] = round(float(outcome["attacker_win_rate"]), 4)
                    war["svm_method_detail"] = str(
                        outcome.get("method_detail") or outcome.get("method") or ""
                    )
                    war["svm_used"] = bool(outcome.get("svm_used", False))
                    self._recalc_warscore(war)
                    self._sync_war_occupation(state, war)
                parts: list[str] = []
                if accepted_names:
                    parts.append(f"盟友【{'、'.join(accepted_names)}】响应号召出兵协同作战")
                if refused_names:
                    parts.append(
                        f"【{'、'.join(refused_names)}】胜算不足拒战并撕毁同盟（双向好感 -25）"
                    )
                message = (
                    "；".join(parts)
                    + f"。联军 {self._outcome_method_label(war)} 胜率 {war['svm_win_rate'] * 100:.0f}%"
                    + f"（综合战分 {war['warscore']:+.1f}%，本次号召未消耗外交点）。"
                )
            elif action == "war_mobilize":
                war["mobilized"] = True
                state.metrics["military"] = round(_clamp(state.metrics["military"] + 9.0), 2)
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 5.5), 2)
                state.metrics["society"] = round(_clamp(state.metrics["society"] - 4.5), 2)
                war["player_morale"] = round(_clamp(float(war["player_morale"]) + 10.0, 10.0, 100.0), 1)
                war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) + 9.0, 0.0, 100.0), 1)
                outcome = self._war_outcome_for(state, neighbor, war)
                war["svm_win_rate"] = round(float(outcome["attacker_win_rate"]), 4)
                self._recalc_warscore(war)
                self._sync_war_occupation(state, war)
                message = (
                    f"全国进入「战时总动员」：军力 +9、士气 +10%、联军胜率升至 {war['svm_win_rate'] * 100:.0f}%，"
                    "代价为经济 -5.5、社会 -4.5、厌战 +9%（注意防范 GMM 黑天鹅异常预警）。"
                )
            else:  # sue_peace（v3 §5.2：三段式积分预算会议履约；无记录战局沿用旧自动档位）
                war_id_sp2 = self._player_war_id_for(state, code)
                if war_id_sp2 is not None and peace_evaluation is not None:
                    # 履约（apply_proposal 内部会再校验预算；拒绝则不改 state）
                    apply_result = peace_module.apply_proposal(
                        state, war_id_sp2, peace_evaluation, dispatches=dispatches
                    )
                    if not apply_result.get("success"):
                        state.diplomacy_points = max(0, int(state.diplomacy_points) + cost)
                        reason = str(apply_result.get("refusal_reason") or "enemy_refuses")
                        spent_v = float(apply_result.get("spent", 0.0))
                        budget_v = float(apply_result.get("budget", 0.0))
                        if reason == "over_budget":
                            message = (
                                f"{neighbor['display_name']} 拒绝该和约方案：总代价 {spent_v:.0f} "
                                f"超过和谈预算 {budget_v:.0f}（缺口 {spent_v - budget_v:+.0f}，未扣除外交点）。"
                            )
                        else:
                            message = (
                                f"{neighbor['display_name']} 拒绝了和约（{reason}，未扣除外交点）。"
                            )
                        state.world_dispatches = list(dispatches)
                        state.map_states = self._build_map_states(state)
                        return self._diplomacy_payload(
                            state,
                            neighbor,
                            success=False,
                            svm_win_rate=float(outcome["attacker_win_rate"]),
                            message=message,
                            war_result=None,
                            dispatches=dispatches,
                        )
                    wars_module.sync_player_active_wars(state)
                    applied = apply_result.get("applied") or {}
                    notes = "；".join(str(n) for n in applied.get("notes") or [])
                    message = (
                        f"与 {neighbor['display_name']} 签署和约（战分预算 "
                        f"{float(apply_result.get('spent', 0.0)):.0f}/"
                        f"{float(apply_result.get('budget', 0.0)):.0f}）"
                        + (f"：{notes}" if notes else "：白色和平。")
                    )
                    # 停战视图同步（polities 停战已由 wars.end_war 写入）
                    neighbor["status"] = "truce"
                    neighbor["diplomacy_status"] = "停战"
                    neighbor["truce_until_turn"] = int(
                        apply_result.get("truce_until_turn") or 0
                    )
                    neighbor["relation"] = round(
                        get_relation(
                            state.relations,
                            player_code,
                            code,
                            default=float(neighbor.get("relation", 0.0)),
                        ),
                        2,
                    )
                else:
                    message = self._execute_peace_treaty(
                        state, neighbor, war, peace_terms=peace_terms, dispatches=dispatches
                    )
            if action != "sue_peace":
                # [OWNER:B3] v3 §5：把兼容投影上的战术/动员/盟友改动镜像回战争记录，
                # 供 step_wars 下一回合推演使用
                self._mirror_compat_to_record(state, war)
            state.action_log.append(f"{_year_label(state.year)}{message}")
        else:
            # 和平外交动作
            relation = _clamp(
                float(neighbor["relation"]) + float(action_def.get("relation_delta", 0.0)),
                -100.0,
                100.0,
            )
            neighbor["relation"] = round(relation, 2)
            cur_status = str(neighbor.get("status", "active"))
            if action == "alliance" or cur_status == "allied":
                neighbor["status"] = "allied"
            elif action == "improve_relations":
                # 遣使修好不降级既有商约/停战状态
                if cur_status not in {"allied", "trade", "truce"}:
                    neighbor["status"] = "active"
            elif action == "trade_pact":
                neighbor["status"] = "trade"
            elif action == "non_aggression_pact":
                if cur_status not in {"allied", "trade"}:
                    neighbor["status"] = "truce"
                neighbor["truce_until_turn"] = max(
                    int(neighbor.get("truce_until_turn", 0)), state.current_turn + 3
                )
            else:
                neighbor["status"] = ACTION_STATUS.get(action, cur_status)

            # E4：正典条约登记（同盟 / 商约 / 互不侵犯），事件引擎据此判定外交状态
            if action in TREATY_ACTIONS:
                self._register_player_treaty(
                    state,
                    code,
                    TREATY_KIND[action],
                    f"{player_name}—{neighbor['display_name']}{action_def.get('label', action)}",
                    drop={"war", "truce"} if action == "alliance" else None,
                )
            elif action in {"break_alliance", "refuse_call_to_arms"}:
                # 撕毁同盟 / 拒绝参战：移除对应条约，事件引擎随之回到 hostile / neutral
                kept: list[Any] = []
                for treaty in state.treaties:
                    if not isinstance(treaty, dict):
                        kept.append(treaty)
                        continue
                    kind = str(treaty.get("type") or treaty.get("action") or "").lower()
                    parties = {str(item).upper() for item in (treaty.get("parties") or [])}
                    if kind == "alliance" and {player_code, code}.issubset(parties):
                        continue
                    kept.append(treaty)
                state.treaties[:] = kept

            if action == "alliance":
                self._emit_dispatch(
                    state,
                    dispatches,
                    actor_code=code,
                    actor_name=str(neighbor["display_name"]),
                    kind="alliance",
                    title=f"{player_name}与{neighbor['display_name']}正式缔结同盟",
                    detail="双方通过 KMeans 流派与 Logistic 风险审查，同盟条约生效。",
                    model_driver="KMeans",
                )
            state.action_log.append(
                f"{_year_label(state.year)}对 {neighbor['display_name']} 执行「{action_def.get('label', action)}」。"
            )
            message = (
                f"已对 {neighbor['display_name']} 执行「{action_def.get('label', action)}」，"
                f"关系变为 {relation_status(neighbor['relation'])}（{neighbor['relation']:.0f}）。"
            )
        # E4：高烈度外交行动写入 4 回合外交记忆（宣战 / 停战 / 结盟 / 商约 / 威慑 ...）
        self._record_diplomacy_memory(state, action, code, extra={"source": "major"})
        state.world_dispatches = list(dispatches)
        state.map_states = self._build_map_states(state)
        return self._diplomacy_payload(
            state,
            neighbor,
            success=True,
            svm_win_rate=float(outcome["attacker_win_rate"]),
            message=message,
            war_result=war_result,
            dispatches=dispatches,
            call_results=call_results,
        )

    def _diplomacy_payload(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        *,
        success: bool,
        svm_win_rate: float,
        message: str,
        war_result: dict[str, Any] | None,
        dispatches: list[dict[str, Any]],
        call_results: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self._sync_countries_state(state)
        return {
            "success": success,
            "remaining_points": state.diplomacy_points,
            "updated_relation": round(float(neighbor["relation"]), 2),
            "updated_war_risk": float(neighbor["war_risk"]),
            "svm_win_rate": round(float(svm_win_rate), 4),
            "message": message,
            "diplomacy_status": str(neighbor["diplomacy_status"]),
            "war_result": war_result,
            "neighbors": self._neighbors_payload(state),
            "map_states": state.map_states,
            "state_metrics": dict(state.metrics),
            "victory_status": state.victory_status,
            "is_game_over": state.game_over,
            "end_report": state.end_report,
            "difficulty": state.difficulty,
            "diplomacy_availability": state.diplomacy_availability,
            "active_wars": self._active_wars_payload(state),
            "world_dispatches": list(dispatches),
            "territory_overrides": copy.deepcopy(state.territory_overrides),
            "minor_states": self._minor_states_payload(state),
            "crisis_countdown": self._crisis_countdown_payload(state),
            "regime_state": copy.deepcopy(state.regime_state),
            **self._v2_payload(state, call_results=call_results),
        }

    def _apply_peace_province_effects(
        self,
        state: GameState,
        war: dict[str, Any],
        winner_code: str | None,
        *,
        cede_count: int = 2,
    ) -> list[str]:
        """和约生效后的省级联动：割地划归 / 归还战争占领省，并重算国家聚合。

        - `winner_code` 非空：把失败方 1–2 个边境省的 `owner_id` 与 `controller_id`
          永久划归胜方（真实割地，动态国界变更）；
        - `winner_code` 为空（白色和平 / 停战未割地）：仅归还 `controller_id = owner_id`；
        - 未被割让的省份一律归还本战争标记占领的控制权，最后重算国家级聚合。
        """
        if not state.provinces:
            return []
        enemy_code = str(war["enemy_code"])
        player_code = str(state.config.get("player_country"))
        ceded: list[str] = []
        if winner_code is not None and str(winner_code) != player_code:
            ceded = self._cede_border_provinces(state, player_code, str(winner_code), count=cede_count)
        elif winner_code is not None:
            ceded = self._cede_border_provinces(state, enemy_code, player_code, count=cede_count)
        self._restore_war_province_control(state, war)
        self._sync_province_aggregates(state)
        return ceded

    def _execute_peace_treaty(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        war: dict[str, Any],
        *,
        peace_terms: list[str] | None,
        dispatches: list[dict[str, Any]],
    ) -> str:
        code = str(neighbor["code"])
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))
        ws = float(war["warscore"])

        self._clear_war_occupation(state, war)
        state.active_wars.pop(code, None)
        if neighbor.get("is_synthetic"):
            # 扩张国 / 背景国战局结束：同步回 `state.countries` 与停战条约
            self._sync_synthetic_neighbor_after_war(
                state, code, neighbor, annexed=False
            )
        neighbor["status"] = "truce"
        truce_turns = 4

        # 若前端传入自由勾选和约条款，则按条款组合逐项履约
        if peace_terms:
            terms = list(dict.fromkeys(peace_terms))
            notes: list[str] = []
            if "humiliate_concede" in terms:
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 8.0), 2)
                state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 6.0), 2)
                neighbor["relation"] = -35.0
                ceded = self._pick_peace_territory(state, war, winner_code=code)
                if ceded:
                    t_name = self._territory_display_name(state, ceded)
                    state.territory_overrides[ceded] = {
                        "owner": code,
                        "owner_name": str(neighbor["display_name"]),
                        "status": "annexed",
                        "year": state.year,
                        "territory_name": t_name,
                    }
                    if ceded in state.minor_states:
                        state.minor_states[ceded]["stance"] = "annexed"
                        state.minor_states[ceded]["sphere_owner"] = code
                        state.minor_states[ceded]["sphere_owner_name"] = str(neighbor["display_name"])
                # 屈辱割地：我方 1–2 个边境省永久划归敌国，其余战争占领省归还
                self._apply_peace_province_effects(state, war, winner_code=code)
                neighbor["truce_until_turn"] = state.current_turn + truce_turns
                msg = f"与 {neighbor['display_name']} 签订屈辱和约（经济 -8、外交 -6），止战保命。"
                self._emit_dispatch(
                    state, dispatches, actor_code=code, actor_name=str(neighbor["display_name"]),
                    kind="peace", title=f"{player_name}被迫向{neighbor['display_name']}割地求和",
                    detail=msg, model_driver="RBF SVM",
                )
                return msg

            if "war_reparations" in terms:
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] + 8.0), 2)
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * 0.94), 4)
                notes.append("战争赔款（经济 +8）")
            if "force_disarmament" in terms:
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * 0.86), 4)
                state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 6.0), 2)
                truce_turns = 6
                notes.append("强迫裁军（敌力 -14%，停战 6 回合）")
            if "cede_territory" in terms:
                ceded = self._pick_peace_territory(state, war, winner_code=player_code)
                if ceded:
                    t_name = self._territory_display_name(state, ceded)
                    state.territory_overrides[ceded] = {
                        "owner": player_code,
                        "owner_name": player_name,
                        "status": "annexed",
                        "year": state.year,
                        "territory_name": t_name,
                    }
                    if ceded in state.minor_states:
                        state.minor_states[ceded]["stance"] = "annexed"
                        state.minor_states[ceded]["sphere_owner"] = player_code
                        state.minor_states[ceded]["sphere_owner_name"] = player_name
                    state.metrics["economy"] = round(_clamp(state.metrics["economy"] + 6.0), 2)
                    state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 5.0), 2)
                    notes.append(f"割让【{t_name}】")
                else:
                    state.metrics["economy"] = round(_clamp(state.metrics["economy"] + 10.0), 2)
                    state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 6.0), 2)
                    notes.append("战略赔偿（经济 +10）")
            if "liberate_minor" in terms:
                enemy_minors = [
                    m for m in state.minor_states.values()
                    if m.get("sphere_owner") == code and m.get("stance") in {"vassal", "annexed"}
                ]
                if enemy_minors:
                    lib = enemy_minors[0]
                    lib["stance"] = "independent"
                    lib["sphere_owner"] = None
                    lib["sphere_owner_name"] = None
                    lib["aggressor_code"] = None
                    lib["aggressor_name"] = None
                    lib["inclination"] = round(_clamp(float(lib["inclination"]) + 40.0, -100.0, 100.0), 1)
                    lib["resistance_will"] = round(_clamp(float(lib["resistance_will"]) + 15.0, 20.0, 100.0), 1)
                    lib["cooldown_until_turn"] = state.current_turn + 5
                    state.territory_overrides.pop(str(lib["code"]), None)
                    state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 9.0), 2)
                    state.metrics["society"] = round(_clamp(state.metrics["society"] + 4.0), 2)
                    notes.append(f"解放【{lib['display_name']}】重获独立")
            # 割地条款：敌国 1–2 个边境省永久划归我国；未割地时归还战争占领省
            self._apply_peace_province_effects(
                state, war, winner_code=player_code if "cede_territory" in terms else None
            )
            if not notes or terms == ["white_peace"]:
                state.metrics["society"] = round(_clamp(state.metrics["society"] + 2.0), 2)
                notes.append("白色和平（社会 +2）")
            else:
                state.flags.append(f"war_victory_{code}")

            neighbor["relation"] = -22.0
            neighbor["truce_until_turn"] = state.current_turn + truce_turns
            msg = f"与 {neighbor['display_name']} 签署和约：{'、'.join(notes)}，进入 {truce_turns} 回合停战期。"
            self._emit_dispatch(
                state, dispatches, actor_code=player_code, actor_name=player_name,
                kind="peace", title=f"{player_name}与{neighbor['display_name']}签署和平条约",
                detail=msg, model_driver="RBF SVM",
            )
            return msg

        # 兼容无条款调用（自动按战分档位签约）
        neighbor["truce_until_turn"] = state.current_turn + truce_turns
        if ws >= 55.0:
            ceded = self._pick_peace_territory(state, war, winner_code=player_code)
            state.metrics["economy"] = round(_clamp(state.metrics["economy"] + 10.0), 2)
            state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] + 8.0), 2)
            state.metrics["society"] = round(_clamp(state.metrics["society"] + 4.0), 2)
            neighbor["relation"] = -25.0
            state.flags.append(f"war_victory_{code}")
            ceded_txt = ""
            if ceded:
                t_name = self._territory_display_name(state, ceded)
                state.territory_overrides[ceded] = {
                    "owner": player_code,
                    "owner_name": player_name,
                    "status": "annexed",
                    "year": state.year,
                    "territory_name": t_name,
                }
                if ceded in state.minor_states:
                    state.minor_states[ceded]["stance"] = "annexed"
                    state.minor_states[ceded]["sphere_owner"] = player_code
                    state.minor_states[ceded]["sphere_owner_name"] = player_name
                ceded_txt = f"割让【{t_name}】并"
            # 大胜割地：敌国 1–2 个边境省永久划归我国
            self._apply_peace_province_effects(state, war, winner_code=player_code)
            msg = (
                f"与 {neighbor['display_name']} 签订大胜和约！敌方{ceded_txt}支付战争赔款"
                "（经济 +10，外交 +8，社会 +4），进入停战期。"
            )
            self._emit_dispatch(
                state, dispatches, actor_code=player_code, actor_name=player_name,
                kind="peace", title=f"{player_name}大胜{neighbor['display_name']}并签订割地和约",
                detail=msg, model_driver="RBF SVM",
            )
            return msg
        if ws <= -45.0:
            state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 8.0), 2)
            state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 6.0), 2)
            neighbor["relation"] = -35.0
            ceded = self._pick_peace_territory(state, war, winner_code=code)
            if ceded:
                t_name = self._territory_display_name(state, ceded)
                state.territory_overrides[ceded] = {
                    "owner": code,
                    "owner_name": str(neighbor["display_name"]),
                    "status": "annexed",
                    "year": state.year,
                    "territory_name": t_name,
                }
            # 赔款求和：有割让领土时我方 1–2 个边境省永久划归敌国；否则仅还原占领
            self._apply_peace_province_effects(
                state, war, winner_code=code if ceded else None
            )
            msg = f"与 {neighbor['display_name']} 签订屈辱和约（赔款求和，经济 -8，外交 -6），暂时止战以图存续。"
            self._emit_dispatch(
                state, dispatches, actor_code=code, actor_name=str(neighbor["display_name"]),
                kind="peace", title=f"{player_name}被迫向{neighbor['display_name']}割地求和",
                detail=msg, model_driver="RBF SVM",
            )
            return msg
        neighbor["relation"] = -20.0
        state.metrics["society"] = round(_clamp(state.metrics["society"] + 2.0), 2)
        # 白色和平：未割地，归还全部战争占领省控制权（controller_id = owner_id）
        self._apply_peace_province_effects(state, war, winner_code=None)
        msg = f"与 {neighbor['display_name']} 达成白色和平停战协定，双方恢复停火（社会 +2）。"
        self._emit_dispatch(
            state, dispatches, actor_code=code, actor_name=str(neighbor["display_name"]),
            kind="peace", title=f"{player_name}与{neighbor['display_name']}达成白色和平",
            detail=msg, model_driver="RBF SVM",
        )
        return msg

    def _pick_peace_territory(
        self, state: GameState, war: dict[str, Any], *, winner_code: str
    ) -> str | None:
        for code in war.get("contested_territories") or []:
            ov = state.territory_overrides.get(code)
            if ov is None or ov.get("owner") != winner_code:
                return str(code)
        expand = (state.config.get("expandable_territories") or {}).get(war["enemy_code"]) or []
        for code in expand:
            ov = state.territory_overrides.get(str(code))
            if ov is None or ov.get("owner") != winner_code:
                return str(code)
        return None

    def _sync_war_occupation(self, state: GameState, war: dict[str, Any]) -> None:
        player_code = str(state.config.get("player_country"))
        enemy_code = str(war["enemy_code"])
        ws = float(war.get("warscore", 0.0))
        fl = float(war.get("frontline", ws))
        e_sup = float(war.get("enemy_supply", 80.0))
        turns = int(war.get("turns_at_war", 0))
        win_rate = float(war.get("svm_win_rate", 0.5))
        is_super = war.get("strategic_depth") == "superpower"
        allies = list(war.get("allies_called") or [])
        contested = list(war.get("contested_territories") or [])

        # 三级渐进占领：边境争议区 -> 全部前线战区 -> 敌国本土（超级大国具备极高战略纵深门槛）
        # v3：占领**只增不减**。旧实现每回合按当前战分重判，战分回落就把已占领领土
        # pop 掉（地图上「占了又丢」）。释放只发生在战争结束时（`_clear_war_occupation`）。
        if ws >= 25.0 and fl >= 20.0:
            if contested:
                state.occupied_territories[contested[0]] = player_code
            if ws >= 50.0 and fl >= 40.0 and e_sup <= 55.0:
                for c in contested:
                    state.occupied_territories[c] = player_code

            can_occupy_homeland = (
                (ws >= 90.0 and fl >= 80.0 and e_sup <= 25.0 and turns >= 4 and (bool(allies) or win_rate >= 0.55))
                if is_super
                else (ws >= 80.0 and fl >= 70.0 and e_sup <= 35.0 and turns >= 3)
            )
            if can_occupy_homeland:
                state.occupied_territories[enemy_code] = player_code
        elif ws <= -25.0 and fl <= -20.0:
            for c in contested:
                state.occupied_territories[c] = enemy_code
            # 我方严重失利时，敌军反攻占领我国本土！
            if ws <= -55.0 and fl <= -45.0:
                state.occupied_territories[player_code] = enemy_code
        # 中间区间不改变已有占领。

        # Phase 2：战时省级联动 —— 前线态势同步到真实省份控制权并重算国家聚合。
        # v3 §5.1：记录式战争的省级占领由 `wars._apply_occupation` 独家负责
        # （按 `war["provinces_occupied"]` 记账、战争结束由 `_release_occupation` 归还）。
        # 这里若再写一遍 `controller_id` + `war_occupation_enemy`，`wars` 模块既看不到
        # 也释放不掉，实测 era3 和约后 4 个法国省份仍挂在 DEU 控制下（地图永久占领、
        # `province_overrides` 持续下发占领态）。遗留战局才走本路径。
        if not self._war_record_backed(state, enemy_code):
            self._apply_war_province_occupation(state, war)

    # -------------------------------------------------- 战时省级占领联动（Phase 2）
    @staticmethod
    def _sync_province_aggregates(state: GameState) -> None:
        """省份状态变更后重算全部国家的人力 / 财政 / 科技派生量。"""
        if state.provinces and isinstance(state.countries, dict):
            sync_country_province_aggregates(state.countries, state.provinces)

    @staticmethod
    def _pick_frontline_province(
        state: GameState, owner_code: str, opposing_code: str
    ) -> tuple[str, dict[str, Any]] | None:
        """挑选一个尚未沦陷的边境省：优先与交战对方领土相邻的省份（无邻接数据时回退首省）。"""
        provinces = state.provinces or {}
        opposing_owned = {
            str(pid)
            for pid, p in provinces.items()
            if isinstance(p, dict) and str(p.get("owner_id") or "") == opposing_code
        }
        candidates: list[tuple[str, dict[str, Any], bool]] = []
        for pid, p in provinces.items():
            if not isinstance(p, dict):
                continue
            if str(p.get("owner_id") or "") != owner_code:
                continue
            controller_id = str(p.get("controller_id") or p.get("owner_id") or "")
            if controller_id != owner_code:
                continue  # 已被占领的省不再重复标记
            adjacency = [str(n) for n in (p.get("adjacency") or [])]
            is_border = any(n in opposing_owned for n in adjacency)
            candidates.append((str(pid), p, is_border))
        if not candidates:
            return None
        border = next(((pid, p) for pid, p, flag in candidates if flag), None)
        return border or (candidates[0][0], candidates[0][1])

    def _restore_war_province_control(self, state: GameState, war: dict[str, Any]) -> bool:
        """停战 / 优势丧失时，归还本战争标记占领的省份控制权（`controller_id = owner_id`）。"""
        provinces = state.provinces or {}
        enemy_code = str(war.get("enemy_code") or "")
        player_code = str(state.config.get("player_country", ""))
        changed = False
        for province in provinces.values():
            if not isinstance(province, dict):
                continue
            if str(province.get("war_occupation_enemy") or "") != enemy_code:
                continue
            owner_id = str(province.get("owner_id") or "")
            controller_id = str(province.get("controller_id") or owner_id or "")
            province.pop("war_occupation_enemy", None)
            if controller_id != owner_id and owner_id in {player_code, enemy_code}:
                province["controller_id"] = owner_id
                province["occupation_progress"] = 0.0
                changed = True
        return changed

    def _apply_war_province_occupation(self, state: GameState, war: dict[str, Any]) -> None:
        """把战争前线态势映射到真实省份控制权：

        - 我方战分优势（ws≥25 且 fl≥20）：前线 1 个敌省标记为我方军事占领；
        - 我方严重失利（ws≤-25 且 fl≤-20）：前线 1 个我方省被敌军占领；
        - 胶着 / 缓和：归还本战争先前标记占领的省份（`controller_id = owner_id`）。
        每次变更后立即 `sync_country_province_aggregates` 重算国家人力 / 财政 / 科技。
        """
        if not state.provinces:
            return
        player_code = str(state.config.get("player_country"))
        enemy_code = str(war["enemy_code"])
        ws = float(war.get("warscore", 0.0))
        fl = float(war.get("frontline", ws))
        changed = False
        if ws >= 25.0 and fl >= 20.0:
            pick = self._pick_frontline_province(state, enemy_code, player_code)
        elif ws <= -25.0 and fl <= -20.0:
            pick = self._pick_frontline_province(state, player_code, enemy_code)
        else:
            pick = None
            changed = self._restore_war_province_control(state, war)
        if pick is not None:
            pid, province = pick
            occupier = player_code if ws >= 25.0 else enemy_code
            controller_id = str(province.get("controller_id") or province.get("owner_id") or "")
            if controller_id != occupier:
                province["controller_id"] = occupier
                province["war_occupation_enemy"] = enemy_code
                province["occupation_progress"] = round(
                    max(float(province.get("occupation_progress", 0.0) or 0.0), 0.5), 3
                )
                changed = True
        if changed:
            self._sync_province_aggregates(state)

    def _cede_border_provinces(
        self,
        state: GameState,
        loser_code: str,
        winner_code: str,
        *,
        count: int = 2,
    ) -> list[str]:
        """割地和约：把失败方 1–2 个边境省的 `owner_id` 与 `controller_id` 永久划归胜方。"""
        provinces = state.provinces or {}
        if not provinces or count <= 0:
            return []
        winner_owned = {
            str(pid)
            for pid, p in provinces.items()
            if isinstance(p, dict) and str(p.get("owner_id") or "") == winner_code
        }
        candidates: list[tuple[str, dict[str, Any], bool]] = []
        for pid, p in provinces.items():
            if not isinstance(p, dict):
                continue
            if str(p.get("owner_id") or "") != loser_code:
                continue
            adjacency = [str(n) for n in (p.get("adjacency") or [])]
            is_border = any(n in winner_owned for n in adjacency)
            candidates.append((str(pid), p, is_border))
        if not candidates:
            return []
        candidates.sort(key=lambda item: (0 if item[2] else 1, item[0]))
        ceded: list[str] = []
        for pid, province, _ in candidates[: int(count)]:
            province["owner_id"] = winner_code
            province["controller_id"] = winner_code
            province["occupation_progress"] = 0.0
            province.pop("war_occupation_enemy", None)
            ceded.append(pid)
        if ceded:
            self._sync_province_aggregates(state)
        return ceded

    def _clear_war_occupation(self, state: GameState, war: dict[str, Any]) -> None:
        player_code = str(state.config.get("player_country"))
        for c in war.get("contested_territories") or []:
            state.occupied_territories.pop(str(c), None)
        state.occupied_territories.pop(str(war["enemy_code"]), None)
        state.occupied_territories.pop(player_code, None)

    @staticmethod
    def _strength(
        state: GameState,
        cinc: float,
        country_code: str | None = None,
        supply: float = 0.85,
    ) -> float:
        """客观国力 × 军备指标，融合多维 `combat_power → strength_to_cinc`（严格 `[0.02, 0.30]`）。

        `cp_cinc` 反映常备军/人力/训练度/科技/补给的综合战力，但各时代 CP 量级差异巨大
        （k_ref=18 时工业化大国普遍接近饱和），因此仅以 15% 权重做平滑修正，
        在真实引入多维军力的同时完整保留既有各国强弱差距（避免压平 RBF SVM 的国力差）。
        """
        player_code = str(state.config.get("player_country", "PLAYER"))
        code = str(country_code) if country_code is not None else player_code
        base_str = float(cinc) * (
            0.5 + float(state.metrics.get("military", 50.0)) / 100.0
        )
        entry = state.countries.get(code) or {}
        if not entry:
            return max(0.02, min(0.30, base_str))
        fallback_army = max(1.0, float(cinc) * 100.0)
        standing_army = max(
            0.5, float(entry.get("standing_army", fallback_army) or fallback_army)
        )
        manpower_pool = float(
            entry.get("manpower_pool", standing_army * 2.0) or 0.0
        )
        cp = combat_power(
            standing_army=standing_army,
            manpower_pool=manpower_pool,
            discipline=float(entry.get("discipline", 0.55)),
            tech=float(entry.get("technology", 50.0)),
            supply=float(supply),
        )
        cp_cinc = strength_to_cinc(cp, k_ref=18.0)
        blended = 0.85 * base_str + 0.15 * float(cp_cinc)
        return max(0.02, min(0.30, blended))

    # -------------------------------------------------------------- next turn
    @_locked
    def next_turn(
        self,
        sliders: dict[str, Any] | None,
        selected_event_option_id: str | None,
        *,
        enforce_event_locks: bool = False,
    ) -> dict[str, Any]:
        """推进一回合。

        ``enforce_event_locks`` 为 ``True`` 时（HTTP 入口），选中锁止选项直接 400；
        为 ``False`` 时（引擎 / 脚本调用）回退到第一个可选项并写入回合摘要，
        保证自动托管与离线推演不会因条件化选项中断。
        """
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法推进回合", 409)
        merged, used, valid, breakdown = self._validate_sliders(state, sliders)
        if not valid:
            raise EngineError(
                f"预算超限：已用 {used:.1f} / 上限 {state.budget_limit:.1f}，请下调内政滑块",
                400,
            )

        summary: list[str] = []
        applied_effects: dict[str, Any] = {}
        turn_dispatches: list[dict[str, Any]] = []

        if selected_event_option_id is not None and state.active_event is None:
            raise EngineError("当前没有待处理事件，无法提交事件选项", 400)

        if state.active_event is not None:
            event = state.active_event
            options = list(event.get("options") or [])
            option = None
            if selected_event_option_id is not None:
                option = next(
                    (o for o in options if str(o.get("id")) == selected_event_option_id), None
                )
                if option is None:
                    raise EngineError(
                        f"事件 {event['id']} 不存在选项 {selected_event_option_id}", 400
                    )
            else:
                # 默认选择：优先历史路径，其次任意已解锁选项（绝不自动选择锁止选项）
                unlocked_options = [o for o in options if o.get("unlocked") is not False]
                option = next(
                    (o for o in unlocked_options if o.get("is_historical")),
                    unlocked_options[0] if unlocked_options else None,
                )
            if option is not None:
                # E4：条件化 / 外交专属选项必须先满足解锁条件
                if option.get("unlocked") is False:
                    if enforce_event_locks:
                        raise EngineError("该外交专属选项尚未满足解锁条件", 400)
                    fallback = next(
                        (o for o in options if o.get("unlocked") is not False), None
                    )
                    summary.append(
                        f"『{option.get('text') or option.get('id', '')}』尚未解锁，"
                        f"已自动改行『{(fallback or {}).get('text') or '默认方案'}』。"
                    )
                    option = fallback
                if bool(event.get("engine_managed")):
                    applied_effects = self._apply_library_event_option(
                        state, event, option, summary
                    )
                else:
                    applied_effects = copy.deepcopy(option.get("effects") or {})
                    self._apply_effects(state, applied_effects)
                    state.fired_events.append(str(event["id"]))
                    summary.append(
                        f"【{event['title']}】采取「{option['text']}」"
                        + ("（历史路径）" if option.get("is_historical") else "")
                    )
                    state.action_log.append(
                        f"{_year_label(state.year)}事件 {event['title']}：{option['text']}"
                    )
            state.active_event = None

        prediction = state.gateway.predict_cabinet_and_stacking(
            state.ml_state(), merged, state.neighbors
        )
        # E4：缓存最近预测，供 _v2_payload 实时计算 Top 3 酝酿局势
        state.last_prediction = copy.deepcopy(prediction)
        penalty = state.config.get("anomaly_penalty") or {}
        anomaly = bool(prediction["is_anomaly"])
        grace = int(state.config.get("anomaly_grace_turns", 1))
        anomaly_penalty_applied = anomaly and state.current_turn > grace
        gmm_shield = int(state.regime_state.get("gmm_shield_turns", 0)) > 0
        if anomaly_penalty_applied:
            pen_scale = 0.5 if gmm_shield else 1.0
            for key in METRIC_KEYS:
                state.metrics[key] = _clamp(
                    float(state.metrics.get(key, 0.0)) + float(penalty.get(key, 0.0)) * pen_scale
                )
            summary.append(
                str(penalty.get("message", "GMM 判定异常，施加惩罚"))
                + ("（政体稳汇护盾生效，惩罚减半）" if gmm_shield else "")
            )
        elif anomaly:
            summary.append(
                f"GMM 判定当前国策组合偏离历史分布，但新朝开局享有 {grace} 回合豁免，本回合不施加异常惩罚。"
            )

        deltas = self._compute_effective_deltas(state, merged, prediction)
        applied_deltas = self._apply_turn_multipliers(
            state, deltas, anomaly_penalty_applied
        )
        for key in METRIC_KEYS:
            state.metrics[key] = round(
                _clamp(float(state.metrics.get(key, 0.0)) + applied_deltas[key]), 2
            )
        state.sliders = merged

        # [OWNER:B2] 属国忠诚 / 殖民地独立运动每回合演化（§4.1 / §4.2）
        subject_events = subjects_module.step_subjects(state)
        for event_text in subject_events.get("events", []):
            summary.append(event_text)
            state.action_log.append(f"{_year_label(state.year)}属国：{event_text}")

        state.current_turn += 1
        years_per_turn = int(state.config.get("years_per_turn", 1))
        state.year = int(state.config["era_meta"]["start_year"]) + (
            state.current_turn - 1
        ) * years_per_turn
        # 外交点数结余每回合最多保留 1 点（可由 diplomacy_points_carryover_cap 覆写），再加本回合回复。
        hre_emperor = str((state.hre_system or {}).get("emperor") or "").strip()
        player_code_turn = str(state.config.get("player_country", ""))
        emperor_diplomacy_bonus = (
            1 if hre_emperor and hre_emperor == player_code_turn else 0
        )
        carryover_cap = max(
            0, int(state.config.get("diplomacy_points_carryover_cap", 1))
        )
        carried_points = min(max(0, int(state.diplomacy_points)), carryover_cap)
        state.diplomacy_points = min(
            int(state.diplomacy_points_cap),
            carried_points
            + int(state.config.get("diplomacy_points_per_turn", 3))
            + emperor_diplomacy_bonus,
        )
        if hre_emperor and hre_emperor != player_code_turn:
            emperor_entry = (state.countries or {}).get(hre_emperor)
            if isinstance(emperor_entry, dict):
                emperor_metrics = emperor_entry.get("metrics")
                if isinstance(emperor_metrics, dict):
                    emperor_metrics["diplomacy"] = round(
                        _clamp(
                            float(emperor_metrics.get("diplomacy", 50.0) or 50.0) + 0.3,
                            0.0,
                            100.0,
                        ),
                        2,
                    )
        # AI 殖民红利每回合落账一次（玩家分红已在 _compute_effective_deltas）。
        subjects_module.apply_colonial_dividends(state)
        summary.append(
            f"自由延续推进至 {_year_label(state.year)}（第 {state.current_turn} 回合）"
            if state.endless_mode
            else f"回合推进至 {_year_label(state.year)}（第 {state.current_turn}/{state.config['era_meta']['total_turns']} 回合）"
        )
        summary.append(
            "内阁分歧："
            + "，".join(
                f"{key}={value['war_risk']:.2f}"
                for key, value in prediction["cabinet_predictions"].items()
            )
            + f"；Stacking 共识 {prediction['stacking_consensus']['war_risk']:.2f}"
        )

        self._drift_neighbors(state)
        # [OWNER:B3] v3 §5：泛化战争推进（state.wars）→ 兼容投影刷新 → 国库消耗 / 领土占领标记
        wars_module.step_wars(state, prediction, dispatches=turn_dispatches)
        wars_module.sync_player_active_wars(state)
        self._refresh_player_war_win_rates(state)
        war_diff_mult = 1.25 if state.difficulty == "hardcore" else 1.0
        for compat_war in list(state.active_wars.values()):
            if not isinstance(compat_war, dict):
                continue
            if self._war_record_backed(state, str(compat_war.get("enemy_code", ""))):
                self._apply_player_war_drain(state, compat_war, war_diff_mult)
                self._sync_legacy_territory_occupation(state, compat_war)
        self._check_war_collapse(state, summary, turn_dispatches)
        if not state.game_over:
            # 遗留战局（背景国 FSM 战争等无记录战局）仍走旧格斗引擎
            self._resolve_active_wars(state, prediction, summary, turn_dispatches)
        if not state.game_over:
            self._run_ai_neighbors(state, prediction, summary, turn_dispatches)
        if not state.game_over:
            # [OWNER:B3] v3 §5：AI 间宣战（≤2 场同时、每回合 ≤1 场新宣战）+ AI 战争自动和谈
            ai_war_result = wars_module.run_ai_wars(state, dispatches=turn_dispatches)
            if ai_war_result.get("declared"):
                summary.append(
                    "国际局势："
                    + "、".join(
                        str((wars_module.get_war(state, str(wid)) or {}).get("name") or wid)
                        for wid in ai_war_result["declared"]
                    )
                    + " 爆发战争"
                )
            wars_module.sync_player_active_wars(state)
        # 战争结算会改 `occupied_territories` / `territory_overrides` / 政体状态。
        # 回合末统一重建一次 `map_states`（下面 `_build_map_states` 之前没有任何
        # 消费者，因此不再在中途重复全量重建）。
        turn_lda = state.gateway.predict_lda_scalar(state.ml_state(), state.sliders, state.neighbors)
        tick_regime_turn(
            state.regime_state,
            prediction=prediction,
            metrics=state.metrics,
            lda_scalar=turn_lda,
            cluster_match_count=self._count_same_cluster_neighbors(state),
            summary=summary,
        )
        self._sync_regime_budget_limit(state)
        # Phase 2：背景国 FSM 自主演化 → 系统压力温和传导（在稳定度演进前落账）
        self._step_systemic_pressure(state, summary)
        # 稳定度 / 外交声誉回合演进（在 _end_check 之前完成，终局门限才能读到最新值）
        if (state.config.get("feature_flags") or {}).get("stability", False):
            raw_stability_delta = applied_effects.get("stability", 0.0)
            # 事件库选项返回的 `stability` 是 {before, after, delta} 明细，避免重复计入
            event_stability_delta = (
                float(raw_stability_delta)
                if isinstance(raw_stability_delta, (int, float))
                and not isinstance(raw_stability_delta, bool)
                else 0.0
            )
            state.stability = step_stability(
                state.stability,
                merged,
                state.config.get("stability_kappa") or {},
                regime_meter=float(state.regime_state.get("meter_value", 50.0)),
                event_delta=event_stability_delta,
                active_wars=state.active_wars,
                refusal_delta=0.0,
                reputation=state.reputation,
                province_unrest_mean=self._player_province_unrest(state),
            )
            meter_drift = float(
                stability_macro_multipliers(state.stability)["regime_meter_drift"]
            )
            if meter_drift != 0.0:
                state.regime_state["meter_value"] = round(
                    _clamp(
                        float(state.regime_state.get("meter_value", 50.0)) + meter_drift,
                        0.0,
                        100.0,
                    ),
                    1,
                )
            state.reputation = step_reputation(state.reputation, state.reputation_events)
            state.reputation_events = []
        # 先落历史点再判终局：end_report 的双轨折线必须包含最后一个回合。
        state.history_series.append(self._history_point(state))
        triggered = self._maybe_trigger_event(state, prediction)
        if not state.game_over:
            self._end_check(state, summary)
        state.world_dispatches = list(turn_dispatches)
        state.map_states = self._build_map_states(state)
        self._sync_countries_state(state)
        state.last_turn_summary = summary

        return {
            "year": state.year,
            "is_game_over": state.game_over,
            "endless_mode": state.endless_mode,
            "victory_status": state.victory_status,
            "state_metrics": dict(state.metrics),
            "triggered_event": triggered,
            "historical_diff": self._historical_diff(state),
            "is_anomaly": anomaly,
            "anomaly_penalty_applied": anomaly_penalty_applied,
            "current_turn": state.current_turn,
            "budget_limit": state.budget_limit,
            "diplomacy_points": state.diplomacy_points,
            "difficulty": state.difficulty,
            "neighbors": self._neighbors_payload(state),
            "map_states": state.map_states,
            "history_series": list(state.history_series),
            "turn_summary": summary,
            "selected_event_option_id": selected_event_option_id,
            "applied_event_effects": applied_effects,
            "end_report": state.end_report,
            "model_status": state.gateway.metadata(),
            "diplomacy_availability": state.diplomacy_availability,
            "active_wars": self._active_wars_payload(state),
            "world_dispatches": list(turn_dispatches),
            "territory_overrides": copy.deepcopy(state.territory_overrides),
            "minor_states": self._minor_states_payload(state),
            "crisis_countdown": self._crisis_countdown_payload(state),
            "regime_state": copy.deepcopy(state.regime_state),
            **self._v2_payload(state),
        }

    @staticmethod
    def _choose_enemy_stance(war: dict[str, Any], win_rate: float) -> str:
        """敌方 AI 战时指挥官：根据敌我胜率、补给与前线动态选择反制战术。"""
        enemy_win = 1.0 - win_rate
        e_sup = float(war.get("enemy_supply", 80.0))
        fl = float(war.get("frontline", 0.0))
        turns = int(war.get("turns_at_war", 0))
        if enemy_win >= 0.58 and e_sup >= 45.0:
            return "counter_offensive" if turns % 2 == 1 else "encircle"
        if fl >= 22.0 or enemy_win < 0.44:
            return "fortify" if turns % 3 != 0 else "attrition_raid"
        if e_sup < 50.0:
            return "fortify"
        return ("counter_offensive", "encircle", "attrition_raid")[turns % 3]

    @staticmethod
    def _tactical_counter_bonus(player_stance: str, enemy_stance: str) -> tuple[float, str]:
        """战术克制矩阵：返回 (前线加成, 克制解说)。"""
        table = {
            ("defensive", "counter_offensive"): (+9.0, "我方「纵深固守」成功克制敌军「反攻突击」"),
            ("flank", "fortify"): (+8.0, "我方「侧翼穿插」绕过敌军「坚壁清野」防线"),
            ("offensive", "attrition_raid"): (+8.0, "我方「正面强攻」击溃敌军「破交袭扰」"),
            ("blockade", "counter_offensive"): (+6.0, "我方「破交封锁」切断敌军「反攻突击」补给"),
            ("flank", "encircle"): (-9.0, "我方「侧翼穿插」落入敌军「钳形包抄」陷阱"),
            ("offensive", "fortify"): (-8.0, "我方「正面强攻」撞上敌军「坚壁清野」铁壁"),
            ("blockade", "encircle"): (-5.0, "敌军「钳形包抄」压制我方外线封锁"),
            ("defensive", "attrition_raid"): (-4.0, "敌军「破交袭扰」持续消耗我方固守阵地"),
        }
        return table.get((player_stance, enemy_stance), (0.0, "双方前线正面拉锯"))

    def _resolve_active_wars(
        self,
        state: GameState,
        prediction: dict[str, Any],
        summary: list[str],
        dispatches: list[dict[str, Any]],
    ) -> None:
        if not state.active_wars:
            return
        # 兼容历史遗留战局：先把缺邻居视图的敌国补齐，再逐回合格斗算
        self._ensure_all_war_neighbors(state)
        stacking_risk = float(prediction["stacking_consensus"]["war_risk"])
        diff_mult = 1.25 if state.difficulty == "hardcore" else 1.0
        player_cinc = max(0.01, float(state.config.get("player_cinc", 0.1)))

        for code, war in list(state.active_wars.items()):
            neighbor = next((n for n in state.neighbors if str(n["code"]) == code), None)
            if neighbor is None:
                continue
            if self._war_record_backed(state, code):
                # [OWNER:B3] v3：记录式战争已由 wars.step_wars 推演，跳过旧格斗引擎
                continue
            war["turns_at_war"] = int(war["turns_at_war"]) + 1
            war["tactic_ordered_this_turn"] = False
            is_super = war.get("strategic_depth") == "superpower" or self._is_superpower_enemy(state, neighbor)
            war["strategic_depth"] = "superpower" if is_super else "standard"

            # 1) 大国遇险自动触发「敌国全国总动员」，补给反弹且战力跃升
            if (
                not war.get("enemy_mobilized")
                and float(neighbor.get("cinc", 0.05)) >= 0.07
                and (float(war.get("frontline", 0.0)) >= 25.0 or float(war.get("enemy_supply", 80.0)) <= 48.0)
            ):
                war["enemy_mobilized"] = True
                war["enemy_supply"] = round(_clamp(float(war.get("enemy_supply", 80.0)) + 22.0, 10.0, 100.0), 1)
                self._emit_dispatch(
                    state,
                    dispatches,
                    actor_code=code,
                    actor_name=str(war["enemy_name"]),
                    kind="war",
                    title=f"【敌国总动员】{war['enemy_name']}启动全国战时动员！",
                    detail=f"{war['enemy_name']}动员大批预备役与后勤产能，敌军补给回升至 {war['enemy_supply']:.0f}%，战力大涨！",
                    model_driver="RBF SVM",
                )
                summary.append(f"【敌国动员】{war['enemy_name']} 启动战时总动员，大批预备役投入前线！")

            outcome = self._war_outcome_for(state, neighbor, war)
            win_rate = float(outcome["attacker_win_rate"])
            war["svm_win_rate"] = round(win_rate, 4)
            war["svm_method_detail"] = str(
                outcome.get("method_detail") or outcome.get("method") or ""
            )
            war["svm_used"] = bool(outcome.get("svm_used", False))

            stance = str(war.get("stance", "balanced"))
            enemy_stance = self._choose_enemy_stance(war, win_rate)
            war["enemy_stance"] = enemy_stance
            counter_bonus, counter_note = self._tactical_counter_bonus(stance, enemy_stance)

            # 2) 基础回合胜负推力由严格单调的 RBF SVM 胜率主导（强弱悬殊方必被强力反推）
            base_swing = (win_rate - 0.50) * 52.0
            supply_delta = 8.0 if is_super else 5.0  # 敌国本土后勤自然恢复
            morale_delta = -3.0 if win_rate < 0.45 else -1.0

            if stance == "offensive":
                swing = base_swing * 1.15 + counter_bonus
                exh_add = 7.5
                morale_delta += -5.0 if win_rate < 0.50 else 1.0
                supply_delta -= 6.0 if win_rate >= 0.48 else 2.0
                drain = {"economy": -2.4, "military": -2.2, "society": -2.2, "diplomacy": -0.8}
            elif stance == "flank":
                swing = base_swing * 1.10 + counter_bonus
                exh_add = 6.0
                supply_delta -= (12.0 if win_rate >= 0.46 else 2.0)
                morale_delta += 2.0 if counter_bonus > 0 else -5.0
                drain = {"economy": -1.8, "military": -1.8, "society": -1.6, "diplomacy": -0.6}
            elif stance == "defensive":
                # 纵深固守显著缓冲劣势方的战线溃退，但不会反向平推强敌
                swing = max(-14.0, base_swing * 0.55 + counter_bonus)
                exh_add = 2.0
                morale_delta += 6.0
                supply_delta -= 6.0 if enemy_stance == "counter_offensive" else 2.0
                drain = {"economy": -1.2, "military": -0.9, "society": -0.6, "diplomacy": -0.4}
            elif stance == "blockade":
                swing = base_swing * 0.85 + counter_bonus
                exh_add = 4.5
                supply_delta -= (10.0 if is_super else 15.0)
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * (0.985 if is_super else 0.96)), 4)
                drain = {"economy": -1.6, "military": -1.2, "society": -1.2, "diplomacy": -0.6}
            else:
                swing = base_swing + counter_bonus
                exh_add = 5.0
                drain = {"economy": -1.6, "military": -1.4, "society": -1.5, "diplomacy": -0.5}

            # 敌军战术反制对我方的额外打击
            if enemy_stance == "counter_offensive" and win_rate < 0.50:
                swing -= 4.0
                morale_delta -= 4.0
                drain["military"] = drain.get("military", 0.0) - 1.2
            elif enemy_stance == "fortify":
                supply_delta += 6.0
            elif enemy_stance == "attrition_raid":
                drain["economy"] = drain.get("economy", 0.0) - 1.8
                morale_delta -= 3.0

            # 超级大国不对称经济与外交压迫
            power_gap = float(neighbor.get("cinc", 0.05)) / player_cinc
            if power_gap >= 2.0 and not war.get("allies_called"):
                drain["economy"] = drain.get("economy", 0.0) - 1.8
                drain["diplomacy"] = drain.get("diplomacy", 0.0) - 1.2
                morale_delta -= 2.5

            if war.get("guerrilla_active"):
                supply_delta -= (7.0 if is_super else 10.0)
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * 0.985), 4)
            if war.get("mobilized"):
                exh_add += 3.5
                drain["economy"] = drain.get("economy", 0.0) - 1.0
            if stacking_risk > 0.55:
                swing -= 4.0 * diff_mult
                exh_add += 3.5
                morale_delta -= 3.0
            if state.difficulty == "hardcore":
                swing -= 4.5
            if int(state.regime_state.get("general_staff_turns", 0)) > 0:
                swing += 5.0

            prev_ws = float(war.get("warscore", 0.0))
            base_fl = float(war.get("frontline", prev_ws))
            if abs(prev_ws - base_fl) > 25.0:
                base_fl = prev_ws

            war["frontline"] = round(_clamp(base_fl + swing, -100.0, 100.0), 1)
            war["enemy_supply"] = round(_clamp(float(war.get("enemy_supply", 80.0)) + supply_delta, 8.0, 100.0), 1)
            war["player_morale"] = round(_clamp(float(war.get("player_morale", 78.0)) + morale_delta, 10.0, 100.0), 1)
            war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) + exh_add, 0.0, 100.0), 1)
            self._recalc_warscore(war)

            for key, delta in drain.items():
                state.metrics[key] = round(
                    _clamp(float(state.metrics[key]) + delta * diff_mult), 2
                )
            if war["war_exhaustion"] >= 30.0 or war["player_morale"] <= 30.0:
                state.metrics["society"] = round(_clamp(state.metrics["society"] - 1.5), 2)

            self._sync_war_occupation(state, war)
            method_label = self._outcome_method_label(outcome)
            battle_report = (
                f"第 {war['turns_at_war']} 回合交锋：我方「{PLAYER_STANCE_CN.get(stance, stance)}」"
                f" vs 敌军「{ENEMY_STANCE_CN.get(enemy_stance, enemy_stance)}」——{counter_note}"
                f"（{method_label} 胜率 {win_rate * 100:.0f}%，前线变动 {swing:+.1f}%，综合战分 {war['warscore']:+.1f}%）。"
            )
            war["last_battle_report"] = battle_report
            summary.append(f"战报【对{war['enemy_name']}】：{battle_report}")
            if war["warscore"] <= -100.0:
                state.victory_status = "defeat"
                state.game_over = True
                reason = f"对 {war['enemy_name']} 的战线全面溃败（战争分数 -100%），政权被迫无条件投降"
                state.end_report = self._build_end_report(state, reason)
                self._emit_dispatch(
                    state,
                    dispatches,
                    actor_code=code,
                    actor_name=str(war["enemy_name"]),
                    kind="war",
                    title=f"对{war['enemy_name']}战线全面崩溃",
                    detail=reason,
                    model_driver="RBF SVM",
                )
                return

    def _run_ai_neighbors(
        self,
        state: GameState,
        prediction: dict[str, Any],
        summary: list[str],
        dispatches: list[dict[str, Any]],
    ) -> None:
        """AI 邻国自主行动：由 Logistic / RBF SVM / KMeans 驱动最后通牒、禁运、反玩家同盟、宣战与小国吞并。"""
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))
        assignments = state.gateway.get_cluster_assignments(
            state.ml_state(), state.sliders, state.neighbors
        )
        player_cluster = int((assignments.get(player_code) or {}).get("cluster_id", -1))
        expand_map = state.config.get("expandable_territories") or {}

        hostile_risk_thresh = 0.62 if state.difficulty == "standard" else 0.50
        hostile_rel_thresh = -15.0 if state.difficulty == "standard" else -5.0
        war_risk_thresh = 0.68 if state.difficulty == "standard" else 0.56
        war_rel_thresh = -45.0 if state.difficulty == "standard" else -25.0
        # 阈值作用于 `war_onset_risk`；era3 是模型通道，需经 war_risk_calibrator 映射，
        # era1/2/4 是规则通道，保持原始常数。每回合只映射一次，绝不逐邻国重复。
        if state.gateway.risk_semantics == "war_onset":
            hostile_risk_thresh = state.gateway.risk_threshold(hostile_risk_thresh)
            war_risk_thresh = state.gateway.risk_threshold(war_risk_thresh)

        declared_war_this_turn = False
        annexed_this_turn = False
        hostile_actions_this_turn = 0
        # 玩家本国也在 `state.neighbors` 投影内（便于外交页统一取数），但 AI 自主行动
        # 必须严格排除玩家：否则「盟友{我国}重申条约支持」「{我国}向小国施压」会自我
        # 扮演，凭空产生经济 +1 / 社会 +1 的自我输血管道。
        hostile_neighbors = [
            n
            for n in state.neighbors
            if str(n.get("code")) != player_code
            and float(n.get("relation", 0.0)) <= hostile_rel_thresh
            and n.get("status") not in {"allied", "truce", "at_war"}
        ]

        for idx, neighbor in enumerate(state.neighbors):
            code = str(neighbor["code"])
            if code == player_code:
                continue
            code = str(neighbor["code"])
            name = str(neighbor["display_name"])
            status = str(neighbor.get("status", "active"))
            rel = float(neighbor.get("relation", 0.0))
            if "war_onset_risk" not in neighbor:
                neighbor["war_onset_risk"] = self._neighbor_risk_channels(state, neighbor)[
                    "war_onset"
                ]
            # AI 宣战 / 敌对行动只看开战通道；危机通道专供动态事件阈值。
            risk = float(neighbor["war_onset_risk"])
            truce_until = int(neighbor.get("truce_until_turn", 0))

            outcome = state.gateway.predict_war_outcome(
                self._strength(state, float(state.config.get("player_cinc", 0.1))),
                max(0.01, float(neighbor.get("cinc", 0.05)) * 1.05),
            )
            ai_win_rate = 1.0 - float(outcome["attacker_win_rate"])
            n_cluster = int(
                self._neighbor_cluster(state, neighbor, idx, assignments.get(code, {})).get(
                    "cluster_id", -1
                )
            )
            same_cluster = player_cluster >= 0 and n_cluster == player_cluster

            # 1) 敌对 AI 主动宣战或施加外交经济打击（已同盟或停战保护期内除外）
            if status not in {"allied", "at_war"} and state.current_turn > truce_until:
                if (
                    not declared_war_this_turn
                    and state.current_turn >= (3 if state.difficulty == "standard" else 2)
                    # v3 §5.1：只统计**玩家参与**的战争。`state.active_wars` 现在是
                    # 全部战争的兼容投影，AI 之间的战争会占用这 2 个名额，
                    # 导致玩家被 AI 宣战的窗口被无关战争挤掉（实测 era3 会因此
                    # 在玩家进攻法国时突然多出第二场对英战争，社会指标双倍流失）。
                    and len(wars_module.active_player_wars(state)) < 2
                    and (
                        (risk >= war_risk_thresh and rel <= war_rel_thresh)
                        or (risk >= 0.78 and rel <= -35.0)
                    )
                ):
                    started = self._start_war(
                        state, neighbor, initiated_by="ai", outcome=outcome, dispatches=dispatches
                    )
                    # `_start_war` 在规则拒绝（停战期 / 并发上限 / 重复战争）时返回空 dict
                    # 且不改 state。旧实现无条件追加「战云爆发」摘要并置位
                    # `declared_war_this_turn`，于是回合总结里出现一场根本没发生的
                    # 对玩家战争（实测 era3：英国、比利时在玩家停战期内"宣战"）。
                    if started:
                        summary.append(f"【战云爆发】{name} 主动向 {player_name} 宣战！")
                        declared_war_this_turn = True
                        continue

                if (
                    risk >= hostile_risk_thresh
                    and rel <= hostile_rel_thresh
                    and hostile_actions_this_turn < MAX_HOSTILE_ACTIONS_PER_TURN
                    and state.current_turn > state.hostile_cooldowns.get(code, 0)
                ):
                    if len(hostile_neighbors) >= 2 and not same_cluster and (state.current_turn + idx) % 3 == 0:
                        state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 3.0), 2)
                        state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 2.0), 2)
                        neighbor["relation"] = round(_clamp(rel - 5.0, -100.0, 100.0), 2)
                        self._emit_dispatch(
                            state,
                            dispatches,
                            actor_code=code,
                            actor_name=name,
                            kind="coalition",
                            title=f"{name}串联多国组建反{player_name}包围网",
                            detail=f"KMeans 路线分歧叠加高风险（{risk * 100:.0f}%），外交空间 -3、经济 -2。",
                            model_driver="KMeans",
                        )
                        summary.append(f"【外交速报】{name} 推动反包围网，外交 -3、经济 -2。")
                    elif ai_win_rate >= 0.30:
                        state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 3.0), 2)
                        state.metrics["society"] = round(_clamp(state.metrics["society"] - 2.0), 2)
                        neighbor["relation"] = round(_clamp(rel - 6.0, -100.0, 100.0), 2)
                        self._emit_dispatch(
                            state,
                            dispatches,
                            actor_code=code,
                            actor_name=name,
                            kind="ultimatum",
                            title=f"{name}向{player_name}发出最后通牒",
                            detail=f"Logistic 判定开战风险 {risk * 100:.0f}%，要求我国让步，外交 -3、社会 -2。",
                            model_driver="Logistic",
                        )
                        summary.append(f"【外交速报】{name} 发出最后通牒，外交 -3、社会 -2。")
                    else:
                        econ_hit = round(1.5 + min(1.5, float(neighbor.get("cinc", 0.05)) * 10.0), 1)
                        state.metrics["economy"] = round(_clamp(state.metrics["economy"] - econ_hit), 2)
                        state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 2.0), 2)
                        neighbor["relation"] = round(_clamp(rel - 5.0, -100.0, 100.0), 2)
                        self._emit_dispatch(
                            state,
                            dispatches,
                            actor_code=code,
                            actor_name=name,
                            kind="embargo",
                            title=f"{name}对{player_name}实施贸易禁运",
                            detail=f"{self._outcome_method_label(outcome)} 与 Logistic 联动预警，{name}封锁商路，经济 -{econ_hit:.1f}、外交 -2。",
                            model_driver=self._outcome_method_label(outcome),
                        )
                        summary.append(f"【外交速报】{name} 实施贸易禁运，经济 -{econ_hit:.1f}、外交 -2。")

                    # 敌对行动已落地：该国进入冷却，且本回合不再追加敌对行动
                    state.hostile_cooldowns[code] = (
                        state.current_turn + HOSTILE_COOLDOWN_TURNS
                    )
                    hostile_actions_this_turn += 1

            # 2) 友好/同盟国偶尔发出正向声援；背景小国扩张改为 _step_minor_polities 多阶段自主生态
            if status == "allied" and state.current_turn % 3 == (idx % 3) and len(dispatches) < 3:
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] + 1.0), 2)
                state.metrics["society"] = round(_clamp(state.metrics["society"] + 1.0), 2)
                self._emit_dispatch(
                    state,
                    dispatches,
                    actor_code=code,
                    actor_name=name,
                    kind="alliance",
                    title=f"盟友{name}重申条约支持",
                    detail=f"{name}向我国提供经贸与民生协作支持，经济 +1、社会 +1。",
                    model_driver="KMeans",
                )

        self._step_minor_polities(state, summary, dispatches)

    def _step_minor_polities(
        self,
        state: GameState,
        summary: list[str],
        dispatches: list[dict[str, Any]],
    ) -> None:
        """自主背景小国多阶段生态：独立 → 施压/渗透 → 多回合 RBF SVM 保卫战 → 击退 / 附庸 / 极少数惨胜吞并。"""
        if not state.minor_states:
            return
        expand_map = state.config.get("expandable_territories") or {}
        neighbor_by_code = {str(n["code"]): n for n in state.neighbors}

        active_crises = 0
        for code, minor in state.minor_states.items():
            aided = bool(minor.get("aided_this_turn", False))
            minor["aided_this_turn"] = False
            stance = str(minor.get("stance", "independent"))
            agg_code = minor.get("aggressor_code")
            agg = neighbor_by_code.get(str(agg_code)) if agg_code else None

            if stance == "defending":
                active_crises += 1
                if agg is None or agg.get("status") == "at_war":
                    minor["stance"] = "independent"
                    minor["aggressor_code"] = None
                    minor["aggressor_name"] = None
                    minor["defense_progress"] = 0.0
                    minor["defense_turns"] = 0
                    minor["cooldown_until_turn"] = state.current_turn + 4
                    summary.append(f"【小国突围】{minor['display_name']} 趁外敌无暇东顾成功保住主权。")
                    continue

                minor["defense_turns"] = int(minor.get("defense_turns", 0)) + 1
                agg_str = max(0.02, float(agg.get("cinc", 0.05)) * 0.85)
                will_mult = 0.85 + (float(minor.get("resistance_will", 65.0)) / 100.0) * 0.75
                guar_mult = 1.28 if minor.get("guaranteed_by_player") else 1.0
                aid_mult = 1.25 if aided else 1.0
                minor_str = max(0.02, float(minor.get("military_strength", 0.03)) * will_mult * guar_mult * aid_mult)
                outcome = state.gateway.predict_war_outcome(agg_str, minor_str)
                agg_win = float(outcome["attacker_win_rate"])
                swing = (0.54 - agg_win) * 48.0 + (12.0 if aided else 0.0) + (8.0 if minor.get("guaranteed_by_player") else 0.0)
                minor["defense_progress"] = round(_clamp(float(minor.get("defense_progress", 0.0)) + swing, -100.0, 100.0), 1)

                if minor["defense_progress"] >= 45.0 or (minor["defense_turns"] >= 3 and minor["defense_progress"] >= 10.0):
                    agg_name = str(agg["display_name"])
                    agg["cinc"] = round(max(0.015, float(agg["cinc"]) * 0.95), 4)
                    minor["stance"] = "independent"
                    minor["aggressor_code"] = None
                    minor["aggressor_name"] = None
                    minor["defense_progress"] = 0.0
                    minor["defense_turns"] = 0
                    minor["resistance_will"] = round(_clamp(float(minor["resistance_will"]) + 10.0, 20.0, 100.0), 1)
                    minor["cooldown_until_turn"] = state.current_turn + 5
                    self._emit_dispatch(
                        state, dispatches, actor_code=code, actor_name=str(minor["display_name"]),
                        kind="minor_repel",
                        title=f"{minor['display_name']}击退{agg_name}进攻，守住独立！",
                        detail=f"{self._outcome_method_label(outcome)} 决算显示{minor['display_name']}凭高昂抵抗意志击溃侵略军，{agg_name}国力受损。",
                        model_driver=self._outcome_method_label(outcome),
                    )
                    summary.append(f"【保卫战胜利】{minor['display_name']} 击退 {agg_name} 入侵，独立得以保全。")
                elif minor["defense_progress"] <= -55.0:
                    agg_name = str(agg["display_name"])
                    minor["aggressor_code"] = None
                    minor["aggressor_name"] = None
                    minor["defense_turns"] = 0
                    minor["defense_progress"] = 0.0
                    agg["cinc"] = round(max(0.015, float(agg["cinc"]) * 0.97), 4)
                    if float(minor.get("resistance_will", 65.0)) >= 48.0:
                        minor["stance"] = "vassal"
                        minor["sphere_owner"] = str(agg["code"])
                        minor["sphere_owner_name"] = agg_name
                        state.territory_overrides[code] = {
                            "owner": str(agg["code"]),
                            "owner_name": agg_name,
                            "status": "vassal",
                            "year": state.year,
                            "territory_name": str(minor["display_name"]),
                        }
                        self._emit_dispatch(
                            state, dispatches, actor_code=str(agg["code"]), actor_name=agg_name,
                            kind="vassalage",
                            title=f"{minor['display_name']}被迫成为{agg_name}势力附庸",
                            detail=f"历经多回合激战，{minor['display_name']}以保留自治名义签署附庸条约（仍可通过和约解放）。",
                            model_driver="RBF SVM",
                        )
                        summary.append(f"【势力变动】{minor['display_name']} 在保卫战中力竭，沦为 {agg_name} 附庸。")
                    else:
                        minor["stance"] = "annexed"
                        minor["sphere_owner"] = str(agg["code"])
                        minor["sphere_owner_name"] = agg_name
                        state.territory_overrides[code] = {
                            "owner": str(agg["code"]),
                            "owner_name": agg_name,
                            "status": "annexed",
                            "year": state.year,
                            "territory_name": str(minor["display_name"]),
                        }
                        self._emit_dispatch(
                            state, dispatches, actor_code=str(agg["code"]), actor_name=agg_name,
                            kind="annexation",
                            title=f"{agg_name}惨胜吞并{minor['display_name']}",
                            detail=f"经历数回合血战后{minor['display_name']}防线崩溃，{agg_name}以高昂代价将其并入版图。",
                            model_driver="RBF SVM",
                        )
                        summary.append(f"【版图变动】{agg_name} 历经激战惨胜吞并了 {minor['display_name']}。")
                else:
                    minor["resistance_will"] = round(_clamp(float(minor["resistance_will"]) - 3.5, 25.0, 100.0), 1)
                    summary.append(
                        f"【小国保卫战】{minor['display_name']} 与 {agg['display_name']} 仍在激战"
                        f"（防守进度 {minor['defense_progress']:+.0f}%，可点击该国提供军援）。"
                    )

            elif stance == "pressured":
                active_crises += 1
                if agg is None or agg.get("status") == "at_war":
                    minor["stance"] = "independent"
                    minor["aggressor_code"] = None
                    minor["aggressor_name"] = None
                    minor["pressure_turns"] = 0
                    continue
                minor["pressure_turns"] = int(minor.get("pressure_turns", 0)) + 1
                if minor.get("guaranteed_by_player") and float(minor.get("resistance_will", 65.0)) >= 78.0:
                    minor["stance"] = "independent"
                    minor["aggressor_code"] = None
                    minor["aggressor_name"] = None
                    minor["pressure_turns"] = 0
                    minor["cooldown_until_turn"] = state.current_turn + 4
                    self._emit_dispatch(
                        state, dispatches, actor_code=code, actor_name=str(minor["display_name"]),
                        kind="minor_repel",
                        title=f"慑于独立担保，{agg['display_name']}撤回对{minor['display_name']}的施压",
                        detail=f"Logistic 风险评估过高，{agg['display_name']}放弃军事冒险。",
                        model_driver="Logistic",
                    )
                    continue
                if minor["pressure_turns"] >= 2:
                    minor["stance"] = "defending"
                    minor["defense_turns"] = 0
                    minor["defense_progress"] = 8.0 if minor.get("guaranteed_by_player") else 0.0
                    self._emit_dispatch(
                        state, dispatches, actor_code=code, actor_name=str(minor["display_name"]),
                        kind="minor_defense",
                        title=f"{minor['display_name']}拒绝屈服，爆发反{agg['display_name']}保卫战！",
                        detail=f"{minor['display_name']}（抵抗意志 {minor['resistance_will']:.0f}）举国迎战并向各国紧急求援！点击地图可提供军援。",
                        model_driver="RBF SVM",
                    )
                    summary.append(f"【保卫战爆发】{minor['display_name']} 拒绝 {agg['display_name']} 胁迫，全面开战自保！")

        player_code = str(state.config.get("player_country", ""))
        if active_crises < 2 and state.current_turn >= 2 and state.current_turn % 3 == 2:
            for idx, neighbor in enumerate(state.neighbors):
                if neighbor.get("status") == "at_war":
                    continue
                code = str(neighbor["code"])
                # 背景小国的边境施压只能由 AI 国家发起，玩家本国的扩张走省份行动。
                if code == player_code:
                    continue
                if (state.current_turn + idx) % 2 != 0:
                    continue
                candidates = [
                    state.minor_states[str(c)]
                    for c in (expand_map.get(code) or [])
                    if str(c) in state.minor_states
                    and state.minor_states[str(c)].get("stance") == "independent"
                    and state.current_turn > int(state.minor_states[str(c)].get("cooldown_until_turn", 0))
                ]
                if not candidates:
                    continue
                target_minor = candidates[0]
                if target_minor.get("guaranteed_by_player") and float(neighbor.get("war_risk", 0.0)) < 0.72:
                    continue
                target_minor["stance"] = "pressured"
                target_minor["aggressor_code"] = code
                target_minor["aggressor_name"] = str(neighbor["display_name"])
                target_minor["pressure_turns"] = 1
                self._emit_dispatch(
                    state, dispatches, actor_code=code, actor_name=str(neighbor["display_name"]),
                    kind="minor_pressure",
                    title=f"{neighbor['display_name']}向{target_minor['display_name']}施加边境压力",
                    detail=f"{target_minor['display_name']}（抵抗意志 {target_minor['resistance_will']:.0f}）正面临渗透威胁，点击地图可担保独立或提前军援。",
                    model_driver="Logistic",
                )
                summary.append(f"【边境施压】{neighbor['display_name']} 开始向 {target_minor['display_name']} 施压渗透。")
                break

    def _apply_effects(self, state: GameState, effects: dict[str, Any]) -> None:
        for key, delta in (effects.get("state") or {}).items():
            if key in METRIC_KEYS:
                state.metrics[key] = round(
                    _clamp(float(state.metrics.get(key, 0.0)) + float(delta)), 2
                )
        relations = effects.get("relations") or {}
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            if code in relations:
                neighbor["relation"] = round(
                    _clamp(float(neighbor["relation"]) + float(relations[code]), -100.0, 100.0),
                    2,
                )
        if effects.get("diplomacy_points"):
            state.diplomacy_points = max(
                0, state.diplomacy_points + int(effects["diplomacy_points"])
            )
        for flag in effects.get("flags") or []:
            if flag not in state.flags:
                state.flags.append(str(flag))

    def _drift_neighbors(self, state: GameState) -> None:
        for neighbor in state.neighbors:
            if neighbor.get("status") == "at_war":
                continue
            target = _interpolate_series(
                neighbor.get("historical_relations") or [],
                state.year,
                "relation",
                float(neighbor["relation"]),
            )
            # 玩家缔结条约后关系更具韧性，不会被历史基线瞬间拉回
            keep_weight = (
                0.85 if neighbor.get("status") in {"allied", "trade", "truce"} else 0.65
            )
            neighbor["relation"] = round(
                _clamp(
                    keep_weight * float(neighbor["relation"]) + (1.0 - keep_weight) * target,
                    -100.0,
                    100.0,
                ),
                2,
            )
        risks = self._neighbor_war_risks(state)
        for neighbor in state.neighbors:
            neighbor["war_risk"] = risks[str(neighbor["code"])]
            neighbor["diplomacy_status"] = (
                "交战"
                if neighbor.get("status") == "at_war"
                else relation_status(float(neighbor["relation"]))
            )

    # ------------------------------------------------- E4 事件库结算与外交记忆
    def _apply_library_event_option(
        self,
        state: GameState,
        event: dict[str, Any],
        option: dict[str, Any],
        summary: list[str],
    ) -> dict[str, Any]:
        """执行 94 事件库选项：四维 / 稳定度 / 声誉 / 人力 / 外交点 / 省份 / 条约 / 旗标 / 事件链。"""
        callbacks = {
            action: self._make_event_treaty_callback(action)
            for action in (
                "form_alliance",
                "break_alliance",
                "trade_pact",
                "declare_war",
                "force_peace",
            )
        }
        payload: dict[str, Any] = option
        if EVENT_EFFECT_SCALE != 1.0:
            payload = copy.deepcopy(dict(option))
            payload["effects"] = _scale_event_effects(
                payload.get("effects") or {}, EVENT_EFFECT_SCALE
            )
        applied = event_engine.apply_event_option_effects(
            state, event, payload, callbacks=callbacks
        )
        self._sync_countries_state(state)
        state.map_states = self._build_map_states(state)
        headline = (
            f"【{event.get('title', event.get('id', ''))}】采取「{option.get('text', '')}」"
        )
        summary.append(headline)
        for message in applied.get("messages") or []:
            text = str(message or "")
            if text:
                summary.append(text)
        state.action_log.append(
            f"{_year_label(state.year)}事件 {event.get('title', '')}：{option.get('text', '')}"
        )
        return applied

    def _make_event_treaty_callback(self, action: str) -> Callable[..., dict[str, Any]]:
        """为事件选项的 ``treaty`` 效果构造回调，复用战局 / 条约正本实现。"""

        def _callback(
            state: GameState,
            target_code: str,
            event: dict[str, Any],
            option: dict[str, Any],
        ) -> dict[str, Any]:
            code = str(target_code or "").strip().upper()
            player_code = str(state.config.get("player_country", "PLAYER"))
            result: dict[str, Any] = {"action": action, "target": code, "callback": True}
            neighbor = self._ensure_war_neighbor(state, code)
            if neighbor is None:
                result["skipped"] = True
                return result

            def _drop_treaties(kinds: set[str]) -> None:
                kept: list[Any] = []
                for treaty in state.treaties:
                    if not isinstance(treaty, dict):
                        kept.append(treaty)
                        continue
                    kind = str(treaty.get("type") or "").lower()
                    parties = {str(item).upper() for item in (treaty.get("parties") or [])}
                    if kind in kinds and {player_code, code}.issubset(parties):
                        continue
                    kept.append(treaty)
                state.treaties[:] = kept

            def _shift_relation(delta: float) -> None:
                after = adjust_relation(state.relations, player_code, code, float(delta))
                neighbor["relation"] = round(float(after), 2)

            def _add_treaty(kind: str, name: str) -> None:
                state.treaties.append(
                    {
                        "type": kind,
                        "parties": [player_code, code],
                        "start_year": int(state.year),
                        "name": name,
                    }
                )

            if action == "declare_war":
                if code in state.active_wars:
                    result["skipped"] = True
                    return result
                outcome = self._war_outcome_for(state, neighbor, None)
                started = self._start_war(
                    state, neighbor, initiated_by="event", outcome=outcome, dispatches=[]
                )
                if not started:
                    # 规则拒绝（停战期 / 并发上限）时 `_start_war` 不改 state；
                    # 不得再把关系砸到 -100 伪装成已宣战。
                    result["skipped"] = True
                    return result
                current = get_relation(state.relations, player_code, code)
                _shift_relation(-100.0 - float(current))
                result["name"] = "战争爆发"
            elif action == "form_alliance":
                _drop_treaties({"war", "truce"})
                _add_treaty("alliance", f"{player_code}—{code} 攻守同盟")
                neighbor["status"] = "allied"
                neighbor["diplomacy_status"] = "同盟"
                _shift_relation(15.0)
                result["name"] = "攻守同盟"
            elif action == "break_alliance":
                _drop_treaties({"alliance"})
                neighbor["status"] = "active"
                neighbor["diplomacy_status"] = "敌对"
                _shift_relation(-25.0)
                result["name"] = "撕毁同盟"
            elif action == "trade_pact":
                if str(neighbor.get("status")) != "at_war":
                    _add_treaty("trade", f"{player_code}—{code} 通商条约")
                    if str(neighbor.get("status")) != "allied":
                        neighbor["status"] = "trade"
                        neighbor["diplomacy_status"] = "通商"
                _shift_relation(8.0)
                result["name"] = "通商条约"
            elif action == "force_peace":
                state.active_wars.pop(code, None)
                _drop_treaties({"war"})
                _add_treaty("truce", f"{player_code}—{code} 停战协定")
                neighbor["status"] = "truce"
                neighbor["diplomacy_status"] = "停战"
                neighbor["truce_until_turn"] = int(state.current_turn) + 4
                _shift_relation(10.0)
                result["name"] = "停战协定"
            result["relation"] = round(get_relation(state.relations, player_code, code), 2)
            return result

        return _callback

    @staticmethod
    def _register_player_treaty(
        state: GameState,
        code: str,
        kind: str,
        name: str,
        *,
        drop: set[str] | None = None,
    ) -> None:
        """把玩家与目标的条约写进正典 ``state.treaties``（事件引擎读取此列表）。"""
        player_code = str(state.config.get("player_country", "PLAYER"))
        parties = {player_code.upper(), str(code).upper()}
        kinds = {str(kind).lower()} | {str(item).lower() for item in (drop or set())}
        kept: list[Any] = []
        for treaty in state.treaties:
            if not isinstance(treaty, dict):
                kept.append(treaty)
                continue
            existing_kind = str(treaty.get("type") or treaty.get("action") or "").lower()
            existing_parties = {str(item).upper() for item in (treaty.get("parties") or [])}
            if existing_kind in kinds and parties.issubset(existing_parties):
                continue
            kept.append(treaty)
        state.treaties[:] = kept
        state.treaties.append(
            {
                "type": str(kind),
                "parties": [player_code, str(code)],
                "start_year": int(state.year),
                "name": name,
            }
        )

    def _record_diplomacy_memory(
        self,
        state: GameState,
        action: str,
        target_code: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """把高烈度外交行动写入 4 回合外交记忆（非跟踪动作直接忽略）。"""
        key = str(action or "").strip().lower()
        if key not in event_engine.TRACKED_DIPLOMACY_ACTIONS:
            return None
        return event_engine.record_diplomacy_memory(
            state, key, str(target_code or "").strip().upper(), extra=extra
        )

    @staticmethod
    def _mark_event_fired_turn(state: GameState, card: dict[str, Any]) -> None:
        """维护事件 / 分类最近触发回合（供冷却与前端「最近事件」提示）。"""
        turn = int(state.current_turn)
        state.last_event_turn = turn
        state.event_last_turn = turn
        event_id = str(card.get("id") or "").strip()
        if event_id:
            state.event_last_fired_turn[event_id] = turn
        category = str(card.get("category") or "").strip()
        if category:
            state.category_last_fired_turn[category] = turn

    def continue_endless(self) -> dict[str, Any]:
        """剧本回合结束后进入自由延续模式：允许无限推进回合，且后续不再触发事件。"""
        state = self._require_state()
        state.endless_mode = True
        state.game_over = False
        state.victory_status = "ongoing"
        state.active_event = None
        state.crisis_turns = 0
        state.breached_metrics = []
        state.action_log.append(
            f"{_year_label(state.year)}进入自由延续模式（第 {state.current_turn} 回合起不再触发新事件）"
        )
        return {
            "ok": True,
            "endless_mode": True,
            "is_game_over": False,
            "victory_status": state.victory_status,
            "current_turn": state.current_turn,
            "year": state.year,
            "diplomacy_points": state.diplomacy_points,
        }

    def _maybe_trigger_event(
        self, state: GameState, prediction: dict[str, Any]
    ) -> dict[str, Any] | None:
        state.active_event = None
        if state.game_over or state.endless_mode:
            return None
        if state.current_turn >= int(state.config["era_meta"]["total_turns"]):
            return None
        # 1) 旧版史实事件：按年份精确抢占，保持四时代剧本节奏与既有契约
        for event in state.config.get("historical_events", []):
            if str(event["id"]) in state.fired_events:
                continue
            if int(event.get("year", 0)) == state.year:
                card = copy.deepcopy(event)
                card.setdefault("category", "historical")
                card.setdefault("source", "historical")
                state.active_event = card
                return card
        # 2) 94 事件库：由双方数值 / ML 预测 / 外交记忆确定性抽取
        policy = state.config.get("event_trigger_policy") or {}
        # crisis 通道可能带 stacking 校准；绝对阈值按同一映射换算一次（保持排序语义）。
        crisis_threshold = state.gateway.risk_threshold(
            float(policy.get("stacking_risk_threshold", 0.62)), "stacking"
        )
        crisis_risk = float(
            self._player_risk_channels(state)["crisis"]["probability"]
        )
        card = None
        try:
            card = event_engine.select_turn_event(
                state, prediction, catalog=_dynamic_event_catalog(state)
            )
        except Exception:  # pragma: no cover - 事件引擎异常绝不阻断回合推进
            logger.warning("回合事件选择失败，本回合不发放事件卡", exc_info=True)
            card = None
        if card is not None:
            card["engine_managed"] = True
            card.setdefault("source", "event_library")
            card.setdefault("category", "diplomacy")
            # 触发源标签：GMM 异常 / 危机通道抬升的回合向前端如实标注 ML 驱动
            if bool(prediction.get("is_anomaly")):
                card["source"] = "gmm_anomaly"
            elif crisis_risk >= crisis_threshold:
                card["source"] = "stacking_risk"
            state.active_event = card
            self._mark_event_fired_turn(state, card)
            return card

        # 3) 旧版动态危机池兜底（GMM 异常 / 危机通道超阈值）
        threshold = crisis_threshold
        anomaly = bool(prediction["is_anomaly"])
        cooldown = int(policy.get("dynamic_cooldown_turns", 2))
        if (
            (crisis_risk >= threshold or anomaly)
            and state.current_turn - state.dynamic_last_turn >= cooldown
        ):
            pool = state.config.get("dynamic_crisis_pool") or []
            if pool:
                fired_dynamic = [
                    event_id for event_id in state.fired_events if event_id.startswith("dyn_")
                ]
                event = copy.deepcopy(pool[len(fired_dynamic) % len(pool)])
                event["year"] = state.year
                state.active_event = event
                state.dynamic_last_turn = state.current_turn
                return state.active_event
        return None

    def _end_check(self, state: GameState, summary: list[str] | None = None) -> None:
        if state.endless_mode:
            state.crisis_turns = 0
            state.breached_metrics = []
            return
        conditions = state.config.get("victory_conditions") or {}
        minimums = conditions.get("min_state_metrics") or {}
        breached = [
            key
            for key, value in minimums.items()
            if float(state.metrics.get(key, 0.0)) < float(value)
        ]
        total_turns = int(state.config["era_meta"]["total_turns"])
        final_turn = state.current_turn >= total_turns

        if breached:
            state.crisis_turns += 1
            state.breached_metrics = breached
            specs = state.config.get("metric_specs") or {}
            names = [
                str((specs.get(k) or {}).get("title") or METRIC_CN_FALLBACK.get(k, k))
                for k in breached
            ]
            if state.crisis_turns < MAX_CRISIS_TURNS and not final_turn:
                if summary is not None:
                    summary.append(
                        f"⚠ 崩溃预警（{state.crisis_turns}/{MAX_CRISIS_TURNS} 回合）："
                        f"{'、'.join(names)}跌破存续红线，下回合若未能拉回将导致政体崩溃！"
                    )
                return
            state.victory_status = "defeat"
            reason = str(
                conditions.get("defeat_reason") or "连续两回合跌破存续红线，政体秩序崩溃"
            )
            state.game_over = True
            state.end_report = self._build_end_report(state, reason)
            return

        # 全部指标恢复红线之上，重置危机倒计时
        state.crisis_turns = 0
        state.breached_metrics = []
        if not final_turn:
            return

        targets = conditions.get("victory_min_state_metrics") or minimums
        missed = {
            key: float(value)
            for key, value in targets.items()
            if float(state.metrics.get(key, 0.0)) < float(value)
        }
        if missed:
            state.victory_status = "defeat"
            reason = str(
                conditions.get("target_miss_reason")
                or "终局指标未达时代目标，复兴功败垂成"
            )
        else:
            # 终局稳定度门限：四维指标达标但政局动荡仍会导致大业崩塌
            feature_stability = bool(
                (state.config.get("feature_flags") or {}).get("stability", False)
            )
            min_stability = state.config.get("min_stability")
            if (
                feature_stability
                and min_stability is not None
                and float(state.stability) < float(min_stability)
            ):
                state.victory_status = "defeat"
                state.game_over = True
                state.end_report = self._build_end_report(
                    state,
                    f"终局稳定度（{float(state.stability):+.2f}）低于时代门限（{float(min_stability):+.2f}），政局动荡导致大业崩塌",
                )
                return
            state.victory_status = "victory"
            reason = str(
                conditions.get("victory_reason")
                or f"坚守至{_year_label(state.year)}，四项国策指标均高于存续下限"
            )
        state.game_over = True
        state.end_report = self._build_end_report(state, reason)

    # ------------------------------------------------------------- reporting
    def _baseline_at(self, state: GameState, year: int) -> dict[str, float]:
        baseline = list(state.config.get("historical_baseline") or [])
        if not baseline:
            return {key: 0.0 for key in METRIC_KEYS}
        for point in baseline:
            if int(point.get("year", 0)) == year:
                return {key: float(point.get(key, 0.0)) for key in METRIC_KEYS}
        return {
            key: _interpolate_series(baseline, year, key, 0.0) for key in METRIC_KEYS
        }

    def _historical_diff(self, state: GameState) -> dict[str, Any]:
        baseline = self._baseline_at(state, state.year)
        diff: dict[str, Any] = {}
        for key in METRIC_KEYS:
            current = round(float(state.metrics.get(key, 0.0)), 2)
            base = round(float(baseline.get(key, 0.0)), 2)
            diff[key] = {
                "current": current,
                "baseline": base,
                "diff": round(current - base, 2),
                "pct": round((current - base) / base * 100, 2) if base else None,
            }
        return diff

    def _history_point(self, state: GameState) -> dict[str, float]:
        baseline = self._baseline_at(state, state.year)
        point: dict[str, Any] = {"year": state.year}
        for key in METRIC_KEYS:
            point[key] = round(float(state.metrics.get(key, 0.0)), 2)
            point[f"baseline_{key}"] = round(float(baseline.get(key, 0.0)), 2)
        return point

    def _build_end_report(self, state: GameState, reason: str) -> dict[str, Any]:
        baseline = self._baseline_at(state, state.year)
        counterfactual: dict[str, Any] = {}
        deviations: list[float] = []
        for key in METRIC_KEYS:
            current = round(float(state.metrics.get(key, 0.0)), 2)
            base = round(float(baseline.get(key, 0.0)), 2)
            deviation = round(current - base, 2)
            deviations.append(deviation)
            counterfactual[key] = {
                "final": current,
                "baseline": base,
                "deviation": deviation,
                "pct": round(deviation / base * 100, 2) if base else None,
            }
        avg_deviation = sum(deviations) / len(deviations) if deviations else 0.0
        scoring = state.config.get("scoring") or {}
        score = float(scoring.get("base", 40)) + avg_deviation
        if not any(flag.startswith("war_") for flag in state.flags):
            score += float((state.config.get("victory_conditions") or {}).get("bonus_no_war", 0))
        if float(state.metrics.get("diplomacy", 0.0)) >= float(baseline.get("diplomacy", 0.0)):
            score += 5
        if state.victory_status == "defeat":
            score -= 15
        score = round(_clamp(score, 0.0, 100.0), 1)
        bands = scoring.get("grade_bands") or {}
        grade = "D"
        for letter in sorted(bands, key=lambda item: -float(bands[item])):
            if score >= float(bands[letter]):
                grade = letter
                break
        badges = self._evaluate_badges(state)
        summary = (
            f"史官谨记：{_year_label(int(state.config['era_meta']['start_year']))}至"
            f"{_year_label(state.year)}，共 {state.current_turn} 回合。{reason}。"
            f"相对真实历史基线，四大指标平均偏差 {avg_deviation:+.1f}，"
            f"综合评分 {score}，评级 {grade}。"
        )
        player_series = [
            {
                "year": int(point["year"]),
                **{
                    key: round(float(point.get(key, 0.0)), 2)
                    for key in METRIC_KEYS
                },
            }
            for point in state.history_series
        ]
        historical_series = [
            {
                "year": int(point["year"]),
                **{
                    key: round(float(point.get(f"baseline_{key}", 0.0)), 2)
                    for key in METRIC_KEYS
                },
            }
            for point in state.history_series
        ]
        return {
            "reason": reason,
            "summary": summary,
            "victory_status": state.victory_status,
            "final_year": state.year,
            "turns_played": state.current_turn,
            "counterfactual": counterfactual,
            "player_series": player_series,
            "historical_series": historical_series,
            "average_deviation": round(avg_deviation, 2),
            "score": score,
            "grade": grade,
            "key_decisions": list(state.action_log[-15:]),
            "flags": list(state.flags),
            "ml_reflection": {
                "badges": badges,
                "fallback_mode": state.gateway.fallback_mode,
                "model_status": state.gateway.model_status,
            },
        }

    def _evaluate_badges(self, state: GameState) -> list[dict[str, Any]]:
        payload = state.gateway.get_xray_payload(
            state.ml_state(), state.sliders, state.neighbors
        )
        stacking = float(payload["stacking_consensus"]["war_risk"])
        cluster = state.gateway.get_cluster_assignments(
            state.ml_state(), state.sliders, state.neighbors
        )
        win_rates = [item["svm_win_rate"] for item in cluster.values()] or [0.0]
        checks = {
            "badge_stacking": stacking < 0.5,
            "badge_gmm": not payload["is_anomaly"],
            "badge_logistic": float(payload["war_risk"]) < 0.35,
            "badge_svm": max(win_rates) > 0.6,
            "badge_lda": payload["lda_projection"]["boundary_status"] == "safe",
            "badge_cart": not bool(payload.get("cart_is_crisis", False)),
            "badge_knn": bool(payload["knn_matches"]),
            "badge_kmeans": int(cluster.get(str(state.config.get("player_country")), {}).get("cluster_id", -1)) >= 0,
            "badge_mlp": float(
                payload["cabinet_predictions"].get("neural_minister", {}).get("war_risk", 1.0)
            )
            < 0.5,
            "badge_gbdt": not payload["is_anomaly"],
            "badge_nb": float(payload.get("bayes_crisis_prob", 1.0)) < 0.5,
        }
        badges = []
        for badge in state.config.get("ml_badges", []):
            badge_id = str(badge.get("id"))
            badges.append(
                {
                    "id": badge_id,
                    "label": badge.get("label", badge_id),
                    "description": badge.get("description", ""),
                    "unlocked": bool(checks.get(badge_id, False)),
                }
            )
        return badges

    # ------------------------------------------------------------------- xray
    @_locked
    def get_xray(self) -> dict[str, Any]:
        state = self._require_state()
        payload = state.gateway.get_xray_payload(
            state.ml_state(), state.sliders, state.neighbors
        )
        cluster = state.gateway.get_cluster_assignments(
            state.ml_state(), state.sliders, state.neighbors
        )
        return {
            "lda_projection": payload["lda_projection"],
            "cart_verdict": payload["cart_verdict"],
            "cart_path": payload.get("cart_path", []),
            "cart_leaf_probability": payload.get("cart_leaf_probability"),
            "cart_leaf_probability_label": payload.get("cart_leaf_probability_label"),
            "feature_ood": payload.get("feature_ood"),
            "knn_matches": payload["knn_matches"],
            "feature_importances": payload["feature_importances"],
            "cabinet_predictions": payload["cabinet_predictions"],
            "stacking_consensus": payload["stacking_consensus"],
            "gmm_anomaly_score": payload["gmm_anomaly_score"],
            "gmm_threshold": payload["gmm_threshold"],
            "is_anomaly": payload["is_anomaly"],
            "logistic_attributions": payload["logistic_attributions"],
            "bayes_crisis_prob": payload["bayes_crisis_prob"],
            "risk_channels": payload["risk_channels"],
            "war_outcome_trusted": state.gateway.war_outcome_trusted,
            "macro_reliability": state.gateway.macro_reliability,
            "history_series": list(state.history_series),
            "cluster_assignments": cluster,
            "model_status": state.gateway.metadata(),
        }

    # ------------------------------------------------------------ models guide
    @_locked
    def get_models_guide(self) -> dict[str, Any]:
        chapters: dict[int, dict[str, Any]] = {}
        status: dict[str, Any] = {}
        for era_id in ERA_ORDER:
            config = self._try_load_config(era_id)
            if config is None:
                continue
            gateway = self._gateway(era_id, config)
            status[era_id] = gateway.metadata()
            metrics_doc = gateway.metrics or {}
            era_title = str(config.get("era_meta", {}).get("title", era_id))
            for entry in config.get("models_guide", []):
                chapter = int(entry["chapter"])
                node = chapters.setdefault(
                    chapter,
                    {
                        "chapter": chapter,
                        "model_type": str(entry.get("model_type", "")),
                        "role": str(entry.get("role", "")),
                        "math_summary": str(entry.get("math_summary", "")),
                        "metrics": {},
                        "test_metrics": {},
                        "era_bindings": [],
                        "dataset_source": str(entry.get("dataset_source", "")),
                        "ccp_alpha_curve": [],
                        "ccp_alpha_curves": {},
                    },
                )
                chapter_metrics: dict[str, Any] = {}
                chapter_pills: list[dict[str, Any]] = []
                models_metrics = metrics_doc.get("models") or {}
                for key in entry.get("model_keys", []):
                    item = _resolve_metric_entry(models_metrics, key)
                    if item is None:
                        continue
                    value = (
                        item.get("metrics", item) if isinstance(item, dict) else item
                    )
                    chapter_metrics[key] = value
                    if isinstance(value, dict):
                        chapter_pills.extend(_metric_digest(key, value))
                node["metrics"][era_id] = chapter_metrics
                node["test_metrics"][era_id] = chapter_pills
                node["era_bindings"].append(
                    {
                        "era_id": era_id,
                        "era_title": era_title,
                        "model_keys": list(entry.get("model_keys", [])),
                        "model_status": gateway.model_status,
                        "fallback_mode": gateway.fallback_mode,
                        "dataset_source": entry.get("dataset_source", ""),
                    }
                )
                curve = metrics_doc.get("ccp_alpha_curve") or []
                if chapter == 4 and curve:
                    node["ccp_alpha_curves"][era_id] = curve
                    node["ccp_alpha_curve"] = curve
        ordered = [chapters[key] for key in sorted(chapters)]
        return {
            "chapters": ordered,
            "eras_catalog": [
                self._eras_catalog_entry(config)
                for config in (self._try_load_config(era_id) for era_id in ERA_ORDER)
                if config is not None
            ],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_status": status,
            "has_active_game": self.state is not None,
        }

    def _eras_catalog_entry(self, config: dict[str, Any]) -> dict[str, Any]:
        """主菜单/剧本选择页所需的四时代完整目录，无需前端硬编码。"""
        meta = config.get("era_meta") or {}
        briefing = config.get("intro_briefing") or {}
        specs = config.get("metric_specs") or {}
        gateway = self._gateway(str(config.get("era_id", "")), config)
        signature_models = list(
            dict.fromkeys(
                str(badge.get("model"))
                for badge in config.get("ml_badges", [])
                if badge.get("model")
            )
        )
        neighbors_preview: list[dict[str, Any]] = []
        for n in config.get("neighbors") or []:
            if not isinstance(n, dict):
                continue
            relation = float(n.get("initial_relation", n.get("relation", 0.0)))
            neighbors_preview.append(
                {
                    "code": str(n.get("code", "")),
                    "display_name": str(n.get("display_name", n.get("code", ""))),
                    "relation": relation,
                    "initial_relation": relation,
                    "cinc": float(n.get("cinc", 0.05)),
                }
            )
        return {
            "era_id": str(config.get("era_id", "")),
            "title": str(meta.get("title", "")),
            "subtitle": str(meta.get("subtitle", "")),
            "skin": str(meta.get("skin", "")),
            "player_country": str(config.get("player_country", "")),
            "player_country_name": str(
                config.get("player_country_name", config.get("player_country", ""))
            ),
            "start_year": int(meta.get("start_year", 0)),
            "end_year": int(meta.get("end_year", 0)),
            "total_turns": int(meta.get("total_turns", 0)),
            "flag_id": str(briefing.get("flag_id", "")),
            "difficulty": str(briefing.get("difficulty", "")),
            "short_pitch": str(briefing.get("short_pitch", "")),
            "full_story": str(briefing.get("full_story", "")),
            "objectives": dict(briefing.get("objectives") or {}),
            "ml_overview": list(briefing.get("ml_overview") or []),
            "signature_models": signature_models,
            "metric_specs": specs,
            "initial_state": {
                str(k): float(v)
                for k, v in (config.get("initial_state") or {}).items()
            },
            "player_cinc": float(config.get("player_cinc", 0.1)),
            "neighbors_preview": neighbors_preview,
            "risk_semantics": self._risk_semantics(config),
            "war_outcome_trusted": bool(gateway.war_outcome_trusted),
            "regime_summary": get_regime_summary(str(config.get("era_id", "era1_ancient"))),
        }

    # ------------------------------------------------------------- payloads
    def _active_wars_payload(self, state: GameState) -> list[dict[str, Any]]:
        wars = []
        for war in state.active_wars.values():
            item = copy.deepcopy(war)
            # [OWNER:B3] v3 §5.4：记录式战争用积分预算和谈条款目录；遗留战局沿用旧选项
            war_id = self._player_war_id_for(state, str(war.get("enemy_code", "")))
            if war_id is not None:
                item["peace_options"] = wars_module.peace_options(state, war_id)
            else:
                item["peace_options"] = self._war_peace_options(state, war)
            wars.append(item)
        return wars

    # ------------------------------------------------------------------ #
    # [OWNER:B3] v3 §5：泛化战争接线辅助方法
    # ------------------------------------------------------------------ #

    @staticmethod
    def _player_war_id_for(state: GameState, enemy_code: str) -> str | None:
        """找到与敌国 code 对应的活跃泛化战争记录 id（无记录返回 None）。"""
        player = str(state.config.get("player_country", ""))
        for _wid, war in wars_module._active_wars(state):
            side = wars_module.player_war_side(war, player)
            if side is None:
                continue
            if enemy_code in wars_module.side_codes(war, wars_module.other_side(side)):
                return str(war.get("war_id"))
        return None

    def _war_record_backed(self, state: GameState, enemy_code: str) -> bool:
        return self._player_war_id_for(state, enemy_code) is not None

    def _sync_legacy_territory_occupation(self, state: GameState, war: dict[str, Any]) -> None:
        """把记录式战争的战分/前线快照同步到领土地图标记（省级占领由 wars 模块负责）。

        领土占领是**累积**的：达到阈值即占领，直到战争结束才由
        `_clear_war_occupation` / `wars.end_war` 释放。旧实现每回合按当前战分
        重新判定，战分一旦回落就把已占领领土 pop 掉，导致地图上「占了又丢」。
        """
        player_code = str(state.config.get("player_country"))
        enemy_code = str(war.get("enemy_code", ""))
        ws = float(war.get("warscore", 0.0) or 0.0)
        fl = float(war.get("frontline", ws) or 0.0)
        e_sup = float(war.get("enemy_supply", 80.0) or 80.0)
        turns = int(war.get("turns_at_turn", war.get("turns_at_war", 0)) or 0)
        win_rate = float(war.get("svm_win_rate", 0.5) or 0.5)
        is_super = war.get("strategic_depth") == "superpower"
        allies = list(war.get("allies_called") or [])
        contested = [str(t) for t in (war.get("contested_territories") or [])]

        # 三级渐进占领（与旧 _sync_war_occupation 领土部分一致），但只增不减
        if ws >= 25.0 and fl >= 20.0:
            if contested:
                state.occupied_territories[contested[0]] = player_code
            if ws >= 50.0 and fl >= 40.0 and e_sup <= 55.0:
                for c in contested:
                    state.occupied_territories[c] = player_code

            can_occupy_homeland = (
                (ws >= 90.0 and fl >= 80.0 and e_sup <= 25.0 and turns >= 4 and (bool(allies) or win_rate >= 0.55))
                if is_super
                else (ws >= 80.0 and fl >= 70.0 and e_sup <= 35.0 and turns >= 3)
            )
            if can_occupy_homeland:
                state.occupied_territories[enemy_code] = player_code
        elif ws <= -25.0 and fl <= -20.0:
            # 敌方反攻：同样累积，不因单回合回升而归还
            for c in contested:
                state.occupied_territories[c] = enemy_code
            if ws <= -55.0 and fl <= -45.0:
                state.occupied_territories[player_code] = enemy_code
        # 中间区间（-25 < ws < 25）不改变已有占领；释放只发生在战争结束时。

    _WAR_STANCE_DRAIN: dict[str, tuple[float, float]] = {
        # stance: (economy_delta, military_delta)
        "offensive": (-1.6, -1.0),
        "flank": (-1.2, -0.6),
        "balanced": (-0.8, -0.4),
        "defensive": (-0.4, -0.2),
    }

    def _apply_player_war_drain(self, state: GameState, war: dict[str, Any], diff_mult: float) -> None:
        """记录式玩家战争的国库消耗（旧 _resolve_active_wars 的立场消耗表，v3 接线保留）。"""
        stance = str(war.get("stance") or "balanced")
        enemy_stance = str(war.get("enemy_stance") or "counter_offensive")
        svm = float(war.get("svm_win_rate", 0.5) or 0.5)
        e_drain, m_drain = self._WAR_STANCE_DRAIN.get(stance, self._WAR_STANCE_DRAIN["balanced"])
        if enemy_stance == "counter_offensive" and svm < 0.5:
            m_drain += 0.8
        if enemy_stance == "attrition_raid":
            e_drain += 1.0
        if war.get("mobilized"):
            e_drain += 1.0
        if war.get("guerrilla_active"):
            m_drain -= 0.3
        metrics = state.metrics
        metrics["economy"] = round(_clamp(float(metrics.get("economy", 50.0)) + e_drain * diff_mult, 0.0, 100.0), 3)
        metrics["military"] = round(_clamp(float(metrics.get("military", 50.0)) + m_drain * diff_mult, 0.0, 100.0), 3)
        if float(war.get("war_exhaustion", 0.0) or 0.0) >= 30.0 or float(war.get("player_morale", 78.0) or 78.0) <= 30.0:
            metrics["society"] = round(_clamp(float(metrics.get("society", 50.0)) - 1.5 * diff_mult, 0.0, 100.0), 3)

    def _check_war_collapse(self, state: GameState, summary: list[str], dispatches: list[dict[str, Any]]) -> None:
        """战分 ≤ -100% 的记录式玩家战争：全线溃败，立即败亡（保留旧语义）。"""
        if state.game_over:
            return
        player = str(state.config.get("player_country", ""))
        for _wid, war in wars_module._active_wars(state):
            side = wars_module.player_war_side(war, player)
            if side is None:
                continue
            ws = wars_module.side_mean(war, "warscore", side, 0.0)
            if ws > -100.0:
                continue
            enemies = wars_module.side_codes(war, wars_module.other_side(side))
            enemy_code = enemies[0] if enemies else ""
            enemy_name = str(state.countries.get(enemy_code, {}).get("display_name") or enemy_code)
            state.game_over = True
            state.victory_status = "defeat"
            state.end_report = {
                "reason": "war_total_collapse",
                "war_id": str(war.get("war_id")),
                "enemy": enemy_code,
            }
            summary.append(f"{enemy_name}全线突破，我军溃败，政权崩解（战分 {ws:.0f}%）。")
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=enemy_code,
                actor_name=enemy_name,
                kind="war",
                title="【总溃败】全线崩溃，政权覆灭",
                detail=f"综合战分跌至 {ws:.0f}%，无力回天。",
                model_driver="RBF SVM",
            )
            return

    @staticmethod
    def _stash_player_truce(state: GameState) -> tuple[Any, int]:
        """临时清零玩家自身的合成停战（互不侵犯条约投影），返回备份供恢复。"""
        polity = state.polities.get(str(state.config.get("player_country", "")))
        backup = int(polity.get("truce_until_turn") or 0) if isinstance(polity, dict) else 0
        if isinstance(polity, dict):
            polity["truce_until_turn"] = 0
        return polity, backup

    @staticmethod
    def _restore_player_truce(state: GameState, backup: tuple[Any, int]) -> None:
        polity, value = backup
        if isinstance(polity, dict):
            polity["truce_until_turn"] = int(value)

    def _mirror_compat_to_record(self, state: GameState, war: dict[str, Any]) -> None:
        """把兼容投影（旧 active_wars 条目）上的战时改动同步回泛化战争记录。

        战术姿态 / 士气 / 敌补给 / 厌战 / 总动员 / 游击 / 盟友参战全部回写，
        保证下一回合 ``wars.step_wars`` 推演时读到最新态势。
        """
        war_id = self._player_war_id_for(state, str(war.get("enemy_code", "")))
        if war_id is None:
            return
        record = wars_module.get_war(state, war_id)
        if record is None:
            return
        player = str(state.config.get("player_country"))
        side = wars_module.player_war_side(record, player)
        if side is None:
            return
        enemy_side = wars_module.other_side(side)
        fl = _clamp(float(war.get("frontline", 0.0) or 0.0), -100.0, 100.0)
        wars_module._set_side(record, "frontline", side, round(fl, 1))
        wars_module._set_side(record, "frontline", enemy_side, round(-fl, 1))
        wars_module._set_side(
            record, "morale", side, float(war.get("player_morale", 78.0) or 78.0)
        )
        wars_module._set_side(
            record, "war_exhaustion", side, float(war.get("war_exhaustion", 5.0) or 5.0)
        )
        wars_module._set_side(
            record, "supply", enemy_side, float(war.get("enemy_supply", 80.0) or 80.0)
        )
        record.setdefault("stance", {})[player] = str(war.get("stance") or "balanced")
        if war.get("guerrilla_active"):
            record.setdefault("guerrilla", {})[player] = True
        if war.get("mobilized"):
            record.setdefault("mobilized", {})[player] = True
        # 盟友入编（免点数：外交点已由 war_call_ally 路径结算）
        for ally in war.get("allies_called") or []:
            ally_code = str(ally)
            if not ally_code or ally_code == player:
                continue
            if wars_module.war_side_of(record, ally_code) is None:
                members = record.setdefault(side, [])
                if ally_code not in members:
                    members.append(ally_code)
                record.setdefault("stance", {})[ally_code] = "balanced"
                record.setdefault("mobilized", {})[ally_code] = False
                record.setdefault("war_exhaustion", {})[ally_code] = 5.0
                record.setdefault("morale", {})[ally_code] = 78.0
                record.setdefault("supply", {})[ally_code] = 82.0
        svm = float(war.get("svm_win_rate", 0.5) or 0.5)
        record.setdefault("svm_win_rate", {})[player] = round(svm, 4)
        enemy_codes = wars_module.side_codes(record, enemy_side)
        for ec in enemy_codes:
            record["svm_win_rate"][ec] = round(1.0 - svm, 4)
        if enemy_codes:
            wars_module.recalc_warscore(record, wars_module.capital_map(state))

    def _act_war_intervention(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        action: str,
        *,
        code: str,
        cost: int,
        outcome: dict[str, Any],
    ) -> dict[str, Any]:
        """加入战争 / 调停（契约 §5.2）：规则拒绝返回 success=False 且不扣外交点。"""
        player = str(state.config.get("player_country"))
        action_label = "加入战争" if action == "join_war" else "调停"

        def _fail(message: str) -> dict[str, Any]:
            state.world_dispatches = []
            state.map_states = self._build_map_states(state)
            return self._diplomacy_payload(
                state,
                neighbor,
                success=False,
                svm_win_rate=float(outcome["attacker_win_rate"]),
                message=message,
                war_result=None,
                dispatches=[],
            )

        target_war_id: str | None = None
        target_side: str | None = None
        for _wid, war in wars_module._active_wars(state):
            if wars_module.war_side_of(war, player) is not None:
                continue
            side = wars_module.war_side_of(war, code)
            if side is None:
                continue
            target_war_id = str(war.get("war_id"))
            target_side = side
            break
        if target_war_id is None:
            return _fail(
                f"当前没有 {neighbor['display_name']} 参战、且我方未卷入的战争可执行「{action_label}」。"
            )

        dispatches: list[dict[str, Any]] = []
        if action == "join_war":
            result = wars_module.join_war(
                state, target_war_id, target_side or "attackers", player, dispatches=dispatches
            )
            if not result.get("ok", False):
                reason = str(result.get("reason") or "rejected")
                reason_messages = {
                    "no_active_war": "该战争已结束",
                    "already_involved": "我方已卷入该战争",
                    "non_territorial": "非领土组织无法参战",
                    "truce": f"我方与交战方的停战期尚未结束（至第 {self._truce_until_turn(state, player)} 回合）",
                    "relation_gate": (
                        f"与阵营领袖关系不足（需 ≥ {result.get('required', 40):.0f}，"
                        f"当前 {float(result.get('relation', 0.0)):+.0f}，或先缔结同盟）"
                    ),
                    "insufficient_diplomacy_points": (
                        f"外交点数不足：需要 {result.get('cost', 2)}，剩余 {result.get('diplomacy_points', 0)}"
                    ),
                }
                return _fail(
                    f"无法执行「{action_label}」：{reason_messages.get(reason, reason)}（未扣除外交点）。"
                )
            message = str(
                (result.get("dispatch") or {}).get("detail")
                or f"已加入「{(wars_module.get_war(state, target_war_id) or {}).get('name', '')}」战争。"
            )
        else:
            result = wars_module.mediate(state, target_war_id, dispatches=dispatches)
            if not result.get("success", False):
                if str(result.get("reason")) == "refused":
                    message = (
                        f"调停「{(wars_module.get_war(state, target_war_id) or {}).get('name', '')}」被拒"
                        f"（成功概率 {float(result.get('p_success', 0.0)) * 100:.0f}%），"
                        f"外交点 -{result.get('cost', 2)}、声誉 -{result.get('reputation_cost', 5):.0f}，战事继续。"
                    )
                else:
                    reason = str(result.get("reason") or "rejected")
                    reason_messages = {
                        "no_active_war": "该战争已结束",
                        "insufficient_diplomacy_points": (
                            f"外交点数不足：需要 {result.get('cost', 2)}，剩余 {result.get('diplomacy_points', 0)}"
                        ),
                    }
                    return _fail(
                        f"无法执行「{action_label}」：{reason_messages.get(reason, reason)}（未扣除外交点）。"
                    )
            else:
                message = (
                    f"调停成功：双方接受白色和平并停战至第 {result.get('truce_until_turn', 0)} 回合"
                    f"（外交点 -{result.get('cost', 2)}，声誉 -{result.get('reputation_cost', 5):.0f}）。"
                )
        wars_module.sync_player_active_wars(state)
        state.world_dispatches = list(dispatches)
        state.action_log.append(f"{_year_label(state.year)}{message}")
        state.map_states = self._build_map_states(state)
        return self._diplomacy_payload(
            state,
            neighbor,
            success=True,
            svm_win_rate=float(outcome["attacker_win_rate"]),
            message=message,
            war_result=None,
            dispatches=dispatches,
        )

    # ------------------------------------------------------------------ #
    # [OWNER:B3] v3 §3.1 / §4：政体注册表查询与属国 / 殖民地动作端点
    # ------------------------------------------------------------------ #

    @_locked
    def get_polities(self) -> dict[str, Any]:
        """政体注册表全景（契约 §3.1）：缺字段的政体一律回退默认值，不抛 500。"""
        state = self._require_state()
        self._sync_countries_state(state)
        player = str(state.config.get("player_country", ""))
        polities: list[dict[str, Any]] = []
        for code, polity in state.polities.items():
            code_s = str(code)
            entry = state.countries.get(code_s) or {}
            neighbor = next(
                (n for n in state.neighbors if str(n["code"]) == code_s), None
            )
            war = state.active_wars.get(code_s)
            metrics = dict(polity.get("metrics") or {})
            sovereign_of = [
                str(s)
                for s, sub in state.subjects.items()
                if str(sub.get("overlord") or "") == code_s
            ]
            subject_type = next(
                (
                    str(sub.get("subject_type") or "vassal")
                    for s, sub in state.subjects.items()
                    if str(sub.get("overlord") or "") == code_s
                ),
                None,
            )
            colonies = [
                str(cid)
                for cid, col in state.colonies.items()
                if str(col.get("owner") or "") == code_s
            ]
            treaties = [
                copy.deepcopy(t)
                for t in state.treaties
                if isinstance(t, dict) and code_s in {str(v) for v in t.values()}
            ]
            polities.append(
                {
                    "code": code_s,
                    "name": str(polity.get("name") or entry.get("name") or code_s),
                    "display_name": str(
                        polity.get("display_name") or entry.get("display_name") or code_s
                    ),
                    "kind": str(polity.get("kind") or "country"),
                    "tier": polity.get("tier"),
                    "is_player": bool(polity.get("is_player")),
                    "is_territorial": bool(polity_registry.is_territorial(polity)),
                    "status_to_player": str(
                        neighbor.get("status") if neighbor else ("at_war" if war else "unknown")
                    ),
                    "relation_to_player": round(
                        float(neighbor.get("relation", 0.0)) if neighbor else (
                            float(get_relation(state.relations, player, code_s, default=0.0))
                        ),
                        2,
                    ),
                    "truce_until_turn": int(
                        neighbor.get("truce_until_turn", 0) or 0
                    ) if neighbor else int(self._truce_until_turn(state, code_s) or 0),
                    # `state.neighbors` 只含**领土**政体；非领土组织（era4 的 IMF / EUU）
                    # 与聚合体不在其中，`neighbor` 为 None。旧实现直接在 `war_risk` /
                    # `svm_win_rate` 上调 `neighbor.get(...)`，era4 的
                    # `GET /api/polities` 因此稳定 500。
                    "war_risk": round(
                        float((neighbor or {}).get("war_risk", 0.5) or 0.5), 3
                    ),
                    "svm_win_rate": round(
                        float((neighbor or {}).get("svm_win_rate", 0.5) or 0.5), 4
                    ),
                    "centroid": list(
                        polity.get("centroid") or (neighbor or {}).get("centroid") or [0.0, 0.0]
                    ),
                    "provinces": [str(p) for p in (polity.get("provinces") or [])],
                    "cinc": round(float(metrics.get("cinc", entry.get("cinc", 0.05)) or 0.05), 4),
                    "metrics": metrics,
                    "standing_army": entry.get("standing_army"),
                    "manpower_pool": entry.get("manpower_pool"),
                    "sovereign_of": sovereign_of,
                    "subject_type": subject_type,
                    "colonies": colonies,
                    "treaties": treaties,
                    "at_war_with_player": war is not None,
                    "action_availability": dict(
                        (neighbor or {}).get("action_availability") or {}
                    ),
                }
            )
        return {
            "player_country": player,
            "diplomacy_points": int(state.diplomacy_points),
            "reputation": round(float(state.reputation), 2),
            "polities": polities,
            "wars": wars_module.serialize_wars(state),
            "subjects": subjects_module.serialize_subjects(state),
            "colonies": subjects_module.serialize_colonies(state),
        }

    @_locked
    def get_polity_detail(self, code: str) -> dict[str, Any]:
        """单政体详情（契约 §3.1）；未知政体抛 404。"""
        overview = self.get_polities()
        code_s = str(code).strip().upper()
        matched = next(
            (p for p in overview["polities"] if str(p["code"]).upper() == code_s), None
        )
        if matched is None:
            raise EngineError(f"未知政体：{code}", 404)
        state = self._require_state()
        player = str(state.config.get("player_country", ""))
        relations: dict[str, float] = {}
        if player != matched["code"]:
            relations[player] = float(matched["relation_to_player"])
        for other in state.polities:
            other_s = str(other)
            if other_s == matched["code"]:
                continue
            relations[other_s] = round(
                float(get_relation(state.relations, matched["code"], other_s, default=0.0)), 2
            )
        wars_out = [
            w for w in overview["wars"]
            if matched["code"] in (w.get("attackers") or []) or matched["code"] in (w.get("defenders") or [])
        ]
        return {
            "code": matched["code"],
            "polity": matched,
            "relations": relations,
            "treaties": list(matched.get("treaties") or []),
            "action_availability": dict(matched.get("action_availability") or {}),
            "wars": wars_out,
            "subjects": [
                s for s in overview["subjects"]
                if str(s.get("overlord") or "") == matched["code"]
            ],
            "colonies": [
                c for c in overview["colonies"]
                if str(c.get("owner") or "") == matched["code"]
            ],
        }

    @_locked
    def act_subject_action(
        self, code: str, action: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """属国动作（契约 §4.1）：失败不改 state，返回 success=False。"""
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法继续属国动作", 409)
        result = subjects_module.act_subject(state, str(code), str(action), params)
        if result.get("success"):
            # 属国归属变更会改 `polities` / `countries` / `neighbors` / `map_states`，
            # 必须当场重建，否则前端地图与外交可用性会滞后一回合。
            self._sync_polities(state)
            self._sync_countries_state(state)
            state.map_states = self._build_map_states(state)
        return {
            "success": bool(result.get("success")),
            "message": str(result.get("message") or ""),
            "error_code": str(result.get("error_code") or ""),
            "applied": dict(result.get("applied") or {}),
            "subjects": subjects_module.serialize_subjects(state),
            "colonies": subjects_module.serialize_colonies(state),
            "diplomacy_points": int(state.diplomacy_points),
            "subject_income": subjects_module.subject_income(state),
        }

    @_locked
    def act_colony_action(
        self, colony_id: str, action: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """殖民地动作（契约 §4.2）：失败不改 state，返回 success=False。"""
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法继续殖民地动作", 409)
        result = subjects_module.act_colony(state, str(colony_id), str(action), params)
        if result.get("success"):
            # `cede_colony` 会改写省份 owner/controller，必须同步全部派生视图。
            self._sync_polities(state)
            self._sync_countries_state(state)
            state.map_states = self._build_map_states(state)
        return {
            "success": bool(result.get("success")),
            "message": str(result.get("message") or ""),
            "error_code": str(result.get("error_code") or ""),
            "applied": dict(result.get("applied") or {}),
            "subjects": subjects_module.serialize_subjects(state),
            "colonies": subjects_module.serialize_colonies(state),
            "diplomacy_points": int(state.diplomacy_points),
            "subject_income": subjects_module.subject_income(state),
        }

    def _minor_states_payload(self, state: GameState) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for code, minor in state.minor_states.items():
            out[code] = {
                "code": str(minor["code"]),
                "name": str(minor["name"]),
                "display_name": str(minor["display_name"]),
                "centroid": list(minor.get("centroid") or [0.0, 0.0]),
                "military_strength": float(minor.get("military_strength", 0.03)),
                "resistance_will": round(float(minor.get("resistance_will", 65.0)), 1),
                "inclination": round(float(minor.get("inclination", 0.0)), 1),
                "stance": str(minor.get("stance", "independent")),
                "guaranteed_by_player": bool(minor.get("guaranteed_by_player", False)),
                "trade_charter": bool(minor.get("trade_charter", False)),
                "sphere_owner": minor.get("sphere_owner"),
                "sphere_owner_name": minor.get("sphere_owner_name"),
                "aggressor_code": minor.get("aggressor_code"),
                "aggressor_name": minor.get("aggressor_name"),
                "defense_progress": round(float(minor.get("defense_progress", 0.0)), 1),
                "pressure_turns": int(minor.get("pressure_turns", 0)),
                "defense_turns": int(minor.get("defense_turns", 0)),
                "cluster_id": int(minor.get("cluster_id", -1)),
                "cluster_label": str(minor.get("cluster_label", "")),
                "war_risk": round(float(minor.get("war_risk", 0.16)), 4),
                "action_availability": copy.deepcopy(minor.get("action_availability") or {}),
            }
        return out

    def _crisis_countdown_payload(self, state: GameState) -> dict[str, Any]:
        return {
            "active": state.crisis_turns > 0 and not state.game_over,
            "turns_below": state.crisis_turns,
            "max_turns": MAX_CRISIS_TURNS,
            "breached_metrics": list(state.breached_metrics),
        }

    def _neighbors_payload(self, state: GameState) -> list[dict[str, Any]]:
        return [
            {
                "code": str(neighbor["code"]),
                "name": str(neighbor["name"]),
                "display_name": str(neighbor["display_name"]),
                "relation": round(float(neighbor["relation"]), 2),
                "cinc": float(neighbor["cinc"]),
                "war_risk": round(float(neighbor["war_risk"]), 4),
                "war_onset_risk": round(float(neighbor.get("war_onset_risk", 0.0)), 4),
                "crisis_risk": round(float(neighbor.get("crisis_risk", 0.0)), 4),
                "diplomacy_status": str(neighbor["diplomacy_status"]),
                "historical_relations": list(neighbor.get("historical_relations") or []),
                "status": str(neighbor.get("status", "active")),
                "action_availability": copy.deepcopy(neighbor.get("action_availability") or {}),
            }
            for neighbor in state.neighbors
        ]

    def _era_meta_payload(self, config: dict[str, Any]) -> dict[str, Any]:
        meta = dict(config["era_meta"])
        specs = dict(config.get("metric_specs") or {})
        briefing = dict(config.get("intro_briefing") or {})
        meta["slider_defs"] = list(config.get("sliders", []))
        meta["feature_labels"] = dict(config.get("feature_labels") or {})
        meta["feature_names"] = list(config.get("feature_names") or [])
        meta["diplomacy_actions"] = dict(config.get("diplomacy_actions") or {})
        meta["ml_badges"] = list(config.get("ml_badges") or [])
        meta["player_country_name"] = str(
            config.get("player_country_name", config.get("player_country", ""))
        )
        meta["metric_specs"] = specs
        meta["intro_briefing"] = briefing
        meta["flag_id"] = str(briefing.get("flag_id", ""))
        meta["defeat_thresholds"] = {
            key: spec.get("defeat_threshold") for key, spec in specs.items()
        }
        meta["victory_thresholds"] = {
            key: spec.get("victory_threshold") for key, spec in specs.items()
        }
        meta["risk_semantics"] = self._risk_semantics(config)
        return meta

    @staticmethod
    def _risk_semantics(config: dict[str, Any]) -> str:
        """war_risk 的语义标签：era3 是真实开战概率，其余时代是危机压力指数。"""
        return str(
            config.get("risk_semantics")
            or (
                "war_onset"
                if config.get("era_id") == "era3_imperial"
                else "crisis"
            )
        )

    def _start_payload(self, state: GameState) -> dict[str, Any]:
        config = state.config
        self._sync_countries_state(state)
        return {
            "current_turn": state.current_turn,
            "year": state.year,
            "player_country": str(config.get("player_country")),
            "state_metrics": dict(state.metrics),
            "budget_limit": state.budget_limit,
            "diplomacy_points": state.diplomacy_points,
            "neighbors": self._neighbors_payload(state),
            "map_geojson_url": str(config["era_meta"]["map_geojson_url"]),
            "era_id": state.era_id,
            "difficulty": state.difficulty,
            "era_meta": self._era_meta_payload(config),
            "map_states": state.map_states,
            "history_series": list(state.history_series),
            "active_event": state.active_event,
            "model_status": state.gateway.metadata(),
            "victory_status": state.victory_status,
            "current_sliders": dict(state.sliders),
            "diplomacy_availability": state.diplomacy_availability,
            "active_wars": self._active_wars_payload(state),
            "world_dispatches": [],
            "territory_overrides": copy.deepcopy(state.territory_overrides),
            "minor_states": self._minor_states_payload(state),
            "crisis_countdown": self._crisis_countdown_payload(state),
            "regime_state": copy.deepcopy(state.regime_state),
            **self._v2_payload(state),
        }
