"""通用跨时代状态机：完全由 era_config + ModelGateway 驱动，无时代分支。"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .inference import METRIC_KEYS, ModelGateway
from .paths import get_resource_path

ERA_ORDER = ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")
VALID_DIFFICULTIES = ("standard", "hardcore")
MAX_CRISIS_TURNS = 2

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
PEACE_ACTIONS = (
    "improve_relations",
    "alliance",
    "trade_pact",
    "non_aggression_pact",
    "deterrence",
    "declare_war",
)
WARTIME_ACTIONS: dict[str, dict[str, Any]] = {
    "war_offensive": {"label": "全面总攻", "cost": 1},
    "war_defensive": {"label": "纵深防御", "cost": 1},
    "war_blockade": {"label": "破交封锁", "cost": 1},
    "sue_peace": {"label": "停战和谈", "cost": 1},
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


class EngineError(Exception):
    """可映射为 HTTP 状态码的引擎错误。"""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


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
    map_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    history_series: list[dict[str, Any]] = field(default_factory=list)
    active_event: dict[str, Any] | None = None
    fired_events: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    action_log: list[str] = field(default_factory=list)
    game_over: bool = False
    victory_status: str = "ongoing"
    end_report: dict[str, Any] | None = None
    dynamic_last_turn: int = -10
    last_turn_summary: list[str] = field(default_factory=list)
    active_wars: dict[str, dict[str, Any]] = field(default_factory=dict)
    territory_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    occupied_territories: dict[str, str] = field(default_factory=dict)
    world_dispatches: list[dict[str, Any]] = field(default_factory=list)
    dispatch_seq: int = 0
    crisis_turns: int = 0
    breached_metrics: list[str] = field(default_factory=list)
    diplomacy_availability: dict[str, dict[str, Any]] = field(default_factory=dict)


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
        self._configs: dict[str, dict[str, Any]] = {}
        self._gateways: dict[str, ModelGateway] = {}
        self._map_features_cache: dict[str, dict[str, dict[str, Any]]] = {}

    # --------------------------------------------------------------- config io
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

    def start_era(self, era_id: str, difficulty: str = "standard") -> dict[str, Any]:
        if era_id not in ERA_ORDER:
            raise EngineError(f"未知时代：{era_id}", 404)
        if difficulty not in VALID_DIFFICULTIES:
            raise EngineError(f"不支持的难度：{difficulty}", 400)
        config = self.load_era_config(era_id)
        gateway = self._gateway(era_id, config)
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
            diplomacy_points=int(config.get("diplomacy_points_per_turn", 3)),
            neighbors=neighbors,
            difficulty=difficulty,
        )
        state.map_states = self._build_map_states(state)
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
                    index = {}
        self._map_features_cache[state.era_id] = index
        return index

    def _territory_display_name(self, state: GameState, code: str) -> str:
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
        bilateral = state.gateway.predict_war_risk(
            state.metrics, state.sliders, [neighbor], target=neighbor
        )["probability"]
        global_risk = state.gateway.predict_war_risk(
            state.metrics, state.sliders, state.neighbors, target=neighbor
        )["probability"]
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

    def _neighbor_cluster(
        self,
        state: GameState,
        neighbor: dict[str, Any],
        index: int,
        base_assignment: dict[str, Any],
    ) -> dict[str, Any]:
        """用真实 KMeans 为每个邻国计算流派簇，体现各国发展路线差异。"""
        player_cinc = max(0.01, float(state.config.get("player_cinc", 0.1)))
        rel_cinc = float(neighbor.get("cinc", 0.05)) / player_cinc
        rel = float(neighbor.get("relation", 0.0))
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
            return merged
        except Exception:
            return dict(base_assignment)

    def _compute_diplomacy_availability(
        self,
        state: GameState,
        player_cluster_id: int,
        neighbor_clusters: dict[str, int],
        svm_rates: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        """EU4 风格硬关系门槛 + 4 源 ML（relation / Logistic / RBF SVM / KMeans）接受度拆解。"""
        all_avail: dict[str, dict[str, Any]] = {}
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
                            "label": f"RBF SVM 实力威慑（胜率 {svm_win * 100:.0f}%）",
                            "delta": svm_delta,
                            "source": "RBF SVM",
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
                    avail[action] = {
                        "allowed": allowed,
                        "gate_reason": gate_reason,
                        "acceptance_score": score,
                        "will_accept": bool(allowed and score >= 0),
                        "breakdown": breakdown,
                    }
                elif action == "declare_war":
                    avail[action] = {
                        "allowed": not at_war,
                        "gate_reason": "已在交战状态" if at_war else None,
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

            # 4 项战时指挥动作
            war = state.active_wars.get(code)
            for w_action in WARTIME_ACTIONS:
                if not at_war or war is None:
                    avail[w_action] = {
                        "allowed": False,
                        "gate_reason": "仅限交战状态下使用",
                        "acceptance_score": None,
                        "will_accept": None,
                        "breakdown": [],
                    }
                elif w_action == "sue_peace":
                    ws = float(war["warscore"])
                    turns_w = int(war["turns_at_war"])
                    exh = float(war["war_exhaustion"])
                    can_peace = ws >= 55.0 or ws <= -45.0 or turns_w >= 2 or ws >= 15.0
                    ws_delta = int(round(ws * 0.6))
                    turn_delta = turns_w * 8 - 10
                    svm_delta = int(round((svm_win - 0.5) * 20.0))
                    peace_breakdown = [
                        {"label": f"战场分数（{ws:+.0f}%）", "delta": ws_delta, "source": "RBF SVM"},
                        {"label": f"交战时长与厌战（{turns_w}回合/{exh:.0f}%）", "delta": turn_delta, "source": "relation"},
                        {"label": f"RBF SVM 局势评估（{svm_win * 100:.0f}%）", "delta": svm_delta, "source": "RBF SVM"},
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

        state.diplomacy_availability = all_avail
        return all_avail

    # -------------------------------------------------------------- map states
    def _build_map_states(self, state: GameState) -> dict[str, dict[str, Any]]:
        gateway = state.gateway
        config = state.config
        assignments = gateway.get_cluster_assignments(
            state.metrics, state.sliders, state.neighbors
        )
        player_code = str(config.get("player_country", "PLAYER"))
        risks = {
            str(neighbor["code"]): self._neighbor_war_risk(state, neighbor)
            for neighbor in state.neighbors
        }
        svm_rates: dict[str, float] = {}
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            neighbor["war_risk"] = risks[code]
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
        for polity in config.get("background_polities", []):
            code = str(polity.get("code"))
            override = state.territory_overrides.get(code)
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
                "centroid": list(polity.get("centroid", [0.0, 0.0])),
                "war_risk": 0.0,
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
        dynamic_codes = set(state.territory_overrides.keys()) | set(state.occupied_territories.keys())
        for code in sorted(dynamic_codes):
            if code in map_states:
                continue
            override = state.territory_overrides.get(code)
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

        self._compute_diplomacy_availability(state, player_cluster_id, neighbor_clusters, svm_rates)
        return map_states

    # ------------------------------------------------- effective macro step
    def _compute_effective_deltas(
        self,
        state: GameState,
        sliders: dict[str, float],
        prediction: dict[str, Any],
    ) -> dict[str, float]:
        """融合真实 macro_regressor、滑块施政杠杆、历史逆风、外交红利与 Stacking 风险拖累。"""
        ml_deltas = state.gateway.predict_macro_step(state.metrics, sliders, state.neighbors)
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

        # 玩家吞并领土的战利品红利
        player_code = str(state.config.get("player_country"))
        owned_extras = sum(
            1 for ov in state.territory_overrides.values() if ov.get("owner") == player_code
        )
        if owned_extras:
            dividends["economy"] += 0.6 * owned_extras
            dividends["military"] += 0.4 * owned_extras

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
        return combined

    # --------------------------------------------------------------- preview
    def preview_turn(self, era_id: str, sliders: dict[str, Any]) -> dict[str, Any]:
        state = self._require_state(era_id)
        merged, used, valid, breakdown = self._validate_sliders(state, sliders)
        prediction = state.gateway.predict_cabinet_and_stacking(
            state.metrics, merged, state.neighbors
        )
        deltas = self._compute_effective_deltas(state, merged, prediction)
        penalty = state.config.get("anomaly_penalty") or {}
        return {
            "cabinet_predictions": prediction["cabinet_predictions"],
            "stacking_consensus": prediction["stacking_consensus"],
            "gmm_anomaly_score": prediction["gmm_anomaly_score"],
            "is_anomaly": prediction["is_anomaly"],
            "budget_used": used,
            "budget_limit": state.budget_limit,
            "budget_valid": valid,
            "budget_breakdown": breakdown,
            "gmm_threshold": prediction["gmm_threshold"],
            "gmm_penalty_warning": penalty.get("message") if prediction["is_anomaly"] else None,
            "projected_deltas": deltas,
            "bayes_crisis_prob": prediction["bayes_crisis_prob"],
            "model_status": state.gateway.metadata(),
        }

    # ------------------------------------------------------------- diplomacy
    def _select_contested_territories(self, state: GameState, enemy_code: str) -> list[str]:
        expand_map = state.config.get("expandable_territories") or {}
        player_code = str(state.config.get("player_country"))
        candidates: list[str] = []
        # 优先选择敌国已吞并或其势力范围内的真实地图小国
        for code, ov in state.territory_overrides.items():
            if ov.get("owner") == enemy_code and code not in candidates:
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
        neighbor["relation"] = -100.0
        neighbor["status"] = "at_war"
        neighbor["diplomacy_status"] = "交战"
        win_rate = float(outcome["attacker_win_rate"])
        contested = self._select_contested_territories(state, code)
        initial_ws = round(_clamp((win_rate - 0.5) * 18.0, -20.0, 20.0), 1)
        war = {
            "enemy_code": code,
            "enemy_name": str(neighbor["display_name"]),
            "warscore": initial_ws,
            "turns_at_war": 0,
            "war_exhaustion": 5.0,
            "stance": "balanced",
            "svm_win_rate": round(win_rate, 4),
            "initiated_by": initiated_by,
            "contested_territories": contested,
        }
        state.active_wars[code] = war
        if f"war_{code}" not in state.flags:
            state.flags.append(f"war_{code}")
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))
        if initiated_by == "player":
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=player_code,
                actor_name=player_name,
                kind="war",
                title=f"{player_name}向{neighbor['display_name']}正式宣战",
                detail=f"RBF SVM 评估首轮战局胜率 {win_rate * 100:.0f}%，双方围绕前线进入多回合动态战局。",
                model_driver="RBF SVM",
            )
        else:
            self._emit_dispatch(
                state,
                dispatches,
                actor_code=code,
                actor_name=str(neighbor["display_name"]),
                kind="war",
                title=f"{neighbor['display_name']}主动向我国宣战！",
                detail=f"Logistic 判定敌意突破红线（风险 {float(neighbor.get('war_risk', 0.8)) * 100:.0f}%），{neighbor['display_name']}越境进攻！",
                model_driver="Logistic",
            )
        return war

    def act_diplomacy(self, target_country: str, action: str) -> dict[str, Any]:
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法继续外交动作", 409)
        neighbor = next(
            (n for n in state.neighbors if str(n["code"]) == str(target_country)), None
        )
        if neighbor is None:
            raise EngineError(f"未知外交对象：{target_country}", 404)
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
        outcome = state.gateway.predict_war_outcome(
            self._strength(state, float(state.config.get("player_cinc", 0.1))),
            self._strength(state, float(neighbor.get("cinc", 0.05))),
        )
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
        if action == "sue_peace" and not avail.get("will_accept", False):
            return self._diplomacy_payload(
                state,
                neighbor,
                success=False,
                svm_win_rate=float(outcome["attacker_win_rate"]),
                message=(
                    f"{neighbor['display_name']} 拒绝停战和谈：需交战满 2 回合或战争分数 ≥ +15%"
                    "（大胜割地需 ≥ +55%，未扣除外交点）。"
                ),
                war_result=None,
                dispatches=[],
            )

        # 通过门槛与接受度校验，扣除点数并执行
        state.diplomacy_points -= cost
        dispatches: list[dict[str, Any]] = []
        war_result: dict[str, Any] | None = None
        player_code = str(state.config.get("player_country"))
        player_name = str(state.config.get("player_country_name", player_code))

        if action == "declare_war":
            for key, delta in (action_def.get("state_effects") or {}).items():
                if key in METRIC_KEYS:
                    state.metrics[key] = round(
                        _clamp(float(state.metrics.get(key, 0.0)) + float(delta)), 2
                    )
            war = self._start_war(
                state, neighbor, initiated_by="player", outcome=outcome, dispatches=dispatches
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
                f"{_year_label(state.year)}对 {neighbor['display_name']} 宣战，进入多回合战局（首轮战分 {war['warscore']:+.0f}%）。"
            )
            message = (
                f"已向 {neighbor['display_name']} 宣战！战局进入多回合推演"
                f"（RBF SVM 胜率 {outcome['attacker_win_rate'] * 100:.0f}%，当前战争分数 {war['warscore']:+.0f}%）。"
            )
        elif action in WARTIME_ACTIONS:
            war = state.active_wars[code]
            win_rate = float(outcome["attacker_win_rate"])
            war["svm_win_rate"] = round(win_rate, 4)
            if action == "war_offensive":
                war["stance"] = "offensive"
                delta_ws = (
                    14.0 + (win_rate - 0.5) * 32.0
                    if win_rate >= 0.5
                    else -5.0 + (win_rate - 0.5) * 18.0
                )
                war["warscore"] = round(_clamp(float(war["warscore"]) + delta_ws, -100.0, 100.0), 1)
                war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) + 7.5, 0.0, 100.0), 1)
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 2.5), 2)
                state.metrics["society"] = round(_clamp(state.metrics["society"] - 2.0), 2)
                state.metrics["military"] = round(_clamp(state.metrics["military"] - 1.0), 2)
                self._sync_war_occupation(state, war)
                message = (
                    f"对 {neighbor['display_name']} 发动「全面总攻」：RBF SVM 评估胜率 {win_rate * 100:.0f}%，"
                    f"战争分数变化 {delta_ws:+.1f}%（当前 {war['warscore']:+.1f}%）。"
                )
            elif action == "war_defensive":
                war["stance"] = "defensive"
                war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) - 12.0, 0.0, 100.0), 1)
                war["warscore"] = round(_clamp(float(war["warscore"]) + 4.0, -100.0, 100.0), 1)
                state.metrics["society"] = round(_clamp(state.metrics["society"] + 2.0), 2)
                state.metrics["military"] = round(_clamp(state.metrics["military"] + 1.5), 2)
                message = (
                    f"对 {neighbor['display_name']} 转为「纵深防御」：厌战度降至 {war['war_exhaustion']:.0f}%，"
                    f"防线稳固（当前战争分数 {war['warscore']:+.1f}%）。"
                )
            elif action == "war_blockade":
                war["stance"] = "blockade"
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * 0.93), 4)
                gain = 12.0 if win_rate >= 0.45 else 8.0
                war["warscore"] = round(_clamp(float(war["warscore"]) + gain, -100.0, 100.0), 1)
                state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 1.0), 2)
                outcome = state.gateway.predict_war_outcome(
                    self._strength(state, float(state.config.get("player_cinc", 0.1))),
                    self._strength(state, float(neighbor.get("cinc", 0.05))),
                )
                war["svm_win_rate"] = round(float(outcome["attacker_win_rate"]), 4)
                self._sync_war_occupation(state, war)
                message = (
                    f"对 {neighbor['display_name']} 实施「破交封锁」：削弱敌方国力至 {neighbor['cinc']:.3f}，"
                    f"战争分数 +{gain:.0f}%（当前 {war['warscore']:+.1f}%）。"
                )
            else:  # sue_peace
                ws = float(war["warscore"])
                self._clear_war_occupation(state, war)
                state.active_wars.pop(code, None)
                neighbor["status"] = "truce"
                neighbor["truce_until_turn"] = state.current_turn + 4
                if ws >= 55.0:
                    # 决定性胜利和约：永久割地 + 赔款，游戏继续！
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
                        ceded_txt = f"割让【{t_name}】并"
                    message = (
                        f"与 {neighbor['display_name']} 签订大胜和约！敌方{ceded_txt}支付战争赔款"
                        "（经济 +10，外交 +8，社会 +4），进入停战期。"
                    )
                    self._emit_dispatch(
                        state,
                        dispatches,
                        actor_code=player_code,
                        actor_name=player_name,
                        kind="peace",
                        title=f"{player_name}大胜{neighbor['display_name']}并签订割地和约",
                        detail=message,
                        model_driver="RBF SVM",
                    )
                elif ws <= -45.0:
                    # 割地赔款求和以求生存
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
                    message = (
                        f"与 {neighbor['display_name']} 签订屈辱和约（赔款求和，经济 -8，外交 -6），"
                        "暂时止战以图存续。"
                    )
                    self._emit_dispatch(
                        state,
                        dispatches,
                        actor_code=code,
                        actor_name=str(neighbor["display_name"]),
                        kind="peace",
                        title=f"{player_name}被迫向{neighbor['display_name']}割地求和",
                        detail=message,
                        model_driver="RBF SVM",
                    )
                else:
                    # 白色和平
                    neighbor["relation"] = -20.0
                    state.metrics["society"] = round(_clamp(state.metrics["society"] + 2.0), 2)
                    message = (
                        f"与 {neighbor['display_name']} 达成白色和平停战协定，双方恢复停火（社会 +2）。"
                    )
                    self._emit_dispatch(
                        state,
                        dispatches,
                        actor_code=code,
                        actor_name=str(neighbor["display_name"]),
                        kind="peace",
                        title=f"{player_name}与{neighbor['display_name']}达成白色和平",
                        detail=message,
                        model_driver="RBF SVM",
                    )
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
    ) -> dict[str, Any]:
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
            "crisis_countdown": self._crisis_countdown_payload(state),
        }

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
        ws = float(war["warscore"])
        contested = list(war.get("contested_territories") or [])
        if ws >= 20.0:
            for c in contested:
                state.occupied_territories[c] = player_code
            if ws >= 60.0:
                state.occupied_territories[enemy_code] = player_code
            else:
                state.occupied_territories.pop(enemy_code, None)
        elif ws <= -25.0:
            for c in contested:
                state.occupied_territories[c] = enemy_code
            state.occupied_territories.pop(enemy_code, None)
        else:
            for c in contested:
                state.occupied_territories.pop(c, None)
            state.occupied_territories.pop(enemy_code, None)

    def _clear_war_occupation(self, state: GameState, war: dict[str, Any]) -> None:
        for c in war.get("contested_territories") or []:
            state.occupied_territories.pop(str(c), None)
        state.occupied_territories.pop(str(war["enemy_code"]), None)

    @staticmethod
    def _strength(state: GameState, cinc: float) -> float:
        return float(cinc) * (0.5 + float(state.metrics.get("military", 50.0)) / 100.0)

    # -------------------------------------------------------------- next turn
    def next_turn(
        self, sliders: dict[str, Any] | None, selected_event_option_id: str | None
    ) -> dict[str, Any]:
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
                option = next(
                    (o for o in options if o.get("is_historical")), options[0] if options else None
                )
            if option is not None:
                applied_effects = copy.deepcopy(option.get("effects") or {})
                self._apply_effects(state, applied_effects)
                state.fired_events.append(str(event["id"]))
                summary.append(
                    f"【{event['title']}】采取「{option['text']}」"
                    + ("（历史路径）" if option.get("is_historical") else "")
                )
                state.action_log.append(f"{_year_label(state.year)}事件 {event['title']}：{option['text']}")
            state.active_event = None

        prediction = state.gateway.predict_cabinet_and_stacking(
            state.metrics, merged, state.neighbors
        )
        penalty = state.config.get("anomaly_penalty") or {}
        anomaly = bool(prediction["is_anomaly"])
        if anomaly:
            for key in METRIC_KEYS:
                state.metrics[key] = _clamp(
                    float(state.metrics.get(key, 0.0)) + float(penalty.get(key, 0.0))
                )
            summary.append(str(penalty.get("message", "GMM 判定异常，施加惩罚")))

        deltas = self._compute_effective_deltas(state, merged, prediction)
        multiplier = float(penalty.get("macro_effect_multiplier", 1.0)) if anomaly else 1.0
        applied_deltas = {
            key: round(float(deltas.get(key, 0.0)) * multiplier, 3) for key in METRIC_KEYS
        }
        for key in METRIC_KEYS:
            state.metrics[key] = round(
                _clamp(float(state.metrics.get(key, 0.0)) + applied_deltas[key]), 2
            )
        state.sliders = merged

        state.current_turn += 1
        years_per_turn = int(state.config.get("years_per_turn", 1))
        state.year = int(state.config["era_meta"]["start_year"]) + (
            state.current_turn - 1
        ) * years_per_turn
        state.diplomacy_points = int(state.config.get("diplomacy_points_per_turn", 3))
        summary.append(
            f"回合推进至 {_year_label(state.year)}（第 {state.current_turn}/{state.config['era_meta']['total_turns']} 回合）"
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
        self._resolve_active_wars(state, prediction, summary, turn_dispatches)
        if not state.game_over:
            self._run_ai_neighbors(state, prediction, summary, turn_dispatches)
        # 先落历史点再判终局：end_report 的双轨折线必须包含最后一个回合。
        state.history_series.append(self._history_point(state))
        triggered = self._maybe_trigger_event(state, prediction)
        if not state.game_over:
            self._end_check(state, summary)
        state.world_dispatches = list(turn_dispatches)
        state.map_states = self._build_map_states(state)
        state.last_turn_summary = summary

        return {
            "year": state.year,
            "is_game_over": state.game_over,
            "victory_status": state.victory_status,
            "state_metrics": dict(state.metrics),
            "triggered_event": triggered,
            "historical_diff": self._historical_diff(state),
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
            "crisis_countdown": self._crisis_countdown_payload(state),
        }

    def _resolve_active_wars(
        self,
        state: GameState,
        prediction: dict[str, Any],
        summary: list[str],
        dispatches: list[dict[str, Any]],
    ) -> None:
        if not state.active_wars:
            return
        stacking_risk = float(prediction["stacking_consensus"]["war_risk"])
        diff_mult = 1.25 if state.difficulty == "hardcore" else 1.0
        for code, war in list(state.active_wars.items()):
            neighbor = next((n for n in state.neighbors if str(n["code"]) == code), None)
            if neighbor is None:
                continue
            war["turns_at_war"] = int(war["turns_at_war"]) + 1
            outcome = state.gateway.predict_war_outcome(
                self._strength(state, float(state.config.get("player_cinc", 0.1))),
                self._strength(state, float(neighbor.get("cinc", 0.05))),
            )
            win_rate = float(outcome["attacker_win_rate"])
            war["svm_win_rate"] = round(win_rate, 4)
            stance = str(war.get("stance", "balanced"))
            if stance == "offensive":
                swing = (win_rate - 0.45) * 44.0
                exh_add = 7.5
                drain = {"economy": -2.2, "military": -2.0, "society": -2.2, "diplomacy": -0.6}
            elif stance == "defensive":
                swing = max(-4.0, (win_rate - 0.48) * 20.0 + 3.0)
                exh_add = 2.0
                drain = {"economy": -1.0, "military": -0.8, "society": -0.6, "diplomacy": -0.3}
            elif stance == "blockade":
                swing = 6.0 + (win_rate - 0.45) * 24.0
                exh_add = 4.5
                neighbor["cinc"] = round(max(0.015, float(neighbor["cinc"]) * 0.96), 4)
                drain = {"economy": -1.4, "military": -1.0, "society": -1.2, "diplomacy": -0.5}
            else:
                swing = (win_rate - 0.50) * 34.0
                exh_add = 5.0
                drain = {"economy": -1.6, "military": -1.4, "society": -1.5, "diplomacy": -0.5}

            if stacking_risk > 0.55:
                swing -= 4.0 * diff_mult
                exh_add += 3.5
            if state.difficulty == "hardcore":
                swing -= 5.0

            war["warscore"] = round(_clamp(float(war["warscore"]) + swing, -100.0, 100.0), 1)
            war["war_exhaustion"] = round(_clamp(float(war["war_exhaustion"]) + exh_add, 0.0, 100.0), 1)

            for key, delta in drain.items():
                state.metrics[key] = round(
                    _clamp(float(state.metrics[key]) + delta * diff_mult), 2
                )
            if war["war_exhaustion"] >= 30.0:
                state.metrics["society"] = round(_clamp(state.metrics["society"] - 1.5), 2)

            self._sync_war_occupation(state, war)
            summary.append(
                f"战报【对{war['enemy_name']}（{stance}）】：RBF SVM 胜率 {win_rate * 100:.0f}%，"
                f"战争分数 {war['warscore']:+.1f}%，厌战度 {war['war_exhaustion']:.0f}%。"
            )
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
            state.metrics, state.sliders, state.neighbors
        )
        player_cluster = int((assignments.get(player_code) or {}).get("cluster_id", -1))
        expand_map = state.config.get("expandable_territories") or {}

        hostile_risk_thresh = 0.62 if state.difficulty == "standard" else 0.50
        hostile_rel_thresh = -15.0 if state.difficulty == "standard" else -5.0
        war_risk_thresh = 0.68 if state.difficulty == "standard" else 0.56
        war_rel_thresh = -45.0 if state.difficulty == "standard" else -25.0

        declared_war_this_turn = False
        annexed_this_turn = False
        hostile_neighbors = [
            n
            for n in state.neighbors
            if float(n.get("relation", 0.0)) <= hostile_rel_thresh
            and n.get("status") not in {"allied", "truce", "at_war"}
        ]

        for idx, neighbor in enumerate(state.neighbors):
            code = str(neighbor["code"])
            name = str(neighbor["display_name"])
            status = str(neighbor.get("status", "active"))
            rel = float(neighbor.get("relation", 0.0))
            risk = float(neighbor.get("war_risk", 0.0))
            truce_until = int(neighbor.get("truce_until_turn", 0))

            outcome = state.gateway.predict_war_outcome(
                self._strength(state, float(state.config.get("player_cinc", 0.1))),
                self._strength(state, float(neighbor.get("cinc", 0.05))),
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
                    and len(state.active_wars) < 2
                    and (
                        (risk >= war_risk_thresh and rel <= war_rel_thresh)
                        or (risk >= 0.78 and rel <= -35.0)
                    )
                ):
                    self._start_war(
                        state, neighbor, initiated_by="ai", outcome=outcome, dispatches=dispatches
                    )
                    summary.append(f"【战云爆发】{name} 主动向 {player_name} 宣战！")
                    declared_war_this_turn = True
                    continue

                if risk >= hostile_risk_thresh and rel <= hostile_rel_thresh:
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
                    elif ai_win_rate >= 0.45:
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
                        state.metrics["economy"] = round(_clamp(state.metrics["economy"] - 3.0), 2)
                        state.metrics["diplomacy"] = round(_clamp(state.metrics["diplomacy"] - 2.0), 2)
                        neighbor["relation"] = round(_clamp(rel - 5.0, -100.0, 100.0), 2)
                        self._emit_dispatch(
                            state,
                            dispatches,
                            actor_code=code,
                            actor_name=name,
                            kind="embargo",
                            title=f"{name}对{player_name}实施贸易禁运",
                            detail=f"RBF SVM 与 Logistic 联动预警，{name}封锁商路，经济 -3、外交 -2。",
                            model_driver="RBF SVM",
                        )
                        summary.append(f"【外交速报】{name} 实施贸易禁运，经济 -3、外交 -2。")

            # 2) 扩张主义 AI 邻国吞并毗邻小国（动态地图变色！）
            if (
                not annexed_this_turn
                and state.current_turn >= 2
                and (state.current_turn + idx) % 2 == 0
                and (risk >= 0.42 or ai_win_rate >= 0.35 or not same_cluster)
            ):
                candidates = [
                    str(c)
                    for c in (expand_map.get(code) or [])
                    if str(c) not in state.territory_overrides
                ]
                if candidates:
                    minor_code = candidates[0]
                    minor_name = self._territory_display_name(state, minor_code)
                    state.territory_overrides[minor_code] = {
                        "owner": code,
                        "owner_name": name,
                        "status": "annexed",
                        "year": state.year,
                        "territory_name": minor_name,
                    }
                    neighbor["cinc"] = round(min(0.40, float(neighbor["cinc"]) + 0.008), 4)
                    self._emit_dispatch(
                        state,
                        dispatches,
                        actor_code=code,
                        actor_name=name,
                        kind="annexation",
                        title=f"{name}吞并{minor_name}",
                        detail=f"RBF SVM 实力评估占优，{name}将{minor_name}纳入版图，地区均势发生倾斜。",
                        model_driver="RBF SVM",
                    )
                    summary.append(f"【版图变动】{name} 吞并了 {minor_name}，国力进一步扩张。")
                    annexed_this_turn = True

            # 3) 友好/同盟国偶尔发出正向声援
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
        for neighbor in state.neighbors:
            neighbor["war_risk"] = self._neighbor_war_risk(state, neighbor)
            neighbor["diplomacy_status"] = (
                "交战"
                if neighbor.get("status") == "at_war"
                else relation_status(float(neighbor["relation"]))
            )

    def _maybe_trigger_event(
        self, state: GameState, prediction: dict[str, Any]
    ) -> dict[str, Any] | None:
        if state.game_over:
            state.active_event = None
            return None
        if state.current_turn >= int(state.config["era_meta"]["total_turns"]):
            state.active_event = None
            return None
        for event in state.config.get("historical_events", []):
            if str(event["id"]) in state.fired_events:
                continue
            if int(event.get("year", 0)) == state.year:
                state.active_event = copy.deepcopy(event)
                return state.active_event

        policy = state.config.get("event_trigger_policy") or {}
        threshold = float(policy.get("stacking_risk_threshold", 0.62))
        risk = float(prediction["stacking_consensus"]["war_risk"])
        anomaly = bool(prediction["is_anomaly"])
        cooldown = int(policy.get("dynamic_cooldown_turns", 2))
        if (
            (risk >= threshold or anomaly)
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
            state.metrics, state.sliders, state.neighbors
        )
        stacking = float(payload["stacking_consensus"]["war_risk"])
        cluster = state.gateway.get_cluster_assignments(
            state.metrics, state.sliders, state.neighbors
        )
        win_rates = [item["svm_win_rate"] for item in cluster.values()] or [0.0]
        checks = {
            "badge_stacking": stacking < 0.5,
            "badge_gmm": not payload["is_anomaly"],
            "badge_logistic": float(payload["war_risk"]) < 0.35,
            "badge_svm": max(win_rates) > 0.6,
            "badge_lda": payload["lda_projection"]["boundary_status"] == "safe",
            "badge_cart": "危机" not in str(payload.get("cart_leaf_class", "")),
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
    def get_xray(self) -> dict[str, Any]:
        state = self._require_state()
        payload = state.gateway.get_xray_payload(
            state.metrics, state.sliders, state.neighbors
        )
        cluster = state.gateway.get_cluster_assignments(
            state.metrics, state.sliders, state.neighbors
        )
        return {
            "lda_projection": payload["lda_projection"],
            "cart_verdict": payload["cart_verdict"],
            "cart_path": payload.get("cart_path", []),
            "knn_matches": payload["knn_matches"],
            "feature_importances": payload["feature_importances"],
            "cabinet_predictions": payload["cabinet_predictions"],
            "stacking_consensus": payload["stacking_consensus"],
            "gmm_anomaly_score": payload["gmm_anomaly_score"],
            "gmm_threshold": payload["gmm_threshold"],
            "is_anomaly": payload["is_anomaly"],
            "logistic_attributions": payload["logistic_attributions"],
            "bayes_crisis_prob": payload["bayes_crisis_prob"],
            "history_series": list(state.history_series),
            "cluster_assignments": cluster,
            "model_status": state.gateway.metadata(),
        }

    # ------------------------------------------------------------ models guide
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
        signature_models = list(
            dict.fromkeys(
                str(badge.get("model"))
                for badge in config.get("ml_badges", [])
                if badge.get("model")
            )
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
        }

    # ------------------------------------------------------------- payloads
    def _active_wars_payload(self, state: GameState) -> list[dict[str, Any]]:
        return [copy.deepcopy(war) for war in state.active_wars.values()]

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
        return meta

    def _start_payload(self, state: GameState) -> dict[str, Any]:
        config = state.config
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
            "crisis_countdown": self._crisis_countdown_payload(state),
        }
