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

RELATION_BANDS = (
    (60.0, "同盟"),
    (25.0, "友好"),
    (-10.0, "中立"),
    (-40.0, "紧张"),
    (-100.0, "敌对"),
)

# 外交动作 -> map_states.status，供前端贝塞尔连线枚举着色。
ACTION_STATUS = {
    "alliance": "allied",
    "trade_pact": "trade",
    "non_aggression_pact": "truce",
    "deterrence": "deterrence",
    "declare_war": "at_war",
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

    def start_era(self, era_id: str) -> dict[str, Any]:
        if era_id not in ERA_ORDER:
            raise EngineError(f"未知时代：{era_id}", 404)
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
        )
        for neighbor in state.neighbors:
            risk = gateway.predict_war_risk(
                state.metrics, state.sliders, state.neighbors, target=neighbor
            )
            neighbor["war_risk"] = risk["probability"]
        state.map_states = self._build_map_states(state)
        state.history_series = [self._history_point(state)]
        for event in config.get("historical_events", []):
            if int(event.get("year", 0)) == state.year:
                state.active_event = copy.deepcopy(event)
                break
        state.action_log.append(
            f"{_year_label(state.year)}，{config.get('player_country_name', state.era_id)} 进入《{meta['title']}》剧本。"
        )
        self.state = state
        return self._start_payload(state)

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

    # -------------------------------------------------------------- map states
    def _build_map_states(self, state: GameState) -> dict[str, dict[str, Any]]:
        gateway = state.gateway
        config = state.config
        assignments = gateway.get_cluster_assignments(
            state.metrics, state.sliders, state.neighbors
        )
        player_code = str(config.get("player_country", "PLAYER"))
        risks = {
            str(neighbor["code"]): gateway.predict_war_risk(
                state.metrics, state.sliders, state.neighbors, target=neighbor
            )["probability"]
            for neighbor in state.neighbors
        }
        for neighbor in state.neighbors:
            neighbor["war_risk"] = risks[str(neighbor["code"])]
            neighbor["diplomacy_status"] = relation_status(neighbor["relation"])

        player_assignment = assignments.get(player_code, {})
        gmm_threshold = round(gateway.gmm_cutoff, 4)
        map_states: dict[str, dict[str, Any]] = {
            player_code: {
                "code": player_code,
                "name": str(config.get("player_country_name", player_code)),
                "display_name": str(config.get("player_country_name", player_code)),
                "is_actor": True,
                "centroid": list(config.get("era_meta", {}).get("map_center", [0.0, 0.0])),
                "war_risk": round(max(risks.values()), 4) if risks else 0.0,
                "cluster_id": int(player_assignment.get("cluster_id", -1)),
                "cluster_label": str(player_assignment.get("cluster_label", "")),
                "gmm_score": float(player_assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": bool(player_assignment.get("is_anomaly", False)),
                "knn_tag": str(player_assignment.get("knn_tag", "")),
                "svm_win_rate": float(player_assignment.get("svm_win_rate", 0.5)),
                "relation": 0.0,
                "diplomacy_status": "本国",
                "status": "player",
            }
        }
        for neighbor in state.neighbors:
            code = str(neighbor["code"])
            assignment = assignments.get(code, {})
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
                "svm_win_rate": float(assignment.get("svm_win_rate", 0.5)),
                "relation": round(float(neighbor["relation"]), 2),
                "diplomacy_status": relation_status(float(neighbor["relation"])),
                "status": str(neighbor.get("status", "active")),
            }
        for polity in config.get("background_polities", []):
            code = str(polity.get("code"))
            map_states[code] = {
                "code": code,
                "name": str(polity.get("name", code)),
                "display_name": str(polity.get("display_name", code)),
                "is_actor": False,
                "centroid": list(polity.get("centroid", [0.0, 0.0])),
                "war_risk": 0.0,
                "cluster_id": int(player_assignment.get("cluster_id", -1)),
                "cluster_label": str(player_assignment.get("cluster_label", "")),
                "gmm_score": float(player_assignment.get("gmm_score", 0.0)),
                "gmm_threshold": gmm_threshold,
                "is_anomaly": bool(player_assignment.get("is_anomaly", False)),
                "knn_tag": str(player_assignment.get("knn_tag", "")),
                "svm_win_rate": 0.0,
                "relation": float(polity.get("relation", 0.0)),
                "diplomacy_status": relation_status(float(polity.get("relation", 0.0))),
                "status": str(polity.get("status", "neutral")),
            }
        return map_states

    # --------------------------------------------------------------- preview
    def preview_turn(self, era_id: str, sliders: dict[str, Any]) -> dict[str, Any]:
        state = self._require_state(era_id)
        merged, used, valid, breakdown = self._validate_sliders(state, sliders)
        prediction = state.gateway.predict_cabinet_and_stacking(
            state.metrics, merged, state.neighbors
        )
        deltas = state.gateway.predict_macro_step(state.metrics, merged, state.neighbors)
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
    def act_diplomacy(self, target_country: str, action: str) -> dict[str, Any]:
        state = self._require_state()
        if state.game_over:
            raise EngineError("对局已结束，无法继续外交动作", 409)
        neighbor = next(
            (n for n in state.neighbors if str(n["code"]) == str(target_country)), None
        )
        if neighbor is None:
            raise EngineError(f"未知外交对象：{target_country}", 404)
        action_def = (state.config.get("diplomacy_actions") or {}).get(action)
        if action_def is None:
            raise EngineError(f"不支持的外交动作：{action}", 400)
        cost = int(action_def.get("cost", 1))
        if state.diplomacy_points < cost:
            raise EngineError(
                f"外交点数不足：需要 {cost}，剩余 {state.diplomacy_points}", 400
            )

        state.diplomacy_points -= cost
        relation = _clamp(
            float(neighbor["relation"]) + float(action_def.get("relation_delta", 0.0)),
            -100.0,
            100.0,
        )
        if action != "declare_war":
            neighbor["relation"] = round(relation, 2)
            # 同盟是更强承诺：后续商约不得把 allied 覆盖成 trade。
            if action == "alliance" or neighbor.get("status") == "allied":
                neighbor["status"] = "allied"
            else:
                neighbor["status"] = ACTION_STATUS.get(action, str(neighbor.get("status", "active")))
        else:
            neighbor["relation"] = -100.0
            neighbor["status"] = "at_war"

        target_view = dict(neighbor)
        risk = state.gateway.predict_war_risk(
            state.metrics, state.sliders, state.neighbors, target=target_view
        )
        outcome = state.gateway.predict_war_outcome(
            self._strength(state, float(state.config.get("player_cinc", 0.1))),
            self._strength(state, float(neighbor.get("cinc", 0.05))),
        )
        war_result: dict[str, Any] | None = None

        if action == "declare_war":
            winner = (
                str(state.config.get("player_country"))
                if outcome["attacker_win_rate"] >= 0.5
                else str(neighbor["code"])
            )
            war_result = {
                "attacker": str(state.config.get("player_country")),
                "defender": str(neighbor["code"]),
                "attacker_win_rate": outcome["attacker_win_rate"],
                "defender_win_rate": outcome["defender_win_rate"],
                "winner": winner,
                "decisive": True,
                "method": outcome["method"],
            }
            state.flags.append(f"war_{neighbor['code']}_{winner}")
            for key, delta in (action_def.get("state_effects") or {}).items():
                state.metrics[key] = _clamp(float(state.metrics.get(key, 0.0)) + float(delta))
            if winner == str(state.config.get("player_country")):
                state.victory_status = "victory"
                reason = f"对 {neighbor['display_name']} 的战争取得决定性胜利"
            else:
                state.victory_status = "defeat"
                reason = f"对 {neighbor['display_name']} 的战争失败，帝国被迫求和"
            state.game_over = True
            state.end_report = self._build_end_report(state, reason)
            state.action_log.append(
                f"{_year_label(state.year)}对 {neighbor['display_name']} 宣战：{winner} 获胜。"
            )
            message = f"{action_def.get('label', action)}：{neighbor['display_name']}，{reason}。"
        else:
            state.action_log.append(
                f"{_year_label(state.year)}对 {neighbor['display_name']} 执行「{action_def.get('label', action)}」。"
            )
            message = (
                f"已对 {neighbor['display_name']} 执行「{action_def.get('label', action)}」，"
                f"关系变为 {relation_status(neighbor['relation'])}（{neighbor['relation']:.0f}）。"
            )

        state.map_states = self._build_map_states(state)
        return {
            "success": True,
            "remaining_points": state.diplomacy_points,
            "updated_relation": round(float(neighbor["relation"]), 2),
            "updated_war_risk": risk["probability"],
            "svm_win_rate": outcome["attacker_win_rate"],
            "message": message,
            "diplomacy_status": relation_status(float(neighbor["relation"])),
            "war_result": war_result,
            "map_states": state.map_states,
            "state_metrics": dict(state.metrics),
            "victory_status": state.victory_status,
            "is_game_over": state.game_over,
            "end_report": state.end_report,
        }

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

        deltas = state.gateway.predict_macro_step(state.metrics, merged, state.neighbors)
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
        # 先落历史点再判终局：end_report 的双轨折线必须包含最后一个回合。
        state.history_series.append(self._history_point(state))
        triggered = self._maybe_trigger_event(state, prediction)
        self._end_check(state)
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
            "neighbors": self._neighbors_payload(state),
            "map_states": state.map_states,
            "history_series": list(state.history_series),
            "turn_summary": summary,
            "selected_event_option_id": selected_event_option_id,
            "applied_event_effects": applied_effects,
            "end_report": state.end_report,
            "model_status": state.gateway.metadata(),
        }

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
            neighbor["relation"] = round(
                _clamp(0.6 * float(neighbor["relation"]) + 0.4 * target, -100.0, 100.0), 2
            )
        for neighbor in state.neighbors:
            risk = state.gateway.predict_war_risk(
                state.metrics, state.sliders, state.neighbors, target=neighbor
            )
            neighbor["war_risk"] = risk["probability"]
            neighbor["diplomacy_status"] = relation_status(float(neighbor["relation"]))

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

    def _end_check(self, state: GameState) -> None:
        conditions = state.config.get("victory_conditions") or {}
        minimums = conditions.get("min_state_metrics") or {}
        collapsed = any(
            float(state.metrics.get(key, 0.0)) < float(value)
            for key, value in minimums.items()
        )
        total_turns = int(state.config["era_meta"]["total_turns"])
        final_turn = state.current_turn >= total_turns
        if not collapsed and not final_turn:
            return
        if collapsed:
            state.victory_status = "defeat"
            reason = str(
                conditions.get("defeat_reason") or "国力跌破存续下限，政体秩序崩溃"
            )
        else:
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
            "era_meta": self._era_meta_payload(config),
            "map_states": state.map_states,
            "history_series": list(state.history_series),
            "active_event": state.active_event,
            "model_status": state.gateway.metadata(),
            "victory_status": state.victory_status,
            "current_sliders": dict(state.sliders),
        }
