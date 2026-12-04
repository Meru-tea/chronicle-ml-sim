"""Pydantic v2 契约模型：覆盖 CONTRACT.md 第 4 节 6 个接口。

原始字段（规格书第 8 节）全部保留且名字不变；扩展字段以显式类型声明，
响应模型允许额外字段以兼容前端渐进扩展，请求模型禁止未知字段。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EraId = Literal["era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern"]
DiplomacyAction = Literal[
    "alliance",
    "trade_pact",
    "non_aggression_pact",
    "deterrence",
    "declare_war",
]
VictoryStatus = Literal["ongoing", "victory", "defeat"]
SliderValue = Annotated[float, Field(ge=0.0, le=100.0)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class SliderDef(ResponseModel):
    key: str
    label: str
    hint: str
    min: float
    max: float
    step: float
    default: float
    budget_cost: float
    feature_map: dict[str, float] = Field(default_factory=dict)
    macro_effects: dict[str, float] = Field(default_factory=dict)


class EraMeta(ResponseModel):
    title: str
    subtitle: str
    skin: str
    start_year: int
    end_year: int
    total_turns: int
    map_center: list[float]
    map_zoom: int
    map_geojson_url: str
    slider_defs: list[SliderDef] = Field(default_factory=list)
    feature_labels: dict[str, str] = Field(default_factory=dict)
    feature_names: list[str] = Field(default_factory=list)
    diplomacy_actions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ml_badges: list[dict[str, Any]] = Field(default_factory=list)
    # —— 双层物理指标与开局简报（向后兼容新增） ——
    player_country_name: str = ""
    metric_specs: dict[str, Any] = Field(default_factory=dict)
    intro_briefing: dict[str, Any] = Field(default_factory=dict)
    defeat_thresholds: dict[str, float | None] = Field(default_factory=dict)
    victory_thresholds: dict[str, float | None] = Field(default_factory=dict)
    flag_id: str = ""


class HistoryPoint(ResponseModel):
    year: int
    economy: float
    military: float
    society: float
    diplomacy: float


class NeighborState(ResponseModel):
    code: str
    name: str
    display_name: str
    relation: float
    cinc: float
    war_risk: float
    diplomacy_status: str
    historical_relations: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "active"


class MapState(ResponseModel):
    code: str
    name: str
    display_name: str
    is_actor: bool
    centroid: list[float]
    war_risk: float = 0.0
    cluster_id: int = -1
    cluster_label: str = ""
    gmm_score: float = 0.0
    gmm_threshold: float = -2.0
    is_anomaly: bool = False
    knn_tag: str = ""
    svm_win_rate: float = 0.0
    relation: float = 0.0
    diplomacy_status: str = "中立"
    status: str = "neutral"


class EventOption(ResponseModel):
    id: str
    text: str
    description: str = ""
    is_historical: bool = False
    effects: dict[str, Any] = Field(default_factory=dict)
    outcome_hint: str = ""


class ActiveEvent(ResponseModel):
    id: str
    year: int
    title: str
    subtitle: str = ""
    description: str = ""
    is_historical: bool = True
    source: str = "historical"
    options: list[EventOption] = Field(default_factory=list)


class NodeBadge(ResponseModel):
    id: str
    label: str
    description: str
    unlocked: bool = False
    value: float | None = None


class EraStartRequest(RequestModel):
    era_id: EraId


class EraStartResponse(ResponseModel):
    # —— 规格书第 8 节原始字段 ——
    current_turn: int
    year: int
    player_country: str
    state_metrics: dict[str, float]
    budget_limit: float
    diplomacy_points: int
    neighbors: list[NeighborState]
    map_geojson_url: str
    # —— 扩展字段 ——
    era_id: str
    era_meta: EraMeta
    map_states: dict[str, MapState]
    history_series: list[HistoryPoint]
    active_event: ActiveEvent | None = None
    model_status: dict[str, Any] = Field(default_factory=dict)
    victory_status: VictoryStatus = "ongoing"
    current_sliders: dict[str, float] = Field(default_factory=dict)


class CabinetPrediction(ResponseModel):
    war_risk: float
    label: str = ""
    model: str = ""


class StackingConsensus(ResponseModel):
    war_risk: float
    label: str = ""
    weight_note: str = ""


class TurnPreviewRequest(RequestModel):
    era_id: EraId
    sliders: dict[str, SliderValue] = Field(default_factory=dict)


class TurnPreviewResponse(ResponseModel):
    # —— 原始字段 ——
    cabinet_predictions: dict[str, CabinetPrediction]
    stacking_consensus: StackingConsensus
    gmm_anomaly_score: float
    is_anomaly: bool
    # —— 扩展字段 ——
    budget_used: float
    budget_limit: float
    budget_valid: bool
    budget_breakdown: dict[str, float] = Field(default_factory=dict)
    gmm_threshold: float
    gmm_penalty_warning: str | None = None
    projected_deltas: dict[str, float] = Field(default_factory=dict)
    bayes_crisis_prob: float = 0.0
    model_status: dict[str, Any] = Field(default_factory=dict)


class DiplomacyActRequest(RequestModel):
    target_country: str
    action: DiplomacyAction


class WarResult(ResponseModel):
    attacker: str
    defender: str
    attacker_win_rate: float
    defender_win_rate: float
    winner: str
    decisive: bool = True
    method: str = "rbf_svm"


class DiplomacyActResponse(ResponseModel):
    # —— 原始字段 ——
    success: bool
    remaining_points: int
    updated_relation: float
    updated_war_risk: float
    svm_win_rate: float
    # —— 扩展字段 ——
    message: str = ""
    diplomacy_status: str = "neutral"
    war_result: WarResult | None = None
    map_states: dict[str, MapState] = Field(default_factory=dict)
    state_metrics: dict[str, float] = Field(default_factory=dict)
    victory_status: VictoryStatus = "ongoing"
    is_game_over: bool = False
    end_report: dict[str, Any] | None = None


class TurnNextRequest(RequestModel):
    sliders: dict[str, SliderValue] = Field(default_factory=dict)
    selected_event_option_id: str | None = None


class TurnNextResponse(ResponseModel):
    # —— 原始字段 ——
    year: int
    is_game_over: bool
    victory_status: VictoryStatus
    state_metrics: dict[str, float]
    triggered_event: ActiveEvent | None = None
    historical_diff: dict[str, Any] = Field(default_factory=dict)
    # —— 扩展字段 ——
    current_turn: int
    budget_limit: float
    diplomacy_points: int
    neighbors: list[NeighborState]
    map_states: dict[str, MapState]
    history_series: list[HistoryPoint]
    turn_summary: list[str] = Field(default_factory=list)
    selected_event_option_id: str | None = None
    applied_event_effects: dict[str, Any] = Field(default_factory=dict)
    end_report: dict[str, Any] | None = None
    model_status: dict[str, Any] = Field(default_factory=dict)


class LdaProjection(ResponseModel):
    x: float
    y: float
    boundary_status: str
    boundary_x: float
    safe_points: list[list[float]] = Field(default_factory=list)
    crisis_points: list[list[float]] = Field(default_factory=list)


class CartVerdict(ResponseModel):
    verdict: str
    leaf_class: str = ""
    path: list[dict[str, Any]] = Field(default_factory=list)


class KnnMatch(ResponseModel):
    country: str
    year: int
    label: str
    distance: float
    features: dict[str, float] = Field(default_factory=dict)


class XrayResponse(ResponseModel):
    # —— 原始字段 ——
    lda_projection: LdaProjection
    cart_verdict: str
    knn_matches: list[KnnMatch]
    feature_importances: dict[str, float]
    # —— 扩展字段 ——
    cart_path: list[dict[str, Any]] = Field(default_factory=list)
    cabinet_predictions: dict[str, CabinetPrediction] = Field(default_factory=dict)
    stacking_consensus: StackingConsensus
    gmm_anomaly_score: float
    gmm_threshold: float
    is_anomaly: bool
    logistic_attributions: dict[str, float] = Field(default_factory=dict)
    bayes_crisis_prob: float
    history_series: list[HistoryPoint] = Field(default_factory=list)
    cluster_assignments: dict[str, dict[str, Any]] = Field(default_factory=dict)
    model_status: dict[str, Any] = Field(default_factory=dict)


class GuideChapter(ResponseModel):
    chapter: int
    model_type: str
    role: str
    math_summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    test_metrics: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    era_bindings: list[dict[str, Any]] = Field(default_factory=list)
    dataset_source: str = ""
    ccp_alpha_curve: list[dict[str, Any]] = Field(default_factory=list)
    ccp_alpha_curves: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class EraCatalogEntry(ResponseModel):
    era_id: str
    title: str
    subtitle: str
    skin: str
    player_country: str
    player_country_name: str
    start_year: int
    end_year: int
    total_turns: int
    flag_id: str
    difficulty: str
    short_pitch: str
    full_story: str
    objectives: dict[str, str] = Field(default_factory=dict)
    ml_overview: list[dict[str, Any]] = Field(default_factory=list)
    signature_models: list[str] = Field(default_factory=list)
    metric_specs: dict[str, Any] = Field(default_factory=dict)


class ModelsGuideResponse(ResponseModel):
    chapters: list[GuideChapter]
    generated_at: str = ""
    model_status: dict[str, Any] = Field(default_factory=dict)
    eras_catalog: list[EraCatalogEntry] = Field(default_factory=list)
