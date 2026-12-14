"""Pydantic v2 契约模型：覆盖 CONTRACT.md 第 4 节全部接口（时代 / 回合 / 事件 / 外交 / 省份 / 属国 / 政体）。

原始字段（规格书第 8 节）全部保留且名字不变；扩展字段以显式类型声明，
响应模型允许额外字段以兼容前端渐进扩展，请求模型禁止未知字段。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EraId = Literal["era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern"]
Difficulty = Literal["standard", "hardcore"]
DiplomacyAction = Literal[
    "improve_relations",
    "alliance",
    "trade_pact",
    "non_aggression_pact",
    "deterrence",
    "declare_war",
    "war_offensive",
    "war_flank",
    "war_defensive",
    "war_blockade",
    "war_guerrilla",
    "war_call_ally",
    "war_mobilize",
    "sue_peace",
    "guarantee_independence",
    "court_minor",
    "aid_resistance",
    "minor_trade",
    "demand_vassalage",
    # v3 新增（docs/REDESIGN_CONTRACT_v3.md §3.3）
    "join_war",
    "mediate",
    "demand_tribute",
    "release_subject",
    "integrate_subject",
    "annex_subject",
    "adjust_tribute",
    "send_advisor",
    "levy_subject_troops",
    "invest_colony",
    "appoint_governor",
    "garrison_colony",
    "cede_colony",
]
VictoryStatus = Literal["ongoing", "victory", "defeat"]
SliderValue = Annotated[float, Field(ge=0.0, le=100.0)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class CountryState(ResponseModel):
    """v2 多政体国家状态：四剧本开局均可用，v1 单政体逻辑继续兼容。"""

    id: str
    name: str
    display_name: str
    regime_id: str
    regime_class: Literal[
        "direct_democracy",
        "mercantile_oligarchy",
        "constitutional_monarchy",
        "presidential_market",
        "theocracy",
        "absolutist",
        "federative",
    ]
    # v3 §3.1：tier 收敛为 5 值；`major`/`background`/`non_territorial` 已删除。
    # 旧客户端仍可能发送旧值，因此响应侧接受全部 8 个取值（见 `_V3_TIER_ALIASES`）。
    tier: Literal[
        "great",
        "regional",
        "minor",
        "organization",
        "aggregate",
        "major",
        "background",
        "non_territorial",
    ]
    kind: Literal["state", "organization", "hre_entity", "city_state"] = "state"
    is_hre_emperor: bool = False
    hre_member: Literal["none", "member", "de_jure"] = "none"
    capital_province: str | None = None
    relation_to_player: float = 0.0
    status_to_player: str = "active"
    sovereign_of: str | None = None
    subject_type: Literal["vassal", "tributary"] | None = None
    treaties: list[str] = Field(default_factory=list)
    truce_until_turn: int = 0
    war_risk: float = 0.0
    svm_win_rate: float = 0.0
    knn_tag: str = ""
    cluster_id: int = -1
    cluster_label: str = ""
    gmm_score: float = 0.0
    is_anomaly: bool = False
    action_availability: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    stability: float = 0.0
    reputation: float = 50.0
    manpower_pool: float = 0.0
    standing_army: float = 0.0
    discipline: float = 0.55
    morale: float = 0.65
    technology: float = 50.0
    treasury: float = 0.0
    provinces: list[str] = Field(default_factory=list)
    ai_profile: dict[str, float] = Field(default_factory=dict)


class Province(ResponseModel):
    """v2 省级行政区（Phase 1 只读，Phase 2 才开放开发/占领推演）。"""

    id: str
    name: str
    display_name: str
    owner_id: str
    controller_id: str
    core_ids: list[str] = Field(default_factory=list)
    manpower: float
    production: float
    development: float
    terrain: Literal[
        "plains",
        "hills",
        "mountains",
        "marsh",
        "forest",
        "desert",
        "coast",
        "ocean",
    ] = "plains"
    fort_level: int = 0
    unrest: float = 0.0
    adjacency: list[str] = Field(default_factory=list)
    # MapLibre 标准 [lng, lat]：与 v1 GeoJSON centroid 的 [lat, lng] 顺序相反。
    label_anchor: list[float] = Field(default_factory=list)
    # —— Phase 2 预留字段（Phase 1 恒为默认值） ——
    dev_investment_progress: float = 0.0
    occupation_progress: float = 0.0
    peace_treaty_hooks: list[str] = Field(default_factory=list)
    building_slots: int = 0


class ProvinceActRequest(RequestModel):
    """Phase 2 省份动作请求：开发投资 / 修筑堡垒 / 强攻占领。"""

    province_id: str
    action: Literal["develop_invest", "fortify", "assault"]


class ProvinceActResponse(ResponseModel):
    """Phase 2 省份动作响应：动作结果 + 省份快照 + 国家级聚合回写。"""

    success: bool
    province_id: str
    action: str
    message: str = ""
    completed: bool = False
    province: dict[str, Any] = Field(default_factory=dict)
    country_aggregate: dict[str, Any] = Field(default_factory=dict)
    country_aggregates: dict[str, dict[str, Any]] = Field(default_factory=dict)
    state_metrics: dict[str, float] = Field(default_factory=dict)
    countries: dict[str, CountryState] = Field(default_factory=dict)


class CallToArmsResult(ResponseModel):
    """war_call_ally 号召盟友的逐国结算结果。"""

    ally: str
    accepted: bool
    relation_delta: float
    accept_prob: float = 0.0
    p_min: float = 0.0
    reason: str = ""
    alliance_broken: bool = False
    refuser_stability_delta: float = 0.0
    refuser_reputation_delta: float = 0.0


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


class ActionAvailabilityFactor(ResponseModel):
    label: str
    delta: int
    source: str


class ActionAvailability(ResponseModel):
    allowed: bool = True
    gate_reason: str | None = None
    acceptance_score: int | None = None
    will_accept: bool | None = None
    breakdown: list[ActionAvailabilityFactor] = Field(default_factory=list)


class PeaceTermOption(ResponseModel):
    id: str
    label: str
    cost: int
    description: str = ""
    available: bool = True
    reason: str | None = None


class ActiveWar(ResponseModel):
    enemy_code: str
    enemy_name: str
    warscore: float = 0.0
    frontline: float = 0.0
    enemy_supply: float = 80.0
    player_morale: float = 78.0
    turns_at_war: int = 0
    war_exhaustion: float = 0.0
    stance: str = "balanced"
    enemy_stance: str = "counter_offensive"
    enemy_mobilized: bool = False
    tactic_ordered_this_turn: bool = False
    strategic_depth: str = "standard"
    last_battle_report: str = ""
    svm_win_rate: float = 0.5
    initiated_by: str = "player"
    contested_territories: list[str] = Field(default_factory=list)
    allies_called: list[str] = Field(default_factory=list)
    mobilized: bool = False
    guerrilla_active: bool = False
    peace_options: list[PeaceTermOption] = Field(default_factory=list)


class MinorPolityState(ResponseModel):
    code: str
    name: str
    display_name: str
    centroid: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    military_strength: float = 0.03
    resistance_will: float = 65.0
    inclination: float = 0.0
    stance: str = "independent"
    guaranteed_by_player: bool = False
    trade_charter: bool = False
    sphere_owner: str | None = None
    sphere_owner_name: str | None = None
    aggressor_code: str | None = None
    aggressor_name: str | None = None
    defense_progress: float = 0.0
    pressure_turns: int = 0
    defense_turns: int = 0
    cluster_id: int = -1
    cluster_label: str = ""
    war_risk: float = 0.0
    action_availability: dict[str, ActionAvailability] = Field(default_factory=dict)


class WorldDispatch(ResponseModel):
    id: str
    turn: int
    year: int
    actor_code: str
    actor_name: str
    kind: str
    title: str
    detail: str
    model_driver: str = "Logistic"


class CrisisCountdown(ResponseModel):
    active: bool = False
    turns_below: int = 0
    max_turns: int = 2
    breached_metrics: list[str] = Field(default_factory=list)


class NeighborState(ResponseModel):
    code: str
    name: str
    display_name: str
    relation: float
    cinc: float
    war_risk: float
    war_onset_risk: float = 0.0
    crisis_risk: float = 0.0
    diplomacy_status: str
    historical_relations: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "active"
    action_availability: dict[str, ActionAvailability] = Field(default_factory=dict)


class MapState(ResponseModel):
    code: str
    name: str
    display_name: str
    is_actor: bool
    centroid: list[float]
    war_risk: float = 0.0
    war_onset_risk: float = 0.0
    crisis_risk: float = 0.0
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
    owner_code: str | None = None
    occupied_by: str | None = None
    display_name_suffix: str = ""
    is_minor: bool = False
    minor_stance: str | None = None
    resistance_will: float | None = None
    inclination: float | None = None
    guaranteed_by_player: bool = False
    aggressor_code: str | None = None
    aggressor_name: str | None = None
    defense_progress: float | None = None


class EventOption(ResponseModel):
    id: str
    text: str
    description: str = ""
    is_historical: bool = False
    effects: dict[str, Any] = Field(default_factory=dict)
    outcome_hint: str = ""
    # —— E4 事件引擎：条件化 / 外交专属解锁选项 ——
    unlocked: bool = True
    unlock_badge: str = ""
    is_diplomatic_unlock: bool = False


class ActiveEvent(ResponseModel):
    id: str
    year: int
    title: str
    subtitle: str = ""
    description: str = ""
    is_historical: bool = True
    source: str = "historical"
    options: list[EventOption] = Field(default_factory=list)
    # —— E4 事件引擎：分类 / 美术 / 触发依据 / 事件链 ——
    category: str = "historical"
    art_key: str = ""
    trigger_reasons: list[str] = Field(default_factory=list)
    chain_id: str | None = None
    chain_step: int = 1


class NodeBadge(ResponseModel):
    id: str
    label: str
    description: str
    unlocked: bool = False
    value: float | None = None


class RegimeActionDef(ResponseModel):
    id: str
    title: str
    ml_tag: str = ""
    benefit: str = ""
    cost: str = ""
    available: bool = True
    reason: str | None = None


class RegimeActiveBuff(ResponseModel):
    id: str
    label: str
    turns_left: int
    tone: str = "ok"


class RegimeReading(ResponseModel):
    label: str
    value: str
    tone: str = "ok"


class RegimeState(ResponseModel):
    era_id: str
    regime_id: str
    regime_name: str
    institution_name: str
    meter_label: str
    meter_value: float
    crisis_threshold: float = 25.0
    in_crisis: bool = False
    cooldown_remaining: int = 0
    cooldown_total: int = 3
    ml_drivers: list[str] = Field(default_factory=list)
    rule_summary: str = ""
    ml_diagnosis: str = ""
    ml_readings: list[RegimeReading] = Field(default_factory=list)
    budget_bonus: float = 0.0
    budget_turns: int = 0
    general_staff_turns: int = 0
    gmm_shield_turns: int = 0
    crisis_shield_turns: int = 0
    last_decree_note: str = ""
    active_buffs: list[RegimeActiveBuff] = Field(default_factory=list)
    actions: list[RegimeActionDef] = Field(default_factory=list)


class EraRegimeSummary(ResponseModel):
    regime_id: str
    regime_name: str
    institution_name: str
    meter_label: str
    ml_drivers: list[str] = Field(default_factory=list)
    rule_summary: str = ""
    action_titles: list[str] = Field(default_factory=list)


class RegimeActRequest(RequestModel):
    action: str


class RegimeActResponse(ResponseModel):
    success: bool
    message: str
    regime_state: RegimeState
    brewing_situations: list[dict[str, Any]] = Field(default_factory=list)
    budget_limit: float
    state_metrics: dict[str, float] = Field(default_factory=dict)
    neighbors: list[NeighborState] = Field(default_factory=list)
    map_states: dict[str, MapState] = Field(default_factory=dict)
    active_wars: list[ActiveWar] = Field(default_factory=list)
    world_dispatches: list[WorldDispatch] = Field(default_factory=list)
    diplomacy_availability: dict[str, dict[str, ActionAvailability]] = Field(default_factory=dict)
    # —— v2 架构升级向后兼容字段 ——
    stability: float = 0.0
    stability_score: float = 50.0
    stability_tier: str = "常态"
    reputation: float = 50.0
    countries: dict[str, CountryState] = Field(default_factory=dict)
    call_results: list[CallToArmsResult] = Field(default_factory=list)
    # —— v3 泛化战争 / 和谈会议（契约 §5）——
    wars: list[WarState] = Field(default_factory=list)
    peace_conference: PeaceConferenceState | None = None


class EraStartRequest(RequestModel):
    era_id: EraId
    difficulty: Difficulty = "standard"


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
    difficulty: Difficulty = "standard"
    era_meta: EraMeta
    map_states: dict[str, MapState]
    history_series: list[HistoryPoint]
    active_event: ActiveEvent | None = None
    model_status: dict[str, Any] = Field(default_factory=dict)
    victory_status: VictoryStatus = "ongoing"
    current_sliders: dict[str, float] = Field(default_factory=dict)
    brewing_situations: list[dict[str, Any]] = Field(default_factory=list)
    diplomacy_availability: dict[str, dict[str, ActionAvailability]] = Field(default_factory=dict)
    active_wars: list[ActiveWar] = Field(default_factory=list)
    world_dispatches: list[WorldDispatch] = Field(default_factory=list)
    territory_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    minor_states: dict[str, MinorPolityState] = Field(default_factory=dict)
    crisis_countdown: CrisisCountdown = Field(default_factory=CrisisCountdown)
    regime_state: RegimeState | None = None
    # —— v2 架构升级向后兼容字段 ——
    stability: float = 0.0
    stability_score: float = 50.0
    stability_tier: str = "常态"
    reputation: float = 50.0
    countries: dict[str, CountryState] = Field(default_factory=dict)
    call_results: list[CallToArmsResult] = Field(default_factory=list)
    # —— v3 泛化战争 / 和谈会议（契约 §5）——
    wars: list[WarState] = Field(default_factory=list)
    peace_conference: PeaceConferenceState | None = None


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


class PreviewCountryState(ResponseModel):
    """预览响应的轻量国家投影（不含 provinces / action_availability 等大字段）。"""

    id: str
    name: str = ""
    display_name: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    relation_to_player: float = 0.0
    status_to_player: str = "active"


class TurnPreviewResponse(ResponseModel):
    # —— 原始字段 ——
    cabinet_predictions: dict[str, CabinetPrediction]
    stacking_consensus: StackingConsensus
    gmm_anomaly_score: float
    is_anomaly: bool
    anomaly_penalty_applied: bool = False
    risk_channels: dict[str, Any] = Field(default_factory=dict)
    # —— 扩展字段 ——
    budget_used: float
    budget_limit: float
    budget_valid: bool
    budget_breakdown: dict[str, float] = Field(default_factory=dict)
    gmm_threshold: float
    gmm_penalty_warning: str | None = None
    projected_deltas: dict[str, float] = Field(default_factory=dict)
    bayes_crisis_prob: float = 0.0
    brewing_situations: list[dict[str, Any]] = Field(default_factory=list)
    model_status: dict[str, Any] = Field(default_factory=dict)
    # —— v2 架构升级向后兼容字段 ——
    stability: float = 0.0
    stability_score: float = 50.0
    stability_tier: str = "常态"
    reputation: float = 50.0
    countries: dict[str, PreviewCountryState] = Field(default_factory=dict)
    call_results: list[CallToArmsResult] = Field(default_factory=list)


class DiplomacyActRequest(RequestModel):
    target_country: str
    action: DiplomacyAction
    peace_terms: list[str] | None = None
    # v2：号召盟友指定名单（None 表示沿用 v1 全部盟友依次结算）
    ally_ids: list[str] | None = None
    # v3 §5.2：和谈省份割让名单（配合 sue_peace 的积分预算会议）
    peace_provinces: list[str] | None = None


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
    brewing_situations: list[dict[str, Any]] = Field(default_factory=list)
    # —— 扩展字段 ——
    message: str = ""
    diplomacy_status: str = "neutral"
    war_result: WarResult | None = None
    neighbors: list[NeighborState] = Field(default_factory=list)
    map_states: dict[str, MapState] = Field(default_factory=dict)
    state_metrics: dict[str, float] = Field(default_factory=dict)
    victory_status: VictoryStatus = "ongoing"
    is_game_over: bool = False
    end_report: dict[str, Any] | None = None
    difficulty: Difficulty = "standard"
    diplomacy_availability: dict[str, dict[str, ActionAvailability]] = Field(default_factory=dict)
    active_wars: list[ActiveWar] = Field(default_factory=list)
    world_dispatches: list[WorldDispatch] = Field(default_factory=list)
    territory_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    minor_states: dict[str, MinorPolityState] = Field(default_factory=dict)
    crisis_countdown: CrisisCountdown = Field(default_factory=CrisisCountdown)
    regime_state: RegimeState | None = None
    # —— v2 架构升级向后兼容字段 ——
    stability: float = 0.0
    stability_score: float = 50.0
    stability_tier: str = "常态"
    reputation: float = 50.0
    countries: dict[str, CountryState] = Field(default_factory=dict)
    call_results: list[CallToArmsResult] = Field(default_factory=list)
    # —— v3 泛化战争 / 和谈会议（契约 §5）——
    wars: list[WarState] = Field(default_factory=list)
    peace_conference: PeaceConferenceState | None = None


class TurnNextRequest(RequestModel):
    sliders: dict[str, SliderValue] = Field(default_factory=dict)
    selected_event_option_id: str | None = None


class TurnNextResponse(ResponseModel):
    # —— 原始字段 ——
    year: int
    is_game_over: bool
    endless_mode: bool = False
    victory_status: VictoryStatus
    state_metrics: dict[str, float]
    triggered_event: ActiveEvent | None = None
    historical_diff: dict[str, Any] = Field(default_factory=dict)
    is_anomaly: bool = False
    anomaly_penalty_applied: bool = False
    # —— 扩展字段 ——
    current_turn: int
    budget_limit: float
    diplomacy_points: int
    difficulty: Difficulty = "standard"
    neighbors: list[NeighborState]
    map_states: dict[str, MapState]
    history_series: list[HistoryPoint]
    turn_summary: list[str] = Field(default_factory=list)
    selected_event_option_id: str | None = None
    applied_event_effects: dict[str, Any] = Field(default_factory=dict)
    brewing_situations: list[dict[str, Any]] = Field(default_factory=list)
    end_report: dict[str, Any] | None = None
    model_status: dict[str, Any] = Field(default_factory=dict)
    diplomacy_availability: dict[str, dict[str, ActionAvailability]] = Field(default_factory=dict)
    active_wars: list[ActiveWar] = Field(default_factory=list)
    world_dispatches: list[WorldDispatch] = Field(default_factory=list)
    territory_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    minor_states: dict[str, MinorPolityState] = Field(default_factory=dict)
    crisis_countdown: CrisisCountdown = Field(default_factory=CrisisCountdown)
    regime_state: RegimeState | None = None
    # —— v2 架构升级向后兼容字段 ——
    stability: float = 0.0
    stability_score: float = 50.0
    stability_tier: str = "常态"
    reputation: float = 50.0
    countries: dict[str, CountryState] = Field(default_factory=dict)
    call_results: list[CallToArmsResult] = Field(default_factory=list)
    # —— v3 泛化战争 / 和谈会议（契约 §5）——
    wars: list[WarState] = Field(default_factory=list)
    peace_conference: PeaceConferenceState | None = None


class ContinueEndlessResponse(ResponseModel):
    ok: bool = True
    endless_mode: bool = True
    is_game_over: bool = False
    victory_status: VictoryStatus = "ongoing"
    current_turn: int
    year: int
    diplomacy_points: int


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
    risk_channels: dict[str, Any] = Field(default_factory=dict)
    war_outcome_trusted: bool = False
    macro_reliability: dict[str, bool] = Field(default_factory=dict)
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
    initial_state: dict[str, float] = Field(default_factory=dict)
    player_cinc: float = 0.1
    neighbors_preview: list[dict[str, Any]] = Field(default_factory=list)
    risk_semantics: str = "crisis"
    war_outcome_trusted: bool = False
    regime_summary: EraRegimeSummary | None = None


class ModelsGuideResponse(ResponseModel):
    chapters: list[GuideChapter]
    generated_at: str = ""
    model_status: dict[str, Any] = Field(default_factory=dict)
    eras_catalog: list[EraCatalogEntry] = Field(default_factory=list)
    has_active_game: bool = False


# --------------------------------------------------------------------------- #
# v3 泛化战争 / 和谈会议（契约 §5.1 / §5.3）
# --------------------------------------------------------------------------- #


class WarState(ResponseModel):
    """单条战争记录（来源：``wars.serialize_wars``）。"""

    war_id: str
    name: str = ""
    initiated_by: str = "player"
    status: str = "active"
    start_turn: int = 0
    start_year: int = 0
    turn_count: int = 0
    attackers: list[str] = Field(default_factory=list)
    defenders: list[str] = Field(default_factory=list)
    attacker_names: list[str] = Field(default_factory=list)
    defender_names: list[str] = Field(default_factory=list)
    attacker_warscore: float = 0.0
    defender_warscore: float = 0.0
    player_side: str | None = None
    is_player_war: bool = False
    player_warscore: float | None = None
    warscore: dict[str, float] = Field(default_factory=dict)
    frontline: dict[str, float] = Field(default_factory=dict)
    war_exhaustion: dict[str, float] = Field(default_factory=dict)
    morale: dict[str, float] = Field(default_factory=dict)
    supply: dict[str, float] = Field(default_factory=dict)
    svm_win_rate: dict[str, float] = Field(default_factory=dict)
    svm_method: dict[str, str] = Field(default_factory=dict)
    provinces_occupied: dict[str, str] = Field(default_factory=dict)
    occupied_count: int = 0
    contested_provinces: list[str] = Field(default_factory=list)
    province_transfers: list[dict[str, Any]] = Field(default_factory=list)
    battle_report: str = ""


class PeaceConferenceState(ResponseModel):
    """和谈会议视图（来源：``peace.serialize_conference``）。"""

    war_id: str
    status: str = "missing"
    conference: dict[str, Any] = Field(default_factory=dict)
    budget: float = 0.0
    spent: float = 0.0
    remaining: float = 0.0
    shortfall: float = 0.0
    warscore: dict[str, float] = Field(default_factory=dict)
    turn_count: int = 0
    terms: list[dict[str, Any]] = Field(default_factory=list)
    provinces: list[dict[str, Any]] = Field(default_factory=list)
    enemy_acceptance: float = 0.0
    will_accept: bool = False
    refusal_reason: str = ""


# --------------------------------------------------------------------------- #
# v3 属国 / 殖民地（契约 §4.1 / §4.2）
# --------------------------------------------------------------------------- #


class SubjectState(ResponseModel):
    code: str
    display_name: str = ""
    name: str = ""
    overlord: str = ""
    subject_type: str = "vassal"
    loyalty: float = 50.0
    tribute_rate: float = 0.0
    created_turn: int = 0
    integration_progress: float = 0.0
    troops_available: bool = True
    garrison: float = 0.0
    provinces: list[str] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)


class ColonyState(ResponseModel):
    colony_id: str
    display_name: str = ""
    name: str = ""
    region: str = ""
    owner: str = ""
    provinces: list[str] = Field(default_factory=list)
    loyalty: float = 50.0
    investment: float = 0.0
    governor: str | None = None
    garrison: float = 0.0
    unrest: float = 0.0
    independence_progress: float = 0.0
    created_turn: int = 0
    history: list[str] = Field(default_factory=list)


class SubjectActRequest(RequestModel):
    code: str
    action: str
    params: dict[str, Any] = Field(default_factory=dict)


class SubjectActResponse(ResponseModel):
    success: bool
    message: str = ""
    applied: dict[str, Any] = Field(default_factory=dict)
    subjects: list[SubjectState] = Field(default_factory=list)
    colonies: list[ColonyState] = Field(default_factory=list)
    diplomacy_points: int = 0
    subject_income: dict[str, Any] = Field(default_factory=dict)


class ColonyActRequest(RequestModel):
    colony_id: str
    action: str
    params: dict[str, Any] = Field(default_factory=dict)


class ColonyActResponse(ResponseModel):
    success: bool
    message: str = ""
    applied: dict[str, Any] = Field(default_factory=dict)
    subjects: list[SubjectState] = Field(default_factory=list)
    colonies: list[ColonyState] = Field(default_factory=list)
    diplomacy_points: int = 0
    subject_income: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# v3 政体注册表查询（契约 §3.1）
# --------------------------------------------------------------------------- #


class PolitiesResponse(ResponseModel):
    player_country: str = ""
    diplomacy_points: int = 0
    reputation: float = 50.0
    polities: list[dict[str, Any]] = Field(default_factory=list)
    wars: list[WarState] = Field(default_factory=list)
    subjects: list[dict[str, Any]] = Field(default_factory=list)
    colonies: list[dict[str, Any]] = Field(default_factory=list)


class PolityDetailResponse(ResponseModel):
    code: str
    polity: dict[str, Any] = Field(default_factory=dict)
    relations: dict[str, float] = Field(default_factory=dict)
    treaties: list[dict[str, Any]] = Field(default_factory=list)
    action_availability: dict[str, Any] = Field(default_factory=dict)
    wars: list[WarState] = Field(default_factory=list)
    subjects: list[dict[str, Any]] = Field(default_factory=list)
    colonies: list[dict[str, Any]] = Field(default_factory=list)
