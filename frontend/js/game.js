/**
 * game.js — 对局编排：startEra / preview / nextTurn / xray / 地图载入。
 *
 * 状态一律写 store；视图层通过 subscribe 重绘，不在此处直接碰 DOM。
 */

import { api } from './api.js';
import { num, clamp } from './format.js';
import { store, isEngineBusy } from './state.js';
import { toast } from './toast.js';
import { renderLegend, resetDockScroll } from './hud/shell.js';
import { setPreviewStatus } from './hud/domestic.js';
import { hideMetricTip } from './hud/topbar.js';

let previewTimer = null;
let previewToken = 0;
let xrayToken = 0;
let previewController = null;
let xrayController = null;
let startInFlight = false;
let mapInstance = null;
let mapLoadToken = 0;

/** 引擎互斥锁（回合结算 / 外交 / 政体决议 / 剧本载入期间禁止并发写入）。 */
export { isEngineBusy };

/** 中止在途预览请求并作废其令牌（换局 / 推进回合 / 重排推演时调用）。 */
function cancelPreview() {
  clearTimeout(previewTimer);
  previewTimer = null;
  previewToken += 1;
  if (previewController) {
    previewController.abort();
    previewController = null;
  }
  if (store.game.previewPending) store.setGame({ previewPending: false });
}

/** 中止在途 xray 请求（令牌递增由 invalidateXray 统一负责）。 */
function abortXray() {
  xrayToken += 1;
  if (xrayController) {
    xrayController.abort();
    xrayController = null;
  }
}

const V2_DEFAULTS = Object.freeze({
  stability: 0,
  stabilityScore: 50,
  stabilityTier: '常态',
  reputation: 50,
  countries: {},
  stabilityEffects: null,
  provinceOverrides: {},
  featureFlags: { phase2_enabled: false },
  brewingSituations: [],
});

export function setMapInstance(instance) {
  mapInstance = instance;
  globalThis.__eraMap = instance;
}

export function getMapInstance() {
  return mapInstance;
}

/* -------------------------------------------------------------- 地图 */

export async function loadEraMap(center, zoom) {
  const map = mapInstance;
  if (!map) return;
  const token = ++mapLoadToken;
  store.setUi({ mapLoading: true });
  try {
    const url = store.game.mapGeojsonUrl;
    if (!url) throw new Error('后端未下发地图地址。');
    await map.load(url, { center, zoom, eraId: store.game.eraId });
    if (token !== mapLoadToken) return;
    map.setPlayerName(store.game.playerName);
    const provinces = map.getAllProvinces?.();
    if (provinces) store.setGame({ provinces });
    map.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
      countries: store.game.countries,
      provinceOverrides: store.game.provinceOverrides,
    });
    map.setMode(store.ui.mapMode);
    renderLegend();
  } catch (error) {
    toast(`地图载入失败：${error?.message || '未知错误'}`, 'error', 6000);
  } finally {
    if (token === mapLoadToken) store.setUi({ mapLoading: false });
  }
}

/* ------------------------------------------------- v2 稳定度 / 声誉状态 */

/** 提取后端 v2 字段；缺失时保留 fallback（默认值或当前值）。 */
export function extractV2State(data, fallback = store.game) {
  const base = { ...V2_DEFAULTS, ...(fallback && typeof fallback === 'object' ? fallback : {}) };
  const stability = num(data?.stability, NaN);
  const score = num(data?.stability_score, NaN);
  const reputation = num(data?.reputation, NaN);
  const countries = data?.countries;
  const stabilityEffects = data?.stability_effects;
  const provinceOverrides = data?.province_overrides;
  const featureFlags = data?.feature_flags;
  const brewingSituations = data?.brewing_situations;
  const subjects = data?.subjects;
  const colonies = data?.colonies;
  const wars = data?.wars;
  const subjectIncome = data?.subject_income;
  const peaceConference = data?.peace_conference;
  return {
    stability: Number.isFinite(stability) ? clamp(stability, -3, 3) : num(base.stability, V2_DEFAULTS.stability),
    stabilityScore: Number.isFinite(score) ? clamp(score, 0, 100) : num(base.stabilityScore, V2_DEFAULTS.stabilityScore),
    stabilityTier: typeof data?.stability_tier === 'string' && data.stability_tier.trim()
      ? data.stability_tier
      : (base.stabilityTier || V2_DEFAULTS.stabilityTier),
    reputation: Number.isFinite(reputation) ? clamp(reputation, 0, 100) : num(base.reputation, V2_DEFAULTS.reputation),
    countries: countries && typeof countries === 'object' && !Array.isArray(countries)
      ? countries
      : (base.countries || V2_DEFAULTS.countries),
    stabilityEffects: stabilityEffects && typeof stabilityEffects === 'object' && !Array.isArray(stabilityEffects)
      ? stabilityEffects
      : (base.stabilityEffects ?? V2_DEFAULTS.stabilityEffects),
    provinceOverrides: provinceOverrides && typeof provinceOverrides === 'object' && !Array.isArray(provinceOverrides)
      ? provinceOverrides
      : (base.provinceOverrides || V2_DEFAULTS.provinceOverrides),
    featureFlags: featureFlags && typeof featureFlags === 'object' && !Array.isArray(featureFlags)
      ? featureFlags
      : (base.featureFlags || V2_DEFAULTS.featureFlags),
    brewingSituations: Array.isArray(brewingSituations)
      ? brewingSituations
      : (Array.isArray(base.brewingSituations) ? base.brewingSituations : V2_DEFAULTS.brewingSituations),
    subjects: Array.isArray(subjects) ? subjects : (Array.isArray(base.subjects) ? base.subjects : []),
    colonies: Array.isArray(colonies) ? colonies : (Array.isArray(base.colonies) ? base.colonies : []),
    wars: Array.isArray(wars) ? wars : (Array.isArray(base.wars) ? base.wars : []),
    subjectIncome: (subjectIncome && typeof subjectIncome === 'object' && !Array.isArray(subjectIncome))
      ? subjectIncome
      : (base.subjectIncome ?? null),
    peaceConference: peaceConference === undefined
      ? (base.peaceConference ?? null)
      : (peaceConference && typeof peaceConference === 'object' ? peaceConference : null),
  };
}

/* -------------------------------------------------------------- 开局 */

function normalizeSliderDefs(defs) {
  if (!Array.isArray(defs)) return [];
  return defs.map((def, index) => {
    if (!def || typeof def !== 'object') return null;
    const min = num(def.min, 0);
    const max = num(def.max, 100);
    const step = num(def.step, 1);
    return {
      key: String(def.key ?? def.id ?? `policy_${index}`),
      label: String(def.label ?? def.key ?? ''),
      hint: String(def.hint ?? ''),
      description: String(def.description ?? ''),
      min,
      max,
      step: step > 0 ? step : 1,
      value: num(def.default ?? def.value, (min + max) / 2),
      cost: num(def.budget_cost, 0),
    };
  }).filter(Boolean);
}

export function normalizeNeighbors(raw) {
  const list = Array.isArray(raw) ? raw : [];
  return list.filter(Boolean).map((item) => {
    if (typeof item === 'string') return { code: item };
    return {
      code: String(item.code || ''),
      name: item.name || item.display_name || item.code,
      display_name: item.display_name || item.name || item.code,
      relation: item.relation,
      cinc: item.cinc,
      war_risk: item.war_risk,
      svm_win_rate: item.svm_win_rate,
      status: item.status,
      diplomacy_status: item.diplomacy_status,
      action_availability: item.action_availability && typeof item.action_availability === 'object'
        ? item.action_availability : undefined,
      occupied_by: item.occupied_by,
    };
  }).filter((item) => item.code);
}

export async function startEra(eraId, options = {}) {
  if (!eraId) return;
  if (startInFlight) {
    toast('剧本正在载入，请稍候。', 'warn');
    return;
  }
  if (isEngineBusy()) {
    toast('回合结算中，请稍候切换时代。', 'warn');
    return;
  }
  startInFlight = true;
  /* 换局前先清空在途的推演 / 透视：令牌失效 + AbortController 中止，
     避免上一局的响应在 resetGame 之后回写新局。 */
  cancelPreview();
  abortXray();

  const opts = typeof options === 'string'
    ? { difficulty: options }
    : (options && typeof options === 'object' ? options : {});
  const { showIntro = false, silent = false } = opts;
  const resolvedDifficulty = (opts.difficulty === 'hardcore' || opts.difficulty === 'standard')
    ? opts.difficulty
    : (store.game.difficulty === 'hardcore' ? 'hardcore' : 'standard');

  const { showMenuLoading, showMenuError, closeMainMenu, openIntroBriefing } = await import('./hud/menu.js');
  showMenuLoading('正在载入历史剧本与推演引擎…');
  store.setUi({ startingEra: eraId, startError: '' });

  try {
    const data = await api.startEra(eraId, resolvedDifficulty);
    const meta = data?.era_meta && typeof data.era_meta === 'object' ? data.era_meta : {};
    const sliderDefs = normalizeSliderDefs(meta.slider_defs);
    const sliders = {};
    for (const def of sliderDefs) sliders[def.key] = def.value;
    for (const [key, value] of Object.entries(data?.current_sliders || {})) {
      if (key in sliders && Number.isFinite(Number(value))) sliders[key] = Number(value);
    }

    const skin = ['era1', 'era2', 'era3', 'era4'].includes(meta.skin) ? meta.skin : 'era3';
    document.body.dataset.era = skin;
    hideMetricTip();

    const difficulty = data?.difficulty === 'hardcore' ? 'hardcore' : resolvedDifficulty;
    const initialDispatches = Array.isArray(data?.world_dispatches) ? data.world_dispatches : [];

    store.resetGame({
      eraId: data?.era_id || eraId,
      eraMeta: meta,
      difficulty,
      metricSpecs: meta.metric_specs && typeof meta.metric_specs === 'object' ? meta.metric_specs : {},
      introBriefing: meta.intro_briefing && typeof meta.intro_briefing === 'object' ? meta.intro_briefing : null,
      mapGeojsonUrl: data?.map_geojson_url || meta.map_geojson_url || '',
      playerCode: String(data?.player_country || meta.flag_id || ''),
      playerName: meta.player_country_name || String(data?.player_country || ''),
      flagId: meta.flag_id || String(data?.player_country || ''),
      year: data?.year ?? meta.start_year ?? null,
      currentTurn: num(data?.current_turn, 1),
      totalTurns: num(meta.total_turns, 0),
      budgetLimit: num(data?.budget_limit, NaN),
      budgetUsed: NaN,
      budgetBreakdown: {},
      budgetValid: true,
      gmmWarning: '',
      diplomacyPoints: num(data?.diplomacy_points, 0),
      stateMetrics: data?.state_metrics || {},
      metricDeltas: {},
      mapStates: data?.map_states || {},
      neighbors: normalizeNeighbors(data?.neighbors),
      diplomacyAvailability: data?.diplomacy_availability && typeof data.diplomacy_availability === 'object'
        ? data.diplomacy_availability : {},
      activeWars: Array.isArray(data?.active_wars) ? data.active_wars : [],
      worldDispatches: [],
      dispatchHistory: initialDispatches,
      territoryOverrides: data?.territory_overrides && typeof data.territory_overrides === 'object'
        ? data.territory_overrides : {},
      minorStates: data?.minor_states && typeof data.minor_states === 'object'
        ? data.minor_states : {},
      crisisCountdown: data?.crisis_countdown && typeof data.crisis_countdown === 'object'
        ? data.crisis_countdown : null,
      regimeState: data?.regime_state && typeof data.regime_state === 'object'
        ? data.regime_state : null,
      regimeBusy: false,
      ...extractV2State(data, V2_DEFAULTS),
      historySeries: Array.isArray(data?.history_series) ? data.history_series : [],
      sliderDefs,
      sliders,
      preview: null,
      xray: null,
      guide: store.game.guide,
      erasCatalog: store.game.erasCatalog,
      activeEvent: data?.active_event || null,
      selectedEventOptionId: null,
      selectedEventOption: null,
      endReport: null,
      victoryStatus: data?.victory_status || 'ongoing',
      gameOver: false,
      endlessMode: false,
      log: [{
        year: data?.year ?? meta.start_year,
        text: `剧本开幕：${meta.title || eraId} · ${meta.player_country_name || ''}（${difficulty === 'hardcore' ? '铁人硬核' : '历史标准'}）`,
        kind: 'era',
      }],
    });
    store.resetUi({
      dockTab: 'domestic',
      dockSub: null,
      dockStack: [],
      dockWide: false,
      dockCollapsed: false,
      mapMode: 'political',
      startingEra: null,
      selectedProvince: null,
    });
    /* 新剧本从面板顶部开始：绝不继承上一局的滚动偏移。 */
    resetDockScroll();

    closeMainMenu();
    await loadEraMap(
      Array.isArray(meta.map_center) ? meta.map_center : undefined,
      num(meta.map_zoom, NaN),
    );
    schedulePreview({ immediate: true });

    if (showIntro) {
      openIntroBriefing();
    } else if (store.game.activeEvent && !silent) {
      const { openEventCard } = await import('./hud/event.js');
      window.setTimeout(openEventCard, 420);
    }
  } catch (error) {
    store.setUi({ startingEra: null, startError: error?.message || '载入失败' });
    showMenuError(`剧本载入失败：${error?.message || '未知错误'}。请确认本地服务与模型包完整后重试。`);
  } finally {
    startInFlight = false;
  }
}

/* -------------------------------------------------------------- 推演 */

export function schedulePreview({ immediate = false } = {}) {
  if (!store.game.eraId || store.game.gameOver || store.game.nextLocked) return;
  clearTimeout(previewTimer);
  const token = ++previewToken;
  if (previewController) previewController.abort();
  const controller = new AbortController();
  previewController = controller;
  store.setGame({ previewPending: true });
  setPreviewStatus('推演中…', 'is-busy');
  previewTimer = setTimeout(async () => {
    try {
      const data = await api.previewTurn(store.game.eraId, store.game.sliders, controller.signal);
      if (token !== previewToken) return;
      applyPreview(data);
      setPreviewStatus('已推演', 'is-ok');
    } catch (error) {
      /* 被新一次推演 / 换局中止：交给新请求接管状态，不写失败提示。 */
      if (error?.name === 'AbortError') return;
      if (token === previewToken) setPreviewStatus('推演失败', 'is-error');
    } finally {
      if (previewController === controller) previewController = null;
      if (token === previewToken) store.setGame({ previewPending: false });
    }
  }, immediate ? 0 : 300);
}

function applyPreview(data) {
  const used = num(data?.budget_used, NaN);
  const limit = num(data?.budget_limit, NaN);
  const over = Number.isFinite(used) && Number.isFinite(limit) && used > limit;
  const explicitlyInvalid = data?.budget_valid === false;

  store.setGame({
    preview: data || {},
    budgetUsed: Number.isFinite(used) ? used : store.game.budgetUsed,
    budgetLimit: Number.isFinite(limit) ? limit : store.game.budgetLimit,
    budgetBreakdown: data?.budget_breakdown && typeof data.budget_breakdown === 'object'
      ? data.budget_breakdown : store.game.budgetBreakdown,
    budgetValid: !over && !explicitlyInvalid,
    gmmWarning: String(data?.gmm_penalty_warning || ''),
  });
}

/* -------------------------------------------------------------- 回合 */

export async function nextTurn() {
  const { game, ui } = store;
  if (game.nextLocked || ui.mapLoading || game.gameOver || !game.eraId) return;
  if (game.previewPending) {
    toast('政策影响推演中，请稍候再推进。', 'warn');
    return;
  }
  if (game.budgetValid === false) {
    toast('预算超限：请先下调政策投入再推进回合。', 'warn');
    return;
  }
  if (game.activeEvent && game.selectedEventOptionId === null) {
    const { openEventCard } = await import('./hud/event.js');
    openEventCard();
    toast('存在待决事件，请先做出抉择。', 'warn');
    return;
  }

  const selectedOptionId = game.activeEvent ? game.selectedEventOptionId : null;
  /* 推进回合前作废任何在途预览：迟到的 preview 响应会覆盖刚结算的新状态。 */
  cancelPreview();
  store.setGame({ nextLocked: true });

  let triggered = null;
  let ended = false;
  let failed = false;
  try {
    const data = await api.nextTurn(game.sliders, selectedOptionId);
    const previous = game.stateMetrics || {};
    const deltas = {};
    for (const key of ['economy', 'military', 'society', 'diplomacy']) {
      const before = Number(previous[key]);
      const after = Number(data.state_metrics?.[key]);
      deltas[key] = Number.isFinite(before) && Number.isFinite(after)
        ? Math.round((after - before) * 10) / 10 : 0;
    }

    triggered = data.triggered_event && typeof data.triggered_event === 'object'
      ? data.triggered_event : null;
    ended = Boolean(data.is_game_over);

    store.setGame({
      year: data.year ?? game.year,
      currentTurn: num(data.current_turn, game.currentTurn + 1),
      stateMetrics: data.state_metrics || game.stateMetrics,
      metricDeltas: deltas,
      diplomacyPoints: data.diplomacy_points ?? game.diplomacyPoints,
      budgetLimit: data.budget_limit ?? game.budgetLimit,
      mapStates: data.map_states || game.mapStates,
      neighbors: normalizeNeighbors(data.neighbors ?? game.neighbors),
      diplomacyAvailability: data.diplomacy_availability && typeof data.diplomacy_availability === 'object'
        ? data.diplomacy_availability : game.diplomacyAvailability,
      activeWars: Array.isArray(data.active_wars) ? data.active_wars : game.activeWars,
      territoryOverrides: data.territory_overrides && typeof data.territory_overrides === 'object'
        ? data.territory_overrides : game.territoryOverrides,
      minorStates: data.minor_states && typeof data.minor_states === 'object'
        ? data.minor_states : game.minorStates,
      crisisCountdown: data.crisis_countdown !== undefined ? data.crisis_countdown : game.crisisCountdown,
      regimeState: data.regime_state !== undefined ? data.regime_state : game.regimeState,
      ...extractV2State(data, game),
      historySeries: Array.isArray(data.history_series) ? data.history_series : game.historySeries,
      activeEvent: triggered,
      selectedEventOptionId: null,
      selectedEventOption: null,
      victoryStatus: data.victory_status || game.victoryStatus,
      gameOver: ended,
      endlessMode: Boolean(data.endless_mode ?? game.endlessMode),
      endReport: data.end_report || null,
    });
    invalidateXray();

    if (Array.isArray(data.world_dispatches) && data.world_dispatches.length) {
      store.pushDispatches(data.world_dispatches);
    }

    for (const line of data.turn_summary || []) {
      store.pushLog({ text: String(line), kind: 'turn' });
    }

    mapInstance?.setPlayerName(store.game.playerName);
    mapInstance?.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
      countries: store.game.countries,
      provinceOverrides: store.game.provinceOverrides,
    });
    mapInstance?.setMode(store.ui.mapMode);
    renderLegend();

    if (ended) toast('推演终局已生成。', 'ok');
  } catch {
    /* api.js 已统一提示；本轮未结算，不得用 schedulePreview 覆盖本地真实状态 */
    failed = true;
  } finally {
    store.setGame({ nextLocked: false });
    window.setTimeout(() => import('./charts.js').then(({ resizeAllCharts }) => resizeAllCharts()), 30);
  }

  if (failed) return;

  if (ended) {
    const { openEndReport } = await import('./hud/endreport.js');
    openEndReport();
  } else if (triggered) {
    const { openEventCard } = await import('./hud/event.js');
    window.setTimeout(openEventCard, 220);
  } else {
    schedulePreview({ immediate: true });
  }
}

/* -------------------------------------------------------------- 政体决议 */

export async function performRegimeAction(actionId) {
  const { game } = store;
  if (!actionId || !game.eraId || game.gameOver || game.regimeBusy || game.nextLocked) return null;
  store.setGame({ regimeBusy: true });
  try {
    const data = await api.regimeAct(actionId);
    if (!data?.success) {
      toast(data?.message || '政体决议尚在冷却中。', 'warn', 4200);
      if (data?.regime_state) store.setGame({ regimeState: data.regime_state });
      return data;
    }

    store.setGame({
      regimeState: data.regime_state || game.regimeState,
      budgetLimit: num(data.budget_limit, game.budgetLimit),
      stateMetrics: data.state_metrics || game.stateMetrics,
      neighbors: normalizeNeighbors(data.neighbors ?? game.neighbors),
      mapStates: data.map_states || game.mapStates,
      activeWars: Array.isArray(data.active_wars) ? data.active_wars : game.activeWars,
      diplomacyAvailability: data.diplomacy_availability && typeof data.diplomacy_availability === 'object'
        ? data.diplomacy_availability : game.diplomacyAvailability,
      ...extractV2State(data, game),
    });
    invalidateXray();

    if (Array.isArray(data.world_dispatches) && data.world_dispatches.length) {
      store.pushDispatches(data.world_dispatches);
    }
    if (data.message) {
      store.pushLog({ text: data.message, kind: 'turn' });
      toast(data.message, 'ok', 4800);
    }

    mapInstance?.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
      countries: store.game.countries,
      provinceOverrides: store.game.provinceOverrides,
    });
    mapInstance?.setMode(store.ui.mapMode);
    schedulePreview({ immediate: true });
    return data;
  } catch {
    /* api.js 已统一提示 */
    return null;
  } finally {
    store.setGame({ regimeBusy: false });
  }
}

/* -------------------------------------------------------------- 透视 */

/** 缓存与在途请求一起失效；透视页可见时由 xray 订阅自动重拉。 */
export function invalidateXray() {
  abortXray();
  if (store.game.xray !== null) store.setGame({ xray: null });
}

export async function fetchXray() {
  if (!store.game.eraId) return;
  abortXray();
  const token = xrayToken;
  const controller = new AbortController();
  xrayController = controller;
  try {
    const data = await api.xray(controller.signal);
    if (token !== xrayToken) return;
    store.setGame({ xray: data || {} });
  } catch (error) {
    /* 被换局 / 新一轮透视中止时静默丢弃；其余错误由 api.js 统一提示。 */
    if (error?.name === 'AbortError') return;
  } finally {
    if (xrayController === controller) xrayController = null;
  }
}

/**
 * 探测后端是否已有进行中的对局（优先读 /api/models/guide 的 has_active_game）。
 * 回退路径走 api.probeActiveGame()：409 无对局时静默返回 false，不弹错误 Toast。
 */
export async function probeActiveGame() {
  if (typeof store.game.guide?.has_active_game === 'boolean') {
    return store.game.guide.has_active_game;
  }
  try {
    return await api.probeActiveGame();
  } catch {
    return false;
  }
}

export async function loadEraCatalog() {
  try {
    const data = await api.modelGuide();
    store.setGame({
      guide: data,
      erasCatalog: Array.isArray(data?.eras_catalog) && data.eras_catalog.length
        ? data.eras_catalog : null,
    });
  } catch {
    store.setGame({ erasCatalog: null });
  }
}
