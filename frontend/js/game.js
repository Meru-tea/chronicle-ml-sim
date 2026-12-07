/**
 * game.js — 对局编排：startEra / preview / nextTurn / xray / 地图载入。
 *
 * 状态一律写 store；视图层通过 subscribe 重绘，不在此处直接碰 DOM。
 */

import { api } from './api.js';
import { num, clamp } from './format.js';
import { store } from './state.js';
import { toast } from './toast.js';
import { EraMap } from './map.js';
import { renderLegend } from './hud/shell.js';
import { setPreviewStatus } from './hud/domestic.js';
import { hideMetricTip } from './hud/topbar.js';

let previewTimer = null;
let previewToken = 0;
let xrayToken = 0;
let mapInstance = null;
let mapLoadToken = 0;

/** 双引擎：'maplibre' 优先，'leaflet' 为经典回退。 */
const LEGACY_MAP_MODES = new Set(['political', 'crisis', 'diplomacy', 'development', 'anomaly']);

/** 视图层挂入的点选回调（由 main.js 注入，双引擎共用）。 */
const mapCallbacks = { onSelectCountry: null, onSelectProvince: null };

const V2_DEFAULTS = Object.freeze({
  stability: 0,
  stabilityScore: 50,
  stabilityTier: '常态',
  reputation: 50,
  countries: {},
});

function normalizeEngine(engine) {
  return engine === 'leaflet' ? 'leaflet' : 'maplibre';
}

function forwardCountrySelect(code) {
  if (typeof mapCallbacks.onSelectCountry === 'function') mapCallbacks.onSelectCountry(code);
}

function forwardProvinceSelect(province) {
  if (typeof mapCallbacks.onSelectProvince === 'function') {
    mapCallbacks.onSelectProvince(province);
    return;
  }
  store.setUi({ selectedProvince: province?.province_id || province?.id || province || null });
}

function clearMapHost() {
  const host = document.getElementById('map');
  if (!host) return;
  host.innerHTML = '';
  host.className = '';
  delete host._leaflet_id;
  globalThis.__eraMap = null;
}

function destroyMapInstance(instance) {
  if (!instance) return;
  try {
    if (typeof instance.destroy === 'function') instance.destroy();
    else instance.map?.remove?.();
  } catch {
    /* 已销毁的实例直接忽略 */
  }
}

/** 组装经典 Leaflet 引擎（旧 EraMap 无 destroy，用 map.remove 清理）。 */
function createLeafletMap() {
  if (typeof L === 'undefined') {
    toast('Leaflet 本地库未载入，地图不可用。', 'error', 6000);
    return null;
  }
  const map = new EraMap('map', { onSelectCountry: forwardCountrySelect });
  map.__engine = 'leaflet';
  if (!LEGACY_MAP_MODES.has(store.ui.mapMode)) store.setUi({ mapMode: 'political' });
  return map;
}

export function setMapInstance(instance) {
  mapInstance = instance;
}

export function getMapInstance() {
  return mapInstance;
}

/**
 * 按 store.ui.mapEngine 装配地图（幂等）：
 * 同引擎直接复用；否则销毁旧实例、清空容器后新建。
 * MapLibre 构造失败（含 WebGL 不可用）时自动回退 EraMap 并轻量提示。
 */
export async function ensureMapEngine(options = {}) {
  if (typeof options.onSelectCountry === 'function') {
    mapCallbacks.onSelectCountry = options.onSelectCountry;
  }
  if (typeof options.onSelectProvince === 'function') {
    mapCallbacks.onSelectProvince = options.onSelectProvince;
  }

  const target = normalizeEngine(options.engine ?? store.ui.mapEngine);
  if (mapInstance && mapInstance.__engine === target) return mapInstance;

  destroyMapInstance(mapInstance);
  mapInstance = null;
  clearMapHost();

  let instance = null;
  if (target === 'maplibre') {
    try {
      const { MapLibreEraMap } = await import('./map/engine.js');
      instance = new MapLibreEraMap('map', {
        onSelectCountry: forwardCountrySelect,
        onSelectProvince: forwardProvinceSelect,
      });
      instance.__engine = 'maplibre';
    } catch (error) {
      instance = null;
      store.setUi({ mapEngine: 'leaflet' });
      toast(`矢量地图引擎初始化失败，已自动切换经典地图：${error?.message || '未知错误'}`, 'warn', 5600);
    }
  }

  if (!instance) {
    instance = createLeafletMap();
    if (!instance) return null;
    if (store.ui.mapEngine !== 'leaflet') store.setUi({ mapEngine: 'leaflet' });
  }

  mapInstance = instance;
  globalThis.__eraMap = instance;
  return instance;
}

/* -------------------------------------------------------------- 地图 */

export async function loadEraMap(center, zoom) {
  let map = await ensureMapEngine({ engine: store.ui.mapEngine });
  if (!map) return;
  const token = ++mapLoadToken;
  store.setUi({ mapLoading: true });
  try {
    const url = store.game.mapGeojsonUrl;
    if (!url) throw new Error('后端未下发地图地址。');
    try {
      await map.load(url, { center, zoom, eraId: store.game.eraId });
    } catch (error) {
      if (map.__engine !== 'maplibre') throw error;
      // 载入 / WebGL 初始化失败的兜底：销毁失败实例并平滑回退经典引擎。
      toast(`矢量地图载入失败，已回退经典地图：${error?.message || '未知错误'}`, 'warn', 6000);
      store.setUi({ mapEngine: 'leaflet' });
      map = await ensureMapEngine({ engine: 'leaflet' });
      if (!map) throw error;
      await map.load(url, { center, zoom });
    }
    if (token !== mapLoadToken) return;
    map.setPlayerName(store.game.playerName);
    map.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
    });
    map.setMode(store.ui.mapMode);
    renderLegend();
  } catch (error) {
    toast(`地图载入失败：${error?.message || '未知错误'}`, 'error', 6000);
  } finally {
    if (token === mapLoadToken) store.setUi({ mapLoading: false });
  }
}

/** 切换地图引擎并重新载入当前时代（未开局时只换引擎与图例）。 */
export async function switchMapEngine(nextEngine) {
  const target = normalizeEngine(nextEngine);
  if (store.ui.mapEngine !== target) store.setUi({ mapEngine: target });
  const map = await ensureMapEngine({ engine: target });
  if (!map) return null;
  if (store.game.eraId) {
    const meta = store.game.eraMeta || {};
    await loadEraMap(
      Array.isArray(meta.map_center) ? meta.map_center : undefined,
      num(meta.map_zoom, NaN),
    );
  } else {
    renderLegend();
  }
  return map;
}

/* ------------------------------------------------- v2 稳定度 / 声誉状态 */

/** 提取后端 v2 字段；缺失时保留 fallback（默认值或当前值）。 */
export function extractV2State(data, fallback = store.game) {
  const base = { ...V2_DEFAULTS, ...(fallback && typeof fallback === 'object' ? fallback : {}) };
  const stability = num(data?.stability, NaN);
  const score = num(data?.stability_score, NaN);
  const reputation = num(data?.reputation, NaN);
  const countries = data?.countries;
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
  if (store.game.nextLocked) {
    toast('回合结算中，请稍候切换时代。', 'warn');
    return;
  }

  const opts = typeof options === 'string'
    ? { difficulty: options }
    : (options && typeof options === 'object' ? options : {});
  const { showIntro = false, silent = false } = opts;
  const resolvedDifficulty = (opts.difficulty === 'hardcore' || opts.difficulty === 'standard')
    ? opts.difficulty
    : (store.game.difficulty === 'hardcore' ? 'hardcore' : 'standard');

  const { showMenuLoading, showMenuError, closeMainMenu, openIntroBriefing } = await import('./hud/menu.js');
  showMenuLoading('载入 era 配置与 sklearn 模型包（首次约需数秒）');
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
      log: [{
        year: data?.year ?? meta.start_year,
        text: `剧本开幕：${meta.title || eraId} · ${meta.player_country_name || ''}（${difficulty === 'hardcore' ? '铁人硬核' : '历史标准'}）`,
        kind: 'era',
      }],
    });
    store.resetUi({
      dockTab: 'domestic',
      dockCollapsed: false,
      mapMode: 'political',
      mapEngine: normalizeEngine(store.ui.mapEngine),
      startingEra: null,
    });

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
  }
}

/* -------------------------------------------------------------- 推演 */

export function schedulePreview({ immediate = false } = {}) {
  if (!store.game.eraId || store.game.gameOver) return;
  clearTimeout(previewTimer);
  const token = ++previewToken;
  store.setGame({ previewPending: true });
  setPreviewStatus('推演中…', 'is-busy');
  previewTimer = setTimeout(async () => {
    try {
      const data = await api.previewTurn(store.game.eraId, store.game.sliders);
      if (token !== previewToken) return;
      applyPreview(data);
      setPreviewStatus('已推演', 'is-ok');
    } catch {
      if (token === previewToken) setPreviewStatus('推演失败', 'is-error');
    } finally {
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
  store.setGame({ nextLocked: true });

  let triggered = null;
  let ended = false;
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
      endReport: data.end_report || null,
    });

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
    });
    mapInstance?.setMode(store.ui.mapMode);
    renderLegend();

    if (ended) toast('推演终局已生成。', 'ok');
  } catch {
    /* api.js 已统一提示 */
  } finally {
    store.setGame({ nextLocked: false });
    window.setTimeout(() => import('./charts.js').then(({ resizeAllCharts }) => resizeAllCharts()), 30);
  }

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
  if (!actionId || !game.eraId || game.gameOver || game.regimeBusy) return null;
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

export async function fetchXray() {
  if (!store.game.eraId) return;
  const token = ++xrayToken;
  try {
    const data = await api.xray();
    if (token !== xrayToken) return;
    store.setGame({ xray: data || {} });
  } catch {
    /* api.js 已统一提示 */
  }
}

/** 探测后端是否已有进行中的对局（优先读 /api/models/guide 的 has_active_game 避免首次加载触发 409）。 */
export async function probeActiveGame() {
  if (typeof store.game.guide?.has_active_game === 'boolean') {
    return store.game.guide.has_active_game;
  }
  try {
    await api.xray();
    return true;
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
