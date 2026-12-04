/**
 * state.js — 全局唯一状态树 + 订阅。
 *
 * 约定：
 *  - 对局数据（后端 6 个接口的产物）只在这里写；
 *  - UI 偏好（坞折叠、图层、观图模式）走 ui 字段并持久化到 localStorage；
 *  - 视图层通过 subscribe(key, fn) 按字段订阅，避免全量重绘。
 */

import { METRIC_KEYS } from './format.js';

const STORAGE_KEY = 'chronicle.ui.v2';

/** 不落盘的 ui 字段：这些是「本次会话」状态。 */
const NON_PERSISTED_UI = new Set([
  'mapLoading',
  'startingEra',
  'startError',
  'bootError',
  'diplomacyBusy',
  'pendingEventAfterTutorial',
]);

function emptyUi() {
  return {
    dockTab: 'domestic',          // domestic | intel | xray
    dockCollapsed: false,
    mapMode: 'political',
    hudHidden: false,             // 观图模式
    legendOpen: false,
    miniChartMetric: 'economy',
    mapLoading: false,
    startingEra: null,            // eraId，载入中
    startError: '',
    bootError: '',
    diplomacyBusy: false,
    pendingEventAfterTutorial: false,
  };
}

function emptyGame() {
  return {
    eraId: '',
    eraMeta: null,
    metricSpecs: {},
    introBriefing: null,
    mapGeojsonUrl: '',
    playerCode: '',
    playerName: '',
    flagId: '',
    year: null,
    currentTurn: 0,
    totalTurns: 0,
    budgetLimit: null,
    budgetUsed: null,
    budgetBreakdown: {},
    budgetValid: true,
    gmmWarning: '',
    diplomacyPoints: 0,
    stateMetrics: {},
    metricDeltas: {},
    mapStates: {},
    neighbors: [],
    historySeries: [],
    sliderDefs: [],
    sliders: {},
    preview: null,
    xray: null,
    guide: null,
    erasCatalog: null,
    activeEvent: null,
    selectedEventOptionId: null,
    selectedEventOption: null,
    eventArt: null,
    endReport: null,
    victoryStatus: 'ongoing',
    gameOver: false,
    log: [],
    previewPending: false,
    nextLocked: false,
    booted: false,
  };
}

const game = emptyGame();
const ui = emptyUi();

/** field → Set<listener> */
const listeners = new Map();
const anyListeners = new Set();

function notify(field) {
  const bucket = listeners.get(field);
  if (bucket) for (const fn of [...bucket]) fn(field);
  for (const fn of [...anyListeners]) fn(field);
}

/* ------------------------------------------------------------------ 订阅 */

export function subscribe(fields, fn) {
  const list = Array.isArray(fields) ? fields : [fields];
  for (const field of list) {
    if (!listeners.has(field)) listeners.set(field, new Set());
    listeners.get(field).add(fn);
  }
  return () => {
    for (const field of list) listeners.get(field)?.delete(fn);
  };
}

export function subscribeAny(fn) {
  anyListeners.add(fn);
  return () => anyListeners.delete(fn);
}

/* ------------------------------------------------------------------ 读写 */

export const store = {
  get game() { return game; },
  get ui() { return ui; },

  /** 写对局字段并通知。 */
  setGame(patch) {
    let changed = false;
    for (const [key, value] of Object.entries(patch)) {
      if (game[key] !== value) {
        game[key] = value;
        changed = true;
        notify(key);
      }
    }
    return changed;
  },

  /** 写 UI 偏好并通知（可持久化的字段同步落盘）。 */
  setUi(patch) {
    let changed = false;
    for (const [key, value] of Object.entries(patch)) {
      if (ui[key] !== value) {
        ui[key] = value;
        changed = true;
        notify(`ui.${key}`);
      }
    }
    if (changed) persistUi();
    return changed;
  },

  /** 替换整局状态（startEra）。 */
  resetGame(patch = {}) {
    Object.assign(game, emptyGame(), { booted: true }, patch);
    for (const key of Object.keys(game)) notify(key);
  },

  resetUi(patch = {}) {
    Object.assign(ui, emptyUi(), patch);
    for (const key of Object.keys(ui)) notify(`ui.${key}`);
    persistUi();
  },

  pushLog(entry) {
    const text = String(entry?.text ?? '').trim();
    if (!text) return;
    game.log = [{ year: entry.year ?? game.year, text, kind: entry.kind || 'info' }, ...game.log].slice(0, 60);
    notify('log');
  },
};

/* ------------------------------------------------------------------ 派生 */

export function metricSpec(key) {
  return game.metricSpecs?.[key] || {};
}

export function metricScore(key) {
  const raw = Number(game.stateMetrics?.[key]);
  return Number.isFinite(raw) ? raw : 0;
}

/** 历史基线评分（history_series 末点已带 baseline_*）。 */
export function baselineScore(key) {
  const series = game.historySeries;
  if (!Array.isArray(series) || !series.length) return null;
  const last = series[series.length - 1];
  const raw = Number(last?.[`baseline_${key}`]);
  return Number.isFinite(raw) ? raw : null;
}

export function neighborByCode(code) {
  const key = String(code || '').toUpperCase();
  return game.neighbors.find((item) => String(item.code).toUpperCase() === key) || null;
}

export function mapStateFor(code) {
  return game.mapStates?.[String(code || '').toUpperCase()] || {};
}

export function diplomacyActions() {
  const raw = game.eraMeta?.diplomacy_actions;
  if (!raw || typeof raw !== 'object') return [];
  return Object.entries(raw).map(([id, def]) => ({
    id,
    label: def?.label || id,
    cost: Number(def?.cost) || 0,
    relationDelta: Number(def?.relation_delta) || 0,
    warRiskDelta: Number(def?.war_risk_delta) || 0,
    stateEffects: def?.state_effects || null,
    isWar: id === 'declare_war',
  }));
}

export function isPlayer(code) {
  return String(code || '').toUpperCase() === String(game.playerCode || '').toUpperCase();
}

export function canAdvance() {
  return Boolean(game.eraId)
    && !game.gameOver
    && !game.nextLocked
    && !game.previewPending
    && !ui.mapLoading
    && !ui.startingEra
    && game.budgetValid !== false;
}

export function hasUndecidedEvent() {
  return Boolean(game.activeEvent) && game.selectedEventOptionId === null;
}

/** 本地化显示名：优先中文 display_name，其次映射表，最后代码。 */
export function displayName(code, ...candidates) {
  const CJK = /[\u3400-\u9fff]/;
  for (const value of candidates) {
    if (value && CJK.test(String(value))) return String(value);
  }
  return String(code || '未知政体');
}

export { METRIC_KEYS };

/* -------------------------------------------------------------- 持久化 */

function persistUi() {
  try {
    const payload = {};
    for (const [key, value] of Object.entries(ui)) {
      if (NON_PERSISTED_UI.has(key)) continue;
      payload[key] = value;
    }
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch {
    /* 隐私模式或配额耗尽时静默降级：偏好不落盘但本局可用 */
  }
}

export function restoreUi() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return;
    const defaults = emptyUi();
    for (const [key, value] of Object.entries(parsed)) {
      if (!(key in defaults) || NON_PERSISTED_UI.has(key)) continue;
      if (typeof value !== typeof defaults[key]) continue;
      ui[key] = value;
    }
  } catch {
    /* 存储损坏时保持默认偏好 */
  }
}
