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
  'selectedProvince',
  'testOccupationMode',
  'dockSub',                    // 当前左栏子页 id（刷新回顶层）
  'dockStack',                  // 左栏钻取栈 [{id,title,tab,wide,params}]（刷新回顶层）
]);

function emptyUi() {
  return {
    dockTab: 'domestic',          // domestic | regime | diplomacy | military | intel | xray
    dockSub: null,                // 当前子页 id：province / country / subjects / colony / peace
    dockStack: [],                // 面包屑数组（不落盘）
    dockWide: false,              // 宽模式（外交 / 和谈子页）：--dock-wide-w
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
    selectedProvince: null,       // 会话级选中省份（不落盘）
    testOccupationMode: false,    // 会话级：省份占领斜纹测试预览开关（不落盘）
  };
}

function emptyGame() {
  return {
    eraId: '',
    eraMeta: null,
    difficulty: 'standard',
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
    diplomacyAvailability: {},
    activeWars: [],
    worldDispatches: [],
    dispatchHistory: [],
    territoryOverrides: {},
    minorStates: {},
    /* 属国 / 殖民地 / 泛化战争 / 和谈会议：后端 B2/B3 下发的序列化列表，前端缺省为空 */
    subjects: [],
    colonies: [],
    wars: [],
    subjectIncome: null,          // subject_income 汇总（economy / military / diplomacy / per_subject）
    peaceConference: null,
    crisisCountdown: null,
    regimeState: null,
    regimeBusy: false,
    stability: 0,
    stabilityScore: 50,
    stabilityTier: '常态',
    reputation: 50,
    countries: {},
    provinces: {},                // 地图引擎载入后的省份字典（getAllProvinces）
    provinceOverrides: {},        // 后端下发的省份级占领 / 归属覆写
    stabilityEffects: null,       // 后端下发的稳定度四维影响（缺省时本地公式计算）
    featureFlags: { phase2_enabled: false },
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
    brewingSituations: [],        // 酝酿中的局势（Top 3 预警，后端下发）
    eventArt: null,
    endReport: null,
    victoryStatus: 'ongoing',
    gameOver: false,
    endlessMode: false,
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

/**
 * 批量通知：同一次写入涉及多个字段时，先写完所有变更键，
 * 再把监听器去重（同一回调只跑一次），消除半更新状态的多次重绘。
 * 回调参数为本次变更的字段数组（历史单字段字符串调用方均忽略此参数）。
 */
function notifyMany(fields) {
  if (!fields.length) return;
  const targets = new Set();
  for (const field of fields) {
    const bucket = listeners.get(field);
    if (bucket) for (const fn of bucket) targets.add(fn);
  }
  for (const fn of anyListeners) targets.add(fn);
  for (const fn of targets) {
    try {
      fn(fields.length === 1 ? fields[0] : fields.slice());
    } catch (error) {
      console.error('[state] listener error', error);
    }
  }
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

  /** 写对局字段并通知（批量写入时只广播一次）。 */
  setGame(patch) {
    const changed = [];
    for (const [key, value] of Object.entries(patch)) {
      if (game[key] !== value) {
        game[key] = value;
        changed.push(key);
      }
    }
    notifyMany(changed);
    return changed.length > 0;
  },

  /** 写 UI 偏好并通知（可持久化的字段同步落盘）。 */
  setUi(patch) {
    const changed = [];
    for (const [key, value] of Object.entries(patch)) {
      if (ui[key] !== value) {
        ui[key] = value;
        changed.push(`ui.${key}`);
      }
    }
    if (changed.length) {
      notifyMany(changed);
      persistUi();
    }
    return changed.length > 0;
  },

  /** 替换整局状态（startEra）：写完再一次性通知。 */
  resetGame(patch = {}) {
    Object.assign(game, emptyGame(), { booted: true }, patch);
    notifyMany(Object.keys(game));
  },

  resetUi(patch = {}) {
    Object.assign(ui, emptyUi(), patch);
    notifyMany(Object.keys(ui).map((key) => `ui.${key}`));
    persistUi();
  },

  pushLog(entry) {
    const text = String(entry?.text ?? '').trim();
    if (!text) return;
    game.log = [{ year: entry.year ?? game.year, text, kind: entry.kind || 'info' }, ...game.log].slice(0, 60);
    notify('log');
  },

  /** 记录世界外交速报：最新批次供右上浮条展示，完整历史永久写入情报坞。 */
  pushDispatches(list) {
    if (!Array.isArray(list) || !list.length) return;
    const seen = new Set(game.dispatchHistory.map((item) => item.id || `${item.turn}|${item.actor_code}|${item.kind}|${item.title}`));
    const fresh = [];
    for (const raw of list) {
      if (!raw || typeof raw !== 'object') continue;
      const key = raw.id || `${raw.turn ?? game.currentTurn}|${raw.actor_code ?? ''}|${raw.kind ?? ''}|${raw.title ?? ''}`;
      if (seen.has(key)) continue;
      seen.add(key);
      fresh.push({ ...raw, id: key });
    }
    if (!fresh.length) return;
    game.worldDispatches = fresh.slice(0, 6);
    game.dispatchHistory = [...fresh, ...game.dispatchHistory].slice(0, 60);
    notify('worldDispatches');
    notify('dispatchHistory');
  },

  dismissDispatch(id) {
    if (!id) {
      game.worldDispatches = [];
    } else {
      game.worldDispatches = game.worldDispatches.filter((item) => item.id !== id);
    }
    notify('worldDispatches');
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

export function availabilityFor(code) {
  const key = String(code || '').toUpperCase();
  const top = game.diplomacyAvailability?.[key] || game.diplomacyAvailability?.[code];
  if (top && typeof top === 'object') return top;
  const neighbor = neighborByCode(code);
  if (neighbor?.action_availability && typeof neighbor.action_availability === 'object') {
    return neighbor.action_availability;
  }
  return {};
}

export function activeWarFor(code) {
  const key = String(code || '').toUpperCase();
  if (!key || !Array.isArray(game.activeWars)) return null;
  return game.activeWars.find((w) => String(w?.enemy_code || '').toUpperCase() === key) || null;
}

export const WARTIME_ACTIONS = Object.freeze([
  { id: 'war_offensive', label: '正面强攻', cost: 1, stance: 'offensive', group: 'tactic', hint: '以 RBF SVM 强攻争夺前线（高战分、高经济/社会损耗）' },
  { id: 'war_flank', label: '侧翼穿插', cost: 1, stance: 'flank', group: 'tactic', hint: '高风险迂回包抄：胜率 ≥ 48% 或敌补给偏低时重创敌方补给线' },
  { id: 'war_defensive', label: '纵深固守', cost: 1, stance: 'defensive', group: 'tactic', hint: '稳固防线、大幅回升己方士气并降低厌战度' },
  { id: 'war_blockade', label: '破交封锁', cost: 1, stance: 'blockade', group: 'tactic', hint: '持续切断敌军补给线并削弱其国力，抬升后续 SVM 胜率' },
  { id: 'war_guerrilla', label: '敌后游击', cost: 1, stance: null, group: 'strategic', hint: '激活敌后游击网：持续损耗敌军补给与兵力，国内代价低' },
  { id: 'war_call_ally', label: '号召盟友', cost: 0, stance: null, group: 'strategic', hint: '0 外交点 · 按战局胜率消耗盟国好感度，低胜算可能拒战并撕盟' },
  { id: 'war_mobilize', label: '战时总动员', cost: 1, stance: null, group: 'strategic', hint: '紧急拉升军力 +9、士气 +10%（经济 -5、社会 -4、警惕 GMM 异常）' },
  { id: 'sue_peace', label: '停战和谈', cost: 1, stance: null, group: 'peace', hint: '打开勾选式和约条款谈判（割地 / 赔款 / 裁军 / 解放小国）' },
]);

export const MINOR_ACTIONS = Object.freeze([
  { id: 'guarantee_independence', label: '担保独立', cost: 1, hint: '提升小国抵抗意志 +15，大幅抬高大国吞并门槛并威慑施压' },
  { id: 'court_minor', label: '拉拢建交', cost: 1, hint: '提升对我国倾向 +22，巩固小国自主意愿并获小额外交声望' },
  { id: 'aid_resistance', label: '军援抵抗', cost: 1, hint: '消耗少量经济输血助战，保卫战进度 +28% 并消耗侵略大国国力' },
  { id: 'minor_trade', label: '贸易特许', cost: 1, hint: '需倾向 ≥ +10；即刻经济 +1.5，此后每回合提供 +0.7 商路红利' },
  { id: 'demand_vassalage', label: '要求朝贡 / 纳入势力范围', cost: 2, hint: 'ML 接受度达标可变为己方附庸（每回合经济/军事加成，但会激怒周边大国）' },
]);

export function minorByCode(code) {
  if (!code) return null;
  const map = game.minorStates;
  if (!map || typeof map !== 'object') return null;
  return map[code] || map[String(code).toUpperCase()] || null;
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

/**
 * 引擎是否正处于不可并发写入的阶段（回合结算 / 外交 / 政体决议 / 剧本载入）。
 * game.js、hud/subjects.js、hud/province.js 共享同一判定，避免局部写 store 造成半更新。
 */
export function isEngineBusy() {
  return Boolean(game.nextLocked || ui.diplomacyBusy || game.regimeBusy || ui.startingEra);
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
