/**
 * hud.js — 主入口：协调 api.js / map.js / charts.js，驱动整套单屏 HUD。
 *
 * 状态机要点：
 *  - 滑块 300ms 防抖 -> /api/turn/preview -> 预算超限即锁“推进回合”。
 *  - 推进回合防连点：请求期间锁按钮并显示“结算中…”，地图与 HUD 重绘后才解锁。
 *  - 算法透视 / 模型图鉴双开关；左右抽屉折叠后重算 ECharts 尺寸。
 */

import { api, onApiError } from './api.js';
import { EraMap } from './map.js';
import { renderFlagSvg, loadFlagManifest } from './flags.js';
import { MenuController } from './menu.js';
import { TutorialGuide } from './tutorial.js';
import {
  renderCabinetChart,
  renderLdaChart,
  renderGmmGauge,
  renderFeatureImportanceChart,
  renderFinalComparisonChart,
  renderCcpAlphaChart,
  resizeAllCharts,
} from './charts.js';

/* --------------------------------------------------------------------------
   静态时代剧本（地图 / 模型 / 皮肤均由后端 era_meta 覆盖）
   -------------------------------------------------------------------------- */
const ERA_CARDS = [
  {
    id: 'era1_ancient',
    skin: 'era1',
    title: '伯里克利时代',
    country: '雅典',
    code: 'ATH',
    startYear: -431,
    mapUrl: '/data/maps/world_bc400.geojson',
    center: [38, 22],
    zoom: 4,
  },
  {
    id: 'era2_renaissance',
    skin: 'era2',
    title: '威尼斯共和国',
    country: '威尼斯',
    code: 'VEN',
    startYear: 1400,
    mapUrl: '/data/maps/world_1400.geojson',
    center: [43, 14],
    zoom: 4,
  },
  {
    id: 'era3_imperial',
    skin: 'era3',
    title: '德意志帝国',
    country: '德意志帝国',
    code: 'DEU',
    startYear: 1914,
    mapUrl: '/data/maps/world_1914.geojson',
    center: [48, 14],
    zoom: 4,
  },
  {
    id: 'era4_modern',
    skin: 'era4',
    title: '大韩民国',
    country: '韩国',
    code: 'KOR',
    startYear: 1994,
    mapUrl: '/data/maps/world_1994.geojson',
    center: [36, 122],
    zoom: 4,
  },
];

const METRICS = [
  { key: 'economy', label: '经济' },
  { key: 'military', label: '军事' },
  { key: 'society', label: '社会' },
  { key: 'diplomacy', label: '外交' },
];

const DELTA_LABELS = { economy: '经济', military: '军事', society: '社会', diplomacy: '外交' };

const PLAYER_DISPLAY_NAMES = {
  ATH: '雅典·提洛同盟',
  VEN: '威尼斯共和国',
  DEU: '德意志帝国',
  KOR: '大韩民国',
};

const CODE_DISPLAY_NAMES = {
  ATH: '雅典',
  VEN: '威尼斯共和国',
  DEU: '德意志帝国',
  KOR: '大韩民国',
  GBR: '大不列颠',
  FRA: '法兰西第三共和国',
  RUS: '俄罗斯帝国',
  AUT: '奥匈帝国',
  OTT: '奥斯曼帝国',
  SPA: '西班牙',
  USA: '美利坚合众国',
  JPN: '大日本帝国',
  CHN: '大清帝国',
  PER: '波斯',
  COR: '科林斯',
  THE: '底比斯',
  GEN: '热那亚',
  HRE: '神圣罗马帝国',
  PAP: '教宗国',
  IMF: '国际货币基金组织',
  GRC: '希腊',
  ITA: '意大利',
};

const CJK_PATTERN = /[\u3400-\u9fff]/;

/** 后端个别邻国字段仍是英文名时，优先采用中文显示名或代码映射。 */
function localizedName(code, ...candidates) {
  for (const value of candidates) {
    if (value && CJK_PATTERN.test(String(value))) return String(value);
  }
  return CODE_DISPLAY_NAMES[String(code || '').toUpperCase()] || candidates.find(Boolean) || code;
}

const NUMERIC_MAPPING = {
  3: 'σ(w·x+b) → 0–100% 开战风险热力',
  4: '叶节点危机率 → 史官白话判词',
  5: '隐层输出 → 四维指标预测',
  6: '胜率概率 → 外交卡 RBF SVM 胜率',
  7: '后验 P(C|x) → 动态事件触发概率',
  8: '元学习器输出 → 顶部 Stacking 共识',
  9: '簇中心距离 → 发展流派着色',
  10: '线性判别投影 / 对数似然 → 决策空间与黑天鹅刻度',
};

const DEFAULT_DIPLOMACY_ACTIONS = [
  { id: 'alliance', name: '缔结同盟', cost: 30, desc: '共同防御，关系大幅提升，开战风险下降。' },
  { id: 'trade_pact', name: '贸易协定', cost: 20, desc: '开放商路，经济与社会指标受益。' },
  { id: 'non_aggression_pact', name: '互不侵犯', cost: 15, desc: '外交调解，短期压制军事摩擦。' },
  { id: 'deterrence', name: '军事威慑', cost: 25, desc: '以武力施压，风险与关系同时波动。' },
  { id: 'declare_war', name: '宣战', cost: 10, desc: '进入战争状态，由 RBF SVM 决算胜负。' },
];

const state = {
  eraId: null,
  eraMeta: null,
  mapGeojsonUrl: null,
  playerCode: null,
  playerName: '',
  year: null,
  currentTurn: 0,
  totalTurns: 0,
  budgetLimit: null,
  budgetUsed: null,
  budgetValid: true,
  gmmWarning: '',
  diplomacyPoints: 0,
  stateMetrics: {},
  metricDeltas: {},
  metricSpecs: {},
  introBriefing: null,
  mapStates: {},
  neighbors: [],
  historySeries: [],
  sliderDefs: [],
  sliders: {},
  preview: null,
  xray: null,
  guide: null,
  activeEvent: null,
  selectedEventOptionId: null,
  selectedEventOption: null,
  eventOptions: [],
  endReport: null,
  victoryStatus: 'ongoing',
  gameOver: false,
  log: [],
  layerMode: 'political',
  xrayOn: false,
  nextLocked: false,
  previewPending: false,
  mapLoading: false,
  booted: false,
};

let worldMap = null;
let previewTimer = null;
let previewToken = 0;
let xrayToken = 0;
let lastFocused = null;
let menu = null;
let tutorial = null;
let erasCatalog = null;
let pendingEventAfterTutorial = false;
let introCloseTimer = null;
let eventArtManifest = null;
let eventArtManifestPromise = null;
let eventEffectTip = null;

const EVENT_ART_MANIFEST_URL = 'assets/events/manifest.json';

/* --------------------------------------------------------------------------
   工具
   -------------------------------------------------------------------------- */
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function num(value, fallback = NaN) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function riskUnit(value) {
  if (value && typeof value === 'object') {
    return riskUnit(value.war_risk ?? value.risk ?? value.probability ?? value.value ?? value.p ?? 0);
  }
  const n = num(value, 0);
  return clamp(n > 1.0001 && n <= 100 ? n / 100 : n, 0, 1);
}

function riskPercent(value) {
  return Math.round(riskUnit(value) * 1000) / 10;
}

function riskText(value) {
  const n = riskPercent(value);
  return `${n}%`;
}

function metricPercent(value) {
  const n = num(value, 0);
  return clamp(n > 0 && n <= 1.2 ? n * 100 : n, 0, 100);
}

function fixed(value, digits = 1) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}

function signed(value, digits = 1) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
}

function yearText(value) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  if (Number.isFinite(n) && n < 0) return `前 ${Math.abs(n)}`;
  return String(value);
}

/** 顶部时间牌：公元前 431 年 / 1905 年。 */
function yearFullText(value) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  return n < 0 ? `公元前 ${Math.abs(n)} 年` : `${n} 年`;
}

/* --------------------------------------------------------------------------
   双层物理指标：内部 0–100 评分 ↔ era_meta.metric_specs 物理量
   -------------------------------------------------------------------------- */
const METRIC_FALLBACK_SPEC = {
  title: '',
  physical_min: 0,
  physical_max: 100,
  unit: '',
  precision: 0,
  signed: false,
  tiers: [
    { max: 25, label: '危急', tone: 'danger' },
    { max: 50, label: '吃紧', tone: 'warning' },
    { max: 75, label: '稳固', tone: 'ok' },
    { max: 100, label: '鼎盛', tone: 'accent' },
  ],
  defeat_threshold: 20,
  victory_threshold: null,
  meaning: '',
  drivers: '',
};

function metricSpecFor(key) {
  const raw = state.metricSpecs?.[key];
  if (!raw || typeof raw !== 'object') return { ...METRIC_FALLBACK_SPEC, title: DELTA_LABELS[key] || key };
  return { ...METRIC_FALLBACK_SPEC, ...raw, title: raw.title || DELTA_LABELS[key] || key };
}

function metricScore(key) {
  return clamp(num(state.stateMetrics?.[key], 0), 0, 100);
}

function metricPhysicalValue(spec, score) {
  const min = num(spec.physical_min, 0);
  const max = num(spec.physical_max, 100);
  return min + (clamp(score, 0, 100) / 100) * (max - min);
}

function formatPhysical(spec, value) {
  const digits = clamp(Math.round(num(spec.precision, 0)), 0, 4);
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  const sign = spec.signed && n > 0 ? '+' : '';
  const number = `${sign}${n.toFixed(digits)}`;
  const unit = String(spec.unit || '');
  if (!unit) return number;
  return /%$/.test(unit) ? `${number}${unit}` : `${number} ${unit}`;
}

function metricTier(spec, score) {
  const tiers = Array.isArray(spec.tiers) && spec.tiers.length
    ? spec.tiers
    : METRIC_FALLBACK_SPEC.tiers;
  for (const tier of tiers) {
    if (score <= num(tier.max, 100)) {
      return { label: String(tier.label || ''), tone: String(tier.tone || 'accent') };
    }
  }
  const last = tiers[tiers.length - 1];
  return { label: String(last?.label || ''), tone: String(last?.tone || 'accent') };
}

function baselineScore(key) {
  const series = state.historySeries;
  if (!Array.isArray(series) || !series.length) return null;
  const point = series[series.length - 1];
  const raw = point?.[`baseline_${key}`];
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function metricTipHtml(key) {
  const spec = metricSpecFor(key);
  const score = metricScore(key);
  const physical = formatPhysical(spec, metricPhysicalValue(spec, score));
  const tier = metricTier(spec, score);
  const delta = num(state.metricDeltas?.[key], 0);
  const defeat = Number(spec.defeat_threshold);
  const victory = spec.victory_threshold === null || spec.victory_threshold === undefined
    ? null
    : Number(spec.victory_threshold);
  const baseline = baselineScore(key);
  const baselineText = baseline === null
    ? '暂无史实基线'
    : `${score >= baseline ? '+' : ''}${(score - baseline).toFixed(1)} 分`;
  const failureMargin = Number.isFinite(defeat) ? score - defeat : null;
  const victoryGap = victory !== null && Number.isFinite(victory) ? score - victory : null;

  const thresholdRows = [];
  if (failureMargin !== null) {
    thresholdRows.push(`<span class="fail">失败红线 ${defeat} · 余量 ${failureMargin >= 0 ? '+' : ''}${failureMargin.toFixed(1)}</span>`);
  }
  if (victoryGap !== null) {
    thresholdRows.push(`<span class="win">通关金线 ${victory} · ${victoryGap >= 0 ? `超出 +${victoryGap.toFixed(1)}` : `尚差 ${Math.abs(victoryGap).toFixed(1)}`}</span>`);
  }

  return `
    <div class="mt-head">
      <span class="mt-title">${escapeHtml(spec.title)}</span>
      <span class="mt-tier tone-${escapeHtml(tier.tone)}" style="color:var(--${escapeHtml(tier.tone === 'accent' ? 'accent' : tier.tone)})">${escapeHtml(tier.label)}</span>
    </div>
    <p class="mt-meaning">${escapeHtml(spec.meaning || '该指标由时代模型推演，暂无历史释义。')}</p>
    <div class="mt-grid">
      <span class="k">物理量</span><span class="v"><b>${escapeHtml(physical)}</b></span>
      <span class="k">内部模型评分</span><span class="v">${score.toFixed(1)} / 100</span>
      <span class="k">本回合变化</span><span class="v">${delta > 0.05 ? '▲ +' : delta < -0.05 ? '▼ ' : '◆ '}${delta.toFixed(1)} 分</span>
      <span class="k">相对史实基线</span><span class="v">${baseline === null ? '—' : baselineText}</span>
    </div>
    <div class="mt-thresholds">${thresholdRows.join('') || '<span>无失败/达标阈值</span>'}</div>
    <div class="mt-drivers"><span class="mt-label">驱动来源</span>${escapeHtml(spec.drivers || '由本时代 Stacking 内阁与宏观回归器共同驱动。')}</div>
    <div class="mt-baseline"><span class="mt-label">史实对照</span>${baseline === null
      ? '尚无真实历史基线切片。'
      : `当前 ${score.toFixed(1)} 分，史实同期 ${baseline.toFixed(1)} 分，差值 <b>${baselineText}</b>。`}</div>`;
}

function showMetricTip(anchor, key) {
  const tip = $('#metric-tip');
  if (!tip || !anchor) return;
  tip.innerHTML = metricTipHtml(key);
  tip.hidden = false;
  const rect = anchor.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const left = clamp(rect.left + rect.width / 2 - width / 2, 8, window.innerWidth - width - 8);
  const below = rect.bottom + 10;
  const top = below + height > window.innerHeight - 8 ? rect.top - height - 10 : below;
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(Math.max(8, top))}px`;
}

function hideMetricTip() {
  const tip = $('#metric-tip');
  if (tip) tip.hidden = true;
}

function turnSummaryText(summary) {
  if (!summary) return '';
  if (typeof summary === 'string') return summary;
  if (typeof summary === 'object') {
    return summary.summary || summary.text || summary.headline || summary.message || summary.title || '';
  }
  return '';
}

function extractRiskValue(source) {
  if (source === null || source === undefined) return null;
  if (typeof source === 'number') return source;
  if (typeof source === 'object') {
    return source.war_risk ?? source.risk ?? source.probability ?? source.value ?? null;
  }
  return null;
}

function debounce(fn, wait) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

/* --------------------------------------------------------------------------
   Toast / 模态框
   -------------------------------------------------------------------------- */
function toast(message, type = 'info', ttl = 4200) {
  const root = $('#toast-root');
  if (!root) return;
  const node = document.createElement('div');
  node.className = `toast${type && type !== 'info' ? ` is-${type}` : ''}`;
  node.textContent = message;
  root.append(node);
  while (root.children.length > 4) root.firstElementChild?.remove();
  setTimeout(() => node.remove(), ttl);
}

let modalLocked = false;

function openModal({ html, className = '', onMount = null, dismissible = true }) {
  const root = $('#modal-root');
  if (!root) return null;
  modalLocked = !dismissible;
  lastFocused = document.activeElement;
  root.innerHTML = `
    <div class="modal-card ${className}" role="dialog" aria-modal="true">
      <button type="button" class="modal-close" aria-label="关闭">×</button>
      ${html}
    </div>`;
  root.hidden = false;
  const card = root.querySelector('.modal-card');
  const close = () => closeModal();
  if (dismissible) {
    card.querySelector('.modal-close')?.addEventListener('click', close);
    root.onclick = (event) => {
      if (event.target === root) close();
    };
  } else {
    card.querySelector('.modal-close')?.remove();
    root.onclick = null;
  }
  if (typeof onMount === 'function') onMount(card);
  return card;
}

function closeModal() {
  const root = $('#modal-root');
  if (!root || root.hidden) return;
  hideEventEffectTip(true);
  modalLocked = false;
  root.hidden = true;
  root.innerHTML = '';
  root.onclick = null;
  if (lastFocused && typeof lastFocused.focus === 'function') {
    try { lastFocused.focus(); } catch { /* ignore */ }
  }
}

/* --------------------------------------------------------------------------
   顶部 HUD / 预算 / 指标
   -------------------------------------------------------------------------- */
function badgeFor(metricKey) {
  const badges = state.eraMeta?.ml_badges;
  if (!badges) return '';
  let raw = null;
  if (Array.isArray(badges)) {
    const found = badges.find((item) => {
      if (!item || typeof item !== 'object') return false;
      return [item.key, item.metric, item.id, item.field].includes(metricKey);
    });
    raw = found ? (found.label ?? found.model ?? found.name ?? found.value) : null;
  } else if (typeof badges === 'object') {
    raw = badges[metricKey]
      ?? badges[`${metricKey}_model`]
      ?? Object.entries(badges).find(([key]) => key.toLowerCase().includes(metricKey))?.[1];
  } else if (typeof badges === 'string') {
    raw = badges;
  }
  if (raw === null || raw === undefined) {
    const fallback = {
      economy: { model: 'macro_regressor', label: '岭回归 / GBDT 宏观推演' },
      military: { model: 'war_outcome_model', label: 'RBF SVC 国力决算' },
      society: { model: 'neural_minister', label: 'MLP 神经大臣' },
      diplomacy: { model: 'war_risk_model', label: 'Logistic 风险归因' },
    }[metricKey];
    if (!fallback) return '';
    const match = Array.isArray(badges)
      ? badges.find((item) => String(item?.model || '').includes(fallback.model))
      : null;
    return match?.label || fallback.label;
  }
  if (typeof raw === 'string') return raw;
  if (Array.isArray(raw)) return raw.join(' · ');
  if (typeof raw === 'object') {
    return raw.label || raw.name || raw.model || raw.model_name || (Array.isArray(raw.models) ? raw.models.join(' · ') : '');
  }
  return String(raw);
}

function renderTopbar() {
  const card = ERA_CARDS.find((item) => item.id === state.eraId) || ERA_CARDS[2];
  const meta = state.eraMeta || {};
  const playerCode = state.playerCode || card.code;
  const playerName = state.playerName || meta.player_country_name || card.country;

  const flagBox = $('#player-flag');
  if (flagBox && flagBox.dataset.code !== playerCode) {
    flagBox.innerHTML = renderFlagSvg(playerCode, { size: 50, name: playerName });
    flagBox.dataset.code = playerCode;
  }
  const codeLabel = $('#player-code-label');
  if (codeLabel) codeLabel.textContent = '操控国';
  const nameLabel = $('#player-name');
  if (nameLabel) nameLabel.textContent = playerName;
  $('#year-label').textContent = yearFullText(state.year ?? card.startYear);

  const total = num(state.totalTurns, 0);
  const turn = num(state.currentTurn, 0);
  $('#turn-label').textContent = state.eraId
    ? `回合 ${turn || '—'} / ${total || '—'}`
    : '等待剧本载入';
  const progress = total > 0 ? clamp((turn / total) * 100, 0, 100) : 0;
  $('#turn-progress-fill').style.width = `${progress}%`;

  $('#metrics').innerHTML = METRICS.map(({ key }) => {
    const spec = metricSpecFor(key);
    const score = metricScore(key);
    const tier = metricTier(spec, score);
    const delta = num(state.metricDeltas?.[key], 0);
    const deltaCls = delta > 0.05 ? 'up' : delta < -0.05 ? 'down' : 'flat';
    const deltaArrow = delta > 0.05 ? '▲' : delta < -0.05 ? '▼' : '◆';
    const deltaText = `${deltaArrow} ${delta > 0 ? '+' : ''}${delta.toFixed(1)}`;
    const physical = escapeHtml(formatPhysical(spec, metricPhysicalValue(spec, score)));
    const badge = badgeFor(key);
    const defeat = Number(spec.defeat_threshold);
    const victory = spec.victory_threshold === null || spec.victory_threshold === undefined
      ? null
      : Number(spec.victory_threshold);
    const thresholds = [
      Number.isFinite(defeat)
        ? `<b class="metric-threshold is-defeat" style="left:${clamp(defeat, 0, 100)}%" title="失败红线 ${defeat}"></b>`
        : '',
      victory !== null && Number.isFinite(victory)
        ? `<b class="metric-threshold is-victory" style="left:${clamp(victory, 0, 100)}%" title="通关达标线 ${victory}"></b>`
        : '',
    ].join('');
    return `
      <article class="metric metric-${key}" data-metric="${key}" tabindex="0"
               aria-label="${escapeHtml(spec.title)} ${physical}，${escapeHtml(tier.label)}">
        <div class="metric-head">
          <span class="metric-label">${escapeHtml(spec.title)}</span>
          <span class="metric-tier tone-${escapeHtml(tier.tone)}">${escapeHtml(tier.label)}</span>
        </div>
        <div class="metric-read">
          <span class="metric-value">${physical}</span>
          <span class="metric-delta ${deltaCls}">${deltaText}</span>
        </div>
        <div class="metric-track">
          <i style="width:${clamp(score, 0, 100)}%"></i>
          ${thresholds}
        </div>
        <div class="metric-score"><span>模型评分</span><b>${score.toFixed(1)}</b><span>/ 100</span></div>
        ${badge ? `<div class="ml-badge" title="算法透视：${escapeHtml(badge)}">${escapeHtml(badge)}</div>` : ''}
      </article>`;
  }).join('');

  $('#diplomacy-points').textContent = Number.isFinite(Number(state.diplomacyPoints))
    ? String(state.diplomacyPoints)
    : '—';

  renderBudget();

  const btnNext = $('#btn-next');
  const blocked = state.nextLocked || state.previewPending || state.mapLoading || state.gameOver || !state.eraId || state.budgetValid === false;
  btnNext.disabled = blocked;
  btnNext.classList.toggle('is-busy', state.nextLocked);
  btnNext.textContent = state.nextLocked
    ? '结算中…'
    : state.gameOver ? '推演结束' : '推进回合';

  const btnXray = $('#btn-xray');
  btnXray.classList.toggle('is-active', state.xrayOn);
  btnXray.setAttribute('aria-pressed', String(state.xrayOn));
  document.body.classList.toggle('xray-enabled', state.xrayOn);
}

function renderBudget() {
  const limit = num(state.budgetLimit, NaN);
  const used = num(state.budgetUsed, NaN);
  const known = Number.isFinite(limit) && Number.isFinite(used);
  const over = known && used > limit;
  const ratio = known ? (limit > 0 ? clamp((used / limit) * 100, 0, 100) : 100) : 0;

  const fill = $('#budget-fill');
  const cardFill = $('#budget-card-fill');
  fill.style.width = `${ratio}%`;
  cardFill.style.width = `${ratio}%`;
  fill.parentElement.classList.toggle('is-over', over);
  cardFill.parentElement.classList.toggle('is-over', over);

  $('#budget-text').textContent = known ? `${Math.round(used)} / ${Math.round(limit)}` : `— / ${Number.isFinite(limit) ? Math.round(limit) : '—'}`;
  $('#budget-card-value').textContent = known ? `${Math.round(used)} / ${Math.round(limit)}` : `— / ${Number.isFinite(limit) ? Math.round(limit) : '—'}`;

  const warning = $('#budget-warning');
  const messages = [];
  if (over) {
    messages.push(`预算超限 ${Math.round(used - limit)} 点。推进回合已锁定，请下调政策投入。`);
  }
  if (state.gmmWarning) messages.push(state.gmmWarning);
  if (messages.length) {
    warning.hidden = false;
    warning.textContent = messages.join(' ');
  } else {
    warning.hidden = true;
    warning.textContent = '';
  }
}

/* --------------------------------------------------------------------------
   左侧政策滑块
   -------------------------------------------------------------------------- */
function normalizeSliderDefs(defs) {
  if (!Array.isArray(defs)) return [];
  return defs.map((def, index) => {
    if (!def || typeof def !== 'object') return null;
    const key = String(def.key ?? def.id ?? def.name ?? `policy_${index}`);
    const min = num(def.min, 0);
    const max = num(def.max, 100);
    const step = num(def.step, 1);
    const fallback = num(def.value ?? def.default ?? def.current, (min + max) / 2);
    return {
      key,
      label: String(def.label ?? def.name ?? key),
      min,
      max,
      step: step > 0 ? step : 1,
      value: clamp(fallback, min, max),
      unit: String(def.unit ?? ''),
      desc: String(def.description ?? def.desc ?? def.effect ?? ''),
      cost: num(def.budget_cost ?? def.budget ?? def.weight, NaN),
    };
  }).filter(Boolean);
}

function sliderValueText(def, value) {
  const digits = def.step < 1 ? 1 : 0;
  return `${Number(value).toFixed(digits)}${def.unit}`;
}

function renderSliders() {
  const list = $('#slider-list');
  if (!list) return;
  const defs = state.sliderDefs;
  if (!defs.length) {
    list.innerHTML = '<p class="empty-note">后端尚未下发 slider_defs，无法显示政策滑块。</p>';
    return;
  }

  list.innerHTML = defs.map((def) => {
    const value = num(state.sliders[def.key], def.value);
    const span = def.max - def.min;
    const pct = span > 0 ? clamp(((value - def.min) / span) * 100, 0, 100) : 0;
    const cost = Number.isFinite(def.cost) ? `<span class="slider-cost">预算 +${def.cost}</span>` : '';
    return `
      <div class="slider-row">
        <div class="slider-top">
          <label class="slider-name" for="slider-${escapeHtml(def.key)}">${escapeHtml(def.label)}</label>
          <output class="slider-value" id="slider-out-${escapeHtml(def.key)}">${escapeHtml(sliderValueText(def, value))}</output>
        </div>
        <input id="slider-${escapeHtml(def.key)}" data-slider-key="${escapeHtml(def.key)}"
               type="range" min="${def.min}" max="${def.max}" step="${def.step}" value="${value}"
               style="--pct:${pct}%">
        <div class="slider-meta">
          <span>${escapeHtml(def.desc || `范围 ${def.min} — ${def.max}${def.unit}`)}</span>
          ${cost}
        </div>
      </div>`;
  }).join('');

  for (const input of list.querySelectorAll('input[data-slider-key]')) {
    input.addEventListener('input', () => {
      const key = input.dataset.sliderKey;
      const value = Number(input.value);
      state.sliders[key] = value;
      const def = state.sliderDefs.find((item) => item.key === key);
      if (def) {
        const span = def.max - def.min;
        const pct = span > 0 ? clamp(((value - def.min) / span) * 100, 0, 100) : 0;
        input.style.setProperty('--pct', `${pct}%`);
        const output = document.getElementById(`slider-out-${key}`);
        if (output) output.textContent = sliderValueText(def, value);
      }
      setPreviewStatus('待推演', '');
      schedulePreview();
    });
  }
}

function setPreviewStatus(text, className = '') {
  const el = $('#preview-state');
  if (!el) return;
  el.textContent = text;
  el.className = `preview-state${className ? ` ${className}` : ''}`;
}

function renderProjected() {
  const container = $('#projected-deltas');
  if (!container) return;
  const deltas = state.preview?.projected_deltas;
  if (!deltas || typeof deltas !== 'object') {
    container.innerHTML = '<span class="empty-note">拖动滑块后显示预测</span>';
    return;
  }
  const keys = ['economy', 'military', 'society', 'diplomacy'];
  const rows = keys.map((key) => {
    if (!(key in deltas)) return '';
    const raw = deltas[key];
    const value = typeof raw === 'object' && raw !== null
      ? num(raw.delta ?? raw.change ?? raw.value, NaN)
      : num(raw, NaN);
    if (!Number.isFinite(value)) return '';
    const cls = value > 0.0001 ? 'up' : value < -0.0001 ? 'down' : 'flat';
    return `<div class="projected-item"><span>${DELTA_LABELS[key]}</span><b class="${cls}">${signed(value)}</b></div>`;
  }).filter(Boolean);
  container.innerHTML = rows.length ? rows.join('') : '<span class="empty-note">本回合无显著变化</span>';
}

/* --------------------------------------------------------------------------
   右侧摘要 / 邻国 / 事件日志
   -------------------------------------------------------------------------- */
function renderSummary() {
  const summary = $('#politics-summary');
  if (!summary) return;

  const preview = state.preview || {};
  const xray = state.xray || {};
  const consensus = preview.stacking_consensus ?? xray.stacking_consensus;
  const bayes = preview.bayes_crisis_prob ?? xray.bayes_crisis_prob;
  const gmmScore = preview.gmm_anomaly_score ?? xray.gmm_anomaly_score;
  const anomaly = preview.is_anomaly ?? xray.is_anomaly;
  const budgetKnown = Number.isFinite(num(state.budgetUsed, NaN)) && Number.isFinite(num(state.budgetLimit, NaN));
  const over = budgetKnown && Number(state.budgetUsed) > Number(state.budgetLimit);

  const cells = [
    {
      label: 'Stacking 共识',
      value: consensus === null || consensus === undefined ? '—' : riskText(consensus),
      cls: riskPercent(consensus) >= 60 ? 'is-bad' : riskPercent(consensus) >= 35 ? 'is-warn' : 'is-good',
    },
    {
      label: 'Bayes 危机后验',
      value: bayes === null || bayes === undefined ? '—' : riskText(bayes),
      cls: riskPercent(bayes) >= 60 ? 'is-bad' : riskPercent(bayes) >= 35 ? 'is-warn' : '',
    },
    {
      label: 'GMM 异常',
      value: anomaly === true ? '黑天鹅' : anomaly === false ? '常态' : (gmmScore === undefined ? '—' : fixed(gmmScore, 2)),
      cls: anomaly === true ? 'is-bad' : '',
    },
    {
      label: '预算状态',
      value: over ? '超限' : budgetKnown ? '合规' : '待推演',
      cls: over ? 'is-bad' : budgetKnown ? 'is-good' : '',
    },
  ];

  summary.innerHTML = eventDecisionCardHtml() + cells.map((cell) => `
    <div class="summary-cell">
      <span class="k">${cell.label}</span>
      <span class="v ${cell.cls}">${escapeHtml(cell.value)}</span>
    </div>`).join('');

  renderNeighbors();
  renderEventLog();
}

function renderNeighbors() {
  const container = $('#neighbor-brief');
  if (!container) return;
  const list = state.neighbors;
  if (!Array.isArray(list) || !list.length) {
    container.innerHTML = '<p class="empty-note">暂无邻国情报</p>';
    return;
  }

  container.innerHTML = list.map((neighbor) => {
    const code = String(neighbor.code || '');
    const stateFor = state.mapStates?.[code] || {};
    const relation = neighbor.relation ?? stateFor.relation;
    const risk = neighbor.war_risk ?? stateFor.war_risk;
    const riskValue = riskPercent(risk);
    const riskCls = riskValue >= 65 ? 'risk-high' : riskValue >= 35 ? 'risk-mid' : 'risk-low';
    const riskLabel = riskValue >= 65 ? '高风险' : riskValue >= 35 ? '警戒' : '稳定';
    const name = localizedName(code, stateFor.display_name, neighbor.name, neighbor.display_name);
    return `
      <button type="button" class="neighbor-row" data-country-code="${escapeHtml(code)}">
        <span class="neighbor-flag">${renderFlagSvg(code, { size: 22, name })}</span>
        <span class="neighbor-meta">
          <span class="neighbor-name">${escapeHtml(name)}</span>
          <span class="neighbor-rel">关系 ${relation === undefined || relation === null ? '—' : Math.round(Number(relation))} · 胜率 ${riskText(neighbor.svm_win_rate ?? stateFor.svm_win_rate)}</span>
        </span>
        <span class="risk-chip ${riskCls}">${riskLabel}</span>
      </button>`;
  }).join('');
}

function renderEventLog() {
  const list = $('#event-log');
  if (!list) return;
  if (!state.log.length) {
    list.innerHTML = '<li class="empty-note">尚无事件</li>';
    return;
  }
  list.innerHTML = state.log.slice(0, 10).map((entry) => `
    <li><em>${escapeHtml(entry.year ?? '')}</em>${entry.text ? `<strong>${escapeHtml(entry.text)}</strong>` : ''}</li>`).join('');
}

function pushLog(text, { year = state.year, silent = false } = {}) {
  const clean = String(text || '').trim();
  if (!clean) return;
  state.log.unshift({ year: yearText(year), text: clean });
  if (!silent) renderEventLog();
}

/* --------------------------------------------------------------------------
   预览（300ms 防抖）
   -------------------------------------------------------------------------- */
function schedulePreview({ immediate = false } = {}) {
  if (!state.eraId || state.gameOver) return;
  clearTimeout(previewTimer);
  const token = ++previewToken;
  state.previewPending = true;
  renderTopbar();
  setPreviewStatus('推演中…', 'is-busy');
  previewTimer = setTimeout(async () => {
    try {
      const data = await api.previewTurn(state.eraId, state.sliders);
      if (token !== previewToken) return;
      applyPreview(data);
      setPreviewStatus('已推演', 'is-ok');
    } catch {
      if (token === previewToken) setPreviewStatus('推演失败', 'is-error');
    } finally {
      if (token === previewToken) {
        state.previewPending = false;
        renderTopbar();
      }
    }
  }, immediate ? 0 : 300);
}

function applyPreview(data) {
  state.preview = data || {};

  const used = num(data?.budget_used, NaN);
  const limit = num(data?.budget_limit, NaN);
  if (Number.isFinite(used)) state.budgetUsed = used;
  if (Number.isFinite(limit)) state.budgetLimit = limit;

  const over = Number.isFinite(used) && Number.isFinite(limit) && used > limit;
  const explicitlyInvalid = data?.budget_valid === false;
  state.budgetValid = !over && !explicitlyInvalid;
  state.gmmWarning = String(data?.gmm_penalty_warning || '');

  renderBudget();
  renderProjected();
  renderSummary();
  renderTopbar();

  if (state.xrayOn) {
    renderXrayLive();
  }
}

function renderXrayLive() {
  const preview = state.preview || {};
  if (preview.cabinet_predictions) {
    renderCabinetChart('chart-cabinet', preview.cabinet_predictions, preview.stacking_consensus);
  }
  if (preview.gmm_anomaly_score !== undefined) {
    renderGmmGauge('chart-gmm', {
      gmm_anomaly_score: preview.gmm_anomaly_score,
      gmm_threshold: preview.gmm_threshold ?? state.xray?.gmm_threshold,
      is_anomaly: preview.is_anomaly,
    });
  }
}

/* --------------------------------------------------------------------------
   算法透视
   -------------------------------------------------------------------------- */
async function fetchXray() {
  if (!state.eraId) return;
  const token = ++xrayToken;
  try {
    const data = await api.xray();
    if (token !== xrayToken) return;
    state.xray = data || {};
    if (state.xrayOn) {
      renderXray();
      setTimeout(resizeAllCharts, 30);
    }
    renderSummary();
  } catch {
    /* 统一错误提示已由 api.js 广播 */
  }
}

function renderXray() {
  const preview = state.preview || {};
  const xray = state.xray || {};

  renderCabinetChart(
    'chart-cabinet',
    preview.cabinet_predictions || xray.cabinet_predictions || {},
    preview.stacking_consensus ?? xray.stacking_consensus,
  );
  renderLdaChart('chart-lda', xray.lda_projection || {});

  renderGmmGauge('chart-gmm', {
    gmm_anomaly_score: preview.gmm_anomaly_score ?? xray.gmm_anomaly_score,
    gmm_threshold: preview.gmm_threshold ?? xray.gmm_threshold,
    is_anomaly: preview.is_anomaly ?? xray.is_anomaly,
  });

  const verdict = xray.cart_verdict;
  const verdictBox = $('#cart-verdict');
  if (verdictBox) {
    if (!verdict) {
      verdictBox.innerHTML = '等待模型判词…';
    } else if (typeof verdict === 'string') {
      verdictBox.textContent = verdict;
    } else {
      const text = verdict.verdict || verdict.text || verdict.summary || verdict.label || verdict.decision || '模型已给出判词。';
      const path = verdict.path || verdict.rule_path || verdict.decision_path || verdict.route;
      const pathText = Array.isArray(path) ? path.join(' → ') : path;
      verdictBox.innerHTML = `
        <span>${escapeHtml(text)}</span>
        ${pathText ? `<span class="verdict-path">决策路径：${escapeHtml(pathText)}</span>` : ''}`;
    }
  }

  const knnBox = $('#knn-matches');
  const matches = Array.isArray(xray.knn_matches) ? xray.knn_matches.slice(0, 3) : [];
  if (knnBox) {
    knnBox.innerHTML = matches.length
      ? matches.map((match, index) => {
        const who = `${match.country || match.name || '未知'} · ${match.year ?? '—'}`;
        const tag = match.label || match.tag || match.status || '';
        const distance = match.distance ?? match.dist ?? match.similarity;
        return `
          <div class="knn-item">
            <span class="rank">0${index + 1}</span>
            <span class="who">${escapeHtml(who)}</span>
            <span class="tag">${escapeHtml(tag)}</span>
            <span class="dist">${distance === undefined ? '' : `d=${fixed(distance, 2)}`}</span>
          </div>`;
      }).join('')
      : '<p class="empty-note">暂无历史相似切片</p>';
  }

  const importances = xray.feature_importances || xray.logistic_attributions || {};
  renderFeatureImportanceChart('chart-feature-importance', importances);
}

function toggleXray() {
  state.xrayOn = !state.xrayOn;
  document.body.classList.toggle('xray-enabled', state.xrayOn);
  renderTopbar();
  if (state.xrayOn) {
    if (document.body.classList.contains('right-collapsed')) toggleDrawer('right');
    renderXray();
    if (!state.xray) fetchXray();
    setTimeout(() => {
      renderXray();
      resizeAllCharts();
    }, 330);
  } else {
    setTimeout(resizeAllCharts, 30);
  }
}

/* --------------------------------------------------------------------------
   地图 / 图层
   -------------------------------------------------------------------------- */
function ensureMap() {
  if (worldMap) return worldMap;
  if (typeof L === 'undefined') {
    toast('Leaflet 本地库未载入，地图不可用。', 'error', 6000);
    return null;
  }
  worldMap = new EraMap('map', {
    onSelectCountry: (code) => openDiplomacyModal(code),
  });
  return worldMap;
}

async function loadEraMap(center, zoom) {
  const map = ensureMap();
  if (!map) return;
  state.mapLoading = true;
  renderTopbar();
  try {
    const url = state.mapGeojsonUrl
      || state.eraMeta?.map_geojson_url
      || state.eraMeta?.map_url
      || ERA_CARDS.find((c) => c.id === state.eraId)?.mapUrl;
    await map.load(url, { center, zoom });
    map.setPlayerName(state.playerName);
    map.setStates(state.mapStates, state.playerCode, state.neighbors);
    map.setMode(state.layerMode);
    renderLegend();
  } catch (error) {
    toast(`地图载入失败：${error.message}`, 'error', 6000);
  } finally {
    state.mapLoading = false;
    renderTopbar();
  }
}

function renderLegend() {
  const container = $('#map-legend');
  if (!container) return;
  if (!worldMap) {
    container.innerHTML = '<span class="empty-note">等待地图载入</span>';
    return;
  }
  const legend = worldMap.getLegend() || {};
  const parts = [];
  if (legend.caption) {
    parts.push(`<div class="legend-caption"><span>${escapeHtml(legend.caption)}</span><span></span></div>`);
  }
  if (legend.gradient) {
    parts.push(`<div class="legend-gradient" style="background:linear-gradient(90deg,${legend.gradient.join(',')})"></div>`);
    if (legend.labels) {
      parts.push(`<div class="legend-caption"><span>${escapeHtml(legend.labels[0] ?? '')}</span><span>${escapeHtml(legend.labels[1] ?? '')}</span></div>`);
    }
  }
  for (const item of legend.items || []) {
    const style = item.style === 'solid'
      ? `border-top-color:${item.color}`
      : item.style === 'dashed' ? `border-top-color:${item.color}` : `background:${item.color}`;
    const cls = item.style ? ` line-${item.style}` : '';
    parts.push(`
      <div class="legend-row">
        <span class="legend-swatch${cls}" style="${style}"></span>
        <span>${escapeHtml(item.label)}</span>
      </div>`);
  }
  container.innerHTML = parts.join('') || '<span class="empty-note">—</span>';
}

function selectLayer(mode) {
  if (!['political', 'crisis', 'diplomacy', 'development', 'anomaly'].includes(mode)) return;
  state.layerMode = mode;
  for (const button of $$('.layer-btn')) {
    button.classList.toggle('is-active', button.dataset.mode === mode);
  }
  if (worldMap) {
    worldMap.setMode(mode);
    worldMap.invalidateSize();
  }
  renderLegend();
}

/* --------------------------------------------------------------------------
   回合推进
   -------------------------------------------------------------------------- */
async function nextTurn() {
  if (state.nextLocked || state.mapLoading || state.gameOver) return;
  if (!state.eraId) {
    toast('请先选择时代剧本。', 'warn');
    return;
  }
  if (state.previewPending) {
    toast('政策影响推演中，请稍候再推进。', 'warn');
    return;
  }
  if (state.budgetValid === false) {
    toast('预算超限：请先下调政策投入再推进回合。', 'warn');
    return;
  }
  if (state.activeEvent && state.selectedEventOptionId === null) {
    openEventModal();
    toast('存在待决事件，请先做出抉择。', 'warn');
    return;
  }
  const selectedOptionId = state.activeEvent ? state.selectedEventOptionId : null;

  state.nextLocked = true;
  renderTopbar();

  let outcome = { event: null, end: null };
  try {
    const data = await api.nextTurn(state.sliders, selectedOptionId);
    state.selectedEventOptionId = null;
    state.selectedEventOption = null;
    state.activeEvent = null;
    applyTurn(data);
    outcome.event = state.activeEvent;
    outcome.end = state.gameOver ? state.endReport : null;
    if (outcome.end) {
      toast('推演终局已生成。', 'ok');
    }
  } catch {
    /* 统一错误提示 */
  } finally {
    state.nextLocked = false;
    renderTopbar();
    renderSummary();
    setTimeout(resizeAllCharts, 30);
  }

  if (outcome.end) {
    openEndModal();
  } else if (outcome.event) {
    setTimeout(openEventModal, 220);
  }
}

function applyTurn(data) {
  if (!data || typeof data !== 'object') return;

  state.year = data.year ?? state.year;
  state.currentTurn = num(data.current_turn, state.currentTurn + 1);
  if (data.state_metrics && typeof data.state_metrics === 'object') {
    const previous = state.stateMetrics || {};
    const deltas = {};
    for (const { key } of METRICS) {
      const before = Number(previous[key]);
      const after = Number(data.state_metrics[key]);
      deltas[key] = Number.isFinite(before) && Number.isFinite(after)
        ? Math.round((after - before) * 10) / 10
        : 0;
    }
    state.metricDeltas = deltas;
  }
  state.stateMetrics = data.state_metrics || state.stateMetrics;
  state.diplomacyPoints = data.diplomacy_points ?? state.diplomacyPoints;
  state.budgetLimit = data.budget_limit ?? state.budgetLimit;
  if (data.budget_used !== undefined) state.budgetUsed = data.budget_used;
  state.mapStates = data.map_states || state.mapStates;
  state.historySeries = data.history_series || state.historySeries;
  state.neighbors = normalizeNeighbors(data.neighbors ?? state.neighbors, state.mapStates);
  state.victoryStatus = data.victory_status || state.victoryStatus;
  state.gameOver = Boolean(data.is_game_over);
  state.endReport = data.end_report || null;
  state.activeEvent = data.triggered_event && typeof data.triggered_event === 'object'
    ? data.triggered_event
    : null;
  if (state.activeEvent) {
    state.selectedEventOptionId = null;
    state.selectedEventOption = null;
  }

  const summary = turnSummaryText(data.turn_summary);
  if (summary) {
    pushLog(summary, { silent: true });
  } else {
    pushLog(`${yearText(state.year)}，局势推进至第 ${state.currentTurn} 回合。`, { silent: true });
  }
  const diff = turnSummaryText(data.historical_diff);
  if (diff) pushLog(`史实对照：${diff}`, { silent: true });

  if (worldMap) {
    worldMap.setPlayerName(state.playerName);
    worldMap.setStates(state.mapStates, state.playerCode, state.neighbors);
    worldMap.setMode(state.layerMode);
  }

  renderTopbar();
  renderSummary();
  renderLegend();

  if (state.xrayOn) fetchXray();
  schedulePreview();
}

/* --------------------------------------------------------------------------
   主菜单 / 教程串联
   -------------------------------------------------------------------------- */
function ensureMenu() {
  if (menu) return menu;
  menu = new MenuController({
    renderFlagSvg,
    onStartEra: (eraId) => { void startEra(eraId, { showIntro: true }); },
    onOpenGuide: () => { void openGuideModal(); },
    onStartTutorial: () => { void startTutorial({ ensureEra: true }); },
    onIntroClose: ({ reason }) => handleIntroClose(reason),
  });
  return menu;
}

function ensureTutorial() {
  if (tutorial) return tutorial;
  tutorial = new TutorialGuide({
    onBeforeStep: async (step) => {
      const targets = Array.isArray(step?.targets) ? step.targets : [];
      if (targets.includes('#drawer-left') && document.body.classList.contains('left-collapsed')) {
        document.getElementById('toggle-left')?.click();
        await new Promise((resolve) => setTimeout(resolve, 340));
      }
      if (targets.includes('#drawer-right') && document.body.classList.contains('right-collapsed')) {
        document.getElementById('toggle-right')?.click();
        await new Promise((resolve) => setTimeout(resolve, 340));
      }
    },
    onFinish: ({ completed }) => {
      if (!completed || !pendingEventAfterTutorial || !state.activeEvent) return;
      pendingEventAfterTutorial = false;
      setTimeout(openEventModal, 260);
    },
  });
  return tutorial;
}

async function loadEraCatalog() {
  try {
    const data = await api.modelGuide();
    state.guide = data;
    erasCatalog = Array.isArray(data?.eras_catalog) && data.eras_catalog.length
      ? data.eras_catalog
      : null;
  } catch {
    erasCatalog = null;
  }
  return erasCatalog;
}

function openMainMenu() {
  tutorial?.stop();
  ensureMenu().openMainMenu(erasCatalog);
}

function openScenarioSelect() {
  tutorial?.stop();
  ensureMenu().openScenarioSelect(erasCatalog, state.eraId);
}

async function startTutorial({ ensureEra = false } = {}) {
  if (ensureEra && !state.eraId) {
    await startEra('era3_imperial', { showIntro: false, silent: true });
  }
  ensureMenu().closeMenu(true);
  ensureTutorial().start(0);
}

function handleIntroClose(reason) {
  window.clearTimeout(introCloseTimer);
  if (!state.activeEvent) return;
  if (reason === 'tutorial') {
    pendingEventAfterTutorial = true;
    return;
  }
  introCloseTimer = window.setTimeout(() => {
    introCloseTimer = null;
    if (!state.activeEvent || tutorial?.isActive()) return;
    openEventModal();
  }, 320);
}

async function startEra(eraId, { showIntro = false, silent = false } = {}) {
  const card = ERA_CARDS.find((item) => item.id === eraId);
  if (!card) return;
  if (state.nextLocked) {
    toast('回合结算中，请稍候切换时代。', 'warn');
    return;
  }

  try {
    const data = await api.startEra(eraId);
    window.clearTimeout(introCloseTimer);
    pendingEventAfterTutorial = false;
    applyEraPayload(data, card);
    closeModal();
    renderAll();
    await loadEraMap(
      Array.isArray(state.eraMeta?.map_center) ? state.eraMeta.map_center : card.center,
      num(state.eraMeta?.map_zoom, card.zoom),
    );
    schedulePreview({ immediate: true });
    if (state.xrayOn) fetchXray();
    if (showIntro) {
      ensureMenu().openIntroBriefing({
        era_id: state.eraId,
        era_meta: state.eraMeta,
        intro_briefing: state.introBriefing || {},
      });
    } else if (state.activeEvent && !silent) {
      setTimeout(openEventModal, 420);
    }
  } catch {
    /* api.js 已统一提示；保留主菜单供重新选择 */
  }
}

function applyEraPayload(data, card) {
  const meta = data?.era_meta && typeof data.era_meta === 'object' ? data.era_meta : {};
  state.eraId = data?.era_id || card.id;
  state.eraMeta = meta;
  state.metricSpecs = meta.metric_specs && typeof meta.metric_specs === 'object' ? meta.metric_specs : {};
  state.introBriefing = meta.intro_briefing && typeof meta.intro_briefing === 'object' ? meta.intro_briefing : null;
  state.mapGeojsonUrl = data?.map_geojson_url || meta.map_geojson_url || card.mapUrl;

  const skin = meta.skin || card.skin;
  document.body.dataset.era = ['era1', 'era2', 'era3', 'era4'].includes(skin) ? skin : card.skin;

  state.playerName = '';
  const player = data?.player_country;
  if (typeof player === 'string') {
    state.playerCode = player;
  } else if (player && typeof player === 'object') {
    state.playerCode = player.code || player.iso || card.code;
    state.playerName = player.display_name || player.name || card.country;
  } else {
    state.playerCode = card.code;
  }
  if (!state.playerName) {
    state.playerName = meta.player_name || card.country;
  }
  state.playerName = PLAYER_DISPLAY_NAMES[state.playerCode] || state.playerName;

  state.year = data?.year ?? meta.start_year ?? card.startYear;
  state.currentTurn = num(data?.current_turn, 1);
  state.totalTurns = num(meta.total_turns, 20);
  state.budgetLimit = num(data?.budget_limit, NaN);
  state.budgetUsed = num(data?.budget_used, NaN);
  state.budgetValid = true;
  state.gmmWarning = '';
  state.diplomacyPoints = num(data?.diplomacy_points, 0);
  state.stateMetrics = data?.state_metrics && typeof data.state_metrics === 'object' ? data.state_metrics : {};
  state.metricDeltas = {};
  state.mapStates = data?.map_states && typeof data.map_states === 'object' ? data.map_states : {};
  state.neighbors = normalizeNeighbors(data?.neighbors, state.mapStates);
  state.historySeries = Array.isArray(data?.history_series) ? data.history_series : [];
  state.activeEvent = data?.active_event && typeof data.active_event === 'object' ? data.active_event : null;
  state.selectedEventOptionId = null;
  state.selectedEventOption = null;
  state.preview = null;
  state.xray = null;
  state.guide = null;
  state.gameOver = false;
  state.victoryStatus = 'ongoing';
  state.endReport = null;
  state.log = [];
  state.layerMode = 'political';

  state.sliderDefs = normalizeSliderDefs(meta.slider_defs);
  state.sliders = {};
  for (const def of state.sliderDefs) state.sliders[def.key] = def.value;
  const initialSliders = data?.current_sliders || data?.sliders;
  if (initialSliders && typeof initialSliders === 'object') {
    for (const [key, value] of Object.entries(initialSliders)) {
      if (Number.isFinite(Number(value))) state.sliders[key] = Number(value);
    }
  }
  for (const def of state.sliderDefs) {
    if (Number.isFinite(state.sliders[def.key])) {
      state.sliders[def.key] = clamp(state.sliders[def.key], def.min, def.max);
    }
  }

  state.log = [{
    year: yearText(state.year),
    text: `剧本开幕：${meta.title || card.title} · ${state.playerName || card.country}`,
  }];

  pushLog(`政策基准已载入（${state.sliderDefs.length} 项）。`, { silent: true });

  for (const button of $$('.layer-btn')) {
    button.classList.toggle('is-active', button.dataset.mode === 'political');
  }
}

function normalizeNeighbors(raw, mapStates) {
  let list = [];
  if (Array.isArray(raw)) {
    list = raw;
  } else if (raw && typeof raw === 'object') {
    list = Object.entries(raw).map(([code, item]) => (item && typeof item === 'object'
      ? { code, ...item }
      : { code, name: String(item) }));
  }
  return list.filter(Boolean).map((item) => {
    if (typeof item === 'string') {
      const info = mapStates?.[item] || {};
      return {
        code: item,
        name: info.display_name || info.name || item,
        relation: info.relation,
        war_risk: info.war_risk,
        svm_win_rate: info.svm_win_rate,
        status: info.status,
      };
    }
    const code = String(item.code || item.country || '');
    const info = mapStates?.[code] || {};
    return {
      code,
      name: item.name || item.display_name || info.display_name || info.name || code,
      relation: item.relation ?? info.relation,
      war_risk: item.war_risk ?? info.war_risk,
      svm_win_rate: item.svm_win_rate ?? info.svm_win_rate,
      status: item.status || item.diplomacy_status || info.status,
      raw: item,
    };
  }).filter((item) => item.code);
}

function renderAll() {
  renderTopbar();
  renderSliders();
  renderProjected();
  renderSummary();
  renderLegend();
  if (state.xrayOn) renderXray();
}

/* --------------------------------------------------------------------------
   外交卡
   -------------------------------------------------------------------------- */
function diplomacyActions() {
  const raw = state.eraMeta?.diplomacy_actions;
  let list = [];
  if (Array.isArray(raw)) {
    list = raw.map((action) => {
      if (typeof action === 'string') {
        return DEFAULT_DIPLOMACY_ACTIONS.find((item) => item.id === action) || null;
      }
      return action;
    }).filter(Boolean);
  } else if (raw && typeof raw === 'object') {
    // 后端 diplomacy_actions 是以动作 ID 为键的对象（label/cost/relation_delta）。
    list = Object.entries(raw).map(([id, action]) => (
      action && typeof action === 'object' ? { ...action, id } : { id, name: id, cost: 0 }
    ));
  }
  if (!list.length) list = DEFAULT_DIPLOMACY_ACTIONS;
  return list.map((action, index) => {
    if (typeof action === 'string') {
      return { id: action, name: action, cost: 0, desc: '' };
    }
    return {
      id: String(action.id ?? action.action ?? action.key ?? `action_${index}`),
      name: String(action.name ?? action.label ?? action.title ?? action.id ?? `行动 ${index + 1}`),
      cost: num(action.cost ?? action.points ?? action.diplomacy_cost, 0),
      desc: String(
        action.description
          ?? action.desc
          ?? (Number.isFinite(Number(action.relation_delta))
            ? `关系 ${Number(action.relation_delta) >= 0 ? '+' : ''}${Number(action.relation_delta)}`
            : ''),
      ),
    };
  });
}

function findNeighbor(code) {
  return state.neighbors.find((item) => item.code === code)
    || (state.mapStates?.[code] ? { code, name: state.mapStates[code].display_name || state.mapStates[code].name || code } : null);
}

function openDiplomacyModal(code, result = null) {
  if (state.nextLocked) {
    toast('回合结算中，暂无法开展外交。', 'warn');
    return;
  }
  if (!state.eraId) return;
  const mapState = state.mapStates?.[code] || {};
  const neighbor = findNeighbor(code) || {};
  const name = localizedName(code, mapState.display_name, neighbor.name, neighbor.display_name, mapState.name);
  const isSelf = code === state.playerCode;
  const relationRaw = neighbor.relation ?? mapState.relation;
  const relation = Number.isFinite(Number(relationRaw)) ? Number(relationRaw) : 0;
  const warRisk = neighbor.war_risk ?? mapState.war_risk;
  const winRate = neighbor.svm_win_rate ?? mapState.svm_win_rate;
  const actions = diplomacyActions();

  const relationPct = clamp((relation + 100) / 2, 0, 100);

  const actionsHtml = actions.map((action) => {
    const insufficient = Number(state.diplomacyPoints) < action.cost;
    const disabled = isSelf || insufficient;
    return `
      <button type="button" class="diplo-action${/war|宣战/.test(action.id) ? ' is-war' : ''}"
              data-action-id="${escapeHtml(action.id)}" ${disabled ? 'disabled' : ''}>
        <span class="a-name">${escapeHtml(action.name)}<span class="a-cost">${action.cost > 0 ? `-${action.cost}` : '免费'}</span></span>
        <span class="a-desc">${isSelf ? '不可对本国采取外交动作' : escapeHtml(action.desc || '')}</span>
      </button>`;
  }).join('');

  openModal({
    html: `
      <div class="modal-head">
        <div>
          <span class="eyebrow">外交互动</span>
          <h2><span class="diplo-flag">${renderFlagSvg(code, { size: 26, name })}</span>${escapeHtml(name)}</h2>
          <p>${isSelf ? '当前执政政体 · 本土概览' : '关系值 / Logistic 开战概率 / RBF SVM 预估胜率'}</p>
        </div>
      </div>
      <div class="modal-body">
        <div class="diplo-summary">
          <div class="diplo-stat">
            <span class="k">关系值</span>
            <span class="v" style="color:${relation < 0 ? 'var(--danger)' : 'var(--accent)'}">${relation > 0 ? '+' : ''}${relation}</span>
            <div class="relation-bar${relation < 0 ? ' negative' : ''}"><i style="width:${relationPct}%"></i></div>
          </div>
          <div class="diplo-stat">
            <span class="k">开战概率</span>
            <span class="v" style="color:${riskPercent(warRisk) >= 65 ? 'var(--danger)' : 'var(--accent)'}">${riskText(warRisk)}</span>
          </div>
          <div class="diplo-stat">
            <span class="k">预估胜率</span>
            <span class="v" style="color:var(--ok)">${riskText(winRate)}</span>
          </div>
        </div>
        ${result ? renderDiplomacyResult(result) : ''}
        <div class="diplo-actions">${actionsHtml}</div>
      </div>
      <div class="modal-actions">
        <span class="panel-hint">可用外交点数 <b style="color:var(--accent)">${state.diplomacyPoints}</b></span>
        <button type="button" class="btn modal-dismiss" style="height:30px">返回</button>
      </div>`,
    className: 'wide',
    onMount: (card) => {
      card.querySelector('.modal-dismiss')?.addEventListener('click', closeModal);
      for (const button of card.querySelectorAll('[data-action-id]')) {
        button.addEventListener('click', () => performDiplomacy(code, button.dataset.actionId, card));
      }
    },
  });
}

function renderDiplomacyResult(data) {
  if (!data) return '';
  const success = data.success !== false;
  const warResult = data.war_result;
  let warHtml = '';
  if (warResult) {
    if (typeof warResult === 'string') {
      warHtml = `<br/>战争决算：${escapeHtml(warResult)}`;
    } else {
      const outcome = warResult.outcome || warResult.result || warResult.status
        || (warResult.victory === true ? 'victory' : warResult.victory === false ? 'defeat' : '');
      const text = warResult.winner
        ? `${warResult.winner} 获胜（攻方胜率 ${riskText(warResult.attacker_win_rate)}，${warResult.method || 'RBF SVM'}）`
        : outcome ? String(outcome) : JSON.stringify(warResult);
      warHtml = `<br/>战争决算：${escapeHtml(text)}`;
    }
  }
  return `
    <div class="diplo-result${success ? '' : ' is-war'}">
      <span class="res-title">${success ? '行动成功' : '行动失败'}</span>
      ${escapeHtml(data.message || (success ? '外交指令已执行。' : '对方拒绝了提案。'))}
      ${data.updated_relation !== undefined ? `<br/>关系值更新：${Math.round(Number(data.updated_relation))}` : ''}
      ${data.updated_war_risk !== undefined ? ` · 开战风险：${riskText(data.updated_war_risk)}` : ''}
      ${data.svm_win_rate !== undefined ? `<br/>RBF SVM 胜率：${riskText(data.svm_win_rate)}` : ''}
      ${warHtml}
    </div>`;
}

async function performDiplomacy(code, actionId, card) {
  for (const button of card.querySelectorAll('[data-action-id]')) button.disabled = true;
  try {
    const data = await api.diplomacyAct(code, actionId);
    state.diplomacyPoints = data.remaining_points ?? state.diplomacyPoints;
    if (data.updated_relation !== undefined || data.updated_war_risk !== undefined) {
      const target = state.mapStates?.[code] || (state.mapStates[code] = {});
      if (data.updated_relation !== undefined) target.relation = data.updated_relation;
      if (data.updated_war_risk !== undefined) target.war_risk = data.updated_war_risk;
      if (data.svm_win_rate !== undefined) target.svm_win_rate = data.svm_win_rate;
      if (data.diplomacy_status !== undefined) target.status = data.diplomacy_status;
      const neighbor = state.neighbors.find((item) => item.code === code);
      if (neighbor) {
        if (data.updated_relation !== undefined) neighbor.relation = data.updated_relation;
        if (data.updated_war_risk !== undefined) neighbor.war_risk = data.updated_war_risk;
        if (data.svm_win_rate !== undefined) neighbor.svm_win_rate = data.svm_win_rate;
      }
    }
    if (data.map_states && typeof data.map_states === 'object') state.mapStates = data.map_states;
    if (data.state_metrics) state.stateMetrics = data.state_metrics;
    if (Array.isArray(data.neighbors)) state.neighbors = normalizeNeighbors(data.neighbors, state.mapStates);
    if (data.victory_status) state.victoryStatus = data.victory_status;
    if (data.is_game_over) {
      state.gameOver = true;
      state.endReport = data.end_report || null;
    }

    if (worldMap) {
      worldMap.setStates(state.mapStates, state.playerCode, state.neighbors);
    }
    renderTopbar();
    renderSummary();
    renderLegend();
    toast(data.message || (data.success === false ? '外交行动失败。' : '外交行动完成。'), data.success === false ? 'warn' : 'ok');
    if (state.gameOver) {
      closeModal();
      if (state.endReport) openEndModal();
      return;
    }
    if (card?.isConnected) openDiplomacyModal(code, data);
  } catch {
    for (const button of card.querySelectorAll('[data-action-id]')) button.disabled = false;
  }
}

/* --------------------------------------------------------------------------
   事件三选一
   -------------------------------------------------------------------------- */
function eventBadge(event) {
  const raw = `${event?.badge || event?.source || event?.type || ''}`.toLowerCase();
  if ((event?.is_historical === true) || /history|historical|史实|真实/.test(raw)) {
    return { text: '史实', cls: 'badge-history' };
  }
  return { text: '架空', cls: 'badge-alt' };
}

function eventOptionId(option, index) {
  const id = option?.id ?? option?.option_id ?? option?.value;
  if (id !== null && id !== undefined) return id;
  return String(index);
}

function eventOptionTitle(option, index = 0) {
  return option?.label || option?.title || option?.text || `选项 ${index + 1}`;
}

function eventOptionDescription(option) {
  return option?.description || option?.desc || option?.effect || '';
}

function effectSigned(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return `${n > 0 ? '+' : ''}${n.toFixed(Number.isInteger(n) ? 0 : 1)}`;
}

function effectClass(value) {
  const n = Number(value);
  return n > 0 ? 'up' : n < 0 ? 'down' : 'flat';
}

function relationDisplay(code) {
  const key = String(code || '').toUpperCase();
  const mapInfo = state.mapStates?.[key] || {};
  const neighbor = Array.isArray(state.neighbors)
    ? state.neighbors.find((item) => String(item.code || '').toUpperCase() === key)
    : null;
  const name = localizedName(
    key,
    mapInfo.display_name,
    mapInfo.name,
    neighbor?.display_name,
    neighbor?.name,
  );
  return { code: key, name: String(name || key) };
}

function effectRow(labelHtml, value, extraClass = '') {
  return `<div class="fx-row${extraClass ? ` ${extraClass}` : ''}">
    <span class="fx-k">${labelHtml}</span>
    <b class="fx-v ${effectClass(value)}">${effectSigned(value)}</b>
  </div>`;
}

/** 解析 option.effects / outcome_hint，输出 P 社风「预计影响」详卡 HTML。 */
function formatOptionEffects(option) {
  const effects = option?.effects && typeof option.effects === 'object' ? option.effects : {};
  const rows = [];

  const stateEffects = effects.state && typeof effects.state === 'object' ? effects.state : {};
  for (const [key, raw] of Object.entries(stateEffects)) {
    const value = num(raw, 0);
    if (!value) continue;
    const label = escapeHtml(metricSpecFor(key).title || DELTA_LABELS[key] || key);
    rows.push(effectRow(label, value));
  }

  const relations = effects.relations && typeof effects.relations === 'object' ? effects.relations : {};
  for (const [code, raw] of Object.entries(relations)) {
    const value = num(raw, 0);
    if (!value) continue;
    const { code: countryCode, name } = relationDisplay(code);
    const label = `<span class="fx-flag">${renderFlagSvg(countryCode, { size: 18, name })}</span>${escapeHtml(name)}`;
    rows.push(effectRow(label, value, 'is-relation'));
  }

  if (typeof effects.diplomacy_points === 'number' && effects.diplomacy_points !== 0) {
    rows.push(effectRow('外交点数', effects.diplomacy_points));
  }
  if (typeof effects.budget_delta === 'number' && effects.budget_delta !== 0) {
    rows.push(effectRow('预算变动', effects.budget_delta));
  }

  const flags = [];
  if (Array.isArray(effects.flags)) flags.push(...effects.flags.filter(Boolean));
  if (effects.flag) flags.push(effects.flag);
  const flagHtml = flags.length
    ? `<div class="fx-flag-list"><span class="fx-label">特殊标记</span>${flags.map((flag) => `<b>${escapeHtml(flag)}</b>`).join('')}</div>`
    : '';

  const hint = option?.outcome_hint || option?.outcomeHint || '';
  const historical = option?.is_historical === true;
  const tags = [
    historical ? '<span class="fx-tag is-history">史实抉择</span>' : '',
    hint ? `<span class="fx-tag is-outcome">结局倾向：${escapeHtml(hint)}</span>` : '',
  ].filter(Boolean).join('');

  return `
    <div class="fx-head">
      <span class="fx-kicker">预计影响</span>
      <strong class="fx-title">${escapeHtml(eventOptionTitle(option))}</strong>
    </div>
    <div class="fx-rows">${rows.join('') || '<p class="fx-empty">无直接数值影响</p>'}</div>
    ${flagHtml}
    ${tags ? `<div class="fx-tags">${tags}</div>` : ''}`;
}

/** 确认栏旁的一行核心影响摘要。 */
function formatOptionEffectsSummary(option) {
  const effects = option?.effects && typeof option.effects === 'object' ? option.effects : {};
  const chips = [];
  const stateEffects = effects.state && typeof effects.state === 'object' ? effects.state : {};
  for (const [key, raw] of Object.entries(stateEffects)) {
    const value = num(raw, 0);
    if (!value) continue;
    chips.push(`${metricSpecFor(key).title || DELTA_LABELS[key] || key} ${effectSigned(value)}`);
  }
  const relations = effects.relations && typeof effects.relations === 'object' ? effects.relations : {};
  for (const [code, raw] of Object.entries(relations)) {
    const value = num(raw, 0);
    if (!value) continue;
    chips.push(`${relationDisplay(code).name} ${effectSigned(value)}`);
  }
  if (typeof effects.diplomacy_points === 'number' && effects.diplomacy_points !== 0) {
    chips.push(`外交点 ${effectSigned(effects.diplomacy_points)}`);
  }
  if (typeof effects.budget_delta === 'number' && effects.budget_delta !== 0) {
    chips.push(`预算 ${effectSigned(effects.budget_delta)}`);
  }
  if (!chips.length) {
    return option?.outcome_hint ? String(option.outcome_hint) : '无数值影响';
  }
  return chips.join(' · ');
}

function eventDecisionCardHtml() {
  const event = state.activeEvent;
  const optionId = state.selectedEventOptionId;
  if (!event || optionId === null || optionId === undefined) return '';
  const options = Array.isArray(event.options)
    ? event.options
    : Array.isArray(event.choices) ? event.choices : [];
  const option = state.selectedEventOption
    || options.find((item, index) => String(eventOptionId(item, index)) === String(optionId));
  const optionLabel = eventOptionTitle(option || {}, Math.max(0, options.indexOf(option)));
  return `
    <button type="button" class="summary-decision" data-event-decision>
      <span class="sd-kicker">本回合已定抉择</span>
      <span class="sd-line">《${escapeHtml(event.title || event.name || '历史事件')}》→《${escapeHtml(optionLabel)}》</span>
      <span class="sd-note">推进回合时生效 · 点击可重选</span>
    </button>`;
}

function ensureEventEffectTip() {
  if (eventEffectTip && eventEffectTip.isConnected) return eventEffectTip;
  eventEffectTip = document.createElement('div');
  eventEffectTip.className = 'event-effect-tip';
  eventEffectTip.setAttribute('role', 'tooltip');
  eventEffectTip.hidden = true;
  document.body.append(eventEffectTip);
  return eventEffectTip;
}

function positionEventEffectTip(anchor) {
  const tip = eventEffectTip;
  if (!tip || tip.hidden || !anchor) return;
  const rect = anchor.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const gap = 14;
  const margin = 8;
  let left = rect.right + gap;
  if (left + width > window.innerWidth - margin) left = rect.left - width - gap;
  if (left < margin) {
    left = clamp(rect.left + rect.width / 2 - width / 2, margin, Math.max(margin, window.innerWidth - width - margin));
  }
  let top = rect.top + rect.height / 2 - height / 2;
  top = clamp(top, margin, Math.max(margin, window.innerHeight - height - margin));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

function showEventEffectTip(option, anchor) {
  if (!option || !anchor) return;
  const tip = ensureEventEffectTip();
  tip.innerHTML = formatOptionEffects(option);
  tip.hidden = false;
  positionEventEffectTip(anchor);
}

function hideEventEffectTip(remove = false) {
  if (!eventEffectTip) return;
  eventEffectTip.hidden = true;
  if (remove) {
    eventEffectTip.remove();
    eventEffectTip = null;
  }
}

function eventArtFor(option, event) {
  if (!eventArtManifest) return null;
  const optionKey = String(option?.id ?? option?.option_id ?? '');
  const byOption = optionKey ? eventArtManifest.by_option?.[optionKey] : null;
  const byEvent = eventArtManifest.by_event?.[String(event?.id ?? '')];
  const file = typeof byOption === 'string' && byOption.trim()
    ? byOption.trim()
    : typeof byEvent === 'string' && byEvent.trim() ? byEvent.trim() : null;
  return file ? `assets/events/${encodeURIComponent(file)}` : null;
}

async function loadEventArtManifest() {
  if (eventArtManifestPromise) return eventArtManifestPromise;
  eventArtManifestPromise = (async () => {
    try {
      const response = await fetch(EVENT_ART_MANIFEST_URL, {
        cache: 'no-cache',
        credentials: 'same-origin',
      });
      if (!response.ok) return null;
      const data = await response.json();
      if (!data || typeof data !== 'object') return null;
      eventArtManifest = {
        by_option: data.by_option && typeof data.by_option === 'object' ? data.by_option : {},
        by_event: data.by_event && typeof data.by_event === 'object' ? data.by_event : {},
      };
      return eventArtManifest;
    } catch {
      eventArtManifest = null;
      return null;
    }
  })();
  return eventArtManifestPromise;
}

function openEventModal() {
  const event = state.activeEvent;
  if (!event) return;
  hideEventEffectTip(true);

  const options = Array.isArray(event.options)
    ? event.options
    : Array.isArray(event.choices) ? event.choices : [];
  state.eventOptions = options;

  let selectedId = state.selectedEventOptionId;
  if (selectedId !== null && selectedId !== undefined) {
    const found = options.some((option, index) => String(eventOptionId(option, index)) === String(selectedId));
    if (!found && !state.selectedEventOption) {
      selectedId = null;
      state.selectedEventOptionId = null;
    }
  }
  const selectedOption = state.selectedEventOption
    || options.find((option, index) => String(eventOptionId(option, index)) === String(selectedId));

  const badge = eventBadge(event);
  const optionsHtml = options.map((option, index) => {
    const optionBadge = eventBadge(option);
    const id = eventOptionId(option, index);
    const isSelected = id !== null && id !== undefined && String(id) === String(selectedId);
    const art = eventArtFor(option, event);
    const title = eventOptionTitle(option, index);
    return `
      <button type="button" class="event-option${art ? ' has-art' : ''}${isSelected ? ' is-selected' : ''}"
              data-option-index="${index}"
              aria-pressed="${isSelected ? 'true' : 'false'}">
        <span class="opt-index">${index + 1}</span>
        <span class="opt-main">
          <span class="opt-title">${escapeHtml(title)}
            <span class="badge ${optionBadge.cls}">${optionBadge.text}</span>
          </span>
          <span class="opt-desc">${escapeHtml(eventOptionDescription(option))}</span>
        </span>
        ${art ? `<span class="opt-art"><img src="${escapeHtml(art)}" alt="${escapeHtml(title)} 配图" loading="lazy" decoding="async"></span>` : ''}
      </button>`;
  }).join('');

  const initialSummary = selectedOption
    ? formatOptionEffectsSummary(selectedOption)
    : '悬停选项查看预计影响';

  openModal({
    html: `
      <div class="modal-head">
        <div>
          <span class="eyebrow">历史事件 · 第 ${state.currentTurn} 回合</span>
          <h2>${escapeHtml(event.title || event.name || '历史事件')}</h2>
          <p>${escapeHtml(event.subtitle || event.kicker || `${yearText(state.year)} · 历史 / 动态事件`)}</p>
        </div>
      </div>
      <div class="modal-body">
        <div class="event-badges">
          <span class="badge ${badge.cls}">${badge.text}</span>
          <span class="badge badge-ml">模型触发：${escapeHtml(event.model || event.trigger || '事件贝叶斯')}</span>
        </div>
        <p class="event-description">${escapeHtml(event.description || event.body || event.text || '局势走到了岔路口。')}</p>
        <div class="event-options">${optionsHtml || '<p class="empty-note">该事件没有可选选项。</p>'}</div>
      </div>
      <div class="modal-actions">
        <span class="panel-hint event-choice-summary" id="event-choice-summary">${escapeHtml(initialSummary)}</span>
        <button type="button" class="btn btn-primary" id="event-confirm" ${selectedOption ? '' : 'disabled'} style="height:30px">确认抉择</button>
      </div>`,
    className: 'wide',
    // 历史 / 动态危机事件为强制抉择：无遮罩关闭、无 Esc、无右上角 ×。
    dismissible: false,
    onMount: (card) => {
      const confirm = card.querySelector('#event-confirm');
      const choiceSummary = card.querySelector('#event-choice-summary');
      const degradeArt = (img) => {
        const holder = img.closest('.opt-art');
        const option = img.closest('.event-option');
        holder?.remove();
        option?.classList.remove('has-art');
      };
      for (const img of card.querySelectorAll('.opt-art img')) {
        if (img.complete && img.naturalWidth === 0) degradeArt(img);
        else img.addEventListener('error', () => degradeArt(img), { once: true });
      }
      const choose = (option, index, button) => {
        state.selectedEventOptionId = eventOptionId(option, index);
        state.selectedEventOption = option;
        for (const item of card.querySelectorAll('.event-option')) {
          const active = item === button;
          item.classList.toggle('is-selected', active);
          item.setAttribute('aria-pressed', active ? 'true' : 'false');
        }
        if (confirm) confirm.disabled = false;
        if (choiceSummary) choiceSummary.textContent = formatOptionEffectsSummary(option);
      };
      for (const button of card.querySelectorAll('[data-option-index]')) {
        const index = Number(button.dataset.optionIndex);
        const option = options[index];
        if (!option) continue;
        button.addEventListener('mouseenter', () => showEventEffectTip(option, button));
        button.addEventListener('mousemove', () => positionEventEffectTip(button));
        button.addEventListener('mouseleave', () => hideEventEffectTip());
        button.addEventListener('focus', () => showEventEffectTip(option, button));
        button.addEventListener('blur', () => hideEventEffectTip());
        button.addEventListener('click', () => choose(option, index, button));
      }
      confirm?.addEventListener('click', () => {
        const optionId = state.selectedEventOptionId;
        if (optionId === null || optionId === undefined) return;
        const index = options.findIndex((option, i) => String(eventOptionId(option, i)) === String(optionId));
        if (index >= 0) state.selectedEventOption = options[index];
        closeModal();
        renderSummary();
        toast('抉择已锁定：调整内政与外交后，点击「推进回合」结算。', 'ok');
      });
    },
  });
}

/* --------------------------------------------------------------------------
   模型图鉴
   -------------------------------------------------------------------------- */
function metricPills(metrics) {
  if (!metrics) return '';
  const pills = [];
  const pushPill = (label, value) => {
    if (value === null || value === undefined || value === '') return;
    const display = typeof value === 'number'
      ? (Math.abs(value) >= 1000 ? value.toLocaleString('zh-CN') : Number(value.toFixed(4)))
      : String(value);
    pills.push(`<span class="metric-pill">${escapeHtml(label)}<b>${escapeHtml(display)}</b></span>`);
  };

  if (typeof metrics === 'string') {
    pills.push(`<span class="metric-pill">${escapeHtml(metrics)}</span>`);
  } else if (Array.isArray(metrics)) {
    for (const item of metrics) {
      if (item && typeof item === 'object') pushPill(item.label || item.name || item.metric || item.key || '', item.value ?? item.score ?? item.result);
      else pushPill('', item);
    }
  } else if (typeof metrics === 'object') {
    for (const [key, value] of Object.entries(metrics)) {
      if (value && typeof value === 'object') {
        pushPill(value.label || key, value.value ?? value.score ?? value.accuracy ?? value.f1 ?? '');
      } else {
        pushPill(key, value);
      }
    }
  }
  return pills.slice(0, 12).join('');
}

function chapterNumber(chapter) {
  const raw = chapter?.chapter ?? chapter?.chapter_no ?? chapter?.index ?? 0;
  const match = String(raw).match(/\d+/);
  return match ? Number(match[0]) : 0;
}

function hasCurve(value) {
  return Array.isArray(value) ? value.length > 0 : Boolean(value);
}

function findCcpCurve(data, chapters) {
  if (hasCurve(data?.ccp_alpha_curve)) return data.ccp_alpha_curve;
  if (hasCurve(data?.metrics?.ccp_alpha_curve)) return data.metrics.ccp_alpha_curve;
  for (const chapter of chapters) {
    if (hasCurve(chapter?.ccp_alpha_curve)) return chapter.ccp_alpha_curve;
    if (hasCurve(chapter?.metrics?.ccp_alpha_curve)) return chapter.metrics.ccp_alpha_curve;
  }
  return null;
}

function renderGuideModal(data) {
  const chapters = Array.isArray(data?.chapters)
    ? [...data.chapters].sort((a, b) => chapterNumber(a) - chapterNumber(b))
    : [];
  const curve = findCcpCurve(data, chapters);
  const dataset = data?.dataset_source
    || data?.dataset_summary?.source
    || chapters.find((chapter) => chapter?.dataset_source)?.dataset_source
    || '四时代离线历史数据集';

  const chaptersHtml = chapters.map((chapter) => {
    const no = chapterNumber(chapter) || '—';
    const bindings = Array.isArray(chapter.era_bindings)
      ? chapter.era_bindings
        .map((item) => (typeof item === 'string' ? item : item?.era_title || item?.era_id || ''))
        .filter(Boolean)
        .join(' / ')
      : chapter.era_bindings || '';
    const mapping = chapter.numeric_mapping || chapter.mapping || chapter.numeric_mapping_summary || NUMERIC_MAPPING[no] || '';
    const eraMetrics = chapter.metrics && typeof chapter.metrics === 'object'
      ? Object.entries(chapter.metrics).map(([eraId, raw]) => {
        const binding = Array.isArray(chapter.era_bindings)
          ? chapter.era_bindings.find((item) => item?.era_id === eraId)
          : null;
        const pills = metricPills(chapter.test_metrics?.[eraId]) || metricPills(raw);
        if (!pills) return '';
        return `
          <div class="guide-era">
            <span class="guide-era-name">${escapeHtml(binding?.era_title || eraId)}</span>
            <div class="chapter-metrics">${pills}</div>
          </div>`;
      }).filter(Boolean).join('')
      : '';
    return `
      <article class="chapter-card">
        <header>
          <span class="chapter-no">${escapeHtml(no)}</span>
          <h3>${escapeHtml(chapter.model_type || chapter.title || chapter.name || '模型')}</h3>
          <span class="chapter-type">第 ${escapeHtml(no)} 章</span>
        </header>
        <p class="chapter-role">${escapeHtml(chapter.role || '')}</p>
        <p class="chapter-math">${escapeHtml(chapter.math_summary || chapter.math || '')}</p>
        ${mapping ? `<p class="chapter-map"><span>数值映射：</span>${escapeHtml(mapping)}</p>` : ''}
        <div class="chapter-era-metrics">${eraMetrics || '<span class="empty-note">指标待下发</span>'}</div>
        ${bindings ? `<p class="guide-binding">时代绑定：${escapeHtml(bindings)}</p>` : ''}
      </article>`;
  }).join('');

  openModal({
    html: `
      <div class="modal-head">
        <div>
          <span class="eyebrow">模型图鉴 · 第 3–10 章</span>
          <h2>📖 模型图鉴</h2>
          <p>《机器学习》教材目录编排 · 数学原理 / 数值映射 / 时序测试集真实指标</p>
        </div>
      </div>
      <div class="guide-scroll">
        <div class="guide-hero">
          <div class="guide-note">
            <b>图鉴说明：</b>本页按第 3–10 章顺序呈现四时代模型包的训练配置。指标来自时序测试集与 GroupKFold 验证，
            CART 使用 <b>ccp_alpha</b> 代价复杂度剪枝以抑制过拟合。当前数据集来源：${escapeHtml(dataset)}。
          </div>
          <div class="guide-chart-card">
            <h4>CART 代价复杂度剪枝曲线</h4>
            <p>ccp_alpha 增大 → 子树更浅；测试集得分峰值即推荐剪枝强度。</p>
            <div id="chart-ccp-alpha"></div>
          </div>
        </div>
        <div class="guide-chapters">${chaptersHtml || '<p class="empty-note">后端尚未返回章节数据。</p>'}</div>
      </div>`,
    className: 'full',
    onMount: () => {
      setTimeout(() => {
        renderCcpAlphaChart('chart-ccp-alpha', curve);
        resizeAllCharts();
      }, 20);
    },
  });
}

async function openGuideModal() {
  if (state.guide) {
    renderGuideModal(state.guide);
    return;
  }
  const loadingCard = openModal({
    html: `
      <div class="modal-head">
        <div>
          <span class="eyebrow">模型图鉴</span>
          <h2>📖 模型图鉴</h2>
          <p>正在读取模型指标与章节数据…</p>
        </div>
      </div>
      <div class="modal-body"><p class="empty-note">加载中…</p></div>`,
    className: 'full',
  });
  try {
    const data = await api.modelGuide();
    if (!loadingCard?.isConnected) return;
    state.guide = data;
    renderGuideModal(data);
  } catch {
    if (loadingCard?.isConnected) closeModal();
  }
}

/* --------------------------------------------------------------------------
   终局复盘
   -------------------------------------------------------------------------- */
const METRIC_LABELS = { economy: '经济', military: '军事', society: '社会', diplomacy: '外交' };

function deviationEntries(report) {
  const raw = report?.counterfactual
    || report?.deviation_stats
    || report?.counterfactual_stats
    || report?.deviations
    || report?.counterfactual_deviation;
  if (!raw || typeof raw !== 'object') return [];
  const entries = [];
  for (const [key, value] of Object.entries(raw)) {
    const label = METRIC_LABELS[key] || key;
    if (value && typeof value === 'object') {
      if (value.deviation !== undefined) {
        entries.push([`${label}偏差`, value.deviation]);
      } else if (value.label || value.value !== undefined) {
        entries.push([value.label || label, value.value ?? value.score ?? value.delta]);
      }
    } else {
      entries.push([label, value]);
    }
  }
  return entries.slice(0, 8);
}

function openEndModal() {
  const report = state.endReport || {};
  const statusRaw = report.victory_status || state.victoryStatus || (state.gameOver ? 'defeat' : 'ongoing');
  const victory = /victory|win|胜利|胜/i.test(String(statusRaw));
  const defeat = /defeat|loss|lose|败|亡/i.test(String(statusRaw));
  const verdictText = victory ? '胜利' : defeat ? '败亡' : '终局';
  const verdictClass = victory ? 'victory' : 'defeat';
  const score = report.score ?? report.final_score ?? report.total_score ?? report.rating;
  const summary = report.historian_summary || report.summary || report.commentary || report.verdict || report.conclusion || '史官尚未留下评语。';
  const deviations = deviationEntries(report);

  const playerSeries = report.player_series
    || report.history_series
    || report.modified_series
    || state.historySeries;
  const historicalSeries = report.historical_series
    || report.counterfactual_series
    || report.baseline_series
    || report.real_history_series
    || report.real_history
    || [];

  openModal({
    html: `
      <div class="modal-head">
        <div>
          <span class="eyebrow">终局复盘 · ${escapeHtml(yearText(state.year))}</span>
          <h2>终局反事实复盘</h2>
          <p>玩家改写轨迹 vs 真实历史数据 · 史官评语与偏差统计</p>
        </div>
      </div>
      <div class="modal-body">
        <div class="end-hero">
          <span class="end-verdict ${verdictClass}">${verdictText}</span>
          <div class="end-meta">
            <span class="e-title">${escapeHtml(state.eraMeta?.title || ERA_CARDS.find((c) => c.id === state.eraId)?.title || '历史推演')}</span>
            <span class="e-sub">${escapeHtml(state.playerName || '')} · 第 ${state.currentTurn} 回合 · ${escapeHtml(yearText(state.year))}</span>
          </div>
          <div class="end-score">
            <span class="s-label">终局评分</span>
            <span class="s-value">${score === undefined || score === null ? '—' : escapeHtml(Number(score).toFixed(1))}</span>
          </div>
        </div>
        <div class="end-chart-card">
          <h3>轨迹对照</h3>
          <p>综合国力 = 经济 / 军事 / 社会 / 外交 四维均值</p>
          <div id="chart-final-compare"></div>
        </div>
        <div class="end-report-grid">
          <div class="historian-note">${escapeHtml(summary)}</div>
          <div>
            <span class="mini-label">反事实偏差统计</span>
            <div class="deviation-list">
              ${deviations.length ? deviations.map(([label, value]) => `
                <div class="deviation-item"><b>${escapeHtml(typeof value === 'number' ? Number(value.toFixed(2)) : value)}</b>${escapeHtml(label)}</div>`).join('') : '<p class="empty-note">暂无偏差统计</p>'}
            </div>
          </div>
        </div>
      </div>
      <div class="modal-actions">
        <button type="button" class="btn" id="end-switch-era" style="height:30px">切换时代</button>
        <button type="button" class="btn btn-primary" id="end-restart" style="height:30px">重开本时代</button>
      </div>`,
    className: 'wide',
    onMount: (card) => {
      renderFinalComparisonChart('chart-final-compare', playerSeries, historicalSeries);
      setTimeout(resizeAllCharts, 30);
      card.querySelector('#end-restart')?.addEventListener('click', () => {
        closeModal();
        startEra(state.eraId);
      });
      card.querySelector('#end-switch-era')?.addEventListener('click', () => {
        closeModal();
        openScenarioSelect();
      });
    },
  });
}

/* --------------------------------------------------------------------------
   抽屉 / 静态事件
   -------------------------------------------------------------------------- */
function toggleDrawer(side) {
  const bodyClass = `${side}-collapsed`;
  const collapsed = document.body.classList.toggle(bodyClass);
  const button = side === 'left' ? $('#toggle-left') : $('#toggle-right');
  if (button) {
    button.setAttribute('aria-expanded', String(!collapsed));
    const icon = button.querySelector('.handle-icon');
    if (icon) icon.textContent = side === 'left'
      ? (collapsed ? '›' : '‹')
      : (collapsed ? '‹' : '›');
  }
  setTimeout(resizeAllCharts, 320);
}

function bindStaticEvents() {
  $('#btn-main-menu')?.addEventListener('click', openMainMenu);
  $('#btn-menu')?.addEventListener('click', openMainMenu);
  $('#btn-switch-era')?.addEventListener('click', openScenarioSelect);
  $('#btn-tutorial')?.addEventListener('click', () => { void startTutorial(); });
  $('#btn-next')?.addEventListener('click', () => nextTurn());
  $('#btn-xray')?.addEventListener('click', toggleXray);
  $('#btn-guide')?.addEventListener('click', openGuideModal);
  $('#toggle-left')?.addEventListener('click', () => toggleDrawer('left'));
  $('#toggle-right')?.addEventListener('click', () => toggleDrawer('right'));

  for (const button of $$('.layer-btn')) {
    button.addEventListener('click', () => selectLayer(button.dataset.mode));
  }

  const metricsBox = $('#metrics');
  metricsBox?.addEventListener('mouseover', (event) => {
    const card = event.target.closest?.('[data-metric]');
    if (card) showMetricTip(card, card.dataset.metric);
  });
  metricsBox?.addEventListener('mouseout', (event) => {
    const card = event.target.closest?.('[data-metric]');
    if (card && !event.relatedTarget?.closest?.('[data-metric]')) hideMetricTip();
  });
  metricsBox?.addEventListener('focusin', (event) => {
    const card = event.target.closest?.('[data-metric]');
    if (card) showMetricTip(card, card.dataset.metric);
  });
  metricsBox?.addEventListener('focusout', hideMetricTip);

  $('#neighbor-brief')?.addEventListener('click', (event) => {
    const row = event.target.closest('[data-country-code]');
    if (!row) return;
    openDiplomacyModal(row.dataset.countryCode);
  });

  $('#politics-summary')?.addEventListener('click', (event) => {
    if (!event.target.closest('[data-event-decision]')) return;
    if (!state.activeEvent) return;
    openEventModal();
  });

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    const root = $('#modal-root');
    if (root && !root.hidden && !modalLocked) closeModal();
  });

  window.addEventListener('resize', debounce(() => {
    if (worldMap) worldMap.invalidateSize();
    resizeAllCharts();
  }, 140));
}

/* --------------------------------------------------------------------------
   Boot
   -------------------------------------------------------------------------- */
async function boot() {
  bindStaticEvents();
  onApiError((error, context) => {
    toast(`${context || '请求'}失败：${error.message}`, 'error', 5600);
  });
  await Promise.all([loadFlagManifest(), loadEventArtManifest()]);
  renderTopbar();
  renderProjected();
  renderSummary();
  renderLegend();
  state.booted = true;
  await bootMenu();
}

async function bootMenu() {
  await loadEraCatalog();
  ensureMenu().openMainMenu(erasCatalog);
  if (!state.eraId) {
    void startEra('era3_imperial', { showIntro: false, silent: true });
  }
}

void boot();
