/**
 * hud/domestic.js — 内政坞：政策条 + 分段预算条 + 下回合预测 + 史实双轨折线。
 *
 * 政策条用原生 <input type="range"> 作无障碍基底（键盘 / 读屏可用，零自研拖拽 bug），
 * 视觉上重做成带刻度的政策条。预算用分段堆叠条：每条政策一个色段，超限段标红，
 * 让「哪条政策吃掉了预算」一眼可读——后端 /api/turn/next 对超预算是 400 硬拒绝。
 */

import {
  METRIC_KEYS,
  escapeHtml,
  num,
  clamp,
  signed,
  deltaTone,
} from '../format.js';
import { store, subscribe, metricSpec } from '../state.js';
import { renderMiniTrack } from '../charts.js';
import {
  computeStabilityEffects,
  renderMilitaryOverviewHtml,
  renderReputationPillHtml,
  REPUTATION_COEF,
} from './military_summary.js';

const $ = (selector) => document.querySelector(selector);

const SEGMENT_COLORS = [
  'var(--m-economy)',
  'var(--m-military)',
  'var(--m-society)',
  'var(--m-diplomacy)',
  'var(--accent-strong)',
  'var(--secondary)',
];

function sliderCostText(cost) {
  if (!Number.isFinite(cost) || cost === 0) return '免费';
  return `${cost > 0 ? '+' : ''}${cost.toFixed(2)}/档`;
}

function pctFor(def, value) {
  const span = def.max - def.min;
  return span > 0 ? clamp(((value - def.min) / span) * 100, 0, 100) : 0;
}

/* ------------------------------------------------------------------ 政策条 */

/**
 * 仅构建 DOM（订阅 sliderDefs）。拖动中绝不重建 innerHTML，
 * 否则会销毁正在拖拽的 <input type="range">，导致只能点按不能连续滑动。
 */
export function renderSliders() {
  const list = $('#slider-list');
  if (!list) return;
  const { sliderDefs, sliders } = store.game;

  if (!sliderDefs.length) {
    list.innerHTML = '<p class="empty-note">选择剧本后显示政策条。</p>';
    return;
  }

  list.innerHTML = sliderDefs.map((def) => {
    const value = num(sliders[def.key], def.value);
    /* 每条政策都带即时提示：优先后端 hint / description，否则回落到预算说明。 */
    const hint = def.hint || def.description || `${def.label}（每档预算 ${sliderCostText(def.cost)}）`;
    return `
      <div class="slider-row" title="${escapeHtml(hint)}">
        <label class="slider-name" for="slider-${escapeHtml(def.key)}" title="${escapeHtml(hint)}">${escapeHtml(def.label)}</label>
        <div class="slider-control">
          <input id="slider-${escapeHtml(def.key)}" data-slider-key="${escapeHtml(def.key)}"
                 type="range" min="${def.min}" max="${def.max}" step="0.1" value="${value}"
                 style="--pct:${pctFor(def, value)}%"
                 title="${escapeHtml(hint)}"
                 aria-describedby="slider-out-${escapeHtml(def.key)}">
          <span class="slider-ticks" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
        </div>
        <span class="slider-side">
          <output class="slider-value" id="slider-out-${escapeHtml(def.key)}">${Math.round(value)}</output>
          <span class="slider-cost${def.cost < 0 ? ' is-negative' : ''}">${escapeHtml(sliderCostText(def.cost))}</span>
        </span>
      </div>`;
  }).join('');

  for (const input of list.querySelectorAll('input[data-slider-key]')) {
    input.addEventListener('input', () => {
      const key = input.dataset.sliderKey;
      const def = sliderDefs.find((item) => item.key === key);
      if (!def) return;
      const value = Number(input.value);
      store.setGame({ sliders: { ...store.game.sliders, [key]: value } });
      input.style.setProperty('--pct', `${pctFor(def, value)}%`);
      const out = document.getElementById(`slider-out-${key}`);
      if (out) out.textContent = String(Math.round(value));
    });
  }
}

/**
 * 数值同步（订阅 sliders）：只原地更新 value / --pct / output，
 * 绝不直建 list.innerHTML；正在拖拽 / 聚焦的滑条跳过回写，
 * 避免打断原生连续拖动。外部变化（开局重置、回台结算回写）才生效。
 */
export function syncSliderInputs() {
  const list = $('#slider-list');
  if (!list) return;
  const { sliderDefs, sliders } = store.game;
  if (!sliderDefs.length) return;

  for (const input of list.querySelectorAll('input[data-slider-key]')) {
    const key = input.dataset.sliderKey;
    const def = sliderDefs.find((item) => item.key === key);
    if (!def) continue;
    const raw = num(sliders[key], def.value);
    if (!Number.isFinite(raw)) continue;
    /* 正在拖拽 / 键盘聚焦的滑条由原生 input 事件主导，跳过回写避免打断连续拖动。 */
    if (document.activeElement === input) continue;
    input.value = String(raw);
    input.style.setProperty('--pct', `${pctFor(def, raw)}%`);
    const out = document.getElementById(`slider-out-${key}`);
    if (out) out.textContent = String(Math.round(raw));
  }
}

/* ------------------------------------------------------------------ 预算 */

export function renderBudget() {
  const { budgetUsed, budgetLimit, budgetBreakdown, sliderDefs, gmmWarning } = store.game;
  const used = num(budgetUsed, NaN);
  const limit = num(budgetLimit, NaN);
  const known = Number.isFinite(used) && Number.isFinite(limit);
  const over = known && used > limit;
  const scale = Number.isFinite(limit) && limit > 0 ? limit : 100;

  const valueEl = $('#budget-value');
  if (valueEl) {
    valueEl.textContent = known
      ? `${used.toFixed(1)} / ${limit.toFixed(0)}`
      : `— / ${Number.isFinite(limit) ? limit.toFixed(0) : '—'}`;
    valueEl.classList.toggle('is-over', over);
  }

  // 分段堆叠：正成本向右堆叠，负成本（税收类）单独显示为负段。
  const stack = $('#budget-stack');
  if (stack) {
    // 后端 budget_used = Σ(value × budget_cost)，负成本政策（税率类）抵扣总额。
    // 堆叠条按「净额」画：正成本段从左堆叠，负成本段画在正段左侧的独立负区，
    // 两者之和才是 budget_used；超限时把超出的部分标红。
    const positives = [];
    const negatives = [];
    sliderDefs.forEach((def, index) => {
      const raw = num(budgetBreakdown?.[def.key], NaN);
      if (!Number.isFinite(raw) || raw === 0) return;
      const seg = {
        key: def.key,
        label: def.label,
        value: raw,
        color: SEGMENT_COLORS[index % SEGMENT_COLORS.length],
      };
      (raw > 0 ? positives : negatives).push(seg);
    });
    const positiveSum = positives.reduce((sum, seg) => sum + seg.value, 0);
    const negativeSum = negatives.reduce((sum, seg) => sum + seg.value, 0);
    const net = positiveSum + negativeSum;

    const segHtml = (seg, widthPct, isOver) => `<span class="budget-seg${isOver ? ' is-over' : ''}"
      data-seg="${escapeHtml(seg.key)}" style="width:${widthPct.toFixed(2)}%;background:${seg.color}"
      title="${escapeHtml(seg.label)} ${seg.value > 0 ? '+' : ''}${seg.value.toFixed(1)}"></span>`;

    const positiveHtml = positives.map((seg) => {
      const width = clamp(seg.value / scale * 100, 0, 100);
      return segHtml(seg, width, over && seg.value > 0);
    }).join('');
    const negativeHtml = negatives.map((seg) => {
      // 宽度按绝对值占比分配给外层负区（外层宽度 = |负和| / 上限），
      // 子段用 flex-grow 按绝对值分摊，避免百分比在收缩的 flex 项里循环解析。
      return `<span class="budget-seg" data-seg="${escapeHtml(seg.key)}"
        style="flex:${Math.abs(seg.value).toFixed(2)} 1 0;background:${seg.color}"
        title="${escapeHtml(seg.label)} ${seg.value.toFixed(1)}"></span>`;
    }).join('');
    const negativeWidth = clamp(Math.abs(negativeSum) / scale * 100, 0, 100);

    stack.innerHTML = negativeHtml
      ? `<span class="budget-neg" style="flex:0 0 ${negativeWidth.toFixed(2)}%"
               title="抵扣项合计 ${negativeSum.toFixed(1)}">${negativeHtml}</span>${positiveHtml}`
      : positiveHtml || '<span class="budget-seg" style="width:0"></span>';
    stack.dataset.net = String(net);

    const legend = $('#budget-legend');
    if (legend) {
      const all = [...negatives, ...positives];
      legend.innerHTML = all.map((seg) => `
        <span><i style="background:${seg.color}"></i>${escapeHtml(seg.label)}
          <b>${seg.value > 0 ? '+' : ''}${seg.value.toFixed(1)}</b></span>`).join('')
        + `<span class="budget-net">净额 <b>${net.toFixed(1)}</b></span>`;
    }
  }

  const warning = $('#budget-warning');
  if (warning) {
    const messages = [];
    if (over) {
      messages.push(`预算超限 ${(used - limit).toFixed(1)} 点。推进回合已锁定，请下调政策投入。`);
    }
    if (gmmWarning) messages.push(gmmWarning);
    warning.hidden = !messages.length;
    warning.textContent = messages.join(' ');
  }
}

/* -------------------------------------------------------------- 预测投影 */

export function setPreviewStatus(text, className = '') {
  const el = $('#preview-state');
  if (!el) return;
  el.textContent = text;
  el.className = `preview-state${className ? ` ${className}` : ''}`;
}

export function renderProjected() {
  const container = $('#projected-deltas');
  if (!container) return;
  const deltas = store.game.preview?.projected_deltas;
  if (!deltas || typeof deltas !== 'object') {
    container.innerHTML = '<span class="empty-note">拖动政策条后显示预测</span>';
    return;
  }
  const rows = METRIC_KEYS.map((key) => {
    const raw = deltas[key];
    const value = typeof raw === 'object' && raw !== null
      ? num(raw.delta ?? raw.change ?? raw.value, NaN)
      : num(raw, NaN);
    if (!Number.isFinite(value)) return '';
    return `<div class="projected-item"><span>${escapeHtml(metricSpec(key).title || key)}</span>`
      + `<b class="${deltaTone(value)}">${signed(value, 2)}</b></div>`;
  }).filter(Boolean);
  container.innerHTML = rows.length ? rows.join('') : '<span class="empty-note">本回合无显著变化</span>';
}

/* -------------------------------------------------------------- 双轨折线 */

export function renderMiniChart() {
  const tabs = $('#mini-chart-tabs');
  const key = store.ui.miniChartMetric;
  if (tabs) {
    tabs.innerHTML = METRIC_KEYS.map((metric) => `
      <button type="button" class="mini-tab${metric === key ? ' is-active' : ''}" data-mini-metric="${metric}">
        ${escapeHtml(metricSpec(metric).title || metric)}
      </button>`).join('');
  }
  renderMiniTrack(
    'chart-mini-track',
    store.game.historySeries,
    key,
    metricSpec(key).title || '',
  );
}

export function bindDomestic() {
  $('#mini-chart-tabs')?.addEventListener('click', (event) => {
    const button = event.target.closest('[data-mini-metric]');
    if (!button) return;
    store.setUi({ miniChartMetric: button.dataset.miniMetric });
  });

  subscribe(['sliderDefs'], renderSliders);
  subscribe(['sliders'], syncSliderInputs);
  subscribe(['budgetUsed', 'budgetLimit', 'budgetBreakdown', 'gmmWarning'], renderBudget);
  subscribe(['preview'], renderProjected);
  subscribe(['historySeries', 'metricSpecs', 'ui.miniChartMetric'], renderMiniChart);
  subscribe(
    ['stability', 'stabilityScore', 'stabilityTier', 'stabilityEffects', 'reputation', 'eraId', 'countries'],
    renderStabilityReputation,
  );
  subscribe(['countries', 'playerCode', 'eraId', 'stateMetrics'], renderMilitaryOverview);
  renderStabilityReputation();
  renderMilitaryOverview();
  // 隐藏态下迷你折线容器无尺寸，ensureChart 直接返回；坞可见后重绘。
  document.addEventListener('dock:visible', (event) => {
    if (event.detail?.tab === 'domestic') renderMiniChart();
  });
}

/* --------------------------------------------------- 稳定度 / 外交声誉 */

/** 后端 7 档稳定度；徽标颜色由档位索引决定（0 = 崩溃 … 6 = 鼎盛）。 */
const STABILITY_TIERS = ['崩溃', '危机', '动荡', '常态', '稳固', '繁荣', '鼎盛'];

function stabilityTierIndex(value, tier) {
  const known = STABILITY_TIERS.indexOf(String(tier || '').trim());
  if (known >= 0) return known;
  if (value <= -2) return 0;
  if (value <= -1.2) return 1;
  if (value <= -0.4) return 2;
  if (value < 0.4) return 3;
  if (value < 1.2) return 4;
  if (value < 2) return 5;
  return 6;
}

function reputationTone(value) {
  if (value >= 70) return { tone: 'is-rep-high', label: '威望崇隆' };
  if (value >= 40) return { tone: 'is-rep-mid', label: '声望平稳' };
  return { tone: 'is-rep-low', label: '声誉受损' };
}

/** 四维漂移胶囊的短名；时代有专属指标标题时优先用本时代叫法。 */
const DRIFT_LABEL = {
  economy: '商贸',
  military: '军备',
  society: '社会',
  diplomacy: '外交',
};

function driftLabel(key) {
  return metricSpec(key)?.title || DRIFT_LABEL[key] || String(key || '');
}

function signedText(value, digits = 1) {
  const n = num(value, 0);
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
}

/** 稳定度对四维核心指标的实时漂移紧凑胶囊（本时代指标名 +0.5 · …）。 */
function stabilityDriftPillsHtml(effects) {
  return Object.keys(DRIFT_LABEL).map((key) => {
    const label = driftLabel(key);
    const drift = num(effects.drifts?.[key], 0);
    const mult = num(effects.posMultipliers?.[key], 1);
    const tone = drift > 0 ? 'is-up' : drift < 0 ? 'is-down' : 'is-flat';
    return `<span class="sr-drift ${tone}" data-metric="${escapeHtml(key)}"`
      + ` title="${escapeHtml(label)}：每回合漂移 ${signedText(drift, 2)}，正向政策乘数 ×${mult.toFixed(2)}">`
      + `${escapeHtml(label)} ${signedText(drift, 1)}</span>`;
  }).join('');
}

/** 紧凑双卡：稳定度（-3.0..+3.0 与 0–100 评分条）+ 外交声誉（0–100）。 */
export function renderStabilityReputation() {
  const root = document.getElementById('stability-rep-bar');
  if (!root) return;
  const { eraId, stability, stabilityScore, stabilityTier, reputation, stabilityEffects } = store.game;
  if (!eraId) {
    root.innerHTML = '<p class="sr-empty">载入时代剧本后显示国家稳定度与外交声誉。</p>';
    return;
  }

  const stab = clamp(num(stability, 0), -3, 3);
  const score = clamp(num(stabilityScore, 50), 0, 100);
  const tierIndex = stabilityTierIndex(stab, stabilityTier);
  const tierLabel = String(stabilityTier || '').trim() || STABILITY_TIERS[tierIndex];
  const rep = Math.round(clamp(num(reputation, 50), 0, 100));
  const repTone = reputationTone(rep);
  const sign = stab > 0 ? '+' : '';

  const effects = computeStabilityEffects(eraId, stab, stabilityEffects || null);
  const driftPills = stabilityDriftPillsHtml(effects);
  const repDelta = REPUTATION_COEF * (rep - 50);
  const repDeltaText = `${repDelta > 0 ? '+' : ''}${repDelta.toFixed(1)}%`;

  root.innerHTML = `
    <article class="sr-card sr-stability">
      <div class="sr-head">
        <span class="sr-label">国家稳定度</span>
        <span class="sr-badge is-stab-${tierIndex}">${escapeHtml(tierLabel)}</span>
      </div>
      <div class="sr-body">
        <strong class="sr-num is-stab-${tierIndex}">${sign}${stab.toFixed(1)}</strong>
        <span class="sr-scale">/ ±3.0</span>
      </div>
      <div class="sr-track" role="progressbar" aria-valuemin="0" aria-valuemax="100"
           aria-valuenow="${Math.round(score)}" aria-label="稳定度评分 ${Math.round(score)}">
        <i class="sr-fill is-stab-${tierIndex}" style="width:${score.toFixed(1)}%"></i>
      </div>
      <span class="sr-note">稳定度评分 ${Math.round(score)} / 100</span>
      <div class="sr-drifts" aria-label="稳定度对四维指标的实时漂移">${driftPills}</div>
      <div class="sr-macro">
        <span class="sr-chip" title="正向政策收益乘数">正向政策 ×${effects.posMult.toFixed(2)}</span>
        <span class="sr-chip" title="负面 / 危机效果乘数">负面效果 ×${effects.negMult.toFixed(2)}</span>
      </div>
      <p class="sr-guide">调节下方内政滑块或前往政体中枢颁布决议可改变稳定度</p>
    </article>
    <article class="sr-card sr-reputation">
      <div class="sr-head">
        <span class="sr-label">外交声誉</span>
        <span class="sr-badge ${repTone.tone}">${escapeHtml(repTone.label)}</span>
      </div>
      <div class="sr-body">
        <strong class="sr-num ${repTone.tone}">${rep}</strong>
        <span class="sr-scale">/ 100</span>
      </div>
      <div class="sr-track" role="progressbar" aria-valuemin="0" aria-valuemax="100"
           aria-valuenow="${rep}" aria-label="外交声誉 ${rep}">
        <i class="sr-fill ${repTone.tone}" style="width:${rep}%"></i>
      </div>
      <span class="sr-note">国际声望影响盟友号召与条约接受度</span>
      <div class="sr-rep-mod">${renderReputationPillHtml(rep, true)}</div>
      <p class="sr-guide">行动成功率修正 = +${REPUTATION_COEF} × (声誉 − 50) = ${repDeltaText}</p>
    </article>`;
}

/** 综合军力与人力构成卡：写入 #military-overview-root。 */
export function renderMilitaryOverview() {
  const root = document.getElementById('military-overview-root');
  if (!root) return;
  if (!store.game.eraId) {
    root.innerHTML = '<p class="sr-empty">载入时代剧本后显示国家人力储备与综合军力构成。</p>';
    return;
  }
  root.innerHTML = renderMilitaryOverviewHtml(store.game);
}
