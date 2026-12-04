/**
 * hud/topbar.js — 顶栏：国旗国名 / 年份回合 / 四维指标 / 外交点数 / 推进回合。
 *
 * 指标条始终按后端 0–100 内部评分绘制（state_metrics 恒在 0–100），
 * 物理量（塔兰特 / 艘 / % / 指数 / 月份）作为独立大号数字显示；
 * 失败线与通关线按评分刻度定位，本剧本无线时画灰色虚线占位。
 */

import {
  METRIC_KEYS,
  escapeHtml,
  num,
  clamp,
  metricTier,
  formatPhysical,
  physicalValue,
  deltaText,
  deltaTone,
  yearFull,
  signed,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import {
  store,
  subscribe,
  metricSpec,
  metricScore,
  baselineScore,
  canAdvance,
} from '../state.js';

const $ = (selector) => document.querySelector(selector);

/* -------------------------------------------------------------- 指标详卡 */

let tipEl = null;
let tipKey = '';

export function metricTipHtml(key) {
  const spec = metricSpec(key);
  const score = metricScore(key);
  const tier = metricTier(spec, score);
  const delta = num(store.game.metricDeltas?.[key], 0);
  const baseline = baselineScore(key);
  const physical = formatPhysical(spec, physicalValue(spec, score));
  const defeat = Number(spec.defeat_threshold);
  const victory = spec.victory_threshold === null || spec.victory_threshold === undefined
    ? null
    : Number(spec.victory_threshold);

  const thresholdRows = [];
  if (Number.isFinite(defeat)) {
    const margin = score - defeat;
    thresholdRows.push(`<span class="fail">失败红线 ${defeat} · 余量 ${margin >= 0 ? '+' : ''}${margin.toFixed(1)}</span>`);
  }
  if (victory !== null && Number.isFinite(victory)) {
    const gap = score - victory;
    thresholdRows.push(`<span class="win">通关金线 ${victory} · ${gap >= 0 ? `超出 +${gap.toFixed(1)}` : `尚差 ${Math.abs(gap).toFixed(1)}`}</span>`);
  }
  if (!thresholdRows.length) {
    thresholdRows.push('<span class="none">本剧本未设失败 / 通关线</span>');
  }

  const baselineText = baseline === null
    ? '—'
    : `${baseline.toFixed(1)}（${signed(score - baseline)}）`;

  return `
    <div class="mt-head">
      <span class="mt-title">${escapeHtml(spec.title || key)}</span>
      <span class="mt-tier" style="color:var(--${escapeHtml(tier.tone === 'accent' ? 'accent-strong' : tier.tone)})">${escapeHtml(tier.label)}</span>
    </div>
    <p class="mt-meaning">${escapeHtml(spec.meaning || '该指标由本时代模型推演，暂无历史释义。')}</p>
    <div class="mt-grid">
      <span class="k">物理量</span><span class="v"><b>${escapeHtml(physical)}</b></span>
      <span class="k">内部模型评分</span><span class="v">${score.toFixed(1)} / 100</span>
      <span class="k">本回合变化</span><span class="v">${escapeHtml(deltaText(delta))}</span>
      <span class="k">相对史实基线</span><span class="v">${escapeHtml(baselineText)}</span>
    </div>
    <div class="mt-thresholds">${thresholdRows.join('')}</div>
    <div class="mt-drivers"><span class="mt-label">驱动来源</span>${escapeHtml(spec.drivers || '由本时代内阁与宏观回归器共同驱动。')}</div>
  `;
}

function showMetricTip(anchor, key) {
  tipEl = tipEl || $('#metric-tip');
  if (!tipEl || !anchor) return;
  tipKey = key;
  tipEl.innerHTML = metricTipHtml(key);
  tipEl.hidden = false;
  const rect = anchor.getBoundingClientRect();
  const host = $('#app').getBoundingClientRect();
  const width = tipEl.offsetWidth;
  const height = tipEl.offsetHeight;
  const left = clamp(rect.left - host.left, 8, Math.max(8, host.width - width - 8));
  const top = rect.bottom - host.top + 6;
  tipEl.style.left = `${Math.round(left)}px`;
  tipEl.style.top = `${Math.round(Math.min(top, host.height - height - 8))}px`;
}

export function hideMetricTip() {
  if (!tipEl) return;
  tipKey = '';
  tipEl.hidden = true;
}

/* ------------------------------------------------------------------ 渲染 */

function metricCardHtml(key) {
  const spec = metricSpec(key);
  const score = metricScore(key);
  const tier = metricTier(spec, score);
  const delta = num(store.game.metricDeltas?.[key], 0);
  const physical = formatPhysical(spec, physicalValue(spec, score));
  const defeat = Number(spec.defeat_threshold);
  const victory = spec.victory_threshold === null || spec.victory_threshold === undefined
    ? null
    : Number(spec.victory_threshold);

  const thresholds = [
    Number.isFinite(defeat)
      ? `<b class="metric-threshold is-defeat" style="left:${clamp(defeat, 0, 100)}%" title="失败红线 ${defeat}"></b>`
      : '',
    victory !== null && Number.isFinite(victory)
      ? `<b class="metric-threshold is-victory" style="left:${clamp(victory, 0, 100)}%" title="通关金线 ${victory}"></b>`
      : '<b class="metric-threshold is-absent" style="left:0" title="本剧本未设通关金线"></b>',
  ].join('');

  return `
    <article class="metric metric-${escapeHtml(key)}" data-metric="${escapeHtml(key)}" tabindex="0"
             aria-label="${escapeHtml(spec.title || key)} ${escapeHtml(physical)}，${escapeHtml(tier.label)}">
      <div class="metric-head">
        <span class="metric-label">${escapeHtml(spec.title || key)}</span>
        <span class="metric-tier tone-${escapeHtml(tier.tone)}">${escapeHtml(tier.label)}</span>
      </div>
      <div class="metric-read">
        <span class="metric-value">${escapeHtml(physical)}</span>
        <span class="metric-delta ${deltaTone(delta)}">${escapeHtml(deltaText(delta))}</span>
      </div>
      <div class="metric-track">
        <i style="width:${clamp(score, 0, 100)}%"></i>
        ${thresholds}
      </div>
    </article>`;
}

export function renderTopbar() {
  const { game, ui } = store;

  const flagBox = $('#player-flag');
  if (flagBox && flagBox.dataset.code !== game.playerCode) {
    flagBox.innerHTML = game.playerCode
      ? renderFlagSvg(game.playerCode, { size: 40, name: game.playerName })
      : '';
    flagBox.dataset.code = game.playerCode;
  }
  $('#player-name').textContent = game.playerName || '等待剧本';
  $('#player-sub').textContent = game.eraMeta?.title
    ? `${game.eraMeta.title} · ${game.eraMeta.subtitle || ''}`
    : '跨时代治国模拟';

  $('#year-label').textContent = game.eraId ? yearFull(game.year) : '—';
  const total = num(game.totalTurns, 0);
  const turn = num(game.currentTurn, 0);
  $('#turn-label').textContent = game.eraId ? `回合 ${turn || '—'} / ${total || '—'}` : '等待剧本载入';
  $('#turn-progress-fill').style.width = total > 0 ? `${clamp((turn / total) * 100, 0, 100)}%` : '0%';

  $('#metrics').innerHTML = METRIC_KEYS.map(metricCardHtml).join('');

  const points = num(game.diplomacyPoints, NaN);
  $('#diplomacy-points').textContent = Number.isFinite(points) ? String(points) : '—';

  const btnNext = $('#btn-next');
  btnNext.disabled = !canAdvance();
  btnNext.classList.toggle('is-busy', game.nextLocked);
  btnNext.textContent = game.nextLocked
    ? '结算中…'
    : game.gameOver ? '推演结束'
      : ui.startingEra ? '载入中…' : '推进回合';

  if (tipKey && !document.querySelector(`.metric[data-metric="${tipKey}"]`)) hideMetricTip();
}

/* ------------------------------------------------------------------ 绑定 */

export function bindTopbar({ onAdvance, onOpenGuide, onOpenTutorial, onOpenMenu }) {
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

  $('#btn-next')?.addEventListener('click', () => onAdvance?.());
  $('#btn-guide')?.addEventListener('click', () => onOpenGuide?.());
  $('#btn-tutorial')?.addEventListener('click', () => onOpenTutorial?.());
  $('#btn-menu')?.addEventListener('click', () => onOpenMenu?.());

  subscribe(
    [
      'eraId', 'eraMeta', 'playerCode', 'playerName', 'year', 'currentTurn', 'totalTurns',
      'stateMetrics', 'metricDeltas', 'metricSpecs', 'diplomacyPoints', 'budgetValid',
      'nextLocked', 'previewPending', 'gameOver', 'ui.mapLoading', 'ui.startingEra',
    ],
    renderTopbar,
  );
}
