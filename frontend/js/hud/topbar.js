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
import {
  renderStabilityBadgeHtml,
  renderStabilityTooltipHtml,
  renderMilitaryOverviewHtml,
} from './military_summary.js';
import { openDockTab } from './shell.js';

const $ = (selector) => document.querySelector(selector);

const METRIC_FALLBACK_LABEL = {
  economy: '经济',
  military: '军事',
  society: '社会',
  diplomacy: '外交',
};

function metricLabel(key) {
  return metricSpec(key)?.title || METRIC_FALLBACK_LABEL[key] || String(key || '');
}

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

  const militaryBlock = key === 'military'
    ? `<div class="mt-military">${renderMilitaryOverviewHtml(store.game)}</div>`
    : '';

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
    ${militaryBlock}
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

/* ---------------------------------------------------------- 崩溃预警悬浮解释 */

function showCrisisTip() {
  const pill = $('#crisis-pill');
  const tip = $('#crisis-tip');
  const crisis = store.game.crisisCountdown;
  if (!pill || !tip || !crisis?.active) return;

  const turnsBelow = num(crisis.turns_below, 1);
  const maxTurns = Math.max(1, num(crisis.max_turns, 2));
  const remain = Math.max(1, maxTurns - turnsBelow);
  const breached = Array.isArray(crisis.breached_metrics) ? crisis.breached_metrics : [];
  const names = breached.map(metricLabel).filter(Boolean);

  tip.innerHTML = `
    <div class="ct-head">⚠ 崩溃宽限期倒计时（${turnsBelow} / ${maxTurns} 回合）</div>
    <p class="ct-body">当前有核心指标跌破失败红线${names.length ? `（<b>${escapeHtml(names.join('、'))}</b>）` : ''}。连续 <b>${maxTurns}</b> 个回合低于红线将触发政权崩溃终局。</p>
    <p class="ct-action">您还剩 <b>${remain}</b> 个回合将危急指标拉回红线之上：可调整内政政策条、执行外交或借助事件抉择止损。</p>`;
  tip.hidden = false;

  const host = $('#app').getBoundingClientRect();
  const rect = pill.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const left = clamp(rect.left - host.left, 8, Math.max(8, host.width - width - 8));
  const top = clamp(rect.bottom - host.top + 6, 8, Math.max(8, host.height - height - 8));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

export function hideCrisisTip() {
  const tip = $('#crisis-tip');
  if (tip) tip.hidden = true;
}

function renderCrisisPill() {
  const pill = $('#crisis-pill');
  if (!pill) return;
  const crisis = store.game.crisisCountdown;
  if (!store.game.eraId || store.game.gameOver || !crisis?.active) {
    pill.hidden = true;
    pill.innerHTML = '';
    hideCrisisTip();
    return;
  }

  const turnsBelow = num(crisis.turns_below, 1);
  const maxTurns = Math.max(1, num(crisis.max_turns, 2));
  const breached = Array.isArray(crisis.breached_metrics) ? crisis.breached_metrics : [];
  const names = breached.map(metricLabel).filter(Boolean);
  const labelText = names.length ? ` · 危急项：${names.join(' / ')}` : '';
  pill.hidden = false;
  pill.innerHTML = `
    <span class="cp-dot" aria-hidden="true"></span>
    <span class="cp-text">⚠ 崩溃预警 ${turnsBelow}/${maxTurns} 回合${escapeHtml(labelText)}</span>`;
}

/* ------------------------------------------------------ 稳定度胶囊与详卡 */

let stabilityTipOpen = false;
let stabilityTipPinned = false;
let stabilityHideTimer = 0;

function cancelStabilityHide() {
  if (!stabilityHideTimer) return;
  window.clearTimeout(stabilityHideTimer);
  stabilityHideTimer = 0;
}

function scheduleStabilityHide() {
  cancelStabilityHide();
  if (stabilityTipPinned) return;
  stabilityHideTimer = window.setTimeout(() => {
    stabilityHideTimer = 0;
    hideStabilityTip();
  }, 220);
}

function renderStabilitySlot() {
  const slot = $('#topbar-stability');
  if (!slot) return;
  if (!store.game.eraId) {
    slot.innerHTML = '';
    hideStabilityTip();
    return;
  }
  slot.innerHTML = renderStabilityBadgeHtml(store.game);
}

export function showStabilityTip() {
  const slot = $('#topbar-stability');
  const tip = $('#stability-tip');
  if (!slot || !tip || !store.game.eraId) return;
  tip.innerHTML = renderStabilityTooltipHtml(store.game);
  /* 详卡可点击（内含「前往内政」按钮），因此显式打开 pointer-events。 */
  tip.style.position = 'absolute';
  tip.style.zIndex = 'var(--z-float)';
  tip.style.pointerEvents = 'auto';
  tip.hidden = false;
  stabilityTipOpen = true;

  const host = $('#app').getBoundingClientRect();
  const anchor = slot.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const left = clamp(anchor.left - host.left, 8, Math.max(8, host.width - width - 8));
  const top = clamp(anchor.bottom - host.top + 6, 8, Math.max(8, host.height - height - 8));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

export function hideStabilityTip() {
  cancelStabilityHide();
  const tip = $('#stability-tip');
  if (tip) tip.hidden = true;
  stabilityTipOpen = false;
  stabilityTipPinned = false;
}

/** 短暂高亮内政滑块与稳定度卡片，引导玩家调节稳定度。 */
function flashStabilityPolicyTargets() {
  const targets = [
    document.querySelector('.domestic-sliders'),
    document.getElementById('stability-rep-bar'),
  ].filter(Boolean);
  for (const el of targets) {
    el.classList.add('is-stability-focus');
    el.style.outline = '2px solid var(--accent-strong)';
    el.style.boxShadow = '0 0 0 4px var(--accent-soft)';
    el.style.transition = 'box-shadow 220ms ease, outline-color 220ms ease';
    window.setTimeout(() => {
      el.classList.remove('is-stability-focus');
      el.style.outline = '';
      el.style.boxShadow = '';
    }, 2200);
  }
}

function jumpToStabilityPolicy() {
  hideStabilityTip();
  openDockTab('domestic');
  window.setTimeout(flashStabilityPolicyTargets, 180);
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

  const breachedSet = new Set(
    store.game.crisisCountdown?.active && Array.isArray(store.game.crisisCountdown.breached_metrics)
      ? store.game.crisisCountdown.breached_metrics
      : [],
  );
  const isBreached = breachedSet.has(key) || (Number.isFinite(defeat) && score < defeat);

  return `
    <article class="metric metric-${escapeHtml(key)}${isBreached ? ' is-breached' : ''}" data-metric="${escapeHtml(key)}" tabindex="0"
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
  /* 未选定剧本前隐藏常驻 HUD：避免主菜单阶段闪现英文占位指标与「危急 0」。 */
  document.body.classList.toggle('is-pregame', !game.eraId);

  const flagBox = $('#player-flag');
  if (flagBox && flagBox.dataset.code !== game.playerCode) {
    flagBox.innerHTML = game.playerCode
      ? renderFlagSvg(game.playerCode, { size: 40, name: game.playerName })
      : '';
    flagBox.dataset.code = game.playerCode;
  }
  const dockFlagBox = $('#dock-flag');
  if (dockFlagBox && dockFlagBox.dataset.code !== game.playerCode) {
    dockFlagBox.innerHTML = game.playerCode
      ? renderFlagSvg(game.playerCode, { size: 36, name: game.playerName })
      : '';
    dockFlagBox.dataset.code = game.playerCode;
  }
  $('#player-name').textContent = game.playerName || 'Chronicle ML';
  const diffLabel = game.difficulty === 'hardcore' ? '铁人硬核' : '历史标准';
  const subText = game.eraMeta?.title || '历史推演';
  $('#player-sub').textContent = subText;

  const dockName = $('#dock-country-name');
  if (dockName) dockName.textContent = game.playerName || 'Chronicle ML';
  const dockEra = $('#dock-era-tag');
  if (dockEra) dockEra.textContent = game.eraMeta?.title ? `${game.eraMeta.title} · ${diffLabel}` : '政务总览';

  $('#year-label').textContent = game.eraId ? yearFull(game.year) : '—';
  const total = num(game.totalTurns, 0);
  const turn = num(game.currentTurn, 0);
  $('#turn-label').textContent = !game.eraId
    ? '等待剧本载入'
    : game.endlessMode
      ? `自由延续 · 第 ${turn || '—'} 回合`
      : `回合 ${turn || '—'} / ${total || '—'}`;
  $('#turn-progress-fill').style.width = game.endlessMode
    ? '100%'
    : (total > 0 ? `${clamp((turn / total) * 100, 0, 100)}%` : '0%');

  $('#metrics').innerHTML = METRIC_KEYS.map(metricCardHtml).join('');

  const points = num(game.diplomacyPoints, NaN);
  $('#diplomacy-points').textContent = Number.isFinite(points) ? String(points) : '—';

  const btnNext = $('#btn-next');
  btnNext.disabled = game.gameOver ? false : !canAdvance();
  btnNext.classList.toggle('is-busy', game.nextLocked);
  btnNext.textContent = game.nextLocked
    ? '结算中…'
    : game.gameOver ? '终局 / 继续'
      : ui.startingEra ? '载入中…' : '推进回合';

  renderCrisisPill();
  renderEventPill();
  renderStabilitySlot();
  if (tipKey && !document.querySelector(`.metric[data-metric="${tipKey}"]`)) hideMetricTip();
}

export function renderEventPill({ forceShow = false, pulse = false } = {}) {
  const pill = $('#event-pill');
  if (!pill) return;
  const { eraId, gameOver, activeEvent, selectedEventOptionId, selectedEventOption } = store.game;
  const cardOpen = !forceShow && document.querySelector('.event-card') !== null;
  if (!eraId || gameOver || !activeEvent || cardOpen) {
    pill.hidden = true;
    pill.classList.remove('is-pending', 'is-decided', 'is-arriving');
    return;
  }

  const decided = selectedEventOptionId !== null;
  const options = Array.isArray(activeEvent.options) ? activeEvent.options : [];
  const option = decided
    ? (selectedEventOption || options.find((item) => String(item.id) === String(selectedEventOptionId)))
    : null;
  const title = String(activeEvent.title || '历史事件');
  const detail = decided && option?.text ? option.text : title;

  pill.classList.toggle('is-pending', !decided);
  pill.classList.toggle('is-decided', decided);
  pill.title = decided
    ? `已选定「${detail}」，点击可重新打开事件卡修改`
    : `待决事件《${title}》，点击展开事件卡做出抉择`;
  pill.innerHTML = `
    <span class="ep-dot" aria-hidden="true"></span>
    <span class="ep-tag">${decided ? '已选定' : '待决事件'}</span>
    <span class="ep-title">${escapeHtml(detail)}</span>
    <span class="ep-action">${decided ? '修改' : '展开 ↗'}</span>`;
  pill.hidden = false;

  if (pulse) {
    pill.classList.remove('is-arriving');
    void pill.offsetWidth;
    pill.classList.add('is-arriving');
  }
}

/* ------------------------------------------------------------------ 绑定 */

export function bindTopbar({ onAdvance, onOpenGuide, onOpenTutorial, onOpenMenu, onReopenEvent }) {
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

  const crisisPill = $('#crisis-pill');
  crisisPill?.addEventListener('mouseenter', showCrisisTip);
  crisisPill?.addEventListener('mouseleave', hideCrisisTip);
  crisisPill?.addEventListener('focusin', showCrisisTip);
  crisisPill?.addEventListener('focusout', hideCrisisTip);

  const stabilitySlot = $('#topbar-stability');
  stabilitySlot?.addEventListener('mouseover', showStabilityTip);
  stabilitySlot?.addEventListener('mouseenter', cancelStabilityHide);
  stabilitySlot?.addEventListener('focusin', showStabilityTip);
  stabilitySlot?.addEventListener('click', () => {
    if (stabilityTipOpen && stabilityTipPinned) {
      hideStabilityTip();
      return;
    }
    stabilityTipPinned = true;
    showStabilityTip();
  });
  stabilitySlot?.addEventListener('mouseleave', scheduleStabilityHide);
  stabilitySlot?.addEventListener('focusout', scheduleStabilityHide);

  const stabilityTip = $('#stability-tip');
  stabilityTip?.addEventListener('mouseenter', cancelStabilityHide);
  stabilityTip?.addEventListener('mouseleave', scheduleStabilityHide);
  stabilityTip?.addEventListener('click', (event) => {
    if (event.target.closest?.('[data-jump-stability-policy]')) jumpToStabilityPolicy();
  });

  $('#btn-next')?.addEventListener('click', () => onAdvance?.());
  $('#btn-guide')?.addEventListener('click', () => onOpenGuide?.());
  $('#btn-tutorial')?.addEventListener('click', () => onOpenTutorial?.());
  $('#btn-menu')?.addEventListener('click', () => onOpenMenu?.());
  $('#event-pill')?.addEventListener('click', () => onReopenEvent?.());

  subscribe(
    [
      'eraId', 'eraMeta', 'difficulty', 'playerCode', 'playerName', 'year', 'currentTurn', 'totalTurns',
      'stateMetrics', 'metricDeltas', 'metricSpecs', 'diplomacyPoints', 'budgetValid',
      'crisisCountdown', 'nextLocked', 'previewPending', 'gameOver', 'endlessMode', 'ui.mapLoading', 'ui.startingEra',
      'stability', 'stabilityScore', 'stabilityTier', 'stabilityEffects', 'countries',
      'activeEvent', 'selectedEventOptionId', 'selectedEventOption',
    ],
    renderTopbar,
  );
}
