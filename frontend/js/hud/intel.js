/**
 * hud/intel.js — 情报坞：政局研判 / 邻国名单 / 编年史。
 *
 * 邻国名单同时是地图外交的键盘等价入口：地图 SVG 路径不进入无障碍树，
 * 键盘用户在这里点开同一张外交卡。
 */

import {
  escapeHtml,
  num,
  riskText,
  riskPercent,
  riskTone,
  relationBand,
  yearShort,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { store, subscribe, mapStateFor, activeWarFor, displayName } from '../state.js';

let logFilter = 'all'; // 'all' | 'dispatches'

const DISPATCH_KIND_META = {
  war: { label: '宣战', tone: 'is-danger' },
  ultimatum: { label: '通牒', tone: 'is-danger' },
  coalition: { label: '包围网', tone: 'is-danger' },
  embargo: { label: '禁运', tone: 'is-warn' },
  annexation: { label: '吞并', tone: 'is-warn' },
  alliance: { label: '结盟', tone: 'is-ok' },
  peace: { label: '和约', tone: 'is-ok' },
};

function dispatchKindMeta(kind) {
  return DISPATCH_KIND_META[String(kind || '').toLowerCase()] || { label: '外交', tone: 'is-info' };
}

/* ------------------------------------------------------------------ 研判 */

export function renderSummary() {
  const box = document.querySelector('#politics-summary');
  if (!box) return;
  const { preview, xray, budgetUsed, budgetLimit } = store.game;

  const consensus = preview?.stacking_consensus ?? xray?.stacking_consensus;
  const bayes = preview?.bayes_crisis_prob ?? xray?.bayes_crisis_prob;
  const gmmScore = preview?.gmm_anomaly_score ?? xray?.gmm_anomaly_score;
  const anomaly = preview?.is_anomaly ?? xray?.is_anomaly;
  const budgetKnown = Number.isFinite(num(budgetUsed, NaN)) && Number.isFinite(num(budgetLimit, NaN));
  const over = budgetKnown && Number(budgetUsed) > Number(budgetLimit);

  const cells = [
    {
      label: 'Stacking 共识',
      value: consensus === null || consensus === undefined ? '—' : riskText(consensus),
      cls: consensus === null || consensus === undefined ? '' : riskTone(consensus),
    },
    {
      label: '危机后验',
      value: bayes === null || bayes === undefined ? '—' : riskText(bayes),
      cls: bayes === null || bayes === undefined ? '' : riskTone(bayes),
    },
    {
      label: 'GMM 异常',
      value: anomaly === true ? '黑天鹅' : anomaly === false ? '常态' : (gmmScore === undefined ? '—' : num(gmmScore, 0).toFixed(2)),
      cls: anomaly === true ? 'is-bad' : '',
    },
    {
      label: '预算状态',
      value: over ? '超限' : budgetKnown ? '合规' : '待推演',
      cls: over ? 'is-bad' : budgetKnown ? 'is-good' : '',
    },
  ];

  box.innerHTML = cells.map((cell) => `
    <div class="summary-cell">
      <span class="k">${escapeHtml(cell.label)}</span>
      <span class="v ${cell.cls}">${escapeHtml(cell.value)}</span>
    </div>`).join('');
}

/* ------------------------------------------------------------------ 事件抉择回显 */

export function renderEventDecision() {
  const box = document.querySelector('#event-decision');
  if (!box) return;
  const { activeEvent, selectedEventOptionId, selectedEventOption } = store.game;
  if (!activeEvent || selectedEventOptionId === null) {
    box.hidden = true;
    box.innerHTML = '';
    return;
  }
  const options = Array.isArray(activeEvent.options) ? activeEvent.options : [];
  const option = selectedEventOption
    || options.find((item) => String(item.id) === String(selectedEventOptionId));
  box.hidden = false;
  box.innerHTML = `
    <span class="ed-kicker">本回合已定抉择 · 推进回合时生效</span>
    <span class="ed-line">《${escapeHtml(activeEvent.title || '事件')}》→《${escapeHtml(option?.text || '—')}》</span>`;
}

/* ------------------------------------------------------------------ 邻国 */

export function renderNeighbors() {
  const container = document.querySelector('#neighbor-brief');
  if (!container) return;
  const list = store.game.neighbors;
  if (!Array.isArray(list) || !list.length) {
    container.innerHTML = '<p class="empty-note">暂无邻国情报</p>';
    return;
  }

  container.innerHTML = list.map((neighbor) => {
    const code = String(neighbor.code || '');
    const stateFor = mapStateFor(code);
    const relation = neighbor.relation ?? stateFor.relation;
    const risk = neighbor.war_risk ?? stateFor.war_risk;
    const winRate = neighbor.svm_win_rate ?? stateFor.svm_win_rate;
    const riskValue = riskPercent(risk);
    const riskCls = riskValue >= 65 ? 'risk-high' : riskValue >= 35 ? 'risk-mid' : 'risk-low';
    const riskLabel = riskValue >= 65 ? '高风险' : riskValue >= 35 ? '警戒' : '稳定';
    const name = displayName(code, stateFor.display_name, neighbor.display_name, neighbor.name);
    const band = Number.isFinite(Number(relation)) ? relationBand(relation) : '—';
    const war = activeWarFor(code);
    const isAtWar = Boolean(war) || /at_war|\bwar\b|交战/.test(String(neighbor.status || stateFor.status || '').toLowerCase());
    const chipCls = isAtWar ? 'risk-high is-war-chip' : riskCls;
    const chipLabel = isAtWar
      ? `⚔ ${Number.isFinite(Number(war?.warscore)) ? `${Number(war.warscore) >= 0 ? '+' : ''}${Math.round(Number(war.warscore))}%` : '交战'}`
      : riskLabel;
    return `
      <button type="button" class="neighbor-row${isAtWar ? ' is-at-war' : ''}" data-country-code="${escapeHtml(code)}"
              aria-label="${escapeHtml(name)}，关系${escapeHtml(band)}，开战风险 ${escapeHtml(riskText(risk))}，点击开展外交">
        <span class="neighbor-flag">${renderFlagSvg(code, { size: 26, name })}</span>
        <span class="neighbor-meta">
          <span class="neighbor-name">${escapeHtml(name)}</span>
          <span class="neighbor-rel">关系 ${escapeHtml(band)} · 风险 ${escapeHtml(riskText(risk))} · 胜率 ${escapeHtml(riskText(winRate))}</span>
        </span>
        <span class="risk-chip ${chipCls}">${escapeHtml(chipLabel)}</span>
      </button>`;
  }).join('');
}

/* ------------------------------------------------------------------ 编年史与世界速报 */

function dispatchItemHtml(d) {
  const km = dispatchKindMeta(d.kind);
  const year = d.year === undefined || d.year === null ? '' : yearShort(d.year);
  const driver = d.model_driver ? `<span class="dispatch-driver-tag">[${escapeHtml(d.model_driver)}]</span>` : '';
  const actor = d.actor_name || d.actor_code || '';
  const detail = d.detail ? `<span class="id-detail">${escapeHtml(d.detail)}</span>` : '';
  return `
    <li class="intel-dispatch-item ${km.tone}">
      <em>${escapeHtml(year)}</em>
      <div class="id-main">
        <div class="id-top">
          <span class="dispatch-kind-tag ${km.tone}">${escapeHtml(km.label)}</span>
          ${actor ? `<span class="id-actor">${escapeHtml(actor)}</span>` : ''}
          <strong>${escapeHtml(d.title || '')}</strong>
          ${driver}
        </div>
        ${detail}
      </div>
    </li>`;
}

export function renderEventLog() {
  const list = document.querySelector('#event-log');
  if (!list) return;
  const dispatches = Array.isArray(store.game.dispatchHistory) ? store.game.dispatchHistory : [];
  const log = Array.isArray(store.game.log) ? store.game.log : [];

  const dispatchTab = document.querySelector('#intel-dispatch-tab');
  if (dispatchTab) {
    dispatchTab.textContent = dispatches.length ? `速报 (${dispatches.length})` : '速报';
  }
  for (const btn of document.querySelectorAll('#intel-log-tabs [data-log-filter]')) {
    btn.classList.toggle('is-active', btn.dataset.logFilter === logFilter);
  }

  if (logFilter === 'dispatches') {
    if (!dispatches.length) {
      list.innerHTML = '<li class="empty-note">尚无世界外交速报</li>';
      return;
    }
    list.innerHTML = dispatches.slice(0, 40).map(dispatchItemHtml).join('');
    return;
  }

  if (!dispatches.length && !log.length) {
    list.innerHTML = '<li class="empty-note">尚无记载</li>';
    return;
  }

  const dispatchRows = dispatches.slice(0, 12).map(dispatchItemHtml);
  const logRows = log.slice(0, 32).map((entry) => `
    <li><em>${escapeHtml(entry.year === undefined || entry.year === null ? '' : yearShort(entry.year))}</em>`
    + `<strong>${escapeHtml(entry.text || '')}</strong></li>`);

  list.innerHTML = [...dispatchRows, ...logRows].join('');
}

export function bindIntel({ onSelectCountry, onReopenEvent }) {
  document.querySelector('#neighbor-brief')?.addEventListener('click', (event) => {
    const row = event.target.closest('[data-country-code]');
    if (row) onSelectCountry?.(row.dataset.countryCode);
  });
  document.querySelector('#event-decision')?.addEventListener('click', () => onReopenEvent?.());
  document.querySelector('#intel-log-tabs')?.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-log-filter]');
    if (!btn) return;
    logFilter = btn.dataset.logFilter === 'dispatches' ? 'dispatches' : 'all';
    renderEventLog();
  });

  subscribe(['preview', 'xray', 'budgetUsed', 'budgetLimit'], renderSummary);
  subscribe(['activeEvent', 'selectedEventOptionId', 'selectedEventOption'], renderEventDecision);
  subscribe(['neighbors', 'mapStates', 'activeWars'], renderNeighbors);
  subscribe(['log', 'dispatchHistory'], renderEventLog);
}
