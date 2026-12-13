/**
 * hud/intel.js — 情报坞：政局研判 / 邻国名单 / 编年史。
 *
 * 邻国名单同时是地图外交的键盘等价入口：地图 SVG 路径不进入无障碍树，
 * 键盘用户在这里点开同一张外交卡。
 */

import {
  escapeHtml,
  num,
  clamp,
  riskText,
  riskPercent,
  riskTone,
  relationBand,
  yearShort,
  primaryRisk,
  ruleWarOnset,
  anomalyGraceActive,
  ANOMALY_GRACE_TEXT,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { store, subscribe, mapStateFor, activeWarFor, displayName } from '../state.js';

let logFilter = 'all'; // 'all' | 'dispatches'
let neighborScope = 'major'; // 'major' | 'all'
let neighborQuery = '';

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

function hasRiskChannels(holder) {
  return Boolean(holder) && ['risk_channels', 'war_onset_risk', 'crisis_risk']
    .some((key) => holder[key] !== undefined && holder[key] !== null);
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
  const grace = anomalyGraceActive(preview);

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
      value: grace ? '校准期 · 免罚' : (anomaly === true ? '黑天鹅' : anomaly === false ? '常态' : (gmmScore === undefined ? '—' : num(gmmScore, 0).toFixed(2))),
      cls: anomaly === true && !grace ? 'is-bad' : '',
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
    </div>`).join('')
    + (grace ? `<p class="summary-note">${escapeHtml(ANOMALY_GRACE_TEXT)}</p>` : '');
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

/* ------------------------------------------------------------------ 酝酿中的局势（Top 3 预警） */

const BREWING_TONE = {
  crisis: 'is-crisis',
  opportunity: 'is-opportunity',
  diplomacy: 'is-diplomacy',
  chain: 'is-chain',
};

/** 酝酿中的局势：后端下发的 Top 3 数值预警卡（进度条 + 诱因 + 建议 + 外交快捷入口）。 */
export function renderBrewingSituations() {
  const box = document.querySelector('#brewing-situations');
  if (!box) return;
  const started = Boolean(store.game.eraId);
  const list = Array.isArray(store.game.brewingSituations) ? store.game.brewingSituations : [];
  if (!started || store.game.gameOver || !list.length) {
    box.hidden = !started || store.game.gameOver;
    box.innerHTML = started && !store.game.gameOver
      ? '<p class="brewing-empty">当前国内外局势平稳，暂无高危事件酝酿</p>'
      : '';
    return;
  }

  const cards = list.slice(0, 3).map((item) => {
    if (!item || typeof item !== 'object') return '';
    const tone = BREWING_TONE[String(item.category || '').toLowerCase()] || 'is-crisis';
    const pct = clamp(num(item.progress_pct, 0), 0, 100);
    const target = String(item.target_code || '').trim();
    const title = item.title || item.event_title || '未知局势';
    const hint = item.trigger_hint ? `<span class="brewing-hint">诱因 ${escapeHtml(String(item.trigger_hint))}</span>` : '';
    const mitigation = item.mitigation_hint ? `<span class="brewing-mitigation">建议 ${escapeHtml(String(item.mitigation_hint))}</span>` : '';
    const goBtn = target
      ? `<button type="button" class="brewing-btn" data-brewing-target="${escapeHtml(target)}"
                 aria-label="前往外交：${escapeHtml(displayName(target))}">前往外交</button>`
      : '';
    return `
      <div class="brewing-card ${tone}">
        <div class="brewing-top">
          <span class="brewing-title">${escapeHtml(String(title))}</span>
          ${goBtn}
        </div>
        <div class="brewing-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100"
             aria-valuenow="${Math.round(pct)}" aria-label="酝酿进度">
          <span class="brewing-progress-fill" style="width:${Math.round(pct)}%"></span>
          <span class="brewing-progress-num">${Math.round(pct)}%</span>
        </div>
        ${hint}
        ${mitigation}
      </div>`;
  }).filter(Boolean).join('');

  if (!cards) {
    box.innerHTML = '<p class="brewing-empty">当前国内外局势平稳，暂无高危事件酝酿</p>';
    return;
  }
  box.hidden = false;
  box.innerHTML = `
    <div class="panel-head"><h2>酝酿局势</h2></div>
    ${cards}`;
}

/* ------------------------------------------------------------------ 邻国 */

/** 外交声誉 → 对外交行动接受度的实时线性修正：0.35 × (声誉 - 50)。 */
export function reputationModifier(reputation) {
  return 0.35 * (clamp(num(reputation, 50), 0, 100) - 50);
}

/** 邻国名单顶部的「外交声誉总览条」（`.rep-banner`，无独立样式表，附默认排版）。 */
function repBannerHtml() {
  const rep = clamp(num(store.game.reputation, 50), 0, 100);
  const delta = reputationModifier(rep);
  const deltaSign = delta >= 0 ? '+' : '';
  const tier = rep >= 70
    ? { label: '威望崇隆', color: 'var(--ok, #6a9a72)' }
    : rep >= 40
      ? { label: '声望平稳', color: 'var(--accent-strong, var(--ink))' }
      : { label: '声誉受损', color: 'var(--danger, #c24a3f)' };
  return `
    <div class="rep-banner" style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 8px;padding:6px 10px;border:1px solid var(--panel-border-strong, var(--panel-border, currentColor));border-radius:var(--radius, 2px);background:var(--panel-inset, transparent);">
      <span style="font-size:var(--fs-micro, 11px);color:var(--ink-dim, currentColor);">外交声誉</span>
      <strong style="font-family:var(--font-num, inherit);font-size:var(--fs-lead, 15px);color:${tier.color};">${Math.round(rep)}</strong>
      <span style="font-size:var(--fs-micro, 11px);font-weight:600;color:${tier.color};border:1px solid currentColor;border-radius:999px;padding:1px 7px;">${tier.label}</span>
      <span class="rep-mod-tag" style="margin-left:auto;font-family:var(--font-num, inherit);font-size:var(--fs-small, 12px);font-weight:700;color:${delta >= 0 ? 'var(--ok, #6a9a72)' : 'var(--danger, #c24a3f)'};">条约修正 ${deltaSign}${delta.toFixed(1)}</span>
    </div>`;
}

function isMajorActor(neighbor, stateFor) {
  const role = String(neighbor?.role || stateFor?.role || '').toLowerCase();
  if (role === 'major' || role === 'great_power' || role === 'player') return true;
  if (neighbor?.is_major || stateFor?.is_major) return true;
  if (activeWarFor(neighbor?.code)) return true;
  const rel = Number(neighbor?.relation ?? stateFor?.relation);
  if (Number.isFinite(rel) && Math.abs(rel) >= 15) return true;
  const status = String(neighbor?.status || stateFor?.status || '').toLowerCase();
  if (/ally|allied|vassal|tributary|war|rival|sanction/.test(status)) return true;
  return false;
}

export function renderNeighbors() {
  const container = document.querySelector('#neighbor-brief');
  if (!container) return;
  const rawList = store.game.neighbors;
  const started = Boolean(store.game.eraId);
  const playerCode = String(store.game.playerCode || '').toUpperCase();
  if (!Array.isArray(rawList) || !rawList.length) {
    container.innerHTML = started
      ? `${repBannerHtml()}<p class="empty-note">暂无邻国情报</p>`
      : '<p class="empty-note">暂无邻国情报</p>';
    return;
  }

  // 过滤掉玩家本国，并按「交战 > 主要国家/关键邻国 > 关系波动 > 其余」排序
  const cleaned = rawList.filter((n) => String(n?.code || '').toUpperCase() !== playerCode);
  const scored = cleaned.map((neighbor) => {
    const code = String(neighbor.code || '');
    const stateFor = mapStateFor(code);
    const war = activeWarFor(code);
    const major = isMajorActor(neighbor, stateFor);
    const rel = Number(neighbor.relation ?? stateFor.relation ?? 0);
    const priority = (war ? 1000 : 0) + (major ? 200 : 0) + Math.min(100, Math.abs(rel));
    return { neighbor, code, stateFor, major, priority };
  }).sort((a, b) => b.priority - a.priority);

  const majorCount = scored.filter((item) => item.major).length;
  const query = neighborQuery.trim().toLowerCase();
  const filtered = scored.filter(({ neighbor, code, stateFor, major }) => {
    if (query) {
      const name = displayName(code, stateFor.display_name, neighbor.display_name, neighbor.name).toLowerCase();
      return name.includes(query) || code.toLowerCase().includes(query);
    }
    if (neighborScope === 'major' && majorCount > 0) return major;
    return true;
  });

  const toolbarHtml = `
    <div class="neighbor-toolbar">
      <div class="mini-tabs" role="group" aria-label="邻国筛选">
        <button type="button" class="mini-tab${neighborScope === 'major' ? ' is-active' : ''}" data-nb-scope="major">主要 (${majorCount || scored.length})</button>
        <button type="button" class="mini-tab${neighborScope === 'all' ? ' is-active' : ''}" data-nb-scope="all">全部 (${scored.length})</button>
      </div>
      <input type="search" class="neighbor-search" id="neighbor-search" value="${escapeHtml(neighborQuery)}" placeholder="搜索国家…" aria-label="搜索邻国">
    </div>`;

  const rowsHtml = filtered.length ? filtered.map(({ neighbor, code, stateFor }) => {
    const relation = neighbor.relation ?? stateFor.relation;
    const riskHolder = hasRiskChannels(neighbor)
      ? neighbor
      : (hasRiskChannels(stateFor) ? stateFor : neighbor);
    const riskInfo = primaryRisk(riskHolder, store.game.eraMeta);
    const risk = riskInfo.value ?? neighbor.war_risk ?? stateFor.war_risk;
    const winRate = neighbor.svm_win_rate ?? stateFor.svm_win_rate;
    const riskValue = riskPercent(risk);
    const riskCls = riskValue >= 65 ? 'risk-high' : riskValue >= 35 ? 'risk-mid' : 'risk-low';
    const riskLabel = riskValue >= 65 ? '高危' : riskValue >= 35 ? '警戒' : '稳定';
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
              aria-label="${escapeHtml(name)}，关系${escapeHtml(band)}，${escapeHtml(riskInfo.term)} ${escapeHtml(riskText(risk))}，点击开展外交">
        <span class="neighbor-flag">${renderFlagSvg(code, { size: 24, name })}</span>
        <span class="neighbor-meta">
          <span class="neighbor-name">${escapeHtml(name)}</span>
          <span class="neighbor-rel">${escapeHtml(band)} · ${escapeHtml(riskInfo.term)} ${escapeHtml(riskText(risk))} · 胜率 ${escapeHtml(riskText(winRate))}</span>
        </span>
        <span class="risk-chip ${chipCls}">${escapeHtml(chipLabel)}</span>
      </button>`;
  }).join('') : '<p class="empty-note">未找到匹配国家</p>';

  container.innerHTML = repBannerHtml() + toolbarHtml + rowsHtml;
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
  const nbBox = document.querySelector('#neighbor-brief');
  nbBox?.addEventListener('click', (event) => {
    const scopeBtn = event.target.closest('[data-nb-scope]');
    if (scopeBtn) {
      neighborScope = scopeBtn.dataset.nbScope === 'all' ? 'all' : 'major';
      renderNeighbors();
      return;
    }
    const row = event.target.closest('[data-country-code]');
    if (row) onSelectCountry?.(row.dataset.countryCode);
  });
  nbBox?.addEventListener('input', (event) => {
    const input = event.target.closest('#neighbor-search');
    if (!input) return;
    neighborQuery = input.value || '';
    const pos = input.selectionStart ?? neighborQuery.length;
    renderNeighbors();
    const nextInput = document.querySelector('#neighbor-search');
    if (nextInput) {
      nextInput.focus({ preventScroll: true });
      try { nextInput.setSelectionRange(pos, pos); } catch { /* noop */ }
    }
  });
  document.querySelector('#event-decision')?.addEventListener('click', () => onReopenEvent?.());
  document.querySelector('#brewing-situations')?.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-brewing-target]');
    if (btn) onSelectCountry?.(btn.dataset.brewingTarget);
  });
  document.querySelector('#intel-log-tabs')?.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-log-filter]');
    if (!btn) return;
    logFilter = btn.dataset.logFilter === 'dispatches' ? 'dispatches' : 'all';
    renderEventLog();
  });

  subscribe(['preview', 'xray', 'budgetUsed', 'budgetLimit'], renderSummary);
  subscribe(['activeEvent', 'selectedEventOptionId', 'selectedEventOption'], renderEventDecision);
  subscribe(['brewingSituations', 'eraId', 'gameOver'], renderBrewingSituations);
  subscribe(['neighbors', 'mapStates', 'activeWars', 'reputation'], renderNeighbors);
  subscribe(['log', 'dispatchHistory'], renderEventLog);
}
