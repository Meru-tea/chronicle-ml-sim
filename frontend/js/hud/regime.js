/**
 * hud/regime.js — 左侧 EU4 侧栏第 4 子菜单「政体中枢」+ 顶栏紧凑政体徽章。
 *
 * 呈现当前时代独有的政体机制、专属计量条（0–100，红线 < 25 危机）、
 * 实时 sklearn 模型诊断、生效中政体增益、以及 3 项每 3 回合冷却的强力政体大决议。
 */

import { escapeHtml, clamp } from '../format.js';
import { store, subscribe } from '../state.js';
import { performRegimeAction } from '../game.js';

const $ = (selector) => document.querySelector(selector);

function meterTone(regime) {
  if (!regime) return 'ok';
  const val = Number(regime.meter_value ?? 50);
  if (regime.in_crisis || val < Number(regime.crisis_threshold ?? 25)) return 'danger';
  if (val >= 75) return 'accent';
  if (val < 40) return 'warn';
  return 'ok';
}

function renderRegimePill() {
  const pill = $('#regime-pill');
  const dot = $('#regime-tab-dot');
  const { eraId, regimeState } = store.game;
  if (!pill) return;

  if (!eraId || !regimeState || !store.ui.dockCollapsed) {
    pill.hidden = true;
    if (dot) {
      if (!eraId || !regimeState) {
        dot.hidden = true;
      } else {
        const inCrisis = Boolean(regimeState.in_crisis);
        const ready = Math.max(0, Number(regimeState.cooldown_remaining ?? 0)) === 0;
        dot.hidden = !(inCrisis || ready);
        dot.classList.toggle('is-crisis', inCrisis);
        dot.classList.toggle('is-ready', !inCrisis && ready);
      }
    }
    return;
  }

  const meter = Math.round(Number(regimeState.meter_value ?? 50));
  const cd = Math.max(0, Number(regimeState.cooldown_remaining ?? 0));
  const inCrisis = Boolean(regimeState.in_crisis);
  const ready = cd === 0;

  pill.hidden = false;
  pill.classList.toggle('is-crisis', inCrisis);
  pill.classList.toggle('is-ready', !inCrisis && ready);
  pill.innerHTML = `
    <span class="rp-dot" aria-hidden="true"></span>
    <span class="rp-name">${escapeHtml(regimeState.regime_name || '政体中枢')}</span>
    <strong class="rp-val">${meter}</strong>
    <span class="rp-cd">${inCrisis ? '危机中' : (ready ? '决议就绪' : `冷却 ${cd}`)}</span>`;

  if (dot) {
    dot.hidden = !(inCrisis || ready);
    dot.classList.toggle('is-crisis', inCrisis);
    dot.classList.toggle('is-ready', !inCrisis && ready);
  }
}

export function renderRegimePanel() {
  renderRegimePill();
  const root = $('#regime-panel-root');
  if (!root) return;

  const { eraId, regimeState, regimeBusy, gameOver } = store.game;
  if (!eraId || !regimeState) {
    root.innerHTML = '<p class="empty-note">等待时代剧本载入后开启政体中枢…</p>';
    return;
  }

  const meter = clamp(Number(regimeState.meter_value ?? 50), 0, 100);
  const threshold = clamp(Number(regimeState.crisis_threshold ?? 25), 0, 100);
  const tone = meterTone(regimeState);
  const cd = Math.max(0, Number(regimeState.cooldown_remaining ?? 0));
  const cdTotal = Math.max(1, Number(regimeState.cooldown_total ?? 3));
  const drivers = Array.isArray(regimeState.ml_drivers) ? regimeState.ml_drivers : [];
  const readings = Array.isArray(regimeState.ml_readings) ? regimeState.ml_readings : [];
  const buffs = Array.isArray(regimeState.active_buffs) ? regimeState.active_buffs : [];
  const actions = Array.isArray(regimeState.actions) ? regimeState.actions : [];

  const driverPills = drivers.map((d) => `<span class="rg-driver-pill">${escapeHtml(d)}</span>`).join('');
  const readingsHtml = readings.map((r) => `
    <div class="rg-reading is-${escapeHtml(r.tone || 'ok')}">
      <span class="rgr-k">${escapeHtml(r.label)}</span>
      <strong class="rgr-v">${escapeHtml(r.value)}</strong>
    </div>`).join('');

  const buffsHtml = buffs.length
    ? `<div class="rg-buffs">${buffs.map((b) => `
        <span class="rg-buff is-${escapeHtml(b.tone || 'ok')}">
          ${escapeHtml(b.label)} · 剩 ${Number(b.turns_left)} 回合
        </span>`).join('')}</div>`
    : '';

  const actionsHtml = actions.map((act) => {
    const disabled = Boolean(gameOver || regimeBusy || !act.available);
    const btnText = gameOver
      ? '对局已终结'
      : (cd > 0 ? `冷却中 · 剩 ${cd} 回合` : '颁布决议');
    return `
      <article class="rg-action-card${disabled ? ' is-locked' : ''}">
        <div class="rga-head">
          <strong class="rga-title">${escapeHtml(act.title)}</strong>
          <span class="rga-tag">${escapeHtml(act.ml_tag || '')}</span>
        </div>
        <div class="rga-benefit"><b>收益：</b>${escapeHtml(act.benefit)}</div>
        <div class="rga-cost"><b>代价：</b>${escapeHtml(act.cost)}</div>
        <button type="button" class="btn btn-primary rga-btn"
                data-regime-act="${escapeHtml(act.id)}" ${disabled ? 'disabled' : ''}>
          ${escapeHtml(btnText)}
        </button>
      </article>`;
  }).join('');

  root.innerHTML = `
    <section class="rg-card rg-hero">
      <div class="rg-head">
        <div>
          <span class="rg-inst">${escapeHtml(regimeState.institution_name || '政体中枢')}</span>
          <h2 class="rg-name">${escapeHtml(regimeState.regime_name || '')}</h2>
        </div>
        <span class="rg-status-badge is-${tone}">
          ${regimeState.in_crisis ? '危机 · 效能 82%' : (meter >= 75 ? '鼎盛 · 正效 +8%' : '稳健')}
        </span>
      </div>
      <div class="rg-drivers">${driverPills}</div>
      <div class="rg-meter-block">
        <div class="rg-meter-top">
          <span>${escapeHtml(regimeState.meter_label || '政体合法性')}</span>
          <strong class="rg-meter-val is-${tone}">${meter.toFixed(1)} / 100</strong>
        </div>
        <div class="rg-meter-track" role="progressbar" aria-valuenow="${Math.round(meter)}" aria-valuemin="0" aria-valuemax="100">
          <span class="rg-meter-fill is-${tone}" style="width:${meter.toFixed(1)}%"></span>
          <i class="rg-meter-crisis" style="left:${threshold}%" title="危机红线 ${threshold}"></i>
          <i class="rg-meter-golden" style="left:75%" title="鼎盛红利线 75"></i>
        </div>
        <div class="rg-meter-scale">
          <span>红线 &lt; ${threshold}（触发危机）</span>
          <span>鼎盛 ≥ 75（正效 +8%）</span>
        </div>
      </div>
      <p class="rg-rule">${escapeHtml(regimeState.rule_summary || '')}</p>
      ${buffsHtml}
    </section>

    <section class="rg-card rg-ml-box">
      <div class="panel-head">
        <h2>ML 政体诊断</h2>
        <span class="rg-cd-pill${cd === 0 ? ' is-ready' : ''}">
          ${cd === 0 ? '决议就绪' : `冷却 ${cd}/${cdTotal} 回合`}
        </span>
      </div>
      ${readingsHtml ? `<div class="rg-readings">${readingsHtml}</div>` : ''}
      <p class="rg-diag">${escapeHtml(regimeState.ml_diagnosis || '')}</p>
    </section>

    <section class="rg-actions-wrap">
      <div class="panel-head">
        <h2>国本决议 · ${cdTotal} 回合冷却</h2>
      </div>
      <div class="rg-actions">${actionsHtml}</div>
      ${regimeState.last_decree_note ? `<div class="rg-last-note">${escapeHtml(regimeState.last_decree_note)}</div>` : ''}
    </section>`;
}

export function bindRegime() {
  const root = $('#regime-panel-root');
  if (root) {
    root.addEventListener('click', (event) => {
      const btn = event.target instanceof Element ? event.target.closest('[data-regime-act]') : null;
      if (!btn || btn.disabled) return;
      const actionId = btn.dataset.regimeAct || '';
      if (actionId) void performRegimeAction(actionId);
    });
  }

  const pill = $('#regime-pill');
  if (pill) {
    pill.addEventListener('click', async () => {
      const { openDockTab } = await import('./shell.js');
      openDockTab('regime');
    });
  }

  subscribe(['eraId', 'regimeState', 'regimeBusy', 'gameOver', 'ui.dockCollapsed'], renderRegimePanel);
  renderRegimePanel();
}
