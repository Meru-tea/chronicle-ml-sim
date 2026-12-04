/**
 * hud/diplomacy.js — 外交卡：锚定在目标国疆域旁的非模态浮卡。
 *
 * 关键约束：后端 act_diplomacy 在 action="declare_war" 时立刻 game_over=true 并生成
 * end_report（engine.py:499-527），不可逆且直接结束整局。因此「宣战」必须二次确认：
 * 点击后卡片翻面，展示 RBF SVM 胜率环 + 「此战将立即终局」+ 确认 / 取消。
 */

import {
  escapeHtml,
  num,
  clamp,
  riskText,
  riskPercent,
  riskTone,
  relationPercent,
  relationBand,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { actionLabel } from '../i18n.js';
import { openOverlay, closeOverlay, placeAnchored } from '../overlay.js';
import { store, mapStateFor, neighborByCode, diplomacyActions, isPlayer } from '../state.js';
import { toast } from '../toast.js';

const OVERLAY_ID = 'diplomacy';

function actionMetaText(action) {
  const parts = [];
  if (action.cost > 0) parts.push(`-${action.cost} 点`);
  if (action.relationDelta) {
    parts.push(`关系 ${action.relationDelta > 0 ? '+' : ''}${action.relationDelta}`);
  }
  if (action.warRiskDelta) {
    parts.push(`风险 ${action.warRiskDelta > 0 ? '+' : ''}${(action.warRiskDelta * 100).toFixed(0)}%`);
  }
  return parts.join(' · ') || '无消耗';
}

function winRateRingSvg(attackerRate, defenderRate) {
  const r = 38;
  const c = 2 * Math.PI * r;
  const attacker = clamp(num(attackerRate, 0), 0, 1);
  const attackerLen = c * attacker;
  const defenderLen = c - attackerLen;
  return `
    <svg class="war-ring" viewBox="0 0 96 96" role="img"
         aria-label="攻方胜率 ${(attacker * 100).toFixed(1)}%，守方 ${((1 - attacker) * 100).toFixed(1)}%">
      <circle cx="48" cy="48" r="${r}" fill="none" stroke="var(--danger)" stroke-width="8"
              stroke-dasharray="${defenderLen.toFixed(2)} ${c.toFixed(2)}"
              transform="rotate(-90 48 48)" opacity=".85"/>
      <circle cx="48" cy="48" r="${r}" fill="none" stroke="var(--accent-strong)" stroke-width="8"
              stroke-dasharray="${attackerLen.toFixed(2)} ${c.toFixed(2)}"
              transform="rotate(-90 48 48)"/>
      <text x="48" y="50" text-anchor="middle" class="war-ring-text">${(attacker * 100).toFixed(1)}%</text>
      <text x="48" y="63" text-anchor="middle" class="war-ring-label">攻方胜率</text>
    </svg>`;
}

function frontHtml(code, result) {
  const mapState = mapStateFor(code);
  const neighbor = neighborByCode(code) || {};
  const name = mapState.display_name || neighbor.display_name || neighbor.name || code;
  const relation = num(neighbor.relation ?? mapState.relation, 0);
  const warRisk = neighbor.war_risk ?? mapState.war_risk;
  const winRate = neighbor.svm_win_rate ?? mapState.svm_win_rate;
  const band = relationBand(relation);
  const actions = diplomacyActions();
  const points = num(store.game.diplomacyPoints, 0);

  const actionsHtml = actions.map((action) => {
    const insufficient = points < action.cost;
    return `
      <button type="button" class="diplo-action${action.isWar ? ' is-war' : ''}"
              data-action-id="${escapeHtml(action.id)}" ${insufficient ? 'disabled' : ''}>
        <span class="a-name">${escapeHtml(actionLabel(action.id, action.label))}</span>
        <span class="a-meta">${escapeHtml(actionMetaText(action))}</span>
      </button>`;
  }).join('');

  return `
    <div class="diplo-front">
      <div class="card-head diplo-head">
        <div class="card-heading">
          <span class="card-eyebrow">外交互动</span>
          <h2 class="card-title">${renderFlagSvg(code, { size: 26, name })}${escapeHtml(name)}</h2>
          <p class="card-sub">关系 / Logistic 开战概率 / RBF SVM 预估胜率</p>
        </div>
        <button type="button" class="card-close" data-overlay-close aria-label="关闭外交卡">×</button>
      </div>
      <div class="card-body">
        <div class="diplo-stats">
          <div class="diplo-stat">
            <span class="k">关系值</span>
            <span class="v" style="color:${relation < 0 ? 'var(--danger)' : 'var(--accent-strong)'}">${relation > 0 ? '+' : ''}${Math.round(relation)}</span>
            <div class="relation-bar${relation < 0 ? ' negative' : ''}"><i style="width:${relationPercent(relation)}%"></i></div>
          </div>
          <div class="diplo-stat">
            <span class="k">开战概率</span>
            <span class="v ${riskTone(warRisk)}">${escapeHtml(riskText(warRisk))}</span>
          </div>
          <div class="diplo-stat">
            <span class="k">预估胜率</span>
            <span class="v is-good">${escapeHtml(riskText(winRate))}</span>
          </div>
        </div>
        <p class="diplo-status-line">当前关系：<b>${escapeHtml(band)}</b> · 状态：<b>${escapeHtml(mapState.status || neighbor.status || '中立')}</b></p>
        ${result ? resultHtml(result) : ''}
        <div class="diplo-actions">${actionsHtml}</div>
      </div>
      <div class="card-foot">
        <span class="foot-hint">可用外交点数 <b>${points}</b></span>
      </div>
    </div>`;
}

function resultHtml(data) {
  const success = data.success !== false;
  const warResult = data.war_result;
  let warLine = '';
  if (warResult) {
    warLine = `<br/>战争决算：${escapeHtml(warResult.winner || '')} 获胜（攻方胜率 `
      + `${escapeHtml(riskText(warResult.attacker_win_rate))}，${escapeHtml(warResult.method || 'RBF SVM')}）`;
  }
  return `
    <div class="diplo-result${success ? '' : ' is-war'}">
      <span class="res-title">${success ? '行动成功' : '行动失败'}</span>
      ${escapeHtml(data.message || '外交指令已执行。')}
      ${data.updated_relation !== undefined ? `<br/>关系值更新：${Math.round(num(data.updated_relation, 0))}` : ''}
      ${data.updated_war_risk !== undefined ? ` · 开战风险：${escapeHtml(riskText(data.updated_war_risk))}` : ''}
      ${warLine}
    </div>`;
}

function confirmHtml(code) {
  const mapState = mapStateFor(code);
  const neighbor = neighborByCode(code) || {};
  const name = mapState.display_name || neighbor.display_name || neighbor.name || code;
  const attackerRate = num(neighbor.svm_win_rate ?? mapState.svm_win_rate, 0.5);
  const playerCinc = num(store.game.eraMeta?.player_cinc, NaN);
  const targetCinc = num(neighbor.cinc ?? mapState.cinc, NaN);
  const outcome = attackerRate >= 0.5
    ? `RBF SVM 预估我方胜率 ${(attackerRate * 100).toFixed(1)}%，高于对手。`
    : `RBF SVM 预估我方胜率仅 ${(attackerRate * 100).toFixed(1)}%，低于对手。`;

  return `
    <div class="diplo-confirm">
      <div class="war-ring-row">
        ${winRateRingSvg(attackerRate, 1 - attackerRate)}
        <div class="war-verdict">
          <div class="wv-title">向${escapeHtml(name)}宣战？</div>
          <p class="wv-line">${escapeHtml(outcome)}</p>
          <p class="wv-line">攻方胜率 <b>${(attackerRate * 100).toFixed(1)}%</b> · 守方 <b>${((1 - attackerRate) * 100).toFixed(1)}%</b></p>
          ${Number.isFinite(playerCinc) && Number.isFinite(targetCinc)
            ? `<p class="wv-line">国力份额 我方 <b>${playerCinc.toFixed(3)}</b> · 对方 <b>${targetCinc.toFixed(3)}</b></p>`
            : ''}
        </div>
      </div>
      <div class="war-warning">
        宣战由 RBF SVM 立即决算，<b>此战将立即终局，不可撤销</b>。战败即判定失败并生成终局复盘。
      </div>
      <div class="war-actions">
        <button type="button" class="btn" data-war-cancel>取消</button>
        <button type="button" class="btn btn-danger" data-war-confirm>确认宣战</button>
      </div>
    </div>`;
}

function anchorToCountry(card, code) {
  const map = window.__eraMap;
  if (!map || !card) return;
  const point = map.screenPointFor(code);
  if (!point) return;
  const host = document.getElementById('app').getBoundingClientRect();
  const width = card.offsetWidth;
  const height = card.offsetHeight;
  // 卡片中心对准目标国 centroid，再夹进视口（placeAnchored 负责夹取）。
  placeAnchored(card, {
    x: point.x - host.left - width / 2,
    y: point.y - host.top - height / 2,
    width,
    height,
  });
}

/** 地图移动 / 视口变化后重新锚定当前外交卡。 */
export function reanchor() {
  const card = document.querySelector('.diplo-card');
  const code = card?.dataset.country;
  if (card && code) anchorToCountry(card, code);
}

export function openDiplomacyCard(code, result = null) {
  if (!store.game.eraId) return;
  if (store.game.nextLocked) {
    toast('回合结算中，暂无法开展外交。', 'warn');
    return;
  }
  if (isPlayer(code)) return;

  const card = openOverlay({
    id: OVERLAY_ID,
    className: 'diplo-card',
    scrim: false,
    html: frontHtml(code, result),
    onMount: (element) => {
      element.dataset.country = code;
      anchorToCountry(element, code);
      element.addEventListener('click', (event) => {
        const action = event.target.closest('[data-action-id]');
        if (action) {
          if (action.dataset.actionId === 'declare_war') flipToConfirm(element, code);
          else void performDiplomacy(code, action.dataset.actionId, element);
        }
      });
    },
  });
  return card;
}

function flipToConfirm(card, code) {
  card.classList.add('is-flipped');
  card.innerHTML = confirmHtml(code);
  anchorToCountry(card, code);
  card.querySelector('[data-war-cancel]')?.addEventListener('click', () => {
    card.classList.remove('is-flipped');
    card.innerHTML = frontHtml(code, null);
    anchorToCountry(card, code);
    rebindFront(card, code);
  });
  card.querySelector('[data-war-confirm]')?.addEventListener('click', () => {
    void performDiplomacy(code, 'declare_war', card);
  });
  card.querySelector('[data-war-cancel]')?.focus({ preventScroll: true });
}

function rebindFront(card, code) {
  card.querySelector('[data-overlay-close]')?.addEventListener('click', () => closeOverlay(OVERLAY_ID));
  for (const button of card.querySelectorAll('[data-action-id]')) {
    button.addEventListener('click', () => {
      if (button.dataset.actionId === 'declare_war') flipToConfirm(card, code);
      else void performDiplomacy(code, button.dataset.actionId, card);
    });
  }
}

export async function performDiplomacy(code, actionId, card) {
  if (store.ui.diplomacyBusy) return;
  store.setUi({ diplomacyBusy: true });
  for (const button of card.querySelectorAll('[data-action-id], [data-war-confirm], [data-war-cancel]')) {
    button.disabled = true;
  }

  const { api } = await import('../api.js');
  try {
    const data = await api.diplomacyAct(code, actionId);

    const patch = {
      diplomacyPoints: data.remaining_points ?? store.game.diplomacyPoints,
    };
    if (data.map_states && typeof data.map_states === 'object') patch.mapStates = data.map_states;
    if (data.state_metrics) patch.stateMetrics = data.state_metrics;
    if (data.victory_status) patch.victoryStatus = data.victory_status;
    if (data.is_game_over) {
      patch.gameOver = true;
      patch.endReport = data.end_report || null;
    }
    // 邻国关系 / 风险就地更新（map_states 未覆盖时兜底）。
    const neighbor = neighborByCode(code);
    if (neighbor) {
      const next = { ...neighbor };
      if (data.updated_relation !== undefined) next.relation = data.updated_relation;
      if (data.updated_war_risk !== undefined) next.war_risk = data.updated_war_risk;
      if (data.svm_win_rate !== undefined) next.svm_win_rate = data.svm_win_rate;
      patch.neighbors = store.game.neighbors.map((item) => (item.code === code ? next : item));
    }
    store.setGame(patch);
    store.pushLog({ text: data.message || '外交行动完成。', kind: 'diplomacy' });

    window.__eraMap?.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors);

    if (store.game.gameOver) {
      closeOverlay(OVERLAY_ID);
      toast(data.message || '战争已决算。', 'warn');
      const { openEndReport } = await import('./endreport.js');
      openEndReport();
      return;
    }

    toast(data.message || '外交行动完成。', data.success === false ? 'warn' : 'ok');
    // 成功后重绘卡片，展示最新关系 / 风险与结果条。
    card.classList.remove('is-flipped');
    card.innerHTML = frontHtml(code, data);
    anchorToCountry(card, code);
    rebindFront(card, code);
  } catch {
    for (const button of card.querySelectorAll('[data-action-id], [data-war-confirm], [data-war-cancel]')) {
      button.disabled = false;
    }
  } finally {
    store.setUi({ diplomacyBusy: false });
  }
}

export function closeDiplomacyCard() {
  closeOverlay(OVERLAY_ID);
}

export function isDiplomacyOpen() {
  return document.querySelector('.diplo-card') !== null;
}
