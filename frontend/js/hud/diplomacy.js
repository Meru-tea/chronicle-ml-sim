/**
 * hud/diplomacy.js — 外交卡（EU4 风格门控 + ML 接受度拆解 + 多回合战局指挥）。
 *
 * - 支持 improve_relations（「遣使修好」）与后端 diplomacy_availability[code]；
 * - 未达关系门槛的动作禁用并展示锁定徽标（如「需关系 ≥ +35」）；
 * - 可尝试的条约动作（同盟 / 商约 / 互不侵犯）展示 EU4 接受度徽标（✓ 同意 +16 / ✗ 拒绝 -12），
 *   悬停或聚焦时弹出 ML 接受度拆解悬浮卡（双边关系 / Logistic / RBF SVM / KMeans）；
 * - 宣战翻面确认明确提示进入多回合动态战局；
 * - 交战中直接展示战分进度与 4 项战时指令（全面总攻 / 纵深防御 / 破交封锁 / 停战和谈）。
 */

import {
  escapeHtml,
  num,
  clamp,
  riskText,
  riskTone,
  relationPercent,
  relationBand,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { actionLabel } from '../i18n.js';
import { openOverlay, closeOverlay, placeAnchored } from '../overlay.js';
import {
  store,
  mapStateFor,
  neighborByCode,
  diplomacyActions,
  availabilityFor,
  activeWarFor,
  WARTIME_ACTIONS,
  isPlayer,
} from '../state.js';
import { normalizeNeighbors } from '../game.js';
import { renderLegend } from './shell.js';
import { toast } from '../toast.js';

const OVERLAY_ID = 'diplomacy';
const TREATY_ACTIONS = new Set(['alliance', 'trade_pact', 'non_aggression_pact']);

const EXTRA_ACTION_LABELS = {
  improve_relations: '遣使修好',
  alliance: '缔结同盟',
  trade_pact: '签订商约',
  non_aggression_pact: '互不侵犯与调停',
  deterrence: '军事威慑',
  declare_war: '宣战',
  war_offensive: '全面总攻',
  war_defensive: '纵深防御',
  war_blockade: '破交封锁',
  sue_peace: '停战和谈',
};

const SOURCE_LABELS = {
  relation: '双边关系',
  logistic: 'Logistic',
  'rbf svm': 'RBF SVM',
  svm: 'RBF SVM',
  kmeans: 'KMeans',
  war: '战局态势',
};

export function stanceLabel(stance) {
  switch (String(stance || '').toLowerCase()) {
    case 'offensive': return '全面总攻';
    case 'defensive': return '纵深防御';
    case 'blockade': return '破交封锁';
    default: return '均衡布阵';
  }
}

export function diploStatusLabel(raw) {
  const text = String(raw || '').trim();
  if (!text) return '中立';
  const lower = text.toLowerCase();
  if (lower === 'at_war' || lower === 'war') return '交战中';
  if (lower === 'allied' || lower === 'alliance') return '同盟';
  if (lower === 'trade' || lower === 'trade_pact') return '商约';
  if (lower === 'truce' || lower === 'non_aggression' || lower === 'non_aggression_pact') return '互不侵犯 / 停战';
  if (lower === 'deterred' || lower === 'deterrence') return '受威慑';
  if (lower === 'embargo' || lower === 'embargoed') return '贸易禁运';
  if (lower === 'hostile') return '敌对';
  if (lower === 'peace') return '和平';
  if (lower === 'neutral' || lower === 'active') return '中立';
  return text;
}

function resolveActionLabel(id, fallback = '') {
  return fallback || EXTRA_ACTION_LABELS[id] || actionLabel(id, fallback);
}

function sourceTag(source) {
  const key = String(source || '').trim().toLowerCase();
  return SOURCE_LABELS[key] || String(source || '模型');
}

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

function winRateRingSvg(attackerRate) {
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
      <text x="48" y="63" text-anchor="middle" class="war-ring-label">回合胜率</text>
    </svg>`;
}

/* ---------------------------------------------------------- ML 接受度拆解悬浮卡 */

let breakdownTipEl = null;

function ensureBreakdownTip() {
  if (breakdownTipEl && document.body.contains(breakdownTipEl)) return breakdownTipEl;
  const host = document.getElementById('app') || document.body;
  let el = document.getElementById('diplo-breakdown-tip');
  if (!el) {
    el = document.createElement('div');
    el.id = 'diplo-breakdown-tip';
    el.className = 'diplo-breakdown-tip';
    el.setAttribute('role', 'tooltip');
    el.hidden = true;
    host.appendChild(el);
  }
  breakdownTipEl = el;
  return el;
}

export function hideBreakdownTip() {
  if (!breakdownTipEl) return;
  breakdownTipEl.hidden = true;
  breakdownTipEl.innerHTML = '';
}

function showBreakdownTip(anchor, code, actionId, label) {
  const avail = availabilityFor(code)?.[actionId];
  if (!avail) {
    hideBreakdownTip();
    return;
  }
  const breakdown = Array.isArray(avail.breakdown) ? avail.breakdown : [];
  const hasScore = avail.acceptance_score !== undefined && avail.acceptance_score !== null
    && Number.isFinite(Number(avail.acceptance_score));
  const gated = avail.allowed === false;
  if (!breakdown.length && !hasScore && !gated) {
    hideBreakdownTip();
    return;
  }

  const tip = ensureBreakdownTip();
  const score = hasScore ? Math.round(Number(avail.acceptance_score)) : null;
  const willAccept = avail.will_accept !== undefined ? Boolean(avail.will_accept) : (score !== null && score >= 0);

  const rowsHtml = breakdown.map((item) => {
    const delta = Math.round(num(item?.delta, 0));
    const cls = delta > 0 ? 'is-pos' : delta < 0 ? 'is-neg' : 'is-zero';
    const src = item?.source ? `<span class="db-src">${escapeHtml(sourceTag(item.source))}</span>` : '';
    return `
      <div class="db-row">
        <span class="db-label">${escapeHtml(item?.label || '因素')}${src}</span>
        <b class="db-delta ${cls}">${delta > 0 ? '+' : ''}${delta}</b>
      </div>`;
  }).join('');

  const gateHtml = gated
    ? `<div class="db-gate">🔒 关系门控未满足：${escapeHtml(avail.gate_reason || '外交条件未达')}</div>`
    : '';

  const totalHtml = score !== null
    ? `
      <div class="db-total">
        <span>综合接受度</span>
        <b class="${willAccept ? 'is-pos' : 'is-neg'}">${willAccept ? '✓ 同意' : '✗ 拒绝'} ${score >= 0 ? '+' : ''}${score}</b>
      </div>
      <div class="db-foot">总分 ≥ 0 对方接受；由双边关系、Logistic、RBF SVM 与 KMeans 共同决定</div>`
    : '';

  tip.innerHTML = `
    <div class="db-head">
      <span class="db-eyebrow">EU4 · ML 接受度拆解</span>
      <strong class="db-title">${escapeHtml(label)}</strong>
    </div>
    ${gateHtml}
    ${rowsHtml ? `<div class="db-rows">${rowsHtml}</div>` : ''}
    ${totalHtml}`;

  tip.hidden = false;
  const host = (document.getElementById('app') || document.body).getBoundingClientRect();
  const rect = anchor.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;

  let left = rect.right - host.left + 10;
  if (left + width > host.width - 8) {
    left = rect.left - host.left - width - 10;
  }
  left = clamp(left, 8, Math.max(8, host.width - width - 8));
  const top = clamp(rect.top - host.top - 6, 8, Math.max(8, host.height - height - 8));

  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

/* ---------------------------------------------------------------- 渲染 */

function peacetimeActionsHtml(code, points) {
  const actions = diplomacyActions();
  const availability = availabilityFor(code);

  return actions.map((action) => {
    const label = resolveActionLabel(action.id, action.label);
    const avail = availability?.[action.id] || null;
    const gated = Boolean(avail && avail.allowed === false);
    const insufficient = points < action.cost;
    const disabled = gated || insufficient;

    let badgeHtml = '';
    if (gated) {
      badgeHtml = `<span class="diplo-gate-badge">🔒 ${escapeHtml(avail.gate_reason || '条件未达')}</span>`;
    } else if (
      TREATY_ACTIONS.has(action.id)
      && avail
      && avail.acceptance_score !== undefined
      && avail.acceptance_score !== null
      && Number.isFinite(Number(avail.acceptance_score))
    ) {
      const score = Math.round(Number(avail.acceptance_score));
      const willAccept = avail.will_accept !== undefined ? Boolean(avail.will_accept) : score >= 0;
      badgeHtml = `<span class="diplo-acc-badge ${willAccept ? 'is-yes' : 'is-no'}">${willAccept ? '✓ 同意' : '✗ 拒绝'} ${score >= 0 ? '+' : ''}${score}</span>`;
    } else if (action.id === 'improve_relations') {
      badgeHtml = '<span class="diplo-acc-badge is-improve">修好</span>';
    }

    const hasTip = Boolean(
      avail && (gated || (Array.isArray(avail.breakdown) && avail.breakdown.length)
        || (TREATY_ACTIONS.has(action.id) && Number.isFinite(Number(avail.acceptance_score)))),
    );

    return `
      <div class="diplo-action-wrap" ${hasTip ? `data-tip-action="${escapeHtml(action.id)}" data-tip-label="${escapeHtml(label)}"` : ''}>
        <button type="button"
                class="diplo-action${action.isWar ? ' is-war' : ''}${gated ? ' is-gated' : ''}${action.id === 'improve_relations' ? ' is-improve' : ''}"
                data-action-id="${escapeHtml(action.id)}"
                ${disabled ? 'disabled' : ''}>
          <span class="a-main">
            <span class="a-name">${escapeHtml(label)}</span>
            ${badgeHtml}
          </span>
          <span class="a-meta">${escapeHtml(actionMetaText(action))}</span>
        </button>
      </div>`;
  }).join('');
}

function peaceBadgeText(war) {
  const ws = num(war?.warscore, 0);
  const turns = num(war?.turns_at_war, 0);
  if (ws >= 55) return { text: '胜战割地', cls: 'is-yes' };
  if (ws <= -45) return { text: '割地求和', cls: 'is-warn' };
  if (turns >= 2 || ws >= 15) return { text: '可议白和', cls: 'is-improve' };
  return { text: '战分不足', cls: 'is-no' };
}

function wartimeSectionHtml(code, war, points) {
  const ws = clamp(num(war?.warscore, 0), -100, 100);
  const exhaustion = clamp(num(war?.war_exhaustion, 0), 0, 100);
  const turns = num(war?.turns_at_war, 0);
  const currentStance = String(war?.stance || 'balanced').toLowerCase();
  const availability = availabilityFor(code);

  const fillStyle = ws >= 0
    ? `left:50%;width:${(ws / 2).toFixed(1)}%`
    : `right:50%;width:${(Math.abs(ws) / 2).toFixed(1)}%`;

  const actionsHtml = WARTIME_ACTIONS.map((action) => {
    const avail = availability?.[action.id] || null;
    const gated = Boolean(avail && avail.allowed === false);
    const insufficient = points < action.cost;
    const isActiveStance = Boolean(action.stance && action.stance === currentStance);
    let badgeHtml = '';
    if (isActiveStance) {
      badgeHtml = '<span class="diplo-acc-badge is-improve">当前态势</span>';
    } else if (action.id === 'sue_peace') {
      const peace = peaceBadgeText(war);
      badgeHtml = `<span class="diplo-acc-badge ${peace.cls}">${escapeHtml(peace.text)}</span>`;
    } else if (gated) {
      badgeHtml = `<span class="diplo-gate-badge">🔒 ${escapeHtml(avail.gate_reason || '不可用')}</span>`;
    }

    return `
      <div class="diplo-action-wrap">
        <button type="button"
                class="diplo-action is-wartime-act${isActiveStance ? ' is-active-stance' : ''}${action.id === 'sue_peace' ? ' is-peace' : ''}"
                data-action-id="${escapeHtml(action.id)}"
                title="${escapeHtml(action.hint)}"
                ${(gated || insufficient) ? 'disabled' : ''}>
          <span class="a-main">
            <span class="a-name">${escapeHtml(action.label)}</span>
            ${badgeHtml}
          </span>
          <span class="a-meta">-${action.cost} 点</span>
          <span class="a-desc">${escapeHtml(action.hint)}</span>
        </button>
      </div>`;
  }).join('');

  return `
    <div class="diplo-war-panel">
      <div class="dwp-head">
        <span class="dwp-tag">⚔ 交战第 ${Math.max(1, Math.round(turns))} 回合</span>
        <span class="dwp-stance">态势：<b>${escapeHtml(stanceLabel(currentStance))}</b></span>
        <span class="dwp-exh">厌战 <b>${Math.round(exhaustion)}%</b></span>
      </div>
      <div class="dwp-score-row">
        <span class="dwp-label">战争分数</span>
        <strong class="dwp-val ${ws >= 0 ? 'is-good' : 'is-bad'}">${ws >= 0 ? '+' : ''}${Math.round(ws)}%</strong>
      </div>
      <div class="warscore-bar" aria-label="战争分数 ${Math.round(ws)}%">
        <span class="ws-fill ${ws >= 0 ? 'is-pos' : 'is-neg'}" style="${fillStyle}"></span>
        <i class="ws-zero" title="0% 均势线"></i>
        <i class="ws-win" style="left:77.5%" title="+55% 胜战割地线"></i>
      </div>
    </div>
    <div class="diplo-actions">${actionsHtml}</div>`;
}

function frontHtml(code, result) {
  const mapState = mapStateFor(code);
  const neighbor = neighborByCode(code) || {};
  const name = mapState.display_name || neighbor.display_name || neighbor.name || code;
  const relation = num(neighbor.relation ?? mapState.relation, 0);
  const warRisk = neighbor.war_risk ?? mapState.war_risk;
  const winRate = neighbor.svm_win_rate ?? mapState.svm_win_rate;
  const band = relationBand(relation);
  const points = num(store.game.diplomacyPoints, 0);
  const war = activeWarFor(code);
  const rawStatus = neighbor.status || mapState.status || 'neutral';
  const isAtWar = Boolean(war) || /at_war|\bwar\b|交战/.test(String(rawStatus).toLowerCase());

  const actionsBlock = isAtWar
    ? wartimeSectionHtml(code, war || { enemy_code: code, warscore: 0, turns_at_war: 1, war_exhaustion: 0, stance: 'balanced' }, points)
    : `<div class="diplo-actions">${peacetimeActionsHtml(code, points)}</div>`;

  return `
    <div class="diplo-front">
      <div class="card-head diplo-head">
        <div class="card-heading">
          <span class="card-eyebrow">${isAtWar ? '战时交涉与前线指挥' : '外交互动 · EU4 接受度评估'}</span>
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
            <span class="k">回合胜率</span>
            <span class="v is-good">${escapeHtml(riskText(winRate))}</span>
          </div>
        </div>
        <p class="diplo-status-line">当前关系：<b>${escapeHtml(band)}</b> · 状态：<b class="${isAtWar ? 'is-bad' : ''}">${escapeHtml(diploStatusLabel(rawStatus))}</b></p>
        ${result ? resultHtml(result) : ''}
        ${actionsBlock}
      </div>
      <div class="card-foot">
        <span class="foot-hint">可用外交点数 <b>${points}</b>${!isAtWar ? ' · 悬停条约查看 ML 拆解' : ''}</span>
      </div>
    </div>`;
}

function resultHtml(data) {
  const success = data.success !== false;
  const warResult = data.war_result;
  let warLine = '';
  if (warResult) {
    warLine = `<br/>战局决算：${escapeHtml(warResult.winner || '')} 占优（攻方胜率 `
      + `${escapeHtml(riskText(warResult.attacker_win_rate))}，${escapeHtml(warResult.method || 'RBF SVM')}）`;
  }
  return `
    <div class="diplo-result${success ? '' : ' is-war'}">
      <span class="res-title">${success ? '行动生效' : '对方拒绝 / 未通过'}</span>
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
    ? `RBF SVM 预估我方每回合胜率 ${(attackerRate * 100).toFixed(1)}%，占据战场优势。`
    : `RBF SVM 预估我方每回合胜率仅 ${(attackerRate * 100).toFixed(1)}%，敌强我弱。`;

  return `
    <div class="diplo-confirm">
      <div class="war-ring-row">
        ${winRateRingSvg(attackerRate)}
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
        <b>将进入多回合动态战局（由 RBF SVM 逐回合决算战争分数与占领区，可和谈割地）</b>。
        战争分数达到 +55% 可签约割地获胜；仅在跌至 -100% 全线溃败时才会导致终局失利。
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
  let minLeft = 12;
  if (!store.ui.dockCollapsed && !store.ui.hudHidden) {
    const dockRect = document.getElementById('dock')?.getBoundingClientRect();
    if (dockRect && dockRect.width > 0) {
      minLeft = Math.max(12, Math.round(dockRect.right - host.left + 12));
    }
  }
  const desiredX = Math.max(minLeft, point.x - host.left - width / 2);
  const desiredY = Math.max(72, point.y - host.top - height / 2);
  placeAnchored(card, {
    x: desiredX,
    y: desiredY,
    width,
    height,
  });
}

/** 地图移动 / 视口变化后重新锚定当前外交卡。 */
export function reanchor() {
  const card = document.querySelector('.diplo-card');
  const code = card?.dataset.country;
  if (card && code) anchorToCountry(card, code);
  hideBreakdownTip();
}

export function openDiplomacyCard(code, result = null) {
  if (!store.game.eraId) return;
  if (store.game.nextLocked) {
    toast('回合结算中，暂无法开展外交。', 'warn');
    return;
  }
  if (isPlayer(code)) return;

  hideBreakdownTip();
  const card = openOverlay({
    id: OVERLAY_ID,
    className: 'diplo-card',
    scrim: false,
    html: frontHtml(code, result),
    onClose: () => hideBreakdownTip(),
    onMount: (element) => {
      element.dataset.country = code;
      anchorToCountry(element, code);

      element.addEventListener('click', (event) => {
        if (event.target.closest('[data-overlay-close]')) {
          closeOverlay(OVERLAY_ID);
          return;
        }
        if (event.target.closest('[data-war-cancel]')) {
          element.classList.remove('is-flipped');
          element.innerHTML = frontHtml(code, null);
          anchorToCountry(element, code);
          return;
        }
        if (event.target.closest('[data-war-confirm]')) {
          void performDiplomacy(code, 'declare_war', element);
          return;
        }
        const action = event.target.closest('[data-action-id]');
        if (!action || action.disabled) return;
        if (action.dataset.actionId === 'declare_war') {
          flipToConfirm(element, code);
        } else {
          void performDiplomacy(code, action.dataset.actionId, element);
        }
      });

      element.addEventListener('mouseover', (event) => {
        const wrap = event.target.closest('[data-tip-action]');
        if (wrap) {
          showBreakdownTip(wrap, code, wrap.dataset.tipAction, wrap.dataset.tipLabel || '');
        }
      });
      element.addEventListener('mouseout', (event) => {
        const wrap = event.target.closest('[data-tip-action]');
        if (wrap && !wrap.contains(event.relatedTarget)) {
          hideBreakdownTip();
        }
      });
      element.addEventListener('focusin', (event) => {
        const wrap = event.target.closest('[data-tip-action]');
        if (wrap) {
          showBreakdownTip(wrap, code, wrap.dataset.tipAction, wrap.dataset.tipLabel || '');
        }
      });
      element.addEventListener('focusout', (event) => {
        if (!element.contains(event.relatedTarget)) hideBreakdownTip();
      });
    },
  });
  return card;
}

function flipToConfirm(card, code) {
  hideBreakdownTip();
  card.classList.add('is-flipped');
  card.innerHTML = confirmHtml(code);
  anchorToCountry(card, code);
  card.querySelector('[data-war-cancel]')?.focus({ preventScroll: true });
}

export async function performDiplomacy(code, actionId, card = null) {
  if (store.ui.diplomacyBusy || store.game.nextLocked || store.game.gameOver) return;
  hideBreakdownTip();
  store.setUi({ diplomacyBusy: true });

  const openCard = card || (() => {
    const el = document.querySelector('.diplo-card');
    return el && String(el.dataset.country || '').toUpperCase() === String(code || '').toUpperCase()
      ? el : null;
  })();

  if (openCard) {
    for (const button of openCard.querySelectorAll('[data-action-id], [data-war-confirm], [data-war-cancel]')) {
      button.disabled = true;
    }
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
    if (data.diplomacy_availability && typeof data.diplomacy_availability === 'object') {
      patch.diplomacyAvailability = data.diplomacy_availability;
    }
    if (Array.isArray(data.active_wars)) {
      patch.activeWars = data.active_wars;
    }
    if (data.territory_overrides && typeof data.territory_overrides === 'object') {
      patch.territoryOverrides = data.territory_overrides;
    }
    if (data.crisis_countdown !== undefined) {
      patch.crisisCountdown = data.crisis_countdown;
    }
    if (data.is_game_over) {
      patch.gameOver = true;
      patch.endReport = data.end_report || null;
    }

    if (Array.isArray(data.neighbors)) {
      patch.neighbors = normalizeNeighbors(data.neighbors);
    } else {
      const neighbor = neighborByCode(code);
      if (neighbor) {
        const next = { ...neighbor };
        if (data.updated_relation !== undefined) next.relation = data.updated_relation;
        if (data.updated_war_risk !== undefined) next.war_risk = data.updated_war_risk;
        if (data.svm_win_rate !== undefined) next.svm_win_rate = data.svm_win_rate;
        const mapSt = data.map_states?.[code] || data.map_states?.[String(code).toUpperCase()];
        if (mapSt?.status) next.status = mapSt.status;
        if (mapSt?.diplomacy_status) next.diplomacy_status = mapSt.diplomacy_status;
        patch.neighbors = store.game.neighbors.map((item) => (item.code === code ? next : item));
      }
    }

    store.setGame(patch);
    if (Array.isArray(data.world_dispatches) && data.world_dispatches.length) {
      store.pushDispatches(data.world_dispatches);
    }
    store.pushLog({ text: data.message || '外交行动完成。', kind: 'diplomacy' });

    window.__eraMap?.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
    });
    renderLegend();

    if (store.game.gameOver) {
      closeOverlay(OVERLAY_ID);
      toast(data.message || '战局终局已生成。', 'warn');
      const { openEndReport } = await import('./endreport.js');
      openEndReport();
      return;
    }

    toast(data.message || '外交行动完成。', data.success === false ? 'warn' : 'ok');

    if (openCard && document.body.contains(openCard)) {
      openCard.classList.remove('is-flipped');
      openCard.innerHTML = frontHtml(code, data);
      anchorToCountry(openCard, code);
    }
  } catch {
    if (openCard && document.body.contains(openCard)) {
      openCard.classList.remove('is-flipped');
      openCard.innerHTML = frontHtml(code, null);
      anchorToCountry(openCard, code);
    }
  } finally {
    store.setUi({ diplomacyBusy: false });
  }
}

export function closeDiplomacyCard() {
  hideBreakdownTip();
  closeOverlay(OVERLAY_ID);
}

export function isDiplomacyOpen() {
  return document.querySelector('.diplo-card') !== null;
}
