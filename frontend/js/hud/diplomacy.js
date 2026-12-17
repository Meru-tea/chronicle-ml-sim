/**
 * hud/diplomacy.js — 外交卡（关系门控 + ML 接受度拆解 + 多回合战局指挥）。
 *
 * - 支持 improve_relations（「遣使修好」）与后端 diplomacy_availability[code]；
 * - 未达关系门槛的动作禁用并展示锁定徽标（如「需关系 ≥ +35」）；
 * - 可尝试的条约动作（同盟 / 商约 / 互不侵犯）展示接受度徽标（✓ 同意 +16 / ✗ 拒绝 -12），
 *   悬停或聚焦时弹出 ML 接受度拆解悬浮卡（双边关系 / Logistic / RBF SVM / KMeans）；
 * - 宣战翻面确认明确提示进入多回合动态战局；
 * - 交战中直接展示战分进度与 4 项战时指令（全面总攻 / 纵深防御 / 破交封锁 / 停战和谈）。
 */

import {
  escapeHtml,
  num,
  clamp,
  riskText,
  riskPercent,
  riskTone,
  riskTerm,
  riskSemantic,
  relationPercent,
  relationBand,
  primaryRisk,
  ruleWarOnset,
  warOutcomeTrust,
  warOutcomeLabel,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { actionLabel } from '../i18n.js';
import { openOverlay, closeOverlay, placeAnchored } from '../overlay.js';
import {
  store,
  subscribe,
  mapStateFor,
  neighborByCode,
  minorByCode,
  diplomacyActions,
  availabilityFor,
  activeWarFor,
  WARTIME_ACTIONS,
  MINOR_ACTIONS,
  isPlayer,
} from '../state.js';
import { normalizeNeighbors, extractV2State, invalidateXray } from '../game.js';
import { renderLegend } from './shell.js';
import { toast } from '../toast.js';
import {
  registerDockPage,
  hasDockPage,
  pushDockPage,
  currentDockPage,
  refreshDockPage,
} from './docknav.js';

const OVERLAY_ID = 'diplomacy';
const WAR_HQ_OVERLAY_ID = 'war-hq';
const TREATY_ACTIONS = new Set(['alliance', 'trade_pact', 'non_aggression_pact', 'demand_vassalage']);

const EXTRA_ACTION_LABELS = {
  improve_relations: '遣使修好',
  alliance: '缔结同盟',
  trade_pact: '签订商约',
  non_aggression_pact: '互不侵犯与调停',
  deterrence: '军事威慑',
  declare_war: '宣战',
  war_offensive: '正面强攻',
  war_flank: '侧翼穿插',
  war_defensive: '纵深固守',
  war_blockade: '破交封锁',
  war_guerrilla: '敌后游击',
  war_call_ally: '号召盟友',
  war_mobilize: '战时总动员',
  sue_peace: '停战和谈',
  guarantee_independence: '担保独立',
  court_minor: '拉拢建交',
  aid_resistance: '军援抵抗',
  minor_trade: '贸易特许',
  demand_vassalage: '要求朝贡 / 纳入势力范围',
};

const MINOR_STANCE_LABELS = {
  independent: '独立自主',
  pressured: '遭受施压',
  defending: '保卫战中',
  vassal: '势力附庸',
  annexed: '已被吞并',
};

const SOURCE_LABELS = {
  relation: '双边关系',
  logistic: 'Logistic',
  'rbf svm': 'RBF SVM',
  svm: 'RBF SVM',
  kmeans: 'KMeans',
  war: '战局态势',
};

const ENEMY_STANCE_LABELS = {
  counter_offensive: '反攻突击',
  fortify: '坚壁清野',
  encircle: '钳形包抄',
  attrition_raid: '破交袭扰',
};

/** 胜负模型可信度：xray / guide 的 model_status 优先，回退 era_meta 与剧本目录。 */
function outcomeTrusted() {
  return warOutcomeTrust(
    store.game.eraMeta,
    store.game.xray || store.game.guide,
    store.game.erasCatalog,
  );
}

function outcomeLabel() {
  return warOutcomeLabel(outcomeTrusted());
}

/** 优先读取国家条目上的 risk_channels，其次地图状态，最后旧 war_risk。 */
function hasRiskChannels(holder) {
  return Boolean(holder) && ['risk_channels', 'war_onset_risk', 'crisis_risk']
    .some((key) => holder[key] !== undefined && holder[key] !== null);
}

function riskHolderFor(neighbor, mapState) {
  if (hasRiskChannels(neighbor)) return neighbor;
  if (hasRiskChannels(mapState)) return mapState;
  return neighbor || mapState || {};
}

/** 规则先验开战估算的次行；era3 主标签已含开战语义或数值相同时不重复展示。 */
function ruleWarOnsetHtml(primary, sourceHolder, ...holders) {
  if (!primary || primary.semantic === 'war_onset') return '';
  const rule = holders.reduce((found, holder) => found || ruleWarOnset(holder, sourceHolder), null);
  if (!rule) return '';
  const primaryPct = riskPercent(primary.value);
  const rulePct = riskPercent(rule.value);
  if (Math.abs(primaryPct - rulePct) < 0.05) return '';
  return `<p class="diplo-rule-risk">开战估算（规则）${rulePct.toFixed(1)}%</p>`;
}

export function stanceLabel(stance) {
  switch (String(stance || '').toLowerCase()) {
    case 'offensive': return '正面强攻';
    case 'flank': return '侧翼穿插';
    case 'defensive': return '纵深固守';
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
  const minor = minorByCode(code);
  const avail = minor
    ? minor.action_availability?.[actionId]
    : availabilityFor(code)?.[actionId];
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
    // 外交声誉 / 国家稳定度因子醒目高亮（实时修正条约接受度的两大主观项）
    const isRepRow = /声誉|稳定|rep|stab/i.test(`${item?.label || ''}${item?.source || ''}`);
    return `
      <div class="db-row${isRepRow ? ' is-rep-hl' : ''}"${isRepRow
    ? ' style="background:rgba(201,160,74,.14);outline:1px solid rgba(201,160,74,.4);border-radius:2px;padding:1px 4px;margin:0 -4px;"'
    : ''}>
        <span class="db-label">${isRepRow ? '★ ' : ''}${escapeHtml(item?.label || '因素')}${src}</span>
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
  const repFootHtml = `
    <div class="db-foot">外交声誉（0.35×(声誉-50)）与国家稳定度（2.0×稳定度）均实时修正条约接受度</div>`;

  tip.innerHTML = `
    <div class="db-head">
      <span class="db-eyebrow">ML 接受度拆解</span>
      <strong class="db-title">${escapeHtml(label)}</strong>
    </div>
    ${gateHtml}
    ${rowsHtml ? `<div class="db-rows">${rowsHtml}</div>` : ''}
    ${totalHtml}
    ${repFootHtml}`;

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

function minorFrontHtml(code, minor, result) {
  const mapState = mapStateFor(code);
  const name = minor.display_name || mapState.display_name || code;
  const stance = String(minor.stance || 'independent');
  const stanceText = MINOR_STANCE_LABELS[stance] || '独立自主';
  const will = Math.round(num(minor.resistance_will, 65));
  const incl = Math.round(num(minor.inclination, 0));
  const dp = Math.round(num(minor.defense_progress, 0));
  const points = num(store.game.diplomacyPoints, 0);
  const availMap = minor.action_availability || {};

  let crisisBanner = '';
  if (stance === 'defending' && minor.aggressor_name) {
    crisisBanner = `
      <div class="minor-crisis-banner is-war">
        <strong>⚔ 正在抵御 ${escapeHtml(minor.aggressor_name)} 的进攻！</strong>
        <span>保卫战进度：<b>${dp >= 0 ? '+' : ''}${dp}%</b>（≥ +45% 击退外敌，≤ -55% 战败）</span>
      </div>`;
  } else if (stance === 'pressured' && minor.aggressor_name) {
    crisisBanner = `
      <div class="minor-crisis-banner is-warn">
        <strong>⚠ 正承受 ${escapeHtml(minor.aggressor_name)} 的边境施压</strong>
        <span>可立即「担保独立」或「军援抵抗」阻止事态升级</span>
      </div>`;
  } else if (stance === 'vassal' && minor.sphere_owner_name) {
    crisisBanner = `
      <div class="minor-crisis-banner is-sphere">
        <strong>⚑ 当前为 ${escapeHtml(minor.sphere_owner_name)} 势力附庸</strong>
        <span>${minor.sphere_owner === store.game.playerCode ? '每回合向我国贡献经济 +0.8、军事 +0.6' : '与宗主国交战并通过和约可将其解放'}</span>
      </div>`;
  }

  const actionsHtml = MINOR_ACTIONS.map((action) => {
    const avail = availMap[action.id] || null;
    const gated = Boolean(avail && avail.allowed === false);
    const insufficient = points < action.cost;
    const disabled = gated || insufficient;
    let badgeHtml = '';
    if (gated) {
      badgeHtml = `<span class="diplo-gate-badge">🔒 ${escapeHtml(avail.gate_reason || '条件未达')}</span>`;
    } else if (action.id === 'demand_vassalage' && avail && Number.isFinite(Number(avail.acceptance_score))) {
      const score = Math.round(Number(avail.acceptance_score));
      const willAccept = avail.will_accept !== undefined ? Boolean(avail.will_accept) : score >= 0;
      badgeHtml = `<span class="diplo-acc-badge ${willAccept ? 'is-yes' : 'is-no'}">${willAccept ? '✓ 同意' : '✗ 拒绝'} ${score >= 0 ? '+' : ''}${score}</span>`;
    } else if (action.id === 'aid_resistance' && stance === 'defending') {
      badgeHtml = '<span class="diplo-acc-badge is-improve">紧急支援</span>';
    }
    const hasTip = Boolean(avail && (gated || (Array.isArray(avail.breakdown) && avail.breakdown.length)));
    return `
      <div class="diplo-action-wrap" ${hasTip ? `data-tip-action="${escapeHtml(action.id)}" data-tip-label="${escapeHtml(action.label)}"` : ''}>
        <button type="button"
                class="diplo-action${gated ? ' is-gated' : ''}${action.id === 'aid_resistance' && stance === 'defending' ? ' is-improve' : ''}"
                data-action-id="${escapeHtml(action.id)}"
                title="${escapeHtml(action.hint)}"
                ${disabled ? 'disabled' : ''}>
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
    <div class="diplo-front diplo-minor">
      <div class="card-head diplo-head">
        <div class="card-heading">
          <span class="card-eyebrow">自主中小政体 · 势力博弈</span>
          <h2 class="card-title">${renderFlagSvg(code, { size: 26, name })}${escapeHtml(name)}</h2>
          <p class="card-sub">独立抵抗意志 / 阵营倾向 / KMeans & RBF SVM 评估</p>
        </div>
        <button type="button" class="card-close" data-overlay-close aria-label="关闭小国外交卡">×</button>
      </div>
      <div class="card-body">
        <div class="diplo-stats">
          <div class="diplo-stat">
            <span class="k">抵抗意志</span>
            <span class="v is-good">${will}</span>
          </div>
          <div class="diplo-stat">
            <span class="k">对我国倾向</span>
            <span class="v" style="color:${incl < 0 ? 'var(--danger)' : 'var(--accent-strong)'}">${incl >= 0 ? '+' : ''}${incl}</span>
          </div>
          <div class="diplo-stat">
            <span class="k">政体状态</span>
            <span class="v ${stance === 'defending' ? 'is-bad' : ''}">${escapeHtml(stanceText)}</span>
          </div>
        </div>
        ${crisisBanner}
        <p class="diplo-status-line">
          ${minor.guaranteed_by_player ? '★ 已受我国独立担保 · ' : ''}
          ${minor.trade_charter ? '✦ 已签贸易特许 · ' : ''}
          流派：<b>${escapeHtml(minor.cluster_label || '自主城邦')}</b>
        </p>
        ${result ? resultHtml(result) : ''}
        <div class="diplo-actions">${actionsHtml}</div>
      </div>
      <div class="card-foot">
        <span class="foot-hint">可用外交点数 <b>${points}</b> · 悬停「要求朝贡」可查看 ML 接受度拆解</span>
      </div>
    </div>`;
}

function frontHtml(code, result) {
  const minor = minorByCode(code);
  if (minor) return minorFrontHtml(code, minor, result);

  const mapState = mapStateFor(code);
  const neighbor = neighborByCode(code) || {};
  const name = mapState.display_name || neighbor.display_name || neighbor.name || code;
  const relation = num(neighbor.relation ?? mapState.relation, 0);
  const primary = primaryRisk(riskHolderFor(neighbor, mapState), store.game.eraMeta);
  const warRisk = primary.value ?? neighbor.war_risk ?? mapState.war_risk;
  const ruleLine = ruleWarOnsetHtml(primary, store.game.preview || store.game.xray, neighbor, mapState);
  const outcome = outcomeLabel();
  const winRate = neighbor.svm_win_rate ?? mapState.svm_win_rate;
  const band = relationBand(relation);
  const points = num(store.game.diplomacyPoints, 0);
  const war = activeWarFor(code);
  const rawStatus = neighbor.status || mapState.status || 'neutral';
  const isAtWar = Boolean(war) || /at_war|\bwar\b|交战/.test(String(rawStatus).toLowerCase());

  const actionsBlock = isAtWar
    ? `${wartimeSectionHtml(code, war || { enemy_code: code, warscore: 0, turns_at_war: 1, war_exhaustion: 0, stance: 'balanced' }, points)}
       <button type="button" class="btn btn-primary diplo-open-hq-btn" data-open-war-hq="${escapeHtml(code)}">
         展开战时司令部（7 项行动 & 勾选式和约）
       </button>`
    : `<div class="diplo-actions">${peacetimeActionsHtml(code, points)}</div>`;

  const rep = clamp(num(store.game.reputation, 50), 0, 100);
  const repDelta = reputationModifier(rep);
  const repTier = reputationTier(rep);
  const repCapsule = `
    <span class="rep-banner" title="外交声誉实时修正条约接受度：0.35 × (声誉 - 50)；履约参战/调停和谈可提升声誉，违约拒战/背信宣战将大幅扣减"
          style="align-self:center;display:inline-flex;align-items:center;gap:6px;margin-right:10px;padding:3px 10px;border:1px solid var(--panel-border-strong, var(--panel-border, currentColor));border-radius:999px;background:var(--panel-inset, transparent);font-size:var(--fs-micro, 11px);white-space:nowrap;">
      <b style="font-family:var(--font-num, inherit);font-size:var(--fs-small, 12px);color:${repTier.color};">${Math.round(rep)}</b>
      <span style="color:${repTier.color};">${escapeHtml(repTier.label)}</span>
      <span class="rep-mod-tag" style="font-family:var(--font-num, inherit);font-weight:700;color:${repDelta >= 0 ? 'var(--ok)' : 'var(--danger)'};">声誉修正 ${repDelta >= 0 ? '+' : ''}${repDelta.toFixed(1)}</span>
    </span>`;

  return `
    <div class="diplo-front">
      <div class="card-head diplo-head">
        <div class="card-heading">
          <span class="card-eyebrow">${isAtWar ? '战时交涉与前线指挥' : '外交互动 · 接受度评估'}</span>
          <h2 class="card-title">${renderFlagSvg(code, { size: 26, name })}${escapeHtml(name)}</h2>
          <p class="card-sub">关系 / ${escapeHtml(primary.term)} / ${escapeHtml(outcome)} 预估胜率</p>
        </div>
        ${repCapsule}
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
            <span class="k">${escapeHtml(primary.term)}</span>
            <span class="v ${riskTone(warRisk)}">${escapeHtml(riskText(warRisk))}</span>
          </div>
          <div class="diplo-stat">
            <span class="k">${escapeHtml(outcome)} 胜率</span>
            <span class="v is-good">${escapeHtml(riskText(winRate))}</span>
          </div>
        </div>
        ${ruleLine}
        <p class="diplo-status-line">当前关系：<b>${escapeHtml(band)}</b> · 状态：<b class="${isAtWar ? 'is-bad' : ''}">${escapeHtml(diploStatusLabel(rawStatus))}</b></p>
        ${result ? resultHtml(result) : ''}
        ${actionsBlock}
      </div>
      <div class="card-foot">
        <span class="foot-hint">可用外交点数 <b>${points}</b>${!isAtWar ? ' · 悬停条约查看 ML 拆解' : ''}</span>
      </div>
    </div>`;
}

/** 后端 call_results.reason 代码的中文映射（未知代码直接原文回显）。 */
const CALL_REASON_LABELS = {
  accepted: '接受号召',
  alliance_broken: '同盟已破裂',
  relation_too_low: '好感不足',
  low_win_rate: '胜算过低',
  already_at_war: '本身已陷战事',
  refused: '拒绝参战',
  no_alliance: '无同盟关系',
};

function resultHtml(data) {
  const success = data.success !== false;
  const warResult = data.war_result;
  const callResults = Array.isArray(data.call_results) ? data.call_results : [];
  let warLine = '';
  if (warResult) {
    const trusted = typeof warResult.war_outcome_trusted === 'boolean'
      ? warResult.war_outcome_trusted
      : outcomeTrusted();
    const method = trusted === false ? '先验估算' : (warResult.method || 'RBF SVM');
    const verb = trusted === false ? '战局估算' : '战局决算';
    warLine = `<br/>${verb}：${escapeHtml(warResult.winner || '')} 占优（攻方胜率 `
      + `${escapeHtml(riskText(warResult.attacker_win_rate))}，${escapeHtml(method)}）`;
  }
  const primary = riskSemantic(store.game.eraMeta) === 'war_onset'
    ? null
    : ruleWarOnset(data, store.game.preview || store.game.xray);
  const ruleLine = primary && (
    data?.updated_war_risk === undefined
    || Math.abs(riskPercent(primary.value) - riskPercent(data.updated_war_risk)) >= 0.05
  )
    ? `<br/>开战估算（规则）${riskPercent(primary.value).toFixed(1)}%`
    : '';
  const callHtml = callResults.length ? `
    <div class="cta-call-results">
      <span class="cta-call-title">盟友号召回执</span>
      ${callResults.map((item) => {
    const relDelta = num(item.relation_delta, 0);
    const acceptProb = num(item.accept_prob, NaN);
    const reason = CALL_REASON_LABELS[String(item.reason || '')] || String(item.reason || '');
    const verdictLine = item.accepted
      ? '✓ 履约参战'
      : `✗ 拒绝参战${item.alliance_broken
    ? ' · 同盟已撕毁 · 拒绝方稳定度 -0.75 / 声誉 -8'
    : ''}${reason ? `（${escapeHtml(reason)}）` : ''}`;
    return `<div class="cta-call-row${item.accepted ? ' is-ok' : ' is-refused'}">
          <strong>${escapeHtml(neighborByCode(item.ally)?.display_name || item.ally || '未知盟国')}</strong>
          <span>${verdictLine}</span>
          <span>关系 ${relDelta > 0 ? '+' : ''}${relDelta.toFixed(1)}${Number.isFinite(acceptProb) ? ` · 应召率 ${(acceptProb * 100).toFixed(0)}%` : ''}</span>
          ${item.alliance_broken ? '<span class="is-bad">同盟破裂</span>' : ''}
        </div>`;
  }).join('')}
    </div>` : '';
  return `
    <div class="diplo-result${success ? '' : ' is-war'}">
      <span class="res-title">${success ? '行动生效' : '对方拒绝 / 未通过'}</span>
      ${escapeHtml(data.message || '外交指令已执行。')}
      ${data.updated_relation !== undefined ? `<br/>关系值更新：${Math.round(num(data.updated_relation, 0))}` : ''}
      ${data.updated_war_risk !== undefined ? ` · ${escapeHtml(riskTerm(store.game.eraMeta))}：${escapeHtml(riskText(data.updated_war_risk))}` : ''}
      ${ruleLine}
      ${warLine}
      ${callHtml}
    </div>`;
}

function confirmHtml(code) {
  const mapState = mapStateFor(code);
  const neighbor = neighborByCode(code) || {};
  const name = mapState.display_name || neighbor.display_name || neighbor.name || code;
  const attackerRate = num(neighbor.svm_win_rate ?? mapState.svm_win_rate, 0.5);
  const playerCinc = num(store.game.eraMeta?.player_cinc, NaN);
  const targetCinc = num(neighbor.cinc ?? mapState.cinc, NaN);
  const trusted = outcomeTrusted();
  const outcome = trusted === false ? '先验估算' : 'RBF SVM 预估';
  const outcomeLine = attackerRate >= 0.5
    ? `${outcome}我方每回合胜率 ${(attackerRate * 100).toFixed(1)}%，占据战场优势。`
    : `${outcome}我方每回合胜率仅 ${(attackerRate * 100).toFixed(1)}%，敌强我弱。`;
  const warEngineLine = trusted === false
    ? '按先验规则逐回合估算战争分数与占领区，可和谈割地'
    : '由 RBF SVM 逐回合决算战争分数与占领区，可和谈割地';

  // 呼叫盟国（Call to Arms）：复用 alliedNonCombatAllies，逐国展示好感消耗与参战倾向
  const playerReputation = clamp(num(store.game.reputation, 50), 0, 100);
  const confirmAllies = alliedNonCombatAllies(code);
  const confirmAllyRows = confirmAllies
    .map((item) => ctaAllyRowHtml(item, attackerRate, playerReputation, 'cta_confirm_ally'))
    .join('');
  const allyPanelHtml = `
    <div class="cta-ally-panel cta-confirm-panel" style="margin-top:10px;padding-top:10px;border-top:1px dashed var(--panel-border, currentColor);">
      <h3 class="whq-sec-title" style="margin:0 0 4px;">同时呼叫盟国参战（0 外交点）</h3>
      <p class="cta-free-note" style="margin:0 0 6px;font-size:var(--fs-micro, 11px);font-weight:600;color:var(--ok);">
        ★ 不消耗外交点数（0 外交点）· 拒绝参战的盟国将立即撕毁同盟（拒绝方稳定度 -0.75 / 声誉 -8）
      </p>
      ${confirmAllies.length
    ? `<div class="cta-ally-list">${confirmAllyRows}</div>
           <p class="cta-confirm-summary" data-cta-summary style="margin:6px 0 0;font-size:var(--fs-micro, 11px);color:var(--ink-dim, currentColor);">未勾选任何盟国（可稍后在战时司令部号召，同为 0 外交点）。</p>`
    : '<p class="empty-note">暂无可号召的同盟国（尚未结盟或已陷战事）。</p>'}
    </div>`;

  return `
    <div class="diplo-confirm">
      <div class="war-ring-row">
        ${winRateRingSvg(attackerRate)}
        <div class="war-verdict">
          <div class="wv-title">向${escapeHtml(name)}宣战？</div>
          <p class="wv-line">${escapeHtml(outcomeLine)}</p>
          <p class="wv-line">攻方胜率 <b>${(attackerRate * 100).toFixed(1)}%</b> · 守方 <b>${((1 - attackerRate) * 100).toFixed(1)}%</b></p>
          ${Number.isFinite(playerCinc) && Number.isFinite(targetCinc)
            ? `<p class="wv-line">国力份额 我方 <b>${playerCinc.toFixed(3)}</b> · 对方 <b>${targetCinc.toFixed(3)}</b></p>`
            : ''}
        </div>
      </div>
      <div class="war-warning">
        <b>将进入多回合动态战局（${escapeHtml(warEngineLine)}）</b>。
        战争分数达到 +55% 可签约割地获胜；仅在跌至 -100% 全线溃败时才会导致终局失利。
      </div>
      ${allyPanelHtml}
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

      element.addEventListener('change', (event) => {
        // 宣战确认：勾选/取消呼叫盟国时动态更新底部汇总
        if (event.target?.name === 'cta_confirm_ally') syncCtaConfirmSummary(element);
      });

      element.addEventListener('click', async (event) => {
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
          // 两步自动执行：先宣战，成功进入活跃战局后立即免费呼叫已勾选盟国（0 外交点）
          const checkedAllyIds = [...element.querySelectorAll('input[name="cta_confirm_ally"]:checked')]
            .map((el) => el.value)
            .filter(Boolean);
          const warData = await performDiplomacy(code, 'declare_war', element);
          if (warData && checkedAllyIds.length && activeWarFor(code) && !store.game.gameOver) {
            toast(`宣战生效，正在自动免费呼叫 ${checkedAllyIds.length} 个已勾选盟国参战（0 外交点）…`, 'info', 3600);
            const callData = await performDiplomacy(code, 'war_call_ally', element, null, checkedAllyIds);
            toastCallResults(callData);
          }
          return;
        }
        if (event.target.closest('[data-open-war-hq]')) {
          closeOverlay(OVERLAY_ID);
          openWarHqModal(code);
          return;
        }
        const action = event.target.closest('[data-action-id]');
        if (!action || action.disabled) return;
        if (action.dataset.actionId === 'declare_war') {
          flipToConfirm(element, code);
        } else if (action.dataset.actionId === 'sue_peace') {
          closeOverlay(OVERLAY_ID);
          // F2：优先跳左栏和谈子页（勾选条款 + 省份索取），无子页时回退旧 WarHQ 弹窗
          if (hasDockPage('peace')) {
            pushDockPage('peace', { code });
          } else {
            openWarHqModal(code);
          }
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

export async function performDiplomacy(code, actionId, card = null, peaceTerms = null, allyIds = null, peaceProvinces = null) {
  if (store.ui.diplomacyBusy || store.game.nextLocked || store.game.gameOver) return;
  hideBreakdownTip();
  store.setUi({ diplomacyBusy: true });

  const openCard = card || (() => {
    const el = document.querySelector('.diplo-card');
    return el && String(el.dataset.country || '').toUpperCase() === String(code || '').toUpperCase()
      ? el : null;
  })();

  if (openCard) {
    for (const button of openCard.querySelectorAll('[data-action-id], [data-war-confirm], [data-war-cancel], [data-peace-submit], [data-call-ally-submit]')) {
      button.disabled = true;
    }
  }

  const { api } = await import('../api.js');
  try {
    const data = await api.diplomacyAct(code, actionId, peaceTerms, allyIds, peaceProvinces);

    const patch = {
      diplomacyPoints: data.remaining_points ?? store.game.diplomacyPoints,
      ...extractV2State(data, store.game),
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
    if (data.minor_states && typeof data.minor_states === 'object') {
      patch.minorStates = data.minor_states;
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
    if (data.success !== false) invalidateXray();
    if (Array.isArray(data.world_dispatches) && data.world_dispatches.length) {
      store.pushDispatches(data.world_dispatches);
    }
    store.pushLog({ text: data.message || '外交行动完成。', kind: 'diplomacy' });

    window.__eraMap?.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
      countries: store.game.countries,
      provinceOverrides: store.game.provinceOverrides,
    });
    renderLegend();

    if (store.game.gameOver) {
      closeOverlay(OVERLAY_ID);
      closeOverlay(WAR_HQ_OVERLAY_ID);
      toast(data.message || '战局终局已生成。', 'warn');
      const { openEndReport } = await import('./endreport.js');
      openEndReport();
      return;
    }

    toast(data.message || '外交行动完成。', data.success === false ? 'warn' : 'ok');

    if (openCard && document.body.contains(openCard)) {
      if (openCard.classList.contains('war-hq-card')) {
        if (!activeWarFor(code)) {
          closeOverlay(WAR_HQ_OVERLAY_ID);
        } else {
          openCard.innerHTML = warHqHtml(code, data);
          syncPeaceSelection(openCard, code);
        }
      } else {
        openCard.classList.remove('is-flipped');
        openCard.innerHTML = frontHtml(code, data);
        anchorToCountry(openCard, code);
      }
    }
    return data;
  } catch {
    if (openCard && document.body.contains(openCard)) {
      if (openCard.classList.contains('war-hq-card')) {
        openCard.innerHTML = warHqHtml(code, null);
        syncPeaceSelection(openCard, code);
      } else {
        openCard.classList.remove('is-flipped');
        openCard.innerHTML = frontHtml(code, null);
        anchorToCountry(openCard, code);
      }
    }
    return null;
  } finally {
    store.setUi({ diplomacyBusy: false });
  }
}

/* ------------------------------------------------ 战时司令部与和约条款弹窗 */

/** 号召盟友的预估关价值变化：胜率越高、好感越好，代价越小（对齐 backend `call_to_arms_relation_cost`）。 */
function callAllyCost(winRate, relation) {
  const p = clamp(num(winRate, 0.5), 0, 1);
  const rel = clamp(num(relation, 50), -100, 100);
  return -(3 + 18 * Math.pow(1 - p, 1.4) + 4 * (1 - rel / 100));
}

/** 当前可号召的同盟国：已结盟且未处于任何交战（不与敌国重叠）。 */
function alliedNonCombatAllies(enemyCode) {
  const war = activeWarFor(enemyCode);
  const engaged = new Set([String(enemyCode).toUpperCase()]);
  for (const code of war?.allies_called || []) engaged.add(String(code).toUpperCase());
  for (const item of store.game.activeWars || []) {
    const other = item?.enemy_code || item?.enemy || item?.code;
    if (other) engaged.add(String(other).toUpperCase());
  }
  return (store.game.neighbors || []).filter((item) => {
    if (!item?.code || engaged.has(String(item.code).toUpperCase())) return false;
    if (isPlayer(item.code)) return false;
    const status = String(item.status || item.diplomacy_status || mapStateFor(item.code)?.status || '');
    return /allied|alliance|同盟|结盟/.test(status);
  });
}

/* ------------------------------------- 外交声誉与 Call to Arms 纯函数（对齐 backend/diplomacy_matrix.py） */

const CTA_REFUSAL_STABILITY_DELTA = -0.75;
const CTA_REFUSAL_REPUTATION_DELTA = -8;

/** 外交声誉 → 条约/呼叫接受度的实时修正：`0.35 × (声誉 - 50)`。 */
export function reputationModifier(reputation) {
  return 0.35 * (clamp(num(reputation, 50), 0, 100) - 50);
}

/** 外交声誉等级标签（与内政面板同规则）。 */
export function reputationTier(reputation) {
  const rep = clamp(num(reputation, 50), 0, 100);
  if (rep >= 70) return { tone: 'is-rep-high', label: '威望崇隆', color: 'var(--ok)' };
  if (rep >= 40) return { tone: 'is-rep-mid', label: '声望平稳', color: 'var(--accent-strong)' };
  return { tone: 'is-rep-low', label: '声誉受损', color: 'var(--danger)' };
}

/**
 * 对齐 backend `evaluate_call_to_arms` 的 `p_min` 应召门限（不含种子抖动）：
 * `0.30 + 0.30(1-rel_norm) + 0.10·exh + 0.12·交战中 + 0.15·同阵营 - 0.10·rep_norm - 0.05·同文化`。
 */
export function callToArmsPMin(relation, playerReputation, allyExhaustion = 0, allyAtWar = false, targetSameBloc = false, sameCulture = false) {
  const relNorm = clamp((num(relation, 50) + 100) / 200, 0, 1);
  const exhNorm = clamp(num(allyExhaustion, 0) / 100, 0, 1);
  const repNorm = clamp(num(playerReputation, 50) / 100, 0, 1);
  return clamp(
    0.30
    + 0.30 * (1 - relNorm)
    + 0.10 * exhNorm
    + (allyAtWar ? 0.12 : 0)
    + (targetSameBloc ? 0.15 : 0)
    - 0.10 * repNorm
    - (sameCulture ? 0.05 : 0),
    0,
    1,
  );
}

/**
 * 逐盟国参战倾向评级：综合 RBF SVM 胜率、盟国好感度与我方外交声誉。
 * 高意愿：`p_win >= 0.52 && relation >= 55` 且达到应召门限；
 * 高风险：`p_win < 0.42 || relation < 40` 或明显低于门限；其余为摇摆。
 */
export function allyTendency(pWin, relation, playerReputation) {
  const p = clamp(num(pWin, 0.5), 0, 1);
  const rel = clamp(num(relation, 50), 0, 100);
  const pMin = callToArmsPMin(rel, playerReputation);
  if (p < 0.42 || rel < 40 || p < pMin - 0.04) {
    return {
      tone: 'is-danger',
      color: 'var(--danger)',
      label: `⚠ 高风险拒战：可能拒绝并直接撕毁同盟（拒绝方稳定度 ${CTA_REFUSAL_STABILITY_DELTA}、外交声誉 ${CTA_REFUSAL_REPUTATION_DELTA}）`,
    };
  }
  if (p >= 0.52 && rel >= 55 && p >= pMin) {
    return { tone: 'is-ok', color: 'var(--ok)', label: '✓ 倾向参战' };
  }
  return { tone: 'is-warn', color: 'var(--warning)', label: '△ 态度摇摆（有一定拒战风险）' };
}

/** 参战倾向评级标签（`.cta-ally-tendency` 无独立样式表，附默认排版）。 */
function allyTendencyTagHtml(tendency) {
  return `<span class="cta-ally-tendency ${tendency.tone}"
    title="综合 ${escapeHtml(outcomeLabel())} 胜率、盟国好感度与我方外交声誉估算，对照 backend evaluate_call_to_arms 规则"
    style="display:inline-flex;align-items:center;font-size:var(--fs-micro, 11px);font-weight:600;line-height:1.35;color:${tendency.color};border:1px solid currentColor;border-radius:999px;padding:2px 8px;white-space:normal;text-align:left;">${escapeHtml(tendency.label)}</span>`;
}

/** 逐盟国「国旗 + 名称 + 好感 + 动态消耗 + 参战倾向」行（宣战确认与战时司令部共用）。 */
function ctaAllyRowHtml(item, winRate, playerReputation, inputName) {
  const relation = clamp(num(item.relation, 50), 0, 100);
  const cost = callAllyCost(winRate, relation);
  const pMin = callToArmsPMin(relation, playerReputation);
  const tendency = allyTendency(winRate, relation, playerReputation);
  const name = item.display_name || item.name || item.code;
  return `<label class="cta-ally-item">
    <input type="checkbox" name="${escapeHtml(inputName)}" value="${escapeHtml(item.code)}">
    <span class="cta-ally-flag">${renderFlagSvg(item.code, { size: 20, name })}</span>
    <span class="cta-ally-copy">
      <strong>${escapeHtml(name)}</strong>
      <span class="cta-ally-meta">好感 ${Math.round(relation)} · 动态好感消耗 ${cost.toFixed(1)} · 应召门限 ${(pMin * 100).toFixed(0)}%</span>
    </span>
    ${allyTendencyTagHtml(tendency)}
  </label>`;
}

/** 勾选盟国后更新宣战确认底部动态汇总提示。 */
function syncCtaConfirmSummary(card) {
  const summary = card?.querySelector('[data-cta-summary]');
  if (!summary) return;
  const count = card.querySelectorAll('input[name="cta_confirm_ally"]:checked').length;
  if (count > 0) {
    summary.textContent = `已勾选 ${count} 个盟国，宣战后将自动免费发起呼叫（0 外交点）。`;
    summary.style.color = 'var(--ok)';
  } else {
    summary.textContent = '未勾选任何盟国（可稍后在战时司令部号召，同为 0 外交点）。';
    summary.style.color = 'var(--ink-dim)';
  }
}

/** 盟国呼叫回执 toast 汇总（参战 / 拒战撕盟）。 */
function toastCallResults(data) {
  const results = Array.isArray(data?.call_results) ? data.call_results : [];
  if (!results.length) {
    toast('盟国呼叫已发出，但本次未返回逐国回执。', 'warn', 4200);
    return;
  }
  for (const item of results) {
    const name = neighborByCode(item.ally)?.display_name || item.ally || '未知盟国';
    if (item.accepted) {
      toast(`⚔ 号召回执：${name} 履约参战！`, 'ok', 4200);
    } else {
      toast(`⚠ 号召回执：${name} 拒绝参战${item.alliance_broken ? ' · 同盟已撕毁（拒绝方稳定度 -0.75 / 声誉 -8）' : ''}`, 'warn', 4800);
    }
  }
}

function allyCallPanelHtml(code) {
  const war = activeWarFor(code);
  const winRate = clamp(num(war?.svm_win_rate, 0.5), 0, 1);
  const playerReputation = clamp(num(store.game.reputation, 50), 0, 100);
  const repTier = reputationTier(playerReputation);
  const repDelta = reputationModifier(playerReputation);
  const playerCinc = num(store.game.eraMeta?.player_cinc, NaN);
  const powerSummary = `
    <p class="cta-power-summary" style="margin:0 0 6px;font-size:var(--fs-micro, 11px);color:var(--ink-dim, currentColor);">
      我方外交声誉 <b style="font-family:var(--font-num, inherit);color:${repTier.color};">${Math.round(playerReputation)}</b>
      （${escapeHtml(repTier.label)} · 声誉修正 <b style="color:${repDelta >= 0 ? 'var(--ok)' : 'var(--danger)'};">${repDelta >= 0 ? '+' : ''}${repDelta.toFixed(1)}</b>）
      ${Number.isFinite(playerCinc) ? ` · 国力份额（CINC） <b style="font-family:var(--font-num, inherit);">${playerCinc.toFixed(3)}</b>` : ''}
      · 联军回合胜率 <b style="font-family:var(--font-num, inherit);">${(winRate * 100).toFixed(1)}%</b>
    </p>`;
  const allies = alliedNonCombatAllies(code);
  const hintHtml = '<p class="cta-ally-hint">预估关系消耗 = -(3 + 18×(1-胜率)^1.4 + 4×(1-好感/100))，胜算越高、关系越好代价越小。</p>';
  if (!allies.length) {
    return `<section class="cta-ally-panel">
      <h3 class="whq-sec-title">号召盟友（0 外交点）</h3>
      ${powerSummary}
      ${hintHtml}
      <p class="empty-note">暂无可号召的同盟国（已参战或尚未结盟）。</p>
    </section>`;
  }
  const rows = allies.map((item) => ctaAllyRowHtml(item, winRate, playerReputation, 'call_ally')).join('');
  const warnHtml = winRate < 0.45
    ? `<p class="cta-ally-warn">当前回合胜率仅 ${(winRate * 100).toFixed(1)}%，盟友大概率拒战并可能撕毁同盟（拒绝方稳定度 -0.75 / 声誉 -8）。</p>`
    : '';
  return `<section class="cta-ally-panel">
    <h3 class="whq-sec-title">号召盟友（0 外交点 · 勾选后统一号召）</h3>
    ${powerSummary}
    ${hintHtml}
    ${warnHtml}
    <div class="cta-ally-list">${rows}</div>
    <button type="button" class="btn btn-primary cta-ally-submit" data-call-ally-submit>
      呼叫所选盟友（0 外交点）
    </button>
  </section>`;
}

function warHqHtml(code, result = null) {
  const war = activeWarFor(code);
  const mapState = mapStateFor(code);
  const neighbor = neighborByCode(code) || {};
  const name = war?.enemy_name || mapState.display_name || neighbor.display_name || code;
  if (!war) {
    return `<div class="card-body"><p class="empty-note">当前未与 ${escapeHtml(name)} 处于交战状态。</p></div>`;
  }

  const ws = clamp(num(war.warscore, 0), -100, 100);
  const frontline = clamp(num(war.frontline ?? ws, 0), -100, 100);
  const enemySupply = clamp(num(war.enemy_supply, 80), 0, 100);
  const playerMorale = clamp(num(war.player_morale, 78), 0, 100);
  const exhaustion = clamp(num(war.war_exhaustion, 0), 0, 100);
  const turns = Math.max(1, Math.round(num(war.turns_at_war, 0)));
  const stance = String(war.stance || 'balanced').toLowerCase();
  const points = num(store.game.diplomacyPoints, 0);
  const availability = availabilityFor(code);
  const peaceOptions = Array.isArray(war.peace_options) ? war.peace_options : [];
  const trusted = typeof war.war_outcome_trusted === 'boolean'
    ? war.war_outcome_trusted
    : outcomeTrusted();
  const outcome = warOutcomeLabel(trusted);

  const fillStyle = ws >= 0
    ? `left:50%;width:${(ws / 2).toFixed(1)}%`
    : `right:50%;width:${(Math.abs(ws) / 2).toFixed(1)}%`;

  const tags = [];
  const enemyStanceText = ENEMY_STANCE_LABELS[String(war.enemy_stance || '')] || '严阵以待';
  tags.push(`<span class="whq-tag is-enemy">敌军态势：${escapeHtml(enemyStanceText)}</span>`);
  if (war.strategic_depth === 'superpower') {
    tags.push('<span class="whq-tag is-warn">大国战略纵深 · 单挑难克本土</span>');
  }
  if (war.enemy_mobilized) {
    tags.push('<span class="whq-tag is-enemy">⚠ 敌国已全国总动员</span>');
  }
  if (war.tactic_ordered_this_turn) {
    tags.push('<span class="whq-tag">本回合前线战术已部署</span>');
  }
  if (war.guerrilla_active) tags.push('<span class="whq-tag is-ok">敌后游击已激活</span>');
  if (war.mobilized) tags.push('<span class="whq-tag is-warn">我方战时总动员中</span>');
  if (Array.isArray(war.allies_called) && war.allies_called.length) {
    const allyNames = war.allies_called.map((c) => neighborByCode(c)?.display_name || c).join('、');
    tags.push(`<span class="whq-tag is-ok">参战盟友：${escapeHtml(allyNames)}</span>`);
  }
  const battleReportHtml = war.last_battle_report
    ? `<div class="whq-report">${escapeHtml(war.last_battle_report)}</div>`
    : '';

  const renderActBtn = (action) => {
    const avail = availability?.[action.id] || null;
    const gated = Boolean(avail && avail.allowed === false);
    const insufficient = points < action.cost;
    const isCurrent = Boolean(action.stance && action.stance === stance);
    return `
      <button type="button"
              class="whq-act-btn${isCurrent ? ' is-active-stance' : ''}${gated ? ' is-gated' : ''}"
              data-action-id="${escapeHtml(action.id)}"
              ${(gated || insufficient) ? 'disabled' : ''}>
        <div class="whq-act-top">
          <strong>${escapeHtml(action.label)}</strong>
          <span>${isCurrent ? '当前姿态' : (gated ? `🔒 ${escapeHtml(avail.gate_reason || '锁定')}` : `-${action.cost} 点`)}</span>
        </div>
        <p>${escapeHtml(action.hint)}</p>
      </button>`;
  };

  const tacticBtns = WARTIME_ACTIONS.filter((a) => a.group === 'tactic').map(renderActBtn).join('');
  const stratBtns = WARTIME_ACTIONS
    .filter((a) => a.group === 'strategic' && a.id !== 'war_call_ally')
    .map(renderActBtn).join('');
  const allyPanelHtml = allyCallPanelHtml(code);

  const peaceRows = peaceOptions.map((opt) => {
    const avail = Boolean(opt.available);
    const defaultChecked = avail && ((ws >= 45 && opt.id === 'cede_territory') || (ws <= -30 && opt.id === 'humiliate_concede'));
    return `
      <label class="whq-peace-row${avail ? '' : ' is-disabled'}">
        <input type="checkbox"
               name="peace_term"
               value="${escapeHtml(opt.id)}"
               data-term-cost="${Number(opt.cost) || 0}"
               ${avail ? '' : 'disabled'}
               ${defaultChecked ? 'checked' : ''}>
        <div class="whq-peace-copy">
          <div class="whq-peace-head">
            <strong>${escapeHtml(opt.label)}</strong>
            <span class="whq-peace-cost">${Number(opt.cost) > 0 ? `${opt.cost} 战分` : '0 战分'}</span>
          </div>
          <p>${escapeHtml(opt.description || '')}${!avail && opt.reason ? `（${escapeHtml(opt.reason)}）` : ''}</p>
        </div>
      </label>`;
  }).join('');

  return `
    <div class="card-head">
      <div class="card-heading">
        <span class="card-eyebrow">战时司令部 · 三维战局指挥与和约谈判</span>
        <h2 class="card-title">${renderFlagSvg(code, { size: 28, name })}对 ${escapeHtml(name)} 战局（第 ${turns} 回合）</h2>
        <p class="card-sub">当前姿态：${escapeHtml(stanceLabel(stance))} · 联军 ${escapeHtml(outcome)} 回合胜率 ${escapeHtml(riskText(war.svm_win_rate))} · 厌战 ${Math.round(exhaustion)}%</p>
      </div>
      <button type="button" class="card-close" data-overlay-close aria-label="关闭战时司令部">×</button>
    </div>
    <div class="card-body whq-body">
      <div class="whq-telemetry">
        <div class="whq-score-bar-wrap">
          <div class="whq-score-head">
            <span>综合战争分数</span>
            <strong class="${ws >= 0 ? 'is-good' : 'is-bad'}">${ws >= 0 ? '+' : ''}${Math.round(ws)}%</strong>
          </div>
          <div class="warscore-bar">
            <span class="ws-fill ${ws >= 0 ? 'is-pos' : 'is-neg'}" style="${fillStyle}"></span>
            <i class="ws-concede" style="left:35%" title="-30% 求和线"></i>
            <i class="ws-zero" title="0% 均势线"></i>
            <i class="ws-win" style="left:72.5%" title="+45% 割地线"></i>
          </div>
        </div>
        <div class="whq-axes">
          <div class="whq-axis">
            <div class="whq-axis-head"><span>前线推进</span><b class="${frontline >= 0 ? 'is-good' : 'is-bad'}">${frontline >= 0 ? '+' : ''}${Math.round(frontline)}%</b></div>
            <div class="whq-axis-track"><i style="width:${clamp((frontline + 100) / 2, 0, 100)}%"></i></div>
          </div>
          <div class="whq-axis">
            <div class="whq-axis-head"><span>敌方补给线（越低越有利）</span><b class="${enemySupply <= 45 ? 'is-good' : 'is-warn'}">${Math.round(enemySupply)}%</b></div>
            <div class="whq-axis-track is-enemy"><i style="width:${enemySupply}%"></i></div>
          </div>
          <div class="whq-axis">
            <div class="whq-axis-head"><span>己方军民士气</span><b class="${playerMorale >= 55 ? 'is-good' : 'is-bad'}">${Math.round(playerMorale)}%</b></div>
            <div class="whq-axis-track is-morale"><i style="width:${playerMorale}%"></i></div>
          </div>
        </div>
        ${tags.length ? `<div class="whq-tags">${tags.join('')}</div>` : ''}
        ${battleReportHtml}
      </div>

      ${result ? resultHtml(result) : ''}

      <div class="whq-columns">
        <section class="whq-col">
          <h3 class="whq-sec-title">前线战术姿态（每回合限 1 次 · 克制敌军有加成）</h3>
          <div class="whq-act-grid">${tacticBtns}</div>
          <h3 class="whq-sec-title">战略协同与总动员（消耗 1 外交点）</h3>
          <div class="whq-act-grid">${stratBtns}</div>
          ${allyPanelHtml}
        </section>

        <section class="whq-col whq-peace-col">
          <div class="whq-peace-top">
            <h3 class="whq-sec-title">停战和约条款（自由勾选）</h3>
            <span class="whq-peace-budget" id="whq-peace-budget">已选 0 / 战分 ${Math.max(0, Math.round(ws))}</span>
          </div>
          <div class="whq-peace-list">${peaceRows || '<p class="empty-note">暂无可用和约条款</p>'}</div>
          <div class="whq-peace-foot">
            <button type="button" class="btn btn-primary" data-peace-submit ${points < 1 ? 'disabled' : ''}>
              按已选条款签署和约（-1 外交点）
            </button>
          </div>
        </section>
      </div>
    </div>
    <div class="card-foot">
      <span class="foot-hint">当前可用外交点数 <b>${points}</b> · 所有战术均由 ${escapeHtml(outcome)} / Logistic / GMM ${trusted === false ? '实时联动估算' : '实时联动决算'}</span>
    </div>`;
}

function syncPeaceSelection(card, code) {
  const war = activeWarFor(code);
  const ws = Math.max(0, Math.round(num(war?.warscore, 0)));
  const checked = [...card.querySelectorAll('input[name="peace_term"]:checked')];
  const totalCost = checked.reduce((acc, el) => acc + (Number(el.dataset.termCost) || 0), 0);
  const hasConcede = checked.some((el) => el.value === 'humiliate_concede');
  const over = !hasConcede && totalCost > ws;
  const badge = card.querySelector('#whq-peace-budget');
  if (badge) {
    badge.textContent = `已选 ${totalCost} / 可用战分 ${ws}`;
    badge.classList.toggle('is-bad', over);
  }
  const btn = card.querySelector('[data-peace-submit]');
  if (btn) {
    const points = num(store.game.diplomacyPoints, 0);
    btn.disabled = points < 1 || !checked.length || over;
  }
}

export function openWarHqModal(code) {
  if (!store.game.eraId || !activeWarFor(code)) return;
  closeOverlay(OVERLAY_ID);
  openOverlay({
    id: WAR_HQ_OVERLAY_ID,
    className: 'war-hq-card',
    scrim: true,
    dismissible: true,
    html: warHqHtml(code, null),
    onMount: (element) => {
      element.dataset.country = code;
      syncPeaceSelection(element, code);
      element.addEventListener('change', (event) => {
        if (event.target?.name === 'peace_term') {
          // 勾选割地求和时互斥清空其他胜利条款
          if (event.target.value === 'humiliate_concede' && event.target.checked) {
            element.querySelectorAll('input[name="peace_term"]').forEach((box) => {
              if (box !== event.target) box.checked = false;
            });
          } else if (event.target.checked) {
            const concede = element.querySelector('input[name="peace_term"][value="humiliate_concede"]');
            if (concede) concede.checked = false;
          }
          syncPeaceSelection(element, code);
        }
      });
      element.addEventListener('click', (event) => {
        if (event.target.closest('[data-overlay-close]')) {
          closeOverlay(WAR_HQ_OVERLAY_ID);
          return;
        }
        const actBtn = event.target.closest('[data-action-id]');
        if (actBtn && !actBtn.disabled) {
          void performDiplomacy(code, actBtn.dataset.actionId, element);
          return;
        }
        const callBtn = event.target.closest('[data-call-ally-submit]');
        if (callBtn && !callBtn.disabled) {
          const picked = [...element.querySelectorAll('input[name="call_ally"]:checked')]
            .map((el) => el.value)
            .filter(Boolean);
          if (!picked.length) {
            toast('请先勾选至少一个同盟国。', 'warn', 3600);
            return;
          }
          void performDiplomacy(code, 'war_call_ally', element, null, picked);
          return;
        }
        const submit = event.target.closest('[data-peace-submit]');
        if (submit && !submit.disabled) {
          const terms = [...element.querySelectorAll('input[name="peace_term"]:checked')].map((el) => el.value);
          if (terms.length) {
            void performDiplomacy(code, 'sue_peace', element, terms);
          }
        }
      });
    },
  });
}

export function closeDiplomacyCard() {
  hideBreakdownTip();
  closeOverlay(OVERLAY_ID);
  closeOverlay(WAR_HQ_OVERLAY_ID);
}

export function isDiplomacyOpen() {
  return document.querySelector('.diplo-card') !== null;
}

/* ==================== F2 · 左栏「国家外交」子页（dock country page） ====================
 * 契约（docs/REDESIGN_CONTRACT_v3.md §3 / §7.1）：把旧外交卡内容迁进左栏 wide 子页，
 * 旧 openDiplomacyCard / openWarHqModal 保留为回退（sue_peace 优先跳 `peace` 子页）。
 * 数据：store 邻国快照即时渲染 + `api.polityDetail(code)` 异步补全（kind/tier/treaties/
 * subjects/colonies），数据 patch 后经订阅自动重绘。
 */

const POLITY_KIND_LABELS = {
  state: '国家',
  organization: '组织',
  hre_entity: '帝国实体',
  city_state: '城邦',
  aggregate: '联合体',
};

const POLITY_TIER_LABELS = {
  great: '强国',
  great_power: '列强',
  superpower: '超级大国',
  major: '大国',
  regional: '区域国家',
  regional_power: '区域强权',
  minor_power: '小国',
  minor: '小国',
  background: '背景政体',
  city_state: '城邦',
  organization: '国际组织',
  aggregate: '联合体',
};

const SUBJECT_MANAGE_IDS = new Set([
  'integrate_subject', 'release_subject', 'adjust_tribute', 'send_advisor',
  'levy_subject_troops', 'demand_audience', 'requisition_tribute', 'depose_subject',
]);
const COLONY_MANAGE_IDS = new Set([
  'invest_colony', 'appoint_governor', 'garrison_colony', 'suppress_independence', 'cede_colony',
]);

const DOCK_ACTION_GROUPS = [
  { id: 'peace', label: '和约类', match: (id) => id === 'sue_peace' },
  { id: 'wartime', label: '战时指令', match: (id) => id.startsWith('war_') },
  { id: 'war', label: '宣战', match: (id) => id === 'declare_war' },
  { id: 'subject', label: '属国管理', match: (id) => SUBJECT_MANAGE_IDS.has(id) },
  { id: 'colony', label: '殖民地管理', match: (id) => COLONY_MANAGE_IDS.has(id) },
  { id: 'treaty', label: '条约与往来', match: () => true },
];

let dockConfirmCode = '';            // 宣战二次确认中的国家（.is-flipped 语义）
const dockDetailCache = new Map();   // code -> /api/polities/{code} 响应
let dockDetailToken = 0;
let dockStoreUnsubscribe = null;

function dockCountryName(code) {
  const key = String(code || '').toUpperCase();
  const detail = dockDetailCache.get(key);
  const mapState = mapStateFor(key);
  const neighbor = neighborByCode(key) || {};
  return detail?.polity?.display_name
    || detail?.polity?.name
    || mapState.display_name
    || neighbor.display_name
    || neighbor.name
    || window.__eraMap?.countries?.[key]?.display_name
    || window.__eraMap?.countries?.[key]?.name
    || key;
}

function dockPolityEntry(code) {
  const key = String(code || '').toUpperCase();
  const cached = dockDetailCache.get(key)?.polity;
  const live = store.game.countries?.[key];
  /* 每回合 AI 殖民红利 / 战争结算会更新 store.game.countries；让实时
     metrics 覆盖异步详情缓存，否则国家页会一直显示开局 50/50/50/50。 */
  if (cached) {
    return {
      ...cached,
      ...(live || {}),
      metrics: live?.metrics || cached.metrics || {},
    };
  }
  return live || mapStateFor(key) || {};
}

function dockMetricBars(entry) {
  const metrics = entry?.metrics && typeof entry.metrics === 'object' ? entry.metrics : {};
  const rows = [
    ['economy', '经济'],
    ['military', '军事'],
    ['society', '社会'],
    ['diplomacy', '外交'],
  ];
  return rows.map(([key, label]) => {
    const value = clamp(num(metrics[key], 50), 0, 100);
    return `
      <div class="cd-metric">
        <span class="cd-metric-label">${escapeHtml(label)}</span>
        <div class="cd-metric-bar"><i style="width:${value.toFixed(1)}%" title="${label} ${Math.round(value)}"></i></div>
        <b class="cd-metric-val">${Math.round(value)}</b>
      </div>`;
  }).join('');
}

function dockBreakdownDetails(actionId, label, avail) {
  if (!avail) return '';
  const breakdown = Array.isArray(avail.breakdown) ? avail.breakdown : [];
  const hasScore = avail.acceptance_score !== undefined && avail.acceptance_score !== null
    && Number.isFinite(Number(avail.acceptance_score));
  const gated = avail.allowed === false;
  if (!gated && !hasScore && !breakdown.length) return '';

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
    ? `<div class="db-gate">🔒 ${escapeHtml(avail.gate_reason || '外交条件未达')}</div>`
    : '';
  const totalHtml = hasScore
    ? `<div class="db-total"><span>综合接受度</span><b class="${avail.will_accept === false ? 'is-neg' : 'is-pos'}">${avail.will_accept === false ? '✗ 拒绝' : '✓ 同意'} ${Number(avail.acceptance_score) >= 0 ? '+' : ''}${Math.round(Number(avail.acceptance_score))}</b></div>`
    : '';
  return `
    <details class="dock-bd">
      <summary>${gated ? '不可用原因' : 'ML 接受度拆解'}</summary>
      ${gateHtml}${rowsHtml ? `<div class="db-rows">${rowsHtml}</div>` : ''}${totalHtml}
    </details>`;
}

function dockActionGroups(code) {
  const availability = availabilityFor(code) || {};
  const seen = new Set();
  const ordered = [];
  const push = (id) => {
    const key = String(id);
    if (key && !seen.has(key)) {
      seen.add(key);
      ordered.push(key);
    }
  };
  diplomacyActions().forEach((action) => push(action.id));
  Object.keys(availability).forEach(push);
  if (isAtWarWithPlayer(code)) push('sue_peace');

  const groups = DOCK_ACTION_GROUPS.map((group) => ({ ...group, actions: [] }));
  for (const id of ordered) {
    const group = groups.find((item) => item.match(id));
    (group || groups[groups.length - 1]).actions.push(id);
  }
  return groups.filter((group) => group.actions.length);
}

function dockActionHtml(code, actionId, points) {
  const eraMeta = diplomacyActions().find((action) => action.id === actionId);
  const label = resolveActionLabel(actionId, eraMeta?.label || EXTRA_ACTION_LABELS[actionId] || actionId);
  const availability = availabilityFor(code) || {};
  const avail = availability[actionId] || null;
  const cost = Number.isFinite(Number(avail?.cost))
    ? Math.max(0, Math.round(Number(avail.cost)))
    : Math.max(0, Math.round(num(eraMeta?.cost, 1)));
  const gated = Boolean(avail && avail.allowed === false);
  const insufficient = points < cost;
  const disabled = gated || insufficient;

  let badgeHtml = '';
  if (gated) {
    badgeHtml = `<span class="diplo-gate-badge">🔒 ${escapeHtml(avail.gate_reason || '条件未达')}</span>`;
  } else if (
    TREATY_ACTIONS.has(actionId)
    && avail
    && Number.isFinite(Number(avail.acceptance_score))
  ) {
    const score = Math.round(Number(avail.acceptance_score));
    const willAccept = avail.will_accept !== undefined ? Boolean(avail.will_accept) : score >= 0;
    badgeHtml = `<span class="diplo-acc-badge ${willAccept ? 'is-yes' : 'is-no'}">${willAccept ? '✓ 同意' : '✗ 拒绝'} ${score >= 0 ? '+' : ''}${score}</span>`;
  } else if (actionId === 'sue_peace') {
    badgeHtml = '<span class="diplo-acc-badge is-peace">和谈</span>';
  } else if (actionId === 'improve_relations') {
    badgeHtml = '<span class="diplo-acc-badge is-improve">修好</span>';
  }

  return `
    <div class="diplo-action-wrap">
      <button type="button"
              class="diplo-action${actionId === 'declare_war' ? ' is-war' : ''}${gated ? ' is-gated' : ''}${actionId === 'sue_peace' ? ' is-peace' : ''}"
              data-action-id="${escapeHtml(actionId)}"
              title="${escapeHtml(eraMeta?.hint || actionMetaText(eraMeta || { id: actionId, cost, hint: '' }))}"
              ${disabled ? 'disabled' : ''}>
        <span class="a-main">
          <span class="a-name">${escapeHtml(label)}</span>
          ${badgeHtml}
        </span>
        <span class="a-meta">-${cost} 点</span>
      </button>
      ${dockBreakdownDetails(actionId, label, avail)}
    </div>`;
}

function isAtWarWithPlayer(code) {
  return Boolean(activeWarFor(code));
}

function dockTreatyChips(treaties) {
  if (!Array.isArray(treaties) || !treaties.length) {
    return '<p class="empty-note">尚无生效条约。</p>';
  }
  return `
    <div class="cd-treaties">
      ${treaties.map((treaty) => {
    const type = String(treaty?.type || treaty?.kind || 'treaty');
    const partner = String(treaty?.partner || treaty?.target || treaty?.other || '');
    const partnerLabel = partner ? `（${escapeHtml(dockCountryName(partner))}）` : '';
    const turns = Number.isFinite(Number(treaty?.turns_remaining))
      ? ` · 余 ${Math.round(Number(treaty.turns_remaining))} 回合`
      : '';
    return `<span class="cd-treaty-chip" title="${escapeHtml(JSON.stringify(treaty))}">✓ ${escapeHtml(type)}${partnerLabel}${escapeHtml(turns)}</span>`;
  }).join('')}
    </div>`;
}

function dockVassalRows(subjects, colonies) {
  const subList = Array.isArray(subjects) ? subjects : [];
  const colList = Array.isArray(colonies) ? colonies : [];
  if (!subList.length && !colList.length) return '';
  const subjectRows = subList.map((subject) => {
    const code = String(subject.code || '').toUpperCase();
    const name = String(subject.display_name || subject.name || code);
    return `
      <button type="button" class="cd-vassal-row" data-open-subject-country="${escapeHtml(code)}">
        <span class="cd-vassal-flag">${renderFlagSvg(code, { size: 16, name })}</span>
        <span>${escapeHtml(name)}</span>
        <i>属国 · 忠诚 ${Math.round(num(subject.loyalty, 50))}</i>
      </button>`;
  });
  const colonyRows = colList.map((colony) => `
    <button type="button" class="cd-vassal-row" data-open-dock-colony="${escapeHtml(String(colony.colony_id || ''))}">
      <span class="cd-vassal-flag" aria-hidden="true">◌</span>
      <span>${escapeHtml(String(colony.display_name || colony.name || colony.colony_id || ''))}</span>
      <i>殖民地 · ${escapeHtml(String(colony.region || ''))}</i>
    </button>`);
  return `
    <section class="cd-section">
      <h4 class="cd-sec-title">属国与殖民地</h4>
      <div class="cd-vassal-list">${subjectRows.join('')}${colonyRows.join('')}</div>
    </section>`;
}

function dockCountryHeaderHtml(code) {
  const entry = dockPolityEntry(code);
  const neighbor = neighborByCode(code) || {};
  const name = dockCountryName(code);
  const relation = num(neighbor.relation ?? entry.relation_to_player, 0);
  const kind = String(entry.kind || 'state').toLowerCase();
  const tier = String(entry.tier || '').toLowerCase();
  const statusRaw = entry.status_to_player || neighbor.status || mapStateFor(code).status || 'neutral';
  const detail = dockDetailCache.get(String(code).toUpperCase());
  const truceTurn = Math.round(num(detail?.polity?.truce_until_turn ?? entry.truce_until_turn ?? neighbor.truce_until_turn, 0));
  const currentTurn = Math.round(num(store.game.currentTurn, 0));
  const truceLeft = truceTurn - currentTurn;
  const isHreEmperor = entry.is_hre_emperor === true
    || detail?.polity?.is_hre_emperor === true
    || mapStateFor(code).is_hre_emperor === true;

  return `
    <header class="cd-head">
      <span class="cd-flag">${renderFlagSvg(code, { size: 34, name })}</span>
      <div class="cd-head-main">
        <h3 class="cd-name">${escapeHtml(name)}</h3>
        <p class="cd-tags">
          ${isHreEmperor ? '<span class="subj-type-tag is-hre-emperor">♛ 神圣罗马帝国皇帝</span>' : ''}
          <span class="subj-type-tag">${escapeHtml(POLITY_KIND_LABELS[kind] || kind)}</span>
          ${tier ? `<span class="subj-type-tag is-tier">${escapeHtml(POLITY_TIER_LABELS[tier] || tier)}</span>` : ''}
          <span class="subj-type-tag is-status ${/at_war|war/.test(String(statusRaw)) ? 'is-bad' : ''}">${escapeHtml(diploStatusLabel(statusRaw))}</span>
          ${truceLeft > 0 ? `<span class="subj-type-tag is-truce">停战 · 余 ${truceLeft} 回合</span>` : ''}
        </p>
      </div>
      <div class="cd-relation">
        <span class="cd-relation-label">关系值</span>
        <b class="${relation < 0 ? 'is-bad' : 'is-good'}">${relation > 0 ? '+' : ''}${Math.round(relation)}</b>
        <div class="relation-bar${relation < 0 ? ' negative' : ''}"><i style="width:${relationPercent(relation)}%"></i></div>
        <span class="cd-relation-band">${escapeHtml(relationBand(relation))}</span>
      </div>
    </header>
    <div class="cd-metrics">${dockMetricBars(entry)}</div>`;
}

function dockCountryActionsHtml(code) {
  const key = String(code || '').toUpperCase();
  const known = store.game.countries?.[key]
    || store.game.mapStates?.[key]
    || neighborByCode(key)
    || dockDetailCache.get(key)?.polity;
  if (!known) {
    return '<p class="empty-note">该政体仅作为世界背景显示，不参与本剧本外交。</p>';
  }
  const points = num(store.game.diplomacyPoints, 0);
  const war = activeWarFor(code);

  if (isPlayer(code)) {
    return `
      <p class="empty-note">这是我国。属国与殖民地管理请前往下方入口。</p>
      <div class="diplo-actions">
        <button type="button" class="diplo-action is-peace" data-goto-subjects>管理属国与殖民地</button>
      </div>`;
  }

  if (war) {
    const hqBtn = hasDockPage('peace')
      ? `<button type="button" class="btn btn-primary diplo-open-hq-btn" data-goto-peace="${escapeHtml(code)}">
           进入和谈（勾选条款 + 索取省份）
         </button>
         <button type="button" class="btn diplo-open-hq-btn" data-open-war-hq="${escapeHtml(code)}">
           展开旧版战时司令部（回退）
         </button>`
      : `<button type="button" class="btn btn-primary diplo-open-hq-btn" data-open-war-hq="${escapeHtml(code)}">
           展开战时司令部（7 项行动 & 勾选式和约）
         </button>`;
    return `${wartimeSectionHtml(code, war, points)}${hqBtn}`;
  }

  const groups = dockActionGroups(code)
    .filter((group) => (war ? true : group.id !== 'wartime' && group.id !== 'peace'));
  return groups.map((group) => `
    <section class="cd-section">
      <h4 class="cd-sec-title">${escapeHtml(group.label)}</h4>
      <div class="diplo-actions">
        ${group.actions.map((actionId) => dockActionHtml(code, actionId, points)).join('')}
      </div>
    </section>`).join('');
}

function dockCountryHtml(code) {
  const key = String(code || '').toUpperCase();
  const detail = dockDetailCache.get(key);
  const entry = dockPolityEntry(key);
  const subjects = Array.isArray(detail?.subjects) ? detail.subjects : [];
  const colonies = Array.isArray(detail?.colonies) ? detail.colonies : [];
  const treaties = Array.isArray(detail?.treaties) ? detail.treaties : [];

  if (dockConfirmCode && dockConfirmCode === key && !isAtWarWithPlayer(key)) {
    return `
      <div class="dock-country is-flipped" data-dock-country="${escapeHtml(key)}">
        ${confirmHtml(key)}
        <div class="cd-confirm-actions">
          <button type="button" class="diplo-action" data-war-cancel-dock>取消</button>
        </div>
      </div>`;
  }

  return `
    <div class="dock-country" data-dock-country="${escapeHtml(key)}">
      ${dockCountryHeaderHtml(key)}
      ${treaties.length ? `
        <section class="cd-section">
          <h4 class="cd-sec-title">生效条约</h4>
          ${dockTreatyChips(treaties)}
        </section>` : ''}
      ${dockVassalRows(subjects, colonies)}
      ${dockCountryActionsHtml(key)}
      <footer class="cd-foot">
        <span>可用外交点数 <b>${Math.round(num(store.game.diplomacyPoints, 0))}</b>
          ${detail ? '' : ' · 政体详情载入中…'}</span>
      </footer>
    </div>`;
}

async function ensureDockCountryDetail(code) {
  const key = String(code || '').toUpperCase();
  if (!key || dockDetailCache.has(key)) return;
  const token = ++dockDetailToken;
  try {
    const { api } = await import('../api.js');
    const data = await api.polityDetail(key);
    if (token !== dockDetailToken) return;
    dockDetailCache.set(key, data);
    if (currentDockPage()?.id === 'country'
      && String(currentDockPage()?.params?.code || '').toUpperCase() === key) {
      refreshDockPage();
    }
  } catch {
    /* 404 / 离线：保留 store 快照渲染，不打断子页 */
  }
}

function bindDockCountryClicks() {
  return function handleCountryClick(event) {
    const target = event.target;
    if (!target?.closest) return;
    const host = currentDockPage()?.id === 'country' ? document.getElementById('dock-subview') : null;
    const code = String(currentDockPage()?.params?.code || '').toUpperCase();
    if (!host || !code) return;

    if (target.closest('[data-war-cancel-dock]') || target.closest('[data-war-cancel]')) {
      event.preventDefault();
      dockConfirmCode = '';
      refreshDockPage();
      return;
    }
    if (target.closest('[data-war-confirm]')) {
      event.preventDefault();
      const checkedAllyIds = [...host.querySelectorAll('input[name="cta_confirm_ally"]:checked')]
        .map((el) => el.value).filter(Boolean);
      dockConfirmCode = '';
      void (async () => {
        const warData = await performDiplomacy(code, 'declare_war', null);
        if (warData && checkedAllyIds.length && activeWarFor(code) && !store.game.gameOver) {
          toast(`宣战生效，正在自动免费呼叫 ${checkedAllyIds.length} 个已勾选盟国参战（0 外交点）…`, 'info', 3600);
          const callData = await performDiplomacy(code, 'war_call_ally', null, null, checkedAllyIds);
          toastCallResults(callData);
        }
        if (currentDockPage()?.id === 'country') refreshDockPage();
      })();
      return;
    }
    if (event.target?.name === 'cta_confirm_ally') {
      syncCtaConfirmSummary(host);
      return;
    }
    if (target.closest('[data-goto-peace]')) {
      event.preventDefault();
      pushDockPage('peace', { code });
      return;
    }
    if (target.closest('[data-open-war-hq]')) {
      event.preventDefault();
      openWarHqModal(code);
      return;
    }
    if (target.closest('[data-goto-subjects]')) {
      event.preventDefault();
      pushDockPage('subjects', null);
      return;
    }
    const subjectBtn = target.closest('[data-open-subject-country]');
    if (subjectBtn) {
      event.preventDefault();
      pushDockPage('country', { code: subjectBtn.dataset.openSubjectCountry });
      return;
    }
    const colonyBtn = target.closest('[data-open-dock-colony]');
    if (colonyBtn) {
      event.preventDefault();
      pushDockPage('colony', { colonyId: colonyBtn.dataset.openDockColony });
      return;
    }
    const action = target.closest('[data-action-id]');
    if (!action || action.disabled) return;
    event.preventDefault();
    const actionId = action.dataset.actionId;
    if (actionId === 'declare_war') {
      dockConfirmCode = code;
      refreshDockPage();
      return;
    }
    if (actionId === 'sue_peace') {
      pushDockPage('peace', { code });
      return;
    }
    if (SUBJECT_MANAGE_IDS.has(actionId) || COLONY_MANAGE_IDS.has(actionId)) {
      pushDockPage('subjects', null);
      return;
    }
    void (async () => {
      await performDiplomacy(code, actionId, null);
      if (currentDockPage()?.id === 'country'
        && String(currentDockPage()?.params?.code || '').toUpperCase() === code) {
        refreshDockPage();
      }
    })();
  };
}

registerDockPage({
  id: 'country',
  tab: 'diplomacy',
  title: '国家外交',
  wide: true,
  render(host, params) {
    const code = String(params?.code || '').toUpperCase();
    host.innerHTML = dockCountryHtml(code);
    host.onclick = bindDockCountryClicks();
    void ensureDockCountryDetail(code);
  },
});

/** 由 main.js 调用：订阅游戏数据变化，重绘当前国家子页；返回解绑函数。 */
let dockCacheTurn = -1;

export function bindDiplomacyPanel() {
  if (dockStoreUnsubscribe) return dockStoreUnsubscribe;
  dockStoreUnsubscribe = subscribe(
    ['diplomacyAvailability', 'neighbors', 'diplomacyPoints', 'activeWars', 'countries', 'subjects', 'colonies', 'currentTurn'],
    () => {
      /* 回合推进后殖民收入/属国名册可能变化，清掉异步详情缓存，
         让国家页重新拉取 /api/polities/{code}。 */
      const turn = Math.round(num(store.game.currentTurn, 0));
      if (turn !== dockCacheTurn) {
        dockCacheTurn = turn;
        dockDetailCache.clear();
      }
      if (currentDockPage()?.id === 'country') refreshDockPage();
    },
  );
  return dockStoreUnsubscribe;
}

/** 供 main.js 旧入口使用：优先打开左栏国家子页，无子页时回退旧外交卡。 */
export function openCountrySubpage(code) {
  if (hasDockPage('country')) {
    pushDockPage('country', { code });
    return true;
  }
  return false;
}
