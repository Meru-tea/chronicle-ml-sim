/**
 * hud/subjects.js — 属国总览 / 殖民地详情（左栏 dock 子页，F2）。
 *
 * 契约（docs/REDESIGN_CONTRACT_v3.md §4 / §7.1）：
 *  - `subjects` 子页：玩家全部属国（overlord === player）与殖民地（owner === player），
 *    每卡片按 backend/subjects.py 的 SUBJECT_ACTIONS / COLONY_ACTIONS 渲染动作按钮；
 *  - `colony` 子页：单殖民地详情 + 动作 + 所属省份列表（点击省份 → 右下省份浮卡）；
 *  - 动作可用性：优先本地按后端同规则硬门控（忠诚 / 类型 / 点数 / 独立进度），
 *    后端仍是最终裁决（失败 200 + success=false，点数不足 400 由 api.js 统一提示）；
 *  - 点击属国卡片 → `pushDockPage('country', { code })`；数据变化后自动重绘当前子页。
 *
 * 数据来源：`store.game.subjects` / `store.game.colonies` / `store.game.subjectIncome`
 * （extractV2State 从 `_v2_payload` 同步），动作结果用响应里的 subjects/colonies patch。
 */

import { escapeHtml, num, clamp } from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { store, subscribe, neighborByCode, displayName, isEngineBusy } from '../state.js';
import { api } from '../api.js';
import { toast } from '../toast.js';
import {
  registerDockPage,
  currentDockPage,
  refreshDockPage,
  pushDockPage,
} from './docknav.js';
import { openProvincePanel } from './province.js';

/** 对齐 backend/subjects.py SUBJECT_ACTIONS（label / cost 必须一致）。 */
export const SUBJECT_ACTION_LIST = Object.freeze([
  { id: 'adjust_tribute', label: '调整朝贡', cost: 1, hint: '贡率 +10，忠诚 -6' },
  { id: 'send_advisor', label: '派驻顾问', cost: 1, hint: '忠诚 +8' },
  { id: 'levy_subject_troops', label: '征召军队', cost: 0, hint: '抽调属国军队参战，忠诚 -5' },
  { id: 'integrate_subject', label: '整合属国', cost: 1, hint: '整合进度 +10%（满后并入本土）' },
  { id: 'release_subject', label: '释放属国', cost: 1, hint: '和平释放独立，关系 +20' },
  { id: 'depose_subject', label: '废黜属国', cost: 1, hint: '强行废黜，其转而敌对（关系 -40）' },
  { id: 'demand_audience', label: '要求觐见', cost: 0, hint: '忠诚 +3，关系 +4' },
  { id: 'requisition_tribute', label: '征用贡金', cost: 1, hint: '经济 +2.0，忠诚 -10' },
]);

/** 对齐 backend/subjects.py COLONY_ACTIONS。 */
export const COLONY_ACTION_LIST = Object.freeze([
  { id: 'invest_colony', label: '投资基建', cost: 1, hint: '投资 +10，产出提升' },
  { id: 'appoint_governor', label: '任命总督', cost: 1, hint: '忠诚 +6，独立性 -4' },
  { id: 'garrison_colony', label: '驻军镇压', cost: 1, hint: '动荡 -12，独立性 -6' },
  { id: 'suppress_independence', label: '镇压独立运动', cost: 1, hint: '独立性 -20，动荡 +8' },
  { id: 'cede_colony', label: '割让殖民地', cost: 1, hint: '殖民地转交他国（不可逆）' },
]);

const SUBJECT_TYPE_LABEL = {
  vassal: '附庸',
  tributary: '朝贡国',
};

let bound = false;
let unsubscribeAll = null;
let actionBusy = false;

/* -------------------------------------------------------------- 数据工具 */

function playerCode() {
  return String(store.game.playerCode || '').toUpperCase();
}

function subjectsList() {
  const raw = store.game.subjects;
  return Array.isArray(raw) ? raw.filter((item) => item && typeof item === 'object') : [];
}

function coloniesList() {
  const raw = store.game.colonies;
  return Array.isArray(raw) ? raw.filter((item) => item && typeof item === 'object') : [];
}

function playerSubjects() {
  const player = playerCode();
  return subjectsList().filter((item) => String(item.overlord || '').toUpperCase() === player);
}

function playerColonies() {
  const player = playerCode();
  return coloniesList().filter((item) => String(item.owner || '').toUpperCase() === player);
}

function subjectOf(code) {
  const key = String(code || '').toUpperCase();
  return subjectsList().find((item) => String(item.code || '').toUpperCase() === key) || null;
}

function colonyOf(colonyId) {
  const key = String(colonyId || '');
  return coloniesList().find((item) => String(item.colony_id || '') === key) || null;
}

function countryName(code) {
  const key = String(code || '').toUpperCase();
  if (!key) return '未知政体';
  const entry = store.game.countries?.[key];
  const mapState = store.game.mapStates?.[key];
  return displayName(key, entry?.display_name, entry?.name, mapState?.display_name, mapState?.name);
}

function subjectTypeLabel(subject) {
  const type = String(subject?.type || subject?.subject_type || 'vassal').toLowerCase();
  return SUBJECT_TYPE_LABEL[type] || '属国';
}

function loyaltyTone(loyalty) {
  const value = clamp(num(loyalty, 50), 0, 100);
  if (value < 25) return 'is-rebel';
  if (value > 75) return 'is-loyal';
  return 'is-mid';
}

function findProvince(provinceId) {
  const key = String(provinceId || '');
  if (!key) return null;
  const fromMap = window.__eraMap?.getProvince?.(key);
  if (fromMap) return fromMap;
  const table = store.game.provinces;
  if (table && typeof table === 'object') {
    if (table[key]) return table[key];
    for (const item of Object.values(table)) {
      if (String(item?.province_id ?? item?.id ?? '') === key) return item;
    }
  }
  return null;
}

function provinceName(provinceId) {
  const record = findProvince(provinceId);
  return String(record?.display_name || record?.name || provinceId || '未知省份');
}

/* -------------------------------------------------------- 本地可用性门控 */

function pointsShortfall(cost) {
  const points = Math.floor(num(store.game.diplomacyPoints, 0));
  if (points < cost) return `外交点数不足：需要 ${cost}，剩余 ${Math.max(0, points)}`;
  return '';
}

/** 属国动作本地硬门控（对齐 backend subject_action_availability 的关键分支）。 */
function subjectAvailability(subject, actionId) {
  const meta = SUBJECT_ACTION_LIST.find((item) => item.id === actionId) || { cost: 0 };
  let reason = pointsShortfall(meta.cost);
  const loyalty = clamp(num(subject?.loyalty, 50), 0, 100);
  const type = String(subject?.type || subject?.subject_type || 'vassal').toLowerCase();

  if (!reason) {
    if (actionId === 'levy_subject_troops') {
      if (type !== 'vassal') reason = '朝贡国不出兵';
      else if (loyalty < 75) reason = `需忠诚 ≥ 75（当前 ${Math.round(loyalty)}）`;
      else if (subject?.troops_available === false) reason = '本回合已征召';
    } else if (actionId === 'integrate_subject') {
      if (type !== 'vassal') reason = '只有附庸可整合';
      else {
        const relation = num(neighborByCode(String(subject?.code || ''))?.relation, NaN);
        if (Number.isFinite(relation) && relation < 100) {
          reason = `需关系 ≥ +100（当前 ${relation >= 0 ? '+' : ''}${Math.round(relation)}）`;
        } else if (loyalty < 80) {
          reason = `需忠诚 ≥ 80（当前 ${Math.round(loyalty)}）`;
        }
      }
    }
  }
  return { allowed: !reason, gate_reason: reason, cost: meta.cost, hint: meta.hint };
}

/** 殖民地动作本地硬门控。他国殖民地一律不可管理（与后端 colony_action_availability 对齐）。 */
function colonyAvailability(colony, actionId) {
  const meta = COLONY_ACTION_LIST.find((item) => item.id === actionId) || { cost: 0 };
  const owner = String(colony?.owner || '').toUpperCase();
  if (owner && owner !== playerCode()) {
    return {
      allowed: false,
      gate_reason: `该殖民地隶属于${countryName(owner)}，你无权管理`,
      cost: meta.cost,
      hint: meta.hint,
    };
  }
  let reason = pointsShortfall(meta.cost);
  if (!reason && actionId === 'suppress_independence') {
    const independence = num(colony?.independence_progress, 0);
    if (independence < 20) reason = `独立运动尚未成形（${Math.round(independence)}% < 20%）`;
  }
  return { allowed: !reason, gate_reason: reason, cost: meta.cost, hint: meta.hint };
}

/* -------------------------------------------------------------- HTML 组装 */

function barHtml(value, tone, label) {
  const width = clamp(value, 0, 100);
  return `
    <div class="pp-bar subj-bar ${tone}" role="progressbar" aria-label="${escapeHtml(label)}"
         aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(width)}">
      <i style="width:${width.toFixed(1)}%"></i>
    </div>`;
}

function actionButtonsHtml(actions, availabilityFn, dataAttr, keyValue) {
  return actions.map((action) => {
    const avail = availabilityFn(action.id);
    const gated = avail.allowed === false;
    const title = gated
      ? `${avail.gate_reason || '条件未达'}`
      : `${action.hint}（消耗 ${action.cost} 外交点）`;
    return `
      <button type="button" class="subj-act${gated ? ' is-gated' : ''}"
              ${dataAttr}="${escapeHtml(keyValue)}"
              data-act-id="${escapeHtml(action.id)}"
              title="${escapeHtml(title)}（${escapeHtml(avail.hint || action.hint)}）"
              ${gated ? 'disabled' : ''}>
        ${escapeHtml(action.label)}<span class="subj-act-cost">${action.cost > 0 ? `-${action.cost}点` : '免费'}</span>
      </button>`;
  }).join('');
}

function subjectCardHtml(subject) {
  const code = String(subject.code || '').toUpperCase();
  const name = String(subject.display_name || subject.name || code);
  const loyalty = clamp(num(subject.loyalty, 50), 0, 100);
  const tribute = clamp(num(subject.tribute_rate, 0), 0, 100);
  const integration = clamp(num(subject.integration_progress, 0), 0, 100);
  const provinces = Array.isArray(subject.provinces) ? subject.provinces : [];
  const unmatched = Array.isArray(subject.unmatched_regions)
    ? subject.unmatched_regions.filter(Boolean) : [];
  const typeLabel = subjectTypeLabel(subject);

  return `
    <article class="subj-card" data-subject-open="${escapeHtml(code)}">
      <header class="subj-card-head">
        <span class="subj-flag">${renderFlagSvg(code, { size: 20, name })}</span>
        <strong class="subj-name">${escapeHtml(name)}</strong>
        <span class="subj-type-tag">${escapeHtml(typeLabel)}</span>
        <span class="subj-loyalty-num ${loyaltyTone(loyalty)}">忠诚 ${Math.round(loyalty)}</span>
      </header>
      <div class="subj-bars">
        <div class="subj-bar-row">
          <span class="subj-bar-label">忠诚</span>
          ${barHtml(loyalty, loyaltyTone(loyalty), `忠诚 ${Math.round(loyalty)}（<25 叛乱 / >75 顺从）`)}
        </div>
        <div class="subj-bar-row">
          <span class="subj-bar-label">贡率</span>
          ${barHtml(tribute, 'is-tribute', `朝贡率 ${Math.round(tribute)}%`)}
          <b class="subj-bar-val">${Math.round(tribute)}%</b>
        </div>
        ${typeLabel === '附庸' ? `
        <div class="subj-bar-row">
          <span class="subj-bar-label">整合</span>
          ${barHtml(integration, 'is-integrate', `整合进度 ${Math.round(integration)}%（10 回合 + 关系≥100 + 忠诚≥80 后并入）`)}
          <b class="subj-bar-val">${Math.round(integration)}%</b>
        </div>` : ''}
      </div>
      <p class="subj-meta">省份 <b>${provinces.length}</b>
        ${subject.troops_available === false ? ' · 本回合军队已征召' : ''}
      </p>
      ${unmatched.length ? `
        <p class="subj-unmatched" title="${escapeHtml(unmatched.join('、'))}">
          ⚠ 待映射大区：${escapeHtml(unmatched.join('、'))}
        </p>` : ''}
      <div class="subj-acts">${actionButtonsHtml(SUBJECT_ACTION_LIST, (id) => subjectAvailability(subject, id), 'data-subject-act', code)}</div>
    </article>`;
}

function colonyCardHtml(colony, { link = true } = {}) {
  const colonyId = String(colony.colony_id || '');
  const name = String(colony.display_name || colony.name || colonyId);
  const loyalty = clamp(num(colony.loyalty, 50), 0, 100);
  const investment = clamp(num(colony.investment, 0), 0, 100);
  const unrest = clamp(num(colony.unrest, 0), 0, 100);
  const independence = clamp(num(colony.independence_progress, 0), 0, 100);
  const provinces = Array.isArray(colony.provinces) ? colony.provinces : [];
  const governor = String(colony.governor || '').trim();
  const openAttr = link ? ` data-colony-open="${escapeHtml(colonyId)}"` : '';

  return `
    <article class="subj-card is-colony"${openAttr}>
      <header class="subj-card-head">
        <span class="subj-flag subj-flag-colony" aria-hidden="true">
          <svg viewBox="0 0 20 20" width="18" height="18"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="3 2"/><circle cx="10" cy="10" r="2.4" fill="currentColor" opacity=".7"/></svg>
        </span>
        <strong class="subj-name">${escapeHtml(name)}</strong>
        <span class="subj-type-tag is-colony-tag">殖民地</span>
        <span class="subj-loyalty-num ${loyaltyTone(loyalty)}">忠诚 ${Math.round(loyalty)}</span>
      </header>
      <div class="subj-bars">
        <div class="subj-bar-row">
          <span class="subj-bar-label">忠诚</span>
          ${barHtml(loyalty, loyaltyTone(loyalty), `忠诚 ${Math.round(loyalty)}`)}
        </div>
        <div class="subj-bar-row">
          <span class="subj-bar-label">投资</span>
          ${barHtml(investment, 'is-integrate', `投资度 ${Math.round(investment)}%`)}
          <b class="subj-bar-val">${Math.round(investment)}%</b>
        </div>
        <div class="subj-bar-row">
          <span class="subj-bar-label">动荡</span>
          ${barHtml(unrest, unrest >= 60 ? 'is-rebel' : unrest >= 30 ? 'is-tribute' : 'is-loyal', `动荡 ${Math.round(unrest)}`)}
          <b class="subj-bar-val">${Math.round(unrest)}</b>
        </div>
        <div class="subj-bar-row">
          <span class="subj-bar-label">独立</span>
          ${barHtml(independence, independence >= 60 ? 'is-rebel' : 'is-tribute', `独立运动进度 ${Math.round(independence)}%（满 100 叛乱）`)}
          <b class="subj-bar-val">${Math.round(independence)}%</b>
        </div>
      </div>
      <p class="subj-meta">大区 <b>${escapeHtml(colony.region || '—')}</b>
        · 省份 <b>${provinces.length}</b>
        · 总督 <b>${escapeHtml(governor || '未任命')}</b>
      </p>
      ${String(colony.owner || '').toUpperCase() !== playerCode() ? `
      <p class="subj-foreign-colony">
        <span class="subj-type-tag is-colony-tag">他国殖民地</span>
        该殖民地隶属于 ${escapeHtml(countryName(colony.owner))}，殖民地管理（投资 / 任命总督 / 驻军）仅限宗主执行；
        如欲争夺本区，请通过对宗主宣战或和谈处理。
      </p>
      <div class="subj-acts">
        <button type="button" class="subj-act" data-colony-owner="${escapeHtml(String(colony.owner || '').toUpperCase())}">前往宗主外交页</button>
      </div>` : `
      <div class="subj-acts">${actionButtonsHtml(COLONY_ACTION_LIST, (id) => colonyAvailability(colony, id), 'data-colony-act', colonyId)}</div>`}
    </article>`;
}

function incomeSummaryHtml() {
  const income = store.game.subjectIncome;
  if (!income || typeof income !== 'object') return '';
  const economy = num(income.economy, 0);
  const military = num(income.military, 0);
  const diplomacy = num(income.diplomacy, 0);
  return `
    <div class="subj-income" title="属国朝贡与殖民地产出（每回合）">
      <span>每回合贡赋收入：</span>
      <b class="is-eco">经济 +${economy.toFixed(2)}</b>
      <b class="is-mil">军事 +${military.toFixed(2)}</b>
      <b class="is-dip">外交 +${diplomacy.toFixed(2)}</b>
    </div>`;
}

function renderSubjectsHtml() {
  const subjects = playerSubjects();
  const colonies = playerColonies();
  if (!subjects.length && !colonies.length) {
    return `
      <div class="subj-page">
        <header class="subj-page-head"><h3>属国与殖民地</h3></header>
        <p class="empty-note">当前没有属国或殖民地。通过外交「要求朝贡」与和谈「割让殖民地」可扩张臣属体系。</p>
      </div>`;
  }
  return `
    <div class="subj-page">
      <header class="subj-page-head">
        <h3>属国与殖民地</h3>
        ${incomeSummaryHtml()}
      </header>
      ${subjects.length ? `
        <section class="subj-section">
          <h4 class="subj-section-title">属国（${subjects.length}）</h4>
          <div class="subj-cards">${subjects.map(subjectCardHtml).join('')}</div>
        </section>` : ''}
      ${colonies.length ? `
        <section class="subj-section">
          <h4 class="subj-section-title">殖民地（${colonies.length}）</h4>
          <div class="subj-cards">${colonies.map((colony) => colonyCardHtml(colony)).join('')}</div>
        </section>` : ''}
    </div>`;
}

/* -------------------------------------------------------------- 动作执行 */

function applyActResponse(data) {
  const patch = {};
  if (Array.isArray(data?.subjects)) patch.subjects = data.subjects;
  if (Array.isArray(data?.colonies)) patch.colonies = data.colonies;
  if (data?.diplomacy_points !== undefined && data?.diplomacy_points !== null) {
    patch.diplomacyPoints = Number(data.diplomacy_points) || 0;
  }
  if (Object.keys(patch).length) store.setGame(patch);
  const message = String(data?.message || '');
  if (message) {
    store.pushLog({ text: message, kind: 'diplomacy' });
    toast(message, data?.success === false ? 'warn' : 'ok', 4200);
  }
}

async function runSubjectAct(code, action) {
  if (actionBusy) return;
  if (isEngineBusy()) {
    toast('回合结算中，请稍候再执行属国行动。', 'warn', 3600);
    return;
  }
  actionBusy = true;
  try {
    const data = await api.subjectAct(code, action);
    applyActResponse(data);
  } catch {
    /* 点数不足 400 等已由 api.js 统一提示 */
  } finally {
    actionBusy = false;
    if (currentDockPage()?.id === 'subjects' || currentDockPage()?.id === 'colony') refreshDockPage();
  }
}

async function runColonyAct(colonyId, action) {
  if (actionBusy) return;
  if (isEngineBusy()) {
    toast('回合结算中，请稍候再执行殖民地行动。', 'warn', 3600);
    return;
  }
  actionBusy = true;
  try {
    const data = await api.colonyAct(colonyId, action);
    applyActResponse(data);
  } catch {
    /* api.js 已统一提示 */
  } finally {
    actionBusy = false;
    if (currentDockPage()?.id === 'subjects' || currentDockPage()?.id === 'colony') refreshDockPage();
  }
}

/* ------------------------------------------------------------ colony 子页 */

function renderColonyHtml(colonyId) {
  const colony = colonyOf(colonyId);
  if (!colony) {
    return '<p class="empty-note">殖民地不存在或已易手。返回后重新打开属国总览。</p>';
  }
  const provinces = Array.isArray(colony.provinces) ? colony.provinces : [];
  const rows = [
    ['大区', colony.region || '—'],
    ['宗主', countryName(colony.owner)],
    ['总督', colony.governor || '未任命'],
    ['驻军', `驻军规模 ${Math.round(num(colony.garrison, 0))}`],
    ['创建回合', `第 ${Math.round(num(colony.created_turn, 0))} 回合`],
  ];
  const provincesHtml = provinces.length
    ? provinces.map((pid) => `
        <button type="button" class="subj-province-row" data-colony-province="${escapeHtml(String(pid))}"
                title="打开省份详情">
          <span>${escapeHtml(provinceName(pid))}</span>
        </button>`).join('')
    : '<p class="empty-note">该殖民地暂未映射到具体省份（见属国总览的「待映射」提示）。</p>';

  return `
    <div class="subj-page">
      <header class="subj-page-head">
        <h3>${escapeHtml(colony.display_name || colony.name || colonyId)}</h3>
        <span class="subj-type-tag is-colony-tag">殖民地</span>
      </header>
      ${colonyCardHtml(colony, { link: false })}
      <section class="subj-section">
        <h4 class="subj-section-title">详情</h4>
        <div class="subj-detail-grid">
          ${rows.map(([label, value]) => `
            <span class="subj-detail-cell"><span class="subj-detail-label">${escapeHtml(label)}</span>
            <b class="subj-detail-value">${escapeHtml(String(value))}</b></span>`).join('')}
        </div>
      </section>
      <section class="subj-section">
        <h4 class="subj-section-title">所属省份（${provinces.length}）</h4>
        <div class="subj-province-list">${provincesHtml}</div>
      </section>
    </div>`;
}

/* ------------------------------------------------------------------ 注册 */

registerDockPage({
  id: 'subjects',
  tab: 'diplomacy',
  title: '属国',
  render(host) {
    host.innerHTML = renderSubjectsHtml();
    host.onclick = handleSubjectsClick;
  },
});

registerDockPage({
  id: 'colony',
  tab: 'diplomacy',
  title: '殖民地',
  render(host, params) {
    host.innerHTML = renderColonyHtml(params?.colonyId);
    host.onclick = handleSubjectsClick;
  },
});

/* ------------------------------------------------------------------ 交互 */

function handleSubjectsClick(event) {
  const pageId = currentDockPage()?.id;
  if (pageId !== 'subjects' && pageId !== 'colony') return; // 共享宿主，防跨页误触
  const target = event.target;
  if (!target?.closest) return;

  const actBtn = target.closest('[data-subject-act]');
  if (actBtn && !actBtn.disabled) {
    event.preventDefault();
    void runSubjectAct(actBtn.dataset.subjectAct, actBtn.dataset.actId);
    return;
  }
  const colActBtn = target.closest('[data-colony-act]');
  if (colActBtn && !colActBtn.disabled) {
    event.preventDefault();
    void runColonyAct(colActBtn.dataset.colonyAct, colActBtn.dataset.actId);
    return;
  }
  const ownerBtn = target.closest('[data-colony-owner]');
  if (ownerBtn) {
    event.preventDefault();
    const ownerCode = ownerBtn.dataset.colonyOwner;
    if (ownerCode) pushDockPage('country', { code: ownerCode });
    return;
  }
  const provinceBtn = target.closest('[data-colony-province]');
  if (provinceBtn) {
    event.preventDefault();
    const pid = provinceBtn.dataset.colonyProvince;
    const province = findProvince(pid);
    if (province) {
      openProvincePanel(province);
    } else {
      toast('省份详情尚未载入（地图数据缺失）。', 'warn', 3600);
    }
    return;
  }
  const subjectCard = target.closest('[data-subject-open]');
  if (subjectCard && !target.closest('button[data-subject-act]')) {
    event.preventDefault();
    pushDockPage('country', { code: subjectCard.dataset.subjectOpen });
    return;
  }
  const colonyCard = target.closest('[data-colony-open]');
  if (colonyCard && !target.closest('button[data-colony-act]')) {
    event.preventDefault();
    pushDockPage('colony', { colonyId: colonyCard.dataset.colonyOpen });
  }
}

/** 数据变化后重绘当前子页（由 main.js 调用）。 */
export function bindSubjectsPanel() {
  if (bound) return unsubscribeAll;
  bound = true;
  const rerender = () => {
    const id = currentDockPage()?.id;
    if (id === 'subjects' || id === 'colony') refreshDockPage();
  };
  const onEraOrOver = () => {
    actionBusy = false;
  };
  unsubscribeAll = subscribe(
    ['subjects', 'colonies', 'subjectIncome', 'diplomacyPoints'],
    rerender,
  );
  const unsub2 = subscribe(['eraId', 'gameOver'], onEraOrOver);
  const prev = unsubscribeAll;
  unsubscribeAll = () => { prev(); unsub2(); };
  return unsubscribeAll;
}

/** 供国家外交页跳转：打开属国总览。 */
export function openSubjectsPage() {
  pushDockPage('subjects', null);
}

export { subjectOf, colonyOf };
