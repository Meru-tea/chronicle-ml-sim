/**
 * hud/peace.js — 和谈（和平会议）左栏 dock 子页（F2）。
 *
 * 契约（docs/REDESIGN_CONTRACT_v3.md §5.3 / §7.1）：
 *  - wide 子页 `peace`，params `{ code }`（敌国代码）；
 *  - 顶部战分条 + 士气 / 补给 / 厌战 + svm 胜率；预算条来自
 *    `peace_conference.spent / .budget`，勾选实时重算；
 *  - 条款 = `peace_conference.terms`（会议匹配时），回退 `wars[].peace_options`；
 *  - 省份多选 = `peace_conference.provinces`（price_province 价目），回退
 *    地图/省表里 `owner_id === 敌国码` 的省份（本地同公式估价）；
 *  - 提交：`api.diplomacyAct(code, 'sue_peace', null, null, peace_provinces)`；
 *    失败显示 `message` 且不清空勾选；成功 `popDockPage()`；超预算按钮置灰。
 */

import { escapeHtml, num, clamp, fixed } from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { store, subscribe } from '../state.js';
import { registerDockPage, currentDockPage, refreshDockPage, popDockPage } from './docknav.js';
import { performDiplomacy } from './diplomacy.js';

/* 本地估价常量，对齐 backend/peace.py（仅作回退展示；后端为最终价）。 */
const BASE_PRICE = 4.0;
const DEV_WEIGHT = 0.16;
const MANPOWER_WEIGHT = 0.08;
const CORE_MULT = 1.6;
const COLONIAL_MULT = 0.6;
const OCCUPIED_MULT = 0.8;
const MAX_PROVINCES = 12; // valid_provinces_for_war 的 limit

/** 勾选状态跨重绘保留（keyed by 敌国 code）；message 为后端拒绝原因。 */
let sel = { code: '', terms: new Set(), provinces: new Set(), message: '' };
let unsubscribeAll = null;

function playerCode() {
  return String(store.game.playerCode || '').toUpperCase();
}

function resetSelectionIfChanged(code) {
  const key = String(code || '').toUpperCase();
  if (sel.code !== key) {
    sel = { code: key, terms: new Set(), provinces: new Set(), message: '' };
  }
}

/* -------------------------------------------------------------- 数据装配 */

function v3WarFor(code) {
  const key = String(code || '').toUpperCase();
  const player = playerCode();
  const wars = Array.isArray(store.game.wars) ? store.game.wars : [];
  return wars.find((war) => {
    if (!war || typeof war !== 'object') return false;
    const sides = [...(war.attackers || []), ...(war.defenders || [])]
      .map((item) => String(item).toUpperCase());
    return sides.includes(key) && sides.includes(player);
  }) || null;
}

function legacyWarFor(code) {
  const key = String(code || '').toUpperCase();
  const legacy = store.game.activeWars;
  if (!Array.isArray(legacy)) return null;
  return legacy.find((war) => String(war?.enemy_code || '').toUpperCase() === key) || null;
}

/** 统一读取战争字段：v3 dict（按政体码取值）或旧标量。 */
export function warScalar(war, key, code, fallback = NaN) {
  if (!war) return fallback;
  const raw = war[key];
  const k = String(code || '').toUpperCase();
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    // 只按目标政体码取值：绝不回退到 Object.values 的首项，否则我方视角会读到
    // 敌国条目（旧 bug：svm_win_rate 显示敌方 13%，士气/补给/厌战全取错边）。
    const entry = raw[k];
    if (entry && typeof entry === 'object') {
      return num(entry.rate ?? entry.value ?? entry.win_rate, fallback);
    }
    const v = num(entry, NaN);
    return Number.isFinite(v) ? v : fallback;
  }
  const v = num(raw, NaN);
  return Number.isFinite(v) ? v : fallback;
}

export function warFor(code) {
  const key = String(code || '').toUpperCase();
  const player = playerCode();
  const v3 = v3WarFor(key);
  if (v3) {
    // 战局记录按政体码存双方数据；和平页是「我方提案」视角：士气与胜率读玩家
    // 自身，敌补给与敌厌战读敌国（预算修正与接受度用的就是敌国厌战/补给）。
    return {
      war_id: String(v3.war_id || ''),
      name: String(v3.name || ''),
      warscore: num(v3.player_warscore, num(v3.warscore?.[player], 0)),
      morale: warScalar(v3, 'morale', player, NaN),
      supply: warScalar(v3, 'supply', key, NaN),
      exhaustion: warScalar(v3, 'war_exhaustion', key, NaN),
      svm_win_rate: warScalar(v3, 'svm_win_rate', player, NaN),
      svm_method: '',
      peace_options: [],
      legacy: false,
    };
  }
  const legacy = legacyWarFor(key);
  if (legacy) {
    return {
      war_id: '',
      name: String(legacy.enemy_name || key),
      warscore: num(legacy.warscore, 0),
      morale: num(legacy.player_morale, NaN),
      supply: num(legacy.enemy_supply, NaN),
      exhaustion: num(legacy.war_exhaustion, NaN),
      svm_win_rate: num(legacy.svm_win_rate, NaN),
      svm_method: '',
      peace_options: Array.isArray(legacy.peace_options) ? legacy.peace_options : [],
      legacy: true,
    };
  }
  return null;
}

function conferenceFor(code, war) {
  const conf = store.game.peaceConference;
  const key = String(code || '').toUpperCase();
  if (!conf || typeof conf !== 'object' || conf.status === 'missing') return null;
  const enemyMatch = String(conf.conference?.enemy_code || '').toUpperCase() === key
    || (Array.isArray(conf.provinces) && conf.provinces.some(
      (item) => String(item?.enemy_code || '').toUpperCase() === key,
    ));
  const warMatch = war?.war_id && String(conf.war_id || '') === String(war.war_id);
  if (!enemyMatch && !warMatch) return null;
  return conf;
}

function stat(row) {
  return `<span class="peace-stat"><span class="peace-stat-label">${escapeHtml(row[0])}</span>
    <b class="peace-stat-value">${escapeHtml(row[1])}</b></span>`;
}

/** 会议缺席时：从地图省表派生敌方省份池（本地同公式估价）。 */
function deriveProvinces(code) {
  const key = String(code || '').toUpperCase();
  const player = playerCode();
  const fromMap = window.__eraMap?.getAllProvinces?.();
  let table = Array.isArray(fromMap) ? fromMap : null;
  if (!table) {
    const stored = store.game.provinces;
    table = stored && typeof stored === 'object' ? Object.values(stored) : [];
  }
  const out = [];
  for (const record of table) {
    if (!record || typeof record !== 'object') continue;
    if (String(record.owner_id || '').toUpperCase() !== key) continue;
    const pid = String(record.province_id ?? record.id ?? '');
    if (!pid) continue;
    const coreIds = new Set((record.core_ids || []).map((item) => String(item).toUpperCase()));
    const isCore = coreIds.has(key);
    const isColonial = Boolean(record.is_colonial)
      || String(record.colonial_owner || '').toUpperCase() === key;
    const occupied = String(record.controller_id || '').toUpperCase() === player
      && String(record.controller_id || '').toUpperCase() !== key;
    let price = BASE_PRICE + num(record.development, 0) * DEV_WEIGHT + num(record.manpower, 0) * MANPOWER_WEIGHT;
    if (isCore) price *= CORE_MULT;
    if (isColonial) price *= COLONIAL_MULT;
    if (occupied) price *= OCCUPIED_MULT;
    out.push({
      province_id: pid,
      display_name: String(record.display_name || record.name || pid),
      price: Math.round(price * 100) / 100,
      is_core_of_enemy: isCore,
      is_colonial: isColonial,
      occupied_by_proposer: occupied,
      selected: false,
    });
    if (out.length >= MAX_PROVINCES) break;
  }
  return out;
}

/* -------------------------------------------------------------- HTML 组装 */

function warscoreBarHtml(warscore) {
  const value = clamp(num(warscore, 0), -100, 100);
  const pct = (value + 100) / 2;
  const tone = value > 2 ? 'is-pos' : value < -2 ? 'is-neg' : '';
  return `
    <div class="warscore-bar" role="progressbar" aria-label="战争分数"
         aria-valuemin="-100" aria-valuemax="100" aria-valuenow="${Math.round(value)}">
      <i class="ws-fill ${tone}" style="width:${pct.toFixed(1)}%"></i>
      <span class="ws-zero"></span>
      <span class="ws-win">+100</span>
      <span class="ws-concede">-100</span>
    </div>
    <div class="peace-ws-label">战争分数 <b class="${tone}">${value >= 0 ? '+' : ''}${fixed(value, 1)}</b></div>`;
}

function provinceRowHtml(entry) {
  const pid = String(entry.province_id || '');
  const tags = [];
  if (entry.is_core_of_enemy) tags.push('敌方核心');
  if (entry.is_colonial) tags.push('殖民地');
  if (entry.occupied_by_proposer) tags.push('已占领');
  const checked = sel.provinces.has(pid) ? 'checked' : '';
  return `
    <label class="peace-row is-province" title="${escapeHtml(tags.join(' / ') || '普通省份')}">
      <input type="checkbox" name="peace-province" value="${escapeHtml(pid)}"
             data-price="${num(entry.price, 0)}" ${checked}/>
      <span class="peace-row-name">${escapeHtml(String(entry.display_name || pid))}</span>
      ${tags.length ? `<span class="peace-row-tags">${tags.map((tag) => `<i>${escapeHtml(tag)}</i>`).join('')}</span>` : ''}
      <b class="peace-row-price">${fixed(num(entry.price, 0), 1)} 分</b>
    </label>`;
}

function renderPeaceHtml(code) {
  resetSelectionIfChanged(code);
  const key = String(code || '').toUpperCase();
  const war = warFor(key);
  const conf = conferenceFor(key, war);

  const terms = Array.isArray(conf?.terms) && conf.terms.length
    ? conf.terms
    : (war?.peace_options || []);
  const provinces = Array.isArray(conf?.provinces) && conf.provinces.length
    ? conf.provinces
    : deriveProvinces(key);

  // 勾选状态清洗：只保留仍出现在目录里的项
  const termIds = new Set(terms.map((item) => String(item.id)));
  const provinceIds = new Set(provinces.map((item) => String(item.province_id)));
  for (const id of [...sel.terms]) if (!termIds.has(id)) sel.terms.delete(id);
  for (const id of [...sel.provinces]) if (!provinceIds.has(id)) sel.provinces.delete(id);

  const selectedTermCost = terms
    .filter((item) => sel.terms.has(String(item.id)))
    .reduce((sum, item) => sum + num(item.cost, 0), 0);
  const selectedProvincePrice = provinces
    .filter((item) => sel.provinces.has(String(item.province_id)))
    .reduce((sum, item) => sum + num(item.price, 0), 0);
  const total = selectedTermCost + selectedProvincePrice;
  const budget = num(conf?.budget, Math.max(0, num(war?.warscore, 0)));
  const spentBase = num(conf?.spent, 0);
  const overBudget = total > budget - spentBase;

  const stats = [];
  if (Number.isFinite(war?.morale)) stats.push(['我方士气', `${fixed(war.morale, 1)}`]);
  if (Number.isFinite(war?.supply)) stats.push(['敌方补给', `${fixed(war.supply, 1)}`]);
  if (Number.isFinite(war?.exhaustion)) stats.push(['敌方厌战', `${fixed(war.exhaustion, 1)}`]);
  if (Number.isFinite(war?.svm_win_rate)) {
    stats.push(['svm 胜率', `${Math.round(clamp(war.svm_win_rate, 0, 1) * 100)}%`]);
  }
  if (war?.svm_method) stats.push(['评估方法', String(war.svm_method)]);

  const termRows = terms.map((term) => {
    const id = String(term.id);
    const available = term.available !== false;
    const checked = sel.terms.has(id) ? 'checked' : '';
    const reason = available ? '' : String(term.reason || '当前无法选择');
    return `
      <label class="peace-row${available ? '' : ' is-unavailable'}"
             title="${escapeHtml([term.description, term.historical_note, reason].filter(Boolean).join('　'))}">
        <input type="checkbox" name="peace-term" value="${escapeHtml(id)}"
               data-cost="${num(term.cost, 0)}" ${checked} ${available ? '' : 'disabled'}/>
        <span class="peace-row-name">${escapeHtml(String(term.label || id))}</span>
        <span class="peace-row-desc">${escapeHtml(String(term.description || ''))}</span>
        <b class="peace-row-price">${num(term.cost, 0) > 0 ? `${fixed(num(term.cost, 0), 1)} 分` : '免费'}</b>
      </label>`;
  }).join('');

  const name = countryLabel(key);
  return `
    <div class="peace-page">
      <header class="subj-page-head">
        <h3>与 ${escapeHtml(name)} 和谈</h3>
        ${conf ? `<span class="subj-type-tag">和谈会议 · ${escapeHtml(String(conf.status || 'open'))}</span>` : '<span class="subj-type-tag">暂无会议 · 直接递送和约</span>'}
      </header>
      ${!war ? '<p class="empty-note">⚠ 当前没有与该国的活跃战争，和谈目录可能为空；可先返回地图确认战局。</p>' : ''}
      ${warscoreBarHtml(war?.warscore)}
      ${stats.length ? `<div class="peace-stats">${stats.map(stat).join('')}</div>` : ''}
      <section class="subj-section">
        <h4 class="subj-section-title">和谈预算</h4>
        <div class="peace-budget">
          <div class="pp-bar peace-budget-bar" role="progressbar" aria-label="和谈预算占用"
               aria-valuemin="0" aria-valuemax="${Math.max(1, Math.round(budget))}"
               aria-valuenow="${Math.round(clamp(spentBase + total, 0, Math.max(budget, 1)))}">
            <i class="${overBudget ? 'is-over' : ''}" style="width:${clamp(((spentBase + total) / Math.max(budget, 1)) * 100, 0, 100).toFixed(1)}%"></i>
          </div>
          <div class="peace-budget-line">
            <span>已定 ${fixed(spentBase, 1)}</span>
            <span>本次选择 <b>${fixed(total, 1)}</b></span>
            <span>预算 ${fixed(budget, 1)}</span>
            ${overBudget ? `<b class="peace-shortfall">缺口 ${fixed(spentBase + total - budget, 1)}</b>` : ''}
          </div>
        </div>
      </section>
      <section class="subj-section">
        <h4 class="subj-section-title">条款（勾选后计入预算）</h4>
        ${terms.length ? `<div class="peace-rows">${termRows}</div>` : '<p class="empty-note">暂无可选条款目录。</p>'}
      </section>
      <section class="subj-section">
        <h4 class="subj-section-title">索取省份（${provinces.length}${provinces.length >= MAX_PROVINCES ? '+' : ''}）</h4>
        ${provinces.length ? `<div class="peace-rows">${provinces.map(provinceRowHtml).join('')}</div>`
          : '<p class="empty-note">没有可索取的省份（敌方省份尚未映射或不在战争范围内）。</p>'}
      </section>
      ${sel.message ? `<p class="peace-refusal" role="alert">${escapeHtml(sel.message)}</p>` : ''}
      <div class="peace-actions">
        <button type="button" class="peace-submit${overBudget ? ' is-disabled' : ''}" data-peace-submit
                ${overBudget ? 'disabled' : ''}>
          递交和约（${fixed(total, 1)} / 预算 ${fixed(budget, 1)}）
        </button>
        <p class="peace-hint">不勾选任何条款即默认白和（white peace）。超预算时无法递交。</p>
      </div>
    </div>`;
}

function countryLabel(code) {
  const key = String(code || '').toUpperCase();
  const entry = store.game.countries?.[key];
  const mapState = store.game.mapStates?.[key];
  const raw = entry?.display_name || entry?.name || mapState?.display_name || mapState?.name;
  return raw || key;
}

/* ------------------------------------------------------------------ 注册 */

registerDockPage({
  id: 'peace',
  tab: 'diplomacy',
  title: '和谈',
  wide: true,
  render(host, params) {
    const code = String(params?.code || '').toUpperCase();
    host.innerHTML = renderPeaceHtml(code);
    host.onclick = handlePeaceClick;
    host.onchange = handlePeaceChange;
  },
});

/* ------------------------------------------------------------------ 交互 */

function handlePeaceChange(event) {
  const input = event.target;
  if (!input || input.type !== 'checkbox') return;
  if (input.name === 'peace-term') {
    const id = String(input.value);
    // humiliate_concede 与其他条款互斥（对齐旧外交卡交互）
    if (id === 'humiliate_concede' && input.checked) {
      sel.terms.clear();
      sel.terms.add(id);
    } else if (input.checked) {
      sel.terms.delete('humiliate_concede');
      sel.terms.add(id);
    } else {
      sel.terms.delete(id);
    }
    sel.message = '';
    refreshDockPage();
  } else if (input.name === 'peace-province') {
    const pid = String(input.value);
    if (input.checked) sel.provinces.add(pid);
    else sel.provinces.delete(pid);
    sel.message = '';
    refreshDockPage();
  }
}

async function handlePeaceClick(event) {
  if (currentDockPage()?.id !== 'peace') return; // 共享宿主，防跨页误触
  const btn = event.target?.closest?.('[data-peace-submit]');
  if (!btn || btn.disabled) return;
  event.preventDefault();
  const code = sel.code;
  if (!code) return;
  const terms = [...sel.terms];
  const provinces = [...sel.provinces];
  btn.disabled = true;
  btn.classList.add('is-busy');
  const data = await performDiplomacy(code, 'sue_peace', null, null, null, provinces);
  if (data && data.success === false) {
    sel.message = String(data.message || '对方拒绝了这份和约草案。');
    if (currentDockPage()?.id === 'peace') refreshDockPage();
    return;
  }
  if (!data) {
    sel.message = '和谈请求未能送达（网络或后端异常）。';
    if (currentDockPage()?.id === 'peace') refreshDockPage();
    return;
  }
  // 成功：战争结束 / 会议更新由 performDiplomacy 的 extractV2State patch 落库
  sel = { code: '', terms: new Set(), provinces: new Set(), message: '' };
  popDockPage();
}

/** 数据变化后重绘当前和谈子页（由 main.js 调用）。 */
export function bindPeacePanel() {
  if (unsubscribeAll) return unsubscribeAll;
  const rerender = () => {
    if (currentDockPage()?.id === 'peace') refreshDockPage();
  };
  unsubscribeAll = subscribe(
    ['wars', 'peaceConference', 'activeWars', 'diplomacyPoints'],
    rerender,
  );
  return unsubscribeAll;
}
