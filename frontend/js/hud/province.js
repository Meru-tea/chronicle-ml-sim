/**
 * hud/province.js — 省级详情浮卡（Phase 1 只读 + Phase 2 完整交互）。
 *
 * 非阻塞浮动面板：挂在 #app 内，定位屏幕右下（图层条上方），绝不遮挡顶栏与左侧政务面板。
 * - Phase 1：展示归属 / 控制 / 人力 / 生产力 / 发展度 / 堡垒 / 动荡；
 * - Phase 2：己方控制省开放「投资发展度（经济 -1.5）」与「修筑堡垒（经济 -2.0）」，
 *   敌省 / 沦陷省开放「强攻占领」，实时展示开发投资与围城占领双进度条；
 *   动作完成后即时回写 provinceOverrides / stateMetrics / countries 并刷新地图 LUT；
 * - 测试入口：对当前省即时切换 WebGL 着色器双色斜纹占领预览（window.__eraMap）。
 *
 * 纯订阅驱动：ui.selectedProvince / mapStates / countries / provinceOverrides /
 * eraId / gameOver 任一变化自动重绘；按 Esc 或切换剧本时自动收起。
 */

import { escapeHtml, num, clamp } from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { store, subscribe, isPlayer, displayName } from '../state.js';
import { api } from '../api.js';
import { toast } from '../toast.js';

const TERRAIN_LABEL = {
  plains: '平原',
  hills: '丘陵',
  mountains: '山地',
  marsh: '沼泽',
  forest: '林地',
  desert: '荒漠',
  coast: '海岸',
  ocean: '外海',
};

let panelEl = null;
let bound = false;
let unsubscribeAll = null;
const callbacks = {};

/* 测试占领预览状态：provinceId → 是否开启双色斜纹 */
const testOccupationMap = new Map();

function $(selector) {
  return document.querySelector(selector);
}

function provinceIdOf(province) {
  return String(province?.id ?? province?.province_id ?? '');
}

function terrainLabel(terrain) {
  const key = String(terrain || '').toLowerCase();
  return TERRAIN_LABEL[key] || '未知地形';
}

/** 国家显示名：优先 countries 容器，其次 mapStates，最后代码本身。 */
function countryName(code) {
  const key = String(code || '').toUpperCase();
  if (!key) return '未知政体';
  const entry = store.game.countries?.[key];
  const mapState = store.game.mapStates?.[key];
  return displayName(key, entry?.display_name, entry?.name, mapState?.display_name, mapState?.name);
}

function flagHtml(code, size = 20) {
  if (!code) return '';
  return renderFlagSvg(code, { size, name: countryName(code) });
}

function phase2Enabled() {
  const game = store.game;
  if (game.featureFlags?.phase2_enabled === true) return true;
  if (game.eraMeta?.feature_flags?.phase2_enabled === true) return true;
  /* 后端四时代配置已默认开启；字段尚未抵达时按「已开启」处理（后端仍会严格门控） */
  if (game.featureFlags?.phase2_enabled === undefined
    && game.eraMeta?.feature_flags?.phase2_enabled === undefined) return true;
  return false;
}

function playerCode() {
  return String(store.game.playerCode || '').toUpperCase();
}

function codeOf(value) {
  return String(value || '').toUpperCase();
}

/** 己方完全控制：归属国与控制国均为玩家。 */
function isOwnControlled(province) {
  const player = playerCode();
  if (!player) return false;
  const owner = codeOf(province?.owner_id);
  const controller = codeOf(province?.controller_id || province?.owner_id);
  return owner === player && controller === player;
}

function fortLevelOf(province) {
  return clamp(Math.floor(num(province?.fort_level, 0)), 0, 99);
}

function devProgressPercent(province) {
  const raw = num(province?.dev_investment_progress, 0);
  const ratio = Number.isFinite(raw) ? (raw <= 1 ? raw : raw / 100) : 0;
  return clamp(ratio * 100, 0, 100);
}

/**
 * Phase 2 省份动作（本地直接结算）：调 API → 回写 store → 刷新地图 LUT / 浮卡 / 顶栏。
 * 优先使用可选回调 `onAssault`（由 main.js 注入），缺失时直接 `api.provinceAct`。
 */
async function runProvinceActionLocal(provinceId, action, label) {
  if (!provinceId || !phase2Enabled()) {
    toast(`${label}：Phase 2 未解锁。`, 'warn', 3600);
    return;
  }
  try {
    const data = await api.provinceAct(provinceId, action);
    const patch = {};
    if (data?.province_overrides && typeof data.province_overrides === 'object') {
      patch.provinceOverrides = data.province_overrides;
    }
    if (data?.state_metrics && typeof data.state_metrics === 'object') {
      patch.stateMetrics = data.state_metrics;
    }
    if (data?.countries && typeof data.countries === 'object') {
      patch.countries = data.countries;
    }
    if (data?.feature_flags && typeof data.feature_flags === 'object') {
      patch.featureFlags = data.feature_flags;
    }
    if (Object.keys(patch).length) store.setGame(patch);

    const province = data?.province && typeof data.province === 'object' ? data.province : null;
    if (province) {
      const current = store.ui.selectedProvince;
      if (current && provinceIdOf(current) === String(provinceId)) {
        store.setUi({ selectedProvince: { ...current, ...province } });
      }
      const map = window.__eraMap;
      const target = map?.getProvince?.(provinceId);
      if (target) Object.assign(target, province);
    }

    /* 地图 LUT：即时刷新双色斜纹占领与省级着色 */
    const controllerId = codeOf(province?.controller_id || province?.owner_id);
    const progress = occupationPercent(province);
    if (controllerId && (controllerId !== codeOf(province?.owner_id) || progress > 0)) {
      window.__eraMap?.applyProvinceOccupation?.(provinceId, controllerId, progress / 100);
    }
    window.__eraMap?.setStates?.(
      store.game.mapStates,
      store.game.playerCode,
      store.game.neighbors,
      {
        territoryOverrides: store.game.territoryOverrides,
        activeWars: store.game.activeWars,
        countries: store.game.countries,
        provinceOverrides: store.game.provinceOverrides,
      },
    );

    if (data?.message) toast(String(data.message), data?.completed ? 'ok' : 'info', 4200);
    renderProvincePanel();
  } catch {
    /* api.js 已统一提示 */
  }
}

function occupationPercent(province) {
  const raw = num(province?.occupation_progress, NaN);
  if (!Number.isFinite(raw) || raw <= 0) return 0;
  return clamp(raw <= 1 ? raw * 100 : raw, 0, 100);
}

function unrestTone(unrest) {
  const value = clamp(num(unrest, 0), 0, 100);
  if (value >= 65) return 'is-bad';
  if (value >= 35) return 'is-warn';
  return 'is-good';
}

function isOccupied(province) {
  const ownerId = String(province?.owner_id || '');
  const controllerId = String(province?.controller_id || ownerId);
  return (controllerId !== ownerId && ownerId !== '') || testOccupationMap.get(provinceIdOf(province)) === true;
}

/* -------------------------------------------------------------- HTML 组装 */

function metricCardHtml(label, value, width, tone) {
  return `
    <div class="pp-metric${tone ? ` ${tone}` : ''}">
      <div class="pp-metric-head">
        <span class="pp-metric-label">${escapeHtml(label)}</span>
        <strong class="pp-metric-value">${escapeHtml(num(value, 0).toFixed(1))}</strong>
      </div>
      <div class="pp-bar" role="progressbar" aria-label="${escapeHtml(label)}" aria-valuemin="0"
           aria-valuemax="100" aria-valuenow="${Math.round(clamp(width, 0, 100))}">
        <i style="width:${clamp(width, 0, 100).toFixed(1)}%"></i>
      </div>
    </div>`;
}

function ownershipRowHtml(province) {
  const ownerId = String(province?.owner_id || '');
  const controllerId = String(province?.controller_id || ownerId);
  const occupied = isOccupied(province);
  const controllerTone = occupied ? ' is-occupied' : '';
  return `
    <div class="pp-ownership">
      <div class="pp-own-cell">
        <span class="pp-flag">${flagHtml(ownerId)}</span>
        <span class="pp-own-copy">
          <span class="pp-own-label">归属国</span>
          <strong class="pp-own-name">${escapeHtml(countryName(ownerId))}</strong>
        </span>
      </div>
      <div class="pp-own-cell${controllerTone}">
        <span class="pp-flag">${flagHtml(controllerId)}</span>
        <span class="pp-own-copy">
          <span class="pp-own-label">控制国</span>
          <strong class="pp-own-name">${escapeHtml(countryName(controllerId))}</strong>
        </span>
      </div>
    </div>`;
}

function occupationBlockHtml(province) {
  const ownerId = String(province?.owner_id || '');
  const controllerId = String(province?.controller_id || ownerId);
  const controllerDiff = controllerId !== ownerId && ownerId !== '';
  const testOn = testOccupationMap.get(provinceIdOf(province)) === true;
  if (!controllerDiff && !testOn) return '';
  const progress = occupationPercent(province);
  const reason = controllerDiff
    ? `${escapeHtml(countryName(controllerId))} 军事占领中`
    : '占领斜纹预览开启（测试）';
  return `
    <div class="pp-occupation${controllerDiff ? ' is-hostile' : ' is-test'}" role="alert">
      <div class="pp-occupation-head">
        <span class="pp-occupation-tag">${controllerDiff ? '军事占领中' : '斜纹预览'}</span>
        <span class="pp-occupation-who">${reason}</span>
        <span class="pp-occupation-progress">${progress.toFixed(0)}%</span>
      </div>
      <div class="pp-bar pp-bar-occupation">
        <i style="width:${progress.toFixed(1)}%"></i>
      </div>
    </div>`;
}

function phase2SectionHtml(province) {
  const id = provinceIdOf(province);
  const unlocked = phase2Enabled();
  const disabledAttr = unlocked ? '' : ' disabled';
  const ownControlled = isOwnControlled(province);
  const devProgress = devProgressPercent(province);
  const fort = fortLevelOf(province);
  const fortMaxed = fort >= 5;
  const occProgress = occupationPercent(province);
  const tag = unlocked ? 'Phase 2 交互' : 'Phase 2 预留';
  const note = unlocked
    ? (ownControlled
      ? '己方控制省：可投资发展度或修筑堡垒'
      : '非己方控制：可强攻占领以扩张前线')
    : 'Phase 2 解锁后开放省份开发与堡垒建设';

  const ownButtons = ownControlled ? `
        <button type="button" class="btn pp-btn" data-act="develop"${disabledAttr}
                data-province-id="${escapeHtml(id)}"
                title="投资省内发展度：经济 -1.5，进度满 100% 后发展度 +2.0">
          投资发展度（经济 -1.5）
        </button>
        <button type="button" class="btn pp-btn" data-act="fortify"${disabledAttr || (unlocked && fortMaxed) ? ' disabled' : ''}
                data-province-id="${escapeHtml(id)}"
                title="${fortMaxed ? `堡垒已达上限 ${fort} 级` : `修筑堡垒：经济 -2.0，当前 Lv.${fort} / 5`}">
          修筑堡垒（经济 -2.0）· Lv.${fort} / 5
        </button>` : `
        <button type="button" class="btn pp-btn" data-act="assault"${disabledAttr}
                data-province-id="${escapeHtml(id)}"
                title="强攻本省：每次推进围城进度，满 100% 后由我方军事控制">
          强攻占领
        </button>`;

  const progressLabel = ownControlled
    ? `开发投资进度 ${devProgress.toFixed(0)}%（满 100% 发展度 +2.0）`
    : `围城占领进度 ${occProgress.toFixed(0)}%`;
  const progressValue = ownControlled ? devProgress : occProgress;

  return `
    <div class="pp-phase2${unlocked ? ' is-unlocked' : ''}">
      <div class="pp-phase2-head">
        <span class="pp-phase2-tag">${escapeHtml(tag)}</span>
        <span class="pp-phase2-note">${escapeHtml(note)}</span>
      </div>
      <div class="pp-phase2-btns">${ownButtons}
      </div>
      <div class="pp-phase2-progress" title="${escapeHtml(progressLabel)}">
        <span class="pp-progress-label">${escapeHtml(progressLabel)}</span>
        <div class="pp-bar pp-bar-dev">
          <i style="width:${clamp(progressValue, 0, 100).toFixed(1)}%"></i>
        </div>
      </div>
    </div>`;
}

function panelHtml(province) {
  const id = provinceIdOf(province);
  const ownerId = String(province?.owner_id || '');
  const ownerIsPlayer = isPlayer(ownerId);
  const isCore = province?.is_core === true
    || (Array.isArray(province?.core_ids) && province.core_ids.includes(ownerId));
  const fort = clamp(num(province?.fort_level, 0), 0, 99);
  const unrest = clamp(num(province?.unrest, 0), 0, 100);
  const unrestToneClass = unrestTone(unrest);
  const testOn = testOccupationMap.get(id) === true;

  /* 三大核心指标共用同一软上限刻度，方便横向比较 */
  const manpower = Math.max(0, num(province?.manpower, 0));
  const production = Math.max(0, num(province?.production, 0));
  const development = Math.max(0, num(province?.development, 0));
  const scale = Math.max(100, manpower, production, development) * 1.0;
  const pct = (value) => (scale > 0 ? (value / scale) * 100 : 0);

  const diplomacyLabel = ownerIsPlayer ? '查看国家（展开内政面板）' : '开展外交';
  const dipAction = ownerIsPlayer ? 'domestic' : 'diplomacy';

  return `
    <header class="pp-head">
      <div class="pp-title-group">
        <h3 class="pp-name">${escapeHtml(province?.display_name || province?.name || id || '未知省份')}</h3>
        <div class="pp-tags">
          <span class="pp-tag pp-terrain">${escapeHtml(terrainLabel(province?.terrain))}</span>
          ${isCore ? '<span class="pp-tag pp-core">核心省</span>' : ''}
          ${isOccupied(province) ? '<span class="pp-tag pp-occupied-tag">军事占领中</span>' : ''}
        </div>
      </div>
      <button type="button" class="pp-close" data-act="close" aria-label="关闭省份详情">×</button>
    </header>
    ${ownershipRowHtml(province)}
    ${occupationBlockHtml(province)}
    <div class="pp-metrics">
      ${metricCardHtml('人力（Manpower）', manpower, pct(manpower), 'is-manpower')}
      ${metricCardHtml('生产力（Production）', production, pct(production), 'is-production')}
      ${metricCardHtml('发展度（Development）', development, pct(development), 'is-development')}
    </div>
    <div class="pp-extras">
      <span class="pp-fort" title="堡垒等级">堡垒等级 <b>${'★'.repeat(Math.min(5, fort)) || '—'}</b>${fort > 5 ? ` +${fort - 5}` : ''}</span>
      <span class="pp-unrest ${unrestToneClass}" title="地方动荡（0–100）">地方动荡 <b>${unrest.toFixed(0)}</b></span>
    </div>
    <div class="pp-actions">
      <button type="button" class="btn btn-primary pp-btn-diplomacy" data-act="${dipAction}"
              data-owner-id="${escapeHtml(ownerId)}"
              title="${ownerIsPlayer ? '展开左侧国家政务面板' : `与 ${countryName(ownerId)} 开展外交`}">
        ${escapeHtml(ownerIsPlayer ? '查看国家' : '开展外交 / 查看国家')}
      </button>
      <button type="button" class="pp-test-occupation${testOn ? ' is-on' : ''}" data-act="test-occupation"
              data-province-id="${escapeHtml(id)}"
              title="在本省即时切换 WebGL 双色斜纹占领预览（仅本地视觉测试）">
        ${testOn ? '关闭占领斜纹（测试）' : '预览占领斜纹（测试）'}
      </button>
    </div>
    ${phase2SectionHtml(province)}`;
}

/* ------------------------------------------------------------------ 渲染 */

export function renderProvincePanel() {
  if (!panelEl) return;
  const province = store.ui.selectedProvince;
  if (!province || store.game.gameOver || !store.game.eraId) {
    panelEl.hidden = true;
    panelEl.innerHTML = '';
    return;
  }
  panelEl.innerHTML = panelHtml(province);
  panelEl.hidden = false;
}

export function openProvincePanel(province) {
  if (!province || typeof province !== 'object') return;
  store.setUi({ selectedProvince: province });
  if (panelEl) {
    renderProvincePanel();
    panelEl.hidden = panelEl.innerHTML.trim() === '';
  }
}

export function closeProvincePanel() {
  if (store.ui.selectedProvince) store.setUi({ selectedProvince: null });
  if (panelEl) {
    panelEl.hidden = true;
    panelEl.innerHTML = '';
  }
}

/* ------------------------------------------------------------------ 行为 */

function applyTestOccupation(province) {
  const id = provinceIdOf(province);
  if (!id) return false;
  const next = testOccupationMap.get(id) !== true;
  testOccupationMap.set(id, next);
  try {
    window.__eraMap?.setTestOccupation?.(id, next);
  } catch {
    /* 地图尚未载入或接口缺失时仅记录本地开关，不阻断 UI */
  }
  return next;
}

function handlePanelClick(event) {
  const button = event.target.closest?.('[data-act]');
  if (!button || button.disabled) return;
  const province = store.ui.selectedProvince;
  if (!province) return;
  const action = button.dataset.act;
  const provinceId = provinceIdOf(province);
  const ownerId = String(province?.owner_id || '');

  if (action === 'close') {
    closeProvincePanel();
    return;
  }
  if (action === 'diplomacy') {
    if (typeof callbacks.onOpenDiplomacy === 'function' && ownerId && !isPlayer(ownerId)) {
      callbacks.onOpenDiplomacy(ownerId);
    } else {
      /* 玩家本国：展开左侧内政面板（dock domestic 页签） */
      store.setUi({ dockTab: 'domestic', dockCollapsed: false, hudHidden: false });
      document.dispatchEvent(new CustomEvent('dock:visible', { detail: { tab: 'domestic' } }));
    }
    return;
  }
  if (action === 'develop' && phase2Enabled() && isOwnControlled(province)) {
    callbacks.onDevelopInvest?.(provinceId);
    return;
  }
  if (action === 'fortify' && phase2Enabled() && isOwnControlled(province)) {
    callbacks.onFortify?.(provinceId);
    return;
  }
  if (action === 'assault' && phase2Enabled()) {
    /* 优先走 main.js 注入的回调；未注入时本地直接结算 */
    if (typeof callbacks.onAssault === 'function') {
      callbacks.onAssault(provinceId);
    } else {
      void runProvinceActionLocal(provinceId, 'assault', '强攻占领');
    }
    return;
  }
  if (action === 'test-occupation') {
    applyTestOccupation(province);
    callbacks.onToggleTestOccupation?.(provinceId);
    renderProvincePanel();
  }
}

/* ------------------------------------------------------------------ 绑定 */

export function bindProvincePanel(hooks = {}) {
  Object.assign(callbacks, {
    onOpenDiplomacy: hooks.onOpenDiplomacy || null,
    onDevelopInvest: hooks.onDevelopInvest || null,
    onFortify: hooks.onFortify || null,
    onToggleTestOccupation: hooks.onToggleTestOccupation || null,
    onAssault: hooks.onAssault || null,
  });

  if (bound) return () => { if (unsubscribeAll) unsubscribeAll(); };
  bound = true;

  if (!panelEl) {
    panelEl = document.createElement('aside');
    panelEl.id = 'province-panel';
    panelEl.className = 'province-panel';
    panelEl.setAttribute('aria-label', '省份详情');
    panelEl.hidden = true;
    $('#app')?.appendChild(panelEl);
  }

  panelEl.addEventListener('click', handlePanelClick);

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (store.ui.selectedProvince) closeProvincePanel();
  });

  const onEraOrOver = () => {
    testOccupationMap.clear();
    closeProvincePanel();
  };

  const unsubscribers = [
    subscribe(['ui.selectedProvince', 'mapStates', 'countries', 'provinceOverrides'], renderProvincePanel),
    subscribe(['eraId', 'gameOver'], onEraOrOver),
  ];
  unsubscribeAll = () => {
    for (const off of unsubscribers) off();
    unsubscribeAll = null;
  };

  renderProvincePanel();
  return unsubscribeAll;
}
