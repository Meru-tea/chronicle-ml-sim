/**
 * hud/shell.js — HUD 外壳：图层条 / 图例 / 底部坞页签 / 观图模式。
 *
 * 偏好全部落在 store.ui 并持久化到 localStorage（按 era 无关的全局偏好），
 * 刷新或切换时代后恢复；对局数据本身不落盘。
 */

import { escapeHtml, num, clamp, riskText, yearShort } from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { LAYER_MODES } from '../i18n.js';
import { store, subscribe, WARTIME_ACTIONS, availabilityFor } from '../state.js';
import { toast } from '../toast.js';

const $ = (selector) => document.querySelector(selector);

const TABS = ['domestic', 'regime', 'intel', 'xray'];
const VECTOR_ONLY_LAYERS = new Set(['manpower', 'terrain']);

let selectedWarCode = '';
let dispatchCollapsed = false;
let dispatchAutoTimer = null;

const STANCE_LABEL = {
  offensive: '正面强攻',
  flank: '侧翼穿插',
  defensive: '纵深固守',
  blockade: '破交封锁',
  balanced: '均衡布阵',
};

const QUICK_BAR_ACTIONS = new Set(['war_offensive', 'war_defensive', 'war_blockade']);

const DISPATCH_KIND = {
  war: { label: '宣战', tone: 'is-danger' },
  ultimatum: { label: '通牒', tone: 'is-danger' },
  coalition: { label: '包围网', tone: 'is-danger' },
  embargo: { label: '禁运', tone: 'is-warn' },
  annexation: { label: '吞并', tone: 'is-warn' },
  alliance: { label: '结盟', tone: 'is-ok' },
  peace: { label: '和约', tone: 'is-ok' },
};

function formatDriverTag(driver) {
  const raw = String(driver || '').trim();
  if (!raw) return '';
  if (/驱动/.test(raw)) return `[${raw}]`;
  if (/logistic/i.test(raw)) return '[Logistic 驱动]';
  if (/svm/i.test(raw)) return '[RBF SVM]';
  if (/kmeans/i.test(raw)) return '[KMeans]';
  if (/gmm/i.test(raw)) return '[GMM]';
  return `[${raw}]`;
}

function renderLayerButtons() {
  const box = $('#layer-buttons');
  if (!box) return;
  const active = store.ui.mapMode;
  box.innerHTML = LAYER_MODES.map((mode, index) => `
    <button type="button" class="layer-btn${mode.id === active ? ' is-active' : ''}"
            data-mode="${escapeHtml(mode.id)}" aria-pressed="${mode.id === active}"
            title="${escapeHtml(mode.hint)}（快捷键 ${index + 1}）">
      <span class="lb-key">${index + 1}</span>${escapeHtml(mode.label)}
    </button>`).join('');
}

function renderEngineToggle() {
  const button = $('#map-engine-toggle');
  if (!button) return;
  const isVector = store.ui.mapEngine !== 'leaflet';
  button.textContent = isVector ? '矢量地图' : '经典地图';
  button.classList.toggle('is-active', isVector);
  button.setAttribute('aria-pressed', String(isVector));
  button.title = isVector
    ? '当前：MapLibre 离线矢量引擎（点击切换 Leaflet 经典地图）'
    : '当前：Leaflet 经典地图引擎（点击切换 MapLibre 矢量地图）';
}

export function renderLegend() {
  const container = $('#map-legend');
  const toggle = $('#legend-toggle');
  if (!container || !toggle) return;
  toggle.setAttribute('aria-expanded', String(store.ui.legendOpen));
  container.hidden = !store.ui.legendOpen;

  const map = window.__eraMap;
  if (!map) {
    container.innerHTML = '<span class="empty-note">等待地图载入</span>';
    return;
  }
  const legend = map.getLegend() || {};
  const parts = [];
  if (legend.caption) {
    parts.push(`<div class="legend-caption"><span>${escapeHtml(legend.caption)}</span></div>`);
  }
  if (legend.gradient) {
    parts.push(`<div class="legend-gradient" style="background:linear-gradient(90deg,${legend.gradient.join(',')})"></div>`);
    if (legend.labels) {
      parts.push(`<div class="legend-caption"><span>${escapeHtml(legend.labels[0] ?? '')}</span>`
        + `<span>${escapeHtml(legend.labels[1] ?? '')}</span></div>`);
    }
  }
  for (const item of legend.items || []) {
    const cls = item.style ? ` line-${item.style}` : '';
    const style = item.style ? `border-top-color:${item.color};color:${item.color}` : `background:${item.color}`;
    parts.push(`<div class="legend-row"><span class="legend-swatch${cls}" style="${style}"></span>`
      + `<span>${escapeHtml(item.label)}</span></div>`);
  }
  container.innerHTML = parts.join('') || '<span class="empty-note">—</span>';
}

function applyDock() {
  const { dockTab, dockCollapsed, hudHidden } = store.ui;
  document.body.classList.toggle('dock-collapsed', dockCollapsed);
  document.body.classList.toggle('hud-hidden', hudHidden);

  for (const tab of TABS) {
    const button = document.querySelector(`.dock-tab[data-tab="${tab}"]`);
    const panel = document.querySelector(`.dock-panel[data-panel="${tab}"]`);
    const active = tab === dockTab;
    if (button) {
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
    }
    if (panel) {
      panel.classList.toggle('is-active', active);
      panel.hidden = !active;
    }
  }

  const isOpen = !dockCollapsed;
  const collapse = $('#dock-collapse');
  if (collapse) collapse.setAttribute('aria-expanded', String(isOpen));

  const brandToggle = $('#brand-toggle');
  if (brandToggle) {
    brandToggle.setAttribute('aria-expanded', String(isOpen));
    brandToggle.classList.toggle('is-dock-open', isOpen);
  }

  const restore = $('#hud-restore');
  if (restore) restore.hidden = !hudHidden;

  // 面板展开或切换页签后触发重绘，保证 ECharts 在左侧宽幅侧栏中按最新尺寸渲染。
  if (isOpen && !hudHidden) {
    window.requestAnimationFrame(() => {
      document.dispatchEvent(new CustomEvent('dock:visible', { detail: { tab: dockTab } }));
    });
  }
}

export function selectLayer(mode) {
  if (!LAYER_MODES.some((item) => item.id === mode)) return;
  if (store.ui.mapEngine === 'leaflet' && VECTOR_ONLY_LAYERS.has(mode)) {
    toast('人力分布 / 地形山影图层需要矢量地图引擎，请先切换到「矢量地图」。', 'warn', 4600);
    return;
  }
  store.setUi({ mapMode: mode });
  window.__eraMap?.setMode(mode);
  renderLegend();
}

export function selectDockTab(tab) {
  if (!TABS.includes(tab)) return;
  store.setUi({ dockTab: tab, dockCollapsed: false });
}

export function openDockTab(tab) {
  if (!TABS.includes(tab)) return;
  store.setUi({ dockTab: tab, dockCollapsed: false, hudHidden: false });
}

export function toggleDock() {
  store.setUi({ dockCollapsed: !store.ui.dockCollapsed });
}

export function toggleHud() {
  store.setUi({ hudHidden: !store.ui.hudHidden });
}

/* ---------------------------------------------------------- 战时指挥条 */

export function renderWartimeBar() {
  const bar = $('#wartime-bar');
  if (!bar) return;
  const { activeWars, eraId, gameOver, diplomacyPoints, nextLocked } = store.game;
  if (!eraId || gameOver || !Array.isArray(activeWars) || !activeWars.length) {
    bar.hidden = true;
    bar.innerHTML = '';
    selectedWarCode = '';
    return;
  }

  let war = activeWars.find((w) => String(w?.enemy_code || '') === selectedWarCode);
  if (!war) {
    war = activeWars[0];
    selectedWarCode = String(war?.enemy_code || '');
  }

  const code = String(war.enemy_code || '');
  const enemyName = war.enemy_name || code;
  const ws = clamp(num(war.warscore, 0), -100, 100);
  const frontline = clamp(num(war.frontline ?? war.warscore, 0), -100, 100);
  const enemySupply = clamp(num(war.enemy_supply, 80), 0, 100);
  const playerMorale = clamp(num(war.player_morale, 78), 0, 100);
  const turns = Math.max(1, Math.round(num(war.turns_at_war, 0)));
  const exhaustion = clamp(num(war.war_exhaustion, 0), 0, 100);
  const svmRate = war.svm_win_rate;
  const stance = String(war.stance || 'balanced').toLowerCase();
  const points = num(diplomacyPoints, 0);
  const busy = Boolean(store.ui.diplomacyBusy || nextLocked);
  const avail = availabilityFor(code);

  const fillStyle = ws >= 0
    ? `left:50%;width:${(ws / 2).toFixed(1)}%`
    : `right:50%;width:${(Math.abs(ws) / 2).toFixed(1)}%`;

  const exhTone = exhaustion >= 65 ? 'is-bad' : exhaustion >= 35 ? 'is-warn' : '';
  const tabsHtml = activeWars.length > 1
    ? `<div class="wb-tabs" role="tablist" aria-label="交战战线">${activeWars.map((item) => {
      const c = String(item.enemy_code || '');
      const active = c === code;
      return `<button type="button" class="wb-tab${active ? ' is-active' : ''}" data-war-select="${escapeHtml(c)}">`
        + `${escapeHtml(item.enemy_name || c)}</button>`;
    }).join('')}</div>`
    : '';

  const quickButtonsHtml = WARTIME_ACTIONS.filter((a) => QUICK_BAR_ACTIONS.has(a.id)).map((action) => {
    const isCurrent = Boolean(action.stance && action.stance === stance);
    const gated = Boolean(avail?.[action.id]?.allowed === false);
    const disabled = busy || gated || points < action.cost;
    return `
      <button type="button"
              class="wb-act${isCurrent ? ' is-active-stance' : ''}"
              data-war-action="${escapeHtml(action.id)}"
              data-war-code="${escapeHtml(code)}"
              title="${escapeHtml(action.hint)}（消耗 ${action.cost} 外交点）"
              ${disabled ? 'disabled' : ''}>
        ${escapeHtml(action.label)}
      </button>`;
  }).join('');

  const hqReady = ws >= 45 || ws <= -30;
  const buttonsHtml = `${quickButtonsHtml}
    <button type="button"
            class="wb-act is-peace${hqReady ? ' is-peace-ready' : ''}"
            data-war-open-hq="${escapeHtml(code)}"
            title="展开 EU4 战时司令部：7 项战术战略行动 + 勾选式和约条款谈判">
      司令部 / 和谈
    </button>`;

  bar.hidden = false;
  bar.innerHTML = `
    ${tabsHtml}
    <div class="wb-main">
      <button type="button" class="wb-enemy" data-war-open-hq="${escapeHtml(code)}" title="展开与${escapeHtml(enemyName)}的战时司令部与和约谈判">
        <span class="wb-flag">${renderFlagSvg(code, { size: 22, name: enemyName })}</span>
        <span class="wb-id">
          <strong class="wb-name">⚔ ${escapeHtml(enemyName)}</strong>
          <span class="wb-sub">第 ${turns} 回合 · <em class="wb-stance">${escapeHtml(STANCE_LABEL[stance] || '均衡布阵')}</em></span>
        </span>
      </button>

      <div class="wb-meter">
        <div class="wb-meter-head">
          <span class="wb-score ${ws >= 0 ? 'is-good' : 'is-bad'}">战分 ${ws >= 0 ? '+' : ''}${Math.round(ws)}%</span>
          <span class="wb-stat">前线 <b>${frontline >= 0 ? '+' : ''}${Math.round(frontline)}%</b></span>
          <span class="wb-stat">敌补给 <b>${Math.round(enemySupply)}%</b></span>
          <span class="wb-stat">士气 <b>${Math.round(playerMorale)}%</b></span>
          <span class="wb-stat">SVM <b>${escapeHtml(riskText(svmRate))}</b></span>
          <span class="wb-stat ${exhTone}">厌战 <b>${Math.round(exhaustion)}%</b></span>
        </div>
        <div class="warscore-bar" aria-label="战争分数 ${Math.round(ws)}%，+45% 可勾选割地条款">
          <span class="ws-fill ${ws >= 0 ? 'is-pos' : 'is-neg'}" style="${fillStyle}"></span>
          <i class="ws-concede" style="left:35%" title="-30% 割地求和线"></i>
          <i class="ws-zero" title="0% 均势线"></i>
          <i class="ws-win" style="left:72.5%" title="+45% 割地和约线"></i>
        </div>
      </div>

      <div class="wb-actions" role="group" aria-label="战时快捷指令">
        ${buttonsHtml}
      </div>
    </div>`;
}

/* ---------------------------------------------------------- 世界外交速报 */

export function renderDispatchFeed() {
  const feed = $('#dispatch-feed');
  if (!feed) return;
  const { worldDispatches, eraId, gameOver } = store.game;
  const list = Array.isArray(worldDispatches) ? worldDispatches.slice(0, 3) : [];
  if (!eraId || gameOver || !list.length) {
    feed.hidden = true;
    feed.innerHTML = '';
    clearTimeout(dispatchAutoTimer);
    return;
  }

  feed.hidden = false;
  if (dispatchCollapsed) {
    feed.innerHTML = `
      <button type="button" class="dispatch-collapsed-pill" data-dispatch-expand>
        <span>世界外交速报（${list.length}）</span>
        <span class="dcp-hint">展开</span>
      </button>`;
    return;
  }

  const cardsHtml = list.map((d) => {
    const km = DISPATCH_KIND[String(d.kind || '').toLowerCase()] || { label: '速报', tone: 'is-info' };
    const actor = d.actor_name || d.actor_code || '列强';
    const year = d.year === undefined || d.year === null ? '' : yearShort(d.year);
    const driverTag = formatDriverTag(d.model_driver);
    return `
      <article class="dispatch-card ${km.tone}" data-dispatch-id="${escapeHtml(d.id || '')}">
        <div class="dc-head">
          <span class="dc-flag">${d.actor_code ? renderFlagSvg(d.actor_code, { size: 18, name: actor }) : ''}</span>
          <span class="dc-actor">${escapeHtml(actor)}</span>
          <span class="dispatch-kind-tag ${km.tone}">${escapeHtml(km.label)}</span>
          ${driverTag ? `<span class="dispatch-driver-tag">${escapeHtml(driverTag)}</span>` : ''}
          ${year ? `<span class="dc-year">${escapeHtml(year)}</span>` : ''}
          <button type="button" class="dc-close" data-dispatch-dismiss="${escapeHtml(d.id || '')}" aria-label="关闭速报">×</button>
        </div>
        <div class="dc-title">${escapeHtml(d.title || '国际局势变动')}</div>
        ${d.detail ? `<p class="dc-detail">${escapeHtml(d.detail)}</p>` : ''}
      </article>`;
  }).join('');

  feed.innerHTML = `
    <div class="dispatch-bar-head">
      <span class="dbh-label">世界外交速报</span>
      <div class="dbh-btns">
        <button type="button" class="dbh-btn" data-dispatch-collapse>收起</button>
        <button type="button" class="dbh-btn" data-dispatch-clear>全部已读</button>
      </div>
    </div>
    <div class="dispatch-stack">${cardsHtml}</div>`;
}

function onDispatchesUpdated() {
  const list = store.game.worldDispatches;
  if (Array.isArray(list) && list.length) {
    dispatchCollapsed = false;
    clearTimeout(dispatchAutoTimer);
    dispatchAutoTimer = window.setTimeout(() => {
      if (Array.isArray(store.game.worldDispatches) && store.game.worldDispatches.length) {
        dispatchCollapsed = true;
        renderDispatchFeed();
      }
    }, 18000);
  }
  renderDispatchFeed();
}

export function bindShell() {
  $('#layer-buttons')?.addEventListener('click', (event) => {
    const button = event.target.closest('[data-mode]');
    if (button) selectLayer(button.dataset.mode);
  });

  $('#map-engine-toggle')?.addEventListener('click', async () => {
    const button = $('#map-engine-toggle');
    if (button) button.disabled = true;
    const next = store.ui.mapEngine === 'leaflet' ? 'maplibre' : 'leaflet';
    try {
      const { switchMapEngine } = await import('../game.js');
      await switchMapEngine(next);
    } finally {
      if (button) button.disabled = false;
      renderEngineToggle();
      renderLegend();
    }
  });

  $('#legend-toggle')?.addEventListener('click', () => {
    store.setUi({ legendOpen: !store.ui.legendOpen });
  });

  document.querySelector('.dock-tabs')?.addEventListener('click', (event) => {
    const tab = event.target.closest('.dock-tab');
    if (tab) selectDockTab(tab.dataset.tab);
  });

  $('#brand-toggle')?.addEventListener('click', () => toggleDock());
  $('#dock-collapse')?.addEventListener('click', () => toggleDock());
  $('#dock-edge-pull')?.addEventListener('click', () => {
    if (store.ui.dockCollapsed) toggleDock();
  });

  $('#dock')?.addEventListener('transitionend', (event) => {
    if (event.target !== event.currentTarget || event.propertyName !== 'transform') return;
    if (!store.ui.dockCollapsed && !store.ui.hudHidden) {
      document.dispatchEvent(new CustomEvent('dock:visible', { detail: { tab: store.ui.dockTab } }));
    }
    window.dispatchEvent(new CustomEvent('dock:settled', { detail: { collapsed: store.ui.dockCollapsed } }));
  });

  document.querySelector('.dock-tabs')?.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
    const index = TABS.indexOf(store.ui.dockTab);
    const next = event.key === 'ArrowRight'
      ? TABS[(index + 1) % TABS.length]
      : TABS[(index - 1 + TABS.length) % TABS.length];
    event.preventDefault();
    selectDockTab(next);
    document.querySelector(`.dock-tab[data-tab="${next}"]`)?.focus({ preventScroll: true });
  });

  $('#hud-restore')?.addEventListener('click', () => store.setUi({ hudHidden: false }));

  $('#wartime-bar')?.addEventListener('click', async (event) => {
    const tab = event.target.closest('[data-war-select]');
    if (tab) {
      selectedWarCode = tab.dataset.warSelect || '';
      renderWartimeBar();
      return;
    }
    const hqBtn = event.target.closest('[data-war-open-hq]');
    if (hqBtn) {
      const { openWarHqModal } = await import('./diplomacy.js');
      openWarHqModal(hqBtn.dataset.warOpenHq);
      return;
    }
    const openBtn = event.target.closest('[data-war-open]');
    if (openBtn) {
      const { openDiplomacyCard } = await import('./diplomacy.js');
      openDiplomacyCard(openBtn.dataset.warOpen);
      return;
    }
    const actBtn = event.target.closest('[data-war-action]');
    if (actBtn && !actBtn.disabled) {
      const { performDiplomacy } = await import('./diplomacy.js');
      void performDiplomacy(actBtn.dataset.warCode, actBtn.dataset.warAction, null);
    }
  });

  $('#dispatch-feed')?.addEventListener('click', (event) => {
    const dismiss = event.target.closest('[data-dispatch-dismiss]');
    if (dismiss) {
      store.dismissDispatch(dismiss.dataset.dispatchDismiss);
      return;
    }
    if (event.target.closest('[data-dispatch-clear]')) {
      store.dismissDispatch('');
      return;
    }
    if (event.target.closest('[data-dispatch-collapse]')) {
      dispatchCollapsed = true;
      clearTimeout(dispatchAutoTimer);
      renderDispatchFeed();
      return;
    }
    if (event.target.closest('[data-dispatch-expand]')) {
      dispatchCollapsed = false;
      renderDispatchFeed();
    }
  });

  subscribe(['ui.dockTab', 'ui.dockCollapsed', 'ui.hudHidden'], applyDock);
  subscribe(['ui.mapMode'], renderLayerButtons);
  subscribe(['ui.mapEngine'], renderEngineToggle);
  subscribe(['ui.legendOpen'], renderLegend);
  subscribe(['mapStates', 'eraId', 'activeWars', 'territoryOverrides'], renderLegend);
  subscribe(
    ['activeWars', 'diplomacyPoints', 'diplomacyAvailability', 'nextLocked', 'gameOver', 'eraId', 'ui.diplomacyBusy'],
    renderWartimeBar,
  );
  subscribe(['worldDispatches', 'eraId', 'gameOver'], onDispatchesUpdated);

  renderLayerButtons();
  renderEngineToggle();
  applyDock();
  renderWartimeBar();
  renderDispatchFeed();
}
