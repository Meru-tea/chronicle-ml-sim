/**
 * hud/shell.js — HUD 外壳：图层条 / 图例 / 底部坞页签 / 观图模式。
 *
 * 偏好全部落在 store.ui 并持久化到 localStorage（按 era 无关的全局偏好），
 * 刷新或切换时代后恢复；对局数据本身不落盘。
 */

import { escapeHtml } from '../format.js';
import { LAYER_MODES } from '../i18n.js';
import { store, subscribe } from '../state.js';

const $ = (selector) => document.querySelector(selector);

const TABS = ['domestic', 'intel', 'xray'];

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

  const collapse = $('#dock-collapse');
  if (collapse) collapse.setAttribute('aria-expanded', String(!dockCollapsed));

  const restore = $('#hud-restore');
  if (restore) restore.hidden = !hudHidden;

  // 隐藏态下面板无尺寸，图表无法初始化；可见后必须重绘一次。
  if (!dockCollapsed && !hudHidden) {
    window.requestAnimationFrame(() => {
      document.dispatchEvent(new CustomEvent('dock:visible', { detail: { tab: dockTab } }));
    });
  }
}

export function selectLayer(mode) {
  if (!LAYER_MODES.some((item) => item.id === mode)) return;
  store.setUi({ mapMode: mode });
  window.__eraMap?.setMode(mode);
  renderLegend();
}

export function selectDockTab(tab) {
  if (!TABS.includes(tab)) return;
  store.setUi({ dockTab: tab, dockCollapsed: false });
}

export function toggleDock() {
  store.setUi({ dockCollapsed: !store.ui.dockCollapsed });
}

export function toggleHud() {
  store.setUi({ hudHidden: !store.ui.hudHidden });
}

export function bindShell() {
  $('#layer-buttons')?.addEventListener('click', (event) => {
    const button = event.target.closest('[data-mode]');
    if (button) selectLayer(button.dataset.mode);
  });

  $('#legend-toggle')?.addEventListener('click', () => {
    store.setUi({ legendOpen: !store.ui.legendOpen });
  });

  document.querySelector('.dock-tabs')?.addEventListener('click', (event) => {
    const tab = event.target.closest('.dock-tab');
    if (tab) {
      selectDockTab(tab.dataset.tab);
      return;
    }
    if (event.target.closest('#dock-collapse')) toggleDock();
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

  subscribe(['ui.dockTab', 'ui.dockCollapsed', 'ui.hudHidden'], applyDock);
  subscribe(['ui.mapMode'], renderLayerButtons);
  subscribe(['ui.legendOpen'], renderLegend);
  subscribe(['mapStates', 'eraId'], renderLegend);

  renderLayerButtons();
  applyDock();
}
