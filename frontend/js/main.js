/**
 * main.js — 入口：装配地图、HUD、覆盖层，绑定快捷键与刷新保护。
 *
 * 快捷键：空格 / 回车 = 推进回合；1–5 = 地图图层；Tab = 观图模式；
 * B = 折叠 / 展开底部坞；G = 模型图鉴；Esc = 关闭浮层（事件卡除外）。
 * Tab 被接管后原生焦点遍历失效，因此另设 F6 在三个 HUD 区块间循环。
 */

import { onApiError } from './api.js';
import { store, restoreUi, subscribe } from './state.js';
import { toast } from './toast.js';
import { loadFlagManifest } from './flags.js';
import { LAYER_MODES } from './i18n.js';
import {
  ensureMapEngine,
  nextTurn,
  schedulePreview,
  loadEraCatalog,
  probeActiveGame,
} from './game.js';
import { bindTopbar, renderTopbar } from './hud/topbar.js';
import {
  bindDomestic,
  renderSliders,
  renderBudget,
  renderProjected,
  renderMiniChart,
  renderStabilityReputation,
} from './hud/domestic.js';
import {
  bindIntel,
  renderSummary,
  renderNeighbors,
  renderEventLog,
} from './hud/intel.js';
import { bindXray, renderXrayLive, renderXrayState } from './hud/xray.js';
import { bindRegime } from './hud/regime.js';
import {
  bindShell,
  selectLayer,
  toggleDock,
  toggleHud,
  renderLegend,
} from './hud/shell.js';
import { openDiplomacyCard } from './hud/diplomacy.js';
import { openEventCard, loadEventArt } from './hud/event.js';
import { openGuide } from './hud/guide.js';
import { openMainMenu } from './hud/menu.js';
import { startTutorial, isTutorialActive } from './hud/tutorial.js';
import { isOverlayOpen, topOverlayId } from './overlay.js';
import { resizeAllCharts } from './charts.js';

const HUD_REGIONS = ['#topbar', '#layer-bar', '#dock'];

async function ensureMap() {
  const map = await ensureMapEngine({
    engine: store.ui.mapEngine,
    onSelectCountry: (code) => openDiplomacyCard(code),
    onSelectProvince: (province) => store.setUi({
      selectedProvince: province?.province_id || province?.id || province || null,
    }),
  });
  if (!map) toast('地图引擎不可用，请确认本地 vendor 资源完整。', 'error', 6000);
  return map;
}

function bindKeyboard() {
  document.addEventListener('keydown', (event) => {
    if (event.defaultPrevented) return;
    // Esc 由 overlay.js 统一处理。
    if (event.key === 'Escape') return;

    const tag = (event.target && event.target.tagName) || '';
    const inField = /INPUT|TEXTAREA|SELECT/.test(tag);

    if (event.key === 'F6') {
      event.preventDefault();
      const current = HUD_REGIONS.findIndex(
        (selector) => document.querySelector(selector)?.contains(document.activeElement),
      );
      const next = HUD_REGIONS[(current + 1 + HUD_REGIONS.length) % HUD_REGIONS.length];
      const region = document.querySelector(next);
      const focusable = region?.querySelector('button:not([disabled]), [tabindex]:not([tabindex="-1"])');
      (focusable || region)?.focus?.({ preventScroll: true });
      return;
    }

    if (isOverlayOpen() || isTutorialActive()) return;

    if (event.key === 'Tab' && !inField) {
      event.preventDefault();
      toggleHud();
      return;
    }
    if (event.key === 'b' || event.key === 'B') {
      event.preventDefault();
      toggleDock();
      return;
    }
    if (event.key === 'g' || event.key === 'G') {
      event.preventDefault();
      void openGuide();
      return;
    }
    if ((event.key === ' ' || event.key === 'Enter') && !inField && tag !== 'BUTTON') {
      event.preventDefault();
      void nextTurn();
      return;
    }
    if (/^[1-7]$/.test(event.key) && !inField) {
      event.preventDefault();
      const mode = LAYER_MODES[Number(event.key) - 1];
      if (mode) selectLayer(mode.id);
    }
  });
}

/** 外交卡跟随地图移动 / 视口变化重新锚定到目标国（复用 diplomacy.js 的夹取逻辑）。 */
async function reanchorDiplomacyCard() {
  if (topOverlayId() !== 'diplomacy') return;
  const { reanchor } = await import('./hud/diplomacy.js');
  reanchor();
}

function bindLifecycle(map) {
  // 刷新保护：只有「已推进过回合且未终局」时拦截，避免误关白丢一局。
  window.addEventListener('beforeunload', (event) => {
    const { game } = store;
    if (!game.eraId || game.gameOver || game.currentTurn <= 1) return;
    event.preventDefault();
    event.returnValue = '';
  });

  window.addEventListener('resize', () => {
    clearTimeout(window.__resizeTimer);
    window.__resizeTimer = window.setTimeout(() => {
      window.__eraMap?.invalidateSize();
      resizeAllCharts();
      reanchorDiplomacyCard();
    }, 140);
  });

  // 绑定 move 重锚定：引擎切换后 window.__eraMap 是新实例，需要重新挂载。
  const attachedMaps = new WeakSet();
  const attachMapEvents = (instance) => {
    const target = instance?.map;
    if (!target || typeof target.on !== 'function' || attachedMaps.has(target)) return;
    attachedMaps.add(target);
    target.on('move', reanchorDiplomacyCard);
  };
  attachMapEvents(map || window.__eraMap);
  subscribe(['ui.mapEngine'], () => {
    window.setTimeout(() => attachMapEvents(window.__eraMap), 0);
  });

  window.addEventListener('dock:settled', () => {
    resizeAllCharts();
    reanchorDiplomacyCard();
  });
}

function bindSubscriptions() {
  // 政策条变化 → 300ms 防抖推演（/api/turn/preview 实测约 27ms，可近乎实时）。
  subscribe(['sliders'], () => schedulePreview());
  subscribe(['xray'], renderXrayState);
  subscribe(['preview'], renderXrayLive);
}

async function boot() {
  restoreUi();
  onApiError((error, context) => {
    // 开局失败在主菜单就地显示；其余走 toast。
    if (store.ui.startingEra) return;
    toast(`${context || '请求'}失败：${error.message}`, 'error', 5600);
  });

  const map = await ensureMap();
  bindTopbar({
    onAdvance: () => void nextTurn(),
    onOpenGuide: () => void openGuide(),
    onOpenTutorial: () => void startTutorial(),
    onOpenMenu: () => openMainMenu('main'),
  });
  bindDomestic();
  bindIntel({
    onSelectCountry: (code) => openDiplomacyCard(code),
    onReopenEvent: () => openEventCard(),
  });
  bindXray();
  bindRegime();
  bindShell();
  bindKeyboard();
  bindLifecycle(map);
  bindSubscriptions();

  renderTopbar();
  renderSliders();
  renderBudget();
  renderProjected();
  renderMiniChart();
  renderStabilityReputation();
  renderSummary();
  renderNeighbors();
  renderEventLog();
  renderLegend();

  await Promise.all([loadFlagManifest(), loadEventArt(), loadEraCatalog()]);

  // 探测后端是否已有未完成对局：若有只提示，不自动载入（避免覆盖后端单进程对局）。
  const hasActive = await probeActiveGame();
  openMainMenu('main');
  if (hasActive) {
    toast('检测到后端仍有未完成的对局。选择剧本会覆盖它；关闭页面可保留。', 'warn', 7000);
  }

  map?.invalidateSize();
  store.setGame({ booted: true });
}

void boot();
