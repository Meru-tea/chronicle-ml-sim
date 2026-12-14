/**
 * main.js — 入口：装配地图、HUD、覆盖层，绑定快捷键与刷新保护。
 *
 * 快捷键：空格 / 回车 = 推进回合；1–8 = 地图图层；Tab = 观图模式；
 * B = 折叠 / 展开底部坞；G = 模型图鉴；Esc = 关闭浮层（事件卡除外）。
 * Tab 被接管后原生焦点遍历失效，因此另设 F6 在三个 HUD 区块间循环。
 */

import { api, onApiError } from './api.js';
import { store, restoreUi, subscribe, isEngineBusy } from './state.js';
import { toast } from './toast.js';
import { EraMap } from './map.js';
import { loadFlagManifest } from './flags.js';
import { LAYER_MODES } from './i18n.js';
import {
  setMapInstance,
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
  renderMilitaryOverview,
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
import { openDiplomacyCard, bindDiplomacyPanel } from './hud/diplomacy.js';
import {
  bindProvincePanel,
  openProvincePanel,
  closeProvincePanel,
  isProvinceFloatOpen,
} from './hud/province.js';
import { bindSubjectsPanel } from './hud/subjects.js';
import { bindPeacePanel } from './hud/peace.js';
import {
  hasDockPage,
  pushDockPage,
  popDockPage,
  currentDockPage,
} from './hud/docknav.js';
import { openEventCard, loadEventArt } from './hud/event.js';
import { openGuide } from './hud/guide.js';
import { openMainMenu } from './hud/menu.js';
import { startTutorial, isTutorialActive } from './hud/tutorial.js';
import { isOverlayOpen, topOverlayId } from './overlay.js';
import { resizeAllCharts } from './charts.js';

const HUD_REGIONS = ['#topbar', '#layer-bar', '#dock'];

/** 打开某国左栏外交子页（country）；F2 未注册时回退到旧外交卡 overlay。 */
function openCountryDockPage(code) {
  if (!code) return;
  if (hasDockPage('country')) {
    pushDockPage('country', { code: String(code).toUpperCase() });
    return;
  }
  void openDiplomacyCard(code);
}

function ensureMap() {
  const map = new EraMap('map', {
    onSelectCountry: (code) => openCountryDockPage(code),
    onSelectProvince: (province) => openProvincePanel(province),
    onContextProvince: (province, payload) => {
      /* 右键省份 → 该省归属国的外交子页 */
      const code = payload?.ownerCode || province?.owner_id;
      if (code) openCountryDockPage(code);
    },
  });
  setMapInstance(map);
  return map;
}

function phase2Enabled() {
  if (store.game.featureFlags?.phase2_enabled === true) return true;
  return store.game.eraMeta?.feature_flags?.phase2_enabled === true;
}

/** 省份建设 / 行动：Phase 2 预留接口，未解锁时只提示不请求。 */
async function runProvinceAction(provinceId, action, label) {
  if (!provinceId) return;
  if (!phase2Enabled()) {
    toast(`${label}：Phase 2 预留功能，解锁后开放。`, 'warn', 4200);
    return;
  }
  if (isEngineBusy()) {
    toast('回合结算中，请稍候再执行省份行动。', 'warn', 3600);
    return;
  }
  try {
    const data = await api.provinceAct(provinceId, action);
    const gamePatch = {};
    if (data?.province_overrides && typeof data.province_overrides === 'object') {
      gamePatch.provinceOverrides = data.province_overrides;
    }
    if (data?.countries && typeof data.countries === 'object') {
      gamePatch.countries = data.countries;
    }
    if (Object.keys(gamePatch).length) store.setGame(gamePatch);

    const province = data?.province && typeof data.province === 'object' ? data.province : null;
    if (province) {
      const current = store.ui.selectedProvince;
      if (current && String(current.province_id ?? current.id) === String(provinceId)) {
        store.setUi({ selectedProvince: { ...current, ...province } });
      }
      const map = window.__eraMap;
      const target = map?.getProvince?.(provinceId);
      if (target) Object.assign(target, province);
    }

    window.__eraMap?.setStates(store.game.mapStates, store.game.playerCode, store.game.neighbors, {
      territoryOverrides: store.game.territoryOverrides,
      activeWars: store.game.activeWars,
      countries: store.game.countries,
      provinceOverrides: store.game.provinceOverrides,
    });
    if (data?.message) toast(String(data.message), 'ok', 4200);
  } catch {
    /* api.js 已统一提示 */
  }
}

/** 省份浮卡：测试占领斜纹预览（仅本地视觉验证，不写后端）。 */
function toggleProvinceTestOccupation(provinceId) {
  const map = window.__eraMap;
  if (!map?.setTestOccupation || !provinceId) return;
  /* province.js 已先行切换过一次；此处按地图当前状态补一个可读的占领国代码。 */
  const on = Boolean(map.lut?.testOccupations?.get?.(String(provinceId)));
  store.setUi({ testOccupationMode: on });
  if (!on) return;
  const province = map.getProvince?.(provinceId) || store.ui.selectedProvince || {};
  const owner = String(province.owner_id || '').toUpperCase();
  const player = String(store.game.playerCode || '').toUpperCase();
  const rival = (store.game.neighbors || [])
    .map((item) => String(item?.code || '').toUpperCase())
    .find((code) => code && code !== owner);
  const occupier = owner && owner !== player ? (player || rival || 'DEMO') : (rival || 'DEMO');
  map.setTestOccupation(provinceId, occupier);
}

function bindKeyboard() {
  document.addEventListener('keydown', (event) => {
    if (event.defaultPrevented) return;
    // Esc：无 overlay 时先关右下省份浮卡，再退左栏子页；浮层由 overlay.js 关闭。
    if (event.key === 'Escape') {
      if (isOverlayOpen()) return;
      if (isProvinceFloatOpen()) {
        event.preventDefault();
        closeProvincePanel();
        return;
      }
      if (currentDockPage()) {
        event.preventDefault();
        popDockPage();
      }
      return;
    }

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
    if ((event.key === 'b' || event.key === 'B') && !inField && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault();
      toggleDock();
      return;
    }
    if ((event.key === 'g' || event.key === 'G') && !inField && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault();
      void openGuide();
      return;
    }
    if ((event.key === ' ' || event.key === 'Enter') && !inField && tag !== 'BUTTON') {
      event.preventDefault();
      void nextTurn();
      return;
    }
    if (/^[1-8]$/.test(event.key) && !inField) {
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

  map?.map?.on?.('move', reanchorDiplomacyCard);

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

  const map = ensureMap();
  bindTopbar({
    onAdvance: () => {
      if (store.game.gameOver) {
        void import('./hud/endreport.js').then(({ openEndReport }) => openEndReport());
        return;
      }
      void nextTurn();
    },
    onOpenGuide: () => void openGuide(),
    onOpenTutorial: () => void startTutorial(),
    onOpenMenu: () => openMainMenu('main'),
    onReopenEvent: () => openEventCard(),
  });
  bindDomestic();
  bindIntel({
    onSelectCountry: (code) => openCountryDockPage(code),
    onReopenEvent: () => openEventCard(),
  });
  bindXray();
  bindRegime();
  bindShell();
  bindProvincePanel({
    onOpenCountry: (code) => openCountryDockPage(code),
    onDevelopInvest: (provinceId) => void runProvinceAction(provinceId, 'develop_invest', '发展投资'),
    onFortify: (provinceId) => void runProvinceAction(provinceId, 'fortify', '修筑堡垒'),
    onToggleTestOccupation: (provinceId) => toggleProvinceTestOccupation(provinceId),
  });
  bindDiplomacyPanel();   // F2：国家外交子页数据订阅（注册在 diplomacy.js 模块加载时）
  bindSubjectsPanel();    // F2：属国 / 殖民地子页订阅（注册在 subjects.js 模块加载时）
  bindPeacePanel();       // F2：和谈子页订阅（注册在 peace.js 模块加载时）
  bindKeyboard();
  bindLifecycle(map);
  bindSubscriptions();

  renderTopbar();
  renderSliders();
  renderBudget();
  renderProjected();
  renderMiniChart();
  renderStabilityReputation();
  renderMilitaryOverview();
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
