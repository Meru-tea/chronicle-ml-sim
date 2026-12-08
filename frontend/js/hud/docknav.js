/**
 * hud/docknav.js — 左侧政务坞两级导航骨架（顶层页签 + 钻取子页 + 面包屑返回）。
 *
 * 设计要点（见 docs/REDESIGN_CONTRACT_v3.md §7.1）：
 *  - 顶层 6 个页签由 `DOCK_TABS` 唯一定义；shell.js 只读取它，不再硬编码页签数组。
 *  - 子页通过 `registerDockPage({id, tab, title, render, onClick, onBack, wide})` 注册；
 *    省份页（本片交付）与国家外交 / 属国 / 殖民地 / 和谈页（F2）共用同一套机制。
 *  - 路由栈 `ui.dockStack` 是 `[{id, title, tab, wide, params}]`，`params` 只存在于内存，
 *    刷新 / 换局后回顶层（`ui.dockSub` 与 `ui.dockStack` 均在 NON_PERSISTED_UI 中）。
 *  - 未注册的子页 id 会回退到 FALLBACK_TABS 指定的顶层页签，绝不出现空白面板。
 *
 * 本模块只依赖 state.js（单向依赖：shell → docknav），避免与 shell 形成循环导入。
 */

import { escapeHtml } from '../format.js';
import { store } from '../state.js';

/** 顶层 6 项：内政 / 政体 / 外交 / 军事 / 情报 / 透视。 */
export const DOCK_TABS = Object.freeze([
  { id: 'domestic', label: '内政', hint: '预算与政策' },
  { id: 'regime', label: '政体', hint: '制度与决议' },
  { id: 'diplomacy', label: '外交', hint: '邦交与战和' },
  { id: 'military', label: '军事', hint: '战力与战线' },
  { id: 'intel', label: '情报', hint: '邻国与编年' },
  { id: 'xray', label: '透视', hint: '模型与归因' },
]);

export const DOCK_TAB_IDS = Object.freeze(DOCK_TABS.map((tab) => tab.id));

/** 子页 id → 未注册时回退的顶层页签。 */
const FALLBACK_TABS = Object.freeze({
  country: 'diplomacy',
  peace: 'diplomacy',
  subjects: 'diplomacy',
  colony: 'domestic',
  province: 'domestic',
});

export function isDockTab(tab) {
  return DOCK_TABS.some((item) => item.id === tab);
}

/* ------------------------------------------------------------ 页注册表 */

/** id → 规范化后的页描述符。 */
const pages = new Map();

/**
 * 注册一个可直接挂进左栏的子页。
 * @param {{id:string, tab?:string, title?:string, wide?:boolean,
 *          render?:(host:HTMLElement, params:any)=>string|void,
 *          onClick?:(event:MouseEvent, params:any)=>void,
 *          onBack?:()=>void}} page
 */
export function registerDockPage(page) {
  const id = String(page?.id || '').trim();
  if (!id) return null;
  const registered = {
    id,
    tab: isDockTab(page.tab) ? page.tab : 'domestic',
    title: String(page.title || id),
    wide: page.wide === true,
    render: typeof page.render === 'function' ? page.render : null,
    onClick: typeof page.onClick === 'function' ? page.onClick : null,
    onBack: typeof page.onBack === 'function' ? page.onBack : null,
  };
  pages.set(id, registered);
  return registered;
}

export function getDockPage(id) {
  return pages.get(String(id || '')) || null;
}

export function hasDockPage(id) {
  return pages.has(String(id || ''));
}

/* ------------------------------------------------------------ 路由栈 */

function readStack() {
  const raw = store.ui?.dockStack;
  return Array.isArray(raw) ? raw : [];
}

function entryFor(id, params) {
  const page = pages.get(String(id));
  if (!page) return null;
  return {
    id: page.id,
    title: page.title,
    tab: page.tab,
    wide: page.wide,
    params: params === undefined ? null : params,
  };
}

function commit(stack, extra = {}) {
  const top = stack.length ? stack[stack.length - 1] : null;
  const tab = extra.dockTab || store.ui.dockTab;
  store.setUi({
    ...extra,
    dockStack: stack,
    dockSub: top ? top.id : null,
    dockWide: top ? top.wide === true : tab === 'diplomacy',
  });
  return top;
}

/** 未注册子页的安全回退：切到约定的顶层页签并留在顶层。 */
function fallbackOpen(id) {
  const tab = FALLBACK_TABS[String(id)] || 'diplomacy';
  commit([], { dockTab: tab, dockCollapsed: false, hudHidden: false });
  return false;
}

/**
 * 打开子页并把路由栈重置为单层（从顶层直接进入某个子页时使用）。
 * @returns {boolean} 是否成功进入已注册的子页
 */
export function openDockPage(id, params = null) {
  const page = pages.get(String(id));
  if (!page) return fallbackOpen(id);
  commit([entryFor(id, params)], {
    dockTab: page.tab,
    dockCollapsed: false,
    hudHidden: false,
  });
  return true;
}

/**
 * 在当前子页之上压入一个新子页（省份页 → 国家外交页这类钻取）。
 * 若目标 id 与栈顶相同则替换栈顶，避免反复点击同页无限堆栈。
 * @returns {boolean} 是否成功进入已注册的子页
 */
export function pushDockPage(id, params = null) {
  const page = pages.get(String(id));
  if (!page) return fallbackOpen(id);
  const stack = readStack().slice();
  const entry = entryFor(id, params);
  if (stack.length && stack[stack.length - 1].id === page.id) stack[stack.length - 1] = entry;
  else stack.push(entry);
  commit(stack, { dockTab: page.tab, dockCollapsed: false, hudHidden: false });
  return true;
}

/** 返回上一层；栈空时留在当前顶层页签。 */
export function popDockPage() {
  const stack = readStack();
  if (!stack.length) return false;
  const leaving = stack[stack.length - 1];
  commit(stack.slice(0, -1), { dockCollapsed: false });
  pages.get(leaving.id)?.onBack?.();
  return true;
}

/** 面包屑点击：截断到第 index 层（0 基）。 */
export function trimDockStack(index) {
  const stack = readStack();
  const depth = Number(index);
  if (!Number.isFinite(depth) || depth < 0) return false;
  if (depth >= stack.length - 1) return false;
  commit(stack.slice(0, depth + 1), { dockCollapsed: false });
  return true;
}

/** 顶层页签切换 / 换局时清空钻取栈。 */
export function clearDockPages() {
  if (!readStack().length && store.ui.dockSub === null) return false;
  commit([], {});
  return true;
}

/** 当前子页描述符（含 params）；处于顶层时返回 null。 */
export function currentDockPage() {
  const stack = readStack();
  const top = stack[stack.length - 1];
  if (!top) return null;
  const page = pages.get(top.id);
  if (!page) return null;
  return { ...page, title: top.title || page.title, params: top.params ?? null };
}

/* ------------------------------------------------------------ 挂载 */

let lastPainted = { id: null, params: undefined };

function backBarHtml(page) {
  const stack = readStack();
  const crumbs = stack.map((entry, index) => {
    const isCurrent = index === stack.length - 1;
    const label = escapeHtml(entry.title || entry.id || '');
    return `<button type="button" class="dock-crumb${isCurrent ? ' is-current' : ''}"`
      + ` data-dock-crumb="${index}"${isCurrent ? ' aria-current="page"' : ''}`
      + ` title="回到「${label}」">${label}</button>`;
  }).join('<span class="dock-crumb-sep" aria-hidden="true">›</span>');

  return `
    <button type="button" class="dock-back-btn" data-dock-back title="返回上一级（Esc）">
      <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
        <path d="M10 3L5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.7"
              stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <span>返回</span>
    </button>
    <nav class="dock-crumbs" aria-label="左栏路径">${crumbs}</nav>
    <span class="dock-sub-hint">${escapeHtml(page.title || '')}</span>`;
}

/**
 * 把当前子页画进 `#dock-subview`，并同步 `#dock-back` 返回条。
 * 由 shell.js 的 applyDock() 调用；参数对象未变化时跳过重绘（避免抢焦点）。
 */
export function renderDockSubView() {
  if (typeof document === 'undefined') return null;
  const host = document.querySelector('#dock-subview');
  const back = document.querySelector('#dock-back');
  const page = currentDockPage();

  if (back) {
    back.hidden = !page;
    back.innerHTML = page ? backBarHtml(page) : '';
  }
  if (!host) return page;

  if (!page) {
    if (!host.hidden) host.hidden = true;
    if (host.innerHTML) host.innerHTML = '';
    lastPainted = { id: null, params: undefined };
    return null;
  }

  host.hidden = false;
  if (lastPainted.id === page.id && lastPainted.params === page.params && host.childElementCount) {
    return page;
  }
  lastPainted = { id: page.id, params: page.params };
  host.innerHTML = '';
  const out = page.render ? page.render(host, page.params) : null;
  if (typeof out === 'string' && !host.childElementCount) host.innerHTML = out;
  return page;
}

/** 数据变化后强制重绘当前子页（render 结果依赖 store 时由页模块调用）。 */
export function refreshDockPage() {
  lastPainted = { id: null, params: undefined };
  return renderDockSubView();
}

/**
 * 绑定返回键 / 面包屑 / 子页内事件委派。`root` 默认 document。
 * @returns {() => void} 解绑函数
 */
export function bindDockNav(root = typeof document === 'undefined' ? null : document) {
  if (!root?.addEventListener) return () => {};
  const onClick = (event) => {
    const target = event.target;
    if (!target?.closest) return;
    if (target.closest('[data-dock-back]')) {
      event.preventDefault();
      popDockPage();
      return;
    }
    const crumb = target.closest('[data-dock-crumb]');
    if (crumb) {
      event.preventDefault();
      trimDockStack(Number.parseInt(crumb.dataset.dockCrumb, 10));
      return;
    }
    const host = document.querySelector('#dock-subview');
    if (!host || !host.contains(target)) return;
    const page = currentDockPage();
    page?.onClick?.(event, page.params);
  };
  root.addEventListener('click', onClick);
  return () => root.removeEventListener('click', onClick);
}
