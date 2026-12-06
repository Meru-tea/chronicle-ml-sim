/**
 * overlay.js — 覆盖层管理：一次只开一个浮层，负责焦点陷阱、Esc 关闭、
 * 滚动锁定与「强制抉择」锁定（事件卡不可关闭）。
 *
 * 页面永不出现整页滚动条：覆盖层自身绝对定位，滚动只发生在 .overlay-scroll。
 */

const root = () => document.getElementById('overlay-root');

let stack = [];
let lastFocused = null;
let keyHandler = null;

const FOCUSABLE = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(',');

function focusables(container) {
  return Array.from(container.querySelectorAll(FOCUSABLE))
    .filter((el) => el.offsetParent !== null || el === document.activeElement);
}

function onKeyDown(event) {
  const top = stack[stack.length - 1];
  if (!top) return;
  if (event.key === 'Escape') {
    if (top.dismissible) {
      event.preventDefault();
      closeOverlay(top.id);
    }
    return;
  }
  if (event.key !== 'Tab') return;
  const items = focusables(top.element);
  if (!items.length) return;
  const first = items[0];
  const last = items[items.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

function ensureKeyHandler() {
  if (keyHandler) return;
  keyHandler = onKeyDown;
  document.addEventListener('keydown', keyHandler, true);
}

const BASE_Z_INDEX = 1200;

/**
 * 打开一个覆盖层。
 * @param {object} options
 * @param {string} options.id                    唯一标识，重复打开时替换同 id 的旧层
 * @param {string} options.html                  卡片或全屏容器 HTML
 * @param {string} [options.className]           附加类名
 * @param {boolean} [options.scrim]              是否带遮罩（默认 true，对 fullscreen/raw 无效）
 * @param {boolean} [options.dismissible]        Esc / 点击遮罩是否可关闭（默认 true）
 * @param {boolean} [options.fullscreen]         独立 100vw×100vh 全屏覆盖层（无 .card 包裹、无外边框）
 * @param {boolean} [options.raw]                透明全视口原生覆盖层（无 .card 与遮罩，用于教程聚光灯等）
 * @param {boolean} [options.transparentFullscreen] raw 的语义别名
 * @param {(card: HTMLElement) => void} [options.onMount]
 * @param {() => void} [options.onClose]
 */
export function openOverlay({
  id,
  html,
  className = '',
  scrim = true,
  dismissible = true,
  fullscreen = false,
  raw = false,
  transparentFullscreen = false,
  onMount = null,
  onClose = null,
}) {
  const host = root();
  if (!host) return null;

  const wasEmpty = stack.length === 0;
  const existing = stack.find((item) => item.id === id);
  if (existing) existing.element.remove();
  stack = stack.filter((item) => item.id !== id);

  if (wasEmpty) lastFocused = document.activeElement;
  host.hidden = false;

  const isRaw = Boolean(raw || transparentFullscreen);
  const isFullscreen = Boolean(fullscreen && !isRaw);
  const wrapper = document.createElement('div');
  wrapper.dataset.overlayId = id;
  wrapper.style.zIndex = String(BASE_Z_INDEX + stack.length);

  let card;
  if (isFullscreen) {
    wrapper.className = `overlay-fullscreen ${className}`.trim();
    wrapper.setAttribute('role', 'dialog');
    wrapper.setAttribute('aria-modal', 'true');
    wrapper.setAttribute('tabindex', '-1');
    wrapper.innerHTML = html;
    card = wrapper;
  } else if (isRaw) {
    wrapper.className = `overlay-raw ${className}`.trim();
    wrapper.innerHTML = html;
    card = wrapper;
  } else {
    wrapper.className = `overlay-scrim${scrim ? '' : ' is-transparent'}`;
    wrapper.innerHTML = `<div class="card ${className}" role="dialog" aria-modal="true">${html}</div>`;
    card = wrapper.querySelector('.card');
  }
  host.append(wrapper);

  const entry = { id, element: wrapper, card, dismissible, onClose };
  stack.push(entry);

  if (dismissible) {
    card.querySelector('[data-overlay-close]')?.addEventListener('click', () => closeOverlay(id));
    if (!isFullscreen && !isRaw && scrim) {
      wrapper.addEventListener('click', (event) => {
        if (event.target === wrapper) closeOverlay(id);
      });
    }
  } else {
    card.querySelector('[data-overlay-close]')?.remove();
  }

  if (typeof onMount === 'function') onMount(card);
  ensureKeyHandler();
  const items = focusables(card);
  (items[0] || card).focus?.({ preventScroll: true });
  return card;
}

export function closeOverlay(id) {
  const host = root();
  if (!host) return;
  const index = id ? stack.findIndex((item) => item.id === id) : stack.length - 1;
  if (index < 0) return;
  const [entry] = stack.splice(index, 1);
  entry.element.remove();
  entry.onClose?.();

  if (!stack.length) {
    host.hidden = true;
    host.innerHTML = '';
    if (keyHandler) {
      document.removeEventListener('keydown', keyHandler, true);
      keyHandler = null;
    }
    if (lastFocused && typeof lastFocused.focus === 'function') {
      try { lastFocused.focus({ preventScroll: true }); } catch { /* 元素已卸载 */ }
    }
    lastFocused = null;
  }
}

export function closeAllOverlays() {
  while (stack.length) closeOverlay(stack[stack.length - 1].id);
}

export function isOverlayOpen(id) {
  return id ? stack.some((item) => item.id === id) : stack.length > 0;
}

export function topOverlayId() {
  return stack[stack.length - 1]?.id || '';
}

/** 覆盖层是否处于「强制抉择」锁定态（事件卡）。 */
export function isOverlayLocked() {
  const top = stack[stack.length - 1];
  return Boolean(top && !top.dismissible);
}

/** 把锚定浮卡夹在视口内。 */
export function clampToViewport(rect, margin = 12) {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  return {
    left: Math.max(margin, Math.min(rect.left, Math.max(margin, vw - rect.width - margin))),
    top: Math.max(margin, Math.min(rect.top, Math.max(margin, vh - rect.height - margin))),
  };
}

/** 浮层定位辅助：把 DOM 节点移动到指定容器坐标并夹在视口内。 */
export function placeAnchored(element, { x, y, width, height }) {
  const pos = clampToViewport({ left: x, top: y, width, height });
  element.style.left = `${Math.round(pos.left)}px`;
  element.style.top = `${Math.round(pos.top)}px`;
}
