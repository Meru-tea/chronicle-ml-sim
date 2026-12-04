/**
 * toast.js — 右上次要提示（操作结果 / 接口错误）。
 * 不承担阻塞性信息：开局失败在主菜单就地显示，事件与宣战用卡片。
 */

const MAX_TOASTS = 4;

export function toast(message, type = 'info', ttl = 4200) {
  const root = document.getElementById('toast-root');
  if (!root) return;
  const node = document.createElement('div');
  node.className = `toast${type && type !== 'info' ? ` is-${type}` : ''}`;
  node.textContent = String(message ?? '');
  root.append(node);
  while (root.children.length > MAX_TOASTS) root.firstElementChild?.remove();
  window.setTimeout(() => node.remove(), ttl);
}

export function clearToasts() {
  const root = document.getElementById('toast-root');
  if (root) root.innerHTML = '';
}
