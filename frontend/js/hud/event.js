/**
 * hud/event.js — 事件卡：中央上方一张事件图 + 三个竖排全宽选项（选项不配图）。
 *
 * 事件图取 manifest.json 的 by_event[event.id]（28 条，恰好等于 4 时代 × 7 事件）；
 * 加载失败时退化为时代纹章底纹，不留白。
 * 事件为强制抉择：不可 Esc / 遮罩关闭，未抉择时 nextTurn 会被拦截。
 */

import {
  escapeHtml,
  num,
  signed,
  effectTone,
} from '../format.js';
import { eventSourceText } from '../i18n.js';
import { openOverlay, closeOverlay } from '../overlay.js';
import { store, metricSpec } from '../state.js';
import { toast } from '../toast.js';

const OVERLAY_ID = 'event';
const ART_MANIFEST_URL = 'assets/events/manifest.json';

let artManifest = null;
let artManifestPromise = null;

export async function loadEventArt() {
  if (artManifestPromise) return artManifestPromise;
  artManifestPromise = (async () => {
    try {
      const response = await fetch(ART_MANIFEST_URL, { cache: 'force-cache', credentials: 'same-origin' });
      if (!response.ok) return null;
      const data = await response.json();
      artManifest = {
        by_event: data?.by_event && typeof data.by_event === 'object' ? data.by_event : {},
      };
      return artManifest;
    } catch {
      artManifest = null;
      return null;
    }
  })();
  return artManifestPromise;
}

function eventArtUrl(event) {
  const file = artManifest?.by_event?.[String(event?.id ?? '')];
  return typeof file === 'string' && file.trim() ? `assets/events/${encodeURIComponent(file.trim())}` : null;
}

function relationName(code) {
  const map = store.game.mapStates?.[String(code).toUpperCase()] || {};
  return map.display_name || map.name || String(code);
}

/** 选项影响 → 常驻 chip 组（这是决策依据，不应只在 hover 时可见）。 */
function effectChips(option) {
  const effects = option?.effects && typeof option.effects === 'object' ? option.effects : {};
  const chips = [];

  for (const [key, raw] of Object.entries(effects.state || {})) {
    const value = num(raw, 0);
    if (!value) continue;
    chips.push(`<span class="fx-chip ${effectTone(value)}">${escapeHtml(metricSpec(key).title || key)}<b>${signed(value, 0)}</b></span>`);
  }
  for (const [code, raw] of Object.entries(effects.relations || {})) {
    const value = num(raw, 0);
    if (!value) continue;
    chips.push(`<span class="fx-chip is-relation ${effectTone(value)}">${escapeHtml(relationName(code))}<b>${signed(value, 0)}</b></span>`);
  }
  if (typeof effects.diplomacy_points === 'number' && effects.diplomacy_points !== 0) {
    chips.push(`<span class="fx-chip ${effectTone(effects.diplomacy_points)}">外交点数<b>${signed(effects.diplomacy_points, 0)}</b></span>`);
  }
  if (typeof effects.budget_delta === 'number' && effects.budget_delta !== 0) {
    chips.push(`<span class="fx-chip ${effectTone(effects.budget_delta)}">预算<b>${signed(effects.budget_delta, 0)}</b></span>`);
  }
  for (const flag of effects.flags || []) {
    if (flag) chips.push(`<span class="fx-chip is-flag">标记 ${escapeHtml(String(flag))}</span>`);
  }
  return chips.join('');
}

/** hover / focus 展开的完整影响详卡。 */
function effectDetailHtml(option) {
  const effects = option?.effects && typeof option.effects === 'object' ? option.effects : {};
  const rows = [];
  const row = (label, value) => {
    const tone = effectTone(value);
    return `<div class="fx-row"><span class="fx-k">${label}</span><b class="fx-v ${tone}">${signed(value, 0)}</b></div>`;
  };
  for (const [key, raw] of Object.entries(effects.state || {})) {
    const value = num(raw, 0);
    if (value) rows.push(row(escapeHtml(metricSpec(key).title || key), value));
  }
  for (const [code, raw] of Object.entries(effects.relations || {})) {
    const value = num(raw, 0);
    if (value) rows.push(row(escapeHtml(relationName(code)), value));
  }
  if (typeof effects.diplomacy_points === 'number' && effects.diplomacy_points !== 0) {
    rows.push(row('外交点数', effects.diplomacy_points));
  }
  if (typeof effects.budget_delta === 'number' && effects.budget_delta !== 0) {
    rows.push(row('预算变动', effects.budget_delta));
  }
  const flags = Array.isArray(effects.flags) ? effects.flags.filter(Boolean) : [];
  return `
    <div class="fx-head">
      <span class="fx-kicker">预计影响</span>
      <strong class="fx-title">${escapeHtml(option?.text || '选项')}</strong>
    </div>
    <div class="fx-rows">${rows.join('') || '<p class="fx-empty">无直接数值影响</p>'}</div>
    ${flags.length ? `<div class="fx-flag-list">特殊标记${flags.map((f) => `<b>${escapeHtml(String(f))}</b>`).join('')}</div>` : ''}`;
}

let tipEl = null;

function ensureTip() {
  if (tipEl && tipEl.isConnected) return tipEl;
  tipEl = document.createElement('div');
  tipEl.className = 'event-effect-tip';
  tipEl.setAttribute('role', 'tooltip');
  tipEl.hidden = true;
  document.getElementById('app').append(tipEl);
  return tipEl;
}

function placeTip(anchor) {
  const tip = tipEl;
  if (!tip || tip.hidden || !anchor) return;
  const rect = anchor.getBoundingClientRect();
  const host = document.getElementById('app').getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const gap = 12;
  let left = rect.right - host.left + gap;
  if (left + width > host.width - 8) left = rect.left - host.left - width - gap;
  left = Math.max(8, left);
  const top = Math.max(8, Math.min(
    rect.top - host.top + rect.height / 2 - height / 2,
    host.height - height - 8,
  ));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

function showTip(option, anchor) {
  const tip = ensureTip();
  tip.innerHTML = effectDetailHtml(option);
  tip.hidden = false;
  placeTip(anchor);
}

function hideTip(remove = false) {
  if (!tipEl) return;
  tipEl.hidden = true;
  if (remove) {
    tipEl.remove();
    tipEl = null;
  }
}

export function openEventCard() {
  const event = store.game.activeEvent;
  if (!event) return;
  hideTip(true);

  const options = Array.isArray(event.options) ? event.options : [];
  const selectedId = store.game.selectedEventOptionId;
  const art = eventArtUrl(event);
  const title = event.title || '历史事件';
  const initial = String(title).trim().charAt(0) || '史';

  const optionsHtml = options.map((option, index) => {
    const isSelected = String(option.id) === String(selectedId);
    const historical = option.is_historical === true;
    return `
      <button type="button" class="event-option${isSelected ? ' is-selected' : ''}"
              data-option-index="${index}" aria-pressed="${isSelected}">
        <span class="opt-index">${index + 1}</span>
        <span class="opt-main">
          <span class="opt-title">${escapeHtml(option.text || `选项 ${index + 1}`)}
            <span class="badge ${historical ? 'badge-history' : 'badge-alt'}">${historical ? '史实' : '架空'}</span>
          </span>
          <span class="opt-desc">${escapeHtml(option.description || '')}</span>
          <span class="opt-chips">${effectChips(option)}
            ${option.outcome_hint ? `<span class="fx-hint">结局倾向 <span>${escapeHtml(option.outcome_hint)}</span></span>` : ''}
          </span>
        </span>
      </button>`;
  }).join('');

  openOverlay({
    id: OVERLAY_ID,
    className: 'event-card',
    dismissible: false,
    html: `
      <div class="event-art">
        ${art
          ? `<img src="${escapeHtml(art)}" alt="${escapeHtml(title)} 配图" decoding="async">`
          : `<span class="art-fallback" aria-hidden="true">${escapeHtml(initial)}</span>`}
        <div class="event-art-caption">
          <div>
            <span class="card-eyebrow">第 ${store.game.currentTurn} 回合 · ${escapeHtml(event.subtitle || '')}</span>
            <h2 class="card-title">${escapeHtml(title)}</h2>
          </div>
        </div>
      </div>
      <div class="card-body overlay-scroll">
        <div class="event-badges">
          <span class="badge ${event.is_historical === true ? 'badge-history' : 'badge-alt'}">${event.is_historical === true ? '史实' : '架空'}</span>
          <span class="badge badge-ml">${escapeHtml(eventSourceText(event))}</span>
        </div>
        <p class="event-description">${escapeHtml(event.description || '局势走到了岔路口。')}</p>
        <div class="event-options">${optionsHtml || '<p class="empty-note">该事件没有可选选项。</p>'}</div>
      </div>
      <div class="card-foot">
        <span class="foot-hint" id="event-choice-summary">请选择一项</span>
        <div class="foot-actions">
          <button type="button" class="btn btn-primary" id="event-confirm" disabled>确认抉择</button>
        </div>
      </div>`,
    onMount: (card) => {
      const confirm = card.querySelector('#event-confirm');
      const summary = card.querySelector('#event-choice-summary');

      // 配图加载失败 → 退化为时代纹章底纹
      const img = card.querySelector('.event-art img');
      if (img) {
        const degrade = () => {
          const holder = img.parentElement;
          img.remove();
          holder?.insertAdjacentHTML('afterbegin', `<span class="art-fallback" aria-hidden="true">${escapeHtml(initial)}</span>`);
        };
        if (img.complete && img.naturalWidth === 0) degrade();
        else img.addEventListener('error', degrade, { once: true });
      }

      const choose = (option, button) => {
        store.setGame({
          selectedEventOptionId: option.id,
          selectedEventOption: option,
        });
        for (const item of card.querySelectorAll('.event-option')) {
          const active = item === button;
          item.classList.toggle('is-selected', active);
          item.setAttribute('aria-pressed', String(active));
        }
        if (confirm) confirm.disabled = false;
        if (summary) summary.textContent = `已选：${option.text}`;
      };

      for (const button of card.querySelectorAll('[data-option-index]')) {
        const option = options[Number(button.dataset.optionIndex)];
        if (!option) continue;
        button.addEventListener('mouseenter', () => showTip(option, button));
        button.addEventListener('mousemove', () => placeTip(button));
        button.addEventListener('mouseleave', () => hideTip());
        button.addEventListener('focus', () => showTip(option, button));
        button.addEventListener('blur', () => hideTip());
        button.addEventListener('click', () => choose(option, button));
      }

      if (selectedId !== null) {
        const found = options.find((item) => String(item.id) === String(selectedId));
        if (found && summary) summary.textContent = `已选：${found.text}`;
        if (found && confirm) confirm.disabled = false;
      }

      confirm?.addEventListener('click', () => {
        if (store.game.selectedEventOptionId === null) return;
        hideTip(true);
        closeOverlay(OVERLAY_ID);
        toast('抉择已锁定：调整内政与外交后，点击「推进回合」结算。', 'ok');
      });
    },
  });
}

export function isEventCardOpen() {
  return document.querySelector('.event-card') !== null;
}
