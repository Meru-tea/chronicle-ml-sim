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
import { store, metricSpec, displayName } from '../state.js';
import { toast } from '../toast.js';
import { renderEventPill } from './topbar.js';

const OVERLAY_ID = 'event';
const ART_MANIFEST_URL = 'assets/events/manifest.json';

let cleanupEventEsc = null;

function prefersReducedMotion() {
  return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches);
}

function animateCardIn(card, originRect) {
  if (!card || prefersReducedMotion()) return;
  const scrim = card.closest('.overlay-scrim');
  if (scrim) {
    scrim.style.transition = 'none';
    scrim.style.opacity = '0';
  }
  const targetRect = card.getBoundingClientRect();
  if (originRect && originRect.width > 0 && targetRect.width > 0) {
    const dx = (originRect.left + originRect.width / 2) - (targetRect.left + targetRect.width / 2);
    const dy = (originRect.top + originRect.height / 2) - (targetRect.top + targetRect.height / 2);
    const sx = Math.max(0.18, Math.min(0.45, originRect.width / targetRect.width));
    const sy = Math.max(0.08, Math.min(0.24, originRect.height / Math.max(1, targetRect.height)));
    card.style.transition = 'none';
    card.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0) scale(${sx.toFixed(3)}, ${sy.toFixed(3)})`;
    card.style.opacity = '0.2';
  } else {
    card.style.transition = 'none';
    card.style.transform = 'translate3d(0, 18px, 0) scale(0.965)';
    card.style.opacity = '0';
  }
  void card.offsetWidth;
  window.requestAnimationFrame(() => {
    if (scrim) {
      scrim.style.transition = 'opacity 280ms cubic-bezier(0.22, 1, 0.36, 1)';
      scrim.style.opacity = '1';
    }
    card.style.transition = 'transform 320ms cubic-bezier(0.22, 1, 0.36, 1), opacity 260ms cubic-bezier(0.22, 1, 0.36, 1)';
    card.style.transform = 'translate3d(0, 0, 0) scale(1)';
    card.style.opacity = '1';
    window.setTimeout(() => {
      if (scrim) { scrim.style.transition = ''; scrim.style.opacity = ''; }
      card.style.transition = '';
      card.style.transform = '';
      card.style.opacity = '';
    }, 360);
  });
}

function closeEventCardAnimated(card, onDone) {
  if (!card || card.dataset.closing === '1') return;
  card.dataset.closing = '1';
  hideTip(true);

  const pill = document.getElementById('event-pill');
  renderEventPill({ forceShow: true, pulse: false });
  const pillRect = pill && !pill.hidden ? pill.getBoundingClientRect() : null;
  const scrim = card.closest('.overlay-scrim');

  const finish = () => {
    if (pill) pill.style.opacity = '';
    closeOverlay(OVERLAY_ID);
    renderEventPill({ pulse: true });
    onDone?.();
  };

  if (prefersReducedMotion() || !pillRect || pillRect.width <= 0) {
    finish();
    return;
  }

  const cardRect = card.getBoundingClientRect();
  const dx = (pillRect.left + pillRect.width / 2) - (cardRect.left + cardRect.width / 2);
  const dy = (pillRect.top + pillRect.height / 2) - (cardRect.top + cardRect.height / 2);
  if (pill) pill.style.opacity = '0';

  card.style.pointerEvents = 'none';
  if (scrim) {
    scrim.style.transition = 'opacity 250ms cubic-bezier(0.4, 0, 0.2, 1)';
    scrim.style.opacity = '0';
  }
  card.style.transition = 'transform 270ms cubic-bezier(0.4, 0, 0.2, 1), opacity 220ms cubic-bezier(0.4, 0, 0.2, 1)';
  card.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0) scale(0.18)`;
  card.style.opacity = '0';

  window.setTimeout(finish, 275);
}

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
        by_option: data?.by_option && typeof data.by_option === 'object' ? data.by_option : {},
      };
      return artManifest;
    } catch {
      artManifest = null;
      return null;
    }
  })();
  return artManifestPromise;
}

/**
 * 事件配图解析优先级：
 *  1. event.art_key 命中 manifest 的 by_event / by_option；
 *  2. art_key 为合法文件名段（^[a-z0-9_-]+$）时直接拼本地路径（加载失败由 onerror 降级）；
 *  3. 回退 by_event[event.id]。
 */
function eventArtUrl(event) {
  const byEvent = artManifest?.by_event || {};
  const byOption = artManifest?.by_option || {};
  const artKey = String(event?.art_key || '').trim();
  if (artKey) {
    const mapped = byEvent[artKey] || byOption[artKey];
    if (typeof mapped === 'string' && mapped.trim()) {
      return `assets/events/${encodeURIComponent(mapped.trim())}`;
    }
    if (/^[a-z0-9_-]+$/i.test(artKey)) {
      return `assets/events/${encodeURIComponent(artKey)}.jpg`;
    }
  }
  const file = byEvent[String(event?.id ?? '')];
  return typeof file === 'string' && file.trim() ? `assets/events/${encodeURIComponent(file.trim())}` : null;
}

function relationName(code) {
  const map = store.game.mapStates?.[String(code).toUpperCase()] || {};
  return map.display_name || map.name || String(code);
}

/** 条约目标国码 → 中文国名（mapStates → countries → 原码）。 */
function countryName(code) {
  const key = String(code || '').toUpperCase();
  if (!key) return '未知国';
  const map = store.game.mapStates?.[key] || {};
  const entry = store.game.countries?.[key] || {};
  return displayName(key, map.display_name, map.name, entry.display_name, entry.name);
}

/* ------------------------------------------------------ 类别徽章与条约标签 */

const CATEGORY_META = {
  crisis: { label: '危机', cls: 'is-crisis' },
  opportunity: { label: '机遇', cls: 'is-opportunity' },
  diplomacy: { label: '外交', cls: 'is-diplomacy' },
  chain: { label: '事件链', cls: 'is-chain' },
  historical: { label: '史实节点', cls: 'is-historical' },
};

function categoryBadge(event) {
  const meta = CATEGORY_META[String(event?.category || '').toLowerCase()];
  if (!meta) return '';
  return `<span class="ev-category-badge ${meta.cls}">${escapeHtml(meta.label)}</span>`;
}

function chainBadge(event) {
  const chainId = event?.chain_id;
  const step = Number(event?.chain_step);
  if (!chainId || !Number.isFinite(step) || step < 1) return '';
  return `<span class="ev-chain-badge">⛓ 事件链 · 第 ${Math.round(step)} 步</span>`;
}

/** 触发归因：把双方数值与外交行动的触发动因渲染成徽章条，让玩家一眼看懂成因。 */
function triggersHtml(event) {
  const list = Array.isArray(event?.trigger_reasons) ? event.trigger_reasons : [];
  const items = list
    .map((item) => {
      if (item && typeof item === 'object') {
        const text = item.text || item.label || item.reason || item.detail || '';
        return String(text).trim();
      }
      return String(item ?? '').trim();
    })
    .filter(Boolean);
  if (!items.length) return '';
  return `
    <div class="ev-triggers" aria-label="触发动因">
      <span class="ev-triggers-label">触发动因</span>
      ${items.map((text) => `<span class="ev-trigger-chip">${escapeHtml(text)}</span>`).join('')}
    </div>`;
}

const TREATY_LABELS = {
  form_alliance: '缔结同盟',
  break_alliance: '撕毁同盟',
  trade_pact: '签订商约',
  declare_war: '立即开战',
  force_peace: '促成停战',
};

function treatyChip(treaty) {
  if (!treaty || typeof treaty !== 'object') return '';
  const action = TREATY_LABELS[String(treaty.action || '').toLowerCase()];
  if (!action) return '';
  const target = treaty.target ? countryName(treaty.target) : '';
  const label = target ? `${action} · ${target}` : action;
  const toneCls = treaty.action === 'declare_war' || treaty.action === 'break_alliance' ? 'is-treaty-war' : 'is-treaty-peace';
  return `<span class="fx-chip is-treaty ${toneCls}">📜 ${escapeHtml(label)}</span>`;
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
  if (typeof effects.stability === 'number' && effects.stability !== 0) {
    chips.push(`<span class="fx-chip ${effectTone(effects.stability)}">稳定度<b>${signed(effects.stability, 1)}</b></span>`);
  }
  if (typeof effects.reputation === 'number' && effects.reputation !== 0) {
    chips.push(`<span class="fx-chip ${effectTone(effects.reputation)}">外交声誉<b>${signed(effects.reputation, 0)}</b></span>`);
  }
  if (typeof effects.manpower === 'number' && effects.manpower !== 0) {
    chips.push(`<span class="fx-chip ${effectTone(effects.manpower)}">人力<b>${signed(effects.manpower, 0)}</b></span>`);
  }
  if (typeof effects.province === 'number' && effects.province !== 0) {
    // 正值 = 省份发展，负值 = 动荡
    chips.push(`<span class="fx-chip ${effectTone(effects.province)}">${effects.province > 0 ? '省份发展' : '动荡'}<b>${signed(effects.province, 1)}</b></span>`);
  }
  const treaty = treatyChip(effects.treaty);
  if (treaty) chips.push(treaty);
  if (effects.queue_chain === true) {
    chips.push('<span class="fx-chip is-chain-hint">⛓ 将引发后续事件</span>');
  }
  /* 内部旗标（如 imf_bailout）仅供引擎与事件链流转，绝不把 snake_case 原码曝给玩家。 */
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
  if (typeof effects.stability === 'number' && effects.stability !== 0) {
    rows.push(row('稳定度', effects.stability));
  }
  if (typeof effects.reputation === 'number' && effects.reputation !== 0) {
    rows.push(row('外交声誉', effects.reputation));
  }
  if (typeof effects.manpower === 'number' && effects.manpower !== 0) {
    rows.push(row('人力', effects.manpower));
  }
  if (typeof effects.province === 'number' && effects.province !== 0) {
    rows.push(row(effects.province > 0 ? '省份发展' : '动荡', effects.province));
  }
  const treaty = effects.treaty;
  if (treaty && typeof treaty === 'object' && TREATY_LABELS[String(treaty.action || '').toLowerCase()]) {
    const action = TREATY_LABELS[String(treaty.action).toLowerCase()];
    const target = treaty.target ? countryName(treaty.target) : '';
    rows.push(`<div class="fx-row"><span class="fx-k">外交条约</span><b class="fx-v">${escapeHtml(target ? `${action} · ${target}` : action)}</b></div>`);
  }
  if (effects.queue_chain === true) {
    rows.push('<div class="fx-row"><span class="fx-k">后续影响</span><b class="fx-v">⛓ 将引发后续事件</b></div>');
  }
  const flags = Array.isArray(effects.flags) ? effects.flags.filter(Boolean) : [];
  return `
    <div class="fx-head">
      <span class="fx-kicker">预计影响</span>
      <strong class="fx-title">${escapeHtml(option?.text || '选项')}</strong>
    </div>
    <div class="fx-rows">${rows.join('') || '<p class="fx-empty">无直接数值影响</p>'}</div>
    ${flags.length ? '<div class="fx-flag-list">将在局势中留下后续伏笔</div>' : ''}`;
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

  const pillEl = document.getElementById('event-pill');
  const originRect = pillEl && !pillEl.hidden ? pillEl.getBoundingClientRect() : null;

  const options = Array.isArray(event.options) ? event.options : [];
  const selectedId = store.game.selectedEventOptionId;
  const art = eventArtUrl(event);
  const title = event.title || '历史事件';
  const initial = String(title).trim().charAt(0) || '史';

  const optionsHtml = options.map((option, index) => {
    const isSelected = String(option.id) === String(selectedId);
    const historical = option.is_historical === true;
    const locked = option.unlocked === false;
    const specialUnlock = option.is_diplomatic_unlock === true && !locked;
    const unlockBadge = locked
      ? `<span class="ev-unlock-badge is-locked">${escapeHtml(option.unlock_badge || '🔒 未满足解锁条件')}</span>`
      : (specialUnlock
        ? `<span class="ev-unlock-badge is-special">${escapeHtml(option.unlock_badge || '✦ 外交专属解锁')}</span>`
        : '');
    const cls = [
      'event-option',
      isSelected ? 'is-selected' : '',
      locked ? 'is-locked' : '',
      specialUnlock ? 'is-special-unlock' : '',
    ].filter(Boolean).join(' ');
    return `
      <button type="button" class="${cls}"${locked ? ' disabled' : ''}
              data-option-index="${index}" aria-pressed="${isSelected}"${locked ? ' aria-disabled="true"' : ''}>
        ${unlockBadge}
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
        <button type="button" class="event-min-btn" id="event-minimize"
                title="最小化，稍后再做抉择（Esc）" aria-label="最小化事件卡">
          <span class="em-icon" aria-hidden="true">−</span>
          <span class="em-label">最小化</span>
        </button>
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
          ${categoryBadge(event)}
          ${chainBadge(event)}
        </div>
        ${triggersHtml(event)}
        <p class="event-description">${escapeHtml(event.description || '局势走到了岔路口。')}</p>
        <div class="event-options">${optionsHtml || '<p class="empty-note">该事件没有可选选项。</p>'}</div>
      </div>
      <div class="card-foot">
        <span class="foot-hint" id="event-choice-summary">请选择一项</span>
        <div class="foot-actions">
          <button type="button" class="btn" id="event-defer">稍后抉择</button>
          <button type="button" class="btn btn-primary" id="event-confirm" disabled>确认抉择</button>
        </div>
      </div>`,
    onMount: (card) => {
      const confirm = card.querySelector('#event-confirm');
      const defer = card.querySelector('#event-defer');
      const minimize = card.querySelector('#event-minimize');
      const summary = card.querySelector('#event-choice-summary');

      renderEventPill();
      animateCardIn(card, originRect);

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

      const handleMinimize = () => {
        const decided = store.game.selectedEventOptionId !== null;
        closeEventCardAnimated(card, () => {
          toast(
            decided
              ? '事件已收起，当前选项已保留。'
              : '事件已最小化：可先查看地图与内政，随时点击左上角标签继续抉择。',
            'ok',
          );
        });
      };

      minimize?.addEventListener('click', handleMinimize);
      defer?.addEventListener('click', handleMinimize);

      /* Esc 快捷键最小化事件卡，不丢失已选状态 */
      cleanupEventEsc?.();
      const onEsc = (e) => {
        if (e.key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          handleMinimize();
        }
      };
      document.addEventListener('keydown', onEsc, true);
      cleanupEventEsc = () => {
        document.removeEventListener('keydown', onEsc, true);
        cleanupEventEsc = null;
      };

      /* 主按钮：确认并锁定事件选项（不自动推进回合），丝滑收起至事件胶囊 */
      confirm?.addEventListener('click', () => {
        if (store.game.selectedEventOptionId === null) return;
        const chosenText = store.game.selectedEventOption?.text || '所选方案';
        closeEventCardAnimated(card, () => {
          toast(`已选定「${chosenText}」：可继续调整内政与外交，点击「推进回合」生效。`, 'ok');
        });
      });
    },
    onClose: () => {
      cleanupEventEsc?.();
      renderEventPill();
    },
  });
}

export function isEventCardOpen() {
  return document.querySelector('.event-card') !== null;
}
