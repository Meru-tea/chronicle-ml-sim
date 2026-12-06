/**
 * hud/menu.js — 独立全屏大战略主菜单（Paradox 左侧黑金命令栏 + 四时代长卷 / 四剧本画卷联动）/ 开局简报。
 *
 * 视觉与架构硬约束：
 *  - 独立 100vw × 100vh 全不透明黑曜底幕 + 5 张定制历史油画交叉淡入背景 + 轻微星盘暗纹与鎏金微尘，
 *    通过 openOverlay({ fullscreen: true }) 挂载，无外边距、无黄色外框、不透出背后地图或 HUD；
 *  - 主标题页采用 P 社大战略经典左侧黑金命令竖栏 + 右侧大片画卷留白 + 右下角时代快跳铭牌；
 *  - 剧本选择页卡片顶部嵌入对应时代油画横幅，悬停或选中时全屏背景同步淡入对应时代画作；
 *  - 全离线、零外部 URL、简体中文界面。
 */

import {
  escapeHtml,
  yearRange,
  yearFull,
  METRIC_KEYS,
  METRIC_FALLBACK_TITLES,
  physicalValue,
  formatPhysical,
  metricTier,
} from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { whereToSee } from '../i18n.js';
import { openOverlay, closeOverlay, isOverlayOpen } from '../overlay.js';
import { store } from '../state.js';

const MENU_ID = 'menu';
const INTRO_ID = 'intro';

const MENU_BACKDROPS = [
  { key: 'main', src: 'assets/menu/bg_main.jpg', alt: '跨时代文明长卷油画背景' },
  { key: 'era1_ancient', src: 'assets/menu/bg_era1.jpg', alt: '雅典的黄昏历史油画背景' },
  { key: 'era2_renaissance', src: 'assets/menu/bg_era2.jpg', alt: '泻湖的复兴历史油画背景' },
  { key: 'era3_imperial', src: 'assets/menu/bg_era3.jpg', alt: '欧洲火药桶历史油画背景' },
  { key: 'era4_modern', src: 'assets/menu/bg_era4.jpg', alt: '汉江风暴历史画作背景' },
];

const ERA_BANNER_SRC = {
  era1_ancient: 'assets/menu/bg_era1.jpg',
  era2_renaissance: 'assets/menu/bg_era2.jpg',
  era3_imperial: 'assets/menu/bg_era3.jpg',
  era4_modern: 'assets/menu/bg_era4.jpg',
};

const QUICK_ERA_FALLBACKS = [
  { era_id: 'era1_ancient', player_country: 'ATH', flag_id: 'ATH', player_country_name: '雅典', title: '雅典的黄昏', start_year: -431, end_year: -401 },
  { era_id: 'era2_renaissance', player_country: 'VEN', flag_id: 'VEN', player_country_name: '威尼斯', title: '泻湖的复兴', start_year: 1348, end_year: 1390 },
  { era_id: 'era3_imperial', player_country: 'DEU', flag_id: 'DEU', player_country_name: '德意志帝国', title: '欧洲火药桶', start_year: 1905, end_year: 1918 },
  { era_id: 'era4_modern', player_country: 'KOR', flag_id: 'KOR', player_country_name: '韩国', title: '汉江风暴', start_year: 1997, end_year: 2006 },
];

const DIFFICULTY_OPTIONS = [
  {
    id: 'standard',
    label: '历史标准（推荐 · 挂机必败）',
    shortLabel: '历史标准',
    note: '真实历史压力与预算博弈：不作为将触发赤字与外交危机，合理施政可逆转危局。',
  },
  {
    id: 'hardcore',
    label: '铁人硬核',
    shortLabel: '铁人硬核',
    note: '更严苛的红线门槛、更高的邻国敌意与外部冲击，适合老练战略家挑战极限。',
  },
];

const MODEL_META = {
  war_risk_model: { label: '开战风险模型', algo: 'Logistic' },
  war_outcome_model: { label: '战力决算模型', algo: 'RBF SVM' },
  macro_regressor: { label: '宏观回归器', algo: 'Ridge / GBDT / SVR' },
  stacking_model: { label: 'Stacking 内阁', algo: 'Stacking' },
  gmm_model: { label: 'GMM 黑天鹅守夜', algo: 'GaussianMixture' },
  cart_model: { label: 'CART 史官', algo: 'CART' },
  lda_model: { label: 'LDA 判别投影', algo: 'LDA' },
  knn_model: { label: 'kNN 史鉴', algo: 'kNN' },
  event_bayes_model: { label: '危机后验', algo: 'GaussianNB' },
  neural_minister: { label: '神经大臣', algo: 'MLP' },
  kmeans_model: { label: 'KMeans 发展流派', algo: 'KMeans' },
  cabinet_models: { label: '内阁顾问团', algo: 'Stacking' },
};

const CHAPTER_TITLES = {
  3: '线性模型',
  4: '决策树',
  5: '支持向量机',
  6: '神经网络',
  7: '贝叶斯分类器',
  8: '集成学习',
  9: '聚类',
  10: '降维与度量学习',
};

const ERA_RANK_META = {
  era1_ancient: { rank: '海上霸主', tag: '推荐入门', badge: '提洛同盟盟主' },
  era2_renaissance: { rank: '商业共和国', tag: '贸易博弈', badge: '地中海枢纽' },
  era3_imperial: { rank: '欧陆列强', tag: '铁血决战', badge: '中欧钢铁帝国' },
  era4_modern: { rank: '新兴工业国', tag: '金融突围', badge: '汉江奇迹转型' },
};

let currentView = 'main';
let selectedEraId = '';
let hoveredEraId = '';
let selectedDifficulty = 'standard';
let dossierTab = 'briefing';
let menuRootEl = null;
let stopMotesFn = null;

function difficultyMeta(id) {
  return DIFFICULTY_OPTIONS.find((item) => item.id === id) || DIFFICULTY_OPTIONS[0];
}

function difficultyClass(label) {
  const text = String(label || '');
  if (text.includes('极难')) return 'is-extreme';
  if (text.includes('困难')) return 'is-hard';
  if (text.includes('简单') || text.includes('容易')) return 'is-easy';
  return '';
}

function paragraphs(text) {
  const blocks = String(text || '').split(/\n{2,}/).map((block) => block.trim()).filter(Boolean);
  if (!blocks.length) return '<p class="empty-note">简报文本待载入。</p>';
  return blocks.map((block) => `<p>${escapeHtml(block).replace(/\n/g, '<br>')}</p>`).join('');
}

function eraCatalog() {
  return Array.isArray(store.game.erasCatalog) ? store.game.erasCatalog : [];
}

function ensureSelectedEra(catalog) {
  if (selectedEraId && catalog.some((era) => era.era_id === selectedEraId)) return selectedEraId;
  if (store.game.eraId && catalog.some((era) => era.era_id === store.game.eraId)) {
    selectedEraId = store.game.eraId;
    return selectedEraId;
  }
  selectedEraId = catalog[0]?.era_id || '';
  return selectedEraId;
}

function resolveModelBadges(era) {
  const keys = [];
  if (Array.isArray(era?.signature_models)) {
    for (const k of era.signature_models) {
      if (k && !keys.includes(k)) keys.push(k);
    }
  }
  if (Array.isArray(era?.ml_overview)) {
    for (const item of era.ml_overview) {
      const k = String(item?.model || '');
      if (k && !keys.includes(k)) keys.push(k);
    }
  }
  return keys.map((key) => {
    const meta = MODEL_META[key] || { label: key, algo: '' };
    const overview = Array.isArray(era?.ml_overview)
      ? era.ml_overview.find((item) => String(item?.model || '') === key)
      : null;
    return {
      key,
      label: meta.label || key,
      algo: meta.algo || '',
      chapter: overview?.chapter ?? null,
      role: overview?.role || '',
    };
  });
}

function backdropLayersHtml() {
  return MENU_BACKDROPS.map((item, idx) => `
    <div class="menu-bg-layer${idx === 0 ? ' is-active' : ''}" data-bg="${escapeHtml(item.key)}">
      <img class="menu-bg-img" src="${escapeHtml(item.src)}" alt="" decoding="async">
    </div>`).join('');
}

/** 轻量离线黄铜星盘暗纹叠加层（极低透明度，绝不抢夺油画主视觉）。 */
function astrolabeOverlaySvg() {
  return `
    <svg class="menu-astrolabe" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false">
      <g fill="none" stroke="#d4a65a">
        <circle cx="1060" cy="440" r="355" stroke-width="0.9" opacity="0.16" stroke-dasharray="4 10"/>
        <circle cx="1060" cy="440" r="288" stroke-width="0.7" opacity="0.12"/>
        <ellipse cx="1060" cy="440" rx="420" ry="165" stroke-width="0.65" opacity="0.1" transform="rotate(-14 1060 440)"/>
        <line x1="0" y1="440" x2="1600" y2="440" stroke-width="0.5" opacity="0.07" stroke-dasharray="6 8"/>
        <line x1="1060" y1="0" x2="1060" y2="900" stroke-width="0.5" opacity="0.07" stroke-dasharray="6 8"/>
      </g>
    </svg>`;
}

/** 帝国徽章：纯内联 SVG，古铜金与深海黑曜配色。 */
function crestSvg() {
  return `
    <svg viewBox="0 0 132 132" role="img" aria-label="编年史徽章">
      <defs>
        <linearGradient id="menu-gold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#f2d699"/>
          <stop offset="0.52" stop-color="#d4a65a"/>
          <stop offset="1" stop-color="#966a2e"/>
        </linearGradient>
        <radialGradient id="menu-crest-bg" cx="50%" cy="38%" r="60%">
          <stop offset="0" stop-color="#1d2b3a"/>
          <stop offset="1" stop-color="#0b1117"/>
        </radialGradient>
      </defs>
      <circle cx="66" cy="66" r="61" fill="none" stroke="url(#menu-gold)" stroke-width="1" stroke-dasharray="2 4" opacity=".68"/>
      <circle cx="66" cy="66" r="54" fill="url(#menu-crest-bg)" stroke="url(#menu-gold)" stroke-width="2"/>
      <circle cx="66" cy="66" r="46" fill="none" stroke="url(#menu-gold)" stroke-width=".75" opacity=".48"/>
      <g stroke="url(#menu-gold)" fill="none" stroke-width="1.2" opacity=".88">
        <path d="M66 14v10M66 108v10M14 66h10M108 66h10"/>
        <polygon points="66,10 69,16 66,14 63,16" fill="url(#menu-gold)" stroke="none"/>
      </g>
      <g fill="none" stroke="url(#menu-gold)" stroke-width="1.3" opacity=".68">
        <path d="M33 93c-7-9-9-20-6-31"/>
        <path d="M99 93c7-9 9-20 6-31"/>
      </g>
      <text x="66" y="75" text-anchor="middle" font-size="34" font-weight="700"
            fill="url(#menu-gold)" style="font-family:var(--font-display)">史</text>
      <text x="66" y="93" text-anchor="middle" font-size="7.2" letter-spacing="2.8"
            fill="#d4a65a" opacity=".88">CHRONICLE</text>
    </svg>`;
}

function setActiveBackdrop(rootEl, key) {
  if (!rootEl) return;
  const targetKey = MENU_BACKDROPS.some((b) => b.key === key) ? key : 'main';
  rootEl.dataset.activeBg = targetKey;
  rootEl.querySelectorAll('.menu-bg-layer').forEach((layer) => {
    layer.classList.toggle('is-active', layer.dataset.bg === targetKey);
  });
}

function startGoldMotes(rootEl) {
  const canvas = rootEl.querySelector('.menu-motes');
  if (!(canvas instanceof HTMLCanvasElement)) return () => {};
  const reduced = typeof window !== 'undefined'
    && typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) {
    canvas.style.display = 'none';
    return () => {};
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return () => {};

  let rafId = 0;
  let width = 0;
  let height = 0;

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = canvas.clientWidth || window.innerWidth || 1440;
    height = canvas.clientHeight || window.innerHeight || 900;
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();

  const motes = Array.from({ length: 28 }, (_, i) => ({
    x: ((i * 137.5) % 100) / 100,
    y: ((i * 73.1) % 100) / 100,
    r: 0.9 + (i % 4) * 0.55,
    vx: 0.008 + (i % 5) * 0.004,
    vy: -0.012 - (i % 6) * 0.004,
    alpha: 0.16 + (i % 5) * 0.08,
    phase: i * 0.9,
  }));

  const tick = (now) => {
    ctx.clearRect(0, 0, width, height);
    const t = now * 0.001;
    for (const m of motes) {
      const px = ((m.x + t * m.vx * 0.18 + Math.sin(t * 0.4 + m.phase) * 0.012) % 1) * width;
      const rawY = (m.y + t * m.vy * 0.14) % 1;
      const py = (rawY < 0 ? rawY + 1 : rawY) * height;
      const flicker = 0.65 + 0.35 * Math.sin(t * 1.4 + m.phase);
      ctx.beginPath();
      ctx.arc(px, py, m.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(240, 208, 138, ${(m.alpha * flicker).toFixed(3)})`;
      ctx.fill();
    }
    rafId = window.requestAnimationFrame(tick);
  };

  window.addEventListener('resize', resize);
  rafId = window.requestAnimationFrame(tick);

  return () => {
    window.cancelAnimationFrame(rafId);
    window.removeEventListener('resize', resize);
  };
}

function quickEraChipsHtml(catalog) {
  const items = catalog.length ? catalog : QUICK_ERA_FALLBACKS;
  return items.map((era) => {
    const flagCode = era.flag_id || era.player_country;
    const isCurrent = era.era_id === selectedEraId;
    return `
      <button type="button"
              class="menu-quick-era${isCurrent ? ' is-active' : ''}"
              data-quick-era="${escapeHtml(era.era_id)}"
              title="预览并进入《${escapeHtml(era.title || '')}》">
        <span class="mqe-flag">${renderFlagSvg(flagCode, { size: 22, name: era.player_country_name })}</span>
        <span class="mqe-copy">
          <strong class="mqe-name">${escapeHtml(era.title || '')}</strong>
          <span class="mqe-meta">${escapeHtml(era.player_country_name || '')} · ${escapeHtml(yearRange(era.start_year, era.end_year))}</span>
        </span>
      </button>`;
  }).join('');
}

function renderTitleView(catalog, canResume, error) {
  return `
    <div class="menu-title-view menu-title-shell menu-view-enter">
      <aside class="menu-rail" aria-label="主菜单命令栏">
        <span class="menu-rail-corner tl" aria-hidden="true"></span>
        <span class="menu-rail-corner tr" aria-hidden="true"></span>
        <span class="menu-rail-corner bl" aria-hidden="true"></span>
        <span class="menu-rail-corner br" aria-hidden="true"></span>

        <div class="menu-rail-top">
          <div class="menu-crest">${crestSvg()}</div>
          <p class="menu-eyebrow">历史大战略沙盘 · 经典机器学习引擎</p>
          <h1 class="menu-title">跨时代治国模拟</h1>
          <p class="menu-subtitle">真实历史面板 × 八大机器学习模型实时推演</p>
          <div class="menu-ornament" aria-hidden="true"><i></i><span>◆</span><i></i></div>
        </div>

        ${error ? `<div class="menu-error" role="alert">${escapeHtml(error)}</div>` : ''}

        <nav class="menu-nav-stack" aria-label="主菜单导航">
          <button type="button" class="menu-btn menu-btn-primary" data-menu-act="start">
            <span class="mb-label">开始游戏</span>
            <span class="mb-sub">选择四大历史时代与挑战难度</span>
          </button>
          ${canResume
            ? `<button type="button" class="menu-btn menu-btn-resume" data-menu-act="resume">
                 <span class="mb-label">返回当前对局</span>
                 <span class="mb-sub">${escapeHtml(store.game.eraMeta?.title || '继续推演')} · ${escapeHtml(store.game.playerName || '')}</span>
               </button>`
            : ''}
          <button type="button" class="menu-btn" data-menu-act="tutorial">
            <span class="mb-label">操作教程</span>
            <span class="mb-sub">7 步交互式聚光灯引导</span>
          </button>
          <button type="button" class="menu-btn" data-menu-act="guide">
            <span class="mb-label">模型图鉴</span>
            <span class="mb-sub">《机器学习》第 3–10 章算法与评测</span>
          </button>
        </nav>

        <footer class="menu-foot">
          <span>全离线本地推理</span>
          <span aria-hidden="true">·</span>
          <span>四段真实历史</span>
          <span aria-hidden="true">·</span>
          <span>8 大经典 ML</span>
        </footer>
      </aside>

      <div class="menu-hero-stage">
        <div class="menu-era-plaque" aria-label="四时代快速直达与引擎铭牌">
          <div class="mep-head">
            <span class="mep-dot" aria-hidden="true"></span>
            <span class="mep-title">四时代文明长卷 · 8 大经典 ML 算法全离线引擎</span>
            <span class="mep-hint">悬停预览画卷 · 点击进入剧本</span>
          </div>
          <div class="mep-grid">${quickEraChipsHtml(catalog)}</div>
        </div>
      </div>
    </div>`;
}

function formatEraMetric(era, key) {
  const spec = (era?.metric_specs || {})[key] || {};
  const raw = Number((era?.initial_state || {})[key]);
  const score = Number.isFinite(raw) ? raw : 50;
  const val = physicalValue(spec, score);
  const text = formatPhysical(spec, val);
  const tier = metricTier(spec, score);
  return {
    key,
    label: spec.title || METRIC_FALLBACK_TITLES[key] || key,
    text,
    tierLabel: tier.label,
    tone: tier.tone,
  };
}

function relationBadge(rel) {
  const n = Number(rel) || 0;
  if (n >= 25) return { text: `友好 +${Math.round(n)}`, cls: 'is-pos' };
  if (n <= -25) return { text: `敌对 ${Math.round(n)}`, cls: 'is-neg' };
  return { text: `中立 ${n > 0 ? `+${Math.round(n)}` : Math.round(n)}`, cls: 'is-neu' };
}

function scenarioDetailHtml(era) {
  if (!era) {
    return `
      <div class="menu-sc-detail-empty">
        <p>请点击左侧任意推荐国家展开国家全貌。</p>
      </div>`;
  }
  const flagCode = era.flag_id || era.player_country;
  const bannerSrc = ERA_BANNER_SRC[era.era_id] || 'assets/menu/bg_main.jpg';
  const models = resolveModelBadges(era);
  const rankMeta = ERA_RANK_META[era.era_id] || { rank: '历史政体', tag: '经典推演', badge: '' };
  const metrics = METRIC_KEYS.map((key) => formatEraMetric(era, key));
  const neighbors = Array.isArray(era.neighbors_preview) ? era.neighbors_preview.slice(0, 4) : [];

  const metricTilesHtml = metrics.map((m) => `
    <div class="v3d-metric is-${escapeHtml(m.tone)}">
      <span class="v3dm-k">${escapeHtml(m.label)}</span>
      <strong class="v3dm-v">${escapeHtml(m.text)}</strong>
      <span class="v3dm-t">${escapeHtml(m.tierLabel)}</span>
    </div>`).join('');

  const neighborsHtml = neighbors.length
    ? neighbors.map((nb) => {
        const badge = relationBadge(nb.relation);
        return `
          <div class="v3d-nb">
            <span class="v3d-nb-flag">${renderFlagSvg(nb.code, { size: 22, name: nb.display_name })}</span>
            <span class="v3d-nb-name">${escapeHtml(nb.display_name || nb.code)}</span>
            <span class="v3d-nb-rel ${badge.cls}">${escapeHtml(badge.text)}</span>
          </div>`;
      }).join('')
    : '<span class="v3d-nb-empty">周边列强态势将在开局时载入。</span>';

  const modelRows = models.length
    ? models.slice(0, 6).map((item) => `
      <div class="msd-model-item">
        <div class="msd-model-head">
          <span class="msd-model-name">${escapeHtml(item.label)}</span>
          ${item.algo ? `<span class="msd-model-algo">${escapeHtml(item.algo)}</span>` : ''}
        </div>
        ${item.role ? `<p class="msd-model-role">${escapeHtml(item.role)}</p>` : ''}
      </div>`).join('')
    : '<p class="msd-empty">全部核心机器学习模型将在开局时于本地载入。</p>';

  return `
    <div class="v3s-hero">
      <img class="v3s-hero-img" src="${escapeHtml(bannerSrc)}" alt="" decoding="async">
      <div class="v3s-hero-scrim" aria-hidden="true"></div>
      <div class="v3s-hero-content">
        <div class="v3d-flag-wrap">${renderFlagSvg(flagCode, { size: 58, name: era.player_country_name })}</div>
        <div class="v3d-titles">
          <div class="v3d-kicker">
            <span class="v3d-rank-pill">${escapeHtml(rankMeta.rank)} · ${escapeHtml(rankMeta.tag)}</span>
            <span>${escapeHtml(yearRange(era.start_year, era.end_year))} · ${Number(era.total_turns) || '—'} 回合</span>
          </div>
          <h3>${escapeHtml(era.player_country_name || era.player_country || '')}<em>${escapeHtml(era.title || '')}</em></h3>
          ${era.subtitle ? `<p class="v3s-subtitle">${escapeHtml(era.subtitle)}</p>` : ''}
        </div>
        <span class="msc-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '标准')}</span>
      </div>
    </div>

    <div class="v3d-metrics v3s-metrics" aria-label="开局四维物理国力快照">${metricTilesHtml}</div>

    <div class="v3s-columns">
      <div class="v3s-story-col overlay-scroll">
        <div class="v3s-sec-title">时代局势与治国背景</div>
        <div class="msd-story">${paragraphs(era.full_story || era.short_pitch)}</div>
        <div class="msd-objectives">
          <div class="msd-obj is-victory">
            <span class="msd-obj-tag">胜</span>
            <span>${escapeHtml(objectivesText(era, 'victory'))}</span>
          </div>
          <div class="msd-obj is-defeat">
            <span class="msd-obj-tag">败</span>
            <span>${escapeHtml(objectivesText(era, 'defeat'))}</span>
          </div>
        </div>
        <div class="v3d-neighbors-block">
          <span class="v3d-sec-k">周边列强初始态度</span>
          <div class="v3d-neighbors">${neighborsHtml}</div>
        </div>
        ${era.regime_summary ? `
        <div class="v3s-regime-box">
          <div class="v3s-reg-head">
            <span class="v3s-reg-k">${escapeHtml(era.regime_summary.institution_name || '专属政体')}</span>
            <strong class="v3s-reg-name">${escapeHtml(era.regime_summary.regime_name || '')}</strong>
          </div>
          <div class="v3s-reg-drivers">
            ${(era.regime_summary.ml_drivers || []).map((d) => `<span class="v3s-reg-pill">${escapeHtml(d)}</span>`).join('')}
          </div>
          <p class="v3s-reg-rule">${escapeHtml(era.regime_summary.rule_summary || '')}</p>
          ${Array.isArray(era.regime_summary.action_titles) && era.regime_summary.action_titles.length ? `
          <div class="v3s-reg-actions">专属大决议：${era.regime_summary.action_titles.map((t) => `<em>${escapeHtml(t)}</em>`).join(' · ')}</div>` : ''}
        </div>` : ''}
      </div>

      <aside class="v3s-models-col overlay-scroll" aria-label="本剧本标志性机器学习模型">
        <div class="v3s-sec-title">标志性机器学习模型（${models.length}）</div>
        <div class="msd-model-list">${modelRows}</div>
      </aside>
    </div>`;
}

function objectivesText(era, kind) {
  const objectives = era?.objectives || {};
  if (kind === 'victory') return objectives.victory || '在回合结束前达成时代核心国力目标';
  return objectives.defeat || '任一核心指标跌破失败红线并耗尽危机宽限回合';
}

function renderOverviewGridHtml(catalog) {
  if (!catalog.length) {
    return '<div class="menu-sc-empty">剧本目录尚未就绪，请稍候或确认本地服务已启动。</div>';
  }
  return catalog.map((era, index) => {
    const flagCode = era.flag_id || era.player_country;
    const bannerSrc = ERA_BANNER_SRC[era.era_id] || 'assets/menu/bg_main.jpg';
    const rankMeta = ERA_RANK_META[era.era_id] || { rank: '历史政体', tag: '经典推演', badge: '' };
    return `
      <button type="button"
              class="menu-sc-card v3-pillar"
              data-era="${escapeHtml(era.era_id)}"
              aria-pressed="false"
              aria-label="展开 ${escapeHtml(era.player_country_name || '')}（${escapeHtml(era.title || '')}）国家全貌">
        <span class="v3c-corner tl" aria-hidden="true"></span>
        <span class="v3c-corner tr" aria-hidden="true"></span>
        <span class="v3c-corner bl" aria-hidden="true"></span>
        <span class="v3c-corner br" aria-hidden="true"></span>
        <span class="v3p-art">
          <img class="msc-art-img" src="${escapeHtml(bannerSrc)}" alt="" loading="eager" decoding="async">
          <span class="msc-art-scrim" aria-hidden="true"></span>
          <span class="msc-top">
            <span class="v3p-index">推荐 ${String(index + 1).padStart(2, '0')}</span>
            <span class="msc-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '标准')}</span>
          </span>
        </span>
        <span class="v3p-crest">${renderFlagSvg(flagCode, { size: 54, name: era.player_country_name })}</span>
        <span class="v3p-body">
          <span class="v3p-rank">◆ ${escapeHtml(rankMeta.rank)} · ${escapeHtml(rankMeta.tag)} ◆</span>
          <strong class="v3p-country">${escapeHtml(era.player_country_name || era.player_country || '')}</strong>
          <span class="v3p-era">${escapeHtml(era.title || '')}</span>
          <span class="v3p-years">${escapeHtml(yearRange(era.start_year, era.end_year))} · ${Number(era.total_turns) || '—'} 回合</span>
          ${era.regime_summary?.regime_name ? `<span class="v3p-regime">${escapeHtml(era.regime_summary.regime_name)}</span>` : ''}
          <span class="v3p-orn" aria-hidden="true"><i></i></span>
          <span class="v3p-pitch">${escapeHtml(era.short_pitch || '')}</span>
          <span class="v3p-cta">点击展开国家全貌 ▸</span>
        </span>
      </button>`;
  }).join('');
}

function renderSwitcherCardsHtml(catalog) {
  return catalog.map((era) => {
    const active = era.era_id === selectedEraId;
    const flagCode = era.flag_id || era.player_country;
    const bannerSrc = ERA_BANNER_SRC[era.era_id] || 'assets/menu/bg_main.jpg';
    const rankMeta = ERA_RANK_META[era.era_id] || { rank: '历史政体', tag: '' };
    return `
      <button type="button"
              class="menu-sc-card v3-mini-card${active ? ' is-selected' : ''}"
              data-era="${escapeHtml(era.era_id)}"
              aria-pressed="${String(active)}"
              aria-label="切换至 ${escapeHtml(era.player_country_name || '')}">
        <img class="v3m-bg" src="${escapeHtml(bannerSrc)}" alt="" decoding="async">
        <span class="v3m-scrim" aria-hidden="true"></span>
        <span class="v3m-inner">
          <span class="v3m-flag">${renderFlagSvg(flagCode, { size: 32, name: era.player_country_name })}</span>
          <span class="v3m-copy">
            <span class="v3m-top">
              <strong class="v3m-country">${escapeHtml(era.player_country_name || era.player_country || '')}</strong>
              ${active ? '<span class="msc-selected-tag">展开</span>' : `<span class="v3m-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '')}</span>`}
            </span>
            <span class="v3m-era">${escapeHtml(era.title || '')} · ${escapeHtml(yearRange(era.start_year, era.end_year))}</span>
            <span class="v3m-rank">${escapeHtml(rankMeta.rank)}</span>
          </span>
        </span>
      </button>`;
  }).join('');
}

function renderScenariosView(catalog, error) {
  const lockedEra = (selectedEraId && catalog.find((era) => era.era_id === selectedEraId)) || null;
  const isExpanded = Boolean(lockedEra);
  const diff = difficultyMeta(selectedDifficulty);

  const diffPills = DIFFICULTY_OPTIONS.map((opt) => {
    const isSelected = opt.id === selectedDifficulty;
    return `
      <button type="button"
              class="menu-diff-pill${isSelected ? ' is-active' : ''}${opt.id === 'hardcore' ? ' is-hardcore' : ''}"
              role="radio"
              aria-checked="${String(isSelected)}"
              data-difficulty="${opt.id}"
              title="${escapeHtml(opt.note)}">
        ${escapeHtml(opt.label)}
      </button>`;
  }).join('');

  return `
    <div class="menu-scenarios-view vic-scenarios-view${isExpanded ? ' is-expanded' : ' is-overview'} menu-view-enter">
      <header class="menu-sc-bar vic-bar">
        <div class="vic-bar-left">
          ${isExpanded
            ? `<button type="button" class="menu-back-btn" data-menu-act="overview">← 返回四国总览</button>
               <button type="button" class="menu-back-btn menu-back-subtle" data-menu-act="back">主菜单</button>`
            : '<button type="button" class="menu-back-btn" data-menu-act="back">← 返回主菜单</button>'}
        </div>
        <div class="menu-sc-heading">
          <h2>${isExpanded ? `${escapeHtml(lockedEra.player_country_name)} · 国家全貌档案` : '选择推荐国家'}</h2>
          <p>${isExpanded ? '左侧可随时切换其他推荐国家 · 确认挑战难度后即可启程治国' : '维多利亚大战略剧本台 · 悬停预览时代画卷，点击任意竖卡展开国家全貌'}</p>
        </div>
        <div class="menu-diff-group" role="radiogroup" aria-label="对局难度">
          <span class="menu-diff-label">难度</span>
          <div class="menu-diff-pills">${diffPills}</div>
        </div>
      </header>

      ${error ? `<div class="menu-error" role="alert">${escapeHtml(error)}</div>` : ''}

      ${isExpanded
        ? `<div class="vic-expanded-stage">
             <div class="vic-switcher" role="list" aria-label="切换推荐国家">${renderSwitcherCardsHtml(catalog)}</div>
             <aside class="vic-showcase" aria-label="国家全貌与开局档案">
               <section class="menu-sc-detail v3s-main" id="menu-sc-detail" aria-live="polite">
                 ${scenarioDetailHtml(lockedEra)}
               </section>
               <footer class="v3d-foot">
                 <div class="menu-sc-selection">
                   <div class="mss-line">
                     <span class="mss-k">当前执政</span>
                     <strong class="mss-era" id="menu-locked-era">${escapeHtml(lockedEra.player_country_name)} · ${escapeHtml(lockedEra.title)}</strong>
                     <span class="mss-diff-chip${selectedDifficulty === 'hardcore' ? ' is-hardcore' : ''}" id="menu-locked-diff">${escapeHtml(diff.shortLabel)}</span>
                   </div>
                   <p class="mss-note" id="menu-diff-note">${escapeHtml(diff.note)}</p>
                 </div>
                 <button type="button" class="menu-btn menu-btn-primary menu-launch-btn v3d-launch-btn" data-menu-act="launch">
                   <span class="mb-label">执掌 ${escapeHtml(lockedEra.player_country_name)} · 开始游戏</span>
                   <span class="mb-sub">时代剧本：${escapeHtml(lockedEra.title)} · ${Number(lockedEra.total_turns) || '—'} 回合</span>
                 </button>
               </footer>
             </aside>
           </div>`
        : `<div class="menu-sc-grid vic-overview-grid" role="list" aria-label="四个推荐历史国家剧本">
             ${renderOverviewGridHtml(catalog)}
           </div>`}
    </div>`;
}

function renderLoadingView(note) {
  return `
    <div class="menu-loading-view menu-view-enter" role="status" aria-live="polite">
      <div class="menu-crest menu-crest-sm">${crestSvg()}</div>
      <div class="ml-title">正在载入历史剧本 · 初始化本地模型包…</div>
      <div class="ml-bar"><i></i></div>
      <div class="ml-note">${escapeHtml(note)}</div>
    </div>`;
}

function syncSelectionUI(rootEl) {
  const catalog = eraCatalog();
  const lockedEra = (selectedEraId && catalog.find((era) => era.era_id === selectedEraId)) || null;
  const diff = difficultyMeta(selectedDifficulty);

  rootEl.querySelectorAll('[data-difficulty]').forEach((btn) => {
    const isActive = btn.dataset.difficulty === selectedDifficulty;
    btn.classList.toggle('is-active', isActive);
    btn.setAttribute('aria-checked', String(isActive));
  });

  const lockedEraEl = rootEl.querySelector('#menu-locked-era');
  if (lockedEraEl) {
    lockedEraEl.textContent = lockedEra
      ? `${lockedEra.player_country_name} · ${lockedEra.title}`
      : '未选择国家';
  }
  const lockedDiffEl = rootEl.querySelector('#menu-locked-diff');
  if (lockedDiffEl) {
    lockedDiffEl.textContent = diff.shortLabel;
    lockedDiffEl.classList.toggle('is-hardcore', selectedDifficulty === 'hardcore');
  }
  const diffNoteEl = rootEl.querySelector('#menu-diff-note');
  if (diffNoteEl) diffNoteEl.textContent = diff.note;

  const launchBtn = rootEl.querySelector('[data-menu-act="launch"]');
  if (launchBtn) {
    launchBtn.disabled = !lockedEra;
    const label = launchBtn.querySelector('.mb-label');
    const sub = launchBtn.querySelector('.mb-sub');
    if (label) label.textContent = lockedEra ? `执掌 ${lockedEra.player_country_name} · 开始游戏` : '开始游戏';
    if (sub) sub.textContent = lockedEra ? `时代剧本：${lockedEra.title} · ${Number(lockedEra.total_turns) || '—'} 回合` : '请先选择国家';
  }
}

async function launchSelectedEra() {
  const catalog = eraCatalog();
  const targetId = ensureSelectedEra(catalog);
  if (!targetId) return;
  const difficulty = selectedDifficulty === 'hardcore' ? 'hardcore' : 'standard';
  store.setGame({ difficulty });
  const { startEra } = await import('../game.js');
  void startEra(targetId, { showIntro: true, difficulty });
}

function renderStage(rootEl, view, { loading = '', error = '' } = {}) {
  const stage = rootEl.querySelector('.menu-stage');
  if (!stage) return;
  const catalog = eraCatalog();
  const canResume = Boolean(store.game.eraId);
  currentView = view;
  hoveredEraId = '';
  rootEl.dataset.view = loading ? 'loading' : view;

  if (loading) {
    setActiveBackdrop(rootEl, selectedEraId || 'main');
    stage.innerHTML = renderLoadingView(loading);
    return;
  }

  if (view === 'scenarios') {
    const validSelected = selectedEraId && catalog.some((era) => era.era_id === selectedEraId);
    if (!validSelected) selectedEraId = '';
    setActiveBackdrop(rootEl, selectedEraId || 'main');
    stage.innerHTML = renderScenariosView(catalog, error);
  } else {
    setActiveBackdrop(rootEl, 'main');
    stage.innerHTML = renderTitleView(catalog, canResume, error);
  }
}

function bindMenuEvents(rootEl) {
  const ERA_CARD_SEL = '.menu-sc-card[data-era]';
  const QUICK_ERA_SEL = '.menu-quick-era[data-quick-era]';

  rootEl.addEventListener('click', async (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;

    const quickBtn = target.closest(QUICK_ERA_SEL);
    if (quickBtn && rootEl.contains(quickBtn)) {
      const qEra = quickBtn.dataset.quickEra || '';
      if (qEra) selectedEraId = qEra;
      renderStage(rootEl, 'scenarios');
      return;
    }

    const diffBtn = target.closest('[data-difficulty]');
    if (diffBtn && rootEl.contains(diffBtn)) {
      selectedDifficulty = diffBtn.dataset.difficulty === 'hardcore' ? 'hardcore' : 'standard';
      store.setGame({ difficulty: selectedDifficulty });
      syncSelectionUI(rootEl);
      return;
    }

    const eraButton = target.closest(ERA_CARD_SEL);
    if (eraButton && rootEl.contains(eraButton)) {
      const nextEra = eraButton.dataset.era || '';
      if (!nextEra) return;
      selectedEraId = nextEra;
      hoveredEraId = '';
      renderStage(rootEl, 'scenarios');
      return;
    }

    const actBtn = target.closest('[data-menu-act]');
    const act = actBtn && rootEl.contains(actBtn) ? actBtn.dataset.menuAct : '';
    if (!act) return;

    if (act === 'start') {
      selectedEraId = '';
      renderStage(rootEl, 'scenarios');
    } else if (act === 'overview') {
      selectedEraId = '';
      renderStage(rootEl, 'scenarios');
    } else if (act === 'back') {
      renderStage(rootEl, 'main');
    } else if (act === 'resume') {
      closeOverlay(MENU_ID);
    } else if (act === 'launch') {
      await launchSelectedEra();
    } else if (act === 'tutorial') {
      closeOverlay(MENU_ID);
      const { startTutorial } = await import('./tutorial.js');
      void startTutorial();
    } else if (act === 'guide') {
      const { openGuide } = await import('./guide.js');
      void openGuide();
    }
  });

  rootEl.addEventListener('dblclick', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const eraButton = target?.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton)) return;
    selectedEraId = eraButton.dataset.era || selectedEraId;
    void launchSelectedEra();
  });

  rootEl.addEventListener('pointerover', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;

    const quickBtn = target.closest(QUICK_ERA_SEL);
    if (quickBtn && rootEl.contains(quickBtn) && currentView === 'main') {
      const qEra = quickBtn.dataset.quickEra || '';
      if (qEra) setActiveBackdrop(rootEl, qEra);
      return;
    }

    const eraButton = target.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton) || currentView !== 'scenarios') return;
    const eraId = eraButton.dataset.era || '';
    if (!eraId || eraId === hoveredEraId) return;
    hoveredEraId = eraId;
    setActiveBackdrop(rootEl, hoveredEraId);
  });

  rootEl.addEventListener('pointerout', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;

    const quickBtn = target.closest(QUICK_ERA_SEL);
    if (quickBtn && rootEl.contains(quickBtn) && currentView === 'main') {
      const nextQuick = event.relatedTarget instanceof Element
        ? event.relatedTarget.closest(QUICK_ERA_SEL)
        : null;
      if (!nextQuick || !rootEl.contains(nextQuick)) {
        setActiveBackdrop(rootEl, 'main');
      }
      return;
    }

    const eraButton = target?.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton) || currentView !== 'scenarios') return;
    const nextCard = event.relatedTarget instanceof Element
      ? event.relatedTarget.closest(ERA_CARD_SEL)
      : null;
    if (nextCard && rootEl.contains(nextCard)) return;
    if (hoveredEraId) {
      hoveredEraId = '';
      setActiveBackdrop(rootEl, selectedEraId || 'main');
    }
  });

  rootEl.addEventListener('focusin', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;
    const quickBtn = target.closest(QUICK_ERA_SEL);
    if (quickBtn && rootEl.contains(quickBtn) && currentView === 'main') {
      setActiveBackdrop(rootEl, quickBtn.dataset.quickEra || 'main');
      return;
    }
    const eraButton = target.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton) || currentView !== 'scenarios') return;
    const eraId = eraButton.dataset.era || '';
    if (eraId) setActiveBackdrop(rootEl, eraId);
  });
}

function mountMenu(view, { loading = '', error = '' } = {}) {
  const canClose = Boolean(store.game.eraId);
  if (store.game.difficulty === 'hardcore' || store.game.difficulty === 'standard') {
    selectedDifficulty = store.game.difficulty;
  }

  // 已打开主菜单时就地刷新舞台内容，避免卸载重建造成底层地图一帧闪烁
  if (isOverlayOpen(MENU_ID) && menuRootEl && menuRootEl.isConnected) {
    renderStage(menuRootEl, view, { loading, error });
    return;
  }

  menuRootEl = openOverlay({
    id: MENU_ID,
    className: 'menu-root',
    fullscreen: true,
    scrim: false,
    dismissible: canClose,
    html: `
      <div class="menu-backdrop" aria-hidden="true">
        ${backdropLayersHtml()}
        ${astrolabeOverlaySvg()}
        <canvas class="menu-motes" aria-hidden="true"></canvas>
        <div class="menu-vignette"></div>
      </div>
      ${canClose ? '<button type="button" class="menu-close" data-overlay-close aria-label="返回当前对局">×</button>' : ''}
      <main class="menu-stage" aria-label="跨时代治国模拟主菜单"></main>`,
    onMount: (rootEl) => {
      menuRootEl = rootEl;
      stopMotesFn = startGoldMotes(rootEl);
      bindMenuEvents(rootEl);
      renderStage(rootEl, view, { loading, error });
    },
    onClose: () => {
      if (stopMotesFn) {
        stopMotesFn();
        stopMotesFn = null;
      }
      menuRootEl = null;
      hoveredEraId = '';
    },
  });
}

export function openMainMenu(view = 'main') {
  if (view === 'scenarios') selectedEraId = '';
  mountMenu(view);
}

export function showMenuLoading(note) {
  mountMenu('scenarios', { loading: note });
}

export function showMenuError(message) {
  mountMenu('scenarios', { error: message });
}

export function closeMainMenu() {
  closeOverlay(MENU_ID);
}

export function isMainMenuOpen() {
  return isOverlayOpen(MENU_ID);
}

/* -------------------------------------------------------------- 开局简报 */

export function openIntroBriefing() {
  const { eraMeta, introBriefing, playerCode, playerName, year, totalTurns } = store.game;
  const briefing = introBriefing || {};
  const objectives = briefing.objectives || {};
  const models = Array.isArray(briefing.ml_overview) ? briefing.ml_overview : [];

  const modelsHtml = models.length
    ? `<div class="intro-model-grid">${models.map((item, index) => {
      const key = String(item.model || '');
      const meta = MODEL_META[key] || {};
      return `
        <article class="intro-model-card">
          <div class="im-top">
            <span class="im-index">${String(index + 1).padStart(2, '0')}</span>
            <h3>${escapeHtml(meta.label || key)}</h3>
            <span class="im-algo">${escapeHtml(meta.algo || '')}</span>
          </div>
          <div class="im-chapter">《机器学习》第 ${escapeHtml(String(item.chapter ?? '—'))} 章 · ${escapeHtml(CHAPTER_TITLES[item.chapter] || '模型方法')}</div>
          <p class="im-role">${escapeHtml(item.role || '')}</p>
          <p class="im-where"><b>在哪里看：</b>${escapeHtml(whereToSee(key, item.where_to_see))}</p>
        </article>`;
    }).join('')}</div>`
    : '<p class="empty-note">本剧本的模型职责清单待载入。</p>';

  openOverlay({
    id: INTRO_ID,
    className: 'intro-card',
    html: `
      <div class="card-head">
        <div class="card-heading">
          <span class="card-eyebrow">御前简报 · ${escapeHtml(briefing.difficulty || '')}</span>
          <h2 class="card-title">${renderFlagSvg(playerCode, { size: 30, name: playerName })}${escapeHtml(playerName || '未知政权')}</h2>
          <p class="card-sub">${escapeHtml(eraMeta?.title || '')} · ${escapeHtml(eraMeta?.subtitle || '')} · ${Number(totalTurns) || '—'} 回合 · 起始 ${escapeHtml(yearFull(year))}</p>
        </div>
        <button type="button" class="card-close" data-overlay-close aria-label="关闭简报">×</button>
      </div>
      <div class="intro-tabs" role="tablist" aria-label="开局简报页签">
        <button type="button" class="intro-tab is-active" role="tab" id="intro-tab-story"
                aria-selected="true" aria-controls="intro-panel-story" data-intro-tab="story">
          <span class="it-index">Ⅰ</span>时代背景与历史危局
        </button>
        <button type="button" class="intro-tab" role="tab" id="intro-tab-models"
                aria-selected="false" aria-controls="intro-panel-models" data-intro-tab="models">
          <span class="it-index">Ⅱ</span>核心模型与算法职责
        </button>
      </div>
      <div class="intro-body overlay-scroll">
        <section id="intro-panel-story" role="tabpanel" aria-labelledby="intro-tab-story" data-intro-panel="story">
          <div class="intro-story">${paragraphs(briefing.full_story)}</div>
          <div class="intro-objectives">
            <article class="intro-objective is-victory">
              <span class="io-mark">胜</span>
              <div><h4>胜利条件</h4><p>${escapeHtml(objectives.victory || '待载入')}</p></div>
            </article>
            <article class="intro-objective is-defeat">
              <span class="io-mark">败</span>
              <div><h4>失败红线</h4><p>${escapeHtml(objectives.defeat || '待载入')}</p></div>
            </article>
          </div>
        </section>
        <section id="intro-panel-models" role="tabpanel" aria-labelledby="intro-tab-models" data-intro-panel="models" hidden>
          ${modelsHtml}
        </section>
      </div>
      <div class="card-foot">
        <span class="foot-hint">所有模型均在本地离线推理 · <kbd>Esc</kbd> 关闭</span>
        <div class="foot-actions">
          <button type="button" class="btn" data-intro-act="tutorial">先看操作教程</button>
          <button type="button" class="btn btn-primary" data-intro-act="start">开始治国</button>
        </div>
      </div>`,
    onMount: (card) => {
      const tabs = Array.from(card.querySelectorAll('[data-intro-tab]'));
      const panels = Array.from(card.querySelectorAll('[data-intro-panel]'));
      const switchTab = (name) => {
        for (const tab of tabs) {
          const active = tab.dataset.introTab === name;
          tab.classList.toggle('is-active', active);
          tab.setAttribute('aria-selected', String(active));
        }
        for (const panel of panels) {
          const active = panel.dataset.introPanel === name;
          panel.hidden = !active;
        }
      };
      for (const tab of tabs) {
        tab.addEventListener('click', () => switchTab(tab.dataset.introTab));
        tab.addEventListener('keydown', (event) => {
          if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
          event.preventDefault();
          const next = tab.dataset.introTab === 'story' ? 'models' : 'story';
          switchTab(next);
          card.querySelector(`[data-intro-tab="${next}"]`)?.focus({ preventScroll: true });
        });
      }

      card.addEventListener('click', async (event) => {
        const act = event.target.closest('[data-intro-act]')?.dataset.introAct;
        if (!act) return;
        closeOverlay(INTRO_ID);
        if (act === 'tutorial') {
          const { startTutorial } = await import('./tutorial.js');
          void startTutorial();
        }
      });
    },
  });
}

export function closeIntroBriefing() {
  closeOverlay(INTRO_ID);
}

export function isIntroOpen() {
  return isOverlayOpen(INTRO_ID);
}
