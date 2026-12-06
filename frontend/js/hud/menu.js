/**
 * hud/menu.js — 独立全屏主菜单（主标题页 / 四剧本选择页）/ 开局简报。
 *
 * 视觉与架构硬约束：
 *  - 独立 100vw × 100vh 全不透明黑曜海军蓝制图底纹 + 内联离线世界大陆轮廓与星盘罗盘环，
 *    通过 openOverlay({ fullscreen: true }) 挂载，彻底脱离 .card，无外边距、无黄色外框、
 *    不透出背后地图或 HUD；
 *  - 主标题页与剧本选择页在同一全屏容器内平滑切换，不卸载底幕、不闪烁；
 *  - 全离线、零外部 URL、简体中文界面。
 */

import { escapeHtml, yearRange, yearFull } from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { whereToSee } from '../i18n.js';
import { openOverlay, closeOverlay, isOverlayOpen } from '../overlay.js';
import { store } from '../state.js';

const MENU_ID = 'menu';
const INTRO_ID = 'intro';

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

let currentView = 'main';
let selectedEraId = '';
let hoveredEraId = '';
let selectedDifficulty = 'standard';
let menuRootEl = null;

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

/** 100% 离线内联 SVG：古典世界大陆轮廓 + 经纬网格 + 古铜星盘罗盘环。 */
function backdropSvg() {
  const ticks = [];
  for (let deg = 0; deg < 360; deg += 15) {
    const rad = (deg * Math.PI) / 180;
    const major = deg % 45 === 0;
    const r1 = major ? 316 : 324;
    const r2 = 336;
    const x1 = (800 + Math.cos(rad) * r1).toFixed(1);
    const y1 = (450 + Math.sin(rad) * r1).toFixed(1);
    const x2 = (800 + Math.cos(rad) * r2).toFixed(1);
    const y2 = (450 + Math.sin(rad) * r2).toFixed(1);
    ticks.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#d4a65a" stroke-width="${major ? 1.4 : 0.7}" opacity="${major ? 0.34 : 0.16}"/>`);
  }

  return `
    <svg class="menu-cartography" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false">
      <defs>
        <radialGradient id="menu-astrolabe-glow" cx="50%" cy="46%" r="52%">
          <stop offset="0%" stop-color="#c99b52" stop-opacity="0.16"/>
          <stop offset="48%" stop-color="#203449" stop-opacity="0.12"/>
          <stop offset="100%" stop-color="#0b1117" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="menu-ring-gold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#e8c47c" stop-opacity="0.45"/>
          <stop offset="50%" stop-color="#a87b3c" stop-opacity="0.14"/>
          <stop offset="100%" stop-color="#e8c47c" stop-opacity="0.38"/>
        </linearGradient>
      </defs>

      <!-- 经纬弧线与导航罗盘射线 -->
      <g stroke="#8da6be" stroke-width="0.6" opacity="0.1" fill="none">
        <line x1="0" y1="180" x2="1600" y2="180"/>
        <line x1="0" y1="315" x2="1600" y2="315"/>
        <line x1="0" y1="450" x2="1600" y2="450" stroke-dasharray="6 6"/>
        <line x1="0" y1="585" x2="1600" y2="585"/>
        <line x1="0" y1="720" x2="1600" y2="720"/>
        <line x1="200" y1="0" x2="200" y2="900"/>
        <line x1="400" y1="0" x2="400" y2="900"/>
        <line x1="600" y1="0" x2="600" y2="900"/>
        <line x1="800" y1="0" x2="800" y2="900" stroke-dasharray="6 6"/>
        <line x1="1000" y1="0" x2="1000" y2="900"/>
        <line x1="1200" y1="0" x2="1200" y2="900"/>
        <line x1="1400" y1="0" x2="1400" y2="900"/>
        <path d="M0 110 Q800 220 1600 110"/>
        <path d="M0 790 Q800 680 1600 790"/>
      </g>

      <!-- 古典世界大陆剪影（纯离线矢量，营造大战略制图桌面氛围） -->
      <g fill="#192838" stroke="#c89b54" stroke-width="1" stroke-opacity="0.22" opacity="0.72">
        <!-- 北美与格陵兰 -->
        <path d="M98 168 L175 138 L268 148 L334 186 L362 232 L322 276 L296 322 L254 358 L230 398 L268 430 L248 456 L204 426 L166 376 L132 326 L108 262 Z"/>
        <path d="M366 96 L432 82 L476 116 L444 166 L384 156 Z"/>
        <!-- 南美 -->
        <path d="M268 476 L326 468 L382 508 L412 562 L386 632 L352 708 L322 778 L296 764 L290 688 L268 614 L244 548 Z"/>
        <!-- 欧洲与地中海北岸 -->
        <path d="M640 248 L676 206 L732 184 L792 162 L858 176 L886 218 L858 258 L822 278 L792 316 L760 326 L736 298 L704 316 L666 306 L646 280 Z"/>
        <!-- 斯堪的纳维亚与不列颠 -->
        <path d="M726 118 L786 102 L826 132 L800 174 L746 168 Z"/>
        <path d="M636 196 L658 188 L666 220 L642 230 Z"/>
        <!-- 非洲 -->
        <path d="M642 356 L716 344 L794 356 L868 386 L916 446 L894 522 L856 594 L824 686 L786 724 L748 676 L722 596 L686 524 L628 478 L616 416 Z"/>
        <!-- 欧亚腹地、阿拉伯、印度与东亚 -->
        <path d="M876 164 L986 138 L1128 134 L1264 154 L1388 184 L1456 226 L1420 278 L1366 322 L1344 374 L1292 418 L1234 452 L1190 426 L1144 470 L1088 430 L1046 488 L1004 440 L956 418 L912 364 L868 338 L856 266 Z"/>
        <!-- 日本与朝鲜半岛、东南亚群岛、大洋洲 -->
        <path d="M1392 292 L1418 282 L1432 326 L1404 354 L1384 332 Z"/>
        <path d="M1268 492 L1328 504 L1366 534 L1312 544 L1262 522 Z"/>
        <path d="M1284 584 L1376 574 L1448 616 L1456 688 L1404 742 L1324 736 L1274 686 L1264 624 Z"/>
      </g>

      <!-- 星盘同心罗盘环 -->
      <circle cx="800" cy="450" r="460" fill="url(#menu-astrolabe-glow)"/>
      <g fill="none">
        <circle cx="800" cy="450" r="392" stroke="url(#menu-ring-gold)" stroke-width="0.9" stroke-dasharray="3 9"/>
        <circle cx="800" cy="450" r="336" stroke="url(#menu-ring-gold)" stroke-width="1.2"/>
        <circle cx="800" cy="450" r="316" stroke="#d4a65a" stroke-width="0.6" opacity="0.22"/>
        <circle cx="800" cy="450" r="244" stroke="#d4a65a" stroke-width="0.7" opacity="0.16" stroke-dasharray="10 6"/>
        <ellipse cx="800" cy="450" rx="442" ry="188" stroke="#d4a65a" stroke-width="0.7" opacity="0.14" transform="rotate(-14 800 450)"/>
        <ellipse cx="800" cy="450" rx="442" ry="188" stroke="#8da6be" stroke-width="0.6" opacity="0.12" transform="rotate(16 800 450)"/>
      </g>
      <g>${ticks.join('')}</g>

      <!-- 四方位星芒刻度 -->
      <g fill="#d4a65a" opacity="0.28">
        <polygon points="800,88 806,112 800,106 794,112"/>
        <polygon points="800,812 806,788 800,794 794,788"/>
        <polygon points="438,450 462,444 456,450 462,456"/>
        <polygon points="1162,450 1138,444 1144,450 1138,456"/>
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

function renderTitleView(canResume, error) {
  return `
    <div class="menu-title-view menu-view-enter">
      <div class="menu-crest">${crestSvg()}</div>
      <p class="menu-eyebrow">历史大战略沙盘 · 经典机器学习引擎</p>
      <h1 class="menu-title">跨时代治国模拟</h1>
      <p class="menu-subtitle">真实历史面板 × 经典机器学习驱动的跨时代治国推演</p>
      <div class="menu-ornament" aria-hidden="true"><i></i><span>◆</span><i></i></div>
      ${error ? `<div class="menu-error" role="alert">${escapeHtml(error)}</div>` : ''}
      <nav class="menu-nav-stack" aria-label="主菜单导航">
        <button type="button" class="menu-btn menu-btn-primary" data-menu-act="start">
          <span class="mb-label">开始游戏</span>
          <span class="mb-sub">选择历史时代与难度</span>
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
        <span>《机器学习》第 3–10 章</span>
      </footer>
    </div>`;
}

function scenarioDetailHtml(era) {
  if (!era) {
    return `
      <div class="menu-sc-detail-empty">
        <p>请从上方四段历史时代中选择一个剧本。</p>
      </div>`;
  }
  const flagCode = era.flag_id || era.player_country;
  const objectives = era.objectives || {};
  const models = resolveModelBadges(era);
  const isLocked = era.era_id === selectedEraId;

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
    <div class="msd-story-col overlay-scroll">
      <div class="msd-head">
        <div class="msd-flag">${renderFlagSvg(flagCode, { size: 42, name: era.player_country_name })}</div>
        <div class="msd-titles">
          <div class="msd-kicker">
            <span>${isLocked ? '已锁定剧本' : '悬停预览'}</span>
            <span>·</span>
            <span>${escapeHtml(yearRange(era.start_year, era.end_year))}</span>
            <span>·</span>
            <span>${Number(era.total_turns) || '—'} 回合</span>
          </div>
          <h3>${escapeHtml(era.title || '')}<em>${escapeHtml(era.player_country_name || era.player_country || '')}</em></h3>
        </div>
        <span class="msc-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '标准')}</span>
      </div>
      <div class="msd-story">${paragraphs(era.full_story || era.short_pitch)}</div>
      <div class="msd-objectives">
        <div class="msd-obj is-victory">
          <span class="msd-obj-tag">胜</span>
          <span>${escapeHtml(objectives.victory || '在回合结束前达成时代核心国力目标')}</span>
        </div>
        <div class="msd-obj is-defeat">
          <span class="msd-obj-tag">败</span>
          <span>${escapeHtml(objectives.defeat || '任一核心指标跌破失败红线并耗尽危机宽限回合')}</span>
        </div>
      </div>
    </div>
    <aside class="msd-models-col overlay-scroll" aria-label="本剧本标志性机器学习模型">
      <div class="msd-col-title">标志性机器学习模型</div>
      <div class="msd-model-list">${modelRows}</div>
    </aside>`;
}

function scenarioCardsHtml(catalog) {
  if (!catalog.length) {
    return '<div class="menu-sc-empty">剧本目录尚未就绪，请稍候或确认本地服务已启动。</div>';
  }
  return catalog.map((era, index) => {
    const active = era.era_id === selectedEraId;
    const flagCode = era.flag_id || era.player_country;
    const models = resolveModelBadges(era).slice(0, 3);
    const pills = models.map((item) => `<span class="msc-model-pill">${escapeHtml(item.algo || item.label)}</span>`).join('');
    return `
      <button type="button"
              class="menu-sc-card${active ? ' is-selected' : ''}"
              data-era="${escapeHtml(era.era_id)}"
              aria-pressed="${String(active)}"
              aria-label="${escapeHtml(era.title)}，执掌${escapeHtml(era.player_country_name || '')}">
        <span class="msc-top">
          <span class="msc-index">剧本 ${String(index + 1).padStart(2, '0')}</span>
          <span class="msc-badges">
            ${active ? '<span class="msc-selected-tag">已选</span>' : ''}
            <span class="msc-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '未评级')}</span>
          </span>
        </span>
        <span class="msc-protag">
          <span class="msc-flag">${renderFlagSvg(flagCode, { size: 40, name: era.player_country_name })}</span>
          <span class="msc-protag-text">
            <strong class="msc-country">${escapeHtml(era.player_country_name || era.player_country || '')}</strong>
            <span class="msc-years">${escapeHtml(yearRange(era.start_year, era.end_year))} · ${Number(era.total_turns) || '—'} 回合</span>
          </span>
        </span>
        <span class="msc-title">${escapeHtml(era.title || '')}</span>
        ${era.subtitle ? `<span class="msc-subtitle">${escapeHtml(era.subtitle)}</span>` : ''}
        <span class="msc-pitch">${escapeHtml(era.short_pitch || '')}</span>
        ${pills ? `<span class="msc-models">${pills}</span>` : ''}
      </button>`;
  }).join('');
}

function renderScenariosView(catalog, error) {
  ensureSelectedEra(catalog);
  const activeEra = catalog.find((era) => era.era_id === (hoveredEraId || selectedEraId)) || catalog[0] || null;
  const lockedEra = catalog.find((era) => era.era_id === selectedEraId) || catalog[0] || null;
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
    <div class="menu-scenarios-view menu-view-enter">
      <header class="menu-sc-bar">
        <button type="button" class="menu-back-btn" data-menu-act="back">← 返回主菜单</button>
        <div class="menu-sc-heading">
          <h2>选择历史时代剧本</h2>
          <p>悬停查看历史背景与核心模型 · 点击锁定剧本后开始推演</p>
        </div>
        <div class="menu-diff-group" role="radiogroup" aria-label="对局难度">
          <span class="menu-diff-label">对局难度</span>
          <div class="menu-diff-pills">${diffPills}</div>
        </div>
      </header>

      ${error ? `<div class="menu-error" role="alert">${escapeHtml(error)}</div>` : ''}

      <div class="menu-sc-grid" role="list" aria-label="四个历史时代剧本">
        ${scenarioCardsHtml(catalog)}
      </div>

      <section class="menu-sc-detail" id="menu-sc-detail" aria-live="polite">
        ${scenarioDetailHtml(activeEra)}
      </section>

      <footer class="menu-sc-foot">
        <div class="menu-sc-selection">
          <div class="mss-line">
            <span class="mss-k">当前锁定</span>
            <strong class="mss-era" id="menu-locked-era">${escapeHtml(lockedEra ? `${lockedEra.title} · ${lockedEra.player_country_name}` : '未选择剧本')}</strong>
            <span class="mss-diff-chip${selectedDifficulty === 'hardcore' ? ' is-hardcore' : ''}" id="menu-locked-diff">${escapeHtml(diff.shortLabel)}</span>
          </div>
          <p class="mss-note" id="menu-diff-note">${escapeHtml(diff.note)}</p>
        </div>
        <button type="button" class="menu-btn menu-btn-primary menu-launch-btn" data-menu-act="launch" ${lockedEra ? '' : 'disabled'}>
          <span class="mb-label">开始游戏</span>
          <span class="mb-sub">${lockedEra ? `执掌 ${escapeHtml(lockedEra.player_country_name)}` : '请先选择剧本'}</span>
        </button>
      </footer>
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

function updateScenarioPreview(rootEl, eraId) {
  const catalog = eraCatalog();
  const target = catalog.find((era) => era.era_id === eraId)
    || catalog.find((era) => era.era_id === selectedEraId)
    || catalog[0]
    || null;
  const detailBox = rootEl.querySelector('#menu-sc-detail');
  if (detailBox) detailBox.innerHTML = scenarioDetailHtml(target);
}

function syncSelectionUI(rootEl) {
  const catalog = eraCatalog();
  const lockedEra = catalog.find((era) => era.era_id === selectedEraId) || null;
  const diff = difficultyMeta(selectedDifficulty);

  rootEl.querySelectorAll('.menu-sc-card').forEach((card) => {
    const isSelected = card.dataset.era === selectedEraId;
    card.classList.toggle('is-selected', isSelected);
    card.setAttribute('aria-pressed', String(isSelected));
    const badges = card.querySelector('.msc-badges');
    if (badges) {
      const existingTag = badges.querySelector('.msc-selected-tag');
      if (isSelected && !existingTag) {
        badges.insertAdjacentHTML('afterbegin', '<span class="msc-selected-tag">已选</span>');
      } else if (!isSelected && existingTag) {
        existingTag.remove();
      }
    }
  });

  rootEl.querySelectorAll('[data-difficulty]').forEach((btn) => {
    const isActive = btn.dataset.difficulty === selectedDifficulty;
    btn.classList.toggle('is-active', isActive);
    btn.setAttribute('aria-checked', String(isActive));
  });

  const lockedEraEl = rootEl.querySelector('#menu-locked-era');
  if (lockedEraEl) {
    lockedEraEl.textContent = lockedEra
      ? `${lockedEra.title} · ${lockedEra.player_country_name}`
      : '未选择剧本';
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
    const sub = launchBtn.querySelector('.mb-sub');
    if (sub) sub.textContent = lockedEra ? `执掌 ${lockedEra.player_country_name}` : '请先选择剧本';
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

  if (loading) {
    stage.innerHTML = renderLoadingView(loading);
    return;
  }
  stage.innerHTML = view === 'scenarios'
    ? renderScenariosView(catalog, error)
    : renderTitleView(canResume, error);
}

function bindMenuEvents(rootEl) {
  const ERA_CARD_SEL = '.menu-sc-card[data-era]';

  rootEl.addEventListener('click', async (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;

    const diffBtn = target.closest('[data-difficulty]');
    if (diffBtn && rootEl.contains(diffBtn)) {
      selectedDifficulty = diffBtn.dataset.difficulty === 'hardcore' ? 'hardcore' : 'standard';
      store.setGame({ difficulty: selectedDifficulty });
      syncSelectionUI(rootEl);
      return;
    }

    const eraButton = target.closest(ERA_CARD_SEL);
    if (eraButton && rootEl.contains(eraButton)) {
      selectedEraId = eraButton.dataset.era || '';
      hoveredEraId = '';
      syncSelectionUI(rootEl);
      updateScenarioPreview(rootEl, selectedEraId);
      return;
    }

    const actBtn = target.closest('[data-menu-act]');
    const act = actBtn && rootEl.contains(actBtn) ? actBtn.dataset.menuAct : '';
    if (!act) return;

    if (act === 'start') {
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
    const eraButton = target?.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton)) return;
    const eraId = eraButton.dataset.era || '';
    if (!eraId || eraId === hoveredEraId) return;
    hoveredEraId = eraId;
    updateScenarioPreview(rootEl, hoveredEraId);
  });

  rootEl.addEventListener('pointerout', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const eraButton = target?.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton)) return;
    const nextCard = event.relatedTarget instanceof Element
      ? event.relatedTarget.closest(ERA_CARD_SEL)
      : null;
    if (nextCard && rootEl.contains(nextCard)) return;
    if (hoveredEraId) {
      hoveredEraId = '';
      updateScenarioPreview(rootEl, selectedEraId);
    }
  });

  rootEl.addEventListener('focusin', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const eraButton = target?.closest(ERA_CARD_SEL);
    if (!eraButton || !rootEl.contains(eraButton)) return;
    const eraId = eraButton.dataset.era || '';
    if (eraId) updateScenarioPreview(rootEl, eraId);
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
        ${backdropSvg()}
        <div class="menu-vignette"></div>
      </div>
      ${canClose ? '<button type="button" class="menu-close" data-overlay-close aria-label="返回当前对局">×</button>' : ''}
      <main class="menu-stage" aria-label="跨时代治国模拟主菜单"></main>`,
    onMount: (rootEl) => {
      menuRootEl = rootEl;
      bindMenuEvents(rootEl);
      renderStage(rootEl, view, { loading, error });
    },
    onClose: () => {
      menuRootEl = null;
      hoveredEraId = '';
    },
  });
}

export function openMainMenu(view = 'main') {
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
