/**
 * hud/menu.js — 主菜单 / 剧本选择 / 开局简报。
 *
 * 硬约束（对应已确认的 10.A / 12.A）：
 *  - 主菜单背后是纯 CSS + 内联 SVG 的抽象底纹，不请求 GeoJSON、不调用 startEra，
 *    因此不会覆盖后端正在进行的对局（刷新即毁局是后端单进程状态机的固有行为）；
 *  - 开局只有 /api/models/guide 取剧本目录；
 *  - 载入剧本时的 2.8s 模型加载用就地 loading 态，失败就地显示错误条 + 重试，
 *    不用 toast（toast 会被菜单遮住，根因不可见）。
 */

import { escapeHtml, yearRange, yearFull } from '../format.js';
import { renderFlagSvg } from '../flags.js';
import { whereToSee } from '../i18n.js';
import { openOverlay, closeOverlay, isOverlayOpen } from '../overlay.js';
import { store } from '../state.js';

const MENU_ID = 'menu';
const INTRO_ID = 'intro';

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

/** 四时代纹章：纯内联 SVG，不依赖任何外部素材。 */
function crestSvg() {
  return `
    <svg viewBox="0 0 132 132" role="img" aria-label="编年史徽章">
      <defs>
        <linearGradient id="menu-gold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="var(--accent-strong)"/>
          <stop offset="1" stop-color="var(--accent)"/>
        </linearGradient>
      </defs>
      <circle cx="66" cy="66" r="60" fill="none" stroke="url(#menu-gold)" stroke-width="1.2" opacity=".7"/>
      <circle cx="66" cy="66" r="53" fill="var(--panel-solid)" stroke="url(#menu-gold)" stroke-width="2"/>
      <circle cx="66" cy="66" r="46" fill="none" stroke="url(#menu-gold)" stroke-width=".7" opacity=".45"/>
      <g stroke="url(#menu-gold)" fill="none" opacity=".85">
        <path d="M66 16v9M66 107v9M16 66h9M107 66h9"/>
      </g>
      <g fill="none" stroke="url(#menu-gold)" stroke-width="1.4" opacity=".7">
        <path d="M34 94c-6-9-8-19-6-29"/>
        <path d="M98 94c6-9 8-19 6-29"/>
      </g>
      <text x="66" y="74" text-anchor="middle" font-size="30" font-weight="700"
            fill="url(#menu-gold)" style="font-family:var(--font-display)">史</text>
      <text x="66" y="90" text-anchor="middle" font-size="7.5" letter-spacing="2.6"
            fill="var(--accent)" opacity=".85">编年史</text>
    </svg>`;
}

function eraCardsHtml(catalog) {
  return catalog.map((era, index) => `
    <button type="button" class="menu-era-card" data-era="${escapeHtml(era.era_id)}"
            aria-label="${escapeHtml(era.title)}，${escapeHtml(era.player_country_name || '')}">
      <span class="ec-top">
        <span class="ec-index">剧本 ${String(index + 1).padStart(2, '0')}</span>
        <span class="ec-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '未评级')}</span>
      </span>
      <span class="ec-title">${escapeHtml(era.title || '')}</span>
      <span class="ec-country">${escapeHtml(era.player_country_name || era.player_country || '')}</span>
      <span class="ec-years">${escapeHtml(yearRange(era.start_year, era.end_year))} · ${Number(era.total_turns) || '—'} 回合</span>
      <span class="ec-pitch">${escapeHtml(era.short_pitch || '')}</span>
    </button>`).join('');
}

function menuHtml(view, catalog, { loading, error }) {
  if (loading) {
    return `
      <div class="menu-inner">
        <div class="menu-loading" role="status" aria-live="polite">
          <div class="ml-title">正在载入剧本 · 训练模型包…</div>
          <div class="ml-bar"><i></i></div>
          <div class="ml-note">${escapeHtml(loading)}</div>
        </div>
      </div>`;
  }
  return `
    <div class="menu-inner">
      <div class="menu-crest">${crestSvg()}</div>
      <p class="menu-eyebrow">跨时代治国模拟 · 机器学习沙盘</p>
      <h1 class="menu-title">跨时代治国模拟</h1>
      <p class="menu-subtitle">真实历史面板 × 经典机器学习驱动的治国沙盘</p>
      <div class="menu-ornament" aria-hidden="true"><i></i><span>◆</span><i></i></div>
      ${error ? `<div class="menu-error" role="alert">${escapeHtml(error)}</div>` : ''}
      <div class="menu-era-strip" role="list" aria-label="四个历史时代">
        ${eraCardsHtml(catalog)}
      </div>
      <div class="menu-actions">
        ${view === 'main'
          ? `<button type="button" class="btn btn-primary" data-menu-act="start"><span>选择剧本</span></button>
             <button type="button" class="btn" data-menu-act="tutorial">操作教程</button>
             <button type="button" class="btn" data-menu-act="guide">模型图鉴</button>`
          : `<button type="button" class="btn" data-menu-act="back">返回主菜单</button>`}
      </div>
      <p class="menu-foot">零构建 · 全离线运行 · 四段真实历史 · 《机器学习》第 3–10 章</p>
    </div>`;
}

function mountMenu(view, { loading = '', error = '' } = {}) {
  const catalog = Array.isArray(store.game.erasCatalog) ? store.game.erasCatalog : [];
  const canClose = Boolean(store.game.eraId);

  openOverlay({
    id: MENU_ID,
    className: 'menu-root',
    scrim: false,
    dismissible: canClose,
    html: `
      <div class="menu-grid-bg" aria-hidden="true"></div>
      <div class="menu-frame" aria-hidden="true"></div>
      ${canClose ? '<button type="button" class="menu-close" data-overlay-close aria-label="关闭主菜单">×</button>' : ''}
      ${menuHtml(view, catalog, { loading, error })}`,
    onMount: (card) => {
      card.addEventListener('click', async (event) => {
        const eraButton = event.target.closest('[data-era]');
        if (eraButton) {
          const { startEra } = await import('../game.js');
          void startEra(eraButton.dataset.era, { showIntro: true });
          return;
        }
        const act = event.target.closest('[data-menu-act]')?.dataset.menuAct;
        if (!act) return;
        if (act === 'start') mountMenu('scenarios');
        else if (act === 'back') mountMenu('main');
        else if (act === 'tutorial') {
          closeOverlay(MENU_ID);
          const { startTutorial } = await import('./tutorial.js');
          void startTutorial();
        } else if (act === 'guide') {
          const { openGuide } = await import('./guide.js');
          void openGuide();
        }
      });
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
