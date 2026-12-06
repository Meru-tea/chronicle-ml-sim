/**
 * hud/tutorial.js — 7 步全视口透明聚光灯教程。
 *
 * 通过 openOverlay({ raw: true }) 直接挂载 100vw × 100vh 透明覆盖层，
 * 无 .card 外框与实色底板遮挡地图；配合 window.resize 与 #app 的 ResizeObserver
 * 在任意分辨率（1280×720 / 1440×900 / 1920×1080 / 最大化）下实时重算聚光框。
 */

import { escapeHtml } from '../format.js';
import { openOverlay, closeOverlay } from '../overlay.js';
import { store } from '../state.js';

const OVERLAY_ID = 'tour';

const STEPS = [
  {
    id: 'realm',
    eyebrow: '第 1 步 · 疆域与国力',
    title: '操控国、四项国力与崩溃预警',
    targets: ['.brand-block', '#metrics'],
    placement: 'bottom',
    pad: 6,
    body: `
      <p>左上角是您操控的国家：<b>国旗与国名</b>。右侧四个指标块把国力拆成四项物理量——经济、军事、社会、外交。</p>
      <p>指标条上的<span class="t-red">红色刻度是失败红线</span>，<span class="t-gold">金色刻度是通关线</span>。若任一指标跌破红线，顶栏会亮起 <b>2 回合崩溃预警倒计时</b>，您必须趁宽限回合拉回指标，否则政权倾覆。</p>`,
  },
  {
    id: 'time',
    eyebrow: '第 2 步 · 时间与外交速报',
    title: '年份节奏与 AI 世界外交速报',
    targets: ['.time-readout'],
    placement: 'bottom',
    pad: 6,
    body: `
      <p>顶栏显示<b>当前年份</b>与回合进度条。时间只会向前，<b>每一次推进都不可撤销</b>。</p>
      <p>每回合结算后，AI 邻国会在右上角推送<b>世界外交速报</b>（含 <b>Logistic / RBF SVM / KMeans</b> 驱动标签），通报各国态度异动、贸易禁运、领土吞并与宣战动向，并永久归档在「情报」页签。</p>`,
  },
  {
    id: 'domestic',
    eyebrow: '第 3 步 · 内政',
    title: '政策条、预算与下回合预测',
    targets: ['#panel-domestic'],
    placement: 'top',
    pad: 6,
    body: `
      <p>拖动政策条调整投入，<b>300 毫秒后自动推演</b>下回合的四维变化，显示在「下回合预计变化」。</p>
      <p>预算用<b>分段条</b>呈现：每条政策一个色段，<b>超限段标红并锁定推进</b>。切忌把资源一次拉满——GMM 会把极端组合判为黑天鹅异常并施加惩罚。</p>
      <p>右侧折线对比<b>玩家轨迹（实线）与史实基线（虚线）</b>，可切换四项指标。</p>`,
  },
  {
    id: 'diplomacy',
    eyebrow: '第 4 步 · 外交与多回合战局',
    title: '地图即菜单 · 接受度拆解与战时指挥条',
    targets: ['#map'],
    placement: 'map-frame',
    pad: 0,
    body: `
      <p>点击地图上任一活跃邻国即可弹出<b>外交卡</b>：可先「遣使修好」积累关系以跨过结盟/商约门槛；悬停条约按钮可查看 <b>EU4 式 ML 接受度拆解悬浮卡</b>（实时列出双边关系、<b>Logistic</b> 开战猜疑、<b>RBF SVM</b> 实力威慑与 <b>KMeans</b> 流派共鸣）。</p>
      <p><b>宣战将进入多回合动态战局</b>，地图上方浮现<b>战时指挥条</b>：实时追踪战争分数与 <b>RBF SVM</b> 回合胜率，可下达<b>全面总攻 / 纵深防御 / 破交封锁 / 停战和谈</b>，战火占领区也会直接映射在疆域图上。</p>`,
  },
  {
    id: 'layers',
    eyebrow: '第 5 步 · 地图图层',
    title: '五种机器学习地图图层',
    targets: ['#layer-bar'],
    placement: 'top',
    pad: 6,
    body: `
      <p>底部图层条提供五种视图（快捷键 <b>1–5</b>）：</p>
      <ul>
        <li><b>政治疆域</b> · 动态吞并归属、战火占领斜纹与活跃战线</li>
        <li><b>危机热力</b> · Logistic 预测的开战风险分布</li>
        <li><b>外交军事</b> · 同盟 / 交战连线与 RBF SVM 胜率</li>
        <li><b>发展流派</b> · KMeans 聚类出的经济体类型</li>
        <li><b>黑天鹅预警</b> · GMM 识别出的政策异常区域</li>
      </ul>`,
  },
  {
    id: 'xray',
    eyebrow: '第 6 步 · 算法透视',
    title: '政策推演 vs 当前局势',
    targets: ['#tab-xray'],
    placement: 'top',
    pad: 6,
    body: `
      <p>切到「算法透视」页签，左栏是<b>随政策条实时变化</b>的推演：Stacking 四大臣开战风险分歧、GMM 黑天鹅刻度与 GaussianNB 危机后验。</p>
      <p>右栏是<b>回合结算后更新</b>的当前局势：LDA 判别投影、CART 史官判词、kNN 历史回声与特征归因。顶栏「鉴」按钮可随时打开《机器学习》第 3–10 章模型图鉴。</p>`,
  },
  {
    id: 'turn',
    eyebrow: '第 7 步 · 推进回合',
    title: '推进回合、事件抉择与历史复盘',
    targets: ['#btn-next'],
    placement: 'bottom',
    pad: 8,
    body: `
      <p>部署好内政、外交与战时指令后，点击<b>「推进回合」</b>（或按空格）。遇到历史事件或模型触发的危机时，请在三项抉择中权衡取舍。</p>
      <p>回合结算会同步更新多回合战局、领土变迁与 <b>AI 世界外交速报</b>；终局将生成<b>「你的历史轨迹 vs 真实历史」</b>双轨复盘史书。</p>`,
  },
];

const ARROW_KEYS = new Set(['ArrowLeft', 'ArrowRight']);

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function isVisible(element) {
  if (!element || !(element instanceof Element)) return false;
  const rect = element.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return false;
  const style = window.getComputedStyle(element);
  return style.visibility !== 'hidden' && style.display !== 'none' && Number(style.opacity) !== 0;
}

function unionRects(rects) {
  const valid = rects.filter((rect) => rect && rect.width > 0 && rect.height > 0);
  if (!valid.length) return null;
  const left = Math.min(...valid.map((rect) => rect.left));
  const top = Math.min(...valid.map((rect) => rect.top));
  const right = Math.max(...valid.map((rect) => rect.right));
  const bottom = Math.max(...valid.map((rect) => rect.bottom));
  return { left, top, right, bottom, width: right - left, height: bottom - top };
}

let active = false;
let index = 0;
let tourRoot = null;
let spot = null;
let bubble = null;
let keyHandler = null;
let resizeHandler = null;
let resizeObserver = null;
let repositionRaf = 0;
let settleTimer = 0;
let currentStep = null;

function measureMapPlayfield() {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const topbar = document.querySelector('#topbar');
  const layerBar = document.querySelector('#layer-bar');
  const dock = document.querySelector('#dock');

  const topRect = isVisible(topbar) ? topbar.getBoundingClientRect() : null;
  const layerRect = isVisible(layerBar) ? layerBar.getBoundingClientRect() : null;
  const dockRect = isVisible(dock) ? dock.getBoundingClientRect() : null;

  const top = clamp((topRect ? topRect.bottom : 64) + 8, 8, vh - 160);
  const bottomCandidates = [vh - 16];
  if (layerRect) bottomCandidates.push(layerRect.top - 8);
  if (dockRect) bottomCandidates.push(dockRect.top - 8);
  const bottom = clamp(Math.min(...bottomCandidates), top + 120, vh - 8);
  const left = 16;
  const right = Math.max(left + 200, vw - 16);
  return { left, top, right, bottom, width: right - left, height: bottom - top };
}

function measure(step) {
  if (step.placement === 'map-frame') {
    return measureMapPlayfield();
  }
  const rects = [];
  for (const selector of step.targets) {
    document.querySelectorAll(selector).forEach((element) => {
      if (isVisible(element)) rects.push(element.getBoundingClientRect());
    });
  }
  const rect = unionRects(rects);
  if (!rect) return null;
  const pad = Number(step.pad) || 0;
  const left = clamp(rect.left - pad, 0, window.innerWidth);
  const top = clamp(rect.top - pad, 0, window.innerHeight);
  const right = clamp(rect.right + pad, 0, window.innerWidth);
  const bottom = clamp(rect.bottom + pad, 0, window.innerHeight);
  return { left, top, right, bottom, width: right - left, height: bottom - top };
}

function place(rect, step) {
  if (!bubble) return;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const margin = 16;
  const gap = 16;
  const bw = bubble.offsetWidth || 440;
  const bh = bubble.offsetHeight || 280;

  if (!rect || step.placement === 'center') {
    spot?.classList.add('is-hidden');
    tourRoot?.classList.add('is-dimmed');
    bubble.dataset.placement = 'center';
    bubble.style.left = `${Math.round(clamp((vw - bw) / 2, margin, Math.max(margin, vw - bw - margin)))}px`;
    bubble.style.top = `${Math.round(clamp((vh - bh) / 2, margin, Math.max(margin, vh - bh - margin)))}px`;
    return;
  }

  tourRoot?.classList.remove('is-dimmed');
  spot?.classList.remove('is-hidden');
  if (spot) {
    spot.style.left = `${Math.round(rect.left)}px`;
    spot.style.top = `${Math.round(rect.top)}px`;
    spot.style.width = `${Math.round(rect.width)}px`;
    spot.style.height = `${Math.round(rect.height)}px`;
  }

  if (step.placement === 'map-frame') {
    // 保留地图中央大片视野，气泡悬停在地图区域靠下居中位置
    const x = clamp(rect.left + (rect.width - bw) / 2, margin, Math.max(margin, vw - bw - margin));
    const preferredY = rect.bottom - bh - 18;
    const y = clamp(preferredY, rect.top + 14, Math.max(margin, vh - bh - margin));
    bubble.dataset.placement = 'center';
    bubble.style.left = `${Math.round(x)}px`;
    bubble.style.top = `${Math.round(y)}px`;
    return;
  }

  const spaceBelow = vh - rect.bottom - gap - margin;
  const spaceAbove = rect.top - gap - margin;
  let placement = step.placement === 'top' && spaceAbove >= bh ? 'top' : 'bottom';
  if (placement === 'bottom' && spaceBelow < bh && spaceAbove >= bh) placement = 'top';

  let x = rect.left + rect.width / 2 - bw / 2;
  let y = placement === 'top' ? rect.top - gap - bh : rect.bottom + gap;
  x = clamp(x, margin, Math.max(margin, vw - bw - margin));
  y = clamp(y, margin, Math.max(margin, vh - bh - margin));

  bubble.style.left = `${Math.round(x)}px`;
  bubble.style.top = `${Math.round(y)}px`;
  bubble.dataset.placement = placement;
  bubble.style.setProperty('--tour-arrow-x', `${Math.round(clamp(rect.left + rect.width / 2 - x, 24, bw - 24))}px`);
}

function reposition() {
  if (!active || !currentStep) return;
  if (repositionRaf) window.cancelAnimationFrame(repositionRaf);
  repositionRaf = window.requestAnimationFrame(() => {
    repositionRaf = 0;
    if (!active || !currentStep) return;
    place(measure(currentStep), currentStep);
  });
}

function render(step) {
  if (!bubble) return;
  bubble.querySelector('.tour-eyebrow').textContent = step.eyebrow;
  bubble.querySelector('.tour-count').textContent = `${index + 1} / ${STEPS.length}`;
  bubble.querySelector('.tour-title').textContent = step.title;
  bubble.querySelector('.tour-body').innerHTML = step.body;
  bubble.querySelector('.tour-progress').innerHTML = STEPS.map(
    (_, i) => `<i class="${i === index ? 'is-active' : i < index ? 'is-done' : ''}"></i>`,
  ).join('');
  const prev = bubble.querySelector('[data-tour="prev"]');
  const next = bubble.querySelector('[data-tour="next"]');
  if (prev) prev.disabled = index === 0;
  if (next) next.textContent = index === STEPS.length - 1 ? '完成教程' : '下一步';
}

/** 步骤需要的页签 / 展开状态先就位，再测量。 */
async function prepareTargets(step) {
  if (step.id === 'domestic' || step.id === 'xray') {
    const { selectDockTab } = await import('./shell.js');
    selectDockTab(step.id === 'domestic' ? 'domestic' : 'xray');
    await new Promise((resolve) => window.setTimeout(resolve, 260));
  } else if (step.id === 'diplomacy' || step.id === 'layers') {
    const { selectDockTab } = await import('./shell.js');
    selectDockTab('intel');
    await new Promise((resolve) => window.setTimeout(resolve, 260));
  }
  if (store.ui.hudHidden) {
    const { toggleHud } = await import('./shell.js');
    toggleHud();
    await new Promise((resolve) => window.setTimeout(resolve, 260));
  }
}

async function go(nextIndex) {
  if (!active || !bubble) return;
  index = clamp(nextIndex, 0, STEPS.length - 1);
  const step = STEPS[index];
  currentStep = step;
  render(step);
  await prepareTargets(step);
  if (!active) return;
  place(measure(step), step);
  if (settleTimer) window.clearTimeout(settleTimer);
  settleTimer = window.setTimeout(() => reposition(), 160);
  bubble.querySelector('[data-tour="next"]')?.focus({ preventScroll: true });
}

function finish(completed) {
  if (!active) return;
  teardown();
  window.dispatchEvent(new CustomEvent('tour:finish', { detail: { completed } }));
}

function teardown() {
  active = false;
  currentStep = null;
  if (repositionRaf) {
    window.cancelAnimationFrame(repositionRaf);
    repositionRaf = 0;
  }
  if (settleTimer) {
    window.clearTimeout(settleTimer);
    settleTimer = 0;
  }
  if (keyHandler) {
    document.removeEventListener('keydown', keyHandler, true);
    keyHandler = null;
  }
  if (resizeHandler) {
    window.removeEventListener('resize', resizeHandler);
    resizeHandler = null;
  }
  if (resizeObserver) {
    resizeObserver.disconnect();
    resizeObserver = null;
  }
  closeOverlay(OVERLAY_ID);
  tourRoot = null;
  spot = null;
  bubble = null;
}

export async function startTutorial(startStep = 0) {
  if (!store.game.eraId) {
    const { startEra } = await import('../game.js');
    await startEra('era3_imperial', { showIntro: false, silent: true });
  }
  closeOverlay('menu');
  closeOverlay('intro');

  active = true;
  index = clamp(Number(startStep) || 0, 0, STEPS.length - 1);

  const rootEl = openOverlay({
    id: OVERLAY_ID,
    className: 'tour-root',
    raw: true,
    scrim: false,
    dismissible: false,
    html: `
      <div class="tour-spot is-hidden" aria-hidden="true"></div>
      <div class="tour-bubble" role="dialog" aria-modal="false" aria-live="polite">
        <header class="tour-head">
          <span class="tour-eyebrow"></span>
          <span class="tour-count"></span>
        </header>
        <h3 class="tour-title"></h3>
        <div class="tour-body"></div>
        <footer class="tour-foot">
          <div class="tour-progress" aria-hidden="true"></div>
          <div class="tour-actions">
            <button type="button" class="btn tour-skip" data-tour="skip">跳过教程</button>
            <button type="button" class="btn" data-tour="prev">上一步</button>
            <button type="button" class="btn btn-primary" data-tour="next">下一步</button>
          </div>
        </footer>
      </div>`,
    onMount: (element) => {
      tourRoot = element;
      spot = element.querySelector('.tour-spot');
      bubble = element.querySelector('.tour-bubble');
      element.addEventListener('click', (event) => {
        const action = event.target.closest('[data-tour]')?.dataset.tour;
        if (action === 'skip') finish(false);
        else if (action === 'prev') void go(index - 1);
        else if (action === 'next') {
          if (index >= STEPS.length - 1) finish(true);
          else void go(index + 1);
        }
      });
    },
  });
  if (!rootEl) {
    active = false;
    return;
  }

  keyHandler = (event) => {
    if (!active) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      finish(false);
      return;
    }
    if (!ARROW_KEYS.has(event.key)) return;
    const tag = (event.target && event.target.tagName) || '';
    if (/INPUT|TEXTAREA|SELECT/.test(tag)) return;
    event.preventDefault();
    if (event.key === 'ArrowRight') {
      if (index >= STEPS.length - 1) finish(true);
      else void go(index + 1);
    } else void go(index - 1);
  };
  document.addEventListener('keydown', keyHandler, true);

  resizeHandler = () => reposition();
  window.addEventListener('resize', resizeHandler, { passive: true });

  const appEl = document.getElementById('app');
  if (appEl && typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => reposition());
    resizeObserver.observe(appEl);
  }

  await go(index);
}

export function stopTutorial() {
  if (!active) return;
  teardown();
}

export function isTutorialActive() {
  return active;
}

export { escapeHtml as _escape };
