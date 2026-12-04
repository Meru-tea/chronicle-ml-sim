/**
 * hud/tutorial.js — 7 步聚光灯教程（步骤按新布局重写）。
 *
 * 机制与重写前一致（聚光框 + 气泡 + 箭头 + 焦点管理），只换选择器与文案：
 * 内政/情报/透视不再是左右抽屉，而是底部坞的三个页签。
 */

import { escapeHtml } from '../format.js';
import { openOverlay, closeOverlay } from '../overlay.js';
import { store } from '../state.js';

const OVERLAY_ID = 'tour';

const STEPS = [
  {
    id: 'realm',
    eyebrow: '第 1 步 · 疆域与国力',
    title: '操控国与四项国力指标',
    targets: ['.brand-block', '#metrics'],
    placement: 'bottom',
    pad: 6,
    body: `
      <p>左上角是您操控的国家：<b>国旗与国名</b>。右侧四个指标块把国力拆成四项物理量——经济、军事、社会、外交。</p>
      <p>指标条上的<span class="t-red">红色刻度是失败线</span>，<span class="t-gold">金色刻度是通关线</span>；灰色虚线表示本剧本未设通关线。把鼠标悬停在任一指标上，可展开详卡查看历史释义与史实基线。</p>`,
  },
  {
    id: 'time',
    eyebrow: '第 2 步 · 时间轴',
    title: '年份与回合节奏',
    targets: ['.time-readout'],
    placement: 'bottom',
    pad: 6,
    body: `
      <p>顶栏显示<b>当前年份</b>与回合进度条。时间只会向前，<b>每一次推进都不可撤销</b>。</p>
      <p>规划政策前，先看清距离下一个历史大事件还有几回合。</p>`,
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
      <p>预算用<b>分段条</b>呈现：每条政策一个色段，<b>超限段标红并锁定推进</b>。切忌把资源一次拉满——GMM 会把这套极端组合判为偏离历史分布的黑天鹅并施加惩罚。</p>
      <p>右侧折线对比<b>玩家轨迹（实线）与史实基线（虚线）</b>，可切换四项指标。</p>`,
  },
  {
    id: 'diplomacy',
    eyebrow: '第 4 步 · 外交',
    title: '地图即菜单',
    targets: ['#map'],
    placement: 'center',
    pad: 0,
    body: `
      <p>地图上只有五个活跃政体带国名标注。点击任一邻国，会在该国旁弹出<b>外交卡</b>：缔结同盟、签订商约、互不侵犯、军事威慑或宣战。</p>
      <p>每次动作的后果由模型实时裁决：<b>Logistic</b> 估计开战概率，<b>RBF SVM</b> 决算胜率。<b>宣战会立即终局</b>，因此需要二次确认。</p>
      <p>键盘用户可在「情报」页签的邻国名单里打开同一张外交卡。</p>`,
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
        <li><b>政治疆域</b> · 国界与操控国</li>
        <li><b>危机热力</b> · 开战风险在何地聚集</li>
        <li><b>外交军事</b> · 关系连线与 RBF SVM 胜率</li>
        <li><b>发展流派</b> · KMeans 聚类出的经济体类型</li>
        <li><b>黑天鹅预警</b> · GMM 识别出的异常区域</li>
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
      <p>切到「算法透视」页签，左栏是<b>随政策条实时变化</b>的推演：四位大臣的开战风险分歧、GMM 刻度与危机后验。</p>
      <p>右栏是<b>回合结算后更新</b>的当前局势：LDA 判别投影、CART 史官判词、kNN 历史回声与特征归因。</p>
      <p>顶栏的「鉴」按钮打开<b>模型图鉴</b>：第 3–10 章的原理与四时代真实测试集指标。</p>`,
  },
  {
    id: 'turn',
    eyebrow: '第 7 步 · 推进回合',
    title: '推进回合与事件抉择',
    targets: ['#btn-next'],
    placement: 'bottom',
    pad: 8,
    body: `
      <p>配置好政策与外交后，点击<b>「推进回合」</b>（或按空格）。遇到历史必发事件或模型触发的动态危机时，需要在三个选项中做出抉择——每个选项的影响都直接列在选项下方。</p>
      <p>终局会呈现<b>「你的历史轨迹 vs 真实历史」</b>双轨复盘：哪些年份你改写了历史，哪些年份你正在重蹈覆辙。</p>`,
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
let spot = null;
let bubble = null;
let keyHandler = null;
let resizeHandler = null;
let currentStep = null;

function measure(step) {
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
  const bw = bubble.offsetWidth || 380;
  const bh = bubble.offsetHeight || 300;

  if (!rect || step.placement === 'center') {
    spot?.classList.add('is-hidden');
    bubble.dataset.placement = 'center';
    bubble.style.left = `${Math.round((vw - bw) / 2)}px`;
    bubble.style.top = `${Math.round((vh - bh) / 2)}px`;
    return;
  }

  spot?.classList.remove('is-hidden');
  if (spot) {
    spot.style.left = `${Math.round(rect.left)}px`;
    spot.style.top = `${Math.round(rect.top)}px`;
    spot.style.width = `${Math.round(rect.width)}px`;
    spot.style.height = `${Math.round(rect.height)}px`;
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
  bubble.style.setProperty('--tour-arrow-x', `${Math.round(clamp(rect.left + rect.width / 2 - x, 20, bw - 20))}px`);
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
    await new Promise((resolve) => window.setTimeout(resolve, 320));
  } else if (step.id === 'diplomacy' || step.id === 'layers') {
    const { selectDockTab } = await import('./shell.js');
    selectDockTab('intel');
    await new Promise((resolve) => window.setTimeout(resolve, 320));
  }
  if (store.ui.hudHidden) {
    const { toggleHud } = await import('./shell.js');
    toggleHud();
    await new Promise((resolve) => window.setTimeout(resolve, 320));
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
  bubble.querySelector('[data-tour="next"]')?.focus({ preventScroll: true });
}

function finish(completed) {
  if (!active) return;
  teardown();
  const { resumePendingEvent } = { resumePendingEvent: null };
  void resumePendingEvent;
  window.dispatchEvent(new CustomEvent('tour:finish', { detail: { completed } }));
}

function teardown() {
  active = false;
  currentStep = null;
  if (keyHandler) {
    document.removeEventListener('keydown', keyHandler, true);
    keyHandler = null;
  }
  if (resizeHandler) {
    window.removeEventListener('resize', resizeHandler);
    resizeHandler = null;
  }
  closeOverlay(OVERLAY_ID);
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

  const card = openOverlay({
    id: OVERLAY_ID,
    className: 'tour-root',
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
  if (!card) {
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

  resizeHandler = () => {
    if (!active || !currentStep) return;
    window.requestAnimationFrame(() => place(measure(currentStep), currentStep));
  };
  window.addEventListener('resize', resizeHandler, { passive: true });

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
