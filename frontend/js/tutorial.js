/* ==========================================================================
   tutorial.js · 7 步聚光灯交互式新手教程
   --------------------------------------------------------------------------
   纯原生 ES6 Module，零依赖、全离线。
     const tour = new TutorialGuide({
       onBeforeStep: (step, index) => { ... },
       onFinish: ({ completed, skipped }) => { ... },
     });
     tour.start(0);
   ========================================================================== */

const STEPS = [
  {
    id: 'realm',
    eyebrow: 'STEP 01 · REALM',
    title: '操控国与可读国力指标',
    targets: ['.brand-block', '#metrics'],
    placement: 'auto',
    pad: 6,
    body: `
      <p>左上角是您操控的国家：<b>国旗、国名与当前年份</b>一目了然。紧邻的仪表盘把国力拆成四项物理量——<b>经济</b>、<b>军事</b>、<b>社会</b>、<b>外交</b>。</p>
      <p>进度条上的<span class="cm-tour-red">红色刻度是失败线</span>，<span class="cm-tour-gold">金色刻度是通关线</span>；把鼠标悬停在任意指标上，可展开详细解读卡，查看历史基线与模型归因。</p>`,
  },
  {
    id: 'time',
    eyebrow: 'STEP 02 · CHRONOLOGY',
    title: '中央时间轴与回合节奏',
    targets: ['.time-center', '.time-readout'],
    placement: 'auto',
    pad: 6,
    body: `
      <p>正上方中央显示<b>当前年份</b>与回合进度条，每一格代表一个历史回合。</p>
      <p>关键年份节点会在地图与事件日志中标记；时间只会向前，<b>每一次推进都不可撤销</b>。规划政策时，先看清距离下一个历史大事件还有几回合。</p>`,
  },
  {
    id: 'domestic',
    eyebrow: 'STEP 03 · CABINET',
    title: '内政政策滑块与预算约束',
    targets: ['#drawer-left'],
    placement: 'right',
    pad: 8,
    body: `
      <p>拖动左侧滑块调整税率、军费、福利与产业政策，系统会以 <b>300ms 防抖</b>实时推演下回合的国力变化，并显示预计增减。</p>
      <p>顶部预算条会随政策同步消耗；<b>总预算超限会标红并锁定推进</b>。切忌把所有资源一次拉满——GMM 会把这套极端组合判为偏离历史流形的黑天鹅，并施加惩罚。</p>`,
  },
  {
    id: 'diplomacy',
    eyebrow: 'STEP 04 · DIPLOMACY',
    title: '连续世界地图与外交博弈',
    targets: ['#map'],
    placement: 'center',
    pad: 0,
    body: `
      <p>地图上每个国家独立着色，支持<b>左右无限连续拖拽</b>。点击高亮的核心邻国，会弹出外交卡：结盟、贸易、互不侵犯、威慑或宣战。</p>
      <p>每一次外交动作的后果由模型实时裁决：<b>Logistic 开战模型</b>估计宣战风险，<b>RBF SVM 战力模型</b>决算双方胜负概率。外交点数有限，请在关键邻国上下注。</p>`,
  },
  {
    id: 'layers',
    eyebrow: 'STEP 05 · MAP LAYERS',
    title: '五种机器学习地图图层',
    targets: ['#layer-switcher'],
    placement: 'left',
    pad: 8,
    body: `
      <p>右下角图层切换器提供五种视图，一键切换地图语义：</p>
      <ul class="cm-tour-list">
        <li><b>政治疆域</b> · 国家边界与外交关系</li>
        <li><b>危机热力</b> · 风险在何地聚集</li>
        <li><b>外交军事</b> · 同盟、驻军与战线</li>
        <li><b>发展流派</b> · KMeans 聚类出的经济体类型</li>
        <li><b>黑天鹅预警</b> · GMM 识别出的异常区域</li>
      </ul>`,
  },
  {
    id: 'xray',
    eyebrow: 'STEP 06 · X-RAY',
    title: '🔍 算法透视 与 📖 模型图鉴',
    targets: ['#btn-xray', '#btn-guide'],
    placement: 'auto',
    pad: 6,
    body: `
      <p>点击<b>「🔍 算法透视」</b>，右侧抽屉会展开模型内窥：Stacking 内阁四顾问的分歧、LDA 存续分界线、GMM 异常仪表盘，以及 CART 史官的白话判词。</p>
      <p>点击<b>「📖 模型图鉴」</b>，可系统查阅《机器学习》第 3–10 章的原理、公式摘要与各剧本真实测试集指标。看懂模型，才能读懂每一个数字背后的因果。</p>`,
  },
  {
    id: 'turn',
    eyebrow: 'STEP 07 · NEXT TURN',
    title: '推进回合与历史事件抉择',
    targets: ['#btn-next'],
    placement: 'auto',
    pad: 8,
    body: `
      <p>配置好政策后，点击右上角的<b>「推进回合」</b>结算本回合。遇到历史必发事件或 ML 动态危机时，你需要在三个选项中做出抉择——每个选项都会改写国力曲线。</p>
      <p>终局会呈现<b>「你的历史轨迹 vs 真实历史」</b>双轨复盘：哪些年份你改写了历史，哪些年份模型判定你正在重蹈覆辙。</p>`,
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

export class TutorialGuide {
  constructor({ onBeforeStep, onFinish } = {}) {
    this.onBeforeStep = typeof onBeforeStep === 'function' ? onBeforeStep : null;
    this.onFinish = typeof onFinish === 'function' ? onFinish : null;

    this.active = false;
    this.index = 0;
    this.root = null;
    this.spot = null;
    this.bubble = null;
    this.arrowTarget = null;

    this._token = 0;
    this._expandedDrawers = new Set();
    this._keyHandler = null;
    this._resizeHandler = null;
    this._lastRect = null;
    this._currentStep = null;
  }

  start(startStep = 0) {
    if (this.active) this._teardown(false);
    this.active = true;
    this.index = clamp(Number(startStep) || 0, 0, STEPS.length - 1);
    this._mount();
    this._bindGlobal();
    void this._go(this.index);
    return this;
  }

  stop() {
    if (!this.active) return;
    this._teardown(true);
  }

  isActive() {
    return this.active;
  }

  /* ------------------------------------------------------------ internals */

  _mount() {
    const root = document.createElement('div');
    root.id = 'cm-tour-root';
    root.className = 'cm-tour';
    root.innerHTML = `
      <div class="cm-tour-spot is-hidden" aria-hidden="true"></div>
      <div class="cm-tour-bubble" role="dialog" aria-modal="false" aria-live="polite">
        <span class="cm-tour-corner tl" aria-hidden="true"></span>
        <span class="cm-tour-corner tr" aria-hidden="true"></span>
        <span class="cm-tour-corner bl" aria-hidden="true"></span>
        <span class="cm-tour-corner br" aria-hidden="true"></span>
        <header class="cm-tour-head">
          <span class="cm-tour-eyebrow"></span>
          <span class="cm-tour-count"></span>
        </header>
        <h3 class="cm-tour-title"></h3>
        <div class="cm-tour-body"></div>
        <footer class="cm-tour-foot">
          <div class="cm-tour-progress" aria-hidden="true"></div>
          <div class="cm-tour-actions">
            <button class="cm-tour-skip" type="button" data-tour="skip">跳过教程</button>
            <button class="cm-tour-btn" type="button" data-tour="prev">上一步</button>
            <button class="cm-tour-btn cm-tour-btn-primary" type="button" data-tour="next">下一步</button>
          </div>
        </footer>
      </div>`;
    const host = document.getElementById('app') || document.body;
    host.appendChild(root);

    this.root = root;
    this.spot = root.querySelector('.cm-tour-spot');
    this.bubble = root.querySelector('.cm-tour-bubble');
    this.bubble.style.visibility = 'hidden';

    root.querySelector('[data-tour="prev"]')?.addEventListener('click', () => this._prev());
    root.querySelector('[data-tour="next"]')?.addEventListener('click', () => this._next());
    root.querySelector('[data-tour="skip"]')?.addEventListener('click', () => this._finish(false));

    requestAnimationFrame(() => root.classList.add('is-open'));
  }

  _bindGlobal() {
    this._keyHandler = (event) => {
      if (!this.active) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        this._finish(false);
        return;
      }
      if (!ARROW_KEYS.has(event.key)) return;
      const tag = (event.target && event.target.tagName) || '';
      if (/INPUT|TEXTAREA|SELECT/.test(tag)) return;
      event.preventDefault();
      if (event.key === 'ArrowRight') this._next();
      else this._prev();
    };
    document.addEventListener('keydown', this._keyHandler, true);

    this._resizeHandler = () => {
      if (!this.active) return;
      window.cancelAnimationFrame(this._resizeRaf);
      this._resizeRaf = window.requestAnimationFrame(() => {
        if (!this.active || !this._currentStep) return;
        const rect = this._measure(this._currentStep);
        this._lastRect = rect;
        this._place(rect, this._currentStep);
      });
    };
    window.addEventListener('resize', this._resizeHandler, { passive: true });
  }

  async _go(nextIndex) {
    if (!this.active || !this.bubble) return;
    const token = ++this._token;
    this.index = clamp(nextIndex, 0, STEPS.length - 1);
    const step = STEPS[this.index];
    this._currentStep = step;

    this.bubble.classList.add('is-switching');
    this._renderContent(step);

    if (this.onBeforeStep) {
      try { await this.onBeforeStep(step, this.index); } catch { /* ignore host errors */ }
    }
    if (token !== this._token) return;

    await this._prepareTargets(step, token);
    if (token !== this._token) return;

    const rect = this._measure(step);
    this._lastRect = rect;
    this._place(rect, step);
    this.bubble.style.visibility = '';
    this.bubble.classList.remove('is-switching');
    this.bubble.querySelector('[data-tour="next"]')?.focus({ preventScroll: true });
  }

  async _prepareTargets(step, token) {
    // 左侧内政抽屉折叠时自动展开，等待过渡结束再测量。
    if (step.targets.includes('#drawer-left') && document.body.classList.contains('left-collapsed')) {
      const toggle = document.getElementById('toggle-left');
      if (toggle) {
        toggle.click();
        this._expandedDrawers.add('left');
        await this._wait(340);
        if (token !== this._token) return;
      }
    }
    if (step.targets.includes('#drawer-right') && document.body.classList.contains('right-collapsed')) {
      const toggle = document.getElementById('toggle-right');
      if (toggle) {
        toggle.click();
        this._expandedDrawers.add('right');
        await this._wait(340);
      }
    }
  }

  _wait(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  _measure(step) {
    const rects = [];
    step.targets.forEach((selector) => {
      document.querySelectorAll(selector).forEach((element) => {
        if (isVisible(element)) rects.push(element.getBoundingClientRect());
      });
    });
    const rect = unionRects(rects);
    if (!rect) return null;
    const pad = Number(step.pad) || 0;
    const left = clamp(rect.left - pad, 0, window.innerWidth);
    const top = clamp(rect.top - pad, 0, window.innerHeight);
    const right = clamp(rect.right + pad, 0, window.innerWidth);
    const bottom = clamp(rect.bottom + pad, 0, window.innerHeight);
    return { left, top, right, bottom, width: right - left, height: bottom - top };
  }

  _renderContent(step) {
    const bubble = this.bubble;
    if (!bubble) return;
    bubble.querySelector('.cm-tour-eyebrow').textContent = step.eyebrow;
    bubble.querySelector('.cm-tour-count').textContent = `${this.index + 1} / ${STEPS.length}`;
    bubble.querySelector('.cm-tour-title').textContent = step.title;
    bubble.querySelector('.cm-tour-body').innerHTML = step.body;

    const progress = bubble.querySelector('.cm-tour-progress');
    progress.innerHTML = STEPS.map(
      (_, index) => `<i class="${index === this.index ? 'is-active' : index < this.index ? 'is-done' : ''}"></i>`
    ).join('');

    const prev = bubble.querySelector('[data-tour="prev"]');
    const next = bubble.querySelector('[data-tour="next"]');
    prev.disabled = this.index === 0;
    next.textContent = this.index === STEPS.length - 1 ? '完成教程' : '下一步';
    next.classList.toggle('is-finish', this.index === STEPS.length - 1);
  }

  _place(rect, step = this._currentStep) {
    if (!this.bubble) return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 16;
    const gap = 16;
    const bw = this.bubble.offsetWidth || 380;
    const bh = this.bubble.offsetHeight || 300;

    if (!rect) {
      this.spot.classList.add('is-hidden');
      this.bubble.dataset.placement = 'center';
      this.bubble.style.left = `${Math.round((vw - bw) / 2)}px`;
      this.bubble.style.top = `${Math.round((vh - bh) / 2)}px`;
      this._clearArrow();
      return;
    }

    this.spot.classList.remove('is-hidden');
    this.spot.style.left = `${Math.round(rect.left)}px`;
    this.spot.style.top = `${Math.round(rect.top)}px`;
    this.spot.style.width = `${Math.round(rect.width)}px`;
    this.spot.style.height = `${Math.round(rect.height)}px`;

    // 全屏目标（如地图）不贴边，直接把气泡放在视口中央。
    if (step && step.placement === 'center') {
      this.bubble.dataset.placement = 'center';
      this.bubble.style.left = `${Math.round((vw - bw) / 2)}px`;
      this.bubble.style.top = `${Math.round((vh - bh) / 2)}px`;
      this._clearArrow();
      return;
    }

    const spaceRight = vw - rect.right - gap - margin;
    const spaceLeft = rect.left - gap - margin;
    const spaceBelow = vh - rect.bottom - gap - margin;
    const spaceAbove = rect.top - gap - margin;
    const wideTarget = rect.width > vw * 0.56;
    const preferred = step && step.placement;

    let placement = null;
    if (preferred === 'right' && spaceRight >= bw) placement = 'right';
    if (!placement && preferred === 'left' && spaceLeft >= bw) placement = 'left';
    if (!placement && preferred === 'top' && spaceAbove >= bh) placement = 'top';
    if (!placement && preferred === 'bottom' && spaceBelow >= bh) placement = 'bottom';

    if (!placement) {
      placement = 'bottom';
      if (!wideTarget) {
        if (spaceRight >= bw) placement = 'right';
        else if (spaceLeft >= bw) placement = 'left';
        else if (spaceBelow >= bh) placement = 'bottom';
        else if (spaceAbove >= bh) placement = 'top';
      } else {
        if (spaceBelow >= bh) placement = 'bottom';
        else if (spaceAbove >= bh) placement = 'top';
        else if (spaceRight >= bw) placement = 'right';
        else if (spaceLeft >= bw) placement = 'left';
      }
    }
    if (placement === 'right' && spaceRight < bw) placement = spaceBelow >= bh ? 'bottom' : 'top';
    if (placement === 'left' && spaceLeft < bw) placement = spaceBelow >= bh ? 'bottom' : 'top';

    let x = rect.left + rect.width / 2 - bw / 2;
    let y = rect.bottom + gap;
    if (placement === 'top') {
      y = rect.top - gap - bh;
      x = rect.left + rect.width / 2 - bw / 2;
    } else if (placement === 'right') {
      x = rect.right + gap;
      y = rect.top + rect.height / 2 - bh / 2;
    } else if (placement === 'left') {
      x = rect.left - gap - bw;
      y = rect.top + rect.height / 2 - bh / 2;
    } else if (placement === 'bottom') {
      x = rect.left + rect.width / 2 - bw / 2;
      y = rect.bottom + gap;
    }

    x = clamp(x, margin, Math.max(margin, vw - bw - margin));
    y = clamp(y, margin, Math.max(margin, vh - bh - margin));
    this.bubble.style.left = `${Math.round(x)}px`;
    this.bubble.style.top = `${Math.round(y)}px`;
    this.bubble.dataset.placement = placement;

    this._positionArrow(rect, x, y, bw, bh, placement);
  }

  _positionArrow(rect, x, y, bw, bh, placement) {
    if (!this.bubble) return;
    if (placement === 'right' || placement === 'left') {
      const arrowY = clamp(rect.top + rect.height / 2 - y, 18, bh - 18);
      this.bubble.style.setProperty('--cm-tour-arrow-y', `${Math.round(arrowY)}px`);
    } else if (placement === 'bottom' || placement === 'top') {
      const arrowX = clamp(rect.left + rect.width / 2 - x, 20, bw - 20);
      this.bubble.style.setProperty('--cm-tour-arrow-x', `${Math.round(arrowX)}px`);
    }
  }

  _clearArrow() {
    this.bubble?.style.removeProperty('--cm-tour-arrow-x');
    this.bubble?.style.removeProperty('--cm-tour-arrow-y');
  }

  _prev() {
    if (!this.active || this.index <= 0) return;
    void this._go(this.index - 1);
  }

  _next() {
    if (!this.active) return;
    if (this.index >= STEPS.length - 1) {
      this._finish(true);
      return;
    }
    void this._go(this.index + 1);
  }

  _finish(completed) {
    if (!this.active) return;
    this._teardown(true);
    this.onFinish?.({ completed: Boolean(completed), skipped: !completed });
  }

  _teardown(fireFinishState) {
    this.active = false;
    this._token += 1;
    if (this._keyHandler) {
      document.removeEventListener('keydown', this._keyHandler, true);
      this._keyHandler = null;
    }
    if (this._resizeHandler) {
      window.removeEventListener('resize', this._resizeHandler);
      this._resizeHandler = null;
    }
    if (this._expandedDrawers.size) {
      if (document.body.classList.contains('left-collapsed') === false && this._expandedDrawers.has('left')) {
        document.getElementById('toggle-left')?.click();
      }
      if (document.body.classList.contains('right-collapsed') === false && this._expandedDrawers.has('right')) {
        document.getElementById('toggle-right')?.click();
      }
      this._expandedDrawers.clear();
    }
    if (this.root) {
      this.root.classList.remove('is-open');
      const root = this.root;
      window.setTimeout(() => root.remove(), 180);
    }
    this.root = null;
    this.spot = null;
    this.bubble = null;
    this._lastRect = null;
    this._currentStep = null;
    void fireFinishState;
  }
}

export default TutorialGuide;
