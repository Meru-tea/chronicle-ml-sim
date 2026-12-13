/* ==========================================================================
   labels.js — 叠加在 WebGL 画布之上的同尺寸高 DPI 2D 标注层

     · 国名：沿 countries[code].label_anchors 的主轴倾斜渲染衬线体中文国名
       （polylabel_uv / axis_angle_deg / axis_span_uv / min_zoom），
       暗褐墨水微描边、随缩放平滑渐隐缩放、屏幕包围盒碰撞检测防重叠；
     · 省名：zoom >= 4.2 时渐显当前视口内的省名；
     · 外交弧线：玩家与邻国之间的贝塞尔弧线（同盟 / 贸易 / 威慑 / 交战），
       交战红色虚线带脉动效果。
   ========================================================================== */

const FONT_STACK = '"Cormorant Garamond", "EB Garamond", "Noto Serif SC", Georgia, serif';

const DEFAULT_THEME = {
  labelFill: 'rgba(244, 234, 208, 0.94)',
  labelStroke: 'rgba(46, 28, 14, 0.86)',
  labelStrokeWidth: 0.16,
  provinceFill: 'rgba(238, 228, 204, 0.86)',
  provinceStroke: 'rgba(40, 26, 14, 0.72)',
  playerLabel: 'rgba(250, 214, 150, 0.96)',
  emperorFill: 'rgba(242, 193, 78, 0.98)',
  emperorStroke: 'rgba(46, 28, 14, 0.9)',
  danger: '#c24a3f',
  alliance: '#5f8fbf',
  ok: '#6a9a72',
  neutral: 'rgba(190, 196, 190, 0.72)',
  ink: '#e8e2d2',
};

/* era2（威尼斯 1348）浅色羊皮纸底图：深墨褐衬线字 + 暖米色光晕描边，
   保证衬线中文国名在浅羊皮纸与任何政治填色上都高对比可读。 */
const PARCHMENT_THEME = {
  ...DEFAULT_THEME,
  labelFill: 'rgba(54, 34, 16, 0.95)',
  labelStroke: 'rgba(246, 236, 212, 0.9)',
  labelStrokeWidth: 0.22,
  provinceFill: 'rgba(62, 40, 20, 0.9)',
  provinceStroke: 'rgba(244, 233, 204, 0.82)',
  playerLabel: 'rgba(139, 42, 37, 0.97)',
  /* 浅羊皮纸上亮金不可读 → 深金填色 + 暖米光晕，与玩家深红、普通深墨三者可辨。 */
  emperorFill: 'rgba(150, 95, 18, 0.98)',
  emperorStroke: 'rgba(246, 236, 212, 0.92)',
};

/* 国名标注优先级：玩家 > superpower > major > regional > minor > background。
   神罗密集区里选帝侯 / 主教领（minor）让位于大诸侯（major），
   HRE_MINOR（background）永远最后落位。 */
const TIER_RANK = {
  superpower: 5,
  major: 4,
  regional: 3,
  minor: 2,
  background: 1,
};

/* 神圣罗马帝国皇帝标注（meta.is_hre_emperor）：国名前置矢量金冠 +
   第二行小字「神圣罗马帝国皇帝」。副标题为 8 字、主字号的 0.58 倍，
   两行总高远小于单行长串，锚区再小也不会横贯整个神罗。 */
const EMPEROR_SUBTITLE = '神圣罗马帝国皇帝';
const EMPEROR_MIN_FONT_PX = 11;
const EMPEROR_MIN_SHRUNK_FONT_PX = 9.5;

/* 地图国名比外交全称更短：法兰西第三共和国（8 字）在本土锚区上
   放不下，会被邻近的德意志帝国标签挤掉。地图保留“法兰西”，
   国家页/外交页仍使用完整国名。 */
const COUNTRY_LABEL_OVERRIDES = {
  FRA: '法国',
};

/* 法兰西本土锚点紧贴德意志边境，玩家“德意志帝国”标签会压住它；
   将法国标签略向西移到布列塔尼一带，仍在法国境内且避开德国标签。 */
const LABEL_UV_OFFSETS = {
  FRA: [-0.0125, 0.0],
};

function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

function smoothstep(edge0, edge1, x) {
  if (edge1 === edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function boxesOverlap(a, b) {
  return a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
}

function normalizeAngle(deg) {
  let angle = Number(deg);
  if (!Number.isFinite(angle)) return 0;
  while (angle > 90) angle -= 180;
  while (angle < -90) angle += 180;
  return clamp(angle, -60, 60);
}

export class MapLabels {
  /**
   * @param {HTMLElement} stage `.webgl-map-stage`
   * @param {import('./renderer.js').MapRenderer} renderer
   * @param {object} [options]
   */
  constructor(stage, renderer, options = {}) {
    this.stage = stage;
    this.renderer = renderer;
    this._themeOverrides = { ...(options.theme || {}) };
    this._recomputeTheme();

    /* 两层画布：arcsCanvas（动画弧线，底层） + canvas（静态标注，上层）。
       战时脉动只重绘轻量的弧线层，国名 / 省名 / 首都星标层完全不参与。 */
    this.arcsCanvas = document.createElement('canvas');
    this.arcsCanvas.className = 'webgl-map-overlay webgl-map-arcs';
    this.arcsCanvas.setAttribute('aria-hidden', 'true');
    this.stage.appendChild(this.arcsCanvas);
    this.arcCtx = this.arcsCanvas.getContext('2d');

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'webgl-map-overlay';
    this.canvas.setAttribute('aria-hidden', 'true');
    this.stage.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d');

    this.provinces = [];
    this.provincesById = new Map();
    this.countries = {};
    this.playerCode = null;
    this.playerName = '';
    this.neighbors = [];
    this.states = {};
    this.activeWars = [];
    this.mode = 'political';
    this.uvFlipU = false;
    this.uvFlipV = false;

    this._needsDraw = true;
    this._arcDirty = true;
    this._disposed = false;
    this._time = 0;
    this._raf = 0;
    this._textWidthCache = new Map();

    /* 'move' 在一次指针移动中可触发任意多次；这里只置脏并合并为下一
       requestAnimationFrame 的一次重绘（_needsDraw 布尔即去重键），
       杜绝每条 pointermove 同步整层重绘。停稳后至多滞后一帧。
       交战弧线存在时 _tick 持续调度以保持脉动动画。 */
    this._onMove = () => this.requestDraw();
    this._onResize = () => { this._resize(); this.requestDraw(); };
    /* 拖拽结束（pointerup）不发 'move'，补调度一次收尾重绘：
       拖拽期间跳过的省名由此在停稳后首帧恢复，不会滞留被跳过状态。 */
    this._onDragEnd = () => this.requestDraw();
    renderer.on('move', this._onMove);
    renderer.on('resize', this._onResize);
    renderer.on('dragend', this._onDragEnd);
    this._resize();
    this._tick = this._tick.bind(this);
    this._schedule();
  }

  /* ------------------------------------------------------------ 数据 */

  setMeta(provinces, countries) {
    this.provinces = Array.isArray(provinces) ? provinces.filter(Boolean) : [];
    this.countries = countries && typeof countries === 'object' ? countries : {};
    /* province_id → province 预建索引：首都星标每帧都查，禁止每帧 new Map(...)。 */
    this.provincesById = new Map(
      this.provinces.map((province) => [String(province?.province_id || ''), province]),
    );
    this.requestDraw();
  }

  setUvTransform({ flipU = false, flipV = false } = {}) {
    this.uvFlipU = Boolean(flipU);
    this.uvFlipV = Boolean(flipV);
    this.requestDraw();
  }

  setTheme(theme) {
    this._themeOverrides = { ...(this._themeOverrides || {}), ...(theme || {}) };
    this._recomputeTheme();
    this.requestDraw();
  }

  /* era2 浅羊皮纸底图 → 深墨字 + 暖米光晕；其余暗色时代 → 亮字 + 暗褐描边。 */
  _isParchmentEra() {
    return document?.body?.dataset?.era === 'era2';
  }

  _recomputeTheme() {
    const base = this._isParchmentEra() ? PARCHMENT_THEME : DEFAULT_THEME;
    this.theme = { ...base, ...(this._themeOverrides || {}) };
  }

  setState({ playerCode, playerName, neighbors, states, activeWars, mode } = {}) {
    if (playerCode !== undefined) this.playerCode = String(playerCode || '').toUpperCase() || null;
    if (playerName !== undefined) this.playerName = playerName || '';
    if (Array.isArray(neighbors)) this.neighbors = neighbors;
    if (states && typeof states === 'object') this.states = states;
    if (Array.isArray(activeWars)) this.activeWars = activeWars;
    if (mode) this.mode = mode;
    this.requestDraw();
  }

  /* ------------------------------------------------------------ 生命周期 */

  _resize() {
    const width = Math.max(1, this.renderer.width || this.stage.clientWidth || 1280);
    const height = Math.max(1, this.renderer.height || this.stage.clientHeight || 720);
    const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    this.width = width;
    this.height = height;
    this.dpr = dpr;
    for (const canvas of [this.canvas, this.arcsCanvas]) {
      if (!canvas) continue;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    }
  }

  /**
   * 请求一次重绘：置脏并（若未排期）预约下一动画帧。同帧内的任意多次
   * 调用（move / setState / resize …）只产生一帧绘制，不同步整层重绘。
   */
  requestDraw() {
    if (this._disposed) return;
    this._needsDraw = true;
    this._arcDirty = true;
    this._schedule();
  }

  _schedule() {
    if (this._disposed || this._raf) return;
    this._raf = window.requestAnimationFrame(this._tick);
  }

  /* 静态标注层：只在 move / resize / setState 之后重绘。 */
  _drawStatic() {
    if (this._disposed) return;
    const ctx = this.ctx;
    if (!ctx) return;
    /* 时代切换（body[data-era] 变化）可能不触发 setTheme，每次重绘轻量重算底色。 */
    this._recomputeTheme();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    if (!this.provinces.length && !Object.keys(this.countries).length) return;

    const placed = [];
    this._drawCountryLabels(ctx, placed);
    this._drawColonialLabels(ctx, placed);
    this._drawCapitalMarkers(ctx, placed);
    this._drawProvinceLabels(ctx, placed);
  }

  /* 动画弧线层：战时每帧重绘，平时只在视图 / 状态变化时重绘一次。 */
  _drawArcsLayer() {
    if (this._disposed) return;
    const ctx = this.arcCtx;
    if (!ctx) return;
    this._recomputeTheme();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    this._drawArcs(ctx, this._time);
  }

  /* 兼容旧入口：一次性重绘两层（外部 / 调试用）。 */
  draw(time = this._time) {
    this._time = Number(time) || 0;
    this._drawStatic();
    this._drawArcsLayer();
  }

  _tick(now) {
    this._raf = 0;
    if (this._disposed) return;
    const animating = this.activeWars.length > 0;
    if (animating) {
      this._time = now / 1000;
      this._arcDirty = true;
    }
    if (this._needsDraw) {
      this._needsDraw = false;
      try {
        this._drawStatic();
      } catch (error) {
        console.error('[webgl-map] overlay draw failed', error);
      }
    }
    if (this._arcDirty) {
      this._arcDirty = false;
      try {
        this._drawArcsLayer();
      } catch (error) {
        console.error('[webgl-map] arc draw failed', error);
      }
    }
    /* 仅交战弧线脉动需要常驻循环；其余情况画完即停，
       下一次 requestDraw 再重新预约，避免空转 RAF。 */
    if (animating) this._schedule();
  }

  /* 文本宽度缓存：键含 font + letterSpacing + 文本，超限整表清空防无界增长。 */
  _measureText(ctx, text) {
    const key = `${ctx.font}\u0000${ctx.letterSpacing || ''}\u0000${text}`;
    const cached = this._textWidthCache.get(key);
    if (cached !== undefined) return cached;
    const width = ctx.measureText(text).width;
    if (this._textWidthCache.size > 1024) this._textWidthCache.clear();
    this._textWidthCache.set(key, width);
    return width;
  }

  /* 拖拽 / 缩放动画进行中省名最贵且最易糊：暂时跳过，停稳首帧恢复。 */
  _isInteracting() {
    const renderer = this.renderer;
    if (!renderer) return false;
    if (renderer.dragging || renderer.flight) return true;
    const zoom = Number(renderer.zoom);
    const target = Number(renderer.zoomTarget);
    return Number.isFinite(zoom) && Number.isFinite(target) && Math.abs(target - zoom) > 0.001;
  }

  dispose() {
    this._disposed = true;
    window.cancelAnimationFrame(this._raf);
    this._raf = 0;
    this.renderer.off('move', this._onMove);
    this.renderer.off('resize', this._onResize);
    this.renderer.off('dragend', this._onDragEnd);
    this._textWidthCache.clear();
    this.canvas.remove();
    this.arcsCanvas.remove();
  }

  /* ------------------------------------------------------------ 坐标 */

  _uv(metaUv) {
    const u = Array.isArray(metaUv) ? Number(metaUv[0]) : Number(metaUv?.u);
    const v = Array.isArray(metaUv) ? Number(metaUv[1]) : Number(metaUv?.v);
    return {
      u: this.uvFlipU ? 1 - u : u,
      v: this.uvFlipV ? 1 - v : v,
    };
  }

  _anchorUvFor(code) {
    const meta = this.countries?.[code];
    const anchors = Array.isArray(meta?.label_anchors) ? meta.label_anchors : [];
    if (anchors.length) {
      const best = anchors.reduce((acc, item) => (
        (Number(item?.area_px) || 0) > (Number(acc?.area_px) || 0) ? item : acc
      ), anchors[0]);
      return this._uv(best.polylabel_uv);
    }
    const indices = Array.isArray(meta?.province_indices) ? meta.province_indices : null;
    const list = indices
      ? this.provinces.filter((p) => indices.includes(p.idx))
      : this.provinces.filter((p) => String(p.owner_id || '').toUpperCase() === code);
    if (!list.length) return null;
    let sx = 0;
    let sy = 0;
    for (const province of list) {
      const uv = this._uv(province.polylabel_uv);
      sx += uv.u;
      sy += uv.v;
    }
    return { u: sx / list.length, v: sy / list.length };
  }

  _countryName(code) {
    if (code === this.playerCode && this.playerName) return this.playerName;
    const key = String(code || '').toUpperCase();
    if (COUNTRY_LABEL_OVERRIDES[key]) return COUNTRY_LABEL_OVERRIDES[key];
    const state = this.states?.[code] || this.states?.[code.toUpperCase()];
    // 后端自动入册的底图政体可能以代码本身作 display_name（如 SERBIA）：
    // 此时优先 meta 中的中文国名，避免地图上出现英文代码标签。
    if (state?.display_name && String(state.display_name).toUpperCase() !== key) return state.display_name;
    const neighbor = this.neighbors.find((item) => String(item?.code || '').toUpperCase() === code);
    const neighborName = neighbor?.display_name || neighbor?.name;
    if (neighborName && String(neighborName).toUpperCase() !== key) return neighborName;
    return this.countries?.[code]?.display_name || state?.display_name || neighborName || code;
  }

  /* ------------------------------------------------------------ 绘制 */

  /* 大字号衬线国名统一入口：字距随字号微调，远景大字舒展大气。 */
  _applyLabelFont(ctx, fontPx) {
    ctx.font = `600 ${fontPx.toFixed(1)}px ${FONT_STACK}`;
    if ('letterSpacing' in ctx) {
      ctx.letterSpacing = fontPx >= 14 ? `${(fontPx * 0.09).toFixed(2)}px` : '0px';
    }
  }

  /* 矢量金冠：三尖冠 + 尖顶圆珠。用路径绘制而非「♛」字形——后者在部分
     系统字体里会落到豆腐块字形（tofu），路径版在任何缩放下都清晰可控。
     (cx, cy) 为冠中心，width / height 为冠的包围尺寸。 */
  _drawCrown(ctx, cx, cy, width, height) {
    const hw = width / 2;
    ctx.beginPath();
    ctx.moveTo(cx - hw, cy + height * 0.36);
    ctx.lineTo(cx - hw, cy - height * 0.28);
    ctx.lineTo(cx - width * 0.24, cy + height * 0.02);
    ctx.lineTo(cx, cy - height * 0.42);
    ctx.lineTo(cx + width * 0.24, cy + height * 0.02);
    ctx.lineTo(cx + hw, cy - height * 0.28);
    ctx.lineTo(cx + hw, cy + height * 0.36);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    const dotR = Math.max(1.1, width * 0.10);
    for (const [dx, dy] of [[-hw, -height * 0.36], [0, -height * 0.50], [hw, -height * 0.36]]) {
      ctx.beginPath();
      ctx.arc(cx + dx, cy + dy, dotR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  /* 皇帝两行标注（已 translate/rotate 到锚点、textAlign=center）：
     主行 = 矢量金冠 + 国名（金填+晕描边，与玩家色可辨）；
     副行 = 小字「神圣罗马帝国皇帝」居中于主行之下。 */
  _drawEmperorLabel(ctx, item, chosen, strokeFactor) {
    const { fontPx, textWidth, layout } = chosen;
    const mainRowH = fontPx * 1.08;
    const subRowH = layout.subFontPx * 1.08;
    const mainCenterY = -layout.totalHeight / 2 + mainRowH / 2;
    const subCenterY = mainCenterY + mainRowH / 2 + fontPx * 0.30 + subRowH / 2;
    const crownCx = -layout.mainWidth / 2 + layout.crownW / 2;
    const nameX = -layout.mainWidth / 2 + layout.crownW + layout.crownGap + textWidth / 2;

    /* 金冠 */
    ctx.lineWidth = Math.max(1.2, fontPx * 0.08);
    ctx.lineJoin = 'round';
    ctx.strokeStyle = this.theme.emperorStroke || this.theme.labelStroke;
    ctx.fillStyle = this.theme.emperorFill || this.theme.playerLabel;
    this._drawCrown(ctx, crownCx, mainCenterY, layout.crownW, fontPx * 0.80);

    /* 主行国名：皇帝为金，玩家兼皇帝时保留玩家色以免与玩家标注混淆 */
    this._applyLabelFont(ctx, fontPx);
    ctx.lineWidth = Math.max(2, fontPx * strokeFactor);
    ctx.strokeStyle = this.theme.labelStroke;
    ctx.strokeText(item.name, nameX, mainCenterY);
    ctx.fillStyle = item.isPlayer ? this.theme.playerLabel : (this.theme.emperorFill || this.theme.labelFill);
    ctx.fillText(item.name, nameX, mainCenterY);

    /* 副行：神圣罗马帝国皇帝（小字金字） */
    this._applyLabelFont(ctx, layout.subFontPx);
    ctx.lineWidth = Math.max(1.6, layout.subFontPx * strokeFactor);
    ctx.strokeStyle = this.theme.emperorStroke || this.theme.labelStroke;
    ctx.strokeText(EMPEROR_SUBTITLE, 0, subCenterY);
    ctx.fillStyle = this.theme.emperorFill || this.theme.playerLabel;
    ctx.fillText(EMPEROR_SUBTITLE, 0, subCenterY);
  }

  _drawCountryLabels(ctx, placed) {
    const zoom = this.renderer.zoom;
    const scale = this.renderer.scale();
    const mapWidth = this.renderer.projection.width;
    const candidates = [];

    for (const [code, meta] of Object.entries(this.countries)) {
      const anchors = Array.isArray(meta?.label_anchors) ? meta.label_anchors : [];
      if (!anchors.length) continue;
      const name = this._countryName(code);
      if (!name) continue;
      const isPlayer = code === this.playerCode;
      const tierRank = TIER_RANK[String(meta?.tier || '').toLowerCase()] || 0;
      /* 皇帝标记以烘焙 meta 为准；meta 无此字段时才回退运行时 state。 */
      const isHreEmperor = meta?.is_hre_emperor !== undefined
        ? meta.is_hre_emperor === true
        : (this.states?.[code]?.is_hre_emperor === true
          || this.states?.[code.toUpperCase()]?.is_hre_emperor === true);
      for (const anchor of anchors) {
        const minZoom = Number.isFinite(Number(anchor.min_zoom)) ? Number(anchor.min_zoom) : 0;
        const alpha = smoothstep(minZoom, minZoom + 0.55, zoom);
        if (alpha <= 0.01) continue;
        const spanUv = Number(anchor.axis_span_uv);
        const spanPx = Number.isFinite(spanUv) ? spanUv * mapWidth * scale : 120;
        const chars = Math.max(1, Array.from(name).length);
        /* 皇帝两行字宽：主行 = 国名 + 冠（约 1.1 字宽），副行按 0.58 字号
           计约 4.6 字宽；取大者定字号，避免副标题横贯锚区。 */
        const effectiveChars = isHreEmperor
          ? Math.max(chars + 1.1, EMPEROR_SUBTITLE.length * 0.58)
          : chars;
        let fontPx = clamp(Math.min(spanPx / (effectiveChars * 0.92), 34), 0, 34);
        /* 大国（superpower / major）的长国名（如“法兰西第三共和国”）在
           本土锚区上算出的字号可能略低于 10.5；若直接跳过，法国等列强会
           在常用缩放下完全没有国名。给大国一个 9.5px 的可读下限。 */
        const isMajorPower = tierRank >= TIER_RANK.major;
        const readableFloor = isMajorPower ? 9.5 : 10.5;
        if (fontPx < readableFloor) {
          /* 小锚区皇帝国（如波希米亚）自然字号常年在门槛下：只要不至于
             渲成蚊子字，就抬到可读下限，宁可略宽于锚区跨度、靠碰撞
             优先级让邻居避让，也不能让皇帝标记在常用缩放下消失。 */
          if (isHreEmperor && fontPx >= 7.5) fontPx = EMPEROR_MIN_FONT_PX;
          else if (isMajorPower && fontPx >= 8.5) fontPx = readableFloor;
          else continue;
        }
        candidates.push({
          code,
          name,
          isPlayer,
          isHreEmperor,
          alpha,
          fontPx,
          area: Number(anchor.area_px) || 0,
          tierRank,
          angle: normalizeAngle(anchor.axis_angle_deg),
          uv: (() => {
            const uv = this._uv(anchor.polylabel_uv);
            const off = LABEL_UV_OFFSETS[code];
            if (off) {
              uv.u = ((uv.u + off[0]) % 1 + 1) % 1;
              uv.v = clamp(uv.v + off[1], 0, 1);
            }
            return uv;
          })(),
        });
      }
    }

    /* 优先级：玩家 > 皇帝 > tier（superpower > major > regional > minor > background）
       > 锚区面积 > 字号。神罗密集区中皇帝与大诸侯 / 选帝侯先落位，
       三大选帝主教领与 HRE_MINOR 依次避让，绝不互相压盖。 */
    candidates.sort((a, b) => {
      if (a.isPlayer !== b.isPlayer) return a.isPlayer ? -1 : 1;
      if (a.isHreEmperor !== b.isHreEmperor) return a.isHreEmperor ? -1 : 1;
      if (b.tierRank !== a.tierRank) return b.tierRank - a.tierRank;
      if (b.area !== a.area) return b.area - a.area;
      return b.fontPx - a.fontPx;
    });

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';

    const strokeFactor = Number(this.theme.labelStrokeWidth) > 0 ? Number(this.theme.labelStrokeWidth) : 0.16;

    for (const item of candidates) {
      const copies = this.renderer.uvToLocalCopies(item.uv.u, item.uv.v);
      for (const point of copies) {
        if (point.x < -160 || point.x > this.width + 160 || point.y < -80 || point.y > this.height + 80) continue;

        const rad = (item.angle * Math.PI) / 180;
        const cos = Math.abs(Math.cos(rad));
        const sin = Math.abs(Math.sin(rad));

        /* 防重叠降级：理想字号被压盖时按 0.84 / 0.72 两档收缩重试，
           密集区小诸侯也能留位，而不是直接丢弃。 */
        const minFontPx = item.isHreEmperor
          ? EMPEROR_MIN_SHRUNK_FONT_PX
          : (item.tierRank >= TIER_RANK.major ? 9.0 : 11);
        let chosen = null;
        for (const shrink of [1, 0.84, 0.72]) {
          const fontPx = item.fontPx * shrink;
          if (fontPx < minFontPx) break;
          this._applyLabelFont(ctx, fontPx);
          const textWidth = this._measureText(ctx, item.name);
          /* 皇帝两行版式尺寸：主行（含冠）与副行取宽者为总宽，
             总高 = 主行高 + 行距 + 副行高，碰撞盒据此避让。 */
          let layout = null;
          if (item.isHreEmperor) {
            const subFontPx = Math.max(8.5, fontPx * 0.58);
            const crownW = fontPx * 0.92;
            const crownGap = fontPx * 0.22;
            const mainWidth = crownW + crownGap + textWidth;
            this._applyLabelFont(ctx, subFontPx);
            const subWidth = this._measureText(ctx, EMPEROR_SUBTITLE);
            layout = {
              subFontPx,
              crownW,
              crownGap,
              mainWidth,
              subWidth,
              totalWidth: Math.max(mainWidth, subWidth),
              totalHeight: fontPx * 1.08 + fontPx * 0.30 + subFontPx * 1.08,
            };
          }
          const boxW = (layout ? layout.totalWidth : textWidth) * cos
            + (layout ? layout.totalHeight : fontPx) * sin;
          const boxH = (layout ? layout.totalWidth : textWidth) * sin
            + (layout ? layout.totalHeight : fontPx) * cos;
          const box = {
            x0: point.x - boxW / 2 - 3,
            y0: point.y - boxH / 2 - 2,
            x1: point.x + boxW / 2 + 3,
            y1: point.y + boxH / 2 + 2,
          };
          if (!placed.some((other) => boxesOverlap(box, other))) {
            chosen = { box, fontPx, textWidth, layout };
            break;
          }
        }
        if (!chosen) continue;
        placed.push(chosen.box);

        ctx.save();
        ctx.translate(point.x, point.y);
        ctx.rotate(rad);
        ctx.globalAlpha = item.alpha;
        if (item.isHreEmperor && chosen.layout) {
          this._drawEmperorLabel(ctx, item, chosen, strokeFactor);
        } else {
          this._applyLabelFont(ctx, chosen.fontPx);
          ctx.lineWidth = Math.max(2, chosen.fontPx * strokeFactor);
          ctx.strokeStyle = this.theme.labelStroke;
          ctx.strokeText(item.name, 0, 0);
          ctx.fillStyle = item.isPlayer
            ? this.theme.playerLabel
            : (item.isHreEmperor ? this.theme.emperorFill : this.theme.labelFill);
          ctx.fillText(item.name, 0, 0);
        }
        ctx.restore();
      }
    }
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    ctx.globalAlpha = 1;
  }

  /* 殖民地/属地大字标签：按 (宗主, region) 聚合殖民省，取面积最大的
     省份 polylabel 作为锚点。英属印度、法属西非、比属刚果等大块殖民地
     不再只是“一块无名的宗主色”，在列强本土标签之外也能被认出。 */
  _drawColonialLabels(ctx, placed) {
    const zoom = this.renderer.zoom;
    const alpha = smoothstep(3.2, 4.0, zoom);
    if (alpha <= 0.01) return;

    const groups = new Map();
    for (const province of this.provinces) {
      if (!province?.is_colonial || !province?.region || !province?.colonial_owner) continue;
      const owner = String(province.colonial_owner).toUpperCase();
      const key = `${owner}\u0000${province.region}`;
      let group = groups.get(key);
      if (!group) {
        group = { owner, region: String(province.region), area: 0, anchor: null, anchorArea: -1 };
        groups.set(key, group);
      }
      const area = Number(province.area_px) || 0;
      group.area += area;
      if (area > group.anchorArea && Array.isArray(province.polylabel_uv)) {
        group.anchorArea = area;
        group.anchor = province.polylabel_uv;
      }
    }

    const candidates = [];
    for (const group of groups.values()) {
      /* 小岛/单省属地不抢字：仅给面积足够、且在列强色块上可读的大殖民地。 */
      if (!group.anchor || group.area < 1400) continue;
      const fontPx = clamp(10.5 + Math.sqrt(group.area) / 14, 11, 17);
      candidates.push({
        name: group.region,
        uv: this._uv(group.anchor),
        fontPx,
        area: group.area,
      });
    }
    if (!candidates.length) return;

    candidates.sort((a, b) => b.area - a.area);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';

    for (const item of candidates) {
      const copies = this.renderer.uvToLocalCopies(item.uv.u, item.uv.v);
      for (const point of copies) {
        if (point.x < -120 || point.x > this.width + 120 || point.y < -60 || point.y > this.height + 60) continue;
        this._applyLabelFont(ctx, item.fontPx);
        const textWidth = this._measureText(ctx, item.name);
        const box = {
          x0: point.x - textWidth / 2 - 3,
          y0: point.y - item.fontPx / 2 - 2,
          x1: point.x + textWidth / 2 + 3,
          y1: point.y + item.fontPx / 2 + 2,
        };
        if (placed.some((other) => boxesOverlap(box, other))) continue;
        placed.push(box);

        ctx.save();
        ctx.globalAlpha = alpha * 0.9;
        ctx.lineWidth = Math.max(1.8, item.fontPx * 0.18);
        ctx.strokeStyle = this.theme.provinceStroke;
        ctx.strokeText(item.name, point.x, point.y);
        ctx.fillStyle = this.theme.provinceFill;
        ctx.fillText(item.name, point.x, point.y);
        ctx.restore();
      }
    }
    ctx.globalAlpha = 1;
  }

  /** 五角星路径（首都标记，屏幕像素半径 r）。 */
  _starPath(ctx, cx, cy, r) {
    ctx.beginPath();
    for (let i = 0; i < 10; i += 1) {
      const rad = i % 2 === 0 ? r : r * 0.45;
      const angle = -Math.PI / 2 + (i * Math.PI) / 5;
      const x = cx + rad * Math.cos(angle);
      const y = cy + rad * Math.sin(angle);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
  }

  /**
   * 首都星标：优先用后端吸附的 ``capital_uv``（真实首都坐标），
   * 缺省时退回首都省省份面位置；zoom ≥ 1.6 起渐显（低于此国名层级已足够）；
   * 与已放置标签盒碰撞时跳过。
   */
  _drawCapitalMarkers(ctx, placed) {
    if (this._isInteracting()) return;
    const zoom = this.renderer.zoom;
    const alpha = smoothstep(1.6, 2.2, zoom);
    if (alpha <= 0.01 || !this.states) return;
    const byId = this.provincesById;
    const radius = 6.5;
    for (const [code, state] of Object.entries(this.states)) {
      const capitalPid = state?.capital_province;
      const capitalUv = Array.isArray(state?.capital_uv) ? state.capital_uv : null;
      const province = capitalPid ? byId.get(String(capitalPid)) : null;
      if (!capitalUv && (!province || !province.polylabel_uv)) continue;
      const uv = this._uv(capitalUv || province.polylabel_uv);
      const copies = this.renderer.uvToLocalCopies(uv.u, uv.v);
      for (const point of copies) {
        if (point.x < -20 || point.x > this.width + 20 || point.y < -20 || point.y > this.height + 20) continue;
        const box = { x0: point.x - radius - 2, y0: point.y - radius - 2, x1: point.x + radius + 2, y1: point.y + radius + 2 };
        if (placed.some((other) => boxesOverlap(box, other))) continue;
        ctx.save();
        ctx.globalAlpha = alpha;
        this._starPath(ctx, point.x, point.y, radius);
        ctx.fillStyle = '#e8b73a';
        ctx.strokeStyle = 'rgba(46,28,14,0.9)';
        ctx.lineWidth = 1.2;
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
      void code;
    }
  }

  _drawProvinceLabels(ctx, placed) {
    /* 拖拽 / 缩放动画中跳过省名（逐省投影 + 碰撞最贵）；停稳后的
       首帧重绘（move 收尾 / dragend）会恢复，至多滞后一帧。 */
    if (this._isInteracting()) return;
    const zoom = this.renderer.zoom;
    const alpha = smoothstep(4.2, 5.1, zoom);
    if (alpha <= 0.01) return;
    const fontPx = clamp(10 + (zoom - 4.2) * 1.6, 10, 15);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.font = `500 ${fontPx.toFixed(1)}px ${FONT_STACK}`;

    const capitalPids = new Set(
      Object.values(this.states || {})
        .map((state) => state?.capital_province)
        .filter(Boolean)
        .map(String),
    );
    for (const province of this.provinces) {
      const name = capitalPids.has(String(province.province_id || ''))
        ? `★ ${province.display_name}`
        : province.display_name;
      if (!name) continue;
      const uv = this._uv(province.polylabel_uv);
      const copies = this.renderer.uvToLocalCopies(uv.u, uv.v);
      for (const point of copies) {
        if (point.x < -80 || point.x > this.width + 80 || point.y < -40 || point.y > this.height + 40) continue;
        const textWidth = this._measureText(ctx, name);
        const box = {
          x0: point.x - textWidth / 2 - 2,
          y0: point.y - fontPx / 2 - 1,
          x1: point.x + textWidth / 2 + 2,
          y1: point.y + fontPx / 2 + 1,
        };
        if (placed.some((other) => boxesOverlap(box, other))) continue;
        placed.push(box);

        ctx.globalAlpha = alpha * 0.92;
        ctx.lineWidth = 2.4;
        ctx.strokeStyle = this.theme.provinceStroke;
        ctx.strokeText(name, point.x, point.y);
        ctx.fillStyle = this.theme.provinceFill;
        ctx.fillText(name, point.x, point.y);
      }
    }
    ctx.globalAlpha = 1;
  }

  /* ------------------------------------------------------------ 弧线 */

  _arcPoints(fromUv, toUv) {
    const renderer = this.renderer;
    const a = renderer.uvToWorld(fromUv.u, fromUv.v);
    const b = renderer.uvToWorld(toUv.u, toUv.v);
    const mapWidth = renderer.projection.width;
    let dx = b.x - a.x;
    dx -= Math.round(dx / mapWidth) * mapWidth;
    /* 起点也取离视口中心最近的那份经度副本：跨日界线时 a / b 的世界坐标
       可能分处地图两端，若不平移起点，弧线会被画到屏外而“消失”。 */
    let startX = a.x;
    startX -= Math.round((startX - renderer.center.x) / mapWidth) * mapWidth;
    const p0 = renderer.worldToScreenRaw(startX, a.y);
    const p1 = renderer.worldToScreenRaw(startX + dx, b.y);
    const ddx = p1.x - p0.x;
    const ddy = p1.y - p0.y;
    const bend = 0.2;
    const cx = (p0.x + p1.x) / 2 - ddy * bend;
    const cy = (p0.y + p1.y) / 2 + ddx * bend;
    return { p0, p1, cx, cy };
  }

  _strokeArc(ctx, arc) {
    ctx.beginPath();
    ctx.moveTo(arc.p0.x, arc.p0.y);
    ctx.quadraticCurveTo(arc.cx, arc.cy, arc.p1.x, arc.p1.y);
    ctx.stroke();
  }

  _drawArcs(ctx, time) {
    if (!this.playerCode) return;
    const playerUv = this._anchorUvFor(this.playerCode);
    if (!playerUv) return;

    const warCodes = new Set();
    for (const war of this.activeWars) {
      const code = String(war?.enemy_code || war?.code || '').toUpperCase();
      if (code) warCodes.add(code);
    }

    ctx.lineCap = 'round';

    if (this.mode === 'diplomacy') {
      for (const item of this.neighbors) {
        const code = String(item?.code || '').toUpperCase();
        if (!code || code === this.playerCode) continue;
        const targetUv = this._anchorUvFor(code);
        if (!targetUv) continue;
        const stroke = this._lineStroke(this.states?.[code] || this.states?.[item.code] || {}, item);
        const arc = this._arcPoints(playerUv, targetUv);
        ctx.setLineDash(stroke.dash || []);
        ctx.lineWidth = 2;
        ctx.strokeStyle = stroke.color;
        ctx.globalAlpha = 0.9;
        this._strokeArc(ctx, arc);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(arc.p0.x, arc.p0.y, 2.6, 0, Math.PI * 2);
        ctx.fillStyle = stroke.color;
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    for (const code of warCodes) {
      if (code === this.playerCode) continue;
      const targetUv = this._anchorUvFor(code);
      if (!targetUv) continue;
      const arc = this._arcPoints(playerUv, targetUv);
      const pulse = 0.5 + 0.5 * Math.sin(time * 3.2);

      ctx.setLineDash([]);
      ctx.lineWidth = 5 + pulse * 2.5;
      ctx.strokeStyle = this.theme.danger;
      ctx.globalAlpha = 0.16 + pulse * 0.14;
      this._strokeArc(ctx, arc);

      ctx.setLineDash([8, 6]);
      ctx.lineDashOffset = -time * 22;
      ctx.lineWidth = 2.4;
      ctx.globalAlpha = 0.92;
      this._strokeArc(ctx, arc);
      ctx.setLineDash([]);
      ctx.lineDashOffset = 0;

      ctx.beginPath();
      ctx.arc(arc.p1.x, arc.p1.y, 4.2 + pulse * 1.2, 0, Math.PI * 2);
      ctx.fillStyle = this.theme.danger;
      ctx.globalAlpha = 0.95;
      ctx.fill();
      ctx.lineWidth = 1.3;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  _lineStroke(state, neighbor) {
    const theme = this.theme;
    const status = `${neighbor?.status || state.status || ''}`.toLowerCase();
    const diplo = `${neighbor?.diplomacy_status || state.diplomacy_status || ''}`.toLowerCase();
    if (/at_war|\bwar\b|交战|宣战/.test(status)) return { color: theme.danger, dash: [7, 6] };
    if (/allied|alliance/.test(status) || /同盟|结盟/.test(diplo)) return { color: theme.alliance, dash: null };
    if (/trade|贸易|商约/.test(status)) return { color: theme.ok, dash: [6, 6] };
    if (/deter|威慑/.test(status) || /威慑/.test(diplo)) return { color: theme.danger, dash: [3, 5] };
    if (/truce|互不侵犯|调停/.test(status)) return { color: theme.ok, dash: [2, 6] };
    if (/敌对|hostile/.test(diplo)) return { color: theme.danger, dash: [7, 6] };
    return { color: theme.neutral, dash: [2, 6] };
  }
}

export default MapLabels;
