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

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'webgl-map-overlay';
    this.canvas.setAttribute('aria-hidden', 'true');
    this.stage.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d');

    this.provinces = [];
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
    this._disposed = false;
    this._time = 0;
    this._raf = 0;

    /* 视图（center / zoom）每帧变化后同帧同步重绘，杜绝标注滞后一帧。 */
    this._onMove = () => this._drawNow();
    this._onResize = () => { this._resize(); this._drawNow(); };
    renderer.on('move', this._onMove);
    renderer.on('resize', this._onResize);
    this._resize();
    this._tick = this._tick.bind(this);
    this._schedule();
  }

  /* ------------------------------------------------------------ 数据 */

  setMeta(provinces, countries) {
    this.provinces = Array.isArray(provinces) ? provinces.filter(Boolean) : [];
    this.countries = countries && typeof countries === 'object' ? countries : {};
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
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;
  }

  requestDraw() {
    this._needsDraw = true;
  }

  _schedule() {
    if (this._disposed) return;
    this._raf = window.requestAnimationFrame(this._tick);
  }

  /* 立即同步重绘（不等下一动画帧），供 'move' / 'resize' / 自身动画共用。 */
  _drawNow() {
    if (this._disposed) return;
    this._needsDraw = false;
    const time = this.activeWars.length > 0 ? performance.now() / 1000 : this._time;
    try {
      this.draw(time);
    } catch (error) {
      console.error('[webgl-map] overlay draw failed', error);
    }
  }

  _tick(now) {
    if (this._disposed) return;
    this._schedule();
    const animating = this.activeWars.length > 0;
    if (animating) {
      this._time = now / 1000;
      this._needsDraw = true;
    }
    if (!this._needsDraw) return;
    this._drawNow();
  }

  dispose() {
    this._disposed = true;
    window.cancelAnimationFrame(this._raf);
    this.renderer.off('move', this._onMove);
    this.renderer.off('resize', this._onResize);
    this.canvas.remove();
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
    const state = this.states?.[code] || this.states?.[code.toUpperCase()];
    if (state?.display_name) return state.display_name;
    const neighbor = this.neighbors.find((item) => String(item?.code || '').toUpperCase() === code);
    if (neighbor?.display_name || neighbor?.name) return neighbor.display_name || neighbor.name;
    return this.countries?.[code]?.display_name || code;
  }

  /* ------------------------------------------------------------ 绘制 */

  draw(time = 0) {
    const ctx = this.ctx;
    if (!ctx) return;
    /* 时代切换（body[data-era] 变化）可能不触发 setTheme，每帧轻量重算底色。 */
    this._recomputeTheme();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    if (!this.provinces.length && !Object.keys(this.countries).length) return;

    this._drawArcs(ctx, time);
    const placed = [];
    this._drawCountryLabels(ctx, placed);
    this._drawProvinceLabels(ctx, placed);
  }

  /* 大字号衬线国名统一入口：字距随字号微调，远景大字舒展大气。 */
  _applyLabelFont(ctx, fontPx) {
    ctx.font = `600 ${fontPx.toFixed(1)}px ${FONT_STACK}`;
    if ('letterSpacing' in ctx) {
      ctx.letterSpacing = fontPx >= 14 ? `${(fontPx * 0.09).toFixed(2)}px` : '0px';
    }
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
      for (const anchor of anchors) {
        const minZoom = Number.isFinite(Number(anchor.min_zoom)) ? Number(anchor.min_zoom) : 0;
        const alpha = smoothstep(minZoom, minZoom + 0.55, zoom);
        if (alpha <= 0.01) continue;
        const spanUv = Number(anchor.axis_span_uv);
        const spanPx = Number.isFinite(spanUv) ? spanUv * mapWidth * scale : 120;
        const chars = Math.max(1, Array.from(name).length);
        const fontPx = clamp(Math.min(spanPx / (chars * 0.92), 38), 0, 38);
        if (fontPx < 10.5) continue;
        candidates.push({
          code,
          name,
          isPlayer,
          alpha,
          fontPx,
          area: Number(anchor.area_px) || 0,
          tierRank,
          angle: normalizeAngle(anchor.axis_angle_deg),
          uv: this._uv(anchor.polylabel_uv),
        });
      }
    }

    /* 优先级：玩家 > tier（superpower > major > regional > minor > background）
       > 锚区面积 > 字号。神罗密集区中大诸侯 / 选帝侯先落位，
       三大选帝主教领与 HRE_MINOR 依次避让，绝不互相压盖。 */
    candidates.sort((a, b) => {
      if (a.isPlayer !== b.isPlayer) return a.isPlayer ? -1 : 1;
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
        let chosen = null;
        for (const shrink of [1, 0.84, 0.72]) {
          const fontPx = item.fontPx * shrink;
          if (fontPx < 11) break;
          this._applyLabelFont(ctx, fontPx);
          const textWidth = ctx.measureText(item.name).width;
          const boxW = textWidth * cos + fontPx * sin;
          const boxH = textWidth * sin + fontPx * cos;
          const box = {
            x0: point.x - boxW / 2 - 3,
            y0: point.y - boxH / 2 - 2,
            x1: point.x + boxW / 2 + 3,
            y1: point.y + boxH / 2 + 2,
          };
          if (!placed.some((other) => boxesOverlap(box, other))) {
            chosen = { box, fontPx, textWidth };
            break;
          }
        }
        if (!chosen) continue;
        placed.push(chosen.box);

        ctx.save();
        ctx.translate(point.x, point.y);
        ctx.rotate(rad);
        ctx.globalAlpha = item.alpha;
        this._applyLabelFont(ctx, chosen.fontPx);
        ctx.lineWidth = Math.max(2, chosen.fontPx * strokeFactor);
        ctx.strokeStyle = this.theme.labelStroke;
        ctx.strokeText(item.name, 0, 0);
        ctx.fillStyle = item.isPlayer ? this.theme.playerLabel : this.theme.labelFill;
        ctx.fillText(item.name, 0, 0);
        ctx.restore();
      }
    }
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    ctx.globalAlpha = 1;
  }

  _drawProvinceLabels(ctx, placed) {
    const zoom = this.renderer.zoom;
    const alpha = smoothstep(4.2, 5.1, zoom);
    if (alpha <= 0.01) return;
    const fontPx = clamp(10 + (zoom - 4.2) * 1.6, 10, 15);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.font = `500 ${fontPx.toFixed(1)}px ${FONT_STACK}`;

    for (const province of this.provinces) {
      const name = province.display_name;
      if (!name) continue;
      const uv = this._uv(province.polylabel_uv);
      const copies = this.renderer.uvToLocalCopies(uv.u, uv.v);
      for (const point of copies) {
        if (point.x < -80 || point.x > this.width + 80 || point.y < -40 || point.y > this.height + 40) continue;
        const textWidth = ctx.measureText(name).width;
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
    const p0 = renderer.worldToScreenRaw(a.x, a.y);
    const p1 = renderer.worldToScreenRaw(a.x + dx, b.y);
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
