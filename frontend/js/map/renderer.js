/* ==========================================================================
   renderer.js — WebGL 正交相机地图渲染器（Three.js）

   职责：
     · THREE.WebGLRenderer + THREE.OrthographicCamera 渲染一张「铺满视口」的平面，
       片元着色器按世界坐标反算贴图 uv（wrapS = Repeat → 横向无限无缝循环）；
     · devicePixelRatio（上限 2）、阻尼拖拽平移、以光标为锚点的滚轮缩放、
       纵向钳制（Y 限制在地图南北边界内）；
     · flyToLonLat(lat, lng, zoom) 平滑定位；
     · lonLatToScreen / screenToUv 坐标互转、invalidateSize / dispose、
       webglcontextlost / webglcontextrestored 恢复；
     · 对外派发 'move'（以及 pointer / click / dblclick / leave），保证
       外交卡 reanchorDiplomacyCard() 无缝跟随。
   ========================================================================== */

import * as THREE from '../../../vendor/three.module.min.js';
import { MAP_VERTEX_SHADER, MAP_FRAGMENT_SHADER, MAP_UNIFORM_DEFAULTS } from './shaders.js';
import { LUT_WIDTH, LUT_HEIGHT } from './lut.js';

const DRAG_THRESHOLD_PX = 5;
const FRICTION = 0.88;
const ZOOM_EASE = 0.22;
/* 动态分辨率：拖拽 / 缩放中降至满 DPR 的 0.75 倍，停稳 200ms 后恢复。 */
const INTERACTION_DPR_FACTOR = 0.75;
const INTERACTION_IDLE_MS = 200;

function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function wrap01(value) {
  return ((value % 1) + 1) % 1;
}

/** 载入图片（不解码颜色空间，供 provinces_id 逐像素读取）。 */
export function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.decoding = 'sync';
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`贴图载入失败：${url}`));
    image.src = url;
  });
}

/**
 * 按烘焙契约创建贴图：flipY = false、wrapS = Repeat / wrapT = ClampToEdge。
 *
 * - 连续贴图（terrain_paper / border_sdf）：开启 mipmap 三线性过滤 + 各向异性，
 *   缩小时不再闪烁 / 混叠。`mipmaps` 未指定时默认随 `nearest = false` 开启。
 * - ID 贴图（provinces_id）：调用方传 `{ nearest: true, mipmaps: false }`，
 *   保持 Nearest 且无 mipmap，逐像素 idx 解码绝不能被滤波模糊。
 *
 * @param {HTMLImageElement|HTMLCanvasElement|ImageBitmap} image
 * @param {{ nearest?: boolean, mipmaps?: boolean, anisotropy?: number }} [options]
 */
export function createMapTexture(image, { nearest = false, mipmaps, anisotropy = 1 } = {}) {
  const useMipmaps = nearest ? false : (mipmaps ?? true);
  const texture = new THREE.Texture(image);
  texture.flipY = false;
  texture.generateMipmaps = useMipmaps;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.magFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter;
  texture.minFilter = useMipmaps
    ? THREE.LinearMipmapLinearFilter
    : (nearest ? THREE.NearestFilter : THREE.LinearFilter);
  texture.anisotropy = useMipmaps ? Math.max(1, Math.min(8, Math.floor(anisotropy) || 1)) : 1;
  texture.colorSpace = THREE.NoColorSpace;
  texture.premultiplyAlpha = false;
  texture.needsUpdate = true;
  return texture;
}

export class MapRenderer {
  /**
   * @param {HTMLElement} container 宿主容器（#map）
   * @param {object} [options]
   */
  constructor(container, options = {}) {
    this.container = container;
    this.maxZoom = Number.isFinite(options.maxZoom) ? options.maxZoom : 8;
    this.minZoomFloor = Number.isFinite(options.minZoomFloor) ? options.minZoomFloor : 1.2;
    this.projection = {
      width: 4096,
      height: 2048,
      bounds: [-180, -60, 180, 82],
    };

    this.listeners = new Map();
    this.center = { x: this.projection.width / 2, y: this.projection.height / 2 };
    this.zoom = 3;
    this.zoomTarget = 3;
    this.minZoom = this.minZoomFloor;
    this.velocity = { x: 0, y: 0 };
    this.anchor = null;
    this.flight = null;
    this.dragging = false;
    this.animate = false;
    this.time = 0;
    this._dirty = true;
    this._moved = false;
    this._disposed = false;
    this._contextLost = false;
    this._lastFrame = 0;
    this._pointers = new Map();
    this._pinchDistance = 0;
    this._fullPixelRatio = 1;
    this._appliedPixelRatio = 0;
    this._interactionUntil = 0;

    this._raf = 0;
    this.failed = false;
    /* 帧回调必须先绑定：invalidateSize() 会经由 _invalidate() 预约首帧。 */
    this._frame = this._frame.bind(this);
    this._buildDom();
    this._buildRenderer();
    this._bindEvents();
    this.invalidateSize();
    this._scheduleFrame();
  }

  /* ------------------------------------------------------------ 构建 */

  _buildDom() {
    const stage = document.createElement('div');
    stage.className = 'webgl-map-stage';
    const canvas = document.createElement('canvas');
    canvas.className = 'webgl-map-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    stage.appendChild(canvas);
    this.container.appendChild(stage);
    this.stage = stage;
    this.canvas = canvas;
  }

  _buildRenderer() {
    /* 先把纯 JS 的场景 / uniform / 材质建好，再尝试拿 WebGL 上下文：
       不可用时所有 setUniform / setTextures 调用仍然安全，只有绘制被跳过。 */
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    this.camera.position.set(0, 0, 5);

    this.uniforms = {};
    for (const [key, value] of Object.entries(MAP_UNIFORM_DEFAULTS)) {
      this.uniforms[key] = { value: Array.isArray(value) ? new THREE.Vector2(value[0], value[1]) : value };
    }
    for (const key of ['uInkColor', 'uCoastColor', 'uSeaDeep', 'uSeaShallow', 'uHighlight', 'uPaperTint', 'uProvinceLineColor']) {
      const value = MAP_UNIFORM_DEFAULTS[key];
      this.uniforms[key] = { value: new THREE.Vector3(value[0], value[1], value[2]) };
    }
    this.uniforms.uMapSize = { value: new THREE.Vector2(this.projection.width, this.projection.height) };
    this.uniforms.uTexel = {
      value: new THREE.Vector2(1 / this.projection.width, 1 / this.projection.height),
    };
    this.uniforms.uProvincesId = { value: null };
    this.uniforms.uTerrain = { value: null };
    this.uniforms.uBorderSdf = { value: null };
    this.uniforms.uLut = { value: null };

    this.material = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: MAP_VERTEX_SHADER,
      fragmentShader: MAP_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      transparent: false,
    });

    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.material);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);

    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: false,
        alpha: false,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: false,
      });
      this.renderer.setClearColor(0x0b1a17, 1);
      this.renderer.autoClear = true;
    } catch (error) {
      /* WebGL 初始化失败（禁用 GPU / 老显卡 / 无头环境）：降级但不阻断主菜单与 HUD。 */
      console.error('[webgl-map] WebGL 初始化失败', error);
      this.renderer = null;
      this.failed = true;
      this._buildFallbackNotice();
    }
  }

  /* WebGL 不可用时的 #map 占位提示：纯本地 DOM，不含任何外链资源。 */
  _buildFallbackNotice() {
    this.canvas?.remove?.();
    const notice = document.createElement('div');
    notice.className = 'webgl-map-fallback';
    notice.setAttribute('role', 'status');
    notice.innerHTML = '<b>地图渲染不可用</b>'
      + '<span>当前环境未能启用 WebGL，地图与省份交互已暂停；其余界面（主菜单、HUD、事件与回合推演）可正常使用。</span>';
    this.stage?.appendChild(notice);
    this.fallbackNotice = notice;
  }

  _bindEvents() {
    this._onPointerDown = (event) => {
      if (event.button !== undefined && event.button !== 0) return;
      this.canvas.setPointerCapture?.(event.pointerId);
      this._pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (this._pointers.size === 2) {
        this._pinchDistance = this._pinchSpan();
        return;
      }
      this.dragging = true;
      this._moved = false;
      this._dragStart = { x: event.clientX, y: event.clientY };
      this._lastPointer = { x: event.clientX, y: event.clientY };
      this.velocity.x = 0;
      this.velocity.y = 0;
      this.flight = null;
      this.emit('dragstart', { event });
    };

    this._onPointerMove = (event) => {
      if (this._pointers.has(event.pointerId)) {
        this._pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      }
      if (this._pointers.size >= 2) {
        const span = this._pinchSpan();
        if (this._pinchDistance > 0 && span > 0) {
          const before = this.zoomTarget;
          this.zoomBy(Math.log2(span / this._pinchDistance), this._viewportCenter());
          if (this.zoomTarget !== before) {
            this._noteInteraction();
            this._emitMove();
          }
        }
        this._pinchDistance = span;
        this._moved = true;
        return;
      }
      if (this.dragging) {
        const dx = event.clientX - this._lastPointer.x;
        const dy = event.clientY - this._lastPointer.y;
        this._lastPointer = { x: event.clientX, y: event.clientY };
        const total = Math.hypot(
          event.clientX - this._dragStart.x,
          event.clientY - this._dragStart.y,
        );
        if (total > DRAG_THRESHOLD_PX) this._moved = true;
        const scale = this.scale();
        this.center.x -= dx / scale;
        this.center.y += dy / scale;
        this.velocity.x = -dx / scale;
        this.velocity.y = dy / scale;
        this._clampCenter();
        this._invalidate();
        this._noteInteraction();
        /* 直接鼠标拖拽更新视图时也必须同步派发 'move'，标注层据此合并调度重绘。 */
        this._emitMove();
        this.emit('drag', { event });
        return;
      }
      const uv = this.screenToUv(event.clientX, event.clientY);
      this.emit('pointermove', { uv, clientX: event.clientX, clientY: event.clientY, event });
    };

    this._onPointerUp = (event) => {
      this._pointers.delete(event.pointerId);
      if (this._pointers.size < 2) this._pinchDistance = 0;
      if (!this.dragging) return;
      this.dragging = false;
      this.canvas.releasePointerCapture?.(event.pointerId);
      this.emit('dragend', { event });
      /* 仅左键释放算「选择点击」，右键 / 中键不产生 click */
      if (!this._moved && event.button === 0) {
        const uv = this.screenToUv(event.clientX, event.clientY);
        this.emit('click', { uv, clientX: event.clientX, clientY: event.clientY, event });
      }
    };

    this._onDblClick = (event) => {
      const uv = this.screenToUv(event.clientX, event.clientY);
      this.emit('dblclick', { uv, clientX: event.clientX, clientY: event.clientY, event });
    };

    /* 右键：阻止浏览器菜单，只把 uv / 坐标交给上层做「省份 → 归属国」路由。 */
    this._onContextMenu = (event) => {
      event.preventDefault();
      const uv = this.screenToUv(event.clientX, event.clientY);
      this.emit('contextmenu', { uv, clientX: event.clientX, clientY: event.clientY, event });
    };

    this._onWheel = (event) => {
      event.preventDefault();
      const delta = event.deltaMode === 1 ? event.deltaY * 32 : event.deltaY;
      const step = clamp(-delta * (event.ctrlKey ? 0.01 : 0.0022), -1.6, 1.6);
      if (!Number.isFinite(step) || step === 0) return;
      const rect = this.canvas.getBoundingClientRect();
      const point = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      this.zoomBy(step, point);
    };

    this._onLeave = () => this.emit('leave', {});

    this._onContextLost = (event) => {
      event.preventDefault();
      this._contextLost = true;
      this.emit('contextlost', {});
    };

    this._onContextRestored = () => {
      this._contextLost = false;
      this._invalidate();
      this.emit('contextrestored', {});
    };

    /* 切回前台时补一帧：后台期间 RAF 被浏览器暂停，恢复后需要重绘。 */
    this._onVisibilityChange = () => {
      if (document.visibilityState === 'visible') this._invalidate();
    };

    this.canvas.addEventListener('pointerdown', this._onPointerDown);
    this.canvas.addEventListener('pointermove', this._onPointerMove);
    this.canvas.addEventListener('pointerup', this._onPointerUp);
    this.canvas.addEventListener('pointercancel', this._onPointerUp);
    this.canvas.addEventListener('dblclick', this._onDblClick);
    this.canvas.addEventListener('contextmenu', this._onContextMenu);
    this.canvas.addEventListener('wheel', this._onWheel, { passive: false });
    this.canvas.addEventListener('pointerleave', this._onLeave);
    this.canvas.addEventListener('webglcontextlost', this._onContextLost);
    this.canvas.addEventListener('webglcontextrestored', this._onContextRestored);
    document.addEventListener('visibilitychange', this._onVisibilityChange);
  }

  _pinchSpan() {
    const points = Array.from(this._pointers.values());
    if (points.length < 2) return 0;
    return Math.hypot(points[0].x - points[1].x, points[0].y - points[1].y);
  }

  _viewportCenter() {
    return { x: this.width / 2, y: this.height / 2 };
  }

  /* ------------------------------------------------------------ 事件 */

  on(name, fn) {
    if (typeof fn !== 'function') return this;
    if (!this.listeners.has(name)) this.listeners.set(name, new Set());
    this.listeners.get(name).add(fn);
    return this;
  }

  off(name, fn) {
    this.listeners.get(name)?.delete(fn);
    return this;
  }

  emit(name, payload) {
    const set = this.listeners.get(name);
    if (!set) return;
    for (const fn of Array.from(set)) {
      try {
        fn(payload);
      } catch (error) {
        /* 单个监听器异常不应中断渲染循环 */
        console.error('[webgl-map] listener error', error);
      }
    }
  }

  /* 视图参数（center / zoom）发生变化后派发 'move'，标注层据此同帧重绘。 */
  _emitMove() {
    this.emit('move', { view: this.getView() });
  }

  /* ------------------------------------------------------------ 投影 */

  setProjection(projection) {
    if (!projection) return;
    const width = Number(projection.width) || 4096;
    const height = Number(projection.height) || 2048;
    const bounds = Array.isArray(projection.bounds) && projection.bounds.length >= 4
      ? projection.bounds.map(Number)
      : [-180, -60, 180, 82];
    this.projection = { width, height, bounds };
    this.uniforms.uMapSize.value.set(width, height);
    this.uniforms.uTexel.value.set(1 / width, 1 / height);
    this.center.x = width / 2;
    this.center.y = height / 2;
    this._recomputeMinZoom();
    this._clampCenter();
    this._invalidate();
    this._emitMove();
  }

  /** CSS 像素 / 世界像素（世界像素 == 贴图像素）。 */
  scale(zoom = this.zoom) {
    return (256 * Math.pow(2, zoom)) / this.projection.width;
  }

  _recomputeMinZoom() {
    const byWidth = Math.log2(Math.max(1, this.width) / 256);
    /* 视口不得超出地图南北边界：H * (256 * 2^z / W) >= 视口高。 */
    const byHeight = Math.log2(
      (Math.max(1, this.height) * this.projection.width) / (256 * this.projection.height),
    );
    this.minZoom = Math.max(this.minZoomFloor, byWidth, byHeight);
    if (this.zoom < this.minZoom) {
      this.zoom = this.minZoom;
      this.zoomTarget = this.minZoom;
    }
    if (this.zoom > this.maxZoom) {
      this.zoom = this.maxZoom;
      this.zoomTarget = this.maxZoom;
    }
  }

  _clampCenter() {
    const viewW = this.width / this.scale();
    const viewH = this.height / this.scale();
    const { width, height } = this.projection;
    this.center.x = wrap01(this.center.x / width) * width;
    if (viewH >= height) {
      this.center.y = height / 2;
    } else {
      this.center.y = clamp(this.center.y, viewH / 2, height - viewH / 2);
    }
    this._viewW = viewW;
    this._viewH = viewH;
  }

  /** 经纬度 → 贴图 uv（u 自动环绕，v 为贴图行方向：0 = 北）。 */
  latLngToUv(lat, lng) {
    const [minLng, minLat, maxLng, maxLat] = this.projection.bounds;
    const u = wrap01((Number(lng) - minLng) / (maxLng - minLng));
    const v = clamp((maxLat - Number(lat)) / (maxLat - minLat), 0, 1);
    return { u, v };
  }

  uvToLatLng(u, v) {
    const [minLng, minLat, maxLng, maxLat] = this.projection.bounds;
    const lng = minLng + wrap01(u) * (maxLng - minLng);
    const lat = maxLat - clamp(v, 0, 1) * (maxLat - minLat);
    return { lat, lng };
  }

  /** 贴图 uv → 世界像素（y 向上）。 */
  uvToWorld(u, v) {
    return { x: wrap01(u) * this.projection.width, y: (1 - clamp(v, 0, 1)) * this.projection.height };
  }

  /** 世界像素 → 屏幕（容器 CSS 坐标），x 自动取离当前中心最近的一份副本。 */
  worldToScreen(worldX, worldY) {
    const { width } = this.projection;
    let dx = worldX - this.center.x;
    dx -= Math.round(dx / width) * width;
    const scale = this.scale();
    return {
      x: this.width / 2 + dx * scale,
      y: this.height / 2 - (worldY - this.center.y) * scale,
    };
  }

  /** 经纬度 → 屏幕（client 坐标，供外交卡锚定）。 */
  lonLatToScreen(lat, lng) {
    const uv = this.latLngToUv(lat, lng);
    const world = this.uvToWorld(uv.u, uv.v);
    const point = this.worldToScreen(world.x, world.y);
    const rect = this.canvas.getBoundingClientRect();
    return { x: rect.left + point.x, y: rect.top + point.y };
  }

  /** 屏幕（client 坐标）→ 贴图 uv。 */
  screenToUv(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const scale = this.scale();
    const worldX = this.center.x + (x - this.width / 2) / scale;
    const worldY = this.center.y - (y - this.height / 2) / scale;
    return {
      u: wrap01(worldX / this.projection.width),
      v: clamp(1 - worldY / this.projection.height, 0, 1),
    };
  }

  /** 贴图 uv → 屏幕（client 坐标）。 */
  uvToScreen(u, v) {
    const world = this.uvToWorld(u, v);
    const point = this.worldToScreen(world.x, world.y);
    const rect = this.canvas.getBoundingClientRect();
    return { x: rect.left + point.x, y: rect.top + point.y };
  }

  /** 世界像素 → 屏幕（容器 CSS 坐标），不做环绕归一（供多副本绘制）。 */
  worldToScreenRaw(worldX, worldY) {
    const scale = this.scale();
    return {
      x: this.width / 2 + (worldX - this.center.x) * scale,
      y: this.height / 2 - (worldY - this.center.y) * scale,
    };
  }

  /** 贴图 uv → 容器内 CSS 坐标（含左右环绕副本，供标注 / 连线绘制）。 */
  uvToLocalCopies(u, v) {
    const world = this.uvToWorld(u, v);
    const { width } = this.projection;
    const out = [];
    for (const k of [-1, 0, 1]) {
      const point = this.worldToScreenRaw(world.x + k * width, world.y);
      if (point.x < -this.width || point.x > this.width * 2) continue;
      out.push(point);
    }
    if (!out.length) out.push(this.worldToScreenRaw(world.x, world.y));
    return out;
  }

  /* ------------------------------------------------------------ 视图控制 */

  /** 以屏幕点（容器 CSS 坐标）为锚缩放。 */
  zoomBy(delta, point = this._viewportCenter()) {
    const target = clamp(this.zoomTarget + delta, this.minZoom, this.maxZoom);
    if (target === this.zoomTarget) return;
    this.zoomTarget = target;
    const scale = this.scale();
    this.anchor = {
      x: point.x,
      y: point.y,
      worldX: this.center.x + (point.x - this.width / 2) / scale,
      worldY: this.center.y - (point.y - this.height / 2) / scale,
    };
    this.flight = null;
    this._invalidate();
  }

  setZoom(zoom, { animate = false } = {}) {
    const target = clamp(zoom, this.minZoom, this.maxZoom);
    this.zoomTarget = target;
    this.anchor = null;
    if (!animate) {
      this.zoom = target;
      this._clampCenter();
      this._invalidate();
    }
  }

  /** 平滑定位到经纬度。 */
  flyToLonLat(lat, lng, zoom, { duration = 720 } = {}) {
    const uv = this.latLngToUv(lat, lng);
    const world = this.uvToWorld(uv.u, uv.v);
    const { width } = this.projection;
    let dx = world.x - this.center.x;
    dx -= Math.round(dx / width) * width;
    this.flight = {
      fromX: this.center.x,
      fromY: this.center.y,
      fromZoom: this.zoom,
      toX: this.center.x + dx,
      toY: world.y,
      toZoom: Number.isFinite(zoom) ? clamp(zoom, this.minZoom, this.maxZoom) : this.zoom,
      start: performance.now(),
      duration: Math.max(0, duration),
    };
    this.zoomTarget = this.flight.toZoom;
    this.anchor = null;
    this.velocity.x = 0;
    this.velocity.y = 0;
    this._invalidate();
  }

  /** 立即定位（无动画）。 */
  setViewLonLat(lat, lng, zoom) {
    const uv = this.latLngToUv(lat, lng);
    const world = this.uvToWorld(uv.u, uv.v);
    this.center.x = world.x;
    this.center.y = world.y;
    if (Number.isFinite(zoom)) {
      this.zoom = clamp(zoom, this.minZoom, this.maxZoom);
      this.zoomTarget = this.zoom;
    }
    this.flight = null;
    this.anchor = null;
    this._clampCenter();
    this._invalidate();
    this._emitMove();
  }

  getView() {
    const worldX = this.center.x;
    const worldY = this.center.y;
    const uv = { u: wrap01(worldX / this.projection.width), v: clamp(1 - worldY / this.projection.height, 0, 1) };
    const { lat, lng } = this.uvToLatLng(uv.u, uv.v);
    return { lat, lng, zoom: this.zoom };
  }

  /* ------------------------------------------------------------ 资源 */

  setTextures({ provincesId, terrain, borderSdf }) {
    if (provincesId) this.uniforms.uProvincesId.value = provincesId;
    if (terrain) this.uniforms.uTerrain.value = terrain;
    if (borderSdf) this.uniforms.uBorderSdf.value = borderSdf;
    this._invalidate();
  }

  /**
   * 绑定省份 LUT 并同步 uLutWidth / uLutHeight（旧默认值会让高 idx
   * 查到错误列）。未传 width 时以纹理自身宽度为准，回退到 LUT_WIDTH。
   */
  setLut(texture, width = LUT_WIDTH, height = LUT_HEIGHT) {
    this.uniforms.uLut.value = texture;
    const texWidth = Number(texture?.image?.width) || Number(width) || LUT_WIDTH;
    const texHeight = Number(texture?.image?.height) || Number(height) || LUT_HEIGHT;
    if (this.uniforms.uLutWidth) this.uniforms.uLutWidth.value = texWidth;
    if (this.uniforms.uLutHeight) this.uniforms.uLutHeight.value = texHeight;
    this._invalidate();
  }

  setUniform(name, value) {
    const uniform = this.uniforms[name];
    if (!uniform) return;
    if (uniform.value && uniform.value.isVector3 && Array.isArray(value)) {
      uniform.value.set(value[0], value[1], value[2]);
    } else if (uniform.value && uniform.value.isVector2 && Array.isArray(value)) {
      uniform.value.set(value[0], value[1]);
    } else {
      uniform.value = value;
    }
    this._invalidate();
  }

  setAnimate(enabled) {
    if (this.animate === Boolean(enabled)) return;
    this.animate = Boolean(enabled);
    this._invalidate();
  }

  requestRender() {
    this._invalidate();
  }

  /** 置脏并（若空闲）预约一帧：静止时不再常驻 RAF，消除 60fps 空转。 */
  _invalidate() {
    this._dirty = true;
    this._scheduleFrame();
  }

  _scheduleFrame() {
    if (this._disposed || this.failed || this._raf) return;
    this._raf = window.requestAnimationFrame(this._frame);
  }

  /* ---------------------------------------------------- 动态分辨率 */
  /* 仅在数值变化时调用 setPixelRatio（Three 内部据此重设尺寸），
     一次交互集群至多降一次、停稳后至多恢复一次，不产生逐帧尺寸抖动。 */

  _lowPixelRatio() {
    return Math.max(INTERACTION_DPR_FACTOR, this._fullPixelRatio * INTERACTION_DPR_FACTOR);
  }

  _applyPixelRatio(value) {
    if (!this.renderer || this._disposed) return;
    const target = Math.max(0.5, Number(value) || this._fullPixelRatio || 1);
    if (Math.abs(target - this._appliedPixelRatio) < 0.001) return;
    this._appliedPixelRatio = target;
    this.renderer.setPixelRatio(target);
    this._invalidate();
  }

  /** 标记一次拖拽 / 缩放活动：立即降 DPR，并把恢复时刻推迟到停稳之后。 */
  _noteInteraction(now = performance.now()) {
    this._interactionUntil = now + INTERACTION_IDLE_MS;
    this._applyPixelRatio(this._lowPixelRatio());
  }

  invalidateSize() {
    const width = Math.max(1, this.container.clientWidth || window.innerWidth || 1280);
    const height = Math.max(1, this.container.clientHeight || window.innerHeight || 720);
    this.width = width;
    this.height = height;
    this._fullPixelRatio = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    this.pixelRatio = this._fullPixelRatio;
    this._interactionUntil = 0;
    this._appliedPixelRatio = this._fullPixelRatio;
    if (this.renderer) {
      this.renderer.setPixelRatio(this._fullPixelRatio);
      this.renderer.setSize(width, height, false);
    }
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;
    this._recomputeMinZoom();
    this._clampCenter();
    this._invalidate();
    this.emit('resize', { width, height, pixelRatio: this.pixelRatio });
  }

  _frame(now) {
    this._raf = 0;
    if (this._disposed) return;
    const dt = Math.min(64, now - (this._lastFrame || now));
    this._lastFrame = now;

    /* 停稳超过空闲窗后恢复满 DPR（仅变化时真正调用 setPixelRatio）。 */
    if (this._interactionUntil && now >= this._interactionUntil) {
      this._interactionUntil = 0;
      this._applyPixelRatio(this._fullPixelRatio);
    }

    let moved = false;

    if (this.flight) {
      const t = this.flight.duration <= 0 ? 1 : clamp((now - this.flight.start) / this.flight.duration, 0, 1);
      const k = easeInOutCubic(t);
      this.center.x = this.flight.fromX + (this.flight.toX - this.flight.fromX) * k;
      this.center.y = this.flight.fromY + (this.flight.toY - this.flight.fromY) * k;
      this.zoom = this.flight.fromZoom + (this.flight.toZoom - this.flight.fromZoom) * k;
      if (t >= 1) {
        this.flight = null;
        this.zoomTarget = this.zoom;
      }
      moved = true;
    } else if (Math.abs(this.zoomTarget - this.zoom) > 0.0005) {
      const next = this.zoom + (this.zoomTarget - this.zoom) * ZOOM_EASE;
      this.zoom = Math.abs(this.zoomTarget - next) < 0.0005 ? this.zoomTarget : next;
      if (this.anchor) {
        const scale = this.scale();
        this.center.x = this.anchor.worldX - (this.anchor.x - this.width / 2) / scale;
        this.center.y = this.anchor.worldY + (this.anchor.y - this.height / 2) / scale;
      }
      moved = true;
    }

    if (!this.dragging && (Math.abs(this.velocity.x) > 0.01 || Math.abs(this.velocity.y) > 0.01)) {
      this.center.x += this.velocity.x;
      this.center.y += this.velocity.y;
      this.velocity.x *= FRICTION;
      this.velocity.y *= FRICTION;
      if (Math.abs(this.velocity.x) < 0.01) this.velocity.x = 0;
      if (Math.abs(this.velocity.y) < 0.01) this.velocity.y = 0;
      moved = true;
    }

    if (moved) {
      this._clampCenter();
      this._dirty = true;
      /* flight / 缩放缓动 / 惯性滑动期间同样保持低 DPR，停稳后由上方计时恢复。 */
      this._noteInteraction(now);
    }

    if (this.animate) {
      this.time += dt / 1000;
      this.uniforms.uTime.value = this.time;
      this._dirty = true;
    }

    if (this._dirty && !this._contextLost) {
      this._dirty = false;
      this._render();
    }

    if (moved) this._emitMove();

    /* 仅在仍有动画（flight / 缩放缓动 / 惯性 / 脉动）/ 待绘脏标记时续帧，
       否则自然停摆；任何 requestRender()/交互都会通过 _scheduleFrame 重启。 */
    const zooming = Math.abs(this.zoomTarget - this.zoom) > 0.0005;
    const gliding = !this.dragging
      && (Math.abs(this.velocity.x) > 0.01 || Math.abs(this.velocity.y) > 0.01);
    if (this._dirty || this.flight || this.animate || zooming || gliding || this._interactionUntil) {
      this._scheduleFrame();
    }
  }

  _render() {
    if (!this.renderer) return;
    const viewW = this.width / this.scale();
    const viewH = this.height / this.scale();
    this.camera.left = this.center.x - viewW / 2;
    this.camera.right = this.center.x + viewW / 2;
    this.camera.top = this.center.y + viewH / 2;
    this.camera.bottom = this.center.y - viewH / 2;
    this.camera.updateProjectionMatrix();

    this.mesh.scale.set(viewW, viewH, 1);
    this.mesh.position.set(this.center.x, this.center.y, 0);

    this.uniforms.uPxPerTexel.value = this.scale();
    this.uniforms.uZoom.value = this.zoom;

    try {
      this.renderer.render(this.scene, this.camera);
    } catch (error) {
      console.error('[webgl-map] render failed', error);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._interactionUntil = 0;
    window.cancelAnimationFrame(this._raf);
    this._raf = 0;
    document.removeEventListener('visibilitychange', this._onVisibilityChange);
    this.canvas.removeEventListener('pointerdown', this._onPointerDown);
    this.canvas.removeEventListener('pointermove', this._onPointerMove);
    this.canvas.removeEventListener('pointerup', this._onPointerUp);
    this.canvas.removeEventListener('pointercancel', this._onPointerUp);
    this.canvas.removeEventListener('dblclick', this._onDblClick);
    this.canvas.removeEventListener('contextmenu', this._onContextMenu);
    this.canvas.removeEventListener('wheel', this._onWheel);
    this.canvas.removeEventListener('pointerleave', this._onLeave);
    this.canvas.removeEventListener('webglcontextlost', this._onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored);
    this.material?.dispose?.();
    this.mesh?.geometry?.dispose?.();
    this.renderer?.dispose?.();
    this.fallbackNotice?.remove?.();
    this.listeners.clear();
    this.stage?.remove?.();
  }
}

export default MapRenderer;
