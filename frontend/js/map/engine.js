/**
 * engine.js — MapLibre GL JS 离线矢量地图引擎（Milestone 3A）。
 *
 * 与旧 ``EraMap``（Leaflet + SVG）保持完全一致的对外门面：
 * ``load / setStates / setMode / screenPointFor / invalidateSize / getLegend /
 * setPlayerName / destroy / center``，因此 ``window.__eraMap`` 的所有调用方
 * （main.js / game.js / hud/*）无需改动即可切换引擎。
 *
 * 离线约束：
 *  - 地图样式取本地 ``styles/map-style.json``，贴图取本地 ``assets/``，
 *    全部 URL 在运行时用 ``new URL(相对路径, import.meta.url / location.href)``
 *    解析，源码中不出现任何协议字面量；
 *  - 无在线瓦片、无 glyph PBF（标签由 ``MapLabelOverlay`` DOM 层承担）；
 *  - 状态刷新只改 feature-state / paint property，绝不重建 source 或 layer。
 */

import {
  installMapLayers,
  LAYER_IDS,
  SOURCE_IDS,
} from './layers.js';
import {
  applyFeatureStates,
  resetFeatureStateCache,
  MAP_THEME_FALLBACK,
} from './feature-state.js';
import { MapLabelOverlay } from './labels.js';
import { ProvinceDetailPanel } from './province-panel.js';
import { buildLegend } from './legend.js';

/** 前端根目录（js/map/engine.js 往上两级）——运行期解析，无协议字面量。 */
const FRONTEND_ROOT = new URL('../../', import.meta.url).href;
const MAP_STYLE_URL = new URL('styles/map-style.json', FRONTEND_ROOT).href;
const ASSETS_BASE = new URL('assets/', FRONTEND_ROOT).href;
const VENDOR_BASE = new URL('vendor/', FRONTEND_ROOT).href;

/** era_id / 目录 → 时代目录名。 */
const ERA_BY_ID = Object.freeze({
  era1: 'era1',
  era2: 'era2',
  era3: 'era3',
  era4: 'era4',
  era1_ancient: 'era1',
  era2_renaissance: 'era2',
  era3_imperial: 'era3',
  era4_modern: 'era4',
});

/** world_*.geojson → 时代目录名。 */
const ERA_BY_WORLD = Object.freeze({
  world_bc400: 'era1',
  world_1400: 'era2',
  world_1914: 'era3',
  world_1994: 'era4',
});

const MAP_FILES = Object.freeze({
  provinces: 'provinces.geojson',
  countryBorders: 'country-borders.geojson',
  innerBuffers: 'country-inner-buffers.geojson',
  provinceLines: 'province-lines.geojson',
  index: 'provinces.index.json',
});

const SUPPORTED_MODES = Object.freeze([
  'political',
  'crisis',
  'diplomacy',
  'development',
  'anomaly',
  'manpower',
  'terrain',
]);

/* ------------------------------------------------------------------ 工具 */

function asNumber(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function cssVar(name, fallback) {
  try {
    const value = getComputedStyle(document.body).getPropertyValue(name).trim();
    return value || fallback;
  } catch {
    return fallback;
  }
}

/** 读取四时代 CSS 变量，映射为地图主题。 */
function readTheme() {
  const base = MAP_THEME_FALLBACK;
  return {
    accent: cssVar('--accent', base.accent),
    accentStrong: cssVar('--accent-strong', base.accentStrong),
    danger: cssVar('--danger', base.danger),
    warning: cssVar('--warning', base.warning),
    ok: cssVar('--ok', base.ok),
    ink: cssVar('--ink', base.ink),
    inkDim: cssVar('--ink-dim', base.inkDim),
    landBg: cssVar('--land-bg', base.landBg),
    landBorder: cssVar('--land-border', base.landBorder),
    mapBorder: cssVar('--map-border', base.mapBorder),
    sea: cssVar('--map-sea', base.sea),
    secondary: cssVar('--secondary', base.secondary),
    alliance: cssVar('--line-alliance', base.alliance),
    clusters: [1, 2, 3, 4, 5, 6].map((index) => cssVar(`--c${index}`, base.clusters[index - 1])),
    riskLow: cssVar('--risk-low', base.riskLow),
    riskMid: cssVar('--risk-mid', base.riskMid),
    riskHigh: cssVar('--risk-high', base.riskHigh),
    palette: base.palette,
  };
}

/** ``[lat, lng]``（旧 EraMap / backend map_center）→ MapLibre ``[lng, lat]``。 */
export function normalizeCenter(center, fallback = [-8, 28]) {
  if (!Array.isArray(center) || center.length < 2) return fallback;
  const lat = Number(center[0]);
  const lng = Number(center[1]);
  if (!Number.isFinite(lat) || !Number.isFinite(lng)) return fallback;
  return [lng, lat];
}

/** 从 eraId / geojsonUrl 推断时代目录。 */
export function resolveEraKey(geojsonUrl, eraId) {
  const id = String(eraId || '').trim().toLowerCase();
  if (ERA_BY_ID[id]) return ERA_BY_ID[id];
  const file = String(geojsonUrl || '')
    .split('/')
    .pop()
    .replace(/\.geojson$/i, '')
    .toLowerCase();
  if (ERA_BY_WORLD[file]) return ERA_BY_WORLD[file];
  if (file.includes('bc400')) return 'era1';
  if (file.includes('1400')) return 'era2';
  if (file.includes('1914')) return 'era3';
  if (file.includes('1994')) return 'era4';
  return 'era1';
}

/** 地图目录：优先沿用 geojsonUrl 的目录，缺省回落 ``/data/maps/``。 */
function mapDirectory(geojsonUrl) {
  const url = String(geojsonUrl || '');
  const slash = url.lastIndexOf('/');
  if (slash >= 0) return url.slice(0, slash + 1);
  return '/data/maps/';
}

function wrapLongitude(lng) {
  let value = Number(lng);
  if (!Number.isFinite(value)) return 0;
  while (value > 180) value -= 360;
  while (value < -180) value += 360;
  return value;
}

async function fetchJson(url, label) {
  const response = await fetch(url, { cache: 'no-store', credentials: 'same-origin' });
  if (!response.ok) {
    throw new Error(`${label} 载入失败（HTTP ${response.status}）`);
  }
  return response.json();
}

/** 动态注入本地 vendor 脚本 / 样式（页面无需改动 script 标签）。 */
function injectAsset(kind, href) {
  return new Promise((resolve, reject) => {
    const existing = document.querySelector(`[data-ml-asset="${href}"]`);
    if (existing) {
      if (kind === 'css') resolve();
      else if (existing.dataset.loaded === 'true') resolve();
      else existing.addEventListener('load', () => resolve(), { once: true });
      return;
    }
    if (kind === 'css') {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = href;
      link.dataset.mlAsset = href;
      link.addEventListener('load', () => resolve(), { once: true });
      link.addEventListener('error', () => reject(new Error('MapLibre 样式载入失败。')), { once: true });
      document.head.appendChild(link);
      return;
    }
    const script = document.createElement('script');
    script.src = href;
    script.async = true;
    script.dataset.mlAsset = href;
    script.addEventListener('load', () => {
      script.dataset.loaded = 'true';
      resolve();
    }, { once: true });
    script.addEventListener('error', () => reject(new Error('MapLibre 本地库载入失败。')), { once: true });
    document.head.appendChild(script);
  });
}

/** 确保 MapLibre 全局可用（本地 vendor，绝不联网）。 */
export async function ensureMapLibre() {
  if (globalThis.maplibregl) return globalThis.maplibregl;
  await injectAsset('css', new URL('maplibre-gl.css', VENDOR_BASE).href);
  await injectAsset('js', new URL('maplibre-gl.js', VENDOR_BASE).href);
  if (!globalThis.maplibregl) throw new Error('MapLibre GL JS 本地库未载入，地图不可用。');
  return globalThis.maplibregl;
}

/** 在真实实例就绪前缓存 ``window.__eraMap.map.on(...)`` 之类的监听。 */
class DeferredMapEvents {
  constructor() {
    this.queue = [];
  }

  on(type, handler) {
    this.queue.push({ type, handler, once: false });
    return this;
  }

  once(type, handler) {
    this.queue.push({ type, handler, once: true });
    return this;
  }

  off(type, handler) {
    this.queue = this.queue.filter((item) => item.type !== type || (handler && item.handler !== handler));
    return this;
  }

  replay(target) {
    for (const item of this.queue) {
      if (item.once) target.once(item.type, item.handler);
      else target.on(item.type, item.handler);
    }
    this.queue = [];
  }
}

/* --------------------------------------------------- 省份点选（纯几何） */

function ringContains(ring, lng, lat) {
  let inside = false;
  for (let index = 0, prev = ring.length - 1; index < ring.length; prev = index, index += 1) {
    const [xi, yi] = ring[index];
    const [xj, yj] = ring[prev];
    if ((yi > lat) !== (yj > lat) && lng < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function polygonContains(rings, lng, lat) {
  if (!Array.isArray(rings) || !rings.length) return false;
  if (!ringContains(rings[0], lng, lat)) return false;
  for (let index = 1; index < rings.length; index += 1) {
    if (ringContains(rings[index], lng, lat)) return false;
  }
  return true;
}

function geometryContains(geometry, lng, lat) {
  if (!geometry) return false;
  if (geometry.type === 'Polygon') return polygonContains(geometry.coordinates, lng, lat);
  if (geometry.type === 'MultiPolygon') {
    return geometry.coordinates.some((rings) => polygonContains(rings, lng, lat));
  }
  return false;
}

function ringBounds(coordinates, bounds) {
  const stack = [coordinates];
  while (stack.length) {
    const item = stack.pop();
    if (!Array.isArray(item)) continue;
    if (typeof item[0] === 'number') {
      const [lng, lat] = item;
      if (!Number.isFinite(lng) || !Number.isFinite(lat)) continue;
      if (lng < bounds[0]) bounds[0] = lng;
      if (lat < bounds[1]) bounds[1] = lat;
      if (lng > bounds[2]) bounds[2] = lng;
      if (lat > bounds[3]) bounds[3] = lat;
      continue;
    }
    for (const child of item) stack.push(child);
  }
  return bounds;
}

/* --------------------------------------------------------------- 常量几何 */

/** 两点之间带弧度的线（二次贝塞尔，bend 为法向偏移比例）。 */
function arcCoordinates(from, to, bend = 0.18, steps = 28) {
  const [x0, y0] = from;
  const [x1, y1] = to;
  const mx = (x0 + x1) / 2;
  const my = (y0 + y1) / 2;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const cx = mx - dy * bend;
  const cy = my + dx * bend;
  const coordinates = [];
  for (let step = 0; step <= steps; step += 1) {
    const t = step / steps;
    const inv = 1 - t;
    coordinates.push([
      inv * inv * x0 + 2 * inv * t * cx + t * t * x1,
      inv * inv * y0 + 2 * inv * t * cy + t * t * y1,
    ]);
  }
  return coordinates;
}

/** 战线：在两国连线中段画一条垂直短线。 */
function frontCoordinates(from, to) {
  const [x0, y0] = from;
  const [x1, y1] = to;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const length = Math.hypot(dx, dy) || 1;
  const nx = -dy / length;
  const ny = dx / length;
  const half = Math.min(10, Math.max(3, length * 0.18));
  const cx = x0 + dx * 0.55;
  const cy = y0 + dy * 0.55;
  return [
    [cx - nx * half, cy - ny * half],
    [cx + nx * half, cy + ny * half],
  ];
}

function diplomacyStyle(state, theme) {
  const status = String(state?.diplomacy_status || '');
  const raw = String(state?.status || '').toLowerCase();
  if (/同盟|alliance|allied/.test(status) || raw.includes('allied') || raw.includes('alliance')) {
    return { color: theme.alliance, dashed: false };
  }
  if (/贸易|trade/.test(status) || raw.includes('trade')) {
    return { color: theme.ok, dashed: true };
  }
  if (/交战|war/.test(status) || raw.includes('war')) {
    return { color: theme.riskHigh, dashed: true };
  }
  if (/威慑|deterr/.test(status) || raw.includes('deterr')) {
    return { color: theme.warning, dashed: true };
  }
  return { color: theme.secondary, dashed: true };
}

/* ------------------------------------------------------------------ 引擎 */

export class MapLibreEraMap {
  /**
   * @param {string|HTMLElement} containerId 地图容器 id（或元素）
   * @param {object} options ``{ onSelectCountry, onSelectProvince }``
   */
  constructor(containerId, { onSelectCountry, onSelectProvince } = {}) {
    this.containerId = containerId;
    this.container = typeof containerId === 'string'
      ? document.getElementById(containerId)
      : containerId;
    this.onSelectCountry = typeof onSelectCountry === 'function' ? onSelectCountry : () => {};
    this.onSelectProvince = typeof onSelectProvince === 'function' ? onSelectProvince : () => {};

    this.mode = 'political';
    this.states = {};
    this.neighbors = [];
    this.playerCode = '';
    this.playerName = '';
    this.territoryOverrides = {};
    this.activeWars = [];
    this.theme = readTheme();

    this._map = null;
    this._events = new DeferredMapEvents();
    this._ready = false;
    this._loadToken = 0;

    this.eraKey = null;
    this.provinces = null;
    this.index = {};
    this.provinceList = [];
    this.bufferFeatures = [];
    this.hitIndex = [];
    this.countryAnchors = new Map();
    this.selectedProvinceId = null;
    this.hoveredProvinceId = null;

    this.labels = null;
    this.panel = null;
    this.hoverTip = null;

    this._frame = 0;
    this._pointer = { x: 0, y: 0 };

    if (this.container) {
      this.container.classList.add('maplibre-host');
    }
    // 兼容旧门面：main.js / hud 通过 window.__eraMap 取用。
    globalThis.__eraMap = this;
  }

  /** MapLibre 实例（load 前为事件缓冲桩，保证 ``map.map.on`` 不抛错）。 */
  get map() {
    return this._map || this._events;
  }

  /* ------------------------------------------------------------- 载入 */

  /**
   * 载入指定时代的全部离线几何并安装图层。
   *
   * @param {string} geojsonUrl 例如 ``/data/maps/world_bc400.geojson``
   * @param {object} options ``{ center, zoom, eraId }``（center 为旧版 [lat, lng]）
   */
  async load(geojsonUrl, { center, zoom, eraId } = {}) {
    if (!this.container) throw new Error(`地图容器 #${this.containerId} 不存在。`);
    const token = (this._loadToken += 1);
    const lib = await ensureMapLibre();
    if (token !== this._loadToken) return;

    const eraKey = resolveEraKey(geojsonUrl, eraId);
    const directory = mapDirectory(geojsonUrl);

    const [provinces, countryBorders, innerBuffers, provinceLines, index] = await Promise.all([
      fetchJson(`${directory}${eraKey}/${MAP_FILES.provinces}`, '省份面'),
      fetchJson(`${directory}${eraKey}/${MAP_FILES.countryBorders}`, '国界'),
      fetchJson(`${directory}${eraKey}/${MAP_FILES.innerBuffers}`, '国界内缩缓冲'),
      fetchJson(`${directory}${eraKey}/${MAP_FILES.provinceLines}`, '省界线'),
      fetchJson(`${directory}${eraKey}/${MAP_FILES.index}`, '省份索引'),
    ]);
    if (token !== this._loadToken) return;
    if (!provinces || provinces.type !== 'FeatureCollection' || !Array.isArray(provinces.features)) {
      throw new Error('省份 GeoJSON 格式不合法：需要 FeatureCollection。');
    }

    this.eraKey = eraKey;
    this.provinces = provinces;
    this.index = index && typeof index === 'object' ? index : {};
    this.provinceList = [];
    this.bufferFeatures = [];
    this.countryAnchors = new Map();
    this.hitIndex = [];
    this._buildIndexes(provinces, countryBorders);

    this.refreshTheme();
    this._disposeMap();

    const style = await this._loadStyle();
    if (token !== this._loadToken) return;

    const map = new lib.Map({
      container: this.container,
      style,
      center: normalizeCenter(center),
      zoom: Number.isFinite(Number(zoom)) ? Number(zoom) : 2.6,
      minZoom: 1.4,
      maxZoom: 9,
      maxPitch: 0,
      dragRotate: false,
      pitchWithRotate: false,
      doubleClickZoom: false,
      attributionControl: false,
      renderWorldCopies: true,
      fadeDuration: 0,
      antialias: true,
      preserveDrawingBuffer: false,
    });
    this._map = map;
    this._events.replay(map);

    await this._waitForStyle(map);
    if (token !== this._loadToken) return;

    const installed = installMapLayers(map, {
      assetsBase: ASSETS_BASE,
      geojsonBundle: {
        provinces,
        countryBorders,
        countryInnerBuffers: innerBuffers,
        provinceLines,
      },
      theme: this.theme,
    });
    this.bufferFeatures = installed.innerBuffers;
    this._ready = true;

    this._createOverlays();
    this._bindInteractions();
    this._refreshLabels();
    this._applyStates();
    this._updateDiploArcs();
    this._updateWarFronts();

    if (typeof this._pendingMode === 'string' && this._pendingMode !== this.mode) {
      const pending = this._pendingMode;
      this._pendingMode = null;
      this.setMode(pending);
    }
    return this;
  }

  /** 加载本地样式；失败时回落到内联最小样式（仍然零外链）。 */
  async _loadStyle() {
    let style = null;
    try {
      const response = await fetch(MAP_STYLE_URL, { cache: 'no-store', credentials: 'same-origin' });
      if (response.ok) style = await response.json();
    } catch {
      style = null;
    }
    const layers = Array.isArray(style?.layers) ? style.layers.slice() : [];
    if (!layers.some((layer) => layer.id === LAYER_IDS.background)) {
      layers.unshift({
        id: LAYER_IDS.background,
        type: 'background',
        paint: { 'background-color': '#0b1a17' },
      });
    }
    const sprite = style?.sprite ? new URL(style.sprite, FRONTEND_ROOT).href : undefined;
    return {
      version: 8,
      name: style?.name || 'Chronicle Imperator Offline',
      ...(sprite ? { sprite } : {}),
      sources: {},
      layers,
    };
  }

  _waitForStyle(map) {
    return new Promise((resolve, reject) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      const fail = (error) => {
        if (settled) return;
        settled = true;
        reject(error instanceof Error ? error : new Error('地图样式载入失败。'));
      };
      const timer = setTimeout(() => fail(new Error('地图样式载入超时。')), 20000);
      map.once('load', () => {
        clearTimeout(timer);
        done();
      });
      map.once('error', (event) => {
        if (event?.error?.message && /style/i.test(event.error.message)) {
          clearTimeout(timer);
          fail(event.error);
        }
      });
    });
  }

  _buildIndexes(provinces, countryBorders) {
    for (const feature of provinces.features) {
      const props = feature.properties || {};
      const id = String(props.province_id ?? props.id ?? feature.id ?? '');
      if (!id || !feature.geometry) continue;
      const bounds = ringBounds(feature.geometry.coordinates, [Infinity, Infinity, -Infinity, -Infinity]);
      this.hitIndex.push({ id, properties: props, feature, bounds });
      this.provinceList.push({ id, properties: props });
    }

    const borders = Array.isArray(countryBorders?.features) ? countryBorders.features : [];
    for (const feature of borders) {
      const props = feature.properties || {};
      const code = String(props.owner_id || props.code || '');
      const anchor = Array.isArray(props.label_anchor) ? props.label_anchor : null;
      if (!code || !anchor || anchor.length < 2) continue;
      const lng = Number(anchor[0]);
      const lat = Number(anchor[1]);
      if (!Number.isFinite(lng) || !Number.isFinite(lat)) continue;
      if (!this.countryAnchors.has(code)) {
        this.countryAnchors.set(code, {
          lngLat: [lng, lat],
          displayName: String(props.display_name || props.name || code),
          tier: props.tier || 'minor',
        });
      }
    }

    // 兜底：没有 label_anchor 的政体用其省份锚点均值。
    const sums = new Map();
    for (const entry of this.hitIndex) {
      const props = entry.properties;
      const code = String(props.owner_id || '');
      const anchor = Array.isArray(props.label_anchor) ? props.label_anchor : null;
      if (!code || !anchor || anchor.length < 2) continue;
      const acc = sums.get(code) || { lng: 0, lat: 0, count: 0 };
      acc.lng += Number(anchor[0]) || 0;
      acc.lat += Number(anchor[1]) || 0;
      acc.count += 1;
      sums.set(code, acc);
    }
    for (const [code, acc] of sums) {
      if (this.countryAnchors.has(code) || !acc.count) continue;
      this.countryAnchors.set(code, {
        lngLat: [acc.lng / acc.count, acc.lat / acc.count],
        displayName: String(this.index?.[code]?.display_name || code),
        tier: 'minor',
      });
    }
  }

  /* ------------------------------------------------------------- 叠加层 */

  _createOverlays() {
    if (!this._map) return;
    this.labels = new MapLabelOverlay(this._map, { theme: this.theme });

    this.panel = new ProvinceDetailPanel(this._map.getContainer(), {
      onOpenCountry: (code) => this._emitCountry(code),
      onClose: () => {
        if (this.selectedProvinceId) {
          this.selectedProvinceId = null;
          this._applyStates();
        }
      },
    });

    this.hoverTip = document.createElement('div');
    this.hoverTip.className = 'ml-hover-tip map-hover-tip';
    this.hoverTip.hidden = true;
    this.hoverTip.setAttribute('aria-hidden', 'true');
    this._map.getContainer().appendChild(this.hoverTip);
  }

  _bindInteractions() {
    const map = this._map;
    if (!map) return;

    this._onMouseMove = (event) => {
      this._pointer = { x: event.point.x, y: event.point.y };
      const entry = this._provinceAt(event.lngLat);
      this._setHovered(entry);
      this._placeHoverTip(event.point, entry);
    };
    this._onMouseOut = () => {
      this._setHovered(null);
      this._hideHoverTip();
    };
    this._onClick = (event) => {
      const entry = this._provinceAt(event.lngLat);
      if (!entry) {
        this._clearSelection();
        return;
      }
      this._selectProvince(entry, event.point);
    };
    this._onDblClick = (event) => {
      const entry = this._provinceAt(event.lngLat);
      if (!entry) return;
      const code = this._effectiveEntry(entry).properties.owner_id;
      if (code) this._emitCountry(String(code));
    };

    map.on('mousemove', this._onMouseMove);
    map.on('mouseout', this._onMouseOut);
    map.on('click', this._onClick);
    map.on('dblclick', this._onDblClick);
    map.on('dragstart', () => this._hideHoverTip());
    map.on('movestart', () => this._hideHoverTip());
    map.on('resize', () => this.labels?.schedule());
  }

  _provinceAt(lngLat) {
    if (!lngLat) return null;
    const lng = wrapLongitude(lngLat.lng);
    const lat = Number(lngLat.lat);
    if (!Number.isFinite(lat)) return null;
    for (const entry of this.hitIndex) {
      const [minLng, minLat, maxLng, maxLat] = entry.bounds;
      if (lng < minLng || lng > maxLng || lat < minLat || lat > maxLat) continue;
      if (geometryContains(entry.feature.geometry, lng, lat)) return entry;
    }
    return null;
  }

  _effectiveEntry(entry) {
    if (!entry) return { properties: {}, id: null };
    const props = entry.properties || {};
    const ownerId = String(props.owner_id || '');
    const ownerState = this.states?.[ownerId] || {};
    const override = this.territoryOverrides?.[ownerId] || null;
    const owner = String(ownerState.owner_code || ownerId);
    let controller = String(props.controller_id || ownerId);
    if (ownerState.occupied_by) controller = String(ownerState.occupied_by);
    if (override?.owner) controller = String(override.owner);
    return {
      id: entry.id,
      properties: { ...props, owner_id: owner, controller_id: controller },
    };
  }

  /* --------------------------------------------------------- 状态与模式 */

  /** 只刷新 feature-state / 连线数据，不重建任何 source 或 layer。 */
  _applyStates() {
    if (!this._map || !this._ready) return;
    const provinces = this.hitIndex.map((entry) => this._effectiveEntry(entry));
    this.provinceList = provinces.map((item) => ({ id: item.id, properties: item.properties }));

    applyFeatureStates(
      this._map,
      this.provinceList,
      this.states,
      this.mode,
      this.selectedProvinceId,
      {
        theme: this.theme,
        hoveredProvinceId: this.hoveredProvinceId,
        innerBuffers: this._effectiveBuffers(),
      },
    );
  }

  _effectiveBuffers() {
    const overrides = this.territoryOverrides || {};
    return this.bufferFeatures.map((feature) => {
      const props = feature.properties || {};
      const ownerId = String(props.owner_id || '');
      const override = overrides[ownerId] || null;
      if (!override?.owner) return feature;
      return { ...feature, properties: { ...props, owner_id: String(override.owner) } };
    });
  }

  /**
   * 更新全部政体状态、外交连线与战线。
   *
   * @param {object} mapStates ``map_states``
   * @param {string} playerCode 主角国代码
   * @param {Array} neighbors 邻国数组
   * @param {object} extra ``{ territoryOverrides, activeWars }``
   */
  setStates(mapStates, playerCode, neighbors, extra = {}) {
    this.states = mapStates && typeof mapStates === 'object' ? mapStates : {};
    if (playerCode) this.playerCode = String(playerCode);
    if (Array.isArray(neighbors)) {
      this.neighbors = neighbors
        .map((item) => (typeof item === 'string' ? { code: item } : item))
        .filter((item) => item && item.code);
    }
    if (extra && typeof extra === 'object') {
      if (extra.territoryOverrides && typeof extra.territoryOverrides === 'object') {
        this.territoryOverrides = extra.territoryOverrides;
      }
      if (Array.isArray(extra.activeWars)) this.activeWars = extra.activeWars;
      else this.activeWars = this._inferWars();
    } else {
      this.activeWars = this._inferWars();
    }

    if (!this._map || !this._ready) return;
    this._applyStates();
    this._updateDiploArcs();
    this._updateWarFronts();
    this._refreshLabels();
    if (this.panel?.isOpen) {
      // 面板打开时随状态刷新归属 / 占领显示，避免旧快照误导。
      const current = this.hitIndex.find((entry) => entry.id === this.selectedProvinceId);
      if (current) this.panel.open(this._provincePayload(current), { occupied: undefined });
    }
  }

  _inferWars() {
    const wars = [];
    const seen = new Set();
    for (const item of this.neighbors) {
      const code = String(item?.code || '');
      if (!code || seen.has(code)) continue;
      const state = this.states?.[code] || {};
      const status = `${item.status || state.status || ''}`.toLowerCase();
      if (/at_war|\bwar\b|交战/.test(status)) {
        seen.add(code);
        wars.push({
          enemy_code: code,
          enemy_name: item.display_name || item.name || state.display_name || code,
          warscore: asNumber(state.warscore, 0),
        });
      }
    }
    return wars;
  }

  /** 模式切换：只调用 applyFeatureStates（不 setData / 不重建图层）。 */
  setMode(mode) {
    if (!SUPPORTED_MODES.includes(mode)) return;
    if (!this._ready) {
      this._pendingMode = mode;
      return;
    }
    if (mode === this.mode) return;
    this.mode = mode;
    this._hideHoverTip();
    applyFeatureStates(
      this._map,
      this.provinceList,
      this.states,
      this.mode,
      this.selectedProvinceId,
      {
        theme: this.theme,
        hoveredProvinceId: this.hoveredProvinceId,
        innerBuffers: this._effectiveBuffers(),
      },
    );
  }

  /* ------------------------------------------------------------- 连线 */

  _anchorFor(code) {
    const key = String(code || '');
    const anchor = this.countryAnchors.get(key);
    return anchor ? anchor.lngLat : null;
  }

  _updateDiploArcs() {
    const source = this._map?.getSource?.(SOURCE_IDS.diploArcs);
    if (!source) return;
    const player = this._anchorFor(this.playerCode);
    const features = [];
    if (player) {
      for (const neighbor of this.neighbors) {
        const code = String(neighbor?.code || '');
        const target = this._anchorFor(code);
        if (!target) continue;
        const state = this.states?.[code] || {};
        const style = diplomacyStyle({ ...state, status: neighbor.status || state.status }, this.theme);
        features.push({
          type: 'Feature',
          properties: {
            code,
            color: style.color,
            dashed: style.dashed,
            relation: asNumber(state.relation, 0),
          },
          geometry: { type: 'LineString', coordinates: arcCoordinates(player, target) },
        });
      }
    }
    source.setData({ type: 'FeatureCollection', features });
  }

  _updateWarFronts() {
    const source = this._map?.getSource?.(SOURCE_IDS.warFront);
    if (!source) return;
    const player = this._anchorFor(this.playerCode);
    const features = [];
    if (player) {
      for (const war of this.activeWars) {
        const target = this._anchorFor(war?.enemy_code);
        if (!target) continue;
        features.push({
          type: 'Feature',
          properties: {
            code: String(war.enemy_code || ''),
            warscore: asNumber(war.warscore, 0),
            color: this.theme.danger,
          },
          geometry: { type: 'LineString', coordinates: frontCoordinates(player, target) },
        });
      }
    }
    source.setData({ type: 'FeatureCollection', features });
  }

  /* ------------------------------------------------------------- 标签 */

  _refreshLabels() {
    if (!this.labels) return;
    const neighborCodes = new Set(this.neighbors.map((item) => String(item.code)));
    const countries = [];
    for (const [code, anchor] of this.countryAnchors) {
      const state = this.states?.[code] || {};
      const isPlayer = code === this.playerCode;
      const isNeighbor = neighborCodes.has(code);
      const isActor = Boolean(state.is_actor ?? this.states?.[code]);
      const priority = isPlayer ? 100 : isNeighbor ? 80 : isActor ? 55 : 20;
      const minZoom = isPlayer ? 0 : isNeighbor ? 2 : isActor ? 3.2 : 4.4;
      const risk = asNumber(state.war_risk, NaN);
      countries.push({
        key: code,
        code,
        text: String(state.display_name || anchor.displayName || code),
        sub: Number.isFinite(risk) && (isPlayer || isNeighbor || isActor)
          ? `风险 ${Math.round(risk * 100)}%`
          : '',
        lngLat: anchor.lngLat,
        isPlayer,
        priority,
        minZoom,
      });
    }
    this.labels.setCountries(countries);

    const provinces = [];
    for (const entry of this.hitIndex) {
      const effective = this._effectiveEntry(entry);
      const props = effective.properties;
      const anchor = Array.isArray(props.label_anchor) ? props.label_anchor : null;
      if (!anchor || anchor.length < 2) continue;
      const occupied = String(props.controller_id) !== String(props.owner_id);
      const isPlayerOwned = String(props.owner_id) === this.playerCode;
      const selected = effective.id === this.selectedProvinceId;
      provinces.push({
        key: effective.id,
        id: effective.id,
        text: String(props.display_name || props.name || effective.id),
        lngLat: [Number(anchor[0]), Number(anchor[1])],
        priority: selected ? 120 : isPlayerOwned ? 70 : occupied ? 60 : 20,
        minZoom: 5,
        occupied,
      });
    }
    this.labels.setProvinces(provinces);
    this.labels.schedule();
  }

  /* ------------------------------------------------------------- 交互 */

  _setHovered(entry) {
    const id = entry ? entry.id : null;
    if (id === this.hoveredProvinceId) return;
    this.hoveredProvinceId = id;
    if (this.container) this.container.style.cursor = id ? 'pointer' : '';
    this._applyStates();
  }

  _selectProvince(entry, point) {
    const payload = this._provincePayload(entry);
    this.selectedProvinceId = payload.province_id;
    this._applyStates();
    this.panel?.open(payload, {
      point,
      ownerName: payload.owner_name,
      controllerName: payload.controller_name,
      occupied: payload.occupied,
    });
    this._refreshLabels();
    try {
      this.onSelectProvince(payload);
    } catch (error) {
      console.warn('onSelectProvince 回调异常', error);
    }
  }

  _clearSelection() {
    this.panel?.close();
    if (this.selectedProvinceId) {
      this.selectedProvinceId = null;
      this._applyStates();
      this._refreshLabels();
    }
  }

  _provincePayload(entry) {
    const effective = this._effectiveEntry(entry);
    const props = effective.properties || {};
    const ownerId = String(props.owner_id || '');
    const controllerId = String(props.controller_id || ownerId);
    return {
      province_id: String(effective.id || props.province_id || ''),
      id: String(effective.id || props.province_id || ''),
      name: String(props.name || ''),
      display_name: String(props.display_name || props.name || effective.id || ''),
      owner_id: ownerId,
      owner_name: this._actorName(ownerId),
      controller_id: controllerId,
      controller_name: this._actorName(controllerId),
      occupied: Boolean(controllerId && ownerId && controllerId !== ownerId),
      core_ids: Array.isArray(props.core_ids) ? props.core_ids.slice() : [],
      manpower: asNumber(props.manpower, 0),
      production: asNumber(props.production, 0),
      development: asNumber(props.development, 0),
      terrain: String(props.terrain || 'plains'),
      fort_level: asNumber(props.fort_level, 0),
      unrest: asNumber(props.unrest, 0),
      label_anchor: Array.isArray(props.label_anchor) ? props.label_anchor.slice(0, 2) : null,
      raw: props,
    };
  }

  _actorName(code) {
    const key = String(code || '');
    if (!key) return '';
    if (key === this.playerCode && this.playerName) return this.playerName;
    const state = this.states?.[key];
    if (state?.display_name) return String(state.display_name);
    const neighbor = this.neighbors.find((item) => String(item.code) === key);
    if (neighbor?.display_name || neighbor?.name) return String(neighbor.display_name || neighbor.name);
    return String(this.countryAnchors.get(key)?.displayName || key);
  }

  _emitCountry(code) {
    const key = String(code || '');
    if (!key) return;
    this.panel?.close();
    try {
      this.onSelectCountry(key);
    } catch (error) {
      console.warn('onSelectCountry 回调异常', error);
    }
  }

  /* ------------------------------------------------------------- 悬停卡 */

  _placeHoverTip(point, entry) {
    if (!this.hoverTip) return;
    if (!entry) {
      this._hideHoverTip();
      return;
    }
    const payload = this._provincePayload(entry);
    const lines = [];
    const head = document.createElement('div');
    head.className = 'tip-head';
    const name = document.createElement('span');
    name.className = 'tip-name';
    name.textContent = payload.display_name;
    head.appendChild(name);
    const terrain = document.createElement('span');
    terrain.className = 'tip-chip';
    terrain.textContent = `${payload.terrain}`;
    head.appendChild(terrain);
    lines.push(head);

    const meta = document.createElement('div');
    meta.className = 'tip-meta';
    meta.textContent = payload.occupied
      ? `${payload.owner_name} · 被 ${payload.controller_name} 占领`
      : `${payload.owner_name || '无主'} · 人力 ${payload.manpower.toFixed(1)}`;
    lines.push(meta);

    this.hoverTip.replaceChildren(...lines);
    this.hoverTip.hidden = false;
    const offset = 14;
    this.hoverTip.style.transform = `translate3d(${Math.round(point.x + offset)}px, ${Math.round(point.y + offset)}px, 0)`;
  }

  _hideHoverTip() {
    if (!this.hoverTip) return;
    this.hoverTip.hidden = true;
  }

  /* ------------------------------------------------------------- 门面 */

  /** 政体锚点屏幕坐标（兼容旧 ``screenPointFor``）。 */
  screenPointFor(code) {
    if (!this._map) return null;
    const anchor = this._anchorFor(code);
    if (!anchor) return null;
    const point = this._map.project(anchor);
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return null;
    return { x: point.x, y: point.y };
  }

  invalidateSize() {
    if (!this._map) return;
    this._map.resize();
    this.labels?.schedule();
  }

  getLegend() {
    return buildLegend(this.mode, {
      theme: this.theme,
      states: this.states,
      playerCode: this.playerCode,
      playerName: this.playerName,
      provinces: this.provinceList,
    });
  }

  setPlayerName(name) {
    this.playerName = name ? String(name) : '';
    if (this._ready) this._refreshLabels();
  }

  refreshTheme() {
    this.theme = readTheme();
  }

  /** 旧 EraMap 的 center 语义：``[lat, lng]``。 */
  get center() {
    if (!this._map) return null;
    const center = this._map.getCenter();
    return [center.lat, center.lng];
  }

  destroy() {
    this._disposeMap();
    this._ready = false;
    this._loadToken += 1;
    if (globalThis.__eraMap === this) delete globalThis.__eraMap;
  }

  _disposeMap() {
    this._hideHoverTip();
    this.labels?.destroy();
    this.labels = null;
    this.panel?.destroy();
    this.panel = null;
    if (this.hoverTip) {
      this.hoverTip.remove();
      this.hoverTip = null;
    }
    const map = this._map;
    this._map = null;
    if (map) {
      resetFeatureStateCache(map);
      try {
        map.remove();
      } catch {
        /* 已销毁的实例忽略 */
      }
    }
    this._events = new DeferredMapEvents();
    if (this.container) this.container.style.cursor = '';
  }
}

export default MapLibreEraMap;
