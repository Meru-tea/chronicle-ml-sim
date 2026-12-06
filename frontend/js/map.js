/**
 * map.js — 纯离线 Leaflet 矢量地图引擎（P 社风政治地图 + 连续世界循环）。
 *
 * 相对重写前的改动：
 *  - 经度副本从 5 份降为 3 份（minZoom 已保证一屏至少一个完整世界宽度）；
 *  - 只为活跃政体（主角国 + 邻国）绘制中文国名标注，背景政体不标字；
 *  - 悬停卡瘦身：国旗 + 国名 + 当前图层下的一个关键数 + 一行操作提示；
 *  - 所有 SVG 路径设置 aria-hidden，键盘等价入口由情报页签的邻国名单提供；
 *  - setStates 只对样式实际变化的要素调用 setStyle，避免整图重绘。
 */

import { renderFlagSvg } from './flags.js';

const MODES = ['political', 'crisis', 'diplomacy', 'development', 'anomaly'];
// 三份水平无缝副本：minZoom 保证一屏覆盖完整世界宽度，拖过日界线后由 _wrapCenter 回卷。
const COPY_OFFSETS = [-360, 0, 360];

/** 20 个核心活跃政体的历史经典配色。 */
const ACTIVE_FILLS = {
  ATH: '#2e6fa3',
  SPA: '#a63232',
  PER: '#7d4b8a',
  COR: '#bf7e38',
  THE: '#5e7a45',
  VEN: '#8f1f2e',
  OTT: '#2f7d57',
  GEN: '#c48a3a',
  HRE: '#bfa048',
  PAP: '#c7b98b',
  DEU: '#3a3a3a',
  GBR: '#b33b3b',
  FRA: '#355f96',
  RUS: '#3a7a52',
  AUT: '#c9a24b',
  KOR: '#d9d3c4',
  USA: '#34517a',
  JPN: '#b83b4d',
  CHN: '#bd3c30',
  IMF: '#29999c',
};

/** 18 色低饱和复古地图色板：泥土、橄榄、灰紫、沙褐、浅蓝灰、暗赭。 */
const BACKGROUND_PALETTE = [
  '#6d7a6a', '#8a6f52', '#5f6f7a', '#7a6553', '#6b7d6f', '#86765a',
  '#586b78', '#7c6858', '#6f7a5c', '#8a7358', '#5f6b6d', '#7b6a4f',
  '#6a5f73', '#7d7460', '#5c6f63', '#836a62', '#67707d', '#7f7359',
];

const FALLBACK_THEME = {
  accent: '#c08548',
  accentStrong: '#dda76a',
  danger: '#c24a3f',
  warning: '#c9a04a',
  ok: '#6a9a72',
  ink: '#e8e2d2',
  inkDim: '#a7aa9e',
  landBg: '#47554b',
  landBorder: '#8d9a8a',
  mapBorder: '#1e2420',
  sea: '#0b1a17',
  secondary: '#8d9aa3',
  alliance: '#4f82c8',
  clusters: ['#c08548', '#8d9aa3', '#6a9a72', '#c9a04a', '#b07a5c', '#7f8fa8'],
  riskLow: '#4f7d5c',
  riskMid: '#c9a04a',
  riskHigh: '#c24a3f',
};

function cssVar(name, fallback) {
  const value = getComputedStyle(document.body).getPropertyValue(name).trim();
  return value || fallback;
}

function hexToRgb(color) {
  const text = String(color || '').trim();
  if (text.startsWith('#')) {
    const hex = text.slice(1);
    const full = hex.length === 3 ? hex.split('').map((c) => c + c).join('') : hex;
    const n = Number.parseInt(full, 16);
    if (Number.isFinite(n)) return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const match = text.match(/rgba?\(([^)]+)\)/);
  if (match) {
    const parts = match[1].split(',').map((part) => Number.parseFloat(part));
    if (parts.length >= 3 && parts.slice(0, 3).every(Number.isFinite)) return parts.slice(0, 3);
  }
  return [128, 128, 128];
}

function blend(colorA, colorB, t) {
  const a = hexToRgb(colorA);
  const b = hexToRgb(colorB);
  const mix = a.map((value, index) => Math.round(value + (b[index] - value) * t));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}

function gradient3(t, low, mid, high) {
  const clamped = clamp01(t);
  return clamped < 0.5
    ? blend(low, mid, clamped * 2)
    : blend(mid, high, (clamped - 0.5) * 2);
}

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

function pct(value) {
  return `${Math.round(clamp01(value) * 100)}%`;
}

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

/** FNV-1a：稳定字符串哈希，保证背景国家每次载入同色。 */
function hashString(value) {
  let hash = 2166136261;
  const text = String(value || '');
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function shortestDelta(from, to) {
  return ((to - from + 540) % 360) - 180;
}

function wrapLng(lng) {
  return ((lng + 180) % 360 + 360) % 360 - 180;
}

export class EraMap {
  constructor(containerId, { onSelectCountry } = {}) {
    this.containerId = containerId;
    this.onSelectCountry = typeof onSelectCountry === 'function' ? onSelectCountry : () => {};
    this.mode = 'political';
    this.states = {};
    this.territoryOverrides = {};
    this.activeWars = [];
    this.playerCode = null;
    this.neighbors = [];
    this.records = [];
    this.codeIndex = new Map();
    this.geoLayer = null;
    this.geoData = null;
    this.playerName = '';
    this.theme = { ...FALLBACK_THEME };
    this.labelGroup = null;

    const minZoom = this._minimumZoom();
    this.map = L.map(containerId, {
      zoomControl: false,
      attributionControl: false,
      minZoom,
      maxZoom: 8,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      // 禁用 Leaflet 内建回卷（与自建 _wrapCenter 冲突），改由三份副本 + 高缓冲 SVG 渲染器。
      // 不设 maxBounds：其纬度跨度在最小缩放时小于视口高度，panInsideBounds 会无限重排。
      worldCopyJump: false,
      preferCanvas: false,
    });
    this.renderer = L.svg({ padding: 1.0 });
    this.map.setView([30, 18], 3);

    this.hoverTip = document.createElement('div');
    this.hoverTip.className = 'map-hover-tip';
    this.hoverTip.hidden = true;
    this.hoverTip.setAttribute('aria-hidden', 'true');
    this.map.getContainer().appendChild(this.hoverTip);
    this._hoverCode = null;
    this.map.getContainer().addEventListener('mouseleave', () => this._hideHoverTip());
    this.map.on('mousemove', (event) => this._placeHoverTip(event.originalEvent));

    this.map.createPane('chronicle-lines');
    const linePane = this.map.getPane('chronicle-lines');
    linePane.style.zIndex = '450';
    linePane.style.pointerEvents = 'none';

    this.map.createPane('chronicle-labels');
    const labelPane = this.map.getPane('chronicle-labels');
    labelPane.style.zIndex = '460';
    labelPane.style.pointerEvents = 'none';

    this.lineGroup = L.layerGroup();
    this.warLineGroup = L.layerGroup().addTo(this.map);
    this.labelGroup = L.layerGroup().addTo(this.map);

    this.map.on('moveend', () => {
      this._wrapCenter();
      this._refreshRenderer();
    });
    this.map.on('dragstart zoomstart', () => this._hideHoverTip());

    this.refreshTheme();
    window.__eraMap = this;
  }

  _containerWidth() {
    const el = document.getElementById(this.containerId);
    return el?.clientWidth || window.innerWidth || 1280;
  }

  _minimumZoom() {
    // 世界 256px @ zoom 0；保证一屏至少覆盖一个完整世界宽度，避免露白。
    return Math.max(2.2, Math.log2(Math.max(1, this._containerWidth()) / 256));
  }

  _syncMinZoom() {
    const minZoom = this._minimumZoom();
    this.map.setMinZoom(minZoom);
    if (this.map.getZoom() < minZoom) {
      this.map.setZoom(minZoom, { animate: false });
    }
  }

  _wrapCenter() {
    const center = this.map.getCenter();
    if (center.lng >= -180 && center.lng <= 180) return;
    this.map.setView([center.lat, wrapLng(center.lng)], this.map.getZoom(), { animate: false });
  }

  /** 回卷 / 尺寸变化后强制刷新 SVG 渲染器视口，避免视口外图层被裁掉。 */
  _refreshRenderer() {
    const renderer = this.geoLayer ? this.map.getRenderer(this.geoLayer) : null;
    try {
      renderer?._update?.();
    } catch { /* 渲染器尚未就绪时忽略 */ }
  }

  refreshTheme() {
    this.theme = {
      accent: cssVar('--accent', FALLBACK_THEME.accent),
      accentStrong: cssVar('--accent-strong', FALLBACK_THEME.accentStrong),
      danger: cssVar('--danger', FALLBACK_THEME.danger),
      warning: cssVar('--warning', FALLBACK_THEME.warning),
      ok: cssVar('--ok', FALLBACK_THEME.ok),
      ink: cssVar('--ink', FALLBACK_THEME.ink),
      inkDim: cssVar('--ink-dim', FALLBACK_THEME.inkDim),
      landBg: cssVar('--land-bg', FALLBACK_THEME.landBg),
      landBorder: cssVar('--land-border', FALLBACK_THEME.landBorder),
      mapBorder: cssVar('--map-border', FALLBACK_THEME.mapBorder),
      sea: cssVar('--map-sea', FALLBACK_THEME.sea),
      secondary: cssVar('--secondary', FALLBACK_THEME.secondary),
      alliance: cssVar('--line-alliance', FALLBACK_THEME.alliance),
      clusters: [1, 2, 3, 4, 5, 6].map((i) => cssVar(`--c${i}`, FALLBACK_THEME.clusters[i - 1])),
      riskLow: cssVar('--risk-low', FALLBACK_THEME.riskLow),
      riskMid: cssVar('--risk-mid', FALLBACK_THEME.riskMid),
      riskHigh: cssVar('--risk-high', FALLBACK_THEME.riskHigh),
    };
  }

  /** 仅切换时代时调用：拉取新的离线 GeoJSON 并重建一次图层（含三份经度副本）。 */
  async load(geojsonUrl, { center, zoom } = {}) {
    const response = await fetch(geojsonUrl, { cache: 'no-store', credentials: 'same-origin' });
    if (!response.ok) {
      throw new Error(`GeoJSON 载入失败（HTTP ${response.status}）`);
    }
    const geojson = await response.json();
    if (!geojson || geojson.type !== 'FeatureCollection' || !Array.isArray(geojson.features)) {
      throw new Error('GeoJSON 格式不合法：需要 FeatureCollection。');
    }

    this.refreshTheme();
    if (this.geoLayer) {
      this.map.removeLayer(this.geoLayer);
      this.geoLayer = null;
    }
    this.records = [];
    this.codeIndex.clear();
    this.territoryOverrides = {};
    this.activeWars = [];
    this.warLineGroup?.clearLayers();
    this.geoData = geojson;

    const features = [];
    for (const feature of geojson.features) {
      if (!feature?.geometry) continue;
      for (const offset of COPY_OFFSETS) {
        features.push({
          type: 'Feature',
          geometry: {
            type: feature.geometry.type,
            coordinates: this._shiftCoordinates(feature.geometry.coordinates, offset),
          },
          properties: { ...(feature.properties || {}), __copy_offset: offset },
        });
      }
    }

    this.geoLayer = L.geoJSON({ type: 'FeatureCollection', features }, {
      pane: 'overlayPane',
      renderer: this.renderer,
      smoothFactor: 0.45,
      style: (feature) => this._styleFor(feature),
      onEachFeature: (feature, layer) => this._bindFeature(feature, layer),
    }).addTo(this.map);

    for (const record of this.records) {
      if (!record.centroid) {
        const bounds = record.layer.getBounds();
        if (bounds?.isValid()) record.centroid = [bounds.getCenter().lat, bounds.getCenter().lng];
      }
    }

    this._applyAriaHidden();
    this._syncMinZoom();
    if (Array.isArray(center) && center.length === 2) {
      this.map.setView(center, Number.isFinite(zoom) ? zoom : this.map.getZoom(), { animate: false });
    } else {
      const bounds = this._primaryBounds();
      if (bounds?.isValid()) this.map.fitBounds(bounds, { padding: [28, 28], animate: false });
    }

    this._applyAllStyles();
    this._applyModeLayers();
    this._drawWarLines();
  }

  /** 地图路径不进入无障碍树；等价入口在情报页签的邻国名单。 */
  _applyAriaHidden() {
    const container = this.map.getContainer();
    for (const path of container.querySelectorAll('.leaflet-pane svg path')) {
      path.setAttribute('aria-hidden', 'true');
    }
  }

  _shiftCoordinates(coords, offset) {
    if (!Array.isArray(coords)) return coords;
    if (typeof coords[0] === 'number') return [coords[0] + offset, ...coords.slice(1)];
    return coords.map((item) => this._shiftCoordinates(item, offset));
  }

  _primaryBounds() {
    const layers = [];
    for (const group of this.codeIndex.values()) {
      const primary = group.find((record) => record.offset === 0) || group[0];
      if (primary?.layer) layers.push(primary.layer);
    }
    if (!layers.length) return null;
    return L.featureGroup(layers).getBounds();
  }

  setPlayerName(name) {
    this.playerName = name || '';
  }

  /** 只更新状态：就地 setStyle + 标注 + 连线，不重建 GeoJSON。 */
  setStates(mapStates, playerCode, neighbors, extra = {}) {
    this.states = mapStates && typeof mapStates === 'object' ? mapStates : {};
    if (playerCode) this.playerCode = playerCode;
    if (Array.isArray(neighbors)) {
      this.neighbors = neighbors
        .map((item) => (typeof item === 'string' ? { code: item } : item))
        .filter((item) => item && item.code);
    }
    if (extra && typeof extra === 'object') {
      if (extra.territoryOverrides && typeof extra.territoryOverrides === 'object') {
        this.territoryOverrides = extra.territoryOverrides;
      }
      if (Array.isArray(extra.activeWars)) {
        this.activeWars = extra.activeWars;
      } else {
        this.activeWars = this._inferActiveWars();
      }
    } else {
      this.activeWars = this._inferActiveWars();
    }
    // 只有后端 map_states 中真实存在且在 GeoJSON 标记为 is_actor 的政体才是独立外交对象；
    // 被吞并/占领的背景政体虽会出现在 map_states 中，但不应被误判为独立外交国。
    for (const record of this.records) {
      record.isActor = Boolean(record.props?.is_actor) && Boolean(this.states[record.code]);
    }
    this._applyAllStyles();
    this._drawLines();
    this._drawWarLines();
    this._drawLabels();
  }

  _inferActiveWars() {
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
          warscore: Number(state.warscore) || 0,
        });
      }
    }
    return wars;
  }

  _isDiplomaticActor(code) {
    if (!code) return false;
    const record = this._primaryRecord(code);
    return Boolean(record?.isActor && this.states?.[code]);
  }

  _actorDisplayName(code) {
    if (!code) return '';
    const key = String(code).toUpperCase();
    if (key === String(this.playerCode || '').toUpperCase() && this.playerName) {
      return this.playerName;
    }
    const state = this.states?.[code] || this.states?.[key];
    if (state?.display_name) return state.display_name;
    const neighbor = this.neighbors.find((n) => String(n?.code || '').toUpperCase() === key);
    if (neighbor?.display_name || neighbor?.name) return neighbor.display_name || neighbor.name;
    const record = this._primaryRecord(code) || this._primaryRecord(key);
    return record?.props?.display_name || record?.props?.name || code;
  }

  _activeWarFor(code) {
    const key = String(code || '').toUpperCase();
    if (!key) return null;
    return this.activeWars.find((w) => String(w?.enemy_code || '').toUpperCase() === key) || null;
  }

  _territoryMeta(record) {
    const code = String(record?.code || '');
    const upper = code.toUpperCase();
    const state = this.states?.[code] || this.states?.[upper] || {};
    const override = this.territoryOverrides?.[code] || this.territoryOverrides?.[upper] || null;
    const ownerCode = String(state.owner_code || override?.owner || override?.owner_code || '');
    const ownerName = ownerCode
      ? String(state.owner_name || override?.owner_name || this._actorDisplayName(ownerCode))
      : '';
    const occupiedBy = String(state.occupied_by || override?.occupied_by || '');
    const occupiedByName = occupiedBy
      ? String(state.occupied_by_name || override?.occupied_by_name || this._actorDisplayName(occupiedBy))
      : '';
    const suffix = String(state.display_name_suffix || '');
    const war = this._activeWarFor(code);
    const status = `${state.status || ''}`.toLowerCase();
    const isAtWar = Boolean(war) || /at_war|\bwar\b|交战/.test(status);
    return { ownerCode, ownerName, occupiedBy, occupiedByName, suffix, war, isAtWar };
  }

  _ensureHatchPattern(occupierCode, baseFill) {
    const svg = this.renderer?._container;
    if (!svg) return null;
    const ns = svg.namespaceURI;
    let defs = svg.querySelector('defs.chronicle-patterns');
    if (!defs) {
      defs = document.createElementNS(ns, 'defs');
      defs.setAttribute('class', 'chronicle-patterns');
      svg.insertBefore(defs, svg.firstChild);
    }
    const safeOcc = String(occupierCode || 'WAR').replace(/[^A-Za-z0-9_-]/g, '');
    const safeBase = String(baseFill || 'base').replace(/[^A-Za-z0-9_-]/g, '');
    const patId = `chronicle-hatch-${safeOcc}-${safeBase}`;
    if (!defs.querySelector(`#${patId}`)) {
      const stripeColor = occupierCode === this.playerCode
        ? this.theme.accentStrong
        : (ACTIVE_FILLS[occupierCode] || this.theme.danger);
      const pattern = document.createElementNS(ns, 'pattern');
      pattern.setAttribute('id', patId);
      pattern.setAttribute('width', '10');
      pattern.setAttribute('height', '10');
      pattern.setAttribute('patternUnits', 'userSpaceOnUse');
      pattern.setAttribute('patternTransform', 'rotate(45)');

      const bg = document.createElementNS(ns, 'rect');
      bg.setAttribute('width', '10');
      bg.setAttribute('height', '10');
      bg.setAttribute('fill', baseFill || '#2c1818');
      bg.setAttribute('fill-opacity', '0.78');

      const stripe = document.createElementNS(ns, 'line');
      stripe.setAttribute('x1', '0');
      stripe.setAttribute('y1', '0');
      stripe.setAttribute('x2', '0');
      stripe.setAttribute('y2', '10');
      stripe.setAttribute('stroke', stripeColor);
      stripe.setAttribute('stroke-width', '4.2');
      stripe.setAttribute('stroke-opacity', '0.92');

      const crimsonEdge = document.createElementNS(ns, 'line');
      crimsonEdge.setAttribute('x1', '2.5');
      crimsonEdge.setAttribute('y1', '0');
      crimsonEdge.setAttribute('x2', '2.5');
      crimsonEdge.setAttribute('y2', '10');
      crimsonEdge.setAttribute('stroke', this.theme.danger);
      crimsonEdge.setAttribute('stroke-width', '1.1');
      crimsonEdge.setAttribute('stroke-opacity', '0.85');

      pattern.appendChild(bg);
      pattern.appendChild(stripe);
      pattern.appendChild(crimsonEdge);
      defs.appendChild(pattern);
    }
    return `url(#${patId})`;
  }

  setMode(mode) {
    if (!MODES.includes(mode) || mode === this.mode) return;
    this.mode = mode;
    this._hideHoverTip();
    this._applyModeLayers();
    this._applyAllStyles();
    this._drawWarLines();
    this._drawLabels();
  }

  _applyModeLayers() {
    if (this.mode === 'diplomacy') {
      if (!this.map.hasLayer(this.lineGroup)) this.lineGroup.addTo(this.map);
      this._drawLines();
    } else if (this.map.hasLayer(this.lineGroup)) {
      this.map.removeLayer(this.lineGroup);
    }
  }

  _stateFor(record) {
    return this.states?.[record.code] || {};
  }

  _recordsFor(code) {
    const group = this.codeIndex.get(code);
    if (!group) return [];
    return Array.isArray(group) ? group : [group];
  }

  _primaryRecord(code) {
    if (!code) return null;
    const group = this._recordsFor(code);
    return group.find((record) => record.offset === 0) || group[0] || null;
  }

  _bindFeature(feature, layer) {
    const props = feature.properties || {};
    const code = String(props.code || '');
    const offset = Number(props.__copy_offset) || 0;
    const rawCentroid = Array.isArray(props.centroid) ? props.centroid : null;
    const record = {
      code,
      props,
      feature,
      layer,
      offset,
      isActor: Boolean(props.is_actor),
      centroid: rawCentroid ? [rawCentroid[0], rawCentroid[1] + offset] : null,
      styleKey: '',
    };
    this.records.push(record);
    if (code) {
      const group = this.codeIndex.get(code);
      if (Array.isArray(group)) group.push(record);
      else this.codeIndex.set(code, [record]);
    }

    layer.on('add', () => this._syncBackgroundClass(record));
    layer.on('mouseover', () => this._setHover(code, true, record));
    layer.on('mouseout', () => this._setHover(code, false, record));
    layer.on('click', (event) => {
      this._hideHoverTip();
      if (event?.originalEvent) L.DomEvent.stopPropagation(event.originalEvent);
      // 本国不是外交对象：点击只收起提示，绝不弹外交卡。
      if (code === this.playerCode) return;
      if (record.isActor && this.states?.[code]) {
        this.onSelectCountry(code, record);
        return;
      }
      // 自主背景小国：点击弹出专属小国外交卡（担保独立 / 拉拢 / 军援 / 商约 / 朝贡附庸）
      const st = this._stateFor(record);
      if (st?.is_minor) {
        this.onSelectCountry(code, record);
        return;
      }
      // 被某列强吞并的其他非小国领土：点击转入其宗主国外交卡。
      const meta = this._territoryMeta(record);
      if (meta.ownerCode && meta.ownerCode !== this.playerCode && this._isDiplomaticActor(meta.ownerCode)) {
        this.onSelectCountry(meta.ownerCode, this._primaryRecord(meta.ownerCode) || record);
      }
    });
  }

  _syncBackgroundClass(record) {
    const element = record.layer?.getElement?.();
    if (!element) return;
    const meta = this._territoryMeta(record);
    const st = this._stateFor(record);
    const interactive = Boolean(record.isActor && this.states?.[record.code]);
    const isMinor = Boolean(!interactive && st?.is_minor);
    const annexedByEnemy = !interactive && !isMinor && Boolean(meta.ownerCode) && meta.ownerCode !== this.playerCode && this._isDiplomaticActor(meta.ownerCode);
    element.classList.toggle('is-background', !interactive && !isMinor && !meta.ownerCode && !meta.occupiedBy);
    element.classList.toggle('is-diplo-target', (interactive && record.code !== this.playerCode) || isMinor || annexedByEnemy);
    element.classList.toggle('is-minor', isMinor);
    element.classList.toggle('is-annexed', !interactive && Boolean(meta.ownerCode));
    element.classList.toggle('is-occupied', Boolean(meta.occupiedBy));
    element.classList.toggle('is-at-war', Boolean(meta.isAtWar) || st?.minor_stance === 'defending');
  }

  /**
   * 悬停高亮只改样式，绝不 bringToFront：SVG 节点重排会打断 Chromium 的
   * mouseout / click 事件链，正是悬浮卡残留与点击外交失效的根因。
   */
  _setHover(code, entering, record) {
    const meta = this._territoryMeta(record);
    const st = this._stateFor(record);
    const interactive = Boolean(record?.isActor && this.states?.[code]) || Boolean(st?.is_minor) || Boolean(meta.ownerCode || meta.occupiedBy);
    if (!entering) {
      if (interactive) {
        for (const copy of this._recordsFor(code)) this._applyStyle(copy);
      }
      if (this._hoverCode === code) this._hideHoverTip();
      return;
    }

    if (interactive) {
      for (const copy of this._recordsFor(code)) {
        if (!copy.layer) continue;
        const base = this._style(copy);
        copy.layer.setStyle({
          weight: (base.weight || 1) + 1.2,
          color: this.theme.accentStrong,
          opacity: 1,
          fillOpacity: Math.min(0.96, (base.fillOpacity || 0.6) + 0.1),
        });
        if (base._hatchOccupier) {
          const el = copy.layer.getElement?.();
          const hatchUrl = this._ensureHatchPattern(base._hatchOccupier, base.fillColor);
          if (el && hatchUrl) el.setAttribute('fill', hatchUrl);
        }
        copy.styleKey = '';
      }
    }
    this._showHoverTip(record);
  }

  /** 悬停卡只给当前图层下的一个关键数 + 一行操作提示（含吞并 / 占领 / 交战提示）。 */
  _hoverTipHtml(record) {
    const props = record.props || {};
    const mapState = this._stateFor(record);
    const meta = this._territoryMeta(record);
    const isActor = Boolean(record.isActor && this.states?.[record.code]);
    const isPlayer = record.code === this.playerCode;
    const baseName = mapState.display_name || props.display_name || props.name || record.code;
    let displayTitle = baseName;
    if (!isActor && meta.ownerCode) {
      if (meta.suffix) {
        displayTitle = baseName.includes(meta.suffix) ? baseName : `${baseName}${meta.suffix}`;
      } else if (!baseName.includes('吞并')) {
        displayTitle = `${baseName}（已被${meta.ownerName}吞并）`;
      }
    }
    const flagCode = (!isActor && meta.ownerCode) ? meta.ownerCode : record.code;
    const flag = renderFlagSvg(flagCode, { size: 22, name: displayTitle });
    const rows = [];

    if (isPlayer) {
      rows.push('<span class="tip-tag">操控国</span>');
      rows.push(this._modeRow(mapState, true));
    } else if (isActor) {
      if (meta.isAtWar) {
        const ws = Number(meta.war?.warscore ?? mapState.warscore);
        const wsText = Number.isFinite(ws) ? ` · 战分 ${ws >= 0 ? '+' : ''}${Math.round(ws)}%` : '';
        rows.push(`<span class="tip-war">⚔ 交战中${escapeHtml(wsText)}</span>`);
      }
      if (meta.occupiedBy) {
        rows.push(`<span class="tip-war">⚔ 占领区：由 ${escapeHtml(meta.occupiedByName)} 控制</span>`);
      }
      rows.push(this._modeRow(mapState, false));
      rows.push(`<span class="tip-action">${meta.isAtWar ? '点击指挥战局 / 和谈' : '点击开展外交'}</span>`);
    } else if (mapState.is_minor) {
      const mStance = String(mapState.minor_stance || 'independent');
      const will = Number(mapState.resistance_will);
      const incl = Number(mapState.inclination);
      if (mStance === 'defending') {
        const dp = Number(mapState.defense_progress) || 0;
        rows.push(`<span class="tip-war">⚔ 保卫战：抵御 ${escapeHtml(mapState.aggressor_name || '外敌')}（进度 ${dp >= 0 ? '+' : ''}${Math.round(dp)}%）</span>`);
      } else if (mStance === 'pressured') {
        rows.push(`<span class="tip-war">⚠ 遭受 ${escapeHtml(mapState.aggressor_name || '大国')} 边境施压</span>`);
      } else if (mStance === 'vassal' && meta.ownerName) {
        rows.push(`<span class="tip-tag">势力附庸：${escapeHtml(meta.ownerName)}</span>`);
      } else if (mStance === 'annexed' && meta.ownerName) {
        rows.push(`<span class="tip-tag">已被吞并：${escapeHtml(meta.ownerName)}</span>`);
      } else {
        rows.push(`<span class="tip-tag">${mapState.guaranteed_by_player ? '★ 我国担保独立 · 自主政体' : '自主中小政体'}</span>`);
      }
      if (Number.isFinite(will)) {
        rows.push(`抵抗意志 <b>${Math.round(will)}</b> · 倾向 <b>${Number.isFinite(incl) ? `${incl >= 0 ? '+' : ''}${Math.round(incl)}` : '0'}</b>`);
      }
      if (meta.occupiedBy) {
        rows.push(`<span class="tip-war">⚔ 战时占领：${escapeHtml(meta.occupiedByName)}</span>`);
      }
      rows.push(`<span class="tip-action">${mStance === 'defending' ? '点击紧急军援 / 小国外交' : '点击开展小国外交'}</span>`);
    } else if (meta.ownerCode || meta.occupiedBy) {
      if (meta.ownerCode) {
        rows.push(`<span class="tip-tag">归属：${escapeHtml(meta.ownerName)}</span>`);
      }
      if (meta.occupiedBy) {
        rows.push(`<span class="tip-war">⚔ 战时占领：${escapeHtml(meta.occupiedByName)}</span>`);
      }
      if (meta.ownerCode && meta.ownerCode !== this.playerCode && this._isDiplomaticActor(meta.ownerCode)) {
        rows.push(`<span class="tip-action">点击与${escapeHtml(meta.ownerName)}交涉</span>`);
      }
    } else {
      rows.push('<span class="tip-tag">背景政体</span>');
    }

    return `<div class="tip-head">${flag}<span class="tip-name">${escapeHtml(displayTitle)}</span></div>`
      + rows.filter(Boolean).map((row) => `<div class="tip-row">${row}</div>`).join('');
  }

  /** 当前图层模式下的单个关键读数。 */
  _modeRow(mapState, isPlayer) {
    switch (this.mode) {
      case 'crisis':
        return `${isPlayer ? '最高开战风险' : '开战风险'}：<b>${pct(mapState.war_risk)}</b>`;
      case 'diplomacy':
        return `RBF SVM 胜率：<b>${pct(mapState.svm_win_rate)}</b>`;
      case 'development':
        return `发展流派：<b>${escapeHtml(mapState.cluster_label || '—')}</b>`;
      case 'anomaly':
        return `GMM：<b>${mapState.is_anomaly ? '黑天鹅' : '常态'}</b>`;
      default:
        if (mapState.knn_tag) return `kNN 史鉴：<b>${escapeHtml(mapState.knn_tag)}</b>`;
        if (!isPlayer && mapState.relation !== undefined) {
          return `关系：<b>${Math.round(Number(mapState.relation))}</b>`;
        }
        return '';
    }
  }

  _showHoverTip(record) {
    if (!this.hoverTip || !record) return;
    this._hoverCode = record.code;
    this.hoverTip.innerHTML = this._hoverTipHtml(record);
    this.hoverTip.hidden = false;
    this._placeHoverTip(this._lastPointer);
  }

  _hideHoverTip() {
    this._hoverCode = null;
    if (!this.hoverTip) return;
    this.hoverTip.hidden = true;
    this.hoverTip.innerHTML = '';
  }

  _placeHoverTip(event) {
    if (!this.hoverTip || this.hoverTip.hidden) return;
    const container = this.map.getContainer();
    const rect = container.getBoundingClientRect();
    if (event && Number.isFinite(event.clientX) && Number.isFinite(event.clientY)) {
      this._lastPointer = event;
    }
    const pointer = this._lastPointer;
    if (!pointer) return;
    const x = pointer.clientX - rect.left;
    const y = pointer.clientY - rect.top;
    const tip = this.hoverTip;
    const width = tip.offsetWidth;
    const height = tip.offsetHeight;
    let left = x + 16;
    if (left + width > rect.width - 8) left = x - width - 16;
    left = Math.max(8, Math.min(left, Math.max(8, rect.width - width - 8)));
    let top = y - height - 14;
    if (top < 8) top = y + 18;
    top = Math.max(8, Math.min(top, Math.max(8, rect.height - height - 8)));
    tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  _riskOf(record) {
    return clamp01(this._stateFor(record).war_risk);
  }

  _winRateOf(record) {
    return clamp01(this._stateFor(record).svm_win_rate);
  }

  _clusterColor(record) {
    const state = this._stateFor(record);
    const raw = state.cluster_id ?? record.props.cluster_id ?? 0;
    const id = Number.parseInt(raw, 10);
    const index = Number.isFinite(id) ? Math.abs(id) % this.theme.clusters.length : 0;
    return this.theme.clusters[index];
  }

  _actorFill(code) {
    return ACTIVE_FILLS[code]
      || BACKGROUND_PALETTE[hashString(code) % BACKGROUND_PALETTE.length];
  }

  _backgroundFill(code) {
    return BACKGROUND_PALETTE[hashString(code) % BACKGROUND_PALETTE.length];
  }

  _style(record) {
    const meta = this._territoryMeta(record);
    const neutral = {
      color: this.theme.landBorder,
      weight: 0.7,
      opacity: 0.5,
      fillColor: this.theme.landBg,
      fillOpacity: 0.5,
      dashArray: null,
    };

    if (!record.isActor || !this.states?.[record.code]) {
      let style;
      if (meta.ownerCode) {
        const ownerFill = this._actorFill(meta.ownerCode);
        const ownedByPlayer = meta.ownerCode === this.playerCode;
        style = this.mode === 'political'
          ? {
            color: ownedByPlayer ? this.theme.accentStrong : blend(ownerFill, '#000000', 0.42),
            weight: ownedByPlayer ? 1.8 : 1.35,
            opacity: 0.94,
            fillColor: ownerFill,
            fillOpacity: ownedByPlayer ? 0.80 : 0.74,
            dashArray: null,
          }
          : {
            color: ownedByPlayer ? this.theme.accentStrong : this.theme.landBorder,
            weight: 1.1,
            opacity: 0.75,
            fillColor: blend(ownerFill, this.theme.landBg, 0.35),
            fillOpacity: 0.58,
            dashArray: null,
          };
      } else if (this.mode !== 'political') {
        style = neutral;
      } else {
        style = {
          color: this.theme.mapBorder,
          weight: 1,
          opacity: 0.88,
          fillColor: this._backgroundFill(record.code),
          fillOpacity: 0.72,
          dashArray: null,
        };
      }

      // 自主背景小国的动态态势边框（保卫战脉冲红框 / 施压预警橙框 / 附庸虚线宗主边 / 独立担保金边）
      const bgState = this._stateFor(record);
      if (bgState?.is_minor) {
        const mStance = String(bgState.minor_stance || 'independent');
        if (mStance === 'defending') {
          style = {
            ...style,
            color: this.theme.danger,
            weight: 2.1,
            opacity: 0.96,
            dashArray: '5 3',
            fillOpacity: Math.max(style.fillOpacity || 0.72, 0.78),
          };
        } else if (mStance === 'pressured') {
          style = {
            ...style,
            color: this.theme.warning,
            weight: 1.7,
            opacity: 0.94,
            dashArray: '3 3',
          };
        } else if (mStance === 'vassal' && meta.ownerCode) {
          const ownerFill = this._actorFill(meta.ownerCode);
          style = {
            ...style,
            color: meta.ownerCode === this.playerCode ? this.theme.accentStrong : ownerFill,
            weight: 1.6,
            opacity: 0.92,
            dashArray: '6 3',
            fillColor: blend(this._backgroundFill(record.code), ownerFill, 0.36),
            fillOpacity: 0.78,
          };
        } else if (bgState.guaranteed_by_player) {
          style = {
            ...style,
            color: this.theme.accentStrong,
            weight: 1.5,
            opacity: 0.9,
          };
        }
      }

      if (meta.occupiedBy) {
        return {
          ...style,
          color: this.theme.danger,
          weight: 2.2,
          opacity: 0.98,
          dashArray: '5 4',
          fillOpacity: 0.88,
          _hatchOccupier: meta.occupiedBy,
        };
      }
      return style;
    }

    const state = this._stateFor(record);
    const isPlayer = record.code === this.playerCode;
    const activeFill = this._actorFill(record.code);
    let style;

    switch (this.mode) {
      case 'crisis': {
        const risk = this._riskOf(record);
        style = {
          color: blend(this.theme.riskHigh, '#000000', 0.35),
          weight: isPlayer ? 1.8 : 1,
          opacity: 0.9,
          fillColor: gradient3(risk, this.theme.riskLow, this.theme.riskMid, this.theme.riskHigh),
          fillOpacity: 0.7,
          dashArray: null,
        };
        break;
      }
      case 'diplomacy': {
        const win = this._winRateOf(record);
        style = {
          color: isPlayer ? this.theme.accentStrong : this.theme.mapBorder,
          weight: isPlayer ? 2 : 1,
          opacity: 0.9,
          fillColor: gradient3(win, this.theme.riskHigh, this.theme.riskMid, this.theme.ok),
          fillOpacity: 0.68,
          dashArray: null,
        };
        break;
      }
      case 'development': {
        const fill = this._clusterColor(record);
        style = {
          color: blend(fill, '#000000', 0.35),
          weight: isPlayer ? 1.8 : 1,
          opacity: 0.9,
          fillColor: fill,
          fillOpacity: isPlayer ? 0.78 : 0.62,
          dashArray: null,
        };
        break;
      }
      case 'anomaly': {
        const threshold = Number(state.gmm_threshold);
        const score = Number(state.gmm_score);
        const anomaly = Boolean(state.is_anomaly);
        const nearThreshold = !anomaly
          && Number.isFinite(score)
          && Number.isFinite(threshold)
          && Math.abs(threshold) > 1e-9
          && (score - threshold) < Math.abs(threshold) * 0.12;
        const fill = anomaly
          ? this.theme.riskHigh
          : nearThreshold ? this.theme.riskMid : this.theme.ok;
        style = {
          color: blend(fill, '#000000', 0.35),
          weight: isPlayer ? 1.8 : 1,
          opacity: 0.9,
          fillColor: fill,
          fillOpacity: anomaly ? 0.82 : 0.62,
          dashArray: null,
        };
        break;
      }
      case 'political':
      default: {
        style = {
          color: isPlayer ? this.theme.accentStrong : this.theme.mapBorder,
          weight: isPlayer ? 2.4 : 1.6,
          opacity: isPlayer ? 1 : 0.9,
          fillColor: activeFill,
          fillOpacity: isPlayer ? 0.86 : 0.78,
          dashArray: null,
        };
        break;
      }
    }

    if (meta.occupiedBy) {
      return {
        ...style,
        color: this.theme.danger,
        weight: 2.3,
        opacity: 0.98,
        dashArray: '5 4',
        fillOpacity: 0.88,
        _hatchOccupier: meta.occupiedBy,
      };
    }
    if (meta.isAtWar && !isPlayer) {
      return {
        ...style,
        color: this.theme.danger,
        weight: 2.2,
        opacity: 0.96,
        dashArray: '6 4',
      };
    }
    return style;
  }

  _styleFor(feature) {
    const code = String(feature?.properties?.code || '');
    const record = this._recordsFor(code).find(
      (item) => item.offset === (Number(feature?.properties?.__copy_offset) || 0),
    );
    if (record) return this._style(record);
    return {
      color: this.theme.landBorder,
      weight: 0.7,
      opacity: 0.5,
      fillColor: this.theme.landBg,
      fillOpacity: 0.5,
      dashArray: null,
    };
  }

  _applyAllStyles() {
    for (const record of this.records) this._applyStyle(record);
  }

  /** 只在样式键变化时才 setStyle：模式切换与状态刷新都避免整图重绘。 */
  _applyStyle(record) {
    if (!record?.layer) return;
    const style = this._style(record);
    const hatchUrl = style._hatchOccupier
      ? this._ensureHatchPattern(style._hatchOccupier, style.fillColor)
      : '';
    const key = `${style.color}|${style.weight}|${style.opacity}|${style.fillColor}|${style.fillOpacity}|${style.dashArray || ''}|${hatchUrl || ''}`;
    if (key === record.styleKey) {
      this._syncBackgroundClass(record);
      return;
    }
    record.styleKey = key;
    const { _hatchOccupier, ...leafletStyle } = style;
    record.layer.setStyle(leafletStyle);
    const el = record.layer.getElement?.();
    if (el) {
      if (hatchUrl) el.setAttribute('fill', hatchUrl);
      else if (leafletStyle.fillColor) el.setAttribute('fill', leafletStyle.fillColor);
    }
    this._syncBackgroundClass(record);
  }

  /** 国名标注：只画 5 个活跃政体（主角国 + 邻国）。 */
  _drawLabels() {
    if (!this.labelGroup) return;
    this.labelGroup.clearLayers();
    const codes = new Set();
    if (this.playerCode) codes.add(this.playerCode);
    for (const item of this.neighbors) if (item?.code) codes.add(item.code);

    for (const code of codes) {
      const record = this._primaryRecord(code);
      if (!record?.centroid) continue;
      const state = this._stateFor(record);
      const name = state.display_name || record.props.display_name || record.props.name || code;
      const chip = this._labelChip(state, code);
      const isPlayer = code === this.playerCode;
      const html = `<div class="country-label${isPlayer ? ' is-player' : ''}${this._activeWarFor(code) ? ' is-at-war' : ''}">`
        + `<span class="cl-name">${escapeHtml(name)}</span>`
        + (chip ? `<span class="cl-chip">${escapeHtml(chip)}</span>` : '')
        + '</div>';
      const marker = L.marker(record.centroid, {
        pane: 'chronicle-labels',
        interactive: false,
        icon: L.divIcon({ className: 'country-label-wrap', html, iconSize: [0, 0] }),
      });
      this.labelGroup.addLayer(marker);
    }
  }

  /** 标注下的小徽标：随图层模式给一个关键数。 */
  _labelChip(state, code = '') {
    switch (this.mode) {
      case 'crisis':
        return pct(state.war_risk);
      case 'diplomacy':
        return pct(state.svm_win_rate);
      case 'development':
        return state.cluster_label || '';
      case 'anomaly':
        return state.is_anomaly ? '黑天鹅' : '';
      default: {
        const war = code ? this._activeWarFor(code) : null;
        if (war) {
          const ws = Number(war.warscore);
          return Number.isFinite(ws) ? `⚔ ${ws >= 0 ? '+' : ''}${Math.round(ws)}%` : '⚔ 交战';
        }
        return '';
      }
    }
  }

  /** 战时脉动红线：即使在政治疆域图层下也清晰标出正在进行的战争前线。 */
  _drawWarLines() {
    if (!this.warLineGroup) return;
    this.warLineGroup.clearLayers();
    if (!Array.isArray(this.activeWars) || !this.activeWars.length) return;

    const playerRecord = this._primaryRecord(this.playerCode);
    const playerCentroid = playerRecord?.centroid;
    if (!playerCentroid) return;

    const [lat1, lng1] = playerCentroid;
    for (const war of this.activeWars) {
      const code = String(war?.enemy_code || '');
      if (!code || code === this.playerCode) continue;
      const record = this._primaryRecord(code);
      if (!record?.centroid) continue;

      const [lat2, lng2] = record.centroid;
      const delta = shortestDelta(lng1, lng2);

      for (const offset of COPY_OFFSETS) {
        const start = [lat1, lng1 + offset];
        const end = [lat2, lng1 + offset + delta];
        const points = this._bezierPoints(start, end);
        if (points.length < 2) continue;

        this.warLineGroup.addLayer(L.polyline(points, {
          pane: 'chronicle-lines',
          color: this.theme.danger,
          weight: 5,
          opacity: 0.24,
          interactive: false,
          lineCap: 'round',
          className: 'map-war-glow',
        }));

        this.warLineGroup.addLayer(L.polyline(points, {
          pane: 'chronicle-lines',
          color: this.theme.danger,
          weight: 2.4,
          opacity: 0.96,
          dashArray: '8 6',
          interactive: false,
          lineCap: 'round',
          className: 'map-war-line',
        }));

        this.warLineGroup.addLayer(L.circleMarker(end, {
          pane: 'chronicle-lines',
          radius: 4.5,
          color: '#fff',
          fillColor: this.theme.danger,
          fillOpacity: 0.95,
          weight: 1.4,
          interactive: false,
          className: 'map-war-node',
        }));
      }
    }
  }

  /** 外交贝塞尔连线：同盟蓝实线、贸易绿虚线、交战/威慑红虚线；三份副本同步。 */
  _drawLines() {
    if (!this.lineGroup) return;
    this.lineGroup.clearLayers();
    if (this.mode !== 'diplomacy') return;

    const playerRecord = this._primaryRecord(this.playerCode);
    const playerCentroid = playerRecord?.centroid;
    if (!playerCentroid) return;

    for (const item of this.neighbors) {
      const code = item.code;
      if (code === this.playerCode) continue;
      const record = this._primaryRecord(code);
      if (!record?.centroid) continue;

      const [lat1, lng1] = playerCentroid;
      const [lat2, lng2] = record.centroid;
      const delta = shortestDelta(lng1, lng2);
      const stroke = this._lineStroke(this._stateFor(record));

      for (const offset of COPY_OFFSETS) {
        const start = [lat1, lng1 + offset];
        const end = [lat2, lng1 + offset + delta];
        const points = this._bezierPoints(start, end);
        if (points.length < 2) continue;

        this.lineGroup.addLayer(L.polyline(points, {
          pane: 'chronicle-lines',
          color: stroke.color,
          weight: 2,
          opacity: 0.9,
          dashArray: stroke.dashArray || null,
          interactive: false,
          lineCap: 'round',
        }));

        this.lineGroup.addLayer(L.circleMarker(start, {
          pane: 'chronicle-lines',
          radius: 2.4,
          color: stroke.color,
          fillColor: stroke.color,
          fillOpacity: 1,
          weight: 1,
          interactive: false,
        }));
      }
    }
  }

  _lineStroke(state) {
    const status = `${state.status || ''}`.toLowerCase();
    const diplo = `${state.diplomacy_status || ''}`.toLowerCase();
    // 动作状态优先于关系枚举：商约/同盟即使关系仍显示「敌对 / 中立」，
    // 也必须按已签署的动作着色，不能被关系标签覆盖。
    if (/at_war|\bwar\b|交战|宣战/.test(status)) {
      return { color: this.theme.riskHigh, dashArray: '7 6' };
    }
    if (/allied|alliance/.test(status) || /同盟|结盟/.test(diplo)) {
      return { color: this.theme.alliance, dashArray: null };
    }
    if (/trade|贸易|商约/.test(status)) {
      return { color: this.theme.ok, dashArray: '6 6' };
    }
    if (/deter|威慑/.test(status) || /威慑/.test(diplo)) {
      return { color: this.theme.riskHigh, dashArray: '3 5' };
    }
    if (/truce|互不侵犯|调停/.test(status)) {
      return { color: this.theme.ok, dashArray: '2 6' };
    }
    if (/敌对|hostile/.test(diplo)) {
      return { color: this.theme.riskHigh, dashArray: '7 6' };
    }
    return { color: blend(this.theme.inkDim, this.theme.sea, 0.25), dashArray: '2 6' };
  }

  _bezierPoints(start, end) {
    const [lat1, lng1] = start;
    const [lat2, lng2] = end;
    const dLat = lat2 - lat1;
    const dLng = lng2 - lng1;
    const midLat = (lat1 + lat2) / 2;
    const midLng = (lng1 + lng2) / 2;
    const bend = 0.18;
    const ctrlLat = midLat - dLng * bend;
    const ctrlLng = midLng + dLat * bend;
    const points = [];
    const steps = 40;
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps;
      const mt = 1 - t;
      points.push([
        mt * mt * lat1 + 2 * mt * t * ctrlLat + t * t * lat2,
        mt * mt * lng1 + 2 * mt * t * ctrlLng + t * t * lng2,
      ]);
    }
    return points;
  }

  /** 动态图例数据，由 hud/map-panel.js 渲染。 */
  getLegend() {
    const t = this.theme;
    if (this.mode === 'crisis') {
      return {
        caption: '开战风险',
        gradient: [t.riskLow, t.riskMid, t.riskHigh],
        labels: ['低', '高'],
        items: [],
      };
    }
    if (this.mode === 'diplomacy') {
      return {
        caption: 'RBF SVM 胜率',
        gradient: [t.riskHigh, t.riskMid, t.ok],
        labels: ['0%', '100%'],
        items: [
          { label: '同盟', color: t.alliance, style: 'solid' },
          { label: '贸易', color: t.ok, style: 'dashed' },
          { label: '交战 / 威慑', color: t.riskHigh, style: 'dashed' },
        ],
      };
    }
    if (this.mode === 'development') {
      const items = [];
      const seen = new Set();
      for (const record of this.records) {
        if (!record.isActor || record.offset !== 0) continue;
        const mapState = this._stateFor(record);
        const raw = mapState.cluster_id ?? record.props.cluster_id;
        if (raw === undefined || raw === null) continue;
        const key = String(raw);
        if (seen.has(key)) continue;
        seen.add(key);
        items.push({
          label: mapState.cluster_label || record.props.cluster_label || `流派 ${key}`,
          color: this._clusterColor(record),
        });
      }
      const palette = this.theme.clusters.map((color, index) => ({ label: `发展流派 ${index + 1}`, color }));
      return { caption: 'KMeans 聚类', items: items.length ? items : palette.slice(0, 4) };
    }
    if (this.mode === 'anomaly') {
      return {
        caption: 'GMM 异常分级',
        items: [
          { label: '黑天鹅异常', color: t.riskHigh },
          { label: '临界灰区', color: t.riskMid },
          { label: '稳定', color: t.ok },
        ],
      };
    }
    const items = [
      { label: '主角国', color: this._actorFill(this.playerCode || 'DEU') },
      { label: '外交对象', color: '#8d745a' },
      { label: '背景政体', color: '#737a62' },
    ];
    if (this.activeWars.length > 0 || Object.keys(this.territoryOverrides || {}).length > 0) {
      items.push({ label: '交战前线 / 占领区', color: t.riskHigh, style: 'dashed' });
    }
    return {
      caption: '政治疆域',
      items,
    };
  }

  /** 目标国疆域中心（屏幕坐标），供外交卡锚定。 */
  screenPointFor(code) {
    const record = this._primaryRecord(code);
    if (!record?.centroid) return null;
    const point = this.map.latLngToContainerPoint(record.centroid);
    return { x: point.x, y: point.y };
  }

  invalidateSize() {
    this.map.invalidateSize({ animate: false, pan: false });
    this._syncMinZoom();
    this._refreshRenderer();
  }

  get center() {
    const c = this.map.getCenter();
    return [c.lat, c.lng];
  }
}

export default EraMap;
