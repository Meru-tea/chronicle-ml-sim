/**
 * map.js — 纯离线 Leaflet 矢量地图引擎（P 社风政治地图 + 连续世界循环）。
 *
 * 关键约束：
 *  - 不创建任何在线瓦片图层，只渲染后端下发的 GeoJSON。
 *  - 切换着色模式 / 更新回合状态只对现存图层调用 setStyle + setTooltipContent，
 *    绝不销毁重建 GeoJSON 图层（load() 仅在切换时代时调用）。
 *  - 每个政体按经度偏移生成 -360° / 0° / +360° 三份矢量副本，拖拽永不进入空白海洋。
 *  - 外交连线取最短跨经度路径，并在三份副本上同步渲染。
 */

import { renderFlagSvg } from './flags.js';

const MODES = ['political', 'crisis', 'diplomacy', 'development', 'anomaly'];
// 五份水平无缝副本：即使拖到美洲 / 东亚并越过日界线，视口也不会露白。
const COPY_OFFSETS = [-720, -360, 0, 360, 720];

/** 20 个核心活跃政体的历史经典配色。 */
const ACTIVE_FILLS = {
  DEU: '#556b7d',
  GBR: '#b33b3b',
  FRA: '#355f96',
  RUS: '#3a7a52',
  AUT: '#c9a24b',
  ATH: '#2e6fa3',
  SPA: '#a63232',
  PER: '#7d4b8a',
  COR: '#bf7e38',
  THE: '#5e7a45',
  VEN: '#2d7d8a',
  OTT: '#2f7d57',
  GEN: '#c48a3a',
  HRE: '#bfa048',
  PAP: '#c7b98b',
  KOR: '#2e66b8',
  USA: '#34517a',
  JPN: '#b83b4d',
  CHN: '#bd3c30',
  IMF: '#29999c',
};

/** 18 色低饱和复古地图色板：泥土、橄榄、灰紫、沙褐、浅蓝灰、暗赭。 */
const BACKGROUND_PALETTE = [
  '#7a7358', '#6d7a6a', '#8a745a', '#6f6f7d', '#8d8266', '#5f7470',
  '#80705e', '#737a62', '#8b7b6d', '#66757b', '#7d6c57', '#707a6e',
  '#88705f', '#6c6f5a', '#7f7a6b', '#68756d', '#857a67', '#756b5e',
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
  clusters: ['#c08548', '#8d9aa3', '#c24a3f', '#6a9a72', '#9a7fae', '#b5a25f'],
  riskLow: '#4f7d5c',
  riskMid: '#c9a04a',
  riskHigh: '#c24a3f',
};

function cssVar(name, fallback) {
  const value = getComputedStyle(document.body).getPropertyValue(name).trim();
  return value || fallback;
}

function hexToRgb(color) {
  if (typeof color !== 'string') return null;
  const value = color.trim();
  if (value.startsWith('#')) {
    let hex = value.slice(1);
    if (hex.length === 3) hex = hex.split('').map((c) => c + c).join('');
    if (hex.length !== 6) return null;
    const num = Number.parseInt(hex, 16);
    if (Number.isNaN(num)) return null;
    return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
  }
  const match = value.match(/^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  if (!match) return null;
  return { r: Number(match[1]), g: Number(match[2]), b: Number(match[3]) };
}

function blend(colorA, colorB, t) {
  const a = hexToRgb(colorA);
  const b = hexToRgb(colorB);
  if (!a || !b) return colorA;
  const ratio = Math.max(0, Math.min(1, t));
  const r = Math.round(a.r + (b.r - a.r) * ratio);
  const g = Math.round(a.g + (b.g - a.g) * ratio);
  const bl = Math.round(a.b + (b.b - a.b) * ratio);
  return `rgb(${r}, ${g}, ${bl})`;
}

function gradient3(t, low, mid, high) {
  const ratio = Math.max(0, Math.min(1, t));
  return ratio < 0.5
    ? blend(low, mid, ratio * 2)
    : blend(mid, high, (ratio - 0.5) * 2);
}

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n > 1.0001 && n <= 100 ? n / 100 : n));
}

function pct(value) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  const normalized = n <= 1 ? n * 100 : n;
  return `${Math.round(normalized)}%`;
}

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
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
    this.playerCode = null;
    this.neighbors = [];
    this.records = [];
    this.codeIndex = new Map();
    this.geoLayer = null;
    this.geoData = null;
    this.playerName = '';
    this.theme = { ...FALLBACK_THEME };

    const minZoom = this._minimumZoom();
    this.map = L.map(containerId, {
      zoomControl: false,
      attributionControl: false,
      minZoom,
      maxZoom: 8,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      // 禁用 Leaflet 内建回卷（与自建 _wrapCenter 冲突），改由五份副本 +
      // 高缓冲 SVG 渲染器保证任意拖拽下都无竖直切边。
      // 不设 maxBounds：其纬度跨度在最小缩放时小于视口高度，Leaflet 的
      // panInsideBounds 无法同时满足上下边界，会无限重排直至栈溢出。
      worldCopyJump: false,
      preferCanvas: false,
    });
    // 高缓冲 SVG 渲染器：视口外 padding 1.0 个视口，杜绝拖拽时的竖直切边。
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

    this.lineGroup = L.layerGroup();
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
    const lng = wrapLng(center.lng);
    this.map.setView([center.lat, lng], this.map.getZoom(), { animate: false });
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
      alliance: cssVar('--line-alliance', '#4f82c8'),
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
          properties: {
            ...(feature.properties || {}),
            __copy_offset: offset,
          },
        });
      }
    }

    this.geoLayer = L.geoJSON({ type: 'FeatureCollection', features }, {
      pane: 'overlayPane',
      renderer: this.renderer,
      style: (feature) => this._styleFor(feature),
      onEachFeature: (feature, layer) => this._bindFeature(feature, layer),
    }).addTo(this.map);

    for (const record of this.records) {
      if (!record.centroid) {
        const bounds = record.layer.getBounds();
        if (bounds?.isValid()) record.centroid = [bounds.getCenter().lat, bounds.getCenter().lng];
      }
    }

    this._syncMinZoom();
    if (Array.isArray(center) && center.length === 2) {
      this.map.setView(center, Number.isFinite(zoom) ? zoom : this.map.getZoom(), { animate: false });
    } else {
      const bounds = this._primaryBounds();
      if (bounds?.isValid()) this.map.fitBounds(bounds, { padding: [28, 28], animate: false });
    }

    this._applyAllStyles();
    this._applyModeLayers();
  }

  _shiftCoordinates(coords, offset) {
    if (!Array.isArray(coords)) return coords;
    if (typeof coords[0] === 'number') {
      return [coords[0] + offset, ...coords.slice(1)];
    }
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

  /** 只更新状态：就地 setStyle + tooltip，不重建 GeoJSON。 */
  setStates(mapStates, playerCode, neighbors) {
    this.states = mapStates && typeof mapStates === 'object' ? mapStates : {};
    if (playerCode) this.playerCode = playerCode;
    if (Array.isArray(neighbors)) {
      this.neighbors = neighbors
        .map((item) => (typeof item === 'string' ? { code: item } : item))
        .filter((item) => item && item.code);
    }
    // 只有后端 map_states 中真实存在的政体才可交互；GeoJSON 中残留的
    // is_actor 标记（例如 era1 的 GRC）不得被当成外交对象。
    for (const record of this.records) {
      record.isActor = Boolean(record.props?.is_actor) && Boolean(this.states[record.code]);
    }
    this._applyAllStyles();
    this._drawLines();
  }

  setMode(mode) {
    if (!MODES.includes(mode) || mode === this.mode) return;
    this.mode = mode;
    this._hideHoverTip();
    this._applyModeLayers();
    this._applyAllStyles();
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
      if (!this.states?.[code]) return;
      this.onSelectCountry(code, record);
    });
  }

  _syncBackgroundClass(record) {
    const element = record.layer?.getElement?.();
    if (!element) return;
    const interactive = Boolean(record.isActor && this.states?.[record.code]);
    element.classList.toggle('is-background', !interactive);
    element.classList.toggle(
      'is-diplo-target',
      interactive && record.code !== this.playerCode,
    );
  }

  /**
   * 悬停高亮只改样式，绝不 bringToFront：SVG 节点重排会打断 Chromium 的
   * mouseout / click 事件链，正是悬浮卡残留与点击外交失效的根因。
   */
  _setHover(code, entering, record) {
    const interactive = Boolean(this.states?.[code]);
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
      }
    }
    this._showHoverTip(record);
  }

  _hoverTipHtml(record) {
    const props = record.props || {};
    const mapState = this._stateFor(record);
    const isActor = Boolean(record.isActor && this.states?.[record.code]);
    const isPlayer = record.code === this.playerCode;
    const name = mapState.display_name || props.display_name || props.name || record.code;
    const flag = renderFlagSvg(record.code, { size: 28, name });
    const rows = [];

    if (isPlayer) {
      rows.push('<span class="tip-tag">操控国（本国）</span>');
      if (this.mode === 'political') {
        if (mapState.knn_tag) rows.push(`kNN 史鉴：<b>${escapeHtml(mapState.knn_tag)}</b>`);
      } else if (this.mode === 'crisis') {
        rows.push(`本国开战风险：<b>${pct(mapState.war_risk)}</b>`);
      } else if (this.mode === 'diplomacy') {
        rows.push(`RBF SVM 胜率：<b>${pct(mapState.svm_win_rate)}</b>`);
      } else if (this.mode === 'development') {
        rows.push(`发展流派：<b>${escapeHtml(mapState.cluster_label || '—')}</b>`);
      } else if (this.mode === 'anomaly') {
        rows.push(`GMM 异常：<b>${mapState.is_anomaly ? '黑天鹅' : '常态'}</b>`);
        if (mapState.gmm_score !== undefined) {
          rows.push(`对数似然：<b>${Number(mapState.gmm_score).toFixed(3)}</b>`);
        }
      }
    } else if (isActor) {
      if (this.mode === 'political') {
        if (mapState.knn_tag) rows.push(`kNN 史鉴：<b>${escapeHtml(mapState.knn_tag)}</b>`);
        if (mapState.relation !== undefined) rows.push(`关系：<b>${Math.round(Number(mapState.relation))}</b>`);
      } else if (this.mode === 'crisis') {
        rows.push(`开战风险：<b>${pct(mapState.war_risk)}</b>`);
      } else if (this.mode === 'diplomacy') {
        rows.push(`RBF SVM 胜率：<b>${pct(mapState.svm_win_rate)}</b>`);
      } else if (this.mode === 'development') {
        rows.push(`发展流派：<b>${escapeHtml(mapState.cluster_label || '—')}</b>`);
      } else if (this.mode === 'anomaly') {
        rows.push(`GMM 异常：<b>${mapState.is_anomaly ? '黑天鹅' : '常态'}</b>`);
      }
      rows.push('<span class="tip-action">点击开展外交</span>');
    } else {
      rows.push('<span class="tip-tag">背景政体</span>');
    }

    return `<div class="tip-head">${flag}<span class="tip-name">${escapeHtml(name)}</span></div>`
      + rows.map((row) => `<div class="tip-row">${row}</div>`).join('');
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
    const state = this._stateFor(record);
    return clamp01(state.war_risk);
  }

  _winRateOf(record) {
    const state = this._stateFor(record);
    return clamp01(state.svm_win_rate);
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
    const neutral = {
      color: this.theme.landBorder,
      weight: 0.7,
      opacity: 0.5,
      fillColor: this.theme.landBg,
      fillOpacity: 0.5,
    };

    if (!record.isActor || !this.states?.[record.code]) {
      if (this.mode !== 'political') return neutral;
      return {
        color: this.theme.mapBorder,
        weight: 1,
        opacity: 0.88,
        fillColor: this._backgroundFill(record.code),
        fillOpacity: 0.72,
      };
    }

    const state = this._stateFor(record);
    const isPlayer = record.code === this.playerCode;
    const activeFill = this._actorFill(record.code);

    switch (this.mode) {
      case 'crisis': {
        const risk = this._riskOf(record);
        return {
          color: blend(this.theme.riskHigh, '#000000', 0.35),
          weight: isPlayer ? 1.8 : 1,
          opacity: 0.9,
          fillColor: gradient3(risk, this.theme.riskLow, this.theme.riskMid, this.theme.riskHigh),
          fillOpacity: 0.7,
        };
      }
      case 'diplomacy': {
        const win = this._winRateOf(record);
        return {
          color: isPlayer ? this.theme.accentStrong : this.theme.mapBorder,
          weight: isPlayer ? 2 : 1,
          opacity: 0.9,
          fillColor: gradient3(win, this.theme.riskHigh, this.theme.riskMid, this.theme.ok),
          fillOpacity: 0.68,
        };
      }
      case 'development': {
        const fill = this._clusterColor(record);
        return {
          color: blend(fill, '#000000', 0.35),
          weight: isPlayer ? 1.8 : 1,
          opacity: 0.9,
          fillColor: fill,
          fillOpacity: isPlayer ? 0.78 : 0.62,
        };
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
        return {
          color: blend(fill, '#000000', 0.35),
          weight: isPlayer ? 1.8 : 1,
          opacity: 0.9,
          fillColor: fill,
          fillOpacity: anomaly ? 0.82 : 0.62,
        };
      }
      case 'political':
      default: {
        return {
          color: isPlayer ? this.theme.accentStrong : this.theme.mapBorder,
          weight: isPlayer ? 2.4 : 1.6,
          opacity: isPlayer ? 1 : 0.9,
          fillColor: activeFill,
          fillOpacity: isPlayer ? 0.86 : 0.78,
        };
      }
    }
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
    };
  }

  _applyAllStyles() {
    for (const record of this.records) this._applyStyle(record);
  }

  _applyStyle(record) {
    if (!record?.layer) return;
    record.layer.setStyle(this._style(record));
    this._syncBackgroundClass(record);
  }

  /** 外交贝塞尔连线：同盟蓝实线、贸易绿虚线、交战/威慑红虚线；三份副本同步。 */
  _drawLines() {
    if (!this.lineGroup) return;
    this.lineGroup.clearLayers();
    if (this.mode !== 'diplomacy') return;

    const playerRecord = this._primaryRecord(this.playerCode);
    const playerCentroid = playerRecord?.centroid;
    if (!playerCentroid) return;

    const neighborCodes = this.neighbors.map((item) => item.code);
    for (const code of neighborCodes) {
      if (code === this.playerCode) continue;
      const record = this._primaryRecord(code);
      if (!record?.centroid) continue;

      const [lat1, lng1] = playerCentroid;
      const [lat2, lng2] = record.centroid;
      const delta = shortestDelta(lng1, lng2);
      const state = this._stateFor(record);
      const stroke = this._lineStroke(state);

      for (const offset of COPY_OFFSETS) {
        const start = [lat1, lng1 + offset];
        const end = [lat2, lng1 + offset + delta];
        const points = this._bezierPoints(start, end);
        if (points.length < 2) continue;

        const line = L.polyline(points, {
          pane: 'chronicle-lines',
          color: stroke.color,
          weight: 2,
          opacity: 0.9,
          dashArray: stroke.dashArray || null,
          interactive: false,
          lineCap: 'round',
        });
        this.lineGroup.addLayer(line);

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

  /** 动态图例数据，由 hud.js 渲染。 */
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
    return {
      caption: '政治疆域',
      items: [
        { label: '主角国', color: this._actorFill(this.playerCode || 'DEU') },
        { label: '外交对象', color: '#8d745a' },
        { label: '背景政体', color: '#737a62' },
      ],
    };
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
