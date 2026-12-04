/**
 * map.js — 纯离线 Leaflet 矢量地图引擎。
 *
 * 关键约束：
 *  - 不创建任何在线瓦片图层，只渲染后端下发的 GeoJSON。
 *  - 切换着色模式 / 更新回合状态只对现存图层调用 setStyle + setTooltipContent，
 *    绝不销毁重建 GeoJSON 图层（load() 仅在切换时代时调用）。
 *  - 外交连线使用二次贝塞尔采样点绘制，单独放在 lineGroup 中，可整体清理。
 */

const MODES = ['political', 'crisis', 'diplomacy', 'development', 'anomaly'];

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

    this.map = L.map(containerId, {
      zoomControl: false,
      attributionControl: false,
      minZoom: 2,
      maxZoom: 8,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      worldCopyJump: false,
      preferCanvas: false,
    });
    this.map.setView([30, 18], 3);

    this.map.createPane('chronicle-lines');
    const linePane = this.map.getPane('chronicle-lines');
    linePane.style.zIndex = '450';
    linePane.style.pointerEvents = 'none';

    this.lineGroup = L.layerGroup();

    this.refreshTheme();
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
      sea: cssVar('--map-sea', FALLBACK_THEME.sea),
      secondary: cssVar('--secondary', FALLBACK_THEME.secondary),
      alliance: cssVar('--line-alliance', '#4f82c8'),
      clusters: [1, 2, 3, 4, 5, 6].map((i) => cssVar(`--c${i}`, FALLBACK_THEME.clusters[i - 1])),
      riskLow: cssVar('--risk-low', FALLBACK_THEME.riskLow),
      riskMid: cssVar('--risk-mid', FALLBACK_THEME.riskMid),
      riskHigh: cssVar('--risk-high', FALLBACK_THEME.riskHigh),
    };
  }

  /** 仅切换时代时调用：拉取新的离线 GeoJSON 并重建一次图层。 */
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

    this.geoLayer = L.geoJSON(geojson, {
      pane: 'overlayPane',
      style: (feature) => this._styleFor(feature),
      onEachFeature: (feature, layer) => this._bindFeature(feature, layer),
    }).addTo(this.map);

    for (const [code, record] of this.codeIndex) {
      if (!record.centroid) {
        const bounds = record.layer.getBounds();
        if (bounds?.isValid()) record.centroid = [bounds.getCenter().lat, bounds.getCenter().lng];
      }
      void code;
    }

    if (Array.isArray(center) && center.length === 2) {
      this.map.setView(center, Number.isFinite(zoom) ? zoom : this.map.getZoom(), { animate: false });
    } else if (this.geoLayer.getBounds().isValid()) {
      this.map.fitBounds(this.geoLayer.getBounds(), { padding: [28, 28], animate: false });
    }

    this._applyAllStyles();
    this._applyModeLayers();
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

  _bindFeature(feature, layer) {
    const props = feature.properties || {};
    const code = String(props.code || '');
    const record = {
      code,
      props,
      feature,
      layer,
      isActor: Boolean(props.is_actor),
      centroid: Array.isArray(props.centroid) ? props.centroid : null,
    };
    this.records.push(record);
    if (code) this.codeIndex.set(code, record);

    layer.bindTooltip(this._tooltip(record), {
      sticky: true,
      direction: 'top',
      className: 'map-tip',
      opacity: 1,
      offset: [0, -6],
    });

    if (!record.isActor) {
      layer.on('add', () => {
        const element = layer.getElement?.();
        if (element) element.classList.add('is-background');
      });
    }

    if (record.isActor) {
      layer.on('mouseover', () => {
        if (!this.states?.[code]) return;
        const base = this._style(record);
        layer.setStyle({
          weight: (base.weight || 1) + 1.4,
          color: this.theme.accentStrong,
          fillOpacity: Math.min(0.95, (base.fillOpacity || 0.55) + 0.16),
        });
        layer.bringToFront();
      });
      layer.on('mouseout', () => this._applyStyle(record));
      layer.on('click', (event) => {
        if (!this.states?.[code]) return;
        if (event?.originalEvent) L.DomEvent.stopPropagation(event.originalEvent);
        this.onSelectCountry(code, record);
      });
    }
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

  _style(record) {
    const base = {
      color: this.theme.landBorder,
      weight: 0.8,
      opacity: 0.55,
      fillColor: this.theme.landBg,
      fillOpacity: 0.52,
    };

    if (!record.isActor) return base;

    const state = this._stateFor(record);
    const isPlayer = record.code === this.playerCode;
    const border = this.theme.accent;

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
          color: isPlayer ? this.theme.accentStrong : border,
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
        const fill = isPlayer
          ? this.theme.accent
          : blend(this.theme.accent, this.theme.landBg, 0.52);
        return {
          color: border,
          weight: isPlayer ? 2.2 : 1,
          opacity: 0.95,
          fillColor: fill,
          fillOpacity: isPlayer ? 0.68 : 0.48,
        };
      }
    }
  }

  _styleFor(feature) {
    const code = String(feature?.properties?.code || '');
    const record = this.codeIndex.get(code);
    if (record) return this._style(record);
    return {
      color: this.theme.landBorder,
      weight: 0.8,
      opacity: 0.55,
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
    record.layer.setTooltipContent(this._tooltip(record));
  }

  _tooltip(record) {
    const props = record.props || {};
    const state = this._stateFor(record);
    const isActor = record.isActor;
    const name = escapeHtml(props.display_name || props.name || record.code);
    const code = escapeHtml(record.code);
    const rows = [];

    if (isActor) {
      if (this.mode === 'political') {
        rows.push(`kNN 史鉴：<b>${escapeHtml(state.knn_tag || '—')}</b>`);
        if (state.relation !== undefined) rows.push(`关系：<b>${Math.round(Number(state.relation))}</b>`);
      } else if (this.mode === 'crisis') {
        rows.push(`开战风险：<b>${pct(state.war_risk)}</b>`);
      } else if (this.mode === 'diplomacy') {
        rows.push(`RBF SVM 胜率：<b>${pct(state.svm_win_rate)}</b>`);
      } else if (this.mode === 'development') {
        rows.push(`发展流派：<b>${escapeHtml(state.cluster_label || '—')}</b>`);
      } else if (this.mode === 'anomaly') {
        rows.push(`GMM 异常：<b>${state.is_anomaly ? '黑天鹅' : '常态'}</b>`);
        if (state.gmm_score !== undefined) rows.push(`对数似然：<b>${Number(state.gmm_score).toFixed(3)}</b>`);
      }
      rows.push('<span class="tip-row">点击开展外交</span>');
    } else {
      rows.push('<span class="tip-row">背景政体</span>');
    }

    return `<div class="tip-name">${name}<span class="tip-code">${code}</span></div>${rows.map((row) => `<div class="tip-row">${row}</div>`).join('')}`;
  }

  /** 外交贝塞尔连线：同盟蓝实线、贸易绿虚线、交战/威慑红虚线。 */
  _drawLines() {
    if (!this.lineGroup) return;
    this.lineGroup.clearLayers();
    if (this.mode !== 'diplomacy') return;

    const playerRecord = this.playerCode ? this.codeIndex.get(this.playerCode) : null;
    const playerCentroid = playerRecord?.centroid;
    if (!playerCentroid) return;

    const neighborCodes = this.neighbors.map((item) => item.code);
    for (const code of neighborCodes) {
      if (code === this.playerCode) continue;
      const record = this.codeIndex.get(code);
      if (!record?.centroid) continue;
      const state = this._stateFor(record);
      const stroke = this._lineStroke(state);
      const points = this._bezierPoints(playerCentroid, record.centroid);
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

      const startDot = L.circleMarker(playerCentroid, {
        pane: 'chronicle-lines',
        radius: 2.4,
        color: stroke.color,
        fillColor: stroke.color,
        fillOpacity: 1,
        weight: 1,
        interactive: false,
      });
      this.lineGroup.addLayer(startDot);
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
        if (!record.isActor) continue;
        const state = this._stateFor(record);
        const raw = state.cluster_id ?? record.props.cluster_id;
        if (raw === undefined || raw === null) continue;
        const key = String(raw);
        if (seen.has(key)) continue;
        seen.add(key);
        items.push({
          label: state.cluster_label || record.props.cluster_label || `流派 ${key}`,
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
        { label: '主角国', color: t.accent },
        { label: '外交对象', color: blend(t.accent, t.landBg, 0.52) },
        { label: '背景政体', color: t.landBg },
      ],
    };
  }

  invalidateSize() {
    this.map.invalidateSize({ animate: false });
  }

  get center() {
    const c = this.map.getCenter();
    return [c.lat, c.lng];
  }
}

export default EraMap;
