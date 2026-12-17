/* ==========================================================================
   index.js — EraMap 门面（100% 兼容旧 Leaflet 版接口 + 省级扩展）

   旧契约（main.js / game.js / hud/* 依赖）：
     constructor(containerId, { onSelectCountry, onSelectProvince, onHoverProvince,
                               onContextProvince })
     this.map.on(ev, fn) / off(ev, fn)          ← 兼容 map.map.on('move', reanchor)
     async load(urlOrEra, { center, zoom, eraId })
     setPlayerName / setStates / setMode / refreshTheme / getLegend
     screenPointFor(code) / invalidateSize() / center

   新增省级与 Phase 2 接口：
     selectProvince / getProvince / getAllProvinces
     applyProvinceOccupation(provinceId, controllerId, progress)
     setTestOccupation(provinceId, occupierCode) / clearTestOccupations()
   ========================================================================== */

import { MapRenderer, loadImage, createMapTexture } from './renderer.js';
import { ProvincePicker } from './picker.js';
import { ProvinceLut, MAP_MODES, LUT_WIDTH } from './lut.js';
import { MapLabels } from './labels.js';
import { renderFlagSvg } from '../flags.js';
import { riskTerm, primaryRisk, warOutcomeTrust, warOutcomeLabel } from '../format.js';
import { store } from '../state.js';

const ERA_PREFIXES = ['era1', 'era2', 'era3', 'era4'];

/** 地形英文键 -> 中文（悬停浮标与图例统一用中文表述）。 */
const TERRAIN_LABELS = {
  plains: '平原',
  hills: '丘陵',
  mountains: '山地',
  forest: '森林',
  desert: '沙漠',
  coast: '海岸',
  swamp: '沼泽',
};

function terrainLabelOf(terrain) {
  return TERRAIN_LABELS[String(terrain || '').toLowerCase()] || '平原';
}

/** 后端下发 risk_channels 时，把当前时代主通道投影到 war_risk（LUT 只认这个字段）。 */
function statesWithPrimaryRisk(states, eraMeta) {
  if (!states || typeof states !== 'object') return states;
  let next = null;
  for (const [code, state] of Object.entries(states)) {
    if (!state || typeof state !== 'object') continue;
    if (!(state.risk_channels !== undefined || state.war_onset_risk !== undefined || state.crisis_risk !== undefined)) continue;
    const primary = primaryRisk(state, eraMeta);
    if (primary.value === undefined || primary.value === null || primary.value === state.war_risk) continue;
    if (!next) next = { ...states };
    next[code] = { ...state, war_risk: primary.value };
  }
  return next || states;
}

function outcomeLabelNow() {
  return warOutcomeLabel(warOutcomeTrust(
    store.game.eraMeta,
    store.game.xray || store.game.guide,
    store.game.erasCatalog,
  ));
}

const ERA_ID_ALIASES = {
  era1: 'era1',
  era1_ancient: 'era1',
  era2: 'era2',
  era2_renaissance: 'era2',
  era3: 'era3',
  era3_imperial: 'era3',
  era4: 'era4',
  era4_modern: 'era4',
};

const ERA_BY_GEOJSON = [
  { hint: 'world_bc400', era: 'era1' },
  { hint: 'world_1400', era: 'era2' },
  { hint: 'world_1914', era: 'era3' },
  { hint: 'world_1994', era: 'era4' },
];

const DEFAULT_THEME = {
  accent: '#c08548',
  accentStrong: '#dda76a',
  danger: '#c24a3f',
  warning: '#c9a04a',
  ok: '#6a9a72',
  ink: '#e8e2d2',
  inkDim: '#a7aa9e',
  sea: '#0b1a17',
  mapBorder: '#1e2420',
  alliance: '#5f8fbf',
  riskLow: '#4f7d5c',
  riskMid: '#c9a04a',
  riskHigh: '#c24a3f',
  clusters: ['#c08548', '#8d9aa3', '#6a9a72', '#c9a04a', '#b07a5c', '#7f8fa8'],
};

/* ------------------------------------------------------------------ 工具 */

function cssVar(name, fallback) {
  if (typeof document === 'undefined') return fallback;
  const value = getComputedStyle(document.body).getPropertyValue(name).trim();
  return value || fallback;
}

function hexToRgb(color) {
  const text = String(color || '').trim();
  if (text.charAt(0) === '#') {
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

function toUnit(rgb) {
  return [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255];
}

function mixRgb(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function pct(value) {
  return `${Math.round(clamp01(value) * 100)}%`;
}

function num(value, digits = 1) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return n.toFixed(digits).replace(/\.0+$/, '');
}

function normalizeCode(code) {
  return String(code || '').trim().toUpperCase();
}

/* ------------------------------------------------------------------ 主体 */

export class EraMap {
  constructor(containerId, {
    onSelectCountry, onSelectProvince, onHoverProvince, onContextProvince,
  } = {}) {
    this.containerId = containerId;
    this.container = typeof containerId === 'string'
      ? document.getElementById(containerId)
      : containerId;
    if (!this.container) throw new Error(`地图容器不存在：${containerId}`);

    this.onSelectCountry = typeof onSelectCountry === 'function' ? onSelectCountry : null;
    this.onSelectProvince = typeof onSelectProvince === 'function' ? onSelectProvince : null;
    this.onHoverProvince = typeof onHoverProvince === 'function' ? onHoverProvince : null;
    /* 右键省份回调（默认空实现）：main.js 用来路由到「国家外交」子页 */
    this.onContextProvince = typeof onContextProvince === 'function' ? onContextProvince : null;
    /* 双击 / 右键后抑制随后补发的 click，避免省份页闪一下 */
    this._suppressClickUntil = 0;

    this.mode = 'political';
    this.playerCode = null;
    this.playerName = '';
    this.states = {};
    this.neighbors = [];
    this.activeWars = [];
    this.territoryOverrides = {};
    this.provinceOverrides = {};
    this.countriesState = {};
    this.theme = { ...DEFAULT_THEME };

    this.meta = null;
    this.provinces = [];
    this.countries = {};
    this.eraPrefix = null;
    this._uvFlipU = false;
    this._uvFlipV = false;
    this._loadToken = 0;
    this._hoverIdx = 0;
    this._selectedIdx = 0;
    this._pointer = null;
    this._hoverRaf = 0;

    this.renderer = new MapRenderer(this.container);
    this.lut = new ProvinceLut();
    this.picker = new ProvincePicker();
    this.labels = new MapLabels(this.renderer.stage, this.renderer);

    this.renderer.setLut(this.lut.texture, LUT_WIDTH);
    this.renderer.setUniform('uLutWidth', LUT_WIDTH);

    /* 兼容 main.js 的 map.map.on('move', reanchorDiplomacyCard) */
    this.map = {
      on: (event, fn) => { this.renderer.on(event, fn); return this.map; },
      off: (event, fn) => { this.renderer.off(event, fn); return this.map; },
      once: (event, fn) => {
        const wrapper = (payload) => {
          this.renderer.off(event, wrapper);
          fn(payload);
        };
        this.renderer.on(event, wrapper);
        return this.map;
      },
      getView: () => this.renderer.getView(),
      flyTo: (lat, lng, zoom) => this.renderer.flyToLonLat(lat, lng, zoom),
    };

    this._buildHoverTip();
    this._bindRenderer();
    this.refreshTheme();

    if (typeof window !== 'undefined') window.__eraMap = this;
  }

  /* ------------------------------------------------------------ DOM */

  _buildHoverTip() {
    const tip = document.createElement('div');
    tip.className = 'webgl-hover-tip map-hover-tip';
    tip.hidden = true;
    tip.setAttribute('aria-hidden', 'true');
    /* 挂到 #app / body：脱离 #map（z-index: 1）的层叠上下文，
       否则浮标永远被 HUD 与弹窗盖住。CSS 侧用 position: fixed 定位。 */
    const host = document.getElementById('app') || document.body;
    host.appendChild(tip);
    this.hoverTip = tip;
    this._hoverTipKey = '';
    this._hoverTipSize = { width: 0, height: 0 };
  }

  _bindRenderer() {
    this.renderer.on('pointermove', (payload) => {
      this._pointer = payload;
      this._scheduleHover();
    });
    this.renderer.on('leave', () => {
      this._pointer = null;
      this._clearHover();
    });
    this.renderer.on('click', (payload) => this._handleClick(payload));
    this.renderer.on('dblclick', (payload) => this._handleDblClick(payload));
    this.renderer.on('contextmenu', (payload) => this._handleContextMenu(payload));
    this.renderer.on('dragstart', () => this.renderer.stage.classList.add('is-dragging'));
    this.renderer.on('dragend', () => this.renderer.stage.classList.remove('is-dragging'));
    this.renderer.on('contextrestored', () => {
      /* 上下文重建后 Three 侧纹理缓存全部失效，必须显式重传再重绘。 */
      for (const texture of Object.values(this.textures || {})) {
        if (texture) texture.needsUpdate = true;
      }
      if (this.lut?.texture) this.lut.texture.needsUpdate = true;
      this.renderer.requestRender();
    });
  }

  /* ------------------------------------------------------------ 载入 */

  /** 解析时代前缀：eraId > url 提示 > 目录名。 */
  _resolveEraPrefix(urlOrEra, eraId) {
    const byId = ERA_ID_ALIASES[normalizeCode(eraId).toLowerCase()];
    if (byId) return byId;
    const direct = ERA_ID_ALIASES[String(urlOrEra || '').trim().toLowerCase()];
    if (direct) return direct;
    const text = String(urlOrEra || '');
    for (const item of ERA_BY_GEOJSON) {
      if (text.toLowerCase().includes(item.hint)) return item.era;
    }
    const match = text.match(/era([1-4])/i);
    if (match) return `era${match[1]}`;
    return 'era2';
  }

  _baseDir(urlOrEra, eraPrefix) {
    const text = String(urlOrEra || '');
    if (text.includes('/data/maps/')) {
      const index = text.indexOf('/data/maps/');
      return `${text.slice(0, index)}/data/maps/${eraPrefix}/`;
    }
    if (text.startsWith('/')) {
      const dir = text.slice(0, text.lastIndexOf('/') + 1);
      return `${dir}${eraPrefix}/`;
    }
    return `/data/maps/${eraPrefix}/`;
  }

  _textureUrl(baseDir, value, fallback) {
    const text = String(value || '').trim();
    if (!text) return `${baseDir}${fallback}`;
    if (text.charAt(0) === '/') return text;
    return `${baseDir}${text}`;
  }

  /**
   * 载入一个时代的烘焙产物（provinces_meta.json + 3 张贴图）。
   * @param {string} urlOrEra 旧版传的 GeoJSON 地址，或 era 前缀 / era_id
   * @param {{ center?: number[], zoom?: number, eraId?: string }} [options]
   */
  async load(urlOrEra, { center, zoom, eraId } = {}) {
    const token = ++this._loadToken;
    const eraPrefix = this._resolveEraPrefix(urlOrEra, eraId);
    const baseDir = this._baseDir(urlOrEra, eraPrefix);
    const metaUrl = String(urlOrEra || '').endsWith('provinces_meta.json')
      ? String(urlOrEra)
      : `${baseDir}provinces_meta.json`;

    const response = await fetch(metaUrl, { cache: 'no-store', credentials: 'same-origin' });
    if (!response.ok) {
      throw new Error(`省份烘焙产物缺失（HTTP ${response.status}）：${metaUrl}`);
    }
    const meta = await response.json();
    if (!meta || !Array.isArray(meta.provinces)) {
      throw new Error('provinces_meta.json 格式不合法：缺少 provinces 数组。');
    }
    if (token !== this._loadToken) return;

    const textures = meta.textures && typeof meta.textures === 'object' ? meta.textures : {};
    const urls = {
      provincesId: this._textureUrl(baseDir, textures.provinces_id, 'provinces_id.png'),
      terrain: this._textureUrl(baseDir, textures.terrain_paper, 'terrain_paper.png'),
      borderSdf: this._textureUrl(baseDir, textures.border_sdf, 'border_sdf.png'),
    };

    const [idImage, terrainImage, sdfImage] = await Promise.all([
      loadImage(urls.provincesId),
      loadImage(urls.terrain),
      loadImage(urls.borderSdf),
    ]);
    if (token !== this._loadToken) return;

    this._disposeTextures();
    this.meta = meta;
    this.eraPrefix = eraPrefix;
    this.provinces = meta.provinces.filter(Boolean);
    this.countries = meta.countries && typeof meta.countries === 'object' ? meta.countries : {};

    const projection = meta.projection || {};
    this.renderer.setProjection({
      width: Number(projection.width) || 4096,
      height: Number(projection.height) || 2048,
      bounds: Array.isArray(projection.bounds) ? projection.bounds : [-180, -60, 180, 82],
    });

    /* ID 贴图保持 Nearest 无 mipmap（禁止模糊）；连续贴图开 mipmap + 各向异性
       （上限 8，取设备能力），缩小时的闪烁 / 混叠由三线性过滤消除。 */
    const maxAnisotropy = this.renderer.renderer?.capabilities?.getMaxAnisotropy?.() || 1;
    const anisotropy = Math.min(8, maxAnisotropy);
    this.textures = {
      provincesId: createMapTexture(idImage, { nearest: true, mipmaps: false }),
      terrain: createMapTexture(terrainImage, { nearest: false, mipmaps: true, anisotropy }),
      borderSdf: createMapTexture(sdfImage, { nearest: false, mipmaps: true, anisotropy }),
    };
    this.renderer.setTextures({
      provincesId: this.textures.provincesId,
      terrain: this.textures.terrain,
      borderSdf: this.textures.borderSdf,
    });
    this.renderer.setUniform('uEraStyle', Number(eraPrefix.slice(3)) || 3);

    this.picker.load(idImage);
    this.lut.setMeta(this.provinces, this.countries);
    this._calibrateUvConvention();
    this.picker.setProvinces(this.provinces, (province) => this.lut.ownerOf(province));
    this.labels.setMeta(this.provinces, this.countries);
    this.labels.setUvTransform({ flipU: this._uvFlipU, flipV: this._uvFlipV });

    this.refreshTheme();
    this._applyStatesToModules();

    if (Array.isArray(center) && center.length >= 2) {
      this.renderer.setViewLonLat(Number(center[0]), Number(center[1]), Number.isFinite(zoom) ? zoom : undefined);
    } else {
      this.renderer.setViewLonLat(30, 18, Number.isFinite(zoom) ? zoom : 3);
    }
    this.renderer.requestRender();
  }

  /**
   * 自校准 polylabel_uv 约定：把每个省的 polylabel_uv 拿去拾取，
   * 选命中率最高的 (flipU, flipV) 组合，兼容烘焙器的 v 轴朝向。
   */
  _calibrateUvConvention() {
    const combos = [
      { flipU: false, flipV: false },
      { flipU: true, flipV: false },
      { flipU: false, flipV: true },
      { flipU: true, flipV: true },
    ];
    let best = combos[0];
    let bestScore = -1;
    for (const combo of combos) {
      let score = 0;
      for (const province of this.provinces) {
        const uv = province.polylabel_uv;
        if (!Array.isArray(uv) || uv.length < 2) continue;
        const u = combo.flipU ? 1 - Number(uv[0]) : Number(uv[0]);
        const v = combo.flipV ? 1 - Number(uv[1]) : Number(uv[1]);
        const hit = this.picker.pickAtUv(u, v);
        if (hit && hit.idx === province.idx) score += 1;
      }
      if (score > bestScore) {
        bestScore = score;
        best = combo;
      }
    }
    this._uvFlipU = best.flipU;
    this._uvFlipV = best.flipV;
  }

  /** meta 的 uv（polylabel_uv / label_anchors）→ 贴图 uv。 */
  metaUvToTex(uv) {
    if (!Array.isArray(uv) || uv.length < 2) return null;
    const u = this._uvFlipU ? 1 - Number(uv[0]) : Number(uv[0]);
    const v = this._uvFlipV ? 1 - Number(uv[1]) : Number(uv[1]);
    if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
    return { u, v };
  }

  _disposeTextures() {
    if (!this.textures) return;
    for (const texture of Object.values(this.textures)) texture?.dispose?.();
    this.textures = null;
  }

  /* ------------------------------------------------------------ 状态 */

  setPlayerName(name) {
    this.playerName = name || '';
    this.labels.setState({ playerName: this.playerName });
  }

  /**
   * 与旧版同参。extra 可含 territoryOverrides / activeWars / countries / provinceOverrides。
   */
  setStates(mapStates, playerCode, neighbors, extra = {}) {
    this.states = statesWithPrimaryRisk(
      mapStates && typeof mapStates === 'object' ? mapStates : {},
      store.game.eraMeta,
    );
    if (playerCode) this.playerCode = normalizeCode(playerCode);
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
      if (extra.countries && typeof extra.countries === 'object') this.countriesState = extra.countries;
      if (extra.provinceOverrides && typeof extra.provinceOverrides === 'object') {
        this.provinceOverrides = extra.provinceOverrides;
      }
    } else {
      this.activeWars = this._inferActiveWars();
    }
    this._applyStatesToModules();
  }

  _inferActiveWars() {
    const wars = [];
    const seen = new Set();
    for (const item of this.neighbors) {
      const code = normalizeCode(item?.code);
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

  _applyStatesToModules() {
    this.lut.setStates(this.states, this.playerCode, this.neighbors, {
      territoryOverrides: this.territoryOverrides,
      activeWars: this.activeWars,
      countries: this.countriesState,
      provinceOverrides: this.provinceOverrides,
    });
    this.lut.flush();
    this.picker.setProvinces(this.provinces, (province) => this.lut.ownerOf(province));
    this.labels.setState({
      playerCode: this.playerCode,
      playerName: this.playerName,
      neighbors: this.neighbors,
      states: this.states,
      activeWars: this.activeWars,
      territoryOverrides: this.territoryOverrides,
      provinceOverrides: this.provinceOverrides,
      mode: this.mode,
    });
    this.renderer.setAnimate(this._wantsAnimation());
    this.renderer.requestRender();
  }

  _wantsAnimation() {
    if (this.activeWars.length > 0) return true;
    return this.mode === 'crisis' || this.mode === 'anomaly';
  }

  setMode(mode) {
    if (!MAP_MODES.includes(mode)) return;
    this.mode = mode;
    this._hideHoverTip();
    this.lut.setMode(mode);
    this.lut.flush();
    this.labels.setState({ mode });
    this.renderer.setAnimate(this._wantsAnimation());
    this.renderer.requestRender();
  }

  refreshTheme() {
    const theme = {
      accent: cssVar('--accent', DEFAULT_THEME.accent),
      accentStrong: cssVar('--accent-strong', DEFAULT_THEME.accentStrong),
      danger: cssVar('--danger', DEFAULT_THEME.danger),
      warning: cssVar('--warning', DEFAULT_THEME.warning),
      ok: cssVar('--ok', DEFAULT_THEME.ok),
      ink: cssVar('--ink', DEFAULT_THEME.ink),
      inkDim: cssVar('--ink-dim', DEFAULT_THEME.inkDim),
      sea: cssVar('--map-sea', DEFAULT_THEME.sea),
      mapBorder: cssVar('--map-border', DEFAULT_THEME.mapBorder),
      alliance: cssVar('--line-alliance', DEFAULT_THEME.alliance),
      riskLow: cssVar('--risk-low', DEFAULT_THEME.riskLow),
      riskMid: cssVar('--risk-mid', DEFAULT_THEME.riskMid),
      riskHigh: cssVar('--risk-high', DEFAULT_THEME.riskHigh),
      clusters: [1, 2, 3, 4, 5, 6].map((i) => cssVar(`--c${i}`, DEFAULT_THEME.clusters[i - 1])),
    };
    this.theme = theme;

    this.lut.setTheme({
      player: hexToRgb('#3a6ea5'),
      ally: hexToRgb('#2f9c8f'),
      enemy: hexToRgb(theme.danger),
      relationBad: hexToRgb(theme.riskHigh),
      relationMid: hexToRgb('#8c8c84'),
      relationGood: hexToRgb(theme.ok),
      riskLow: hexToRgb(theme.riskLow),
      riskMid: hexToRgb(theme.riskMid),
      riskHigh: hexToRgb(theme.riskHigh),
      clusters: theme.clusters.map(hexToRgb),
    });
    this.lut.flush();

    const sea = hexToRgb(theme.sea);
    const seaShallow = mixRgb(sea, [150, 190, 190], 0.42);
    const ink = hexToRgb(theme.mapBorder);
    this.renderer.setUniform('uInkColor', toUnit(mixRgb(ink, [20, 12, 6], 0.5)));
    this.renderer.setUniform('uCoastColor', toUnit(mixRgb(ink, [72, 44, 24], 0.6)));
    this.renderer.setUniform('uSeaDeep', toUnit(sea));
    this.renderer.setUniform('uSeaShallow', toUnit(seaShallow));
    this.renderer.setUniform('uHighlight', toUnit(hexToRgb(theme.accentStrong)));
    this.renderer.setUniform('uProvinceLineColor', toUnit(mixRgb(ink, [40, 28, 18], 0.5)));
    this.renderer.setUniform('uPaperTint', [1, 1, 1]);

    this.labels.setTheme({
      danger: theme.danger,
      alliance: theme.alliance,
      ok: theme.ok,
    });
    this.renderer.requestRender();
  }

  /* ------------------------------------------------------------ 省级接口 */

  getProvince(provinceId) {
    return this.lut.provinceById(provinceId);
  }

  getAllProvinces() {
    return this.provinces.slice();
  }

  selectProvince(provinceId) {
    const province = provinceId ? this.lut.provinceById(provinceId) : null;
    const idx = province ? province.idx : 0;
    this._selectedIdx = idx;
    this.lut.setSelectedProvince(idx);
    this.lut.flush();
    this.renderer.requestRender();
    return province || null;
  }

  /** Phase 2：写入省份占领（斜纹）。progress ∈ [0, 1]。 */
  applyProvinceOccupation(provinceId, controllerId, progress = 1.0) {
    const ok = this.lut.applyOccupation(provinceId, controllerId, progress);
    if (ok) {
      this.lut.flush();
      this.renderer.requestRender();
    }
    return ok;
  }

  /** 前端测试模式：一键验证双色斜纹占领。 */
  setTestOccupation(provinceId, occupierCode) {
    const ok = this.lut.setTestOccupation(provinceId, occupierCode);
    if (ok) {
      this.lut.flush();
      this.renderer.requestRender();
    }
    return ok;
  }

  clearTestOccupations() {
    this.lut.clearTestOccupations();
    this.lut.flush();
    this.renderer.requestRender();
  }

  /* ------------------------------------------------------------ 交互 */

  _scheduleHover() {
    if (this._hoverRaf) return;
    this._hoverRaf = window.requestAnimationFrame(() => {
      this._hoverRaf = 0;
      this._updateHover();
    });
  }

  _pickPayload(payload) {
    if (!payload || !payload.uv) return null;
    return this.picker.pickAtUv(payload.uv.u, payload.uv.v);
  }

  _updateHover() {
    const payload = this._pointer;
    if (!payload) return;
    const hit = this._pickPayload(payload);
    const idx = hit && hit.province ? hit.idx : 0;
    if (idx !== this._hoverIdx) {
      this._hoverIdx = idx;
      this.lut.setHoverProvince(idx);
      this.lut.setHoverCountry(hit?.province ? this.lut.ownerOf(hit.province) : null);
      this.lut.flush();
      this.renderer.requestRender();
    }
    if (hit?.province) {
      this._showHoverTip(hit.province, payload);
      this.onHoverProvince?.(hit.province, { ownerCode: this.lut.ownerOf(hit.province), event: payload.event });
    } else {
      this._hideHoverTip();
    }
  }

  _clearHover() {
    if (this._hoverIdx) {
      this._hoverIdx = 0;
      this.lut.setHoverProvince(0);
      this.lut.setHoverCountry(null);
      this.lut.flush();
      this.renderer.requestRender();
    }
    this._hideHoverTip();
  }

  _handleClick(payload) {
    /* 双击会在 dblclick 之后再补一次 click，350ms 内直接忽略，避免「双击=外交」又被省份页抢走。 */
    if (Date.now() < this._suppressClickUntil) return;
    const hit = this._pickPayload(payload);
    if (!hit || !hit.province) {
      this.selectProvince(null);
      return;
    }
    const province = hit.province;
    const ownerCode = this.lut.ownerOf(province);
    this.selectProvince(province.province_id);
    this._hideHoverTip();
    if (this.onSelectProvince) {
      this.onSelectProvince(province, { ownerCode, event: payload.event });
      return;
    }
    if (ownerCode && ownerCode !== this.playerCode) this.onSelectCountry?.(ownerCode);
  }

  /** 右键省份 → onContextProvince(province, { ownerCode, event })；默认空实现。 */
  _handleContextMenu(payload) {
    const hit = this._pickPayload(payload);
    if (!hit || !hit.province) return;
    const ownerCode = this.lut.ownerOf(hit.province);
    this._suppressClickUntil = Date.now() + 350;
    this.onContextProvince?.(hit.province, { ownerCode, event: payload.event });
  }

  _handleDblClick(payload) {
    const hit = this._pickPayload(payload);
    if (!hit || !hit.province) return;
    const ownerCode = this.lut.ownerOf(hit.province);
    if (!ownerCode || ownerCode === this.playerCode) return;
    /* 抑制双击后紧跟的 click，避免先闪一下省份页 */
    this._suppressClickUntil = Date.now() + 350;
    this.onSelectCountry?.(ownerCode);
  }

  /* ------------------------------------------------------------ 悬停浮标 */

  _ownerDisplayName(code) {
    if (!code) return '';
    if (code === this.playerCode && this.playerName) return this.playerName;
    const state = this.states?.[code] || this.states?.[normalizeCode(code)];
    if (state?.display_name) return state.display_name;
    const neighbor = this.neighbors.find((item) => normalizeCode(item.code) === code);
    if (neighbor?.display_name || neighbor?.name) return neighbor.display_name || neighbor.name;
    return this.countries?.[code]?.display_name || code;
  }

  _modeRow(province, ownerCode) {
    const state = this.states?.[ownerCode] || {};
    switch (this.mode) {
      case 'terrain':
        return `自然地形：<b>${escapeHtml(terrainLabelOf(province.terrain))}</b>`;
      case 'manpower':
        return `人力：<b>${escapeHtml(num(province.manpower))}</b>`;
      case 'prov_development':
        return `发展度：<b>${escapeHtml(num(province.development))}</b>`;
      case 'crisis': {
        const primary = primaryRisk(state, store.game.eraMeta);
        return `${primary.term}：<b>${escapeHtml(pct(primary.value))}</b>`;
      }
      case 'diplomacy':
        return Number.isFinite(Number(state.relation))
          ? `关系：<b>${escapeHtml(Math.round(Number(state.relation)))}</b>`
          : `${outcomeLabelNow()} 胜率：<b>${escapeHtml(pct(state.svm_win_rate))}</b>`;
      case 'development':
        return `发展流派：<b>${escapeHtml(state.cluster_label || (state.cluster_id ?? '—'))}</b>`;
      case 'anomaly':
        return `GMM：<b>${escapeHtml(state.is_anomaly ? '黑天鹅' : '常态')}</b>`;
      case 'political':
      default: {
        const parts = [
          `人力 <b>${escapeHtml(num(province.manpower))}</b>`,
          `发展 <b>${escapeHtml(num(province.development))}</b>`,
        ];
        if (Number(province.fort_level) > 0) parts.push(`堡垒 <b>${escapeHtml(num(province.fort_level, 0))}</b>`);
        return parts.join(' · ');
      }
    }
  }

  _tipHtml(province, ownerCode) {
    const flag = renderFlagSvg(ownerCode, { size: 20, name: this._ownerDisplayName(ownerCode) });
    const occupation = this.lut.controllerOf(province);
    const rows = [
      `<span class="tip-tag">${escapeHtml(this._ownerDisplayName(ownerCode) || ownerCode)}</span>`,
      this._modeRow(province, ownerCode),
    ];
    const capitalPid = this.states?.[ownerCode]?.capital_province || this.states?.[normalizeCode(ownerCode)]?.capital_province;
    if (capitalPid && String(capitalPid) === String(province.province_id)) {
      const capitalName = this.states?.[ownerCode]?.capital_name
        || this.states?.[normalizeCode(ownerCode)]?.capital_name;
      const label = capitalName
        ? `★ 首都：${escapeHtml(capitalName)}`
        : `★ ${escapeHtml(this._ownerDisplayName(ownerCode) || ownerCode)}首都`;
      rows.push(`<span class="tip-war">${label} · 攻占可获战分加成</span>`);
    }
    if (occupation) {
      rows.push(`<span class="tip-war">⚔ 被 ${escapeHtml(this._ownerDisplayName(occupation.code))} 占领</span>`);
    }
    rows.push(`<span class="tip-action">${ownerCode === this.playerCode ? '本国省份' : '单击选省 · 双击外交'}</span>`);
    return `<div class="tip-head">${flag}<span class="tip-name">${escapeHtml(province.display_name || province.province_id)}</span></div>`
      + rows.filter(Boolean).map((row) => `<div class="tip-row">${row}</div>`).join('');
  }

  _showHoverTip(province, payload) {
    if (!this.hoverTip) return;
    const ownerCode = this.lut.ownerOf(province);
    /* 仅当省份 / 归属 / 图层变化或浮标原先隐藏时才重建 innerHTML，
       同省内移动只更新 transform，避免每条 pointermove 触发整块重排。 */
    const key = `${this._hoverIdx}|${ownerCode}|${this.mode}`;
    if (this.hoverTip.hidden || key !== this._hoverTipKey) {
      this.hoverTip.innerHTML = this._tipHtml(province, ownerCode);
      this.hoverTip.hidden = false;
      this._hoverTipKey = key;
      this._hoverTipSize = {
        width: this.hoverTip.offsetWidth,
        height: this.hoverTip.offsetHeight,
      };
    }
    this._placeHoverTip(payload);
  }

  _hideHoverTip() {
    this._hoverTipKey = '';
    if (!this.hoverTip || this.hoverTip.hidden) return;
    this.hoverTip.hidden = true;
    this.hoverTip.innerHTML = '';
  }

  _placeHoverTip(payload) {
    if (!this.hoverTip || this.hoverTip.hidden || !payload) return;
    const rect = this.renderer.canvas.getBoundingClientRect();
    const x = payload.clientX - rect.left;
    const y = payload.clientY - rect.top;
    /* 宽高来自 _showHoverTip 的缓存，避免每次移动都强制同步布局。 */
    const size = this._hoverTipSize || { width: 0, height: 0 };
    const width = size.width || this.hoverTip.offsetWidth;
    const height = size.height || this.hoverTip.offsetHeight;
    let left = x + 16;
    if (left + width > rect.width - 8) left = x - width - 16;
    left = Math.max(8, Math.min(left, Math.max(8, rect.width - width - 8)));
    let top = y - height - 14;
    if (top < 8) top = y + 18;
    top = Math.max(8, Math.min(top, Math.max(8, rect.height - height - 8)));
    this.hoverTip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  /* ------------------------------------------------------------ 图例 */

  getLegend() {
    const t = this.theme;
    switch (this.mode) {
      case 'terrain':
        return {
          caption: '自然地形',
          items: [{ label: '羊皮纸 + 山体阴影（政治色 7% 轻透）', color: t.accent }],
        };
      case 'manpower':
        return {
          caption: '省份人力',
          gradient: ['#2f9e5f', '#e3b23c', '#8f1d1d'],
          labels: ['低', '高'],
          items: [],
        };
      case 'prov_development':
        return {
          caption: '省份发展度',
          gradient: ['#2a7fb5', '#e2a13a', '#7a3ea1'],
          labels: ['低', '高'],
          items: [],
        };
      case 'crisis':
        return {
          caption: riskTerm(store.game.eraMeta),
          gradient: [t.riskLow, t.riskMid, t.riskHigh],
          labels: ['低', '高'],
          items: [],
        };
      case 'diplomacy':
        return {
          caption: '外交军事',
          items: [
            { label: '玩家国', color: '#3a6ea5' },
            { label: '同盟', color: '#2f9c8f', style: 'solid' },
            { label: '交战 / 威慑', color: t.riskHigh, style: 'dashed' },
            { label: '关系 红→灰→绿', color: t.ok },
          ],
        };
      case 'development': {
        const items = [];
        const seen = new Set();
        for (const code of Object.keys(this.states || {})) {
          const state = this.states[code] || {};
          const raw = state.cluster_id;
          if (raw === undefined || raw === null) continue;
          const key = String(raw);
          if (seen.has(key)) continue;
          seen.add(key);
          const palette = t.clusters;
          items.push({
            label: state.cluster_label || `流派 ${key}`,
            color: palette[Math.abs(Number.parseInt(raw, 10) || 0) % palette.length],
          });
        }
        return {
          caption: 'KMeans 聚类',
          items: items.length ? items : t.clusters.slice(0, 4).map((color, i) => ({ label: `发展流派 ${i + 1}`, color })),
        };
      }
      case 'anomaly':
        return {
          caption: 'GMM 异常分级',
          items: [
            { label: '黑天鹅异常', color: t.riskHigh },
            { label: '临界灰区', color: t.riskMid },
            { label: '稳定', color: t.riskLow },
          ],
        };
      case 'political':
      default: {
        const items = [
          { label: '主角国', color: this.countries?.[this.playerCode]?.color || '#3a6ea5' },
          { label: '外交对象', color: '#8d745a' },
          { label: '背景政体', color: '#737a62' },
        ];
        if (this.activeWars.length > 0) {
          items.push({ label: '交战前线', color: t.riskHigh, style: 'dashed' });
        }
        items.push({ label: '军事占领区', color: t.danger, style: 'dashed' });
        return { caption: '政治疆域', items };
      }
    }
  }

  /* ------------------------------------------------------------ 其它 */

  /** 目标国疆域中心（client 坐标），供外交卡锚定。 */
  screenPointFor(code) {
    const key = normalizeCode(code);
    if (!key) return null;
    let uv = this.labels?.getAnchorUv?.(key) || null;
    if (!uv) {
      const meta = this.countries?.[key];
      const anchors = Array.isArray(meta?.label_anchors) ? meta.label_anchors : [];
      if (anchors.length) {
        const best = anchors.reduce((acc, item) => (
          (Number(item?.area_px) || 0) > (Number(acc?.area_px) || 0) ? item : acc
        ), anchors[0]);
        uv = this.metaUvToTex(best.polylabel_uv);
      }
    }
    if (!uv) {
      const list = this.provinces.filter((province) => normalizeCode(province.owner_id) === key);
      if (!list.length) return null;
      let sx = 0;
      let sy = 0;
      let count = 0;
      for (const province of list) {
        const point = this.metaUvToTex(province.polylabel_uv);
        if (!point) continue;
        sx += point.u;
        sy += point.v;
        count += 1;
      }
      if (!count) return null;
      uv = { u: sx / count, v: sy / count };
    }
    return this.renderer.uvToScreen(uv.u, uv.v);
  }

  invalidateSize() {
    this.renderer.invalidateSize();
    this.labels._resize?.();
    this.labels.requestDraw();
  }

  get center() {
    const view = this.renderer.getView();
    return [view.lat, view.lng];
  }

  /** 当前缩放级别（调试 / 集成用）。 */
  get zoom() {
    return this.renderer.zoom;
  }

  dispose() {
    this._disposeTextures();
    this.labels?.dispose?.();
    this.renderer?.dispose?.();
    this.lut?.dispose?.();
    this.picker?.dispose?.();
    if (this._hoverRaf) {
      window.cancelAnimationFrame(this._hoverRaf);
      this._hoverRaf = 0;
    }
    this.hoverTip?.remove?.();
    this.hoverTip = null;
    if (typeof window !== 'undefined' && window.__eraMap === this) {
      window.__eraMap = null;
    }
  }
}

export default EraMap;
