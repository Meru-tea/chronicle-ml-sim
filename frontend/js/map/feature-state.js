/**
 * feature-state.js — 三原理地图的状态着色层（零重建、纯 feature-state 驱动）。
 *
 * 性能铁律（Milestone 3A 验收项）：
 *  模式切换与状态刷新**只**允许走 ``map.setFeatureState`` +
 *  ``map.setPaintProperty`` 两条通道；本模块内不做任何几何重建或图层增删，
 *  因此国界、省份几何在整局游戏中
 *  零重建、零闪烁、零重新解析。
 *
 * 七种图层模式共用同一份 feature-state：
 *  ``owner_color``（法律归属色）、``mode_color``（当前模式的专题色）、
 *  ``occupier_pattern``（是否被占领 → 斜纹填充）、``highlight_state``
 *  （选中 / 悬停轮廓）。
 */

/** 模式 → ``prov-fill`` 填充不透明度。地形模式完全让位于山体阴影。 */
export const MODE_FILL_OPACITY = Object.freeze({
  political: 0.72,
  crisis: 0.62,
  diplomacy: 0.62,
  development: 0.62,
  anomaly: 0.62,
  manpower: 0.62,
  terrain: 0.0,
});

/** 四时代 tokens.css 的中性皮肤兜底色（CSS 变量缺失时使用）。 */
export const MAP_THEME_FALLBACK = Object.freeze({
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
  palette: [
    '#6d7a6a', '#8a6f52', '#5f6f7a', '#7a6553', '#6b7d6f', '#86765a',
    '#586b78', '#7c6858', '#6f7a5c', '#8a7358', '#5f6b6d', '#7b6a4f',
    '#6a5f73', '#7d7460', '#5c6f63', '#836a62', '#67707d', '#7f7359',
  ],
});

/** 20 个核心政体的历史经典配色（与旧 Leaflet 引擎保持视觉连续）。 */
const MAJOR_COLORS = Object.freeze({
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
});

/** 人力 / 发展度的顺序色带。 */
const MANPOWER_RAMP = ['#3f4f45', '#5c6b4f', '#8a8355', '#b59454', '#d0a45c'];
const DEVELOPMENT_RAMP = ['#3d4c56', '#506a72', '#6a8878', '#91a071', '#bfae74'];

/* ---------------------------------------------------------------- 颜色工具 */

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

function numOr(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function hexToRgb(color) {
  const text = String(color || '').trim();
  if (!text.startsWith('#')) return [125, 138, 125];
  const hex = text.slice(1);
  const full = hex.length === 3 ? hex.split('').map((c) => c + c).join('') : hex;
  const value = Number.parseInt(full, 16);
  if (!Number.isFinite(value)) return [125, 138, 125];
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

function rgbToHex(rgb) {
  const [r, g, b] = rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))));
  return `#${((1 << 24) | (r << 16) | (g << 8) | b).toString(16).slice(1)}`;
}

/** 两色线性混合；t=0 → a，t=1 → b。 */
export function mixColor(a, b, t) {
  const ratio = clamp01(t);
  const ca = hexToRgb(a);
  const cb = hexToRgb(b);
  return rgbToHex(ca.map((value, index) => value + (cb[index] - value) * ratio));
}

/** 多段色带取样（t 自动夹取到 [0,1]）。 */
export function rampColor(stops, t) {
  const list = Array.isArray(stops) && stops.length ? stops : ['#47554b'];
  if (list.length === 1) return list[0];
  const ratio = clamp01(t) * (list.length - 1);
  const index = Math.min(list.length - 2, Math.floor(ratio));
  return mixColor(list[index], list[index + 1], ratio - index);
}

/* -------------------------------------------------------------- 国家配色 */

function hashCode(code) {
  let hash = 2166136261;
  for (let index = 0; index < code.length; index += 1) {
    hash ^= code.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/**
 * 政体代码 → 稳定填充色：核心 20 国用历史色，其余用 FNV 哈希落进 18 色复古盘。
 */
export function resolveCountryColor(code, theme = MAP_THEME_FALLBACK) {
  const key = String(code || '').trim().toUpperCase();
  if (!key) return theme?.landBg || MAP_THEME_FALLBACK.landBg;
  if (MAJOR_COLORS[key]) return MAJOR_COLORS[key];
  const palette =
    Array.isArray(theme?.palette) && theme.palette.length
      ? theme.palette
      : MAP_THEME_FALLBACK.palette;
  return palette[hashCode(key) % palette.length];
}

/* ------------------------------------------------------------ 模式专题色 */

function lookupState(stateByCountry, code) {
  if (!stateByCountry || !code) return null;
  const key = String(code);
  const direct = stateByCountry[key];
  if (direct && typeof direct === 'object') return direct;
  const upper = key.toUpperCase();
  const upperState = stateByCountry[upper];
  return upperState && typeof upperState === 'object' ? upperState : null;
}

/**
 * 计算某省在当前模式下的专题色。
 *
 * @param {object} province 省份属性（含 owner_id / controller_id / manpower / terrain）
 * @param {object|null} countryState 该省所属政体的 map_states 快照
 * @param {string} mode 七种模式之一
 * @param {object} theme tokens 主题
 * @returns {string|null} 十六进制色；地形模式返回 null（不填充）
 */
export function computeModeColor(province, countryState, mode, theme = MAP_THEME_FALLBACK) {
  const props = province && province.properties ? province.properties : province || {};
  const state = countryState && typeof countryState === 'object' ? countryState : {};
  const t = theme || MAP_THEME_FALLBACK;

  switch (mode) {
    case 'crisis': {
      const risk = clamp01(state.war_risk ?? 0);
      return rampColor([t.riskLow || '#4f7d5c', t.riskMid || '#c9a04a', t.riskHigh || '#c24a3f'], risk);
    }
    case 'diplomacy': {
      const win = clamp01(state.svm_win_rate ?? 0.5);
      return rampColor([t.riskHigh || '#c24a3f', t.riskMid || '#c9a04a', t.ok || '#6a9a72'], win);
    }
    case 'development': {
      const clusters = Array.isArray(t.clusters) && t.clusters.length ? t.clusters : MAP_THEME_FALLBACK.clusters;
      const raw = Number(state.cluster_id ?? props.cluster_id);
      if (!Number.isFinite(raw) || raw < 0) return clusters[0];
      return clusters[Math.trunc(raw) % clusters.length];
    }
    case 'anomaly': {
      const score = numOr(state.gmm_score, 0);
      const threshold = numOr(state.gmm_threshold, -2);
      const margin = Math.abs(threshold - score);
      const scale = Math.max(Math.abs(threshold) * 0.25, 0.5);
      if (state.is_anomaly || score < threshold) {
        return mixColor(
          t.riskMid || '#c9a04a',
          t.riskHigh || '#c24a3f',
          clamp01(1 - margin / scale),
        );
      }
      return rampColor(
        [t.riskMid || '#c9a04a', t.ok || '#6a9a72'],
        clamp01(margin / (scale * 2)),
      );
    }
    case 'manpower': {
      const value = numOr(props.manpower, 0);
      return rampColor(MANPOWER_RAMP, clamp01((value - 5) / 30));
    }
    case 'development-density': {
      const value = numOr(props.development, 0);
      return rampColor(DEVELOPMENT_RAMP, clamp01((value - 40) / 60));
    }
    case 'terrain':
      return null;
    case 'political':
    default:
      return resolveCountryColor(props.controller_id || props.owner_id, t);
  }
}

/* ------------------------------------------------------------ 批量刷新 */

/** ``map`` → 已写入的 feature-state 指纹（避免重复 setFeatureState 抖动重绘）。 */
const STATE_CACHE = new WeakMap();
/** ``map`` → 当前 prov-fill 不透明度（避免重复 setPaintProperty）。 */
const OPACITY_CACHE = new WeakMap();

function cacheFor(map) {
  let cache = STATE_CACHE.get(map);
  if (!cache) {
    cache = new Map();
    STATE_CACHE.set(map, cache);
  }
  return cache;
}

/** 统一省份入参：FeatureCollection / Feature[] / 索引记录数组。 */
export function normalizeProvinceList(provinces) {
  if (!provinces) return [];
  if (typeof provinces === 'object' && !Array.isArray(provinces)) {
    if (provinces.type === 'FeatureCollection' && Array.isArray(provinces.features)) {
      return provinces.features.map(toRecord).filter(Boolean);
    }
    if (Array.isArray(provinces.features)) {
      return provinces.features.map(toRecord).filter(Boolean);
    }
    return Object.values(provinces).map(toRecord).filter(Boolean);
  }
  if (Array.isArray(provinces)) return provinces.map(toRecord).filter(Boolean);
  return [];

  function toRecord(item) {
    if (!item || typeof item !== 'object') return null;
    if (item.type === 'Feature') {
      const props = item.properties || {};
      const id = props.province_id ?? props.id ?? item.id;
      if (id === undefined || id === null) return null;
      return { id: String(id), properties: props };
    }
    const props = item.properties || item;
    const id = item.id ?? props.province_id ?? props.id;
    if (id === undefined || id === null) return null;
    return { id: String(id), properties: props };
  }
}

/** 选中 / 悬停轮廓状态：''（无）、'selected'、'hover'。 */
export function highlightFor(provinceId, selectedProvinceId, hoveredProvinceId) {
  const id = String(provinceId || '');
  if (!id) return '';
  if (selectedProvinceId && id === String(selectedProvinceId)) return 'selected';
  if (hoveredProvinceId && id === String(hoveredProvinceId)) return 'hover';
  return '';
}

/**
 * 批量写入省份与内缩缓冲的 feature-state，并在模式变化时刷新一次填充透明度。
 *
 * @param {object} map MapLibre 实例
 * @param {object|Array} provinces 省份 FeatureCollection / 数组 / 索引
 * @param {object} stateByCountry ``map_states``（按国家码索引）
 * @param {string} mode 七种模式之一
 * @param {string|null} selectedProvinceId 选中省份 id
 * @param {object} options ``{ theme, hoveredProvinceId, innerBuffers, ownerColors }``
 * @returns {{ provinces: number, buffers: number, opacity: number }}
 */
export function applyFeatureStates(
  map,
  provinces,
  stateByCountry,
  mode,
  selectedProvinceId,
  options = {},
) {
  const result = { provinces: 0, buffers: 0, opacity: 0 };
  if (!map || typeof map.setFeatureState !== 'function') return result;

  const theme = options.theme || MAP_THEME_FALLBACK;
  const activeMode = MODE_FILL_OPACITY[mode] === undefined ? 'political' : mode;
  const hoveredProvinceId = options.hoveredProvinceId ?? null;
  const cache = cacheFor(map);
  const list = normalizeProvinceList(provinces);

  for (const record of list) {
    const props = record.properties || {};
    const ownerId = String(props.owner_id || '');
    const controllerId = String(props.controller_id || ownerId);
    // 被占领省仍归法律归属国所有，但专题色优先取实际控制方的状态。
    const ownerState = lookupState(stateByCountry, ownerId);
    const controllerState = lookupState(stateByCountry, controllerId);
    const modeColor =
      computeModeColor(props, controllerState || ownerState, activeMode, theme) ||
      resolveCountryColor(ownerId, theme);
    const ownerColor = resolveCountryColor(ownerId, theme);
    const occupied = Boolean(controllerId && ownerId && controllerId !== ownerId);
    const highlight = highlightFor(record.id, selectedProvinceId, hoveredProvinceId);
    const signature = `${ownerColor}|${modeColor}|${occupied ? 1 : 0}|${highlight}`;
    if (cache.get(record.id) === signature) continue;

    map.setFeatureState(
      { source: 'provinces', id: record.id },
      {
        owner_color: ownerColor,
        mode_color: modeColor,
        occupier_pattern: occupied,
        highlight_state: highlight,
      },
    );
    cache.set(record.id, signature);
    result.provinces += 1;
  }

  // 国家内缩缓冲：只同步 owner_color，实现“外实内虚”随政体变色的羽化。
  if (Array.isArray(options.innerBuffers)) {
    for (const feature of options.innerBuffers) {
      const props = feature?.properties || feature || {};
      const bufferId = props.buffer_id;
      if (!bufferId) continue;
      const ownerColor = resolveCountryColor(props.owner_id, theme);
      const key = `buffer:${bufferId}`;
      if (cache.get(key) === ownerColor) continue;
      map.setFeatureState({ source: 'country-inner-buffers', id: bufferId }, { owner_color: ownerColor });
      cache.set(key, ownerColor);
      result.buffers += 1;
    }
  }

  // 透明度只在数值变化时写入——每次调用最多一次 setPaintProperty。
  const opacity = MODE_FILL_OPACITY[activeMode];
  if (map.getLayer?.('prov-fill') && OPACITY_CACHE.get(map) !== opacity) {
    map.setPaintProperty('prov-fill', 'fill-opacity', opacity);
    OPACITY_CACHE.set(map, opacity);
  }
  result.opacity = opacity;
  return result;
}

/** 清理某实例的指纹缓存（destroy 时调用，防止 WeakMap 之外的内存滞留）。 */
export function resetFeatureStateCache(map) {
  if (!map) return;
  STATE_CACHE.delete(map);
  OPACITY_CACHE.delete(map);
}

export default applyFeatureStates;
