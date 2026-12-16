/* ==========================================================================
   lut.js — 省份查找表（1024 × 4 RGBA8 DataTexture，共 16 KB）

   着色器每像素只解码一次 provinces_id.png 得到 idx，再用 idx 查这张 LUT，
   因此「切换地图模式 / 悬停 / 选中 / 占领」全部只改 Uint8Array + needsUpdate，
   零几何重绘、零贴图重传（仅 16 KB）。

   行布局（列 = idx，idx ∈ [1..1023]，0 为海洋）：
     Row 0: Primary RGB + FillOpacity (0..255)
     Row 1: Secondary RGB（占领国主色）+ OccupyStrength (0..255)
     Row 2: OwnerId_Lo, OwnerId_Hi（16-bit 国家号）, StateFlags, HeatScalar
     Row 3: FortLevel, Unrest, DevProgress, Reserved

   StateFlags 位：
     bit0 悬停省 / bit1 选中省 / bit2 悬停国 / bit3 选中国
     bit4 玩家国 / bit5 交战敌国 / bit6 HRE 成员 / bit7 背景国
   ========================================================================== */

import * as THREE from '../../../vendor/three.module.min.js';

export const LUT_WIDTH = 1024;
export const LUT_HEIGHT = 4;
export const MAX_PROVINCE_IDX = LUT_WIDTH - 1;

export const ROW_PRIMARY = 0;
export const ROW_SECONDARY = 1;
export const ROW_STATE = 2;
export const ROW_EXTRA = 3;

export const FLAG_HOVER_PROVINCE = 1;
export const FLAG_SELECTED_PROVINCE = 2;
export const FLAG_HOVER_COUNTRY = 4;
export const FLAG_SELECTED_COUNTRY = 8;
export const FLAG_PLAYER = 16;
export const FLAG_AT_WAR = 32;
export const FLAG_HRE_MEMBER = 64;
export const FLAG_BACKGROUND = 128;

/** 8 种地图模式（顺序与图例 / 快捷键一致）。 */
export const MAP_MODES = Object.freeze([
  'political',
  'terrain',
  'manpower',
  'prov_development',
  'crisis',
  'diplomacy',
  'development',
  'anomaly',
]);

/** 背景政体低饱和复古色板（无 meta 配色时的稳定回退）。 */
const BACKGROUND_PALETTE = [
  [109, 122, 106], [138, 111, 82], [95, 111, 122], [122, 101, 83],
  [107, 125, 111], [134, 118, 90], [88, 107, 120], [124, 104, 88],
  [111, 122, 92], [138, 115, 88], [95, 107, 109], [123, 106, 79],
  [106, 95, 115], [125, 116, 96], [92, 111, 99], [131, 106, 98],
  [103, 112, 125], [127, 115, 89],
];

const DEFAULT_CLUSTERS = [
  [192, 133, 72], [141, 154, 163], [106, 154, 114],
  [201, 160, 74], [176, 122, 92], [127, 143, 168],
];

const DEFAULT_THEME = {
  player: [58, 110, 165],
  ally: [47, 156, 143],
  enemy: [156, 43, 43],
  relationBad: [176, 58, 52],
  relationMid: [140, 140, 132],
  relationGood: [79, 138, 91],
  riskLow: [79, 125, 92],
  riskMid: [201, 160, 74],
  riskHigh: [194, 64, 47],
  clusters: DEFAULT_CLUSTERS,
  paper: [232, 216, 184],
};

/* ------------------------------------------------------------------ 工具 */

function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

function clamp01(value) {
  return clamp(value, 0, 1);
}

function mixRgb(a, b, t) {
  const k = clamp01(t);
  return [
    a[0] + (b[0] - a[0]) * k,
    a[1] + (b[1] - a[1]) * k,
    a[2] + (b[2] - a[2]) * k,
  ];
}

function gradient(stops, t) {
  const k = clamp01(t);
  if (stops.length === 1) return stops[0];
  const scaled = k * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(scaled));
  return mixRgb(stops[index], stops[index + 1], scaled - index);
}

function hashString(value) {
  let hash = 2166136261;
  const text = String(value || '');
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** 接受 '#rgb' / '#rrggbb' / 'rgb(...)' / [r,g,b] / 数字。 */
export function parseColor(value, fallback = [128, 128, 128]) {
  if (Array.isArray(value) && value.length >= 3) {
    const rgb = value.slice(0, 3).map((item) => clamp(item, 0, 255));
    if (rgb.every((item) => Number.isFinite(item))) return rgb;
    return fallback.slice(0, 3);
  }
  if (typeof value === 'number' && Number.isFinite(value)) {
    const n = Math.max(0, Math.floor(value));
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const text = String(value || '').trim();
  if (!text) return fallback.slice(0, 3);
  if (text.charAt(0) === '#') {
    const hex = text.slice(1);
    const full = hex.length === 3 ? hex.split('').map((c) => c + c).join('') : hex;
    const n = Number.parseInt(full, 16);
    if (Number.isFinite(n)) return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    return fallback.slice(0, 3);
  }
  const match = text.match(/rgba?\(([^)]+)\)/);
  if (match) {
    const parts = match[1].split(',').map((part) => Number.parseFloat(part));
    if (parts.length >= 3 && parts.slice(0, 3).every(Number.isFinite)) {
      return parts.slice(0, 3).map((item) => clamp(item, 0, 255));
    }
  }
  return fallback.slice(0, 3);
}

function desaturate(rgb, amount) {
  const luma = rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114;
  return mixRgb(rgb, [luma, luma, luma], amount);
}

function brighten(rgb, amount) {
  return mixRgb(rgb, [255, 255, 255], amount);
}

function normalizeCode(code) {
  return String(code || '').trim().toUpperCase();
}

/** 局部割省条目（status=ceded 或带 province_transfers）：不得把国家级 owner 套到整国。 */
function isPartialCessionOverride(territory) {
  if (!territory || typeof territory !== 'object') return false;
  if (String(territory.status || '').toLowerCase() === 'ceded') return true;
  return Array.isArray(territory.province_transfers) && territory.province_transfers.length > 0;
}

/** 仅整国级覆盖（吞并 / 附庸）允许走国家级 owner 回退；局部割省以 provinceOverrides 为准。 */
function isWholeCountryOverride(territory) {
  if (!territory || typeof territory !== 'object') return false;
  if (isPartialCessionOverride(territory)) return false;
  const status = String(territory.status || '').toLowerCase();
  return status === 'annexed' || status === 'vassal';
}

/* ------------------------------------------------------------------ 主体 */

export class ProvinceLut {
  constructor() {
    this.data = new Uint8Array(LUT_WIDTH * LUT_HEIGHT * 4);
    this.texture = new THREE.DataTexture(
      this.data,
      LUT_WIDTH,
      LUT_HEIGHT,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.texture.magFilter = THREE.NearestFilter;
    this.texture.minFilter = THREE.NearestFilter;
    this.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.texture.generateMipmaps = false;
    this.texture.flipY = false;
    this.texture.colorSpace = THREE.NoColorSpace;
    this.texture.premultiplyAlpha = false;
    this.texture.needsUpdate = true;

    /** @type {Array<object>} */
    this.provinces = [];
    this.byIdx = new Map();
    this.byProvinceId = new Map();
    /** @type {Record<string, object>} */
    this.countries = {};
    this.countryNum = new Map();

    this.mode = 'political';
    this.theme = { ...DEFAULT_THEME };
    this.states = {};
    this.playerCode = null;
    this.neighbors = [];
    this.activeWars = [];
    this.territoryOverrides = {};
    this.provinceOverrides = {};
    this.countriesState = {};
    this.testOccupations = new Map();

    this.hoverIdx = 0;
    this.selectedIdx = 0;
    this.hoverCode = null;
    this.selectedCode = null;

    this._ranges = { manpower: [0, 1], development: [0, 1] };
    this._warCodes = new Set();
    this._allyCodes = new Set();
    this._dirty = true;
  }

  /* ------------------------------------------------------------ 数据装载 */

  /**
   * 载入 provinces_meta.json 的 provinces / countries。
   * @param {Array<object>} provinces
   * @param {Record<string, object>} countries
   */
  setMeta(provinces, countries) {
    this.provinces = Array.isArray(provinces) ? provinces.filter(Boolean) : [];
    this.countries = countries && typeof countries === 'object' ? countries : {};
    this.byIdx.clear();
    this.byProvinceId.clear();
    this.countryNum.clear();

    const codes = Object.keys(this.countries).sort();
    let nextNum = 1;
    for (const code of codes) {
      const meta = this.countries[code] || {};
      let num = Number(meta.country_num_id);
      if (!Number.isFinite(num) || num <= 0 || num > 65535) {
        while (this._numTaken(nextNum)) nextNum += 1;
        num = nextNum;
      }
      this.countryNum.set(normalizeCode(code), Math.floor(num));
    }

    for (const province of this.provinces) {
      const idx = Math.floor(Number(province.idx));
      if (!Number.isFinite(idx) || idx < 1 || idx > MAX_PROVINCE_IDX) continue;
      province.idx = idx;
      this.byIdx.set(idx, province);
      const id = String(province.province_id || '');
      if (id) this.byProvinceId.set(id, province);
    }

    this._computeRanges();
    this._dirty = true;
  }

  _numTaken(num) {
    for (const value of this.countryNum.values()) if (value === num) return true;
    return false;
  }

  _computeRanges() {
    const manpower = [];
    const development = [];
    for (const province of this.provinces) {
      const mp = this._provinceValue(province, 'manpower');
      const dev = this._provinceValue(province, 'development');
      if (Number.isFinite(mp)) manpower.push(mp);
      if (Number.isFinite(dev)) development.push(dev);
    }
    this._ranges = {
      manpower: this._robustRange(manpower),
      development: this._robustRange(development),
    };
  }

  _robustRange(values) {
    if (!values.length) return [0, 1];
    const sorted = values.slice().sort((a, b) => a - b);
    const lo = sorted[Math.floor(sorted.length * 0.02)];
    const hi = sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.98))];
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi - lo < 1e-6) return [0, 1];
    return [lo, hi];
  }

  _provinceValue(province, key) {
    const override = this.provinceOverrides?.[province.province_id];
    if (override && Number.isFinite(Number(override[key]))) return Number(override[key]);
    const value = Number(province[key]);
    return Number.isFinite(value) ? value : NaN;
  }

  /* ------------------------------------------------------------ 状态同步 */

  setTheme(theme) {
    this.theme = { ...DEFAULT_THEME, ...(theme || {}) };
    this._dirty = true;
  }

  setMode(mode) {
    if (!MAP_MODES.includes(mode) || mode === this.mode) return false;
    this.mode = mode;
    this._dirty = true;
    return true;
  }

  /**
   * 与 EraMap.setStates 同参：只写脏标记，真正重算发生在 flush()。
   */
  setStates(mapStates, playerCode, neighbors, extra = {}) {
    this.states = mapStates && typeof mapStates === 'object' ? mapStates : {};
    if (playerCode) this.playerCode = normalizeCode(playerCode);
    this.neighbors = Array.isArray(neighbors)
      ? neighbors.map((item) => (typeof item === 'string' ? { code: item } : item)).filter((item) => item && item.code)
      : [];
    if (extra && typeof extra === 'object') {
      if (extra.territoryOverrides && typeof extra.territoryOverrides === 'object') {
        this.territoryOverrides = extra.territoryOverrides;
      }
      if (Array.isArray(extra.activeWars)) this.activeWars = extra.activeWars;
      if (extra.countries && typeof extra.countries === 'object') this.countriesState = extra.countries;
      if (extra.provinceOverrides && typeof extra.provinceOverrides === 'object') {
        this.provinceOverrides = extra.provinceOverrides;
      }
    }

    this._warCodes.clear();
    this._allyCodes.clear();
    for (const war of this.activeWars) {
      const code = normalizeCode(war?.enemy_code || war?.code || '');
      if (code) this._warCodes.add(code);
    }
    for (const item of this.neighbors) {
      const code = normalizeCode(item.code);
      const state = this.states?.[code] || this.states?.[item.code] || {};
      const status = `${item.status || state.status || ''}`.toLowerCase();
      const diplo = `${item.diplomacy_status || state.diplomacy_status || ''}`.toLowerCase();
      if (/at_war|\bwar\b|交战|宣战/.test(status)) this._warCodes.add(code);
      if (/allied|alliance/.test(status) || /同盟|结盟/.test(diplo)) this._allyCodes.add(code);
    }
    this._dirty = true;
  }

  setHoverProvince(idx) {
    const value = Math.floor(Number(idx)) || 0;
    if (value === this.hoverIdx) return;
    this.hoverIdx = value;
    this._dirty = true;
  }

  setSelectedProvince(idx) {
    const value = Math.floor(Number(idx)) || 0;
    if (value === this.selectedIdx) return;
    this.selectedIdx = value;
    this._dirty = true;
  }

  setHoverCountry(code) {
    const value = code ? normalizeCode(code) : null;
    if (value === this.hoverCode) return;
    this.hoverCode = value;
    this._dirty = true;
  }

  setSelectedCountry(code) {
    const value = code ? normalizeCode(code) : null;
    if (value === this.selectedCode) return;
    this.selectedCode = value;
    this._dirty = true;
  }

  /* ------------------------------------------------------------ Phase 2 */

  /** 写入单个省份的占领斜纹（controller ≠ owner）。 */
  applyOccupation(provinceId, controllerId, progress = 1.0) {
    const province = this.byProvinceId.get(String(provinceId));
    if (!province) return false;
    if (!this.provinceOverrides[province.province_id]) this.provinceOverrides[province.province_id] = {};
    this.provinceOverrides[province.province_id].controller_id = controllerId
      ? normalizeCode(controllerId)
      : null;
    this.provinceOverrides[province.province_id].occupation_progress = clamp01(progress);
    this._dirty = true;
    return true;
  }

  /** 前端测试模式：一键给某省盖上占领国斜纹。 */
  setTestOccupation(provinceId, occupierCode) {
    if (!provinceId) return false;
    this.testOccupations.set(String(provinceId), normalizeCode(occupierCode));
    this._dirty = true;
    return true;
  }

  clearTestOccupations() {
    if (!this.testOccupations.size) return;
    this.testOccupations.clear();
    this._dirty = true;
  }

  /* ------------------------------------------------------------ 查询 */

  provinceByIdx(idx) {
    return this.byIdx.get(Math.floor(Number(idx))) || null;
  }

  provinceById(provinceId) {
    return this.byProvinceId.get(String(provinceId)) || null;
  }

  /** 有效所有者：provinceOverrides > territoryOverrides > meta.owner_id。 */
  ownerOf(province) {
    const override = this.provinceOverrides?.[province.province_id];
    if (override && override.owner_id) return normalizeCode(override.owner_id);
    const base = normalizeCode(province.owner_id);
    const territory = this.territoryOverrides?.[base] || this.territoryOverrides?.[province.owner_id];
    if (isWholeCountryOverride(territory) && (territory.owner || territory.owner_code)) {
      return normalizeCode(territory.owner || territory.owner_code);
    }
    return base;
  }

  /** 有效控制者：测试占领 > provinceOverrides.controller_id > territoryOverrides.occupied_by。 */
  controllerOf(province) {
    const test = this.testOccupations.get(String(province.province_id));
    if (test) return { code: test, progress: 1 };
    const override = this.provinceOverrides?.[province.province_id];
    const owner = this.ownerOf(province);
    if (override && override.controller_id !== undefined) {
      const code = override.controller_id ? normalizeCode(override.controller_id) : '';
      const progress = Number.isFinite(Number(override.occupation_progress))
        ? clamp01(override.occupation_progress)
        : 1;
      return code && code !== owner ? { code, progress: Math.max(0.05, progress) } : null;
    }
    /* 静态 controller_id == 静态 owner_id 表示元数据里本省未被占领，不能拿它和动态
       owner 比对（割让省会经 provinceOverrides 把 owner 改成新主，否则整国会误盖斜纹）。 */
    const staticOwner = normalizeCode(province.owner_id);
    const staticController = normalizeCode(province.controller_id);
    if (staticController && staticController !== staticOwner && staticController !== owner) {
      return { code: staticController, progress: 1 };
    }
    const territory = this.territoryOverrides?.[normalizeCode(province.owner_id)]
      || this.territoryOverrides?.[province.owner_id];
    /* 附庸契约（v3）：宗主颜色 + 斜纹，斜纹色为附庸本国色；局部割省不在此列。 */
    if (
      !isPartialCessionOverride(territory)
      && String(territory?.status || '').toLowerCase() === 'vassal'
      && staticOwner && staticOwner !== owner
    ) {
      return { code: staticOwner, progress: 1 };
    }
    if (territory && territory.occupied_by) {
      const code = normalizeCode(territory.occupied_by);
      if (code && code !== owner) return { code, progress: 1 };
    }
    return null;
  }

  stateFor(code) {
    if (!code) return {};
    return this.states?.[code] || this.states?.[normalizeCode(code)] || {};
  }

  /** 当前模式下某省的关键数值（供悬停浮标 / 图例使用）。 */
  modeValue(province) {
    const owner = this.ownerOf(province);
    const state = this.stateFor(owner);
    switch (this.mode) {
      case 'manpower':
        return this._provinceValue(province, 'manpower');
      case 'prov_development':
        return this._provinceValue(province, 'development');
      case 'crisis':
        return clamp01(state.war_risk);
      case 'diplomacy':
        return Number.isFinite(Number(state.svm_win_rate)) ? clamp01(state.svm_win_rate) : NaN;
      case 'development':
        return state.cluster_id ?? province.cluster_id ?? null;
      case 'anomaly':
        return Number.isFinite(Number(state.gmm_score)) ? Number(state.gmm_score) : NaN;
      default:
        return Number.isFinite(Number(state.relation)) ? Number(state.relation) : NaN;
    }
  }

  /* ------------------------------------------------------------ 写入 */

  /** 脏标记为真时重算整表（16 KB，O(省份数)）。 */
  flush() {
    if (!this._dirty) return false;
    this._dirty = false;
    const data = this.data;
    data.fill(0);

    /* 只遍历已通过 idx 校验（1..1023）的省份，杜绝越界写入相邻行。 */
    for (const province of this.byIdx.values()) {
      const idx = province.idx;
      const owner = this.ownerOf(province);
      const state = this.stateFor(owner);
      const countryMeta = this.countries?.[owner] || {};
      const baseColor = parseColor(countryMeta.color, this._fallbackColor(owner));

      const flags = this._flagsFor(province, owner, countryMeta);
      const { primary, opacity, heat } = this._modeColor(province, owner, state, baseColor, flags);

      const occupation = this.controllerOf(province);
      let secondary = [0, 0, 0];
      let occupyStrength = 0;
      if (occupation) {
        const occMeta = this.countries?.[occupation.code] || {};
        secondary = parseColor(occMeta.color, this._fallbackColor(occupation.code));
        occupyStrength = Math.round(clamp(occupation.progress, 0, 1) * 255);
      }

      const o = (ROW_PRIMARY * LUT_WIDTH + idx) * 4;
      data[o] = Math.round(clamp(primary[0], 0, 255));
      data[o + 1] = Math.round(clamp(primary[1], 0, 255));
      data[o + 2] = Math.round(clamp(primary[2], 0, 255));
      data[o + 3] = Math.round(clamp(opacity, 0, 255));

      const s = (ROW_SECONDARY * LUT_WIDTH + idx) * 4;
      data[s] = Math.round(clamp(secondary[0], 0, 255));
      data[s + 1] = Math.round(clamp(secondary[1], 0, 255));
      data[s + 2] = Math.round(clamp(secondary[2], 0, 255));
      data[s + 3] = occupyStrength;

      /* 动态新主人（战局改属 / 新政权）没有预分配 country_num_id 时按需分配新号，
         绝不退回 0：0 是海洋 ID，着色器会把它当成“无主”跳过渲染。 */
      const numId = this._countryNumFor(owner);
      const f = (ROW_STATE * LUT_WIDTH + idx) * 4;
      data[f] = numId & 255;
      data[f + 1] = (numId >> 8) & 255;
      data[f + 2] = flags & 255;
      data[f + 3] = Math.round(clamp(heat, 0, 1) * 255);

      const e = (ROW_EXTRA * LUT_WIDTH + idx) * 4;
      data[e] = Math.round(clamp(this._provinceValue(province, 'fort_level'), 0, 255));
      data[e + 1] = Math.round(clamp01(Number(this._provinceValue(province, 'unrest')) / 10) * 255);
      data[e + 2] = Math.round(clamp01(this._normalized(province, 'development')) * 255);
      data[e + 3] = 0;
    }

    this.texture.needsUpdate = true;
    return true;
  }

  _fallbackColor(code) {
    return BACKGROUND_PALETTE[hashString(code) % BACKGROUND_PALETTE.length];
  }

  /** owner 的 country_num_id：已注册直接返回，否则按需分配并缓存 1..65535。 */
  _countryNumFor(owner) {
    if (!owner) return 0;
    const existing = this.countryNum.get(owner);
    if (existing) return existing;
    let num = 1;
    while (num <= 65535 && this._numTaken(num)) num += 1;
    if (num > 65535) return 0;
    this.countryNum.set(owner, num);
    return num;
  }

  _normalized(province, key) {
    const [lo, hi] = this._ranges[key] || [0, 1];
    const value = this._provinceValue(province, key);
    if (!Number.isFinite(value)) return 0;
    return clamp01((value - lo) / (hi - lo));
  }

  _flagsFor(province, owner, countryMeta) {
    let flags = 0;
    if (province.idx === this.hoverIdx) flags |= FLAG_HOVER_PROVINCE;
    if (province.idx === this.selectedIdx) flags |= FLAG_SELECTED_PROVINCE;
    if (this.hoverCode && owner === this.hoverCode) flags |= FLAG_HOVER_COUNTRY;
    if (this.selectedCode && owner === this.selectedCode) flags |= FLAG_SELECTED_COUNTRY;
    if (this.playerCode && owner === this.playerCode) flags |= FLAG_PLAYER;
    if (this._warCodes.has(owner)) flags |= FLAG_AT_WAR;
    const hre = countryMeta?.is_hre_member ?? this.countriesState?.[owner]?.hre_member;
    if (hre === true || hre === 'member' || hre === 'de_jure') flags |= FLAG_HRE_MEMBER;

    const interactive = Boolean(this.states?.[owner]) || Boolean(this.states?.[normalizeCode(owner)]);
    const tier = String(countryMeta?.tier || this.countriesState?.[owner]?.tier || '');
    const isPlayer = this.playerCode && owner === this.playerCode;
    const isNeighbor = this.neighbors.some((item) => normalizeCode(item.code) === owner);
    if (!isPlayer && !isNeighbor && (!interactive || tier === 'background')) flags |= FLAG_BACKGROUND;
    return flags;
  }

  /** 8 种模式的主色 / 不透明度 / 热力标量。 */
  _modeColor(province, owner, state, baseColor, flags) {
    const theme = this.theme;
    const isPlayer = Boolean(this.playerCode && owner === this.playerCode);
    const isBackground = Boolean(flags & FLAG_BACKGROUND);
    const isWar = Boolean(flags & FLAG_AT_WAR);

    switch (this.mode) {
      case 'terrain':
        /* 仅轻透政治色：完整展现羊皮纸与山体阴影。 */
        return { primary: baseColor, opacity: 18, heat: 0 };

      case 'manpower': {
        const t = this._normalized(province, 'manpower');
        const color = gradient([[47, 158, 95], [227, 178, 60], [143, 29, 29]], t);
        return { primary: color, opacity: isPlayer ? 232 : 208, heat: t };
      }

      case 'prov_development': {
        const t = this._normalized(province, 'development');
        const color = gradient([[42, 127, 181], [226, 161, 58], [122, 62, 161]], t);
        return { primary: color, opacity: isPlayer ? 232 : 208, heat: t };
      }

      case 'crisis': {
        const t = clamp01(state.war_risk);
        const color = gradient([theme.riskLow, theme.riskMid, theme.riskHigh], t);
        return { primary: color, opacity: isPlayer ? 236 : 206, heat: t };
      }

      case 'diplomacy': {
        if (isPlayer) return { primary: theme.player, opacity: 238, heat: 1 };
        if (isWar) return { primary: theme.enemy, opacity: 232, heat: 1 };
        if (this._allyCodes.has(owner)) return { primary: theme.ally, opacity: 226, heat: 0.8 };
        const relation = Number(state.relation);
        const t = Number.isFinite(relation) ? clamp01((relation + 100) / 200) : 0.5;
        const color = gradient([theme.relationBad, theme.relationMid, theme.relationGood], t);
        return { primary: color, opacity: 200, heat: t };
      }

      case 'development': {
        const raw = state.cluster_id ?? province.cluster_id ?? 0;
        const id = Number.parseInt(raw, 10);
        const palette = theme.clusters && theme.clusters.length ? theme.clusters : DEFAULT_CLUSTERS;
        const color = palette[(Number.isFinite(id) ? Math.abs(id) : 0) % palette.length];
        return { primary: color, opacity: isPlayer ? 232 : 200, heat: 0.5 };
      }

      case 'anomaly': {
        const anomaly = Boolean(state.is_anomaly);
        const score = Number(state.gmm_score);
        const threshold = Number(state.gmm_threshold);
        const near = !anomaly
          && Number.isFinite(score)
          && Number.isFinite(threshold)
          && Math.abs(threshold) > 1e-9
          && Math.abs(score - threshold) < Math.abs(threshold) * 0.12;
        const color = anomaly ? theme.riskHigh : near ? theme.riskMid : theme.riskLow;
        const heat = anomaly ? 1 : near ? 0.6 : 0.15;
        return { primary: color, opacity: anomaly ? 236 : 196, heat };
      }

      case 'political':
      default: {
        let color = baseColor;
        if (isPlayer) color = brighten(color, 0.14);
        else if (isBackground) color = desaturate(color, 0.28);
        const opacity = isPlayer ? 238 : isBackground ? 152 : 208;
        return { primary: color, opacity, heat: isWar ? 1 : 0 };
      }
    }
  }

  dispose() {
    this.texture?.dispose?.();
    this.texture = null;
  }
}

export default ProvinceLut;
