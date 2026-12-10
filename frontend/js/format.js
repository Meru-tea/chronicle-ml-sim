/**
 * format.js — 纯函数：数值 / 年份 / 物理量 / 风险档位的统一格式化。
 *
 * 所有显示层只从这里取格式，禁止各面板自行拼数字字符串，
 * 以保证四时代、五个图层、六个接口的读数风格一致。
 */

export const METRIC_KEYS = Object.freeze(['economy', 'military', 'society', 'diplomacy']);

export const METRIC_FALLBACK_TITLES = Object.freeze({
  economy: '经济',
  military: '军事',
  society: '社会',
  diplomacy: '外交',
});

export function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

export function num(value, fallback = NaN) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

/** 风险类数值统一成 0–1。个别接口可能下发 0–100 的百分数。 */
export function riskUnit(value) {
  if (value && typeof value === 'object') {
    return riskUnit(value.war_risk ?? value.risk ?? value.probability ?? value.value);
  }
  const n = num(value, 0);
  if (!Number.isFinite(n)) return 0;
  return clamp(n > 1.0001 && n <= 100 ? n / 100 : n, 0, 1);
}

export function riskPercent(value) {
  return Math.round(riskUnit(value) * 1000) / 10;
}

export function riskText(value) {
  if (value === null || value === undefined || value === '') return '—';
  return `${riskPercent(value).toFixed(1)}%`;
}

/** 风险（开战 / 危机）共用的三档配色类。 */
export function riskTone(value) {
  const pct = riskPercent(value);
  if (pct >= 65) return 'is-bad';
  if (pct >= 35) return 'is-warn';
  return 'is-good';
}

/**
 * 风险语义：era3 的模型输出是「开战风险」，其余剧本是「危机风险」。
 * 优先读配置下发的 risk_semantics；旧接口未下发时按 era id / skin / 起始年回退。
 */
export function riskTerm(eraMeta) {
  const semantic = eraMeta?.risk_semantics
    || eraMeta?.riskSemantics
    || (riskEraId(eraMeta) === 'era3' ? 'war_onset' : 'crisis');
  return semantic === 'war_onset' ? '开战风险' : '危机风险';
}

function riskEraId(eraMeta) {
  if (!eraMeta || typeof eraMeta !== 'object') return '';
  const ids = [eraMeta.era_id, eraMeta.eraId, eraMeta.skin];
  for (const raw of ids) {
    const match = String(raw ?? '').toLowerCase().match(/era\s*([1-4])/);
    if (match) return `era${match[1]}`;
  }
  const start = num(eraMeta.start_year, NaN);
  if (Number.isFinite(start) && start >= 1905 && start <= 1918) return 'era3';
  return '';
}

export function fixed(value, digits = 1) {
  const n = num(value, NaN);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}

export function signed(value, digits = 1) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '—';
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
}

/** 短年份：公元前不带「年」字，用于紧凑时间轴与折线横轴。 */
export function yearShort(value) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '—';
  return n < 0 ? `前${Math.abs(n)}` : String(n);
}

/** 完整年份：公元前年份用「公元前」全称。 */
export function yearFull(value) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '—';
  return n < 0 ? `公元前${Math.abs(n)}年` : `${n}年`;
}

export function yearRange(start, end) {
  const a = num(start, NaN);
  const b = num(end, NaN);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return '年代待载';
  return `${yearShort(a)} – ${yearShort(b)}`;
}

/** 指标内部评分（0–100）→ 时代物理量（塔兰特 / 艘 / % / 指数…）。 */
export function physicalValue(spec, score) {
  const min = num(spec?.physical_min, 0);
  const max = num(spec?.physical_max, 100);
  const s = clamp(num(score, 0), 0, 100);
  return min + (max - min) * (s / 100);
}

export function formatPhysical(spec, value) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '—';
  const precision = Number.isInteger(spec?.precision) ? spec.precision : 0;
  const text = n.toFixed(precision);
  const unit = spec?.unit || '';
  const sign = spec?.signed === true && n > 0 ? '+' : '';
  return `${sign}${text}${unit ? ` ${unit}` : ''}`;
}

export function formatScore(value) {
  const n = num(value, NaN);
  return Number.isFinite(n) ? n.toFixed(1) : '—';
}

/** metric_specs.tiers → { label, tone }；缺 tiers 时按 0–100 四档兜底。 */
export function metricTier(spec, score) {
  const tiers = Array.isArray(spec?.tiers) ? spec.tiers : [];
  const s = clamp(num(score, 0), 0, 100);
  for (const tier of tiers) {
    const max = num(tier?.max, NaN);
    if (Number.isFinite(max) && s <= max) {
      return { label: String(tier.label ?? ''), tone: String(tier.tone ?? 'ok') };
    }
  }
  const last = tiers[tiers.length - 1];
  if (last) return { label: String(last.label ?? ''), tone: String(last.tone ?? 'ok') };
  if (s >= 75) return { label: '稳固', tone: 'ok' };
  if (s >= 50) return { label: '告急', tone: 'warning' };
  if (s >= 25) return { label: '吃紧', tone: 'warning' };
  return { label: '危急', tone: 'danger' };
}

/** 变化量三态：上升 / 下降 / 持平。 */
export function deltaTone(value) {
  const n = num(value, 0);
  if (n > 0.05) return 'up';
  if (n < -0.05) return 'down';
  return 'flat';
}

export function deltaArrow(value) {
  const tone = deltaTone(value);
  return tone === 'up' ? '▲' : tone === 'down' ? '▼' : '◆';
}

export function deltaText(value, digits = 1) {
  const n = num(value, 0);
  return `${deltaArrow(n)} ${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
}

/** 0–100 归一化：关系值（-100…100）→ 0–100 宽度。 */
export function relationPercent(relation) {
  return clamp((num(relation, 0) + 100) / 2, 0, 100);
}

/** 关系值 → 后端 RELATION_BANDS 同款中文档位。 */
export function relationBand(relation) {
  const r = num(relation, 0);
  if (r >= 60) return '同盟';
  if (r >= 25) return '友好';
  if (r >= -10) return '中立';
  if (r >= -40) return '紧张';
  return '敌对';
}

/** 影响 chip / 详卡的正负着色类。 */
export function effectTone(value) {
  const n = num(value, 0);
  if (n > 0) return 'up';
  if (n < 0) return 'down';
  return 'flat';
}

export function debounce(fn, wait = 200) {
  let timer = null;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      fn(...args);
    }, wait);
  };
  wrapped.cancel = () => {
    clearTimeout(timer);
    timer = null;
  };
  return wrapped;
}

export function throttle(fn, wait = 120) {
  let last = 0;
  let timer = null;
  return (...args) => {
    const now = Date.now();
    const gap = now - last;
    if (gap >= wait) {
      last = now;
      fn(...args);
      return;
    }
    if (timer) return;
    timer = setTimeout(() => {
      timer = null;
      last = Date.now();
      fn(...args);
    }, wait - gap);
  };
}
