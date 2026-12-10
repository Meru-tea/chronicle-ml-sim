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
export function riskSemantic(eraMeta) {
  return eraMeta?.risk_semantics
    || eraMeta?.riskSemantics
    || (riskEraId(eraMeta) === 'era3' ? 'war_onset' : 'crisis');
}

export function riskTerm(eraMeta) {
  return riskSemantic(eraMeta) === 'war_onset' ? '开战风险' : '危机风险';
}

/** risk_channels 中单个通道 → { value, source }；兼容裸数字与 { probability, source }。 */
function channelValue(raw, fallbackSource = '') {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'object') {
    const value = raw.value ?? raw.probability ?? raw.risk ?? raw.war_risk ?? raw.score ?? raw.p;
    if (value === null || value === undefined) return null;
    const source = String(raw.source ?? raw.method ?? raw.channel ?? fallbackSource ?? '').toLowerCase();
    return { value, source };
  }
  return { value: raw, source: String(fallbackSource ?? '').toLowerCase() };
}

/**
 * 读取 preview / xray / map_states[code] 上的双风险通道。
 * 后端新增 risk_channels 前返回 null 通道，调用方回退旧的 war_risk。
 */
export function riskChannelsOf(holder) {
  const src = holder && typeof holder === 'object' ? holder : {};
  const channels = src.risk_channels && typeof src.risk_channels === 'object' && !Array.isArray(src.risk_channels)
    ? src.risk_channels
    : null;
  const warOnset = channelValue(
    src.war_onset_risk ?? channels?.war_onset_risk ?? channels?.war_onset ?? channels?.warOnset,
    src.war_onset_source ?? channels?.war_onset_source
      ?? channels?.sources?.war_onset ?? channels?.sources?.war_onset_risk ?? '',
  );
  const crisis = channelValue(
    src.crisis_risk ?? channels?.crisis_risk ?? channels?.crisis ?? channels?.crisisRisk,
    src.crisis_source ?? channels?.crisis_source
      ?? channels?.sources?.crisis ?? channels?.sources?.crisis_risk ?? '',
  );
  return { warOnset, crisis };
}

/** 按时代语义选择主风险通道；无 risk_channels 时回退 war_risk。 */
export function primaryRisk(holder, eraMeta) {
  const semantic = riskSemantic(eraMeta);
  const channels = riskChannelsOf(holder);
  const chosen = semantic === 'war_onset' ? channels.warOnset : channels.crisis;
  if (chosen) {
    return { value: chosen.value, source: chosen.source, semantic, term: riskTerm(eraMeta) };
  }
  const fallback = holder?.war_risk ?? channels.warOnset?.value ?? channels.crisis?.value;
  return { value: fallback, source: null, semantic, term: riskTerm(eraMeta) };
}

/** 规则先验的开战估算：仅当 war_onset 通道显式标注 source=rules 时返回。 */
export function ruleWarOnset(holder, sourceHolder = null) {
  const { warOnset } = riskChannelsOf(holder);
  if (!warOnset) return null;
  let source = String(warOnset.source || '');
  if (!source && sourceHolder) {
    source = String(riskChannelsOf(sourceHolder).warOnset?.source || '');
  }
  return /rule|规则|heuristic|prior/.test(source) ? { ...warOnset, source } : null;
}

function readWarOutcomeTrusted(source) {
  if (!source || typeof source !== 'object') return null;
  if (typeof source.war_outcome_trusted === 'boolean') return source.war_outcome_trusted;
  if (source.model_status && typeof source.model_status === 'object'
    && typeof source.model_status.war_outcome_trusted === 'boolean') {
    return source.model_status.war_outcome_trusted;
  }
  return null;
}

function catalogEntryFor(erasCatalog, eraMeta) {
  if (!Array.isArray(erasCatalog)) return null;
  const ids = [eraMeta?.era_id, eraMeta?.eraId, eraMeta?.skin].filter(Boolean).map((v) => String(v));
  if (!ids.length) return null;
  return erasCatalog.find((entry) => {
    if (!entry || typeof entry !== 'object') return false;
    return ids.includes(String(entry.era_id ?? ''))
      || ids.includes(String(entry.skin ?? ''))
      || String(entry.era_id ?? '').startsWith(`${ids[0].slice(0, 4)}`);
  }) || null;
}

/** 兼容 /api/models/guide 的 model_status（按 era_id 分桶）与单时代扁平 metadata。 */
export function modelStatusFor(modelStatus, eraMeta = null) {
  if (!modelStatus || typeof modelStatus !== 'object') return null;
  if (typeof modelStatus.model_status === 'string' || modelStatus.era_id !== undefined) return modelStatus;
  const keys = [eraMeta?.era_id, eraMeta?.skin, eraMeta?.eraId, riskEraId(eraMeta)]
    .filter(Boolean)
    .map((key) => String(key));
  for (const key of keys) {
    const hit = modelStatus[key];
    if (hit && typeof hit === 'object') return hit;
  }
  const fallbackKey = Object.keys(modelStatus).find((key) => /^era[1-4](_[a-z]+)?$/i.test(key));
  return fallbackKey && modelStatus[fallbackKey] && typeof modelStatus[fallbackKey] === 'object'
    ? modelStatus[fallbackKey]
    : modelStatus;
}

/**
 * 战争胜负模型是否可信：读 model_status.war_outcome_trusted，其次 era_meta，
 * 再回退 eras_catalog 条目。返回 null 表示旧接口未下发（保持现有文案）。
 */
export function warOutcomeTrust(eraMeta, modelStatus = null, erasCatalog = null) {
  const scoped = modelStatusFor(modelStatus, eraMeta) || modelStatus;
  const direct = readWarOutcomeTrusted(scoped) ?? readWarOutcomeTrusted(eraMeta);
  if (direct !== null) return direct;
  return readWarOutcomeTrusted(catalogEntryFor(erasCatalog, eraMeta));
}

/** 胜负模型展示名：不可信时只称「先验估算」，禁止再冒称 RBF SVM 决算。 */
export function warOutcomeLabel(trusted, fallback = 'RBF SVM') {
  return trusted === false ? '先验估算' : fallback;
}

/* ---------------------------------------------------------- 宏观可靠性 */

const MACRO_METRIC_ALIASES = {
  economy: 'economy',
  economic: 'economy',
  military: 'military',
  society: 'society',
  social: 'society',
  diplomacy: 'diplomacy',
  diplomatic: 'diplomacy',
};

function macroMetricKey(raw) {
  const text = String(raw ?? '').trim().toLowerCase()
    .replace(/^(test|val|validation|train)_/, '')
    .replace(/_(r2|r_squared|score|accuracy)$/, '');
  return MACRO_METRIC_ALIASES[text] || '';
}

function isNegativeR2(value) {
  const n = num(value, NaN);
  return Number.isFinite(n) && n < 0;
}

/**
 * model_status.macro_reliability → 不可靠指标键列表。
 * 兼容 `{ economy: { r2: -1.0, reliable: false } }`、`{ unreliable_metrics: [...] }`
 * 与按 era 嵌套的对象；无法解析时返回空列表。
 */
export function unreliableMacroMetrics(raw, eraMeta = null) {
  let value = raw;
  if (!value || typeof value !== 'object') return [];
  const eraId = riskEraId(eraMeta);
  const eraKeys = [eraMeta?.era_id, eraMeta?.skin, eraMeta?.eraId, eraId]
    .filter(Boolean)
    .map((key) => String(key));
  const eraHit = eraKeys.map((key) => value[key]).find((item) => item && typeof item === 'object');
  if (eraHit) value = eraHit;
  else if (value.eras && typeof value.eras === 'object') {
    const hit = eraKeys.map((key) => value.eras[key]).find((item) => item && typeof item === 'object');
    if (hit) value = hit;
    else return [];
  } else if (Object.keys(value).some((key) => /^era[1-4](_[a-z]+)?$/i.test(key))) {
    return []; // 按时代分桶但当前时代未命中：不猜测其它时代的可靠性
  }

  const found = new Set();
  const visit = (node, depth = 0) => {
    if (!node || depth > 5) return;
    if (Array.isArray(node)) {
      for (const item of node) {
        if (typeof item === 'string') {
          const key = macroMetricKey(item);
          if (key) found.add(key);
        } else {
          visit(item, depth + 1);
        }
      }
      return;
    }
    if (typeof node !== 'object') return;
    for (const [key, entry] of Object.entries(node)) {
      const metric = macroMetricKey(key);
      if (metric) {
        if (entry === false) {
          found.add(metric);
        } else if (typeof entry === 'number') {
          if (entry < 0) found.add(metric);
        } else if (entry && typeof entry === 'object') {
          const reliable = entry.reliable ?? entry.is_reliable ?? entry.ok;
          const fallback = entry.fallback ?? entry.fallback_to_mean ?? entry.degraded;
          const r2 = entry.r2 ?? entry.r_squared ?? entry.test_r2 ?? entry.r2_score ?? entry.score;
          if (reliable === false || fallback === true || isNegativeR2(r2)) found.add(metric);
        }
        continue;
      }
      if (/^(unreliable|unreliable_metrics|weak_metrics|fallback_metrics|degraded_metrics)$/i.test(key)) {
        visit(entry, depth + 1);
      } else if (/^(metrics|per_metric|details|by_metric|scores)$/i.test(key) || /^era[1-4]$/i.test(key)) {
        visit(entry, depth + 1);
      }
    }
  };
  visit(value);
  return [...found];
}

/** 紧凑可靠性提示；无不可靠指标时返回空串。 */
export function macroReliabilityNote(raw, eraMeta = null) {
  const metrics = unreliableMacroMetrics(raw, eraMeta);
  if (!metrics.length) return '';
  const labels = metrics.map((key) => METRIC_FALLBACK_TITLES[key] || key).join('、');
  return `${labels} 弱于均值基线，已回退`;
}

/* ---------------------------------------------------------- 异常宽限 */

/** 开局校准期：GMM 判定异常但本轮未施加惩罚。 */
export function anomalyGraceActive(preview) {
  return preview?.anomaly_penalty_applied === false && Boolean(preview?.is_anomaly);
}

export const ANOMALY_GRACE_TEXT = '开局校准期：本轮不施加异常惩罚';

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
