/**
 * hud/military_summary.js — 稳定度四维影响 + 综合军力 / 人力构成（Milestone 4A）。
 *
 * 纯视图 / 计算辅助模块：公式与 backend/stability.py、backend/military.py 逐项对齐：
 * - 稳定度：7 档位、四时代 α 漂移系数 `α_era,m · s`（s < 0 惩罚放大 1.25×）、
 *   正向政策乘数 `max(0.5, 1 + (α/8) · s)`、档位宏观乘数 pos_mult / neg_mult；
 * - 综合战力：`CP = A^0.85 · (0.55+0.45·disc) · (0.70+0.30·tech/100)
 *   · (0.65+0.35·sup) · (0.60+0.40·(M/(M+25)))`，A 截断 [0.5, 300]；
 * - CINC 压缩：`clamp(0.02 + 0.28 · CP/(CP+k), 0.02, 0.30)`；
 * - 外交声誉修正：`Δ_rep = +0.35 × (rep − 50)`。
 *
 * 所有渲染函数只返回 HTML 字符串，不直接触碰 DOM，供顶栏 / 内政面板 /
 * 战时司令部各自择时挂载。
 */

import { escapeHtml, num, clamp } from '../format.js';
import { store, metricSpec } from '../state.js';

/* ================================================================ 常量 */

/** 各剧本四维直接漂移系数 α（与 backend/stability.py::ERA_STABILITY_ALPHA 对齐）。 */
export const ERA_STABILITY_ALPHA = Object.freeze({
  era1_ancient: Object.freeze({ economy: 0.35, military: 0.20, society: 0.45, diplomacy: 0.30 }),
  era2_renaissance: Object.freeze({ economy: 0.40, military: 0.15, society: 0.50, diplomacy: 0.45 }),
  era3_imperial: Object.freeze({ economy: 0.30, military: 0.25, society: 0.55, diplomacy: 0.35 }),
  era4_modern: Object.freeze({ economy: 0.45, military: 0.30, society: 0.40, diplomacy: 0.50 }),
});

/** 与 backend/stability.py 完全一致的 7 档位（按升序，max 为区间上限）。 */
export const STABILITY_TIERS = Object.freeze([
  Object.freeze({ id: 'collapse_edge', label: '崩溃边缘', max: -2.5, pos_mult: 1.0, neg_mult: 1.35, regime_meter_drift: -1.0, unlock_extra_decree: false }),
  Object.freeze({ id: 'turbulent', label: '动荡', max: -1.5, pos_mult: 1.0, neg_mult: 1.25, regime_meter_drift: 0.0, unlock_extra_decree: false }),
  Object.freeze({ id: 'unstable', label: '不稳', max: -0.5, pos_mult: 1.0, neg_mult: 1.1, regime_meter_drift: 0.0, unlock_extra_decree: false }),
  Object.freeze({ id: 'normal', label: '常态', max: 0.5, pos_mult: 1.0, neg_mult: 1.0, regime_meter_drift: 0.0, unlock_extra_decree: false }),
  Object.freeze({ id: 'solid', label: '稳固', max: 1.5, pos_mult: 1.08, neg_mult: 1.0, regime_meter_drift: 0.0, unlock_extra_decree: false }),
  Object.freeze({ id: 'prosperous', label: '兴盛', max: 2.5, pos_mult: 1.15, neg_mult: 1.0, regime_meter_drift: 0.0, unlock_extra_decree: false }),
  Object.freeze({ id: 'golden_age', label: '黄金时代', max: 3.0, pos_mult: 1.2, neg_mult: 1.0, regime_meter_drift: 0.0, unlock_extra_decree: true }),
]);

/** 与 backend/military.py 对齐的战力常量。 */
const MANPOWER_K = 25.0;
const CP_ARMY_FLOOR = 0.5;
const CP_ARMY_CAP = 300.0;
const CINC_FLOOR = 0.02;
const CINC_SPAN = 0.28;
const CINC_CAP = 0.30;

const METRIC_KEYS_LOCAL = ['economy', 'military', 'society', 'diplomacy'];
const METRIC_FALLBACK_TITLES = { economy: '经济', military: '军事', society: '社会', diplomacy: '外交' };

/** 外交声誉对行动成功率的修正系数（每点偏离 50 声誉 +0.35%）。 */
export const REPUTATION_COEF = 0.35;

/* ================================================================ 工具 */

function round4(value) {
  return Math.round(value * 10000) / 10000;
}

function round6(value) {
  return Math.round(value * 1000000) / 1000000;
}

function signed(value, digits = 1) {
  const n = num(value, 0);
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
}

function alphaMapFor(eraId) {
  const key = String(eraId || '');
  if (ERA_STABILITY_ALPHA[key]) return ERA_STABILITY_ALPHA[key];
  const hit = Object.keys(ERA_STABILITY_ALPHA).find((item) => key.startsWith(item.slice(0, 4)));
  return hit ? ERA_STABILITY_ALPHA[hit] : ERA_STABILITY_ALPHA.era3_imperial;
}

/** 稳定度 → 档位字典（与 backend::stability_tier 一致，含索引便于配色）。 */
export function stabilityTierFor(s) {
  const value = clamp(num(s, 0), -3, 3);
  const index = STABILITY_TIERS.findIndex((tier) => value <= tier.max);
  const resolved = index >= 0 ? index : STABILITY_TIERS.length - 1;
  return { ...STABILITY_TIERS[resolved], index: resolved };
}

/** 稳定度 → 前端 0–100 投影分（与 backend::stability_to_score 一致）。 */
export function stabilityToScore(s) {
  return round4(clamp(50 + 16.667 * num(s, 0), 0, 100));
}

/* ====================================================== 稳定度四维影响 */

/**
 * 计算稳定度对四维指标的实时影响。
 *
 * @param {string} eraId 剧本 era_id（era1_ancient …）
 * @param {number} stability 持久化稳定度 s ∈ [-3, 3]
 * @param {object|null} backendEffects 后端下发的 stability_effects（可选）。
 *   认得的键：drifts / metric_drifts（四维漂移）、pos_multipliers / pos_mults
 *   （四维政策乘数）、pos_mult / neg_mult / regime_meter_drift / unlock_extra_decree。
 *   缺失的子项一律回退到本地公式精确计算。
 * @returns {{ drifts, posMultipliers, tier, tierIndex, posMult, negMult,
 *             regimeMeterDrift, unlockExtraDecree, score }}
 */
export function computeStabilityEffects(eraId, stability, backendEffects = null) {
  const s = clamp(num(stability, 0), -3, 3);
  const alphaMap = alphaMapFor(eraId);
  const signFactor = s < 0 ? 1.25 : 1.0;
  const tier = stabilityTierFor(s);
  const score = stabilityToScore(s);

  const backend = backendEffects && typeof backendEffects === 'object' ? backendEffects : null;
  const backendDrifts = backend?.drifts || backend?.metric_drifts || null;
  const backendPosMults = backend?.pos_multipliers || backend?.pos_mults || backend?.positive_multipliers || null;

  const drifts = {};
  const posMultipliers = {};
  for (const metric of METRIC_KEYS_LOCAL) {
    const alpha = num(alphaMap[metric], 0);
    const localDrift = alpha * s * signFactor;
    const localPos = Math.max(0.5, 1 + (alpha / 8) * s);
    drifts[metric] = backendDrifts && Number.isFinite(num(backendDrifts[metric], NaN))
      ? num(backendDrifts[metric], localDrift)
      : round4(localDrift);
    posMultipliers[metric] = backendPosMults && Number.isFinite(num(backendPosMults[metric], NaN))
      ? num(backendPosMults[metric], localPos)
      : round6(localPos);
  }

  return {
    drifts,
    posMultipliers,
    tier,
    tierIndex: tier.index,
    posMult: num(backend?.pos_mult, tier.pos_mult),
    negMult: num(backend?.neg_mult, tier.neg_mult),
    regimeMeterDrift: num(backend?.regime_meter_drift, tier.regime_meter_drift),
    unlockExtraDecree: backend?.unlock_extra_decree !== undefined
      ? Boolean(backend.unlock_extra_decree)
      : tier.unlock_extra_decree,
    score,
  };
}

/* ============================================================ 渲染辅助 */

function metricTitle(key) {
  const spec = metricSpec(key);
  return String(spec?.title || METRIC_FALLBACK_TITLES[key] || key);
}

/** 档位 → 紧凑胶囊配色类（崩溃 → 金色时代 六段渐变色标）。 */
function tierToneClass(tierIndex) {
  if (tierIndex <= 0) return 'is-stab-collapse';
  if (tierIndex === 1) return 'is-stab-turbulent';
  if (tierIndex === 2) return 'is-stab-unstable';
  if (tierIndex === 3) return 'is-stab-normal';
  if (tierIndex === 4) return 'is-stab-solid';
  if (tierIndex === 5) return 'is-stab-prosperous';
  return 'is-stab-golden';
}

/**
 * 顶栏常驻稳定度胶囊：档位色标 + 带符号数值（如 +1.2）+ 档位名。
 * 供 #topbar 渲染；配合 data-stability-pill 可挂四维影响浮卡。
 */
export function renderStabilityBadgeHtml(game = store.game) {
  const s = clamp(num(game?.stability, 0), -3, 3);
  const tier = stabilityTierFor(s);
  const tone = tierToneClass(tier.index);
  return `
    <button type="button" id="topbar-stability-pill" class="topbar-stability-pill ${tone}"
            data-stability-pill="1" data-tier-index="${tier.index}"
            aria-label="国家稳定度 ${signed(s)}，${escapeHtml(tier.label)}"
            title="点击查看稳定度对四大指标的实时影响">
      <span class="tsp-dot" aria-hidden="true"></span>
      <span class="tsp-label">稳定</span>
      <strong class="tsp-value">${signed(s)}</strong>
      <span class="tsp-tier">${escapeHtml(tier.label)}</span>
    </button>`;
}

/**
 * 稳定度完整详卡：四维指标实时漂移 + 政策乘数 + 档位宏观效果，
 * 附带 data-jump-stability-policy 按钮（「前往内政调节稳定度」）。
 */
export function renderStabilityTooltipHtml(game = store.game) {
  const s = clamp(num(game?.stability, 0), -3, 3);
  const effects = computeStabilityEffects(game?.eraId, s, game?.stabilityEffects || null);
  const tone = tierToneClass(effects.tierIndex);
  const score = effects.score;

  const rows = METRIC_KEYS_LOCAL.map((key) => {
    const drift = effects.drifts[key] || 0;
    const mult = effects.posMultipliers[key] || 1;
    const driftTone = drift > 0 ? 'is-up' : drift < 0 ? 'is-down' : 'is-flat';
    const multTone = mult > 1 ? 'is-up' : mult < 1 ? 'is-down' : 'is-flat';
    return `
      <div class="stp-row" data-metric="${escapeHtml(key)}">
        <span class="stp-metric" style="color:var(--m-${escapeHtml(key)})">${escapeHtml(metricTitle(key))}</span>
        <span class="stp-drift ${driftTone}">每回合 ${signed(drift, 2)}</span>
        <span class="stp-mult ${multTone}">政策 ×${mult.toFixed(2)}</span>
      </div>`;
  }).join('');

  const regimeNote = effects.regimeMeterDrift !== 0
    ? `<span class="stp-chip is-warn">政体计量条每回合 ${signed(effects.regimeMeterDrift, 1)}</span>`
    : '';
  const decreeNote = effects.unlockExtraDecree
    ? '<span class="stp-chip is-good">黄金时代：额外政体决议额度已解锁</span>'
    : '';

  return `
    <div class="stability-tip ${tone}" role="tooltip">
      <div class="stp-head">
        <span class="stp-title">国家稳定度</span>
        <strong class="stp-value ${tone}">${signed(s)}</strong>
        <span class="stp-tier">${escapeHtml(effects.tier.label)} · 评分 ${score.toFixed(1)} / 100</span>
      </div>
      <div class="stp-sub">对四大关键指标的实时影响（负稳定度惩罚放大 1.25 倍）</div>
      <div class="stp-grid">${rows}</div>
      <div class="stp-macro">
        <span class="stp-chip">正向政策收益 ×${effects.posMult.toFixed(2)}</span>
        <span class="stp-chip">负面 / 危机效果 ×${effects.negMult.toFixed(2)}</span>
        ${regimeNote}${decreeNote}
      </div>
      <button type="button" class="stp-jump" data-jump-stability-policy="1">前往内政调节稳定度</button>
    </div>`;
}

/* ================================================================ 军力 */

/**
 * backend/military.py::combat_power 的前端精确镜像。
 * `CP = A^0.85 · (0.55+0.45·disc) · (0.70+0.30·tech/100) · (0.65+0.35·sup)
 *   · (0.60+0.40·(M/(M+25)))`；A 截断 [0.5, 300]，disc / sup ∈ [0,1]，tech ∈ [0,100]。
 *
 * @param {object} country 国家条目（game.countries 的一项）
 * @returns {number} 综合战力 CP
 */
export function computeMilitaryPower(country) {
  const c = country && typeof country === 'object' ? country : {};
  const standingArmy = clamp(num(c.standing_army, 0), 0, Infinity) || 0;
  const manpowerPool = Math.max(0, num(c.manpower_pool, 0));
  const disciplineRaw = num(c.discipline, 0.55);
  const discipline = clamp(disciplineRaw > 1 ? disciplineRaw / 100 : disciplineRaw, 0, 1);
  const tech = clamp(num(c.technology, 50), 0, 100);
  const supplyRaw = num(c.supply, num(c.supply_ratio, 0.85));
  const supply = clamp(supplyRaw > 1 ? supplyRaw / 100 : supplyRaw, 0, 1);
  const k = MANPOWER_K;
  const u = manpowerPool / (manpowerPool + k);
  const army = clamp(standingArmy, CP_ARMY_FLOOR, CP_ARMY_CAP);
  return (
    (army ** 0.85)
    * (0.55 + 0.45 * discipline)
    * (0.70 + 0.30 * tech / 100)
    * (0.65 + 0.35 * supply)
    * (0.60 + 0.40 * u)
  );
}

/** backend/military.py::strength_to_cinc 的前端镜像。 */
export function strengthToCinc(cp) {
  const cpPos = Math.max(0, num(cp, 0));
  return clamp(CINC_FLOOR + CINC_SPAN * (cpPos / (cpPos + 1)), CINC_FLOOR, CINC_CAP);
}

/**
 * 综合军力 / 人力构成卡片：人力池（千人）、常备军、训练度、士气、科技、
 * 综合战力 CP 与 CINC 份额，附 CP 构成分解条。可嵌入内政面板、
 * 顶栏军事指标详卡与战时司令部。
 */
export function renderMilitaryOverviewHtml(game = store.game) {
  const code = String(game?.playerCode || '').toUpperCase();
  const country = game?.countries?.[code] || {};
  const manpowerPool = Math.max(0, num(country.manpower_pool, 0));
  const standingArmy = Math.max(0, num(country.standing_army, 0));
  const disciplineRaw = num(country.discipline, 0.55);
  const discipline = clamp(disciplineRaw > 1 ? disciplineRaw / 100 : disciplineRaw, 0, 1);
  const moraleRaw = num(country.morale, 0.65);
  const morale = clamp(moraleRaw > 1 ? moraleRaw / 100 : moraleRaw, 0, 1);
  const tech = clamp(num(country.technology, 50), 0, 100);
  const supply = clamp(num(country.supply, num(country.supply_ratio, 0.85)) > 1
    ? num(country.supply, num(country.supply_ratio, 0.85)) / 100
    : num(country.supply, num(country.supply_ratio, 0.85)), 0, 1);

  const cp = computeMilitaryPower(country);
  const cinc = num(country.cinc, NaN);
  const cincShare = Number.isFinite(cinc) ? cinc : strengthToCinc(cp);

  /* CP 构成分解：把公式五因子各自折算成 0–100 相对贡献（对满分因子归一化） */
  const army = clamp(standingArmy, CP_ARMY_FLOOR, CP_ARMY_CAP);
  const u = manpowerPool / (manpowerPool + MANPOWER_K);
  const factors = [
    { key: 'army', label: '军备规模', value: clamp((army ** 0.85) / (CP_ARMY_CAP ** 0.85) * 100, 0, 100) },
    { key: 'discipline', label: '训练度', value: clamp((0.55 + 0.45 * discipline) / 1.0 * 100, 0, 100) },
    { key: 'tech', label: '军事科技', value: clamp((0.70 + 0.30 * tech / 100) / 1.0 * 100, 0, 100) },
    { key: 'supply', label: '补给协同', value: clamp((0.65 + 0.35 * supply) / 1.0 * 100, 0, 100) },
    { key: 'manpower', label: '人力饱和', value: clamp((0.60 + 0.40 * u) / 1.0 * 100, 0, 100) },
  ];
  const factorRows = factors.map((factor) => `
    <div class="mpc-factor" data-factor="${escapeHtml(factor.key)}">
      <span class="mpc-factor-label">${escapeHtml(factor.label)}</span>
      <span class="mpc-factor-bar"><i style="width:${factor.value.toFixed(1)}%"></i></span>
      <span class="mpc-factor-val">${factor.value.toFixed(0)}</span>
    </div>`).join('');

  return `
    <article class="mil-power-card" data-country-code="${escapeHtml(code)}">
      <header class="mpc-head">
        <span class="mpc-title">综合军力与人力构成</span>
        <span class="mpc-cp" title="多维战力：规模 × 训练 × 科技 × 补给 × 人力饱和">
          CP <strong>${cp.toFixed(2)}</strong>
        </span>
      </header>
      <div class="mpc-grid">
        <div class="mpc-cell">
          <span class="mpc-label">战争人力池</span>
          <strong class="mpc-value">${manpowerPool.toFixed(1)}<em>千人</em></strong>
        </div>
        <div class="mpc-cell">
          <span class="mpc-label">常备军</span>
          <strong class="mpc-value">${standingArmy.toFixed(1)}</strong>
        </div>
        <div class="mpc-cell">
          <span class="mpc-label">训练度</span>
          <strong class="mpc-value">${(discipline * 100).toFixed(0)}<em>%</em></strong>
        </div>
        <div class="mpc-cell">
          <span class="mpc-label">士气</span>
          <strong class="mpc-value">${(morale * 100).toFixed(0)}<em>%</em></strong>
        </div>
        <div class="mpc-cell">
          <span class="mpc-label">军事科技</span>
          <strong class="mpc-value">${tech.toFixed(1)}</strong>
        </div>
        <div class="mpc-cell">
          <span class="mpc-label">CINC 份额</span>
          <strong class="mpc-value">${(cincShare * 100).toFixed(1)}<em>%</em></strong>
        </div>
      </div>
      <div class="mpc-factors">
        <div class="mpc-factors-title">战力构成分解</div>
        ${factorRows}
      </div>
<div class="mpc-note">CP = 常备军<sup>0.85</sup> × 训练 × 科技 × 补给 × 人力饱和（人力池按 M/(M+25) 封顶，避免无限堆叠）</div>
    </article>`;
}

/* ================================================================ 声誉 */

/**
 * 外交声誉统一渲染：0–100 数值 + 行动成功率修正 Δ_rep = +0.35 × (rep − 50)。
 * compact = true 时输出单行胶囊（用于外交卡头部），false 时输出完整横幅。
 */
export function renderReputationPillHtml(reputation, compact = false) {
  const rep = clamp(Math.round(num(reputation, 50)), 0, 100);
  const delta = round4(REPUTATION_COEF * (rep - 50));
  const tone = rep >= 70 ? 'is-good' : rep >= 40 ? 'is-warn' : 'is-bad';
  const label = rep >= 70 ? '威望崇隆' : rep >= 40 ? '声望平稳' : '声誉受损';
  const deltaText = `${delta > 0 ? '+' : ''}${delta.toFixed(1)}%`;

  if (compact) {
    return `
      <span class="rep-banner is-compact ${tone}" title="外交声誉 ${rep} / 100 · 行动成功率修正 ${deltaText}">
        <span class="rep-label">声誉</span>
        <strong class="rep-value">${rep}</strong>
        <span class="rep-mod-tag ${tone}">${deltaText}</span>
      </span>`;
  }
  return `
    <div class="rep-banner ${tone}" role="status" aria-label="外交声誉 ${rep}">
      <div class="rep-head">
        <span class="rep-label">外交声誉</span>
        <strong class="rep-value">${rep}<em> / 100</em></strong>
        <span class="rep-mod-tag ${tone}" title="Δ_rep = +0.35 × (声誉 − 50)">行动成功率 ${deltaText}</span>
        <span class="rep-tier">${escapeHtml(label)}</span>
      </div>
      <div class="rep-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${rep}">
        <i class="rep-fill" style="width:${rep}%"></i>
        <i class="rep-midline" style="left:50%" title="50 声誉中性线"></i>
      </div>
      <p class="rep-note">声誉影响盟友号召成功率、条约接受度与包围网氛围（每偏离 50 点 ±0.35% 成功率）</p>
    </div>`;
}
