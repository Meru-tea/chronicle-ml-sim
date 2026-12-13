/**
 * hud/xray.js — 算法透视坞。
 *
 * 契约决定的硬约束（不可混淆）：
 *  - POST /api/turn/preview 接受 sliders，返回 cabinet_predictions / stacking_consensus /
 *    gmm_anomaly_score / bayes_crisis_prob —— 这四项随政策条实时变化；
 *  - GET /api/turn/xray 不接受 sliders，LDA / CART / kNN / 特征归因只反映「当前已结算状态」。
 * 因此本面板分左右两栏：左栏「政策推演（随政策条实时变化）」，
 * 右栏「当前局势（回合结算后更新）」。把两类数据混在一起就是错误信息。
 */

import {
  escapeHtml,
  num,
  riskPercent,
  riskText,
  riskTone,
  yearShort,
  riskChannelsOf,
  primaryRisk,
  ruleWarOnset,
  anomalyGraceActive,
  ANOMALY_GRACE_TEXT,
  macroReliabilityNote,
} from '../format.js';
import { polityName } from '../i18n.js';
import { store, subscribe } from '../state.js';
import {
  renderCabinetChart,
  renderLdaChart,
  renderGmmGauge,
  renderFeatureImportanceChart,
  resizeAllCharts,
} from '../charts.js';

/* -------------------------------------------------------------- 实时栏 */

function riskSourceLabel(source) {
  const text = String(source || '').toLowerCase();
  if (/rule|规则|heuristic|prior/.test(text)) return '规则先验';
  if (/model|模型|sklearn|bundle/.test(text)) return '模型';
  return '';
}

function renderRiskChannel(preview, xray, eraMeta) {
  const box = document.querySelector('#xray-risk-channel');
  if (!box) return;
  const holder = [preview, xray].find((item) => {
    const channels = item ? riskChannelsOf(item) : null;
    return Boolean(channels && (channels.warOnset || channels.crisis));
  }) || (preview?.war_risk !== undefined ? preview : (xray?.war_risk !== undefined ? xray : null));

  if (!holder) {
    box.hidden = true;
    box.textContent = '—';
  } else {
    const primary = primaryRisk(holder, eraMeta);
    const source = riskSourceLabel(primary.source);
    box.hidden = false;
    box.className = `xray-risk-channel ${riskTone(primary.value)}`;
    box.innerHTML = `
      <span class="xr-label">${escapeHtml(primary.term)}</span>
      <strong class="xr-value">${escapeHtml(riskText(primary.value))}</strong>
      ${source ? `<span class="xr-source">${escapeHtml(source)}</span>` : ''}`;
  }

  const secondaryEl = document.querySelector('#xray-risk-secondary');
  if (!secondaryEl) return;
  const semantic = primaryRisk(holder || {}, eraMeta).semantic;
  const secondary = semantic === 'war_onset' ? null : (ruleWarOnset(preview) || ruleWarOnset(xray));
  if (!secondary || !holder) {
    secondaryEl.hidden = true;
    secondaryEl.textContent = '';
    return;
  }
  const primaryPct = riskPercent(primaryRisk(holder, eraMeta).value);
  const secondaryPct = riskPercent(secondary.value);
  if (Math.abs(primaryPct - secondaryPct) < 0.05) {
    secondaryEl.hidden = true;
    secondaryEl.textContent = '';
    return;
  }
  secondaryEl.hidden = false;
  secondaryEl.textContent = `开战估算（规则）${secondaryPct.toFixed(1)}%`;
}

export function renderXrayLive() {
  const { preview, xray, eraMeta } = store.game;

  const cabinet = preview?.cabinet_predictions || xray?.cabinet_predictions || {};
  const consensus = preview?.stacking_consensus ?? xray?.stacking_consensus;
  renderCabinetChart('chart-cabinet', cabinet, consensus);

  const gmmScore = preview?.gmm_anomaly_score ?? xray?.gmm_anomaly_score;
  const gmmThreshold = preview?.gmm_threshold ?? xray?.gmm_threshold;
  const isAnomaly = preview?.is_anomaly ?? xray?.is_anomaly;
  const grace = anomalyGraceActive(preview);
  renderGmmGauge('chart-gmm', {
    gmm_anomaly_score: gmmScore,
    gmm_threshold: gmmThreshold,
    is_anomaly: isAnomaly,
    anomaly_penalty_applied: preview?.anomaly_penalty_applied,
    anomaly_grace: grace,
  });

  renderRiskChannel(preview, xray, eraMeta);

  const graceEl = document.querySelector('#xray-grace-note');
  if (graceEl) {
    graceEl.hidden = !grace;
    graceEl.textContent = grace ? ANOMALY_GRACE_TEXT : '';
  }

  const bayes = preview?.bayes_crisis_prob ?? xray?.bayes_crisis_prob;
  const bayesEl = document.querySelector('#bayes-readout');
  if (bayesEl) {
    bayesEl.textContent = bayes === null || bayes === undefined ? '—' : riskText(bayes);
    bayesEl.className = `bayes-readout ${bayes === null || bayes === undefined ? '' : riskTone(bayes)}`;
  }

  const noteEl = document.querySelector('#stacking-note');
  if (noteEl) {
    noteEl.textContent = bayes === null || bayes === undefined
      ? ''
      : 'GaussianNB 基于当前宏观特征估算的危机后验概率。';
  }
}

/* -------------------------------------------------------------- 局势栏 */

function rawText(value) {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs >= 1000) return value.toLocaleString('zh-CN', { maximumFractionDigits: 2 });
  if (abs >= 1) return value.toFixed(2);
  return value.toFixed(4);
}

function cartPathHtml(path, leafProbability) {
  if (!Array.isArray(path) || !path.length) return '';
  const steps = path.map((step) => {
    const feature = step.feature_cn || step.feature || '特征';
    const value = num(step.value, NaN);
    const threshold = num(step.threshold, NaN);
    const over = step.relation === '>' || step.direction === '超出';
    return `
      <li class="cart-step">
        <span class="cs-feature">${escapeHtml(feature)}</span>
        <span class="cs-value"><span class="cs-key">特征值</span> ${rawText(value)} ${escapeHtml(step.relation || '')} ${rawText(threshold)}</span>
        <span class="cs-dir${over ? '' : ' is-under'}">${escapeHtml(step.direction || (over ? '超出' : '未及'))}</span>
      </li>`;
  }).join('');
  const probability = num(leafProbability, NaN);
  const probHtml = Number.isFinite(probability)
    ? `<p class="cart-prob">模型判定概率 ${riskPercent(probability).toFixed(1)}%</p>`
    : '';
  return `<ol class="cart-path">${steps}</ol>${probHtml}`;
}

function knnReferenceHtml(range, eraMeta) {
  if (!Array.isArray(range) || range.length < 2) return '';
  const lo = num(range[0], NaN);
  const hi = num(range[1], NaN);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return '';
  const start = num(eraMeta?.start_year, NaN);
  const end = num(eraMeta?.end_year, NaN);
  const overlaps = Number.isFinite(start) && Number.isFinite(end)
    ? hi >= start && lo <= end
    : true;
  const warn = overlaps ? '' : '<span class="knn-ref-warn">参考期不含剧本期</span>';
  return `<p class="knn-ref">参考年份 ${escapeHtml(yearShort(lo))}–${escapeHtml(yearShort(hi))}${warn}</p>`;
}

function oodWarningHtml(featureOod, labels) {
  if (!featureOod?.is_ood) return '';
  const z = num(featureOod.max_abs_z, NaN);
  const top = Array.isArray(featureOod.features) && featureOod.features.length
    ? featureOod.features[0]
    : null;
  const topName = top ? (labels?.[top.feature] || top.feature) : '';
  const zText = Number.isFinite(z) ? z.toFixed(2) : '—';
  return `<p class="xray-ood-warn">模型外推：最大 |z| = ${escapeHtml(zText)}${topName ? ` · ${escapeHtml(String(topName))}` : ''}</p>`;
}

function knnHtml(matches) {
  if (!Array.isArray(matches) || !matches.length) {
    return '<p class="empty-note">暂无历史相似切片</p>';
  }
  return matches.slice(0, 3).map((match, index) => {
    const { text, translated } = polityName(match.country);
    const year = num(match.year, NaN);
    const yearText = Number.isFinite(year) ? (year < 0 ? `前${Math.abs(year)}` : String(year)) : '—';
    const distance = num(match.distance, NaN);
    return `
      <div class="knn-item">
        <span class="kn-rank">${String(index + 1).padStart(2, '0')}</span>
        <span class="kn-who${translated ? '' : ' is-untranslated'}" title="${escapeHtml(translated ? text : `${text}（暂无中文译名）`)}">${escapeHtml(text)} · ${escapeHtml(yearText)}${translated ? '' : '（暂无中文译名）'}</span>
        <span class="kn-tag">${escapeHtml(match.label || '')}${Number.isFinite(distance) ? ` d=${distance.toFixed(2)}` : ''}</span>
      </div>`;
  }).join('');
}

export function renderXrayState() {
  const { xray, eraMeta, preview } = store.game;
  const data = xray || {};
  const labels = eraMeta?.feature_labels || {};

  const macroEl = document.querySelector('#xray-macro-note');
  if (macroEl) {
    const note = macroReliabilityNote(data.model_status?.macro_reliability || data.macro_reliability, eraMeta)
      || macroReliabilityNote(preview?.model_status?.macro_reliability || preview?.macro_reliability, eraMeta);
    macroEl.hidden = !note;
    macroEl.textContent = note;
  }

  renderLdaChart('chart-lda', data.lda_projection || {});

  const verdictBox = document.querySelector('#cart-verdict');
  if (verdictBox) {
    const parts = [oodWarningHtml(data.feature_ood, labels)];
    const verdict = data.cart_verdict;
    if (!verdict) {
      parts.push('<span class="empty-note">等待模型判词…</span>');
    } else {
      const rawTextStr = typeof verdict === 'string' ? verdict : (verdict.verdict || verdict.text || '');
      const hasPath = Array.isArray(data.cart_path) && data.cart_path.length > 0;
      // 当下方已展示结构化决策路径卡片时，精简掉重复的「史官循 CART 之枝：...」长句
      const shortText = hasPath
        ? rawTextStr.replace(/史官循\s*CART\s*之枝[：:][^。！？\n]*[。；]?/g, '').trim() || rawTextStr
        : rawTextStr;
      parts.push(`<span class="cv-text">${escapeHtml(shortText)}</span>${cartPathHtml(data.cart_path, data.cart_leaf_probability)}`);
    }
    verdictBox.innerHTML = parts.join('');
  }

  const knnBox = document.querySelector('#knn-matches');
  if (knnBox) {
    knnBox.innerHTML = `${knnReferenceHtml(data.model_status?.knn_reference_year_range, eraMeta)}${knnHtml(data.knn_matches)}`;
  }

  // feature_importances（随机森林）与 logistic_attributions（Logistic 系数）语义不同：
  // 只在对应数组有值时才画，标签用 era_meta.feature_labels 的中文名。
  const importances = data.feature_importances && Object.values(data.feature_importances).some((v) => Number(v) !== 0)
    ? data.feature_importances
    : data.logistic_attributions || {};
  renderFeatureImportanceChart('chart-feature-importance', importances, labels);
}

/* ------------------------------------------------------------------ 绑定 */

export function bindXray() {
  subscribe(['preview'], renderXrayLive);
  subscribe(['xray', 'eraMeta'], renderXrayState);
  // 坞展开 / 切换页签后图表容器才有尺寸：隐藏态下 ensureChart 会直接返回，
  // 因此必须在可见后重绘一次，而不只是 resize。
  subscribe(['ui.dockTab', 'ui.dockCollapsed', 'ui.hudHidden'], () => {
    window.requestAnimationFrame(() => {
      renderXrayLive();
      renderXrayState();
      resizeAllCharts();
    });
  });
  // 切到透视页签 / 回合推进 / 外交等动作将 xray 置空后按需重新拉取。
  // 三个条件同时满足才发请求，成功写入 xray 后条件不成立，不会成环。
  subscribe(['ui.dockTab', 'currentTurn', 'xray'], maybeFetchXray);
}

let xrayFetching = false;
let xrayPending = false;

function maybeFetchXray() {
  if (store.ui.dockTab !== 'xray' || !store.game.eraId || store.game.xray) return;
  if (xrayFetching) {
    xrayPending = true;
    return;
  }
  xrayFetching = true;
  import('../game.js')
    .then(({ fetchXray }) => fetchXray())
    .then(() => {
      // 首帧渲染可能发生在面板尚未完成布局时；数据到达后再补一次，
      // 保证 CART / kNN / OOD 不会停在“等待模型判词”。
      if (store.ui.dockTab === 'xray' && store.game.xray) {
        window.requestAnimationFrame(() => renderXrayState());
      }
    })
    .finally(() => {
      xrayFetching = false;
      if (xrayPending) {
        xrayPending = false;
        maybeFetchXray();
      }
    });
}
