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
  riskText,
  riskTone,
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

export function renderXrayLive() {
  const { preview, xray } = store.game;

  const cabinet = preview?.cabinet_predictions || xray?.cabinet_predictions || {};
  const consensus = preview?.stacking_consensus ?? xray?.stacking_consensus;
  renderCabinetChart('chart-cabinet', cabinet, consensus);

  const gmmScore = preview?.gmm_anomaly_score ?? xray?.gmm_anomaly_score;
  const gmmThreshold = preview?.gmm_threshold ?? xray?.gmm_threshold;
  const isAnomaly = preview?.is_anomaly ?? xray?.is_anomaly;
  renderGmmGauge('chart-gmm', {
    gmm_anomaly_score: gmmScore,
    gmm_threshold: gmmThreshold,
    is_anomaly: isAnomaly,
  });

  const bayes = preview?.bayes_crisis_prob ?? xray?.bayes_crisis_prob;
  const bayesEl = document.querySelector('#bayes-readout');
  if (bayesEl) {
    bayesEl.textContent = bayes === null || bayes === undefined ? '—' : riskText(bayes);
    bayesEl.className = `bayes-readout ${bayes === null || bayes === undefined ? '' : riskTone(bayes)}`;
  }

  const noteEl = document.querySelector('#stacking-note');
  if (noteEl) {
    const note = consensus?.weight_note || '';
    const label = consensus?.label ? `元学习器判定：${consensus.label}。` : '';
    noteEl.textContent = `${label}${note}`;
  }
}

/* -------------------------------------------------------------- 局势栏 */

function cartPathHtml(path) {
  if (!Array.isArray(path) || !path.length) return '';
  const steps = path.map((step) => {
    const feature = step.feature_cn || step.feature || '特征';
    const value = num(step.value, NaN);
    const threshold = num(step.threshold, NaN);
    const over = step.relation === '>' || step.direction === '超出';
    return `
      <li class="cart-step">
        <span class="cs-feature">${escapeHtml(feature)}</span>
        <span class="cs-value">${Number.isFinite(value) ? value.toFixed(3) : '—'} ${escapeHtml(step.relation || '')} ${Number.isFinite(threshold) ? threshold.toFixed(3) : '—'}</span>
        <span class="cs-dir${over ? '' : ' is-under'}">${escapeHtml(step.direction || (over ? '超出' : '未及'))}</span>
      </li>`;
  }).join('');
  return `<ol class="cart-path">${steps}</ol>`;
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
  const { xray, eraMeta } = store.game;
  const data = xray || {};

  renderLdaChart('chart-lda', data.lda_projection || {});

  const verdictBox = document.querySelector('#cart-verdict');
  if (verdictBox) {
    const verdict = data.cart_verdict;
    if (!verdict) {
      verdictBox.innerHTML = '<span class="empty-note">等待模型判词…</span>';
    } else {
      const text = typeof verdict === 'string' ? verdict : (verdict.verdict || verdict.text || '');
      verdictBox.innerHTML = `<span class="cv-text">${escapeHtml(text)}</span>${cartPathHtml(data.cart_path)}`;
    }
  }

  const knnBox = document.querySelector('#knn-matches');
  if (knnBox) knnBox.innerHTML = knnHtml(data.knn_matches);

  // feature_importances（随机森林）与 logistic_attributions（Logistic 系数）语义不同：
  // 只在对应数组有值时才画，标签用 era_meta.feature_labels 的中文名。
  const importances = data.feature_importances && Object.values(data.feature_importances).some((v) => Number(v) !== 0)
    ? data.feature_importances
    : data.logistic_attributions || {};
  renderFeatureImportanceChart('chart-feature-importance', importances, eraMeta?.feature_labels || {});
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
  // 首次切到透视页签时按需拉取（后端 xray 不接受 sliders，只反映已结算状态）。
  subscribe(['ui.dockTab'], () => {
    if (store.ui.dockTab !== 'xray' || store.game.xray || !store.game.eraId) return;
    void import('../game.js').then(({ fetchXray }) => fetchXray());
  });
}
