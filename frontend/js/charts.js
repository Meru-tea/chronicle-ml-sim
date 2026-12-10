/**
 * charts.js — 基于本地 ECharts 的图表渲染函数。
 *
 * 主题从当前 era 的 CSS Variables 实时读取，切换时代后重新 render 即可换肤。
 * 相对重写前的改动：
 *  - 全部图表 animation 关闭（回合推进已有一次过场，图表不再各自抢帧）；
 *  - 去掉默认工具栏 / 图例冗余，字号与 HUD 统一；
 *  - LDA 只画后端提供的 1D 分界（boundary_x），不伪造 2D 决策面；
 *  - 新增 renderMiniTrack（内政坞的玩家 vs 史实双轨迷你折线）；
 *  - 新增 renderCcpAlphaCurves（图鉴第 4 章的四时代剪枝曲线对比）。
 */

import { riskTerm } from './format.js';
import { store } from './state.js';

const instances = new Map();

function cssVar(name, fallback) {
  const value = getComputedStyle(document.body).getPropertyValue(name).trim();
  return value || fallback;
}

export function chartTheme() {
  return {
    accent: cssVar('--accent', '#c08548'),
    accentStrong: cssVar('--accent-strong', '#dda76a'),
    danger: cssVar('--danger', '#c24a3f'),
    warning: cssVar('--warning', '#c9a04a'),
    ok: cssVar('--ok', '#6a9a72'),
    ink: cssVar('--ink', '#e8e2d2'),
    inkDim: cssVar('--ink-dim', '#a7aa9e'),
    inkFaint: cssVar('--ink-faint', '#737a70'),
    panel: cssVar('--panel-solid', '#141d17'),
    grid: cssVar('--chart-grid', 'rgba(232,226,210,.09)'),
    axis: cssVar('--chart-axis', 'rgba(232,226,210,.28)'),
    text: cssVar('--chart-text', '#a7aa9e'),
    palette: [1, 2, 3, 4, 5, 6].map((i) => cssVar(`--c${i}`, '#c08548')),
    font: cssVar('--font-body', '"Microsoft YaHei", sans-serif'),
    serif: cssVar('--font-display', 'Georgia, serif'),
    num: cssVar('--font-num', 'Consolas, monospace'),
  };
}

function ensureChart(target) {
  const el = typeof target === 'string' ? document.getElementById(target) : target;
  if (!el) return null;
  if (!el.clientWidth || !el.clientHeight) return null;
  let chart = echarts.getInstanceByDom(el);
  if (!chart) {
    chart = echarts.init(el, null, { renderer: 'canvas' });
    instances.set(el, chart);
  }
  return chart;
}

export function resizeAllCharts() {
  for (const chart of instances.values()) {
    try {
      if (chart && !chart.isDisposed()) chart.resize();
    } catch {
      /* 忽略单个图表 resize 失败 */
    }
  }
}

function num(value, fallback = NaN) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function riskUnit(value) {
  if (value && typeof value === 'object') {
    return riskUnit(value.war_risk ?? value.risk ?? value.probability ?? value.value);
  }
  const n = num(value, 0);
  return Math.max(0, Math.min(1, n > 1.0001 && n <= 100 ? n / 100 : n));
}

function riskPct(value) {
  return Math.round(riskUnit(value) * 1000) / 10;
}

function normalizePoints(list) {
  if (!Array.isArray(list)) return [];
  const points = [];
  for (const item of list) {
    if (Array.isArray(item) && item.length >= 2 && Number.isFinite(Number(item[0])) && Number.isFinite(Number(item[1]))) {
      points.push([Number(item[0]), Number(item[1])]);
    } else if (item && typeof item === 'object' && Number.isFinite(Number(item.x)) && Number.isFinite(Number(item.y))) {
      points.push([Number(item.x), Number(item.y)]);
    }
  }
  return points;
}

function axisCommon(theme) {
  return {
    axisLine: { lineStyle: { color: theme.axis } },
    axisTick: { show: false },
    axisLabel: { color: theme.text, fontSize: 10, fontFamily: theme.num },
    splitLine: { lineStyle: { color: theme.grid, type: 'dashed' } },
  };
}

function tooltipCommon(theme) {
  return {
    backgroundColor: theme.panel,
    borderColor: theme.accent,
    borderWidth: 1,
    padding: [6, 9],
    textStyle: { color: theme.ink, fontSize: 11, fontFamily: theme.font },
    extraCssText: 'box-shadow:0 8px 24px -12px rgba(0,0,0,.8);border-radius:0;',
  };
}

function emptyOption(message, theme) {
  return {
    animation: false,
    graphic: [{
      type: 'text',
      left: 'center',
      top: 'middle',
      style: { text: message, fill: theme.inkFaint, fontSize: 11, fontFamily: theme.font },
    }],
  };
}

function disposeChart(target) {
  const el = typeof target === 'string' ? document.getElementById(target) : target;
  const chart = el ? echarts.getInstanceByDom(el) : null;
  if (chart && !chart.isDisposed()) chart.dispose();
  instances.delete(el);
}

/* --------------------------------------------------------------------------
   1. Stacking 内阁圆桌：4 大臣投票分歧柱状图 + 元共识标线
   -------------------------------------------------------------------------- */
export function renderCabinetChart(target, predictions = {}, consensus = null) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const ministers = [
    ['线性大臣', predictions.linear_minister ?? predictions.linear],
    ['树模型大臣', predictions.tree_minister ?? predictions.tree],
    ['SVM 大臣', predictions.svm_minister ?? predictions.svm],
    ['神经网络大臣', predictions.neural_minister ?? predictions.neural],
  ];
  const labels = ministers.map((item) => item[0]);
  const values = ministers.map((item) => riskPct(item[1]));
  const consensusValue = consensus === null || consensus === undefined ? null : riskPct(consensus);
  const colors = [theme.palette[0], theme.palette[1], theme.palette[2], theme.palette[3]];

  chart.setOption({
    animation: false,
    grid: { left: 42, right: 16, top: 28, bottom: 28 },
    graphic: consensusValue === null ? [] : [{
      type: 'text',
      left: 4,
      top: 2,
      style: {
        text: `元共识 ${consensusValue}%`,
        fill: theme.accentStrong,
        fontSize: 12,
        fontWeight: 600,
        fontFamily: theme.num,
      },
    }],
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      ...tooltipCommon(theme),
      formatter: (params) => {
        const p = params?.[0];
        return `${p?.axisValue || ''}<br/>${riskTerm(store.game.eraMeta)} <b style="color:${theme.accent}">${p?.value ?? '—'}%</b>`;
      },
    },
    xAxis: {
      type: 'category',
      data: labels,
      ...axisCommon(theme),
      splitLine: { show: false },
      axisLabel: { ...axisCommon(theme).axisLabel, interval: 0, fontSize: 11.5, fontFamily: theme.font, margin: 10 },
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: 100,
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, fontSize: 11, formatter: '{value}%' },
    },
    series: [{
      type: 'bar',
      barWidth: '48%',
      barMaxWidth: 52,
      data: values.map((value, index) => ({
        value,
        itemStyle: { color: colors[index], opacity: 0.92, borderRadius: [2, 2, 0, 0] },
      })),
      label: {
        show: true,
        position: 'top',
        distance: 6,
        color: theme.ink,
        fontSize: 12,
        fontWeight: 600,
        fontFamily: theme.num,
        formatter: '{c}%',
      },
      markLine: consensusValue === null ? undefined : {
        silent: true,
        symbol: 'none',
        data: [{ yAxis: consensusValue }],
        lineStyle: { color: theme.accentStrong, type: 'dashed', width: 1.5 },
        label: { show: false },
      },
    }],
  }, true);
}

/* --------------------------------------------------------------------------
   2. LDA 判别投影：存续 / 崩溃散点 + 1D 竖直分界（不画 2D 决策面）
   -------------------------------------------------------------------------- */
export function renderLdaChart(target, projection = {}) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const proj = projection && typeof projection === 'object' ? projection : {};
  const safe = normalizePoints(proj.safe_points);
  const crisis = normalizePoints(proj.crisis_points);
  const currentX = num(proj.x, NaN);
  const currentY = num(proj.y, NaN);
  const hasCurrent = Number.isFinite(currentX) && Number.isFinite(currentY);
  const boundary = num(proj.boundary_x ?? proj.threshold, NaN);

  if (!safe.length && !crisis.length && !hasCurrent) {
    chart.setOption(emptyOption('暂无 LDA 投影数据', theme), true);
    return;
  }

  const series = [];
  if (safe.length) {
    series.push({
      name: '存续切片',
      type: 'scatter',
      data: safe,
      symbolSize: 4,
      itemStyle: { color: theme.ok, opacity: 0.34 },
    });
  }
  if (crisis.length) {
    series.push({
      name: '崩溃切片',
      type: 'scatter',
      data: crisis,
      symbolSize: 4,
      itemStyle: { color: theme.danger, opacity: 0.34 },
    });
  }
  if (hasCurrent) {
    const statusText = { safe: '存续安全', crisis: '危机边缘' }[proj.boundary_status] || '';
    series.push({
      name: '当前局势',
      type: 'scatter',
      data: [[currentX, currentY]],
      symbol: 'circle',
      symbolSize: 12,
      itemStyle: {
        color: theme.accent,
        borderColor: theme.ink,
        borderWidth: 1.5,
        shadowBlur: 12,
        shadowColor: theme.accent,
      },
      label: {
        show: true,
        position: 'right',
        distance: 6,
        color: theme.accentStrong,
        fontSize: 10.5,
        fontFamily: theme.font,
        formatter: statusText ? `当前 · ${statusText}` : '当前',
      },
      z: 10,
    });
  }

  const sideLabels = Number.isFinite(boundary) ? [
    { type: 'text', left: 6, top: 2, style: { text: '← 存续侧', fill: theme.ok, fontSize: 10, fontFamily: theme.font } },
    { type: 'text', right: 6, top: 2, style: { text: '崩溃侧 →', fill: theme.danger, fontSize: 10, fontFamily: theme.font } },
  ] : [];

  chart.setOption({
    animation: false,
    grid: { left: 34, right: 14, top: 18, bottom: 30 },
    graphic: sideLabels,
    tooltip: {
      trigger: 'item',
      ...tooltipCommon(theme),
      formatter: (p) => `${p.seriesName}<br/>判别轴 1 <b>${Number(p.value?.[0]).toFixed(3)}</b><br/>判别轴 2 <b>${Number(p.value?.[1]).toFixed(3)}</b>`,
    },
    xAxis: {
      type: 'value',
      scale: true,
      name: '判别轴 1',
      nameLocation: 'middle',
      nameGap: 18,
      nameTextStyle: { color: theme.inkFaint, fontSize: 10, fontFamily: theme.font },
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, formatter: (v) => Number(v).toFixed(1) },
    },
    yAxis: {
      type: 'value',
      scale: true,
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, formatter: (v) => Number(v).toFixed(1) },
    },
    series: series.map((item, index) => (index === 0 && Number.isFinite(boundary) ? {
      ...item,
      markLine: {
        silent: true,
        symbol: 'none',
        data: [{ xAxis: boundary }],
        lineStyle: { color: theme.accentStrong, type: 'dashed', width: 1.4 },
        label: {
          formatter: `分界 ${boundary.toFixed(2)}`,
          color: theme.accentStrong,
          fontSize: 10,
          fontFamily: theme.num,
          position: 'insideEndTop',
        },
      },
    } : item)),
  }, true);
}

/* --------------------------------------------------------------------------
   3. GMM 黑天鹅异常刻度盘
   -------------------------------------------------------------------------- */
export function renderGmmGauge(target, payload = {}) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const score = num(payload.gmm_anomaly_score ?? payload.score, NaN);
  const threshold = num(payload.gmm_threshold ?? payload.threshold, NaN);
  const isAnomaly = Boolean(payload.is_anomaly);
  const grace = payload.anomaly_grace === true
    || (payload.anomaly_penalty_applied === false && isAnomaly);

  if (!Number.isFinite(score)) {
    chart.setOption(emptyOption('暂无 GMM 对数似然', theme), true);
    return;
  }

  const spread = Number.isFinite(threshold)
    ? Math.max(Math.abs(score - threshold) * 2.4, 0.8)
    : Math.max(Math.abs(score) * 0.25, 0.8);
  const min = Math.min(score, Number.isFinite(threshold) ? threshold : score) - spread;
  const max = Math.max(score, Number.isFinite(threshold) ? threshold : score) + spread;
  const thresholdRatio = Number.isFinite(threshold) ? (threshold - min) / (max - min) : 0.3;

  const axisColors = isAnomaly
    ? [[Math.max(0.02, thresholdRatio), theme.danger], [1, theme.warning]]
    : [[Math.max(0.02, thresholdRatio), theme.ok], [1, theme.warning]];

  chart.setOption({
    animation: false,
    series: [{
      type: 'gauge',
      min,
      max,
      startAngle: 205,
      endAngle: -25,
      splitNumber: 4,
      radius: '82%',
      center: ['50%', '48%'],
      progress: {
        show: true,
        width: 6,
        itemStyle: {
          color: isAnomaly ? theme.danger : theme.accent,
          shadowBlur: 6,
          shadowColor: isAnomaly ? theme.danger : theme.accent,
        },
      },
      axisLine: { lineStyle: { width: 6, color: axisColors } },
      axisTick: { show: false },
      splitLine: { length: 4, lineStyle: { color: theme.axis, width: 1 } },
      axisLabel: {
        color: theme.inkFaint,
        fontSize: 9.5,
        fontFamily: theme.num,
        distance: 8,
        formatter: (value) => Number(value).toFixed(1),
      },
      pointer: {
        width: 3,
        length: '52%',
        itemStyle: { color: isAnomaly ? theme.danger : theme.accentStrong },
      },
      anchor: {
        show: true,
        size: 6,
        itemStyle: { color: isAnomaly ? theme.danger : theme.accent, borderColor: theme.panel, borderWidth: 1 },
      },
      detail: {
        valueAnimation: false,
        offsetCenter: [0, '44%'],
        fontSize: 16,
        fontFamily: theme.num,
        fontWeight: 600,
        color: isAnomaly ? theme.danger : theme.accent,
        formatter: (value) => Number(value).toFixed(2),
      },
      title: {
        offsetCenter: [0, '72%'],
        color: isAnomaly ? theme.danger : theme.inkDim,
        fontSize: 10.5,
        fontFamily: theme.font,
      },
      data: [{
        value: score,
        name: grace ? '校准期 · 免罚' : (isAnomaly ? '黑天鹅预警' : '常态区间'),
      }],
    }],
    graphic: [{
      type: 'text',
      left: 'center',
      bottom: 4,
      style: {
        text: Number.isFinite(threshold) ? `第 5 百分位阈值 ${threshold.toFixed(2)}` : '阈值未下发',
        fill: theme.inkFaint,
        fontSize: 10,
        fontFamily: theme.num,
      },
    }],
  }, true);
}

/* --------------------------------------------------------------------------
   4. 特征重要性 / Logistic 归因条形图
   -------------------------------------------------------------------------- */
export function renderFeatureImportanceChart(target, importances = {}, labels = {}) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  let entries = [];
  if (Array.isArray(importances)) {
    entries = importances.map((item) => {
      if (item && typeof item === 'object') {
        return {
          name: String(item.feature ?? item.name ?? item.key ?? ''),
          value: num(item.importance ?? item.value ?? item.weight, 0),
        };
      }
      return null;
    }).filter(Boolean);
  } else if (importances && typeof importances === 'object') {
    entries = Object.entries(importances).map(([name, value]) => ({ name, value: num(value, 0) }));
  }

  entries = entries
    .filter((item) => item.name && Number.isFinite(item.value))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 8)
    .reverse()
    .map((item) => ({ ...item, label: labels[item.name] || item.name }));

  if (!entries.length) {
    chart.setOption(emptyOption('暂无特征归因', theme), true);
    return;
  }

  const maxAbs = Math.max(...entries.map((item) => Math.abs(item.value)), 0.001);
  const hasNeg = entries.some((item) => item.value < 0);

  chart.setOption({
    animation: false,
    grid: { left: 118, right: 54, top: 8, bottom: 8 },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      ...tooltipCommon(theme),
      formatter: (params) => {
        const p = params?.[0];
        return `${p?.name || ''}<br/>贡献 <b>${Number(p?.value).toFixed(4)}</b>`;
      },
    },
    xAxis: {
      type: 'value',
      min: hasNeg ? -maxAbs * 1.2 : 0,
      max: maxAbs * 1.2,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { show: false },
      splitLine: { show: true, lineStyle: { color: theme.split, type: 'dashed' } },
    },
    yAxis: {
      type: 'category',
      data: entries.map((item) => item.label),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: {
        color: theme.text,
        fontSize: 11.5,
        fontFamily: theme.font,
        width: 110,
        overflow: 'truncate',
      },
    },
    series: [{
      type: 'bar',
      barWidth: '60%',
      barMaxWidth: 20,
      data: entries.map((item) => ({
        value: item.value,
        itemStyle: {
          color: item.value >= 0 ? theme.accent : theme.danger,
          opacity: 0.9,
          borderRadius: item.value >= 0 ? [0, 2, 2, 0] : [2, 0, 0, 2],
        },
      })),
      label: {
        show: true,
        position: 'right',
        distance: 6,
        color: theme.ink,
        fontSize: 11,
        fontFamily: theme.num,
        formatter: (p) => Number(p.value).toFixed(3),
      },
    }],
  }, true);
}

/* --------------------------------------------------------------------------
   5. 内政坞：玩家 vs 史实 双轨迷你折线
   -------------------------------------------------------------------------- */
export function renderMiniTrack(target, series = [], metricKey = 'economy', label = '') {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const points = Array.isArray(series) ? series : [];
  const player = points.map((point) => num(point?.[metricKey], NaN));
  const baseline = points.map((point) => num(point?.[`baseline_${metricKey}`], NaN));
  const hasBaseline = baseline.some(Number.isFinite);

  if (!player.some(Number.isFinite)) {
    chart.setOption(emptyOption('尚无轨迹数据', theme), true);
    return;
  }

  chart.setOption({
    animation: false,
    grid: { left: 36, right: 14, top: 14, bottom: 24 },
    tooltip: {
      trigger: 'axis',
      ...tooltipCommon(theme),
      formatter: (params) => {
        const index = params?.[0]?.dataIndex ?? 0;
        const year = points[index]?.year;
        const lines = [`${Number(year) < 0 ? `前${Math.abs(year)}` : year} 年`];
        params.forEach((p) => {
          if (Number.isFinite(Number(p.value))) lines.push(`${p.seriesName}：<b>${Number(p.value).toFixed(1)}</b>`);
        });
        return lines.join('<br/>');
      },
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: points.map((point) => (Number(point?.year) < 0 ? `前${Math.abs(point.year)}` : String(point?.year ?? ''))),
      ...axisCommon(theme),
      splitLine: { show: false },
      axisLabel: { ...axisCommon(theme).axisLabel, hideOverlap: true, fontSize: 10.5 },
    },
    yAxis: {
      type: 'value',
      scale: true,
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, fontSize: 10.5 },
    },
    series: [
      {
        name: `玩家${label ? `·${label}` : ''}`,
        type: 'line',
        symbol: 'circle',
        symbolSize: 4,
        data: player,
        lineStyle: { color: theme.accent, width: 2.2 },
        itemStyle: { color: theme.accent },
        endLabel: { show: false },
        markPoint: {
          symbol: 'circle',
          symbolSize: 7,
          data: [{ type: 'max', name: '当前' }],
          itemStyle: { color: theme.accentStrong, borderColor: theme.panel, borderWidth: 1 },
          label: { show: false },
        },
      },
      hasBaseline ? {
        name: '史实基线',
        type: 'line',
        symbol: 'none',
        data: baseline,
        lineStyle: { color: theme.inkDim, width: 1.4, type: 'dashed' },
        itemStyle: { color: theme.inkDim },
      } : null,
    ].filter(Boolean),
  }, true);
}

/* --------------------------------------------------------------------------
   6. 终局双轨对比：玩家改写轨迹 vs 真实历史数据（可切换四维 / 综合）
   -------------------------------------------------------------------------- */
function compositeValue(point) {
  if (typeof point === 'number') return point;
  if (!point || typeof point !== 'object') return NaN;
  const direct = num(point.value ?? point.score ?? point.power ?? point.composite, NaN);
  if (Number.isFinite(direct)) return direct;
  const metrics = point.metrics && typeof point.metrics === 'object' ? point.metrics : point;
  const keys = ['economy', 'military', 'society', 'diplomacy'];
  const values = keys.map((key) => num(metrics[key], NaN)).filter(Number.isFinite);
  if (!values.length) return NaN;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function seriesToPoints(list, metricKey = 'composite') {
  if (!Array.isArray(list)) return [];
  return list.map((point, index) => {
    const label = point && typeof point === 'object'
      ? (point.year ?? point.turn ?? point.label ?? index + 1)
      : index + 1;
    const value = metricKey === 'composite' ? compositeValue(point) : num(point?.[metricKey], NaN);
    return { label: String(label), value };
  }).filter((point) => Number.isFinite(point.value));
}

export function renderFinalComparisonChart(target, playerSeries, historicalSeries, metricKey = 'composite', metricLabel = '综合国力') {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const player = seriesToPoints(playerSeries, metricKey);
  const historical = seriesToPoints(historicalSeries, metricKey);

  if (!player.length && !historical.length) {
    chart.setOption(emptyOption('终局数据缺失，无法复盘', theme), true);
    return;
  }

  const length = Math.max(player.length, historical.length);
  const labels = [];
  for (let i = 0; i < length; i += 1) {
    labels.push((player[i] || historical[i])?.label || String(i + 1));
  }

  chart.setOption({
    animation: false,
    grid: { left: 36, right: 14, top: 28, bottom: 26 },
    legend: {
      top: 0,
      left: 'center',
      icon: 'roundRect',
      itemWidth: 12,
      itemHeight: 3,
      textStyle: { color: theme.text, fontSize: 10.5, fontFamily: theme.font },
    },
    tooltip: {
      trigger: 'axis',
      ...tooltipCommon(theme),
      valueFormatter: (value) => (value === null || value === undefined ? '—' : Number(value).toFixed(1)),
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: labels,
      ...axisCommon(theme),
      splitLine: { show: false },
      axisLabel: { ...axisCommon(theme).axisLabel, hideOverlap: true },
    },
    yAxis: {
      type: 'value',
      scale: true,
      ...axisCommon(theme),
      name: metricLabel,
      nameTextStyle: { color: theme.inkFaint, fontSize: 10.5, fontFamily: theme.font },
    },
    series: [
      {
        name: '玩家改写轨迹',
        type: 'line',
        smooth: true,
        symbol: 'circle',
        symbolSize: 4,
        data: player.map((point) => point.value),
        lineStyle: { color: theme.accent, width: 2.2 },
        itemStyle: { color: theme.accent },
        areaStyle: {
          color: {
            type: 'linear',
            x: 0, y: 0, x2: 0, y2: 1,
            colorStops: [
              { offset: 0, color: `${theme.accent}44` },
              { offset: 1, color: `${theme.accent}00` },
            ],
          },
        },
      },
      {
        name: '真实历史数据',
        type: 'line',
        smooth: true,
        symbol: 'none',
        data: historical.map((point) => point.value),
        lineStyle: { color: theme.inkDim, width: 1.4, type: 'dashed' },
        itemStyle: { color: theme.inkDim },
      },
    ].filter((item) => item.data.length),
  }, true);
}

/* --------------------------------------------------------------------------
   7. 图鉴第 4 章：四时代 ccp_alpha 剪枝曲线对比（对数横轴 + 最优点标记）
   -------------------------------------------------------------------------- */
function normalizeCcpCurve(curve) {
  if (!Array.isArray(curve) || !curve.length) return [];
  return curve.map((item, index) => {
    if (!item || typeof item !== 'object') return null;
    const alpha = num(item.ccp_alpha ?? item.alpha ?? item.x, index);
    const val = num(item.val_accuracy ?? item.test_accuracy ?? item.test_score ?? item.score, NaN);
    const train = num(item.train_accuracy ?? item.train_score ?? item.train, NaN);
    const leaves = num(item.leaves ?? item.n_leaves, NaN);
    if (!Number.isFinite(alpha) || !Number.isFinite(val)) return null;
    return { alpha, val, train, leaves };
  }).filter(Boolean);
}

export function renderCcpAlphaCurves(target, curvesByEra = {}, eraLabels = {}) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const entries = Object.entries(curvesByEra || {})
    .map(([eraId, curve]) => ({ eraId, label: eraLabels[eraId] || eraId, points: normalizeCcpCurve(curve) }))
    .filter((item) => item.points.length);

  if (!entries.length) {
    disposeChart(target);
    return;
  }

  const colors = [theme.palette[0], theme.palette[1], theme.palette[2], theme.palette[3]];

  chart.setOption({
    animation: false,
    grid: { left: 40, right: 16, top: 26, bottom: 30 },
    legend: {
      top: 0,
      left: 'center',
      icon: 'roundRect',
      itemWidth: 12,
      itemHeight: 3,
      textStyle: { color: theme.text, fontSize: 10.5, fontFamily: theme.font },
    },
    tooltip: {
      trigger: 'item',
      ...tooltipCommon(theme),
      formatter: (p) => {
        const point = entries[p.seriesIndex]?.points?.[p.dataIndex];
        if (!point) return p.seriesName;
        const lines = [
          `${p.seriesName}`,
          `ccp_alpha <b>${point.alpha.toFixed(5)}</b>`,
          `验证准确率 <b>${point.val.toFixed(4)}</b>`,
        ];
        if (Number.isFinite(point.train)) lines.push(`训练准确率 <b>${point.train.toFixed(4)}</b>`);
        if (Number.isFinite(point.leaves)) lines.push(`叶节点数 <b>${point.leaves}</b>`);
        return lines.join('<br/>');
      },
    },
    xAxis: {
      type: 'log',
      name: 'ccp_alpha（对数轴）',
      nameLocation: 'middle',
      nameGap: 20,
      nameTextStyle: { color: theme.inkFaint, fontSize: 10, fontFamily: theme.font },
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, formatter: (v) => Number(v).toExponential(0) },
    },
    yAxis: {
      type: 'value',
      scale: true,
      name: '验证准确率',
      nameTextStyle: { color: theme.inkFaint, fontSize: 10, fontFamily: theme.font },
      ...axisCommon(theme),
    },
    series: entries.map((entry, index) => {
      const color = colors[index % colors.length];
      // 对数轴不能取 0：alpha = 0 的点用最小正 alpha 的一半代替。
      const minPositive = Math.min(...entry.points.map((p) => (p.alpha > 0 ? p.alpha : Infinity)));
      const fallback = Number.isFinite(minPositive) ? minPositive / 2 : 1e-6;
      const data = entry.points.map((p) => [p.alpha > 0 ? p.alpha : fallback, p.val]);
      const best = entry.points.reduce((acc, p) => (p.val > acc.val ? p : acc), entry.points[0]);
      return {
        name: entry.label,
        type: 'line',
        smooth: true,
        symbol: 'circle',
        symbolSize: 4,
        data,
        lineStyle: { color, width: 1.8 },
        itemStyle: { color },
        markPoint: {
          symbol: 'diamond',
          symbolSize: 10,
          data: [{ coord: [best.alpha > 0 ? best.alpha : fallback, best.val] }],
          itemStyle: { color, borderColor: theme.panel, borderWidth: 1 },
          label: { show: false },
        },
      };
    }),
  }, true);
}

export { disposeChart };
