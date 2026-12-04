/**
 * charts.js — 基于本地 ECharts 的 6 个图表渲染函数。
 * 主题从当前 era 的 CSS Variables 实时读取，切换时代后重新 render 即可换肤。
 */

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
    font: '"Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif',
    serif: 'Georgia, "Songti SC", SimSun, serif',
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
    axisLabel: { color: theme.text, fontSize: 10.5, fontFamily: theme.font },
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
      style: {
        text: message,
        fill: theme.inkFaint,
        fontSize: 11,
        fontFamily: theme.font,
      },
    }],
  };
}

/* --------------------------------------------------------------------------
   1. Stacking 内阁圆桌：4 大臣投票分歧柱状图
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
  const consensusValue = consensus === null || consensus === undefined
    ? null
    : riskPct(consensus);

  const colors = [theme.palette[0], theme.palette[1], theme.palette[2], theme.palette[3]];

  const series = {
    type: 'bar',
    barWidth: '48%',
    data: values.map((value, index) => ({
      value,
      itemStyle: {
        color: colors[index],
        borderColor: theme.accentStrong,
        borderWidth: 0,
      },
    })),
    itemStyle: { opacity: 0.9 },
    label: {
      show: true,
      position: 'top',
      color: theme.ink,
      fontSize: 10.5,
      fontFamily: theme.font,
      formatter: '{c}%',
    },
    markLine: consensusValue === null ? undefined : {
      silent: true,
      symbol: 'none',
      data: [{ yAxis: consensusValue }],
      lineStyle: { color: theme.accentStrong, type: 'dashed', width: 1.2 },
      label: { show: false },
    },
  };

  chart.setOption({
    animationDuration: 420,
    grid: { left: 32, right: 10, top: 24, bottom: 24 },
    graphic: consensusValue === null ? [] : [{
      type: 'text',
      left: 4,
      top: 1,
      style: {
        text: `元共识 ${consensusValue}%`,
        fill: theme.accentStrong,
        fontSize: 11,
        fontFamily: theme.font,
      },
    }],
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      ...tooltipCommon(theme),
      formatter: (params) => {
        const p = params?.[0];
        return `${p?.axisValue || ''}<br/>开战风险 <b style="color:${theme.accent}">${p?.value ?? '—'}%</b>`;
      },
    },
    xAxis: {
      type: 'category',
      data: labels,
      ...axisCommon(theme),
      splitLine: { show: false },
      axisLabel: { ...axisCommon(theme).axisLabel, interval: 0, fontSize: 11 },
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: 100,
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, formatter: '{value}%' },
    },
    series: [series],
  }, true);
}

/* --------------------------------------------------------------------------
   2. LDA 决策空间：存续 / 崩溃散点 + 分界线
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
      symbolSize: 5,
      itemStyle: { color: theme.ok, opacity: 0.55 },
    });
  }
  if (crisis.length) {
    series.push({
      name: '崩溃切片',
      type: 'scatter',
      data: crisis,
      symbolSize: 5,
      itemStyle: { color: theme.danger, opacity: 0.55 },
    });
  }
  if (hasCurrent) {
    series.push({
      name: '当前局势',
      type: 'scatter',
      data: [[currentX, currentY]],
      symbol: 'diamond',
      symbolSize: 13,
      itemStyle: {
        color: theme.accent,
        borderColor: theme.ink,
        borderWidth: 1.2,
        shadowBlur: 10,
        shadowColor: theme.accent,
      },
      label: {
        show: true,
        position: 'right',
        distance: 5,
        color: theme.accentStrong,
        fontSize: 10.5,
        fontFamily: theme.font,
        formatter: proj.boundary_status
          ? `当前 · ${{ safe: '存续安全', crisis: '危机边缘' }[proj.boundary_status] || proj.boundary_status}`
          : '当前',
      },
      z: 10,
    });
  }

  chart.setOption({
    animationDuration: 360,
    grid: { left: 36, right: 14, top: 16, bottom: 38 },
    legend: {
      show: true,
      bottom: 0,
      left: 'center',
      itemWidth: 8,
      itemHeight: 8,
      textStyle: { color: theme.text, fontSize: 11, fontFamily: theme.font },
      icon: 'rect',
    },
    tooltip: {
      trigger: 'item',
      ...tooltipCommon(theme),
      formatter: (p) => `${p.seriesName}<br/>判别轴 1 <b>${Number(p.value?.[0]).toFixed(3)}</b><br/>判别轴 2 <b>${Number(p.value?.[1]).toFixed(3)}</b>`,
    },
    xAxis: {
      type: 'value',
      scale: true,
      name: '判别轴 1',
      nameTextStyle: { color: theme.inkFaint, fontSize: 11 },
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, formatter: (v) => Number(v).toFixed(1) },
    },
    yAxis: {
      type: 'value',
      scale: true,
      name: '判别轴 2',
      nameTextStyle: { color: theme.inkFaint, fontSize: 11 },
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, formatter: (v) => Number(v).toFixed(1) },
    },
    series: series.map((item, index) => (index === 0 && Number.isFinite(boundary) ? {
      ...item,
      markLine: {
        silent: true,
        symbol: 'none',
        data: [{ xAxis: boundary }],
        lineStyle: { color: theme.accentStrong, type: 'dashed', width: 1.2 },
        label: {
          formatter: 'LDA 分界',
          color: theme.accentStrong,
          fontSize: 11,
          fontFamily: theme.font,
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
    animationDuration: 520,
    series: [{
      type: 'gauge',
      min,
      max,
      startAngle: 210,
      endAngle: -30,
      splitNumber: 5,
      radius: '92%',
      center: ['50%', '56%'],
      progress: {
        show: true,
        width: 7,
        itemStyle: {
          color: isAnomaly ? theme.danger : theme.accent,
          shadowBlur: 8,
          shadowColor: isAnomaly ? theme.danger : theme.accent,
        },
      },
      axisLine: {
        lineStyle: {
          width: 7,
          color: axisColors,
        },
      },
      axisTick: { show: false },
      splitLine: { length: 5, lineStyle: { color: theme.axis, width: 1 } },
      axisLabel: {
        color: theme.inkFaint,
        fontSize: 11,
        fontFamily: theme.font,
        distance: 10,
        formatter: (value) => Number(value).toFixed(1),
      },
      pointer: {
        width: 3,
        length: '58%',
        itemStyle: { color: isAnomaly ? theme.danger : theme.accentStrong },
      },
      anchor: {
        show: true,
        size: 7,
        itemStyle: { color: isAnomaly ? theme.danger : theme.accent, borderColor: theme.panel, borderWidth: 1 },
      },
      detail: {
        valueAnimation: true,
        offsetCenter: [0, '62%'],
        fontSize: 18,
        fontFamily: theme.serif,
        fontWeight: 700,
        color: isAnomaly ? theme.danger : theme.accent,
        formatter: (value) => Number(value).toFixed(2),
      },
      title: {
        offsetCenter: [0, '88%'],
        color: isAnomaly ? theme.danger : theme.inkDim,
        fontSize: 10.5,
        fontFamily: theme.font,
      },
      data: [{
        value: score,
        name: isAnomaly ? '黑天鹅预警' : '常态区间',
      }],
    }],
    graphic: [{
      type: 'text',
      left: 'center',
      bottom: 2,
      style: {
        text: Number.isFinite(threshold) ? `第 5 百分位阈值 ${threshold.toFixed(2)}` : '阈值未下发',
        fill: theme.inkFaint,
        fontSize: 11,
        fontFamily: theme.font,
      },
    }],
  }, true);
}

/* --------------------------------------------------------------------------
   4. 特征重要性条形图
   -------------------------------------------------------------------------- */
export function renderFeatureImportanceChart(target, importances = {}) {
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
    .sort((a, b) => b.value - a.value)
    .slice(0, 8)
    .reverse();

  if (!entries.length) {
    chart.setOption(emptyOption('暂无特征重要性', theme), true);
    return;
  }

  const maxValue = Math.max(...entries.map((item) => item.value), 1);

  chart.setOption({
    animationDuration: 420,
    grid: { left: 74, right: 26, top: 8, bottom: 8 },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      ...tooltipCommon(theme),
    },
    xAxis: {
      type: 'value',
      max: maxValue * 1.12,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { show: false },
      splitLine: { show: false },
    },
    yAxis: {
      type: 'category',
      data: entries.map((item) => item.name),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: theme.text, fontSize: 11, fontFamily: theme.font, width: 68, overflow: 'truncate' },
    },
    series: [{
      type: 'bar',
      data: entries.map((item, index) => ({
        value: item.value,
        itemStyle: {
          color: index === entries.length - 1 ? theme.accent : theme.palette[index % theme.palette.length],
          opacity: 0.85,
        },
      })),
      barWidth: '54%',
      label: {
        show: true,
        position: 'right',
        color: theme.inkDim,
        fontSize: 11,
        fontFamily: theme.font,
        formatter: (p) => Number(p.value).toFixed(3),
      },
    }],
  }, true);
}

/* --------------------------------------------------------------------------
   5. 终局双轨对比：玩家改写轨迹 vs 真实历史数据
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

function seriesToPoints(list) {
  if (!Array.isArray(list)) return [];
  return list.map((point, index) => {
    const label = point && typeof point === 'object'
      ? (point.year ?? point.turn ?? point.label ?? index + 1)
      : index + 1;
    return { label: String(label), value: compositeValue(point) };
  }).filter((point) => Number.isFinite(point.value));
}

export function renderFinalComparisonChart(target, playerSeries, historicalSeries) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();

  const player = seriesToPoints(playerSeries);
  const historical = seriesToPoints(historicalSeries);

  if (!player.length && !historical.length) {
    chart.setOption(emptyOption('终局数据缺失，无法复盘', theme), true);
    return;
  }

  const length = Math.max(player.length, historical.length);
  const labels = [];
  for (let i = 0; i < length; i += 1) {
    labels.push((player[i] || historical[i])?.label || String(i + 1));
  }

  const series = [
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
            { offset: 0, color: `${theme.accent}55` },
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
  ].filter((item) => item.data.length);

  chart.setOption({
    animationDuration: 700,
    grid: { left: 34, right: 14, top: 30, bottom: 26 },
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
      name: '综合国力',
      nameTextStyle: { color: theme.inkFaint, fontSize: 11 },
    },
    series,
  }, true);
}

/* --------------------------------------------------------------------------
   6. 模型图鉴 CART ccp_alpha 剪枝曲线
   -------------------------------------------------------------------------- */
function normalizeCcpCurve(curve) {
  if (!curve) return { xs: [], test: [], train: [] };
  if (Array.isArray(curve)) {
    if (!curve.length) return { xs: [], test: [], train: [] };
    if (typeof curve[0] === 'number') {
      return {
        xs: curve.map((_, index) => index),
        test: curve.map((value) => Number(value)),
        train: [],
      };
    }
    const xs = [];
    const test = [];
    const train = [];
    curve.forEach((item, index) => {
      if (!item || typeof item !== 'object') return;
      xs.push(num(item.ccp_alpha ?? item.alpha ?? item.x, index));
      test.push(num(
        item.test_score
          ?? item.test_accuracy
          ?? item.val_accuracy
          ?? item.test
          ?? item.score
          ?? item.accuracy,
        NaN,
      ));
      train.push(num(item.train_score ?? item.train_accuracy ?? item.train, NaN));
    });
    return { xs, test, train };
  }
  if (typeof curve === 'object') {
    const xs = curve.ccp_alpha ?? curve.alphas ?? curve.alpha ?? curve.x ?? [];
    const rawTest = curve.test_score ?? curve.test_scores ?? curve.test_accuracy ?? curve.scores ?? curve.y ?? [];
    const rawTrain = curve.train_score ?? curve.train_scores ?? curve.train_accuracy ?? curve.train ?? [];
    const xsArr = Array.isArray(xs) ? xs : [];
    const testArr = Array.isArray(rawTest) ? rawTest : [];
    const trainArr = Array.isArray(rawTrain) ? rawTrain : [];
    return {
      xs: xsArr.map((value, index) => num(value, index)),
      test: testArr.map((value) => num(value, NaN)),
      train: trainArr.map((value) => num(value, NaN)),
    };
  }
  return { xs: [], test: [], train: [] };
}

export function renderCcpAlphaChart(target, curve) {
  const chart = ensureChart(target);
  if (!chart) return;
  const theme = chartTheme();
  const { xs, test, train } = normalizeCcpCurve(curve);

  if (!xs.length || !test.some(Number.isFinite)) {
    chart.setOption(emptyOption('暂无 ccp_alpha 剪枝曲线', theme), true);
    return;
  }

  const series = [{
    name: '测试集得分',
    type: 'line',
    smooth: true,
    symbol: 'circle',
    symbolSize: 4,
    data: test,
    lineStyle: { color: theme.accent, width: 2 },
    itemStyle: { color: theme.accent },
  }];
  if (train.some(Number.isFinite)) {
    series.push({
      name: '训练集得分',
      type: 'line',
      smooth: true,
      symbol: 'none',
      data: train,
      lineStyle: { color: theme.inkDim, width: 1.2, type: 'dashed' },
      itemStyle: { color: theme.inkDim },
    });
  }

  chart.setOption({
    animationDuration: 520,
    grid: { left: 36, right: 10, top: 24, bottom: 26 },
    legend: {
      top: 0,
      left: 'center',
      icon: 'roundRect',
      itemWidth: 10,
      itemHeight: 3,
      textStyle: { color: theme.text, fontSize: 11, fontFamily: theme.font },
    },
    tooltip: {
      trigger: 'axis',
      ...tooltipCommon(theme),
      formatter: (params) => {
        const index = params?.[0]?.dataIndex ?? 0;
        const lines = [`ccp_alpha = <b>${Number(xs[index]).toFixed(4)}</b>`];
        params.forEach((p) => {
          if (Number.isFinite(Number(p.value))) lines.push(`${p.seriesName}: <b>${Number(p.value).toFixed(4)}</b>`);
        });
        return lines.join('<br/>');
      },
    },
    xAxis: {
      type: 'category',
      data: xs.map((value) => Number(value).toFixed(3)),
      ...axisCommon(theme),
      splitLine: { show: false },
      axisLabel: { ...axisCommon(theme).axisLabel, hideOverlap: true, fontSize: 11 },
    },
    yAxis: {
      type: 'value',
      scale: true,
      ...axisCommon(theme),
      axisLabel: { ...axisCommon(theme).axisLabel, fontSize: 11 },
    },
    series,
  }, true);
}
