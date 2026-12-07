/**
 * legend.js — 七模式图例构建（兼容旧 ``EraMap.prototype.getLegend()`` 结构）。
 *
 * 返回 ``{ caption, gradient?, labels?, items }``：
 *  - ``gradient`` 为渐变色数组，配合 ``labels`` 两端的低/高值；
 *  - ``items`` 为 ``{ label, color, style? }`` 图例条目，style 可为
 *    ``solid`` / ``dashed``（外交连线样式）。
 */

import { MAP_THEME_FALLBACK, resolveCountryColor } from './feature-state.js';

const CLUSTER_FALLBACK = Object.freeze([
  { label: '发展流派 1', color: '#c08548' },
  { label: '发展流派 2', color: '#8d9aa3' },
  { label: '发展流派 3', color: '#6a9a72' },
  { label: '发展流派 4', color: '#c9a04a' },
]);

const POLITICAL_ROLES = Object.freeze([
  { key: 'player', label: '主角国' },
  { key: 'diplomatic', label: '外交对象' },
  { key: 'background', label: '背景政体' },
]);

function themeOf(ctx) {
  return ctx && ctx.theme ? ctx.theme : MAP_THEME_FALLBACK;
}

function statesOf(ctx) {
  const states = ctx && ctx.states;
  return states && typeof states === 'object' ? states : {};
}

function provinceList(ctx) {
  if (!ctx) return [];
  if (Array.isArray(ctx.provinces)) return ctx.provinces;
  if (ctx.provinces && Array.isArray(ctx.provinces.features)) return ctx.provinces.features;
  return [];
}

/** 人力中位数（用于图例刻度），缺数据时退回固定量程。 */
function manpowerRange(ctx) {
  const values = provinceList(ctx)
    .map((item) => Number((item.properties || item).manpower))
    .filter((value) => Number.isFinite(value))
    .sort((a, b) => a - b);
  if (!values.length) return [5, 35];
  const low = values[Math.floor(values.length * 0.1)] ?? values[0];
  const high = values[Math.floor(values.length * 0.9)] ?? values[values.length - 1];
  return [Math.min(low, high), Math.max(low, high)];
}

/** 发展流派条目：优先读 map_states 的真实聚类标签，去重后取前 6 个。 */
function developmentItems(ctx) {
  const theme = themeOf(ctx);
  const clusters = Array.isArray(theme.clusters) && theme.clusters.length ? theme.clusters : [];
  const states = statesOf(ctx);
  const items = [];
  const seen = new Set();
  for (const state of Object.values(states)) {
    if (!state || typeof state !== 'object') continue;
    const id = state.cluster_id;
    if (id === undefined || id === null || Number(id) < 0) continue;
    const key = String(id);
    if (seen.has(key)) continue;
    seen.add(key);
    const color = clusters[Number(id) % Math.max(clusters.length, 1)] || CLUSTER_FALLBACK[0].color;
    items.push({
      label: String(state.cluster_label || `发展流派 ${Number(id) + 1}`),
      color,
    });
    if (items.length >= 6) break;
  }
  if (items.length) return items;
  return CLUSTER_FALLBACK.map((entry, index) => ({
    label: entry.label,
    color: clusters[index] || entry.color,
  }));
}

/**
 * 构建当前模式的图例。
 *
 * @param {string} mode 七模式之一
 * @param {object} ctx ``{ theme, states, playerCode, playerName, provinces }``
 * @returns {{ caption: string, gradient?: string[], labels?: string[], items: object[] }}
 */
export function buildLegend(mode, ctx = {}) {
  const theme = themeOf(ctx);
  const states = statesOf(ctx);

  switch (mode) {
    case 'crisis':
      return {
        caption: '开战风险（Logistic）',
        gradient: [theme.riskLow, theme.riskMid, theme.riskHigh],
        labels: ['低', '高'],
        items: [],
      };

    case 'diplomacy': {
      const items = [
        { label: '同盟', color: theme.alliance || '#4f82c8', style: 'solid' },
        { label: '贸易协定', color: theme.ok, style: 'dashed' },
        { label: '交战 / 威慑', color: theme.riskHigh, style: 'dashed' },
      ];
      return {
        caption: 'RBF SVM 胜率',
        gradient: [theme.riskHigh, theme.riskMid, theme.ok],
        labels: ['0%', '100%'],
        items,
      };
    }

    case 'development':
      return {
        caption: 'KMeans 发展流派',
        items: developmentItems(ctx),
      };

    case 'anomaly':
      return {
        caption: 'GMM 异常分级',
        items: [
          { label: '黑天鹅异常', color: theme.riskHigh },
          { label: '临界灰区', color: theme.riskMid },
          { label: '稳定', color: theme.ok },
        ],
      };

    case 'manpower': {
      const [low, high] = manpowerRange(ctx);
      return {
        caption: '省份人力（manpower）',
        gradient: ['#3f4f45', '#8a8355', '#d0a45c'],
        labels: [low.toFixed(0), high.toFixed(0)],
        items: [],
      };
    }

    case 'terrain':
      return {
        caption: '地形与山体阴影',
        items: [
          { label: '海洋 / 海岸', color: '#0b1a17' },
          { label: '平原', color: '#b8ae8c' },
          { label: '丘陵', color: '#a2946f' },
          { label: '山地', color: '#8a7c60' },
          { label: '森林', color: '#6b7d63' },
          { label: '沙漠', color: '#c9b184' },
          { label: '沼泽', color: '#5c6f63' },
        ],
      };

    case 'political':
    default: {
      const playerCode = String(ctx?.playerCode || '');
      const items = POLITICAL_ROLES.map((role) => {
        const color = role.key === 'player'
          ? resolveCountryColor(playerCode || 'DEU', theme)
          : role.key === 'diplomatic'
            ? '#8d745a'
            : '#737a62';
        return { label: role.label, color };
      });
      items.push({ label: '交战前线', color: theme.riskHigh, style: 'dashed' });
      items.push({ label: '占领区斜纹', color: theme.danger });
      return { caption: '政治疆域', items };
    }
  }
}

export default buildLegend;
