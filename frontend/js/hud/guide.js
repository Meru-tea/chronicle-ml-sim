/**
 * hud/guide.js — 模型图鉴：全屏覆盖层 + 左侧章节目录 + 右侧内容区。
 *
 * 真实但难看的指标如实显示，并给中性解读微文案：
 * 准确率 < 0.5 → 「低于随机基线」；R² < 0 → 「测试集外推劣于均值基线」。
 * ccp_alpha 剪枝曲线只有第 4 章有数据（4 条时代曲线），其余章节不画空图。
 */

import { escapeHtml, riskTerm, warOutcomeTrust, macroReliabilityNote, modelStatusFor } from '../format.js';
import { metricPillVerdict } from '../i18n.js';
import { openOverlay, closeOverlay } from '../overlay.js';
import { store } from '../state.js';
import { renderCcpAlphaCurves, resizeAllCharts } from '../charts.js';

const OVERLAY_ID = 'guide';

const NUMERIC_MAPPING = {
  get 3() { return `σ(w·x+b) → 0–100% ${riskTerm(store.game.eraMeta)}热力`; },
  4: '叶节点危机率 → 史官白话判词',
  5: '隐层输出 → 四维指标预测',
  6: '胜率概率 → 外交卡回合胜率',
  7: '后验 P(C|x) → 动态事件触发概率',
  8: '元学习器输出 → 算法透视的元共识',
  9: '簇中心距离 → 发展流派着色',
  10: '线性判别投影 / 对数似然 → 判别投影与黑天鹅刻度',
};

const CHAPTER_TITLES = {
  3: '线性模型',
  4: '决策树',
  5: '支持向量机',
  6: '神经网络',
  7: '贝叶斯分类器',
  8: '集成学习',
  9: '聚类',
  10: '降维与度量学习',
};

function chapterNumber(chapter) {
  const raw = chapter?.chapter ?? chapter?.chapter_no ?? chapter?.index ?? 0;
  const match = String(raw).match(/\d+/);
  return match ? Number(match[0]) : 0;
}

function pillHtml(label, value) {
  if (value === null || value === undefined || value === '') return '';
  const display = typeof value === 'number'
    ? (Math.abs(value) >= 1000 ? value.toLocaleString('zh-CN') : Number(value.toFixed(4)))
    : String(value);
  const verdict = typeof value === 'number' ? metricPillVerdict(label, value) : '';
  const tone = typeof value === 'number' && /准确率|ROC-AUC|AUC|R²|R2/.test(String(label))
    ? (value < 0.5 ? 'is-bad' : value < 0.6 ? 'is-weak' : '')
    : '';
  return `<span class="metric-pill ${tone}">${escapeHtml(label)}<b>${escapeHtml(display)}</b>`
    + `${verdict ? `<span class="mp-verdict">${escapeHtml(verdict)}</span>` : ''}</span>`;
}

function metricPills(metrics) {
  if (!metrics) return '';
  if (typeof metrics === 'string') return `<span class="metric-pill">${escapeHtml(metrics)}</span>`;
  const list = Array.isArray(metrics)
    ? metrics
    : Object.entries(metrics).map(([key, value]) => (
      value && typeof value === 'object'
        ? { label: value.label || key, value: value.value ?? value.score ?? value.accuracy }
        : { label: key, value }
    ));
  return list
    .map((item) => (item && typeof item === 'object'
      ? pillHtml(item.label || item.name || item.key || '', item.value ?? item.score ?? item.result)
      : pillHtml('', item)))
    .filter(Boolean)
    .slice(0, 12)
    .join('');
}

function eraMetricsHtml(chapter, eraTitles, outcomeTrusted) {
  const metrics = chapter.metrics && typeof chapter.metrics === 'object' ? chapter.metrics : {};
  const bindings = Array.isArray(chapter.era_bindings) ? chapter.era_bindings : [];
  return Object.entries(metrics).map(([eraId, raw]) => {
    const binding = bindings.find((item) => item?.era_id === eraId);
    const pills = metricPills(chapter.test_metrics?.[eraId]) || metricPills(raw);
    if (!pills) return '';
    const bindsOutcome = Array.isArray(binding?.model_keys)
      && binding.model_keys.includes('war_outcome_model');
    const trustPill = outcomeTrusted === false && bindsOutcome
      ? '<span class="metric-pill is-weak">先验估算</span>'
      : '';
    return `
      <div class="guide-era">
        <span class="guide-era-name">${escapeHtml(binding?.era_title || eraTitles[eraId] || eraId)}</span>
        <div class="chapter-metrics">${pills}${trustPill}</div>
      </div>`;
  }).filter(Boolean).join('');
}

function chaptersHtml(chapters, eraTitles, outcomeTrusted) {
  return chapters.map((chapter) => {
    const no = chapterNumber(chapter) || 0;
    const bindings = Array.isArray(chapter.era_bindings)
      ? chapter.era_bindings.map((item) => (typeof item === 'string' ? item : item?.era_title || item?.era_id || ''))
        .filter(Boolean).join(' / ')
      : String(chapter.era_bindings || '');
    const mapping = chapter.numeric_mapping || chapter.mapping || NUMERIC_MAPPING[no] || '';
    const eraMetrics = eraMetricsHtml(chapter, eraTitles, outcomeTrusted);
    return `
      <article class="chapter-card" id="guide-chapter-${no}" data-chapter="${no}">
        <header>
          <span class="chapter-no">${no || '—'}</span>
          <h3>${escapeHtml(chapter.model_type || chapter.title || '模型')}</h3>
          <span class="chapter-type">第 ${no || '—'} 章 · ${escapeHtml(CHAPTER_TITLES[no] || '模型方法')}</span>
        </header>
        <p class="chapter-role">${escapeHtml(chapter.role || '')}</p>
        ${chapter.math_summary ? `<p class="chapter-math">${escapeHtml(chapter.math_summary)}</p>` : ''}
        ${mapping ? `<p class="chapter-map"><span>数值映射：</span>${escapeHtml(mapping)}</p>` : ''}
        <div class="chapter-era-metrics">${eraMetrics || '<span class="empty-note">指标待下发</span>'}</div>
        ${bindings ? `<p class="guide-binding">时代绑定：${escapeHtml(bindings)}</p>` : ''}
      </article>`;
  }).join('');
}

function renderGuide(data) {
  const chapters = Array.isArray(data?.chapters)
    ? [...data.chapters].sort((a, b) => chapterNumber(a) - chapterNumber(b))
    : [];
  const eraTitles = Object.fromEntries(
    (Array.isArray(data?.eras_catalog) ? data.eras_catalog : [])
      .map((entry) => [entry.era_id, entry.title]),
  );
  const dataset = data?.dataset_source
    || chapters.find((chapter) => chapter?.dataset_source)?.dataset_source
    || '四时代离线历史数据集';
  const ccpChapter = chapters.find((chapter) => chapterNumber(chapter) === 4);
  const ccpCurves = ccpChapter?.ccp_alpha_curves && Object.keys(ccpChapter.ccp_alpha_curves).length
    ? ccpChapter.ccp_alpha_curves
    : null;
  const guideStatus = modelStatusFor(data?.model_status, store.game.eraMeta);
  const macroNote = macroReliabilityNote(guideStatus?.macro_reliability, store.game.eraMeta);
  const outcomeTrust = warOutcomeTrust(store.game.eraMeta, data?.model_status, data?.eras_catalog);
  const trustNote = outcomeTrust === false
    ? '胜负模型未通过可信度校验：相关卡片只展示先验估算，不冒称 RBF SVM 决算。'
    : '';

  const navHtml = chapters.map((chapter) => {
    const no = chapterNumber(chapter);
    return `
      <button type="button" class="guide-nav-item" data-guide-jump="${no}">
        <span class="gn-no">${String(no).padStart(2, '0')}</span>
        <span class="gn-name">${escapeHtml(chapter.model_type || CHAPTER_TITLES[no] || '模型')}</span>
      </button>`;
  }).join('');

  openOverlay({
    id: OVERLAY_ID,
    className: 'guide-card',
    html: `
      <div class="card-head">
        <div class="card-heading">
          <span class="card-eyebrow">模型图鉴 · 第 3–10 章</span>
          <h2 class="card-title">模型图鉴</h2>
          <p class="card-sub">《机器学习》教材目录编排 · 数学原理 / 数值映射 / 时序测试集真实指标</p>
        </div>
        <button type="button" class="card-close" data-overlay-close aria-label="关闭图鉴">×</button>
      </div>
      <div class="guide-layout">
        <nav class="guide-nav" aria-label="章节目录">${navHtml}</nav>
        <div class="guide-content overlay-scroll">
          <div class="guide-note">
            <b>如何读这些数字：</b>四个时代的模型包都在<b>时序切分</b>（前 70% 训练 / 中 15% 验证 / 后 15% 测试）与
            <b>GroupKFold</b>（同一政体不跨折）下评估，并在<b>剧本窗口之外</b>做回测。指标如实取自
            <code>models/eraN/metrics.json</code>，不做任何美化。
            <div class="gn-legend">
              <span><i style="background:var(--danger)"></i>准确率 &lt; 0.5：低于随机基线</span>
              <span><i style="background:var(--warning)"></i>准确率 0.5–0.6：略高于随机基线</span>
              <span><i style="background:var(--panel-border)"></i>R² &lt; 0：测试集外推劣于均值基线</span>
            </div>
            <div class="gn-legend"><span>当前数据集来源：${escapeHtml(dataset)}</span></div>
            ${macroNote ? `<div class="gn-legend"><span>宏观回归可靠性：${escapeHtml(macroNote)}</span></div>` : ''}
            ${trustNote ? `<div class="gn-legend"><span>${escapeHtml(trustNote)}</span></div>` : ''}
          </div>
          ${ccpCurves ? `
            <div class="guide-ccp">
              <h4>CART 代价复杂度剪枝曲线（四时代对比）</h4>
              <p>横轴 ccp_alpha 为对数轴；菱形标记各时代验证准确率最高点。alpha 增大 → 子树更浅。</p>
              <div class="chart-box" id="chart-ccp-alpha" style="height:210px"></div>
            </div>` : ''}
          <div class="guide-chapters">${chaptersHtml(chapters, eraTitles, outcomeTrust)
            || '<p class="empty-note">后端尚未返回章节数据。</p>'}</div>
        </div>
      </div>`,
    onMount: (card) => {
      const content = card.querySelector('.guide-content');
      const navItems = Array.from(card.querySelectorAll('[data-guide-jump]'));

      const setActive = (no) => {
        for (const item of navItems) {
          item.classList.toggle('is-active', Number(item.dataset.guideJump) === no);
        }
      };
      setActive(chapters.length ? chapterNumber(chapters[0]) : 0);

      for (const item of navItems) {
        item.addEventListener('click', () => {
          const no = Number(item.dataset.guideJump);
          content?.querySelector(`#guide-chapter-${no}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
          setActive(no);
        });
      }

      content?.addEventListener('scroll', () => {
        const cards = Array.from(content.querySelectorAll('.chapter-card'));
        const top = content.getBoundingClientRect().top;
        for (const item of cards) {
          if (item.getBoundingClientRect().top - top > 40) break;
          setActive(Number(item.dataset.chapter));
        }
      }, { passive: true });

      if (ccpCurves) {
        window.requestAnimationFrame(() => {
          renderCcpAlphaCurves('chart-ccp-alpha', ccpCurves, eraTitles);
          resizeAllCharts();
        });
      }
    },
  });
}

export async function openGuide() {
  if (store.game.guide) {
    renderGuide(store.game.guide);
    return;
  }
  const card = openOverlay({
    id: OVERLAY_ID,
    className: 'guide-card',
    html: `
      <div class="card-head">
        <div class="card-heading">
          <span class="card-eyebrow">模型图鉴</span>
          <h2 class="card-title">模型图鉴</h2>
          <p class="card-sub">正在读取模型指标与章节数据…</p>
        </div>
        <button type="button" class="card-close" data-overlay-close aria-label="关闭图鉴">×</button>
      </div>
      <div class="card-body"><p class="empty-note">加载中…</p></div>`,
  });
  const { api } = await import('../api.js');
  try {
    const data = await api.modelGuide();
    if (!card?.isConnected) return;
    store.setGame({ guide: data });
    renderGuide(data);
  } catch {
    /* api.js 已统一提示；保留空卡片由用户关闭 */
  }
}


export function isGuideOpen() {
  return document.querySelector('.guide-card') !== null;
}

