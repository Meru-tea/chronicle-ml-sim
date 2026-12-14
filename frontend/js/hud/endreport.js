/**
 * hud/endreport.js — 终局复盘：全屏「史书」覆盖层。
 *
 * 后端 end_report 字段：reason / summary（史官评语）/ counterfactual（四维偏差）/
 * player_series + historical_series（双轨）/ score / grade（S/A/B/C/D）/
 * key_decisions（最近 15 条）/ ml_reflection.badges（ML 徽章达成情况）。
 */

import {
  METRIC_KEYS,
  escapeHtml,
  num,
  signed,
  yearFull,
} from '../format.js';
import { openOverlay, closeOverlay } from '../overlay.js';
import { store, metricSpec } from '../state.js';
import { api } from '../api.js';
import { toast } from '../toast.js';
import { renderFinalComparisonChart, resizeAllCharts } from '../charts.js';

const OVERLAY_ID = 'endreport';

const CHART_TABS = [
  { id: 'composite', label: '综合国力' },
  ...METRIC_KEYS.map((key) => ({ id: key, label: null })),
];

function verdictOf(status) {
  const text = String(status || '');
  if (/victory|win|胜利|胜/.test(text)) return { text: '胜利', cls: 'is-victory' };
  if (/defeat|loss|lose|败|亡/.test(text)) return { text: '败亡', cls: 'is-defeat' };
  return { text: '终局', cls: '' };
}

function deviationRow(key, entry) {
  const spec = metricSpec(key);
  const deviation = num(entry?.deviation, 0);
  const baseline = num(entry?.baseline, NaN);
  const final = num(entry?.final, NaN);
  // 偏差条：以 0 为中心，±50 分满幅。
  const width = Math.min(50, Math.abs(deviation) / 2);
  const tone = deviation >= 0 ? 'is-pos' : 'is-neg';
  return `
    <div class="deviation-item">
      <span class="dv-name">${escapeHtml(spec.title || key)}</span>
      <span class="dv-bar"><i class="${tone}" style="width:${width}%"></i></span>
      <span class="dv-val">${signed(deviation, 1)}</span>
    </div>
    <div class="deviation-item" style="grid-template-columns:96px 1fr 62px;margin-top:-2px">
      <span class="dv-name" style="font-size:var(--fs-micro)">终值 ${Number.isFinite(final) ? final.toFixed(1) : '—'} / 史实 ${Number.isFinite(baseline) ? baseline.toFixed(1) : '—'}</span>
      <span></span><span></span>
    </div>`;
}

function badgesHtml(badges) {
  if (!Array.isArray(badges) || !badges.length) {
    return '<p class="empty-note">本局未产生徽章记录</p>';
  }
  return `<div class="badge-table">${badges.map((badge) => `
    <div class="badge-cell${badge.unlocked ? ' is-unlocked' : ''}">
      <span class="bc-mark">${badge.unlocked ? '◆' : '◇'}</span>
      <span>
        <span class="bc-name">${escapeHtml(badge.label || badge.id || '')}</span>
        <span class="bc-desc">${escapeHtml(badge.description || '')}</span>
      </span>
    </div>`).join('')}</div>`;
}

export function openEndReport() {
  const report = store.game.endReport || {};
  const status = report.victory_status || store.game.victoryStatus;
  const verdict = verdictOf(status);
  const score = num(report.score, NaN);
  const grade = report.grade || '—';
  const summary = report.summary || report.historian_summary || '史官尚未留下评语。';
  const counterfactual = report.counterfactual && typeof report.counterfactual === 'object'
    ? report.counterfactual : {};
  const playerSeries = report.player_series || store.game.historySeries || [];
  const historicalSeries = report.historical_series || [];
  const decisions = Array.isArray(report.key_decisions) ? report.key_decisions : [];
  const badges = report.ml_reflection?.badges || [];

  openOverlay({
    id: OVERLAY_ID,
    className: 'end-card',
    html: `
      <div class="end-hero">
        <div class="end-seal ${verdict.cls === 'is-defeat' ? 'is-defeat' : ''}">
          <span class="seal-grade">${escapeHtml(String(grade))}</span>
          <span class="seal-label">评级</span>
        </div>
        <div class="end-meta">
          <span class="end-verdict ${verdict.cls}">${verdict.text}</span>
          <div class="end-title">${escapeHtml(store.game.eraMeta?.title || '历史推演')}</div>
          <div class="end-sub">${escapeHtml(store.game.playerName)} · 第 ${store.game.currentTurn} 回合 · ${escapeHtml(yearFull(store.game.year))}</div>
        </div>
        <div class="end-score">
          <span class="s-label">终局评分</span>
          <span class="s-value">${Number.isFinite(score) ? score.toFixed(1) : '—'}</span>
        </div>
      </div>
      <div class="end-body">
        <div class="end-left">
          <div class="end-chart-card">
            <div class="end-section-title">轨迹对照 · 玩家改写 vs 真实历史</div>
            <div class="end-tabs" role="group" aria-label="折线指标">
              ${CHART_TABS.map((tab) => `
                <button type="button" class="end-tab${tab.id === 'composite' ? ' is-active' : ''}" data-end-metric="${tab.id}">
                  ${escapeHtml(tab.label || metricSpec(tab.id).title || tab.id)}
                </button>`).join('')}
            </div>
            <div class="chart-box end-chart" id="chart-final-compare"></div>
          </div>
          <div>
            <div class="end-section-title">史官评语</div>
            <div class="historian-note">${escapeHtml(summary)}</div>
          </div>
          <div>
            <div class="end-section-title">反事实偏差（四维相对史实基线）</div>
            <div class="deviation-list">
              ${METRIC_KEYS.map((key) => deviationRow(key, counterfactual[key])).join('')}
            </div>
          </div>
        </div>
        <div class="end-right">
          <div>
            <div class="end-section-title">机器学习徽章</div>
            ${badgesHtml(badges)}
          </div>
          <div style="flex:1;min-height:0;display:flex;flex-direction:column">
            <div class="end-section-title">关键决策</div>
            <ol class="decision-list">
              ${decisions.length
                ? decisions.map((item) => `<li>${escapeHtml(String(item))}</li>`).join('')
                : '<li class="empty-note">本局无决策记录</li>'}
            </ol>
          </div>
        </div>
      </div>
      <div class="card-foot">
        <span class="foot-hint">${escapeHtml(report.reason || '')}</span>
        <div class="foot-actions">
          <button type="button" class="btn" data-end-act="map">回到地图</button>
          <button type="button" class="btn" data-end-act="continue">继续游玩（无事件）</button>
          <button type="button" class="btn" data-end-act="switch">切换时代</button>
          <button type="button" class="btn btn-primary" data-end-act="restart">重开本时代</button>
        </div>
      </div>`,
    onMount: (card) => {
      const tabs = Array.from(card.querySelectorAll('[data-end-metric]'));
      const draw = (metricId) => {
        for (const tab of tabs) tab.classList.toggle('is-active', tab.dataset.endMetric === metricId);
        const label = metricId === 'composite' ? '综合国力' : (metricSpec(metricId).title || metricId);
        renderFinalComparisonChart('chart-final-compare', playerSeries, historicalSeries, metricId, label);
        resizeAllCharts();
      };
      for (const tab of tabs) {
        tab.addEventListener('click', () => draw(tab.dataset.endMetric));
      }
      window.requestAnimationFrame(() => draw('composite'));

      card.addEventListener('click', async (event) => {
        const act = event.target.closest('[data-end-act]')?.dataset.endAct;
        if (!act) return;
        if (act === 'continue') {
          try {
            const res = await api.continueEndless();
            store.setGame({
              gameOver: false,
              endlessMode: Boolean(res?.endless_mode ?? true),
              victoryStatus: res?.victory_status || 'ongoing',
              activeEvent: null,
              selectedEventOptionId: null,
              selectedEventOption: null,
              crisisCountdown: null,
            });
            closeOverlay(OVERLAY_ID);
            const { schedulePreview } = await import('../game.js');
            schedulePreview({ immediate: true });
            toast('已进入自由延续模式：可无限推进回合，后续不再触发新事件。', 'ok');
          } catch {
            /* api.js 已统一提示 */
          }
          return;
        }
        closeOverlay(OVERLAY_ID);
        if (act === 'restart') {
          const { startEra } = await import('../game.js');
          void startEra(store.game.eraId, { showIntro: false });
        } else if (act === 'switch') {
          const { openMainMenu } = await import('./menu.js');
          openMainMenu('scenarios');
        }
      });
    },
  });
}

export function isEndReportOpen() {
  return document.querySelector('.end-card') !== null;
}
