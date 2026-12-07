/**
 * province-panel.js — Phase 1 只读省份详情浮卡。
 *
 * 点击地图任意省份弹出，点击关闭按钮 / 空白处 / Esc 收起。
 * 展示：省名与 province_id、法律归属与占领态、人力 / 生产力 / 发展度 /
 * 地形 / 堡垒等级 / 地方动荡，底部「打开所属国外交」按钮回调 onOpenCountry。
 */

const TERRAIN_LABELS = Object.freeze({
  plains: '平原',
  hills: '丘陵',
  mountains: '山地',
  marsh: '沼泽',
  forest: '森林',
  desert: '沙漠',
  coast: '海岸',
  ocean: '海洋',
});

const METRIC_ROWS = Object.freeze([
  { key: 'manpower', label: '人力', digits: 1, unit: '' },
  { key: 'production', label: '生产力', digits: 1, unit: '' },
  { key: 'development', label: '发展度', digits: 1, unit: '' },
  { key: 'fort_level', label: '堡垒等级', digits: 0, unit: '级' },
  { key: 'unrest', label: '地方动荡', digits: 1, unit: '' },
]);

/** 地形英文键 → 中文名（未知值原样展示，避免丢信息）。 */
export function terrainLabel(terrain) {
  const key = String(terrain || '').trim().toLowerCase();
  if (!key) return '未知';
  return TERRAIN_LABELS[key] || key;
}

function fmt(value, digits) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return digits > 0 ? n.toFixed(digits) : String(Math.round(n));
}

function provinceProps(province) {
  if (!province) return {};
  return province.properties ? province.properties : province;
}

export class ProvinceDetailPanel {
  /**
   * @param {HTMLElement} host 地图容器（浮卡绝对定位于其上）
   * @param {object} options ``{ onOpenCountry, onClose }``
   */
  constructor(host, { onOpenCountry, onClose } = {}) {
    this.host = host;
    this.onOpenCountry = typeof onOpenCountry === 'function' ? onOpenCountry : () => {};
    this.onClose = typeof onClose === 'function' ? onClose : () => {};
    this.card = null;
    this.province = null;
    this._onKeydown = (event) => {
      if (event.key === 'Escape') this.close();
    };
  }

  get isOpen() {
    return Boolean(this.card && this.card.parentNode);
  }

  /**
   * 打开浮卡。
   *
   * @param {object} province 省份 Feature 或属性对象（含 province_id 等字段）
   * @param {object} options ``{ point, ownerName, controllerName, occupied, onOpenCountry }``
   */
  open(province, { point, ownerName = '', controllerName = '', occupied, onOpenCountry } = {}) {
    const props = provinceProps(province);
    this.province = { ...props };
    this.close({ silent: true });
    if (onOpenCountry) this.onOpenCountry = onOpenCountry;

    const card = document.createElement('section');
    card.className = 'province-info-card';
    card.setAttribute('role', 'dialog');
    card.setAttribute('aria-label', '省份详情（只读）');
    card.dataset.provinceId = String(props.province_id ?? props.id ?? '');

    const isOccupied = occupied === undefined
      ? Boolean(props.controller_id && props.owner_id && String(props.controller_id) !== String(props.owner_id))
      : Boolean(occupied);

    /* ---------------------------------------------------------- 标题栏 */
    const head = document.createElement('header');
    head.className = 'pic-head';

    const titles = document.createElement('div');
    titles.className = 'pic-titles';

    const title = document.createElement('h3');
    title.className = 'pic-title';
    title.textContent = String(props.display_name || props.name || props.province_id || '未知省份');
    titles.appendChild(title);

    const idLine = document.createElement('span');
    idLine.className = 'pic-id';
    idLine.textContent = String(props.province_id ?? props.id ?? '—');
    titles.appendChild(idLine);

    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'pic-close';
    close.setAttribute('aria-label', '关闭省份详情');
    close.textContent = '×';
    close.addEventListener('click', () => this.close());

    head.append(titles, close);
    card.appendChild(head);

    /* ---------------------------------------------------------- 归属 / 占领徽章 */
    const badges = document.createElement('div');
    badges.className = 'pic-badges';

    const ownerBadge = document.createElement('span');
    ownerBadge.className = 'pic-badge pic-owner';
    ownerBadge.textContent = `归属 ${ownerName || String(props.owner_id || '无主')}`;
    badges.appendChild(ownerBadge);

    if (isOccupied) {
      const occupyBadge = document.createElement('span');
      occupyBadge.className = 'pic-badge pic-occupy';
      occupyBadge.textContent = `占领 ${controllerName || String(props.controller_id || '未知')}`;
      badges.appendChild(occupyBadge);
    }

    const phase = document.createElement('span');
    phase.className = 'pic-badge pic-phase';
    phase.textContent = 'PHASE 1 · 只读';
    badges.appendChild(phase);
    card.appendChild(badges);

    /* ---------------------------------------------------------- 数据网格 */
    const grid = document.createElement('dl');
    grid.className = 'pic-grid';

    for (const row of METRIC_ROWS) {
      const cell = document.createElement('div');
      cell.className = 'pic-metric';
      cell.dataset.metric = row.key;

      const label = document.createElement('dt');
      label.textContent = row.label;
      const value = document.createElement('dd');
      const raw = props[row.key];
      value.textContent = `${fmt(raw, row.digits)}${row.unit}`;
      cell.append(label, value);
      grid.appendChild(cell);
    }

    const terrainCell = document.createElement('div');
    terrainCell.className = 'pic-metric';
    terrainCell.dataset.metric = 'terrain';
    const terrainLabelEl = document.createElement('dt');
    terrainLabelEl.textContent = '地形';
    const terrainValue = document.createElement('dd');
    terrainValue.textContent = terrainLabel(props.terrain);
    terrainCell.append(terrainLabelEl, terrainValue);
    grid.appendChild(terrainCell);

    card.appendChild(grid);

    /* ---------------------------------------------------------- 底部操作 */
    const foot = document.createElement('footer');
    foot.className = 'pic-foot';

    const ownerCode = document.createElement('span');
    ownerCode.className = 'pic-owner-code';
    ownerCode.textContent = String(props.owner_id || '—');
    foot.appendChild(ownerCode);

    const action = document.createElement('button');
    action.type = 'button';
    action.className = 'pic-action';
    action.textContent = '打开所属国外交';
    action.disabled = !props.owner_id;
    action.addEventListener('click', () => {
      const code = String(this.province?.owner_id || '');
      if (!code) return;
      this.onOpenCountry(code);
    });
    foot.appendChild(action);
    card.appendChild(foot);

    this.host.appendChild(card);
    this.card = card;
    document.addEventListener('keydown', this._onKeydown);
    this._position(point);
    return card;
  }

  /** 依据点击点定位浮卡并避开左侧政务面板、顶栏与右下角图层条。 */
  _position(point) {
    if (!this.card || !this.host) return;
    const hostRect = this.host.getBoundingClientRect();
    const width = this.card.offsetWidth || 308;
    const height = this.card.offsetHeight || 280;
    const margin = 14;

    let minLeft = margin;
    const dockEl = document.getElementById('dock');
    if (dockEl && !document.body.classList.contains('dock-collapsed') && !document.body.classList.contains('hud-hidden')) {
      const dockRect = dockEl.getBoundingClientRect();
      if (dockRect.width > 0 && dockRect.right > hostRect.left) {
        minLeft = Math.max(margin, dockRect.right - hostRect.left + 14);
      }
    }
    let minTop = margin;
    const topEl = document.getElementById('topbar');
    if (topEl && !document.body.classList.contains('hud-hidden')) {
      const topRect = topEl.getBoundingClientRect();
      if (topRect.height > 0) minTop = Math.max(margin, topRect.bottom - hostRect.top + 48);
    }
    const maxLeft = Math.max(minLeft, hostRect.width - width - margin);
    const maxTop = Math.max(minTop, hostRect.height - height - 66);

    let left = maxLeft;
    let top = minTop;
    if (point && Number.isFinite(point.x) && Number.isFinite(point.y)) {
      left = point.x + 18;
      top = point.y - height / 2;
      if (left + width + margin > hostRect.width) left = point.x - width - 18;
    }
    left = Math.max(minLeft, Math.min(left, maxLeft));
    top = Math.max(minTop, Math.min(top, maxTop));

    this.card.style.left = `${Math.round(left)}px`;
    this.card.style.top = `${Math.round(top)}px`;
    this.card.classList.add('is-open');
  }

  /** 关闭浮卡；silent 用于内部重建时跳过 onClose 回调。 */
  close({ silent = false } = {}) {
    if (!this.card) return;
    const card = this.card;
    this.card = null;
    document.removeEventListener('keydown', this._onKeydown);
    card.classList.remove('is-open');
    card.remove();
    if (!silent) {
      const province = this.province;
      this.province = null;
      this.onClose(province);
    } else {
      this.province = null;
    }
  }

  destroy() {
    document.removeEventListener('keydown', this._onKeydown);
    if (this.card) {
      this.card.remove();
      this.card = null;
    }
    this.province = null;
    this.onOpenCountry = () => {};
    this.onClose = () => {};
  }
}

export default ProvinceDetailPanel;
