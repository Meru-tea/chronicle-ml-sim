/**
 * labels.js — 零 glyph 依赖的 DOM 标签叠加层。
 *
 * 设计要点：
 *  - 不使用 MapLibre ``symbol`` 图层，因此样式里不需要任何 glyph PBF/字体服务；
 *  - 国家标签复用既有 ``.country-label`` 视觉（.cl-name / .cl-chip），
 *    由 ``map.project([lng, lat])`` 在 move / zoom / resize 时实时定位；
 *  - ``zoom >= 5`` 才显示省名标签，低缩放时只保留国家芯片；
 *  - 内置屏幕矩形碰撞避让，玩家国 / 邻国 / 选中省拥有更高优先级；
 *  - 指针事件全部关闭，交互仍由 MapLibre 图层承担。
 */

/** 屏幕矩形相交（含 padding 容差）。 */
function overlaps(a, b, padding = 3) {
  return !(
    a.right + padding <= b.left ||
    b.right + padding <= a.left ||
    a.bottom + padding <= b.top ||
    b.bottom + padding <= a.top
  );
}

function clampText(value, fallback = '') {
  const text = String(value ?? '').trim();
  return text || fallback;
}

/** 标签项：``{ key, text, sub, lngLat, minZoom, priority }``。 */
function makeItem(kind, spec) {
  return {
    kind,
    key: String(spec.key ?? spec.code ?? spec.id ?? ''),
    text: clampText(spec.text ?? spec.name ?? spec.displayName, '未命名'),
    sub: clampText(spec.sub ?? spec.chip, ''),
    lngLat: Array.isArray(spec.lngLat) ? [Number(spec.lngLat[0]), Number(spec.lngLat[1])] : null,
    minZoom: Number.isFinite(Number(spec.minZoom)) ? Number(spec.minZoom) : 0,
    priority: Number.isFinite(Number(spec.priority)) ? Number(spec.priority) : 0,
    isPlayer: Boolean(spec.isPlayer),
    ...(spec.extra || {}),
  };
}

export class MapLabelOverlay {
  /**
   * @param {object} map MapLibre 实例
   * @param {object} options ``{ container, theme }``
   */
  constructor(map, { container, theme } = {}) {
    this.map = map;
    this.theme = theme || {};
    this.host = container || map.getContainer();
    this.layer = document.createElement('div');
    this.layer.className = 'ml-label-layer';
    this.layer.setAttribute('aria-hidden', 'true');
    this.host.appendChild(this.layer);

    this.countryItems = [];
    this.provinceItems = [];
    this.records = new Map();
    this.frame = 0;
    this.visible = true;
    this._onMove = () => this.schedule();
    this._onZoom = () => this.schedule();
    this._onResize = () => this.schedule();

    map.on('move', this._onMove);
    map.on('zoom', this._onZoom);
    map.on('resize', this._onResize);
  }

  /** 批量设置国家标签（会重建元素，仅在时代切换时调用）。 */
  setCountries(items) {
    this.countryItems = (items || [])
      .map((item) => makeItem('country', item))
      .filter((item) => item.lngLat && Number.isFinite(item.lngLat[0]) && Number.isFinite(item.lngLat[1]))
      .sort((a, b) => b.priority - a.priority);
    this._rebuild();
  }

  /** 批量设置省名标签（仅在时代切换时调用）。 */
  setProvinces(items) {
    this.provinceItems = (items || [])
      .map((item) => makeItem('province', item))
      .filter((item) => item.lngLat && Number.isFinite(item.lngLat[0]) && Number.isFinite(item.lngLat[1]))
      .sort((a, b) => b.priority - a.priority);
    this._rebuild();
  }

  /** 单个省份标签改名（Phase 1 只读，仅用于占领态后缀）。 */
  renameProvince(provinceId, text) {
    const record = this.records.get(`province:${provinceId}`);
    if (!record) return;
    const label = record.el.querySelector('.ml-province-name');
    if (label) label.textContent = clampText(text, '未命名');
  }

  schedule() {
    if (!this.visible || this.frame) return;
    const raf = globalThis.requestAnimationFrame?.bind(globalThis);
    if (!raf) {
      this.update();
      return;
    }
    this.frame = raf(() => {
      this.frame = 0;
      this.update();
    });
  }

  setVisible(visible) {
    this.visible = Boolean(visible);
    this.layer.hidden = !this.visible;
    if (this.visible) this.schedule();
  }

  /** 重新计算全部标签的屏幕位置与碰撞。 */
  update() {
    if (!this.map || !this.visible) return;
    const zoom = this.map.getZoom();
    const host = this.map.getContainer();
    const width = host.clientWidth || 1;
    const height = host.clientHeight || 1;
    const placed = [];

    const place = (item, record, priorityHint) => {
      const anchor = record;
      if (!anchor) return;
      if (zoom < item.minZoom || zoom + 1e-6 < priorityHint.minZoom) {
        this._hide(anchor.el);
        return;
      }
      const point = this.map.project(item.lngLat);
      const halfW = anchor.width / 2;
      const halfH = anchor.height / 2;
      if (
        !Number.isFinite(point.x) ||
        !Number.isFinite(point.y) ||
        point.x < -halfW ||
        point.y < -halfH ||
        point.x > width + halfW ||
        point.y > height + halfH
      ) {
        this._hide(anchor.el);
        return;
      }
      const rect = {
        left: point.x - halfW,
        top: point.y - halfH,
        right: point.x + halfW,
        bottom: point.y + halfH,
      };
      for (const other of placed) {
        if (overlaps(rect, other)) {
          this._hide(anchor.el);
          return;
        }
      }
      anchor.el.style.transform = `translate3d(${Math.round(point.x - halfW)}px, ${Math.round(point.y - halfH)}px, 0)`;
      anchor.el.classList.add('is-visible');
      placed.push(rect);
    };

    // 1) 国家芯片：优先级 + 玩家国加成。
    for (const item of this.countryItems) {
      const record = this.records.get(`country:${item.key}`);
      if (record) place(item, record, item);
    }

    // 2) 省名：仅 zoom >= 5，且限制给最靠前的 90 个，避免 DOM 抖动。
    if (zoom >= 5) {
      let placedProvinces = 0;
      for (const item of this.provinceItems) {
        if (placedProvinces >= 90) break;
        const record = this.records.get(`province:${item.key}`);
        if (!record) continue;
        const point = this.map.project(item.lngLat);
        if (point.x < 0 || point.y < 0 || point.x > width || point.y > height) {
          this._hide(record.el);
          continue;
        }
        place(item, record, { minZoom: 5 });
        if (record.el.classList.contains('is-visible')) placedProvinces += 1;
      }
    } else {
      for (const item of this.provinceItems) {
        const record = this.records.get(`province:${item.key}`);
        if (record) this._hide(record.el);
      }
    }
  }

  _hide(el) {
    el.classList.remove('is-visible');
  }

  _rebuild() {
    for (const record of this.records.values()) record.el.remove();
    this.records.clear();

    for (const item of this.countryItems) {
      const el = document.createElement('div');
      el.className = 'ml-country-label country-label';
      if (item.isPlayer) el.classList.add('is-player');
      el.dataset.code = item.key;

      const name = document.createElement('span');
      name.className = 'cl-name ml-country-name';
      name.textContent = item.text;
      el.appendChild(name);

      if (item.sub) {
        const chip = document.createElement('span');
        chip.className = 'cl-chip';
        chip.textContent = item.sub;
        el.appendChild(chip);
      }
      this._register(`country:${item.key}`, el);
    }

    for (const item of this.provinceItems) {
      const el = document.createElement('div');
      el.className = 'ml-province-label';
      el.dataset.provinceId = item.key;
      if (item.occupied) el.classList.add('is-occupied');

      const name = document.createElement('span');
      name.className = 'ml-province-name';
      name.textContent = item.text;
      el.appendChild(name);
      this._register(`province:${item.key}`, el);
    }

    this.schedule();
  }

  _register(key, el) {
    el.style.visibility = 'hidden';
    this.layer.appendChild(el);
    const width = el.offsetWidth || 0;
    const height = el.offsetHeight || 0;
    el.style.visibility = '';
    this.records.set(key, { el, width, height });
  }

  destroy() {
    if (!this.map) return;
    this.map.off('move', this._onMove);
    this.map.off('zoom', this._onZoom);
    this.map.off('resize', this._onResize);
    if (this.frame && globalThis.cancelAnimationFrame) globalThis.cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.layer.remove();
    this.records.clear();
    this.countryItems = [];
    this.provinceItems = [];
    this.map = null;
  }
}

export default MapLabelOverlay;
