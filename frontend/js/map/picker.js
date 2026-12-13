/* ==========================================================================
   picker.js — O(1) 省份拾取（零射线检测）

   provinces_id.png 载入后一次性绘入全分辨率离屏 Canvas（4096 × 2048，
   imageSmoothingEnabled = false），逐像素解码为 Uint16Array（4096×2048×2B = 16 MB）。
   不再降采样：细碎公国 / 小岛的 1–2px 省份不会被采样丢掉。
   之后 pickAtUv(u, v) 只是数组索引，u 自动环绕支持东西经无缝循环。
   ========================================================================== */

const DEFAULT_WIDTH = 4096;
const DEFAULT_HEIGHT = 2048;

function wrap01(value) {
  return ((value % 1) + 1) % 1;
}

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

export class ProvincePicker {
  /**
   * @param {object} [options]
   * @param {number} [options.width=4096] 缓存宽（与 provinces_id.png 同分辨率）
   * @param {number} [options.height=2048]
   */
  constructor({ width = DEFAULT_WIDTH, height = DEFAULT_HEIGHT } = {}) {
    this.width = width;
    this.height = height;
    this.pixels = null;
    this.byIdx = new Map();
    this.ownerOfIdx = new Map();
    this.ready = false;
  }

  /**
   * 一次性栅格化 provinces_id.png（全分辨率，不降采样）。
   * @param {HTMLImageElement|HTMLCanvasElement|ImageBitmap} image
   */
  load(image) {
    if (!image) throw new Error('provinces_id 贴图缺失，无法构建拾取缓存。');
    const canvas = document.createElement('canvas');
    canvas.width = this.width;
    canvas.height = this.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('无法创建 2D 上下文：省份拾取不可用。');
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.drawImage(image, 0, 0, this.width, this.height);
    const rgba = ctx.getImageData(0, 0, this.width, this.height).data;
    /* 小端 RGB → idx 直接存 Uint16Array（idx 上限 65535），拾取时零解码。 */
    const pixels = new Uint16Array(this.width * this.height);
    for (let i = 0, p = 0; i < pixels.length; i += 1, p += 4) {
      const idx = rgba[p] + (rgba[p + 1] << 8) + (rgba[p + 2] << 16);
      pixels[i] = idx > 0xffff ? 0 : idx;
    }
    this.pixels = pixels;
    this.ready = true;
    return this;
  }

  /**
   * 绑定省份索引：idx → province，并缓存 ownerId。
   * @param {Array<object>} provinces
   * @param {(province: object) => string} [ownerResolver]
   */
  setProvinces(provinces, ownerResolver = null) {
    this.byIdx.clear();
    this.ownerOfIdx.clear();
    for (const province of provinces || []) {
      const idx = Math.floor(Number(province?.idx));
      if (!Number.isFinite(idx) || idx < 1) continue;
      this.byIdx.set(idx, province);
      const owner = ownerResolver ? ownerResolver(province) : province.owner_id;
      this.ownerOfIdx.set(idx, String(owner || ''));
    }
  }

  /** 更新单个省份的 owner 缓存（setStates / 占领变更后调用）。 */
  setOwner(idx, ownerId) {
    this.ownerOfIdx.set(Math.floor(Number(idx)), String(ownerId || ''));
  }

  /**
   * 贴图 uv → 省份。u 自动 ((u % 1) + 1) % 1 环绕，v 钳制到 [0, 1]。
   * @param {number} u
   * @param {number} v
   * @returns {{ idx: number, province: object|null, ownerId: string } | null}
   */
  pickAtUv(u, v) {
    if (!this.ready || !this.pixels) return null;
    const x = Math.min(this.width - 1, Math.floor(wrap01(u) * this.width));
    const y = Math.min(this.height - 1, Math.floor(clamp01(v) * this.height));
    const idx = this.pixels[y * this.width + x];
    if (idx <= 0) return { idx: 0, province: null, ownerId: '' };
    const province = this.byIdx.get(idx) || null;
    return {
      idx,
      province,
      ownerId: this.ownerOfIdx.get(idx) || String(province?.owner_id || ''),
    };
  }

  /** 直接按屏幕坐标拾取（client 坐标）。 */
  pickAtScreen(renderer, clientX, clientY) {
    if (!renderer) return null;
    const uv = renderer.screenToUv(clientX, clientY);
    return this.pickAtUv(uv.u, uv.v);
  }

  /** 原始 RGB（调试 / uv 约定自校准用）。 */
  rgbAtUv(u, v) {
    if (!this.ready || !this.pixels) return null;
    const x = Math.min(this.width - 1, Math.floor(wrap01(u) * this.width));
    const y = Math.min(this.height - 1, Math.floor(clamp01(v) * this.height));
    const idx = this.pixels[y * this.width + x];
    return [idx & 0xff, (idx >> 8) & 0xff, (idx >> 16) & 0xff];
  }

  dispose() {
    this.pixels = null;
    this.byIdx.clear();
    this.ownerOfIdx.clear();
    this.ready = false;
  }
}

export default ProvincePicker;
