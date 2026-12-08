/* ==========================================================================
   picker.js — O(1) 省份拾取（零射线检测）

   provinces_id.png 载入后一次性绘入离屏 Canvas（下采样至 2048 × 1024，
   imageSmoothingEnabled = false）并缓存 Uint8ClampedArray；之后 pickAtUv(u, v)
   只是数组索引 + RGB → idx 解码，u 自动环绕支持东西经无缝循环。
   ========================================================================== */

const DEFAULT_WIDTH = 2048;
const DEFAULT_HEIGHT = 1024;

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
   * @param {number} [options.width=2048] 离屏缓存宽（源图 4096 的一半）
   * @param {number} [options.height=1024]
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
   * 一次性栅格化 provinces_id.png。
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
    this.pixels = ctx.getImageData(0, 0, this.width, this.height).data;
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
    const offset = (y * this.width + x) * 4;
    const r = this.pixels[offset];
    const g = this.pixels[offset + 1];
    const b = this.pixels[offset + 2];
    const idx = r + g * 256 + b * 65536;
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
    const offset = (y * this.width + x) * 4;
    return [this.pixels[offset], this.pixels[offset + 1], this.pixels[offset + 2]];
  }

  dispose() {
    this.pixels = null;
    this.byIdx.clear();
    this.ownerOfIdx.clear();
    this.ready = false;
  }
}

export default ProvincePicker;
