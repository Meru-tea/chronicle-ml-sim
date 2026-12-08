/**
 * map.js — 兼容重导出入口。
 *
 * 地图引擎本体已迁移到 js/map/（WebGL + 省份 LUT + 拾取器 + 标注层），
 * 本文件只为保持 `import { EraMap } from './map.js'` 的既有调用点可用。
 */

export { EraMap, default } from './map/index.js';
