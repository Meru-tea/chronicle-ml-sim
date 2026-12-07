/**
 * layers.js — 《Imperator: Rome》三原理（地形底纹 / 政治疆域 / 专题热力）图层堆栈。
 *
 * 自下而上的安装顺序严格固定：
 *   bg → relief → paper → prov-fill → prov-hatch
 *   → country-inner-1/2/3 → country-glow → country-edge
 *   → prov-line → diplo-arcs → war-front → selection
 *
 * 所有几何都以内存对象注入 GeoJSON source，全部贴图取自本地 assets，
 * 不请求任何在线瓦片 / 字体 / 精灵（样式无 glyphs，标签由 DOM 叠加层负责）。
 */

import { MODE_FILL_OPACITY, resolveCountryColor, MAP_THEME_FALLBACK } from './feature-state.js';

/** 图层 id 常量（engine / tests 共用，避免散落字符串）。 */
export const LAYER_IDS = Object.freeze({
  background: 'bg',
  relief: 'relief',
  paper: 'paper',
  provinceFill: 'prov-fill',
  provinceHatch: 'prov-hatch',
  countryInner1: 'country-inner-1',
  countryInner2: 'country-inner-2',
  countryInner3: 'country-inner-3',
  countryGlow: 'country-glow',
  countryEdge: 'country-edge',
  provinceLines: 'prov-line',
  diploArcs: 'diplo-arcs',
  diploArcsDashed: 'diplo-arcs-dash',
  warFront: 'war-front',
  selection: 'selection',
});

/** Source id 常量。 */
export const SOURCE_IDS = Object.freeze({
  relief: 'relief',
  paper: 'paper',
  provinces: 'provinces',
  innerBuffers: 'country-inner-buffers',
  countryBorders: 'country-borders',
  provinceLines: 'province-lines',
  diploArcs: 'diplo-arcs',
  warFront: 'war-front',
});

/** 完整图层堆栈顺序（自下而上），供 diagnostics / 验收断言使用。 */
export const LAYER_ORDER = Object.freeze([
  LAYER_IDS.background,
  LAYER_IDS.relief,
  LAYER_IDS.paper,
  LAYER_IDS.provinceFill,
  LAYER_IDS.provinceHatch,
  LAYER_IDS.countryInner1,
  LAYER_IDS.countryInner2,
  LAYER_IDS.countryInner3,
  LAYER_IDS.countryGlow,
  LAYER_IDS.countryEdge,
  LAYER_IDS.provinceLines,
  LAYER_IDS.diploArcs,
  LAYER_IDS.diploArcsDashed,
  LAYER_IDS.warFront,
  LAYER_IDS.selection,
]);

/** 世界经纬度包围盒（relief / paper 两张 image source 的贴图坐标）。 */
export const WORLD_IMAGE_COORDINATES = Object.freeze([
  [-180, 85],
  [180, 85],
  [180, -85],
  [-180, -85],
]);

/**
 * 本地资产相对路径 → 绝对 URL（运行时解析，源码中不出现任何协议字面量）。
 *
 * @param {string} assetsBase 形如 ``./assets`` 的目录
 * @param {string} relativePath 形如 ``textures/paper.png`` 的文件
 * @returns {string} 可交给 MapLibre image source / sprite 的绝对 URL
 */
export function resolveAssetUrl(assetsBase, relativePath) {
  const base = String(assetsBase || './assets').replace(/\/+$/, '');
  const relative = `${base}/${String(relativePath || '').replace(/^\/+/, '')}`;
  try {
    return new URL(relative, globalThis.location.href).href;
  } catch {
    return relative;
  }
}

/** 空 GeoJSON：外交弧线 / 战线在无数据时的占位。 */
export function emptyFeatureCollection() {
  return { type: 'FeatureCollection', features: [] };
}

/** 解析传给 installMapLayers 的 GameCollection；缺项返回空集合。 */
function asFeatureCollection(value, label) {
  if (!value) return emptyFeatureCollection();
  if (value.type === 'FeatureCollection' && Array.isArray(value.features)) {
    return { type: 'FeatureCollection', features: value.features };
  }
  if (Array.isArray(value)) {
    return { type: 'FeatureCollection', features: value };
  }
  throw new Error(`${label} 需要 FeatureCollection。`);
}

/**
 * 预处理国家内缩缓冲：补齐 ``buffer_id = "<owner_id>__<tier>"`` 与默认 ``owner_color``，
 * 以便 ``promoteId: "buffer_id"`` 之后可以零重建地批量写入 feature-state。
 *
 * @param {object} bundle GeoJSON FeatureCollection
 * @param {object} theme 主题
 * @returns {{ collection: object, features: object[] }}
 */
export function prepareInnerBuffers(bundle, theme = MAP_THEME_FALLBACK) {
  const collection = asFeatureCollection(bundle, 'country-inner-buffers');
  const features = collection.features.map((feature, index) => {
    const props = feature.properties || {};
    const ownerId = String(props.owner_id || props.code || `BG_${index}`);
    const tier = Number.isFinite(Number(props.tier)) ? Number(props.tier) : 1;
    return {
      ...feature,
      properties: {
        ...props,
        owner_id: ownerId,
        tier,
        buffer_id: props.buffer_id || `${ownerId}__${tier}`,
        owner_color: resolveCountryColor(ownerId, theme),
      },
    };
  });
  return { collection: { type: 'FeatureCollection', features }, features };
}

/** 给国界 / 省界线要素补 owner_color（渐变线条配色，无需 feature-state id）。 */
function withOwnerColor(bundle, theme, label) {
  const collection = asFeatureCollection(bundle, label);
  const features = collection.features.map((feature) => {
    const props = feature.properties || {};
    const ownerId = String(props.owner_id || props.code || '');
    return {
      ...feature,
      properties: {
        ...props,
        owner_id: ownerId,
        owner_color: resolveCountryColor(ownerId, theme),
      },
    };
  });
  return { type: 'FeatureCollection', features };
}

function addSourceOnce(map, id, definition) {
  if (map.getSource(id)) return;
  map.addSource(id, definition);
}

function addLayerOnce(map, layer) {
  if (map.getLayer(layer.id)) return;
  map.addLayer(layer);
}

/**
 * 安装完整图层堆栈。
 *
 * @param {object} map MapLibre 实例（style 已 load）
 * @param {object} options ``{ assetsBase, geojsonBundle, theme }``
 * @returns {{ layers: string[], innerBuffers: object[], ownerColors: object }}
 */
export function installMapLayers(map, { assetsBase = './assets', geojsonBundle = {}, theme } = {}) {
  if (!map) throw new Error('installMapLayers 需要 MapLibre 实例。');
  const palette = theme || MAP_THEME_FALLBACK;
  const bundle = geojsonBundle || {};

  const provinces = asFeatureCollection(bundle.provinces, 'provinces');
  const innerBuffers = prepareInnerBuffers(bundle.countryInnerBuffers, palette);
  const countryBorders = withOwnerColor(bundle.countryBorders, palette, 'country-borders');
  const provinceLines = withOwnerColor(bundle.provinceLines, palette, 'province-lines');

  /* ------------------------------------------------------------ sources */
  addSourceOnce(map, SOURCE_IDS.relief, {
    type: 'image',
    url: resolveAssetUrl(assetsBase, 'textures/relief_world.png'),
    coordinates: WORLD_IMAGE_COORDINATES.map((point) => [...point]),
  });
  addSourceOnce(map, SOURCE_IDS.paper, {
    type: 'image',
    url: resolveAssetUrl(assetsBase, 'textures/paper.png'),
    coordinates: WORLD_IMAGE_COORDINATES.map((point) => [...point]),
  });
  addSourceOnce(map, SOURCE_IDS.provinces, {
    type: 'geojson',
    data: provinces,
    promoteId: 'province_id',
  });
  addSourceOnce(map, SOURCE_IDS.innerBuffers, {
    type: 'geojson',
    data: innerBuffers.collection,
    promoteId: 'buffer_id',
  });
  addSourceOnce(map, SOURCE_IDS.countryBorders, { type: 'geojson', data: countryBorders });
  addSourceOnce(map, SOURCE_IDS.provinceLines, { type: 'geojson', data: provinceLines });
  addSourceOnce(map, SOURCE_IDS.diploArcs, { type: 'geojson', data: emptyFeatureCollection() });
  addSourceOnce(map, SOURCE_IDS.warFront, { type: 'geojson', data: emptyFeatureCollection() });

  /* ------------------------------------------------------------- layers */

  // 1. 背景海洋：MapLibre style 的底色层。
  addLayerOnce(map, {
    id: LAYER_IDS.background,
    type: 'background',
    paint: { 'background-color': '#0b1a17' },
  });

  // 2. 世界山体阴影（离线 1024×512 灰度/暖褐合成图）。
  addLayerOnce(map, {
    id: LAYER_IDS.relief,
    type: 'raster',
    source: SOURCE_IDS.relief,
    paint: { 'raster-opacity': 0.42, 'raster-fade-duration': 0 },
  });

  // 3. 羊皮纸纤维（极低不透明度，压住纯色海洋的塑料感）。
  addLayerOnce(map, {
    id: LAYER_IDS.paper,
    type: 'raster',
    source: SOURCE_IDS.paper,
    paint: { 'raster-opacity': 0.1, 'raster-fade-duration': 0 },
  });

  // 4. 省份政治填充：专题色 → 归属色 → 中性底色。
  addLayerOnce(map, {
    id: LAYER_IDS.provinceFill,
    type: 'fill',
    source: SOURCE_IDS.provinces,
    paint: {
      'fill-color': [
        'coalesce',
        ['feature-state', 'mode_color'],
        ['feature-state', 'owner_color'],
        '#47554b',
      ],
      'fill-opacity': MODE_FILL_OPACITY.political,
      'fill-antialias': true,
    },
  });

  // 5. 占领斜纹：仅 occupier_pattern 为真的省份显形。
  addLayerOnce(map, {
    id: LAYER_IDS.provinceHatch,
    type: 'fill',
    source: SOURCE_IDS.provinces,
    paint: {
      'fill-pattern': 'hatch',
      'fill-opacity': ['case', ['boolean', ['feature-state', 'occupier_pattern'], false], 0.88, 0],
    },
  });

  // 6. 国界向内羽化：三档负缓冲，越低层越实（外实内虚）。
  for (const tier of [1, 2, 3]) {
    addLayerOnce(map, {
      id: LAYER_IDS[`countryInner${tier}`],
      type: 'fill',
      source: SOURCE_IDS.innerBuffers,
      filter: ['==', ['get', 'tier'], tier],
      paint: {
        'fill-color': [
          'coalesce',
          ['feature-state', 'owner_color'],
          ['get', 'owner_color'],
          '#6d7a6a',
        ],
        'fill-opacity': [0.34, 0.18, 0.09][tier - 1],
        'fill-antialias': true,
      },
    });
  }

  // 7. 国界光晕（柔和扩散）。
  addLayerOnce(map, {
    id: LAYER_IDS.countryGlow,
    type: 'line',
    source: SOURCE_IDS.countryBorders,
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: {
      'line-color': ['coalesce', ['get', 'owner_color'], '#6d7a6a'],
      'line-width': 4.5,
      'line-blur': 4,
      'line-opacity': 0.28,
    },
  });

  // 8. 国界锐利实线。
  addLayerOnce(map, {
    id: LAYER_IDS.countryEdge,
    type: 'line',
    source: SOURCE_IDS.countryBorders,
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: {
      'line-color': ['coalesce', ['get', 'owner_color'], '#8d9a8a'],
      'line-width': ['interpolate', ['linear'], ['zoom'], 2, 1.6, 7, 3.4],
      'line-opacity': 0.92,
    },
  });

  // 9. 国内省界虚线。
  addLayerOnce(map, {
    id: LAYER_IDS.provinceLines,
    type: 'line',
    source: SOURCE_IDS.provinceLines,
    layout: { 'line-cap': 'butt', 'line-join': 'round' },
    paint: {
      'line-color': '#1e2420',
      'line-width': 0.6,
      'line-opacity': 0.45,
      'line-dasharray': [2, 3],
    },
  });

  // 10. 外交连线：line-dasharray 不是 data-driven 属性，故拆成实线 / 虚线两层，
  //     两层都按要素 ``color`` 上色，虚线层以 ``dashed === true`` 过滤。
  addLayerOnce(map, {
    id: LAYER_IDS.diploArcs,
    type: 'line',
    source: SOURCE_IDS.diploArcs,
    filter: ['!=', ['get', 'dashed'], true],
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: {
      'line-color': ['coalesce', ['get', 'color'], '#8d9aa3'],
      'line-width': ['interpolate', ['linear'], ['zoom'], 2, 1.1, 7, 2.4],
      'line-opacity': 0.72,
      'line-blur': 0.4,
    },
  });

  addLayerOnce(map, {
    id: LAYER_IDS.diploArcsDashed,
    type: 'line',
    source: SOURCE_IDS.diploArcs,
    filter: ['==', ['get', 'dashed'], true],
    layout: { 'line-cap': 'butt', 'line-join': 'round' },
    paint: {
      'line-color': ['coalesce', ['get', 'color'], '#c24a3f'],
      'line-width': ['interpolate', ['linear'], ['zoom'], 2, 1.1, 7, 2.2],
      'line-opacity': 0.66,
      'line-dasharray': [2, 2],
    },
  });

  // 11. 战时前线（危险色虚线）。
  addLayerOnce(map, {
    id: LAYER_IDS.warFront,
    type: 'line',
    source: SOURCE_IDS.warFront,
    layout: { 'line-cap': 'butt', 'line-join': 'round' },
    paint: {
      'line-color': palette.danger || '#c24a3f',
      'line-width': ['interpolate', ['linear'], ['zoom'], 2, 2.2, 7, 4.2],
      'line-opacity': 0.86,
      'line-dasharray': [3, 2],
    },
  });

  // 12. 选中 / 悬停轮廓（feature-state.highlight_state 驱动）。
  addLayerOnce(map, {
    id: LAYER_IDS.selection,
    type: 'line',
    source: SOURCE_IDS.provinces,
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: {
      'line-color': [
        'case',
        ['==', ['feature-state', 'highlight_state'], 'selected'],
        palette.accentStrong || '#dda76a',
        ['==', ['feature-state', 'highlight_state'], 'hover'],
        palette.accent || '#c08548',
        'rgba(0, 0, 0, 0)',
      ],
      'line-width': [
        'case',
        ['==', ['feature-state', 'highlight_state'], 'selected'],
        2.6,
        ['==', ['feature-state', 'highlight_state'], 'hover'],
        1.4,
        0,
      ],
      'line-opacity': 0.95,
    },
  });

  return {
    layers: LAYER_ORDER.slice(),
    innerBuffers: innerBuffers.features,
    ownerColors: {
      countries: countryBorders.features.map((feature) => ({
        owner_id: feature.properties?.owner_id,
        owner_color: feature.properties?.owner_color,
      })),
      provinceLines: provinceLines.features.length,
    },
  };
}

export default installMapLayers;
