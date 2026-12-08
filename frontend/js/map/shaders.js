/* ==========================================================================
   shaders.js — Imperator: Rome 风格地图着色器（GLSL ES 1.00 语法，WebGL1/2 通用）

   四大核心视觉特性：
     1. 外实内虚动态渐变国界 + 省界虚线
        · 4/8 邻域采样 provinces_id.png 查 LUT ownerId，异国 → 深暖墨外实线；
        · 外实线由 SDF 连续描墨（d_country）+ 探测命中锐化两层合成，
          任何缩放倍率下不断裂、不发虚，小国与 HRE_MINOR 不连续飞地边缘同样锐利；
        · 向内羽化带：靠近外缘保持高饱和浓色（手绘水彩渗边），向腹地按
          1.75 幂非线性衰减，充分透出羊皮纸肌理与山体阴影；
        · 同国省内虚线：远景完全隐去，中近景渐显极细暗褐手绘虚线。
     2. 双色斜纹占领：Row 1 occupyStrength > 0.01 时 45° 抗锯齿条纹交替
        Primary / Secondary，屏幕视觉宽度恒定，边缘柔和过渡。
     3. 地形与羊皮纸融合：政治色与 terrain_paper.png 做 Multiply + Soft-Light；
        海洋分支按 border_sdf.g 画深棕海岸线与近岸浅水晕渲；
        uEraStyle 微调四时代色调（era2 威尼斯复古海图暖调尤为细腻）；
        热力 / 地形模式末段做饱和度兜底，防发灰、防过曝。
     4. 悬停 / 选中反馈：悬停国微幅柔光提亮，选中省内缘柔和暖金描边。
   ========================================================================== */

export const MAP_VERTEX_SHADER = /* glsl */ `
varying vec2 vWorld;

void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorld = worldPosition.xy;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

export const MAP_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

uniform sampler2D uProvincesId;
uniform sampler2D uTerrain;
uniform sampler2D uBorderSdf;
uniform sampler2D uLut;

uniform vec2 uMapSize;
uniform vec2 uTexel;
uniform float uPxPerTexel;
uniform float uZoom;
uniform float uTime;
uniform float uEraStyle;
uniform float uRow3Mix;
uniform float uLutWidth;
uniform float uLutHeight;

uniform vec3 uInkColor;
uniform vec3 uCoastColor;
uniform vec3 uSeaDeep;
uniform vec3 uSeaShallow;
uniform vec3 uHighlight;
uniform vec3 uPaperTint;
uniform vec3 uProvinceLineColor;

varying vec2 vWorld;

/* ---------------------------------------------------------------- 解码 */

float decodeIdx(vec3 c) {
  float r = floor(c.r * 255.0 + 0.5);
  float g = floor(c.g * 255.0 + 0.5);
  float b = floor(c.b * 255.0 + 0.5);
  return r + g * 256.0 + b * 65536.0;
}

vec4 lutRow(float idx, float row) {
  vec2 uv = vec2((idx + 0.5) / uLutWidth, (row + 0.5) / uLutHeight);
  return texture2D(uLut, uv);
}

float ownerFromRow(vec4 row2) {
  float lo = floor(row2.r * 255.0 + 0.5);
  float hi = floor(row2.g * 255.0 + 0.5);
  return lo + hi * 256.0;
}

float bitAt(float flags, float n) {
  return mod(floor(flags / exp2(n)), 2.0);
}

/* ------------------------------------------------------------ 色彩工具 */

vec3 multiplyBlend(vec3 base, vec3 blend) {
  return base * blend;
}

vec3 softLight(vec3 base, vec3 blend) {
  vec3 dark = 2.0 * base * blend + base * base * (1.0 - 2.0 * blend);
  vec3 light = 2.0 * base * (1.0 - blend) + sqrt(max(base, vec3(0.0))) * (2.0 * blend - 1.0);
  vec3 pick = step(vec3(0.5), blend);
  return mix(dark, light, pick);
}

vec3 saturateColor(vec3 c, float amount) {
  float luma = dot(c, vec3(0.299, 0.587, 0.114));
  return mix(vec3(luma), c, amount);
}

/* ------------------------------------------------------- 邻域探测（8 向） */

void probe(
  vec2 uv,
  vec2 offset,
  float selfIdx,
  float selfOwner,
  float selfFlags,
  inout float foreign,
  inout float provDiff,
  inout float provRim,
  inout float countryRim
) {
  float nIdx = decodeIdx(texture2D(uProvincesId, uv + offset).rgb);
  if (abs(nIdx - selfIdx) < 0.5) return;
  vec4 n2 = lutRow(nIdx, 2.0);
  float nOwner = ownerFromRow(n2);
  float nFlags = floor(n2.b * 255.0 + 0.5);

  if (abs(nOwner - selfOwner) > 0.5) {
    /* 陆地—陆地异国边界才算国界；海岸线交给 SDF 分支。 */
    if (nIdx > 0.5 && selfIdx > 0.5) foreign = 1.0;
  } else {
    provDiff = 1.0;
  }

  /* 省内缘：悬停省（bit0）或选中省（bit1）任一侧命中即描边。 */
  if (bitAt(nFlags, 0.0) + bitAt(selfFlags, 0.0) + bitAt(nFlags, 1.0) + bitAt(selfFlags, 1.0) > 0.5) {
    provRim = 1.0;
  }
  /* 国缘：悬停国（bit2）或选中国（bit3）。 */
  if (bitAt(nFlags, 2.0) + bitAt(selfFlags, 2.0) + bitAt(nFlags, 3.0) + bitAt(selfFlags, 3.0) > 0.5) {
    countryRim = 1.0;
  }
}

/* 8 方向 × 2 半径：动态异国边界距离（返回命中的最小半径，未命中返回 -1）。 */
float foreignRadius(vec2 uv, vec2 dir, float r1, float r2, float selfOwner) {
  vec2 stepUv = dir * uTexel;
  float idxA = decodeIdx(texture2D(uProvincesId, uv + stepUv * r1).rgb);
  float ownerA = ownerFromRow(lutRow(idxA, 2.0));
  if (idxA > 0.5 && abs(ownerA - selfOwner) > 0.5) return r1;
  float idxB = decodeIdx(texture2D(uProvincesId, uv + stepUv * r2).rgb);
  float ownerB = ownerFromRow(lutRow(idxB, 2.0));
  if (idxB > 0.5 && abs(ownerB - selfOwner) > 0.5) return r2;
  return -1.0;
}

/* ------------------------------------------------------------------ 主体 */

void main() {
  vec2 uv = vec2(vWorld.x / uMapSize.x, 1.0 - vWorld.y / uMapSize.y);
  vec2 uvClamped = vec2(uv.x, clamp(uv.y, 0.0005, 0.9995));

  float era = uEraStyle;
  /* era2（威尼斯 1348）浅羊皮纸皮肤标记：海面暖调 / 腹地更透。 */
  float era2Skin = step(1.5, era) * (1.0 - step(2.5, era));

  vec4 sdf = texture2D(uBorderSdf, uvClamped);
  vec3 paper = texture2D(uTerrain, uvClamped).rgb * uPaperTint;

  float landMask = sdf.a;
  float idx = decodeIdx(texture2D(uProvincesId, uvClamped).rgb);
  if (landMask < 0.5 && idx < 0.5) idx = 0.0;

  vec4 row0 = lutRow(idx, 0.0);
  vec4 row1 = lutRow(idx, 1.0);
  vec4 row2 = lutRow(idx, 2.0);
  vec4 row3 = lutRow(idx, 3.0);

  float owner = ownerFromRow(row2);
  float flags = floor(row2.b * 255.0 + 0.5);
  float heat = row2.a;

  /* 屏幕像素 → 贴图像素步长：线宽随缩放保持恒定屏幕宽度。 */
  float pxPerTexel = max(uPxPerTexel, 0.0001);
  float lineTexels = clamp(1.35 / pxPerTexel, 0.5, 3.0);
  vec2 stepUv = uTexel * lineTexels;
  vec2 stepDiag = stepUv * 0.7071;

  float foreign = 0.0;
  float provDiff = 0.0;
  float provRim = 0.0;
  float countryRim = 0.0;

  probe(uvClamped, vec2(stepUv.x, 0.0), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(-stepUv.x, 0.0), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(0.0, stepUv.y), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(0.0, -stepUv.y), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(stepDiag.x, stepDiag.y), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(-stepDiag.x, stepDiag.y), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(stepDiag.x, -stepDiag.y), idx, owner, flags, foreign, provDiff, provRim, countryRim);
  probe(uvClamped, vec2(-stepDiag.x, -stepDiag.y), idx, owner, flags, foreign, provDiff, provRim, countryRim);

  /* ---------------- 动态异国边界距离 d_country（屏幕像素） ---------------- */
  /* 渗边带随缩放轻微加厚：远景约 42 屏幕像素，最大放大约 58，近看水彩渗边更饱满。 */
  float bandPx = mix(42.0, 58.0, clamp((uZoom - 2.0) / 6.0, 0.0, 1.0));
  float r1 = clamp(bandPx * 0.34 / pxPerTexel, 1.0, 24.0);
  float r2 = clamp(bandPx / pxPerTexel, 2.0, 48.0);
  float sdfDistPx = sdf.b * 32.0 * pxPerTexel;
  float dCountry = sdfDistPx;

  if (idx > 0.5 && sdfDistPx > bandPx * 1.05) {
    /* 腹地：静态 SDF 已足够，跳过 16 次动态采样。 */
    dCountry = sdfDistPx;
  } else if (idx > 0.5) {
    float hit = 1.0e9;
    float r;
    r = foreignRadius(uvClamped, vec2(1.0, 0.0), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(-1.0, 0.0), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(0.0, 1.0), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(0.0, -1.0), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(0.7071, 0.7071), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(-0.7071, 0.7071), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(0.7071, -0.7071), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    r = foreignRadius(uvClamped, vec2(-0.7071, -0.7071), r1, r2, owner); if (r > 0.0) hit = min(hit, r);
    if (hit < 1.0e8) dCountry = min(dCountry, hit * pxPerTexel);
  }

  /* 向内羽化：外缘浓（手绘水彩渗边），腹地按 1.75 幂非线性平滑衰减。 */
  float edgeBand = 1.0 - smoothstep(0.0, bandPx, dCountry);
  edgeBand = pow(edgeBand, 1.75);
  float edgeCore = 1.0 - smoothstep(0.0, bandPx * 0.26, dCountry);

  vec3 color;

  if (idx < 0.5) {
    /* ------------------------------------------------------------ 海洋 */
    float shoreDist = (sdf.g - 0.5) * 2.0 * 32.0;
    float coastWidth = clamp(1.5 / pxPerTexel, 0.6, 3.2);
    float coast = 1.0 - smoothstep(coastWidth, coastWidth + 1.0, abs(shoreDist));
    float shallow = 1.0 - smoothstep(0.0, 16.0, shoreDist);
    float haloRange = mix(5.0, 6.5, era2Skin);
    float halo = 1.0 - smoothstep(0.0, haloRange, shoreDist);

    vec3 sea = mix(uSeaDeep, uSeaShallow, shallow * 0.74);
    /* era2 威尼斯复古海图：海面掺一层棕绿旧海图调，海陆分界更利落。 */
    vec3 sepiaSea = mix(sea, vec3(0.86, 0.78, 0.60), 0.14);
    sea = mix(sea, sepiaSea, era2Skin);
    float paperMix = mix(0.30, 0.14, era2Skin);
    sea = mix(sea, paper * vec3(0.84, 0.89, 0.92), paperMix);
    /* 近岸浅水暖晕：era2 更宽更暖（细腻的金褐色晕渲），暗色时代收敛克制。 */
    vec3 haloWarm = mix(vec3(0.035, 0.03, 0.02), vec3(0.10, 0.078, 0.05), era2Skin);
    sea += haloWarm * halo;
    sea = mix(sea, uCoastColor, coast * 0.86);

    color = sea;
  } else {
    /* ------------------------------------------------------------ 陆地 */
    vec3 primary = row0.rgb;
    float fillOpacity = row0.a;

    /* 向内羽化：外缘更饱和更实（水彩渗边），紧贴外缘一圈微暗墨晕。 */
    vec3 saturated = saturateColor(primary, 1.0 + 0.62 * edgeBand);
    saturated = mix(saturated, saturated * 0.76, edgeCore * 0.5);
    /* era2 浅羊皮纸：腹地更透，阿尔卑斯 / 亚平宁 / 巴尔干山体阴影清晰可辨。 */
    float hinterland = mix(0.70, 0.62, era2Skin);
    float alpha = mix(fillOpacity * hinterland, min(1.0, fillOpacity + 0.26), edgeBand);

    /* Phase 2 双色斜纹占领（45° 抗锯齿条纹，屏幕视觉宽度恒定）。 */
    float occupy = row1.a;
    if (occupy > 0.01) {
      float diagonal = (vWorld.x + vWorld.y) * pxPerTexel;
      float period = 12.0;
      float tri = abs(fract(diagonal / period) - 0.5) * 2.0;
      /* 抗锯齿带宽钳制：高倍率下柔和不糊，低倍率下不闪烁成摩尔纹。 */
      float aa = clamp(1.2 / period, 0.06, 0.16);
      float stripe = smoothstep(0.5 - aa, 0.5 + aa, tri);
      saturated = mix(saturated, row1.rgb, stripe * occupy * 0.94);
      alpha = max(alpha, mix(alpha, 1.0, occupy * 0.38));
    }

    /* 地形与羊皮纸融合：Multiply 打底 + Soft-Light 提山体阴影。 */
    vec3 multiplied = multiplyBlend(paper, mix(vec3(1.0), saturated, 0.92));
    vec3 lit = softLight(multiplied, saturated);
    vec3 tinted = mix(multiplied, lit, 0.40);
    color = mix(paper, tinted, alpha);

    /* Row 3：动乱度轻微压暗（uRow3Mix 默认 0，保留扩展位）。 */
    float unrest = row3.g;
    color = mix(color, color * vec3(0.78, 0.62, 0.58), unrest * uRow3Mix);

    /* 热力 / 地形模式饱和度兜底：防发灰、防过曝（热力越高提饱和越多）。 */
    color = saturateColor(color, 1.05 + heat * 0.14);

    /* 热力标量：危机 / 异常模式下的呼吸脉动。 */
    float pulse = 0.5 + 0.5 * sin(uTime * 2.4 + vWorld.x * 0.02);
    color += saturated * heat * 0.05 * pulse;

    /* 同国省界：远景完全隐去，中近景渐显极细暗褐手绘虚线，绝不喧宾夺主。 */
    float provAlpha = smoothstep(3.6, 5.8, uZoom) * 0.36;
    if (provDiff > 0.5 && provAlpha > 0.003) {
      float dashPhase = fract((gl_FragCoord.x + gl_FragCoord.y) / 7.0);
      float dash = smoothstep(0.46, 0.56, dashPhase);
      color = mix(color, uProvinceLineColor, dash * provAlpha);
    }

    /* 外实线：SDF 连续描墨兜底（任何缩放不断裂不虚化）+ 探测命中锐化。 */
    float solidLine = 1.0 - smoothstep(0.55, 2.1, dCountry);
    color = mix(color, uInkColor, solidLine * 0.55);
    color = mix(color, uInkColor, foreign * 0.9);
  }

  /* --------------------------- 悬停 / 选中反馈 --------------------------- */
  /* 选中省：柔和暖金内缘描边；悬停省：淡金内缘。 */
  color = mix(color, uHighlight, provRim * 0.66);
  /* 悬停 / 选中国：边缘一道金线，克制不抢戏。 */
  color = mix(color, uHighlight, countryRim * 0.46);

  /* 整块微幅柔光提亮：悬停国最轻，选中省稍亮，均不遮盖底色。 */
  color = mix(color, uHighlight, bitAt(flags, 0.0) * 0.10);
  color = mix(color, uHighlight, bitAt(flags, 1.0) * 0.13);
  color = mix(color, uHighlight, bitAt(flags, 2.0) * 0.06);
  color = mix(color, uHighlight, bitAt(flags, 3.0) * 0.09);

  /* 四时代色调微调（era2 暖褐最浓，era4 近乎中性）。 */
  float warm = era < 1.5 ? 0.30 : (era < 2.5 ? 1.0 : (era < 3.5 ? 0.42 : 0.12));
  vec3 tint = mix(vec3(0.96, 1.0, 1.05), vec3(1.06, 1.0, 0.90), warm);
  color *= mix(vec3(1.0), tint, 0.55);

  gl_FragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
`;

/** 着色器 uniform 初值（渲染器按此建表，index.js 再按主题覆盖）。 */
export const MAP_UNIFORM_DEFAULTS = Object.freeze({
  uMapSize: [4096, 2048],
  uTexel: [1 / 4096, 1 / 2048],
  uPxPerTexel: 0.25,
  uZoom: 3,
  uTime: 0,
  uEraStyle: 3,
  uRow3Mix: 0,
  uLutWidth: 512,
  uLutHeight: 4,
  uInkColor: [0.09, 0.07, 0.05],
  uCoastColor: [0.24, 0.15, 0.09],
  uSeaDeep: [0.06, 0.13, 0.16],
  uSeaShallow: [0.24, 0.42, 0.44],
  uHighlight: [0.96, 0.78, 0.36],
  uPaperTint: [1, 1, 1],
  uProvinceLineColor: [0.16, 0.12, 0.09],
});

export default {
  MAP_VERTEX_SHADER,
  MAP_FRAGMENT_SHADER,
  MAP_UNIFORM_DEFAULTS,
};
