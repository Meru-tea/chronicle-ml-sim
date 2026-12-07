"""离线地图纹理 / 精灵资产生成管线（Milestone 3A）。

一次运行产出 MapLibre 三原理样式层所需的全部位图资产（零外网依赖）：

* ``frontend/assets/sprites/sprite.png`` + ``sprite.json`` —— 1x 精灵图集，含
  16×16 无缝平铺的 45° 占领斜纹 ``hatch``（``fill-pattern: "hatch"``）。
* ``frontend/assets/sprites/sprite@2x.png`` + ``sprite@2x.json`` —— 2x 版本
  （``pixelRatio: 2``），供高 DPI 屏使用。
* ``frontend/assets/textures/paper.png`` —— 256×256 周期无缝可平铺羊皮纸纹理。
* ``frontend/assets/textures/relief_world.png`` —— 1024×512 世界陆域山体阴影
  （基于 ``data/maps/world_1994.geojson`` 光栅化 + 多尺度确定性噪声 + 西北向
  Sobel 斜光照），文件体积强制 ``<= 350 KB``。

确定性与可重复性
----------------
* 全部随机源使用固定种子的 ``numpy.random.default_rng``，无 ``random`` / 时间戳；
* 噪声通过频域（周期）或低频格点插值生成，尺寸与色彩映射均为纯函数；
* 多次运行产物字节一致（PNG 元数据仅保留必要信息）。

运行::

    python -m data_pipeline.geo.build_map_assets            # 生成全部资产
    python -m data_pipeline.geo.build_map_assets --quiet    # 只输出汇总
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT / "frontend"
SPRITE_DIR = FRONTEND_DIR / "assets" / "sprites"
TEXTURE_DIR = FRONTEND_DIR / "assets" / "textures"
WORLD_GEOJSON = ROOT / "data" / "maps" / "world_1994.geojson"

# 固定种子：任何改动都会让整套资产变化，故集中在此，禁止就地 new RandomState。
SEED = 20240617
RELIEF_MAX_BYTES = 350 * 1024
RELIEF_SIZE = (1024, 512)
RELIEF_BOUNDS = (-180.0, -85.0, 180.0, 85.0)  # (lon_min, lat_min, lon_max, lat_max)

# 复用四时代中性皮肤的材质色，保证与 tokens.css / map.css 一致。
OCEAN_RGB = (11, 26, 23)
OCEAN_COAST_RGB = (42, 74, 66)
LAND_RGB = (206, 195, 170)
LAND_HIGHLAND_RGB = (156, 139, 111)
HATCH_STRIPE_RGB = (194, 74, 63)       # --danger #c24a3f
HATCH_EDGE_RGB = (221, 167, 106)       # --accent-strong #dda76a
PAPER_RGB = (232, 225, 210)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _save_png(image: Image.Image, path: Path, *, palette_colors: int | None = None) -> int:
    """保存 PNG（optimize）并返回字节数；可选调色板量化以压缩体积。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = image
    if palette_colors is not None and out.mode in {"RGB", "RGBA"}:
        out = out.quantize(
            colors=int(palette_colors),
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
    out.save(path, format="PNG", optimize=True)
    return path.stat().st_size


def _periodic_value_noise(
    shape: tuple[int, int],
    cells: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """双线性插值的周期格点噪声，返回 [0, 1] 数组（左右上下自衔接）。"""
    rows, cols = shape
    cy, cx = cells
    grid = rng.random((cy + 1, cx + 1)).astype(np.float32)
    # 左右周期：最后一列复制第一列；上下保留梯度（地图纬度不环绕）。
    grid[:, -1] = grid[:, 0]
    lattice = Image.fromarray((grid * 255.0).astype(np.uint8), mode="L")
    resized = lattice.resize((cols, rows), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _multi_octave_noise(
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    octaves: Sequence[tuple[tuple[int, int], float]] = (
        ((9, 18), 0.44),
        ((18, 36), 0.28),
        ((36, 72), 0.18),
        ((72, 144), 0.10),
    ),
) -> np.ndarray:
    """多尺度确定性噪声，归一化到 [0, 1]。"""
    total = np.zeros(shape, dtype=np.float32)
    for cells, weight in octaves:
        total += _periodic_value_noise(shape, cells, rng) * float(weight)
    low = float(total.min())
    high = float(total.max())
    span = max(high - low, 1e-6)
    return (total - low) / span


# ---------------------------------------------------------------------------
# 1. 精灵图集：占领斜纹 hatch（1x / 2x）
# ---------------------------------------------------------------------------

# 16px 周期内的 45° 斜纹相位规划（相位 = ((x + y) % period)）：
# [0, band) 实心主条纹，[band, band + edge) 细描边，其余透明。
_HATCH_PERIOD = 8.0
_HATCH_BAND = 3.4
_HATCH_EDGE = 0.9
_HATCH_SUPERSAMPLE = 4


def _hatch_rgba(size: int) -> Image.Image:
    """生成 45° 无缝斜纹 RGBA 图（size 必须是 8 的偶数倍，保证相位周期整除）。"""
    scale = _HATCH_SUPERSAMPLE
    hi = size * scale
    yy, xx = np.mgrid[0:hi, 0:hi].astype(np.float32) + 0.5
    phase = ((xx + yy) / scale) % _HATCH_PERIOD

    alpha = np.zeros((hi, hi), dtype=np.float32)
    rgb = np.zeros((hi, hi, 3), dtype=np.float32)

    band = phase < _HATCH_BAND
    edge = (phase >= _HATCH_BAND) & (phase < _HATCH_BAND + _HATCH_EDGE)
    rgb[band] = np.array(HATCH_STRIPE_RGB, dtype=np.float32)
    alpha[band] = 0.90
    rgb[edge] = np.array(HATCH_EDGE_RGB, dtype=np.float32)
    alpha[edge] = 0.86

    # 4x4 盒式降采样：抗锯齿且保持 8px 相位周期整除（scale 为 4 的倍数）。
    rgba = np.dstack([rgb, alpha * 255.0])
    channels = rgba.reshape(size, scale, size, scale, 4).mean(axis=(1, 3))
    return Image.fromarray(np.clip(channels, 0, 255).astype(np.uint8), mode="RGBA")


def build_sprites() -> dict[str, Any]:
    """写出 1x / 2x 精灵图集与 json 描述。"""
    SPRITE_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}

    for suffix, size, ratio, name in (
        ("", 16, 1, "sprite"),
        ("@2x", 32, 2, "sprite@2x"),
    ):
        image = _hatch_rgba(size)
        png_path = SPRITE_DIR / f"{name}.png"
        _save_png(image, png_path)
        payload = {
            "hatch": {
                "x": 0,
                "y": 0,
                "width": size,
                "height": size,
                "pixelRatio": ratio,
            }
        }
        json_path = SPRITE_DIR / f"{name}.json"
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        stats[png_path.name] = png_path.stat().st_size
    return stats


# ---------------------------------------------------------------------------
# 2. 羊皮纸纹理（256×256 周期无缝）
# ---------------------------------------------------------------------------


def _periodic_fft_noise(
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    beta: float,
) -> np.ndarray:
    """频域 1/f^beta 滤波噪声：IFFT 保证左右上下严格周期。"""
    rows, cols = shape
    white = rng.normal(size=(rows, cols)).astype(np.float64)
    fy = np.fft.fftfreq(rows)[:, None]
    fx = np.fft.fftfreq(cols)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    radius[0, 0] = 1.0
    filtered = np.fft.fft2(white) / np.power(radius, beta)
    filtered[0, 0] = 0.0
    noise = np.real(np.fft.ifft2(filtered))
    noise -= noise.mean()
    deviation = float(noise.std())
    return (noise / max(deviation, 1e-9)).astype(np.float32)


def _paper_image(size: int = 256) -> Image.Image:
    rng = np.random.default_rng(SEED + 11)
    coarse = _periodic_fft_noise((size, size), rng, beta=1.85)
    fine = _periodic_fft_noise((size, size), rng, beta=0.85)
    fibers = _periodic_fft_noise((size, size), rng, beta=0.25)

    # 低频斑驳主导，高频只留极轻的纤维颗粒。
    tone = 0.72 * coarse + 0.22 * fine + 0.06 * fibers
    tone = (tone - tone.mean()) / max(float(tone.std()), 1e-9)

    # 周期纤维纹：周期 32px 与 64px 的正弦叠加（整除 256，保证无缝）。
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    streaks = (
        np.sin(2.0 * math.pi * xx / 32.0) * 0.55
        + np.sin(2.0 * math.pi * (yy + 0.6 * xx) / 64.0) * 0.45
    )

    base = np.array(PAPER_RGB, dtype=np.float32)
    # 低对比度：整体亮度浮动约 ±5，暖冷浮动约 ±2。
    delta = (tone * 3.1 + streaks * 1.7).astype(np.float32)
    rgb = np.empty((size, size, 3), dtype=np.float32)
    rgb[..., 0] = base[0] + delta * 1.08
    rgb[..., 1] = base[1] + delta
    rgb[..., 2] = base[2] + delta * 0.82 - 0.8

    # 极轻的暗角/纸张边缘老化（周期化：使用居中椭圆，四角最深，可平铺近似）。
    radius = np.sqrt((xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2) / (size * 0.72)
    rgb -= (radius**2)[..., None] * 3.4

    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def build_paper() -> dict[str, Any]:
    image = _paper_image(256)
    path = TEXTURE_DIR / "paper.png"
    size_bytes = _save_png(image, path, palette_colors=96)
    return {"bytes": size_bytes, "size": list(image.size)}


# ---------------------------------------------------------------------------
# 3. 世界山体阴影（world_1994 陆域光栅化 + 多尺度噪声 + 西北向斜光照）
# ---------------------------------------------------------------------------


def _project_ring(
    ring: Sequence[Sequence[float]],
    width: int,
    height: int,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
) -> list[tuple[float, float]]:
    """经纬度环 → 像素环；跨日界线的环按 +360 展开后由调用方补画偏移副本。"""
    lons = np.asarray([float(pt[0]) for pt in ring], dtype=np.float64)
    lats = np.asarray([float(pt[1]) for pt in ring], dtype=np.float64)
    if lons.size and (lons.max() - lons.min()) > 180.0:
        lons = np.where(lons < 0.0, lons + 360.0, lons)
    xs = (lons - lon_min) / (lon_max - lon_min) * width
    ys = (lat_max - lats) / (lat_max - lat_min) * height
    return list(zip(xs.tolist(), ys.tolist(), strict=True))


def _iter_polygons(geometry: BaseGeometry):
    """逐个产出 (外环, [内环...])；兼容 Polygon / MultiPolygon / GeometryCollection。"""
    if geometry.is_empty:
        return
    geom_type = geometry.geom_type
    if geom_type == "Polygon":
        yield geometry.exterior.coords, [ring.coords for ring in geometry.interiors]
    elif geom_type == "MultiPolygon":
        for part in geometry.geoms:
            yield part.exterior.coords, [ring.coords for ring in part.interiors]
    elif geom_type == "GeometryCollection":
        for part in geometry.geoms:
            yield from _iter_polygons(part)


def _land_mask(features: Sequence[dict[str, Any]], supersample: int = 2) -> tuple[np.ndarray, int]:
    """在超采样画布上光栅化全部陆域，返回 (0..1 掩膜, 超采样尺寸)。"""
    width, height = RELIEF_SIZE
    hi_w = width * supersample
    hi_h = height * supersample
    lon_min, lat_min, lon_max, lat_max = RELIEF_BOUNDS

    canvas = Image.new("L", (hi_w, hi_h), 0)
    draw = ImageDraw.Draw(canvas)

    exteriors: list[list[tuple[float, float]]] = []
    holes: list[list[tuple[float, float]]] = []
    for feature in features:
        geometry = feature.get("geometry")
        if not geometry:
            continue
        try:
            geom = shape(geometry)
        except Exception:  # pragma: no cover - 数据非法时跳过该要素
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        for exterior, interiors in _iter_polygons(geom):
            exteriors.append(_project_ring(exterior, hi_w, hi_h, lon_min, lat_min, lon_max, lat_max))
            for interior in interiors:
                holes.append(
                    _project_ring(interior, hi_w, hi_h, lon_min, lat_min, lon_max, lat_max)
                )

    def _draw_ring(ring: list[tuple[float, float]], fill: int) -> None:
        if len(ring) < 3:
            return
        shifts = [0.0]
        xs = [pt[0] for pt in ring]
        if max(xs) > hi_w:
            shifts.append(-float(hi_w))
        if min(xs) < 0.0:
            shifts.append(float(hi_w))
        for shift in shifts:
            draw.polygon(
                [(x + shift, y) for x, y in ring],
                fill=fill,
            )

    # 两遍绘制：先全部外环，再全部内环（湖泊/内海），避免被后续陆域覆盖。
    for ring in exteriors:
        _draw_ring(ring, 255)
    for ring in holes:
        _draw_ring(ring, 0)

    mask = canvas.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(mask, dtype=np.float32) / 255.0, supersample


def _terrain_elevation(mask: np.ndarray, supersample: int) -> np.ndarray:
    """陆域掩膜 × 多尺度噪声 → 起伏高度场（海面恒 0）。"""
    height, width = mask.shape
    rng = np.random.default_rng(SEED + 23)
    # 噪声在超采样分辨率上生成，细节更丰富；格点尺寸随 supersample 倍增。
    noise = _multi_octave_noise(
        (height * supersample, width * supersample),
        rng,
        octaves=(
            ((18, 36), 0.40),
            ((36, 72), 0.28),
            ((72, 144), 0.19),
            ((144, 288), 0.13),
        ),
    )
    noise_img = Image.fromarray((noise * 255.0).astype(np.uint8), mode="L")
    noise = (
        np.asarray(
            noise_img.resize((width, height), Image.Resampling.BOX),
            dtype=np.float32,
        )
        / 255.0
    )

    # 抬升对比：让山脉成脊、平原仍平缓。
    shaped = np.power(noise, 1.45)
    shaped -= float(shaped[mask > 0.5].mean() if (mask > 0.5).any() else 0.0)
    shaped = np.clip(shaped / max(float(np.abs(shaped).max()), 1e-6), -1.0, 1.0)

    coastal = np.power(np.clip(mask, 0.0, 1.0), 0.62)  # 海岸线附近起伏自然衰减
    elevation = shaped * coastal
    elevation = np.asarray(
        Image.fromarray(((elevation + 1.0) * 0.5 * 255.0).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=0.8)
        ),
        dtype=np.float32,
    )
    elevation = elevation / 255.0 * 2.0 - 1.0
    return np.where(mask > 0.02, elevation, 0.0)


def _hillshade(elevation: np.ndarray) -> np.ndarray:
    """西北向斜光照山体阴影（Sobel 梯度近似），返回约 [0, 1] 亮度。"""
    exponent = np.exp(elevation * 2.2)
    dy, dx = np.gradient(exponent * 6.0)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(dy, -dx)

    azimuth = math.radians(315.0)  # 西北来光
    altitude = math.radians(42.0)
    shade = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    low = float(np.percentile(shade, 2.0))
    high = float(np.percentile(shade, 98.0))
    return np.clip((shade - low) / max(high - low, 1e-6), 0.0, 1.0)


def _relief_image(features: Sequence[dict[str, Any]], supersample: int = 2) -> Image.Image:
    mask, ss = _land_mask(features, supersample=supersample)
    elevation = _terrain_elevation(mask, ss)
    shade = _hillshade(elevation)

    land_alpha = _smoothstep(0.30, 0.62, mask)[..., None]
    highland = _smoothstep(0.45, 0.95, (elevation + 1.0) * 0.5)[..., None]

    land_rgb = (
        np.array(LAND_RGB, dtype=np.float32) * (1.0 - highland)
        + np.array(LAND_HIGHLAND_RGB, dtype=np.float32) * highland
    )
    # 山体阴影乘性调制：亮面约 1.14、暗面约 0.56，保持柔和低对比。
    land_rgb = land_rgb * (0.56 + shade[..., None] * 0.58)

    coast = np.asarray(
        Image.fromarray((mask * 255.0).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=14)
        ),
        dtype=np.float32,
    ) / 255.0
    ocean_rgb = (
        np.array(OCEAN_RGB, dtype=np.float32)[None, None, :] * (1.0 - coast[..., None] * 0.55)
        + np.array(OCEAN_COAST_RGB, dtype=np.float32)[None, None, :] * (coast[..., None] * 0.55)
    )

    composed = ocean_rgb * (1.0 - land_alpha) + land_rgb * land_alpha
    return Image.fromarray(np.clip(composed, 0, 255).astype(np.uint8), mode="RGB")


def build_relief() -> dict[str, Any]:
    """光栅化 1994 世界陆域并合成山体阴影，体积强制 <= 350 KB。"""
    payload = json.loads(WORLD_GEOJSON.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    if not features:
        raise RuntimeError(f"{WORLD_GEOJSON} 缺少 features，无法生成山体阴影。")

    image = _relief_image(features)
    path = TEXTURE_DIR / "relief_world.png"

    # 逐级量化：先保持高色彩数，超标则降级，直到满足硬性体积上限。
    for colors in (256, 160, 128, 96, 64):
        size_bytes = _save_png(image, path, palette_colors=colors)
        if size_bytes <= RELIEF_MAX_BYTES:
            return {
                "bytes": size_bytes,
                "size": list(image.size),
                "palette_colors": colors,
            }
    raise RuntimeError(
        f"relief_world.png 压缩后仍超过 {RELIEF_MAX_BYTES} 字节（最后 {size_bytes} 字节）。"
    )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def build_all(*, verbose: bool = True) -> dict[str, Any]:
    """生成全部离线地图资产，返回体积统计。"""
    stats: dict[str, Any] = {}
    stats["sprites"] = build_sprites()
    stats["paper"] = build_paper()
    stats["relief"] = build_relief()
    if verbose:
        for name, size in sorted(stats["sprites"].items()):
            print(f"  sprites/{name:14s} {size / 1024:7.1f} KB")
        print(
            f"  textures/paper.png    {stats['paper']['bytes'] / 1024:7.1f} KB "
            f"({stats['paper']['size'][0]}×{stats['paper']['size'][1]})"
        )
        print(
            f"  textures/relief_world.png {stats['relief']['bytes'] / 1024:7.1f} KB "
            f"({stats['relief']['size'][0]}×{stats['relief']['size'][1]}, "
            f"{stats['relief']['palette_colors']} 色)"
        )
    return stats


def _main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI 入口
    parser = argparse.ArgumentParser(description="生成离线 MapLibre 精灵与纹理资产")
    parser.add_argument("--quiet", action="store_true", help="只输出汇总行")
    args = parser.parse_args(argv)

    if not args.quiet:
        print("生成离线地图资产：")
    stats = build_all(verbose=not args.quiet)
    if args.quiet:
        total = sum(stats["sprites"].values()) + stats["paper"]["bytes"] + stats["relief"]["bytes"]
        print(f"离线地图资产生成完成，合计 {total / 1024:.1f} KB")
    else:
        print("完成。")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
