"""四时代省级矢量几何离线构建管线（Milestone 2B）。

一次运行产出 ``data/maps/era{1..4}/`` 下的 6 类离线资产（共 24 个文件）：

* ``provinces.geojson`` —— 无缝省份面（坐标 4 位小数，单文件 <= 1200 KB）
* ``country-borders.geojson`` —— 按 ``owner_id`` 聚合的国界多边形
* ``country-inner-buffers.geojson`` —— 3 档国家内部负缓冲环带（``tier`` 1/2/3）
* ``province-lines.geojson`` —— 仅国家内部相邻省份之间的共享省界线
* ``adjacency.json`` —— 全省双向对称邻接图
* ``provinces.index.json`` —— ``dict[province_id, 记录]`` 索引（含 Phase 2 预留字段）

数据来源
--------
1. ``data/maps/world_*.geojson`` —— 各时代原始国界面；
2. ``backend/code_aliases.py`` —— 截断 GeoJSON 码到逻辑国码的归一；
3. ``backend/era_configs/era{1..4}_expansion.json`` —— 主要国 / 背景国 / HRE 名册；
4. ``data/maps/era2/hre_entities.geojson`` —— era2 的 33 个 HRE 实体几何（只读）。

确定性与不变量
--------------
* 全流程无随机数：Voronoi 种子由“格点候选 + 最远点采样 + Lloyd 松弛”确定性生成。
* 每个国家几何先 ``make_valid`` + ``simplify(preserve_topology=True)``，
  再按优先级顺序做差集，保证国家之间零重叠；随后用原始全球并集回填简化产生的
  接缝缝隙（gap healing），保证剖分结果整体无缝且相邻国家仍然接壤。
* 同一国家内的省份由同一份国家几何与同一组 Voronoi 单元求交得到，
  因此省界共享同一组坐标、无缝隙无重叠、面积严格守恒。
* 邻接表由 :func:`data_pipeline.geo.build_adjacency.build_adjacency` 生成并强校验双向对称。

运行::

    python -m data_pipeline.geo.build_provinces            # 生成全部 4 时代
    python -m data_pipeline.geo.build_provinces --era era2 # 只生成单时代
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from shapely import set_precision, voronoi_polygons
from shapely.algorithms.polylabel import polylabel
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
    shape,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

from backend.code_aliases import resolve_geo_code
from backend.paths import get_resource_path
from data_pipeline.geo.build_adjacency import (
    build_adjacency,
    compute_label_anchor,
    verify_adjacency_symmetry,
)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

ERA_KEYS = ("era1", "era2", "era3", "era4")

ERA_SPECS: dict[str, dict[str, Any]] = {
    "era1": {
        "era_id": "era1_ancient",
        "number": 1,
        "world": "data/maps/world_bc400.geojson",
        "expansion": "backend/era_configs/era1_expansion.json",
        "out_dir": "data/maps/era1",
    },
    "era2": {
        "era_id": "era2_renaissance",
        "number": 2,
        "world": "data/maps/world_1400.geojson",
        "expansion": "backend/era_configs/era2_expansion.json",
        "out_dir": "data/maps/era2",
        "hre_entities": "data/maps/era2/hre_entities.geojson",
    },
    "era3": {
        "era_id": "era3_imperial",
        "number": 3,
        "world": "data/maps/world_1914.geojson",
        "expansion": "backend/era_configs/era3_expansion.json",
        "out_dir": "data/maps/era3",
    },
    "era4": {
        "era_id": "era4_modern",
        "number": 4,
        "world": "data/maps/world_1994.geojson",
        "expansion": "backend/era_configs/era4_expansion.json",
        "out_dir": "data/maps/era4",
    },
}

# 输出文件名
PROVINCES_FILE = "provinces.geojson"
BORDERS_FILE = "country-borders.geojson"
BUFFERS_FILE = "country-inner-buffers.geojson"
LINES_FILE = "province-lines.geojson"
ADJACENCY_FILE = "adjacency.json"
INDEX_FILE = "provinces.index.json"

# 几何与体积阈值
COORD_DECIMALS = 4
COORD_GRID = 10 ** (-COORD_DECIMALS)  # set_precision 网格 = 0.0001 度
MAX_PROVINCES_BYTES = 3400 * 1024
# 逐级放大的简化容差（第一次即达标，则不再重算）
TOLERANCE_SCALES = (1.0, 1.6, 2.4, 3.4, 4.8)

TOLERANCE_NAMED = 0.025  # 配置中列出的主要国 / 背景国 / HRE 实体
TOLERANCE_WORLD = 0.08  # 其余全球未命名背景地块

MIN_POLYGON_AREA = 1e-5  # 省内部件最小面积（deg²）
MIN_UNNAMED_AREA = 1e-4  # 未命名背景地块低于此面积不生成省份
MIN_PATCH_AREA = 0.05  # 手工补面最小面积

# 主要国 3..8 省，其余 1..3 省
MAJOR_PROVINCE_TIERS: tuple[tuple[float, int], ...] = (
    (200.0, 8),
    (90.0, 7),
    (35.0, 6),
    (12.0, 5),
    (3.0, 4),
)
MINOR_PROVINCE_TIERS: tuple[tuple[float, int], ...] = ((120.0, 3), (18.0, 2))

NON_TERRITORIAL_TIERS = {"non_territorial", "aggregate"}

TERRAIN_CYCLE = ("plains", "hills", "forest", "mountains")

# 手工补面：从某国几何中顺序裁出新的逻辑国。
MANUAL_PATCHES: dict[str, dict[str, dict[str, Any]]] = {
    "era1": {
        "SYR": {
            "source": "GREEKC",
            "center": (15.29, 37.07),
            "radius": 0.85,
            "bbox": (14.3, 36.6, 15.7, 37.6),
        },
        "MAC": {
            "source": "GRC",
            "center": (22.5, 40.75),
            "radius": 1.15,
            "bbox": (21.0, 39.8, 24.2, 41.5),
        },
    },
    "era2": {
        # 米兰公国从“帝国意大利”剖出（1348 年米兰已在维斯孔蒂治下实质独立）。
        "MIL": {
            "source": "HRE_ITA",
            "center": (9.4, 45.5),
            "radius": 0.9,
            "bbox": (8.4, 44.9, 10.4, 46.1),
        },
    },
}


# --------------------------------------------------------------------------- #
# 基础几何工具
# --------------------------------------------------------------------------- #


def _resource(path: str) -> Path:
    return get_resource_path(path)


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _iter_polygons(geom: BaseGeometry | None) -> Iterator[Polygon]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if not geom.is_empty and geom.area > 0:
            yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for part in geom.geoms:
            yield from _iter_polygons(part)


def _iter_lines(geom: BaseGeometry | None) -> Iterator[LineString]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if not geom.is_empty and geom.length > 0:
            yield geom
    elif isinstance(geom, (MultiLineString, GeometryCollection)):
        for part in geom.geoms:
            yield from _iter_lines(part)


def _polygonal(geom: BaseGeometry | None) -> BaseGeometry:
    """提取纯多边形部分（去掉线/点），并保证非空且有效。"""

    if geom is None or geom.is_empty:
        return GeometryCollection()

    if isinstance(geom, Polygon):
        candidate: BaseGeometry = geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        polygons = [part for part in _iter_polygons(geom)]
        if not polygons:
            return GeometryCollection()
        candidate = polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)
    else:
        return GeometryCollection()

    if candidate.is_empty:
        return candidate
    if candidate.is_valid:
        return candidate
    repaired = make_valid(candidate)
    polygons = [part for part in _iter_polygons(repaired)]
    if not polygons:
        return GeometryCollection()
    merged = polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)
    if not merged.is_valid:  # pragma: no cover - 极端退化兜底
        merged = make_valid(merged)
    return merged


def _drop_small_parts(geom: BaseGeometry, min_area: float = MIN_POLYGON_AREA) -> BaseGeometry:
    polygons = [part for part in _iter_polygons(geom) if part.area >= min_area]
    if not polygons:
        return GeometryCollection()
    return polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)


def _snap(geom: BaseGeometry) -> BaseGeometry:
    """Snap 到 4 位小数网格并修复拓扑，保证写出坐标即最终坐标。"""

    if geom.is_empty:
        return geom
    try:
        snapped = set_precision(geom, COORD_GRID)
    except Exception:  # 拆分出的碎片 simplify 后可能自交，先修复再吸附
        try:
            from shapely.validation import make_valid

            repaired = make_valid(geom)
        except Exception:  # pragma: no cover - GEOS 退化兜底
            repaired = geom.buffer(0)
        try:
            snapped = set_precision(repaired, COORD_GRID)
        except Exception:  # pragma: no cover - 仍失败则退回修复后的多边形
            snapped = repaired
    return _polygonal(snapped)


def _polygon_count(geom: BaseGeometry) -> int:
    return sum(1 for _ in _iter_polygons(geom))


def _round(value: float, digits: int = 1) -> float:
    return round(float(value), digits)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


# --------------------------------------------------------------------------- #
# 输入加载
# --------------------------------------------------------------------------- #


def load_world(
    path: str | Path,
) -> tuple[dict[str, BaseGeometry], dict[str, dict[str, Any]]]:
    """读取全球国界 GeoJSON，按 ``code`` 合并同码要素。

    返回 ``(几何字典, 属性字典)``，两者插入顺序与文件一致。
    """

    document = _load_json(path)
    geoms: dict[str, list[BaseGeometry]] = {}
    props: dict[str, dict[str, Any]] = {}
    for feature in document.get("features", []):
        properties = feature.get("properties") or {}
        code = str(properties.get("code") or "").strip().upper()
        geometry = feature.get("geometry")
        if not code or not geometry:
            continue
        part = _polygonal(shape(geometry))
        if part.is_empty:
            continue
        geoms.setdefault(code, []).append(part)
        props.setdefault(code, properties)

    merged: dict[str, BaseGeometry] = {}
    for code, parts in geoms.items():
        merged[code] = _polygonal(unary_union(parts) if len(parts) > 1 else parts[0])
    return merged, props


def _catalog(expansion: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """把扩编配置展开为 ``{逻辑国码: 配置项}`` 与 ``{逻辑国码: 角色}``（保持配置顺序）。"""

    entries: dict[str, dict[str, Any]] = {}
    roles: dict[str, str] = {}
    for role, key in (
        ("major", "major_countries"),
        ("hre", "hre_entities"),
        ("background", "background_countries"),
    ):
        for entry in expansion.get(key, []) or []:
            code = str(entry.get("id") or "").strip().upper()
            if not code or code in entries:
                continue
            entries[code] = dict(entry)
            roles[code] = role
    return entries, roles


def _patch_geometry(center: Sequence[float], radius: float, bbox: Sequence[float] | None) -> BaseGeometry:
    disc = Point(float(center[0]), float(center[1])).buffer(radius, quad_segs=16)
    if bbox is not None:
        minx, miny, maxx, maxy = (float(value) for value in bbox)
        disc = disc.intersection(box(minx, miny, maxx, maxy))
    return _polygonal(disc)


def _apply_manual_patches(
    era_key: str,
    raw: dict[str, BaseGeometry],
    stats: dict[str, Any],
) -> None:
    """按时代执行手工补面（顺序差集，保证零重叠且源国仍非空）。"""

    patches = MANUAL_PATCHES.get(era_key, {})
    for target, spec in patches.items():
        source = spec["source"]
        if source not in raw:  # pragma: no cover - 配置错误
            raise ValueError(f"{era_key}: 补面 {target} 的源国 {source} 不存在")
        source_geom = raw[source]
        seed = _patch_geometry(spec["center"], spec["radius"], spec.get("bbox"))
        piece = _polygonal(source_geom.intersection(seed))
        if piece.area < MIN_PATCH_AREA:
            bbox = spec.get("bbox")
            if bbox is None:  # pragma: no cover - 配置错误
                raise ValueError(f"{era_key}: 补面 {target} 与 {source} 交集过小")
            minx, miny, maxx, maxy = (float(value) for value in bbox)
            piece = _polygonal(source_geom.intersection(box(minx, miny, maxx, maxy)))
        if piece.is_empty or piece.area <= 0:  # pragma: no cover - 配置错误
            raise ValueError(f"{era_key}: 补面 {target} 与 {source} 无交集")
        remainder = _polygonal(source_geom.difference(piece))
        if remainder.is_empty:  # pragma: no cover - 配置错误
            raise ValueError(f"{era_key}: 补面 {target} 吃掉了全部 {source}")
        raw[target] = piece
        raw[source] = remainder
        stats["patches"].append(
            {
                "actor": target,
                "source": source,
                "area": round(piece.area, 4),
                "source_remaining_area": round(remainder.area, 4),
            }
        )


def load_era_inputs(
    era_key: str,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, str],
    dict[str, BaseGeometry],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
]:
    """组装单时代的国家几何与配置元数据。

    返回 ``(配置项, 角色, 原始几何, 世界属性, 补面记录)``。原始几何已包含手工补面与
    未命名背景地块（``role == "world"``）。
    """

    spec = ERA_SPECS[era_key]
    era_id = spec["era_id"]
    expansion = _load_json(_resource(spec["expansion"]))
    entries, roles = _catalog(expansion)

    world, world_props = load_world(_resource(spec["world"]))
    consumed: set[str] = set()

    hre_geoms: dict[str, BaseGeometry] = {}
    if spec.get("hre_entities"):
        hre_world, _hre_props = load_world(_resource(spec["hre_entities"]))
        hre_geoms = hre_world
        consumed.add("HRE")  # 丢弃 world_1400 中合并的 HRE 要素

    raw: dict[str, BaseGeometry] = {}
    missing: list[str] = []
    stats: dict[str, Any] = {"patches": []}

    for code, entry in entries.items():
        tier = str(entry.get("tier") or "background")
        geo_code = resolve_geo_code(era_id, code)
        if tier in NON_TERRITORIAL_TIERS:
            consumed.add(geo_code)
            continue
        if code in hre_geoms:
            raw[code] = hre_geoms[code]
            continue
        if geo_code in world:
            raw[code] = world[geo_code]
            consumed.add(geo_code)
            continue
        missing.append(code)

    _apply_manual_patches(era_key, raw, stats)

    unresolved = [code for code in missing if code not in raw]
    if unresolved:  # pragma: no cover - 配置/数据不一致
        raise ValueError(f"{era_key}: 以下配置国家在剧本地图中缺少几何：{sorted(unresolved)}")

    # 其余全球未命名背景地块保持 1 省（IMF 等非领土实体已在上面剔除）。
    for code, geom in world.items():
        if code in consumed:
            continue
        if geom.area < MIN_UNNAMED_AREA:
            continue
        raw[code] = geom
        roles[code] = "world"
        properties = world_props.get(code, {})
        entries[code] = {
            "id": code,
            "name": str(properties.get("name") or code),
            "display_name": str(properties.get("display_name") or properties.get("name") or code),
            "tier": "background",
            "regime_class": "federative",
            "military_profile": {},
        }

    return entries, roles, raw, world_props, stats["patches"]


# --------------------------------------------------------------------------- #
# 简化 / 去重叠 / 缝隙回填
# --------------------------------------------------------------------------- #


def _simplify_geometry(geom: BaseGeometry, tolerance: float) -> BaseGeometry:
    if geom.is_empty:
        return geom
    simplified = _polygonal(geom.simplify(tolerance, preserve_topology=True))
    if simplified.is_empty:  # pragma: no cover - 极端退化兜底
        simplified = _polygonal(geom)
    simplified = _drop_small_parts(simplified)
    snapped = _snap(simplified)
    if snapped.is_empty:  # pragma: no cover - 极端退化兜底
        snapped = _drop_small_parts(simplified)
    return snapped


def _simplify_all(
    raw: Mapping[str, BaseGeometry],
    roles: Mapping[str, str],
    scale: float,
) -> dict[str, BaseGeometry]:
    out: dict[str, BaseGeometry] = {}
    for code, geom in raw.items():
        tolerance = (TOLERANCE_WORLD if roles.get(code) == "world" else TOLERANCE_NAMED) * scale
        out[code] = _simplify_geometry(geom, tolerance)
    return out


def _enforce_disjoint(geoms: Mapping[str, BaseGeometry]) -> dict[str, BaseGeometry]:
    """按传入顺序做“先到先得”差集，保证国家面两两零重叠。"""

    items = list(geoms.items())
    if not items:
        return {}
    tree = STRtree([geom for _, geom in items])
    resolved: dict[str, BaseGeometry] = {}
    for index, (code, geom) in enumerate(items):
        current = geom
        for candidate in tree.query(geom, predicate="intersects"):
            other = int(candidate)
            if other >= index:
                continue
            previous = resolved.get(items[other][0])
            if previous is None or previous.is_empty:
                continue
            if not current.intersects(previous):
                continue
            current = _polygonal(current.difference(previous))
            if current.is_empty:  # pragma: no cover - 极端退化兜底
                break
        resolved[code] = current if not current.is_empty else geom
    return resolved


def _heal_gaps(
    geoms: Mapping[str, BaseGeometry],
    raw_union: BaseGeometry,
) -> dict[str, BaseGeometry]:
    """回填简化造成的接缝缝隙：把缝隙碎片并入最近的国家几何。"""

    items = list(geoms.items())
    if not items:
        return {}
    claimed = _polygonal(unary_union([geom for _, geom in items]))
    gaps = _polygonal(raw_union.difference(claimed))
    if gaps.is_empty:
        return dict(geoms)

    pieces = [part for part in _iter_polygons(gaps) if part.area >= MIN_POLYGON_AREA]
    if not pieces:  # pragma: no cover - 极端退化兜底
        return dict(geoms)

    codes = [code for code, _ in items]
    tree = STRtree([geom for _, geom in items])
    additions: dict[str, list[BaseGeometry]] = {}
    for piece in pieces:
        index = int(tree.nearest(piece))
        additions.setdefault(codes[index], []).append(piece)

    healed: dict[str, BaseGeometry] = {}
    for code, geom in items:
        extra = additions.get(code)
        if not extra:
            healed[code] = geom
            continue
        healed[code] = _polygonal(unary_union([geom, *extra]))
    return healed


# --------------------------------------------------------------------------- #
# 省份剖分
# --------------------------------------------------------------------------- #


def _candidate_points(geom: BaseGeometry, limit: int = 2400) -> list[Point]:
    """在多边形内部铺设确定性格点，作为 Voronoi 种子候选。"""

    minx, miny, maxx, maxy = geom.bounds
    span_x = max(maxx - minx, 1e-6)
    span_y = max(maxy - miny, 1e-6)
    span = max(span_x, span_y)
    step = max(span / 24.0, 0.005)
    while (span_x / step + 1) * (span_y / step + 1) > limit:
        step *= 1.25
    points: list[Point] = []
    y = miny + step / 2.0
    while y < maxy:
        x = minx + step / 2.0
        while x < maxx:
            point = Point(x, y)
            if geom.contains(point):
                points.append(point)
            x += step
        y += step
    return points


def _farthest_seeds(geom: BaseGeometry, k: int) -> list[Point]:
    """最远点采样：在候选格点中挑出 k 个尽量分散的种子。"""

    candidates = _candidate_points(geom, limit=max(400, 80 * k))
    if not candidates:
        anchor = geom.representative_point()
        return [anchor for _ in range(k)]

    center = geom.representative_point()
    seeds = [min(candidates, key=lambda point: point.distance(center))]
    if len(candidates) >= k:
        while len(seeds) < k:
            best = max(
                candidates,
                key=lambda point: min(point.distance(seed) for seed in seeds),
            )
            if best.distance(seeds[-1]) <= 1e-9:  # pragma: no cover - 退化输入
                break
            seeds.append(best)
    while len(seeds) < k:  # pragma: no cover - 候选点不足时的兜底
        seeds.append(seeds[-1])
    return seeds


def _voronoi_parts(geom: BaseGeometry, seeds: Sequence[Point]) -> list[BaseGeometry] | None:
    """用 Voronoi 单元与国境求交得到省份；返回 ``None`` 表示退化为不可用。"""

    current = list(seeds)
    parts: list[BaseGeometry] = []
    for round_index in range(3):
        try:
            cells = voronoi_polygons(
                MultiPoint(current),
                extend_to=geom.envelope.buffer(COORD_GRID * 4),
                ordered=True,
            )
        except Exception:  # pragma: no cover - GEOS 退化输入
            return None
        cell_list = [part for part in _iter_polygons(cells)]
        if len(cell_list) != len(current):  # pragma: no cover - API 兜底
            return None
        parts = [_polygonal(geom.intersection(cell)) for cell in cell_list]
        if round_index >= 2:
            break
        new_seeds: list[Point] = []
        for part, seed in zip(parts, current):
            if part.is_empty or part.area <= 0:
                new_seeds.append(seed)
                continue
            new_seeds.append(part.representative_point())
        current = new_seeds

    non_empty = [part for part in parts if not part.is_empty and part.area > 0]
    if not non_empty:
        return None

    covered = _polygonal(unary_union(parts))
    leftover = _polygonal(geom.difference(covered))
    if not leftover.is_empty:
        for piece in _iter_polygons(leftover):
            index = min(
                range(len(parts)),
                key=lambda item: parts[item].distance(piece)
                if not parts[item].is_empty
                else math.inf,
            )
            parts[index] = _polygonal(unary_union([parts[index], piece]))
    return parts


def _cut_half(geom: BaseGeometry) -> tuple[BaseGeometry, BaseGeometry] | None:
    """沿较长轴按面积中位数切成两半（Voronoi 失败时的确定性回退）。"""

    minx, miny, maxx, maxy = geom.bounds
    horizontal = (maxx - minx) >= (maxy - miny)
    total = geom.area
    if total <= 0:  # pragma: no cover - 退化输入
        return None
    low, high = (minx, maxx) if horizontal else (miny, maxy)
    for _ in range(32):
        mid = (low + high) / 2.0
        window = box(minx, miny, mid, maxy) if horizontal else box(minx, miny, maxx, mid)
        area = _polygonal(geom.intersection(window)).area
        if area < total / 2.0:
            low = mid
        else:
            high = mid
    cut = (low + high) / 2.0
    window = box(minx, miny, cut, maxy) if horizontal else box(minx, miny, maxx, cut)
    left = _polygonal(geom.intersection(window))
    right = _polygonal(geom.difference(left))
    if left.is_empty or right.is_empty:  # pragma: no cover - 退化输入
        return None
    return left, right


def _bisect_parts(geom: BaseGeometry, k: int) -> list[BaseGeometry]:
    parts: list[BaseGeometry] = [_polygonal(geom)]
    guard = 0
    while len(parts) < k and guard < 4 * k:
        guard += 1
        parts.sort(key=lambda item: item.area, reverse=True)
        target = parts.pop(0)
        split = _cut_half(target)
        if split is None:  # pragma: no cover - 退化输入
            parts.append(target)
            break
        parts.extend(split)
    return [part for part in parts if not part.is_empty]


def split_into_provinces(geom: BaseGeometry, k: int) -> list[BaseGeometry]:
    """把单个国家几何无缝剖分为 ``k`` 块省份几何。"""

    geom = _polygonal(geom)
    if geom.is_empty:  # pragma: no cover - 退化输入
        return []
    if k <= 1:
        return [geom]

    parts = _voronoi_parts(geom, _farthest_seeds(geom, k))
    if parts is not None:
        parts = [part for part in parts if not part.is_empty and part.area > 0]
    if parts is None or len(parts) < 2:
        parts = _bisect_parts(geom, k)

    # 保证数量：不足时对最大块继续对半切，过多时合并最小块。
    while len(parts) > k:
        parts.sort(key=lambda item: item.area)
        smallest = parts.pop(0)
        index = min(range(len(parts)), key=lambda item: parts[item].distance(smallest))
        parts[index] = _polygonal(unary_union([parts[index], smallest]))
    guard = 0
    while len(parts) < k and guard < 4 * k:
        guard += 1
        parts.sort(key=lambda item: item.area, reverse=True)
        target = parts.pop(0)
        split = _cut_half(target)
        if split is None:
            parts.append(target)
            break
        parts.extend(split)

    cleaned = [_snap(_drop_small_parts(part)) for part in parts if not part.is_empty]
    return [part for part in cleaned if not part.is_empty and part.area > 0]


# --------------------------------------------------------------------------- #
# 省份属性
# --------------------------------------------------------------------------- #


def province_count_for(role: str, tier: str, area: float) -> int:
    """按角色 / 等级 / 面积给出确定性的省份数量（主要国 3..8，其余 1..3）。"""

    if role == "major" or tier == "major":
        for threshold, count in MAJOR_PROVINCE_TIERS:
            if area >= threshold:
                return count
        return 3
    for threshold, count in MINOR_PROVINCE_TIERS:
        if area >= threshold:
            return count
    return 1


def _is_desert(lng: float, lat: float) -> bool:
    if lng < -95.0 and 20.0 <= lat <= 34.0:
        return True
    if -20.0 <= lng <= 62.0 and 12.0 <= lat <= 33.0:
        return True
    if 62.0 <= lng <= 78.0 and 22.0 <= lat <= 33.0:
        return True
    if -75.0 <= lng <= -64.0 and -30.0 <= lat <= -18.0:
        return True
    return False


def _terrain_for(area: float, anchor: Sequence[float], index: int) -> str:
    lng, lat = float(anchor[0]), float(anchor[1])
    if area < 0.12:
        return "coast"
    if _is_desert(lng, lat):
        return "desert"
    if lat >= 55.0 or lat <= -25.0:
        return "forest"
    return TERRAIN_CYCLE[index % len(TERRAIN_CYCLE)]


# --------------------------------------------------------------------------- #
# 省份指标映射
# --------------------------------------------------------------------------- #
#
# 省份的 development / production 由国家的 ``initial_metrics.economy``、
# ``initial_metrics.society`` 与 ``military_profile.technology`` 驱动，
# 真实铺满 8..95 的量程：高经济高技术国家的省份落在 75..90，贫困/技术落后
# 国家落在 10..20，而不是全部挤在 45..70 的“保底压缩带”。

PROVINCE_METRIC_MIN = 8.0
PROVINCE_METRIC_MAX = 95.0
#: development / production 的加权指数（economy, technology, society）。
DEVELOPMENT_WEIGHTS = (0.52, 0.33, 0.15)
PRODUCTION_WEIGHTS = (0.58, 0.34, 0.08)
#: 曲线指数与缩放：offset + scale * mix ** curve。
DEVELOPMENT_CURVE = 1.33
PRODUCTION_CURVE = 1.30
DEVELOPMENT_SCALE = 105.0
PRODUCTION_SCALE = 100.0
DEVELOPMENT_OFFSET = 8.0
PRODUCTION_OFFSET = 6.0
#: 省内面积份额（首都/核心）对指标的加成幅度。
PROVINCE_SHARE_SPREAD = 6.0


def _fallback_metric_level(role: str, tier: str) -> float:
    """配置缺字段时的指标保底（只用于未命名背景地块与残缺条目）。"""

    if role == "major" or tier == "major":
        return 60.0
    if tier == "minor":
        return 48.0
    if role == "world":
        return 32.0
    return 44.0


def _metric_number(payload: Any, key: str) -> float | None:
    if not isinstance(payload, dict):
        return None
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _country_metric_inputs(
    entry: Mapping[str, Any], role: str, tier: str
) -> tuple[float, float, float]:
    """取国家的 ``(economy, technology, society)``，缺失时按角色兜底。"""

    base = _fallback_metric_level(role, tier)
    economy = _metric_number(entry.get("initial_metrics"), "economy")
    society = _metric_number(entry.get("initial_metrics"), "society")
    technology = _metric_number(entry.get("military_profile"), "technology")
    if economy is None:
        economy = base
    if society is None:
        society = base
    if technology is None:
        technology = base
    return (
        _clamp(economy, 0.0, 100.0),
        _clamp(technology, 0.0, 100.0),
        _clamp(society, 0.0, 100.0),
    )


def _metric_mix(
    economy: float, technology: float, society: float, weights: Sequence[float]
) -> float:
    """加权合成 0..1 的国家发达度指数（越接近 1 越发达）。"""

    value = (
        weights[0] * economy + weights[1] * technology + weights[2] * society
    ) / 100.0
    return _clamp(value, 0.0, 1.0)


def _metric_from_mix(mix: float, offset: float, scale: float, curve: float) -> float:
    """把 0..1 指数拉成省份指标：``offset + scale * mix ** curve``。

    ``curve > 1`` 让强弱差距在两端拉开：低经济/低技术国家的省份不会
    因为保底值而被撑到 50 上下，高经济国家也不会挤在 70 一线。
    """

    raw = offset + scale * (max(mix, 0.0) ** curve)
    return _clamp(raw, PROVINCE_METRIC_MIN, PROVINCE_METRIC_MAX)


def _manpower_for(
    entry: Mapping[str, Any], area: float, share: float, mix: float
) -> float:
    profile = entry.get("military_profile") or {}
    pool = profile.get("manpower_pool")
    if isinstance(pool, (int, float)) and not isinstance(pool, bool) and pool > 0:
        return _round(float(pool) * share, 2)
    # 没有显式兵力池时按面积 + 发达度估一个（不把兵力硬拉高）。
    estimate = _clamp(area * (2.0 + 6.0 * mix), 2.0, 240.0)
    return _round(estimate, 2)


def _province_properties(
    province_id: str,
    owner_id: str,
    entry: Mapping[str, Any],
    role: str,
    index: int,
    total: int,
    geom: BaseGeometry,
    actor_anchor: Sequence[float],
    actor_area: float,
    is_capital: bool,
) -> dict[str, Any]:
    anchor = compute_label_anchor(geom)
    share = geom.area / actor_area if actor_area > 0 else 1.0
    tier = str(entry.get("tier") or "background")
    economy, technology, society = _country_metric_inputs(entry, role, tier)
    development_mix = _metric_mix(
        economy, technology, society, DEVELOPMENT_WEIGHTS
    )
    production_mix = _metric_mix(economy, technology, society, PRODUCTION_WEIGHTS)
    # 面积份额只做小幅加成：首都 / 核心省份略强，但不影响国家间的真实梯度。
    share_boost = PROVINCE_SHARE_SPREAD * (
        math.sqrt(_clamp(share, 0.0, 1.0)) - 0.5
    )
    development = _round(
        _metric_from_mix(
            development_mix,
            DEVELOPMENT_OFFSET,
            DEVELOPMENT_SCALE,
            DEVELOPMENT_CURVE,
        )
        + share_boost,
        1,
    )
    production = _round(
        _metric_from_mix(
            production_mix,
            PRODUCTION_OFFSET,
            PRODUCTION_SCALE,
            PRODUCTION_CURVE,
        )
        + share_boost,
        1,
    )
    manpower = _manpower_for(entry, geom.area, share, development_mix)
    display = str(entry.get("display_name") or entry.get("name") or owner_id)
    label = display if total <= 1 else f"{display}省 {index}"
    name = f"{owner_id} Province {index}" if total > 1 else f"{owner_id} Province"
    if is_capital:
        fort_level = 2 if (role == "major" or tier == "major") else 1
    elif share > 0.45:
        fort_level = 1
    else:
        fort_level = 0
    return {
        "province_id": province_id,
        "id": province_id,
        "name": name,
        "display_name": label,
        "owner_id": owner_id,
        "controller_id": owner_id,
        "core_ids": [owner_id],
        "manpower": manpower,
        "production": production,
        "development": development,
        "terrain": _terrain_for(geom.area, anchor, index),
        "fort_level": int(fort_level),
        "unrest": 0.0,
        "label_anchor": anchor,
    }


def build_provinces_for_era(
    era_key: str,
    geoms: Mapping[str, BaseGeometry],
    entries: Mapping[str, dict[str, Any]],
    roles: Mapping[str, str],
    *,
    order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """把国家几何剖分为省份记录列表（含几何、属性、邻接占位）。"""

    spec = ERA_SPECS[era_key]
    prefix = f"PV_ERA{spec['number']}"
    codes = list(order) if order is not None else list(geoms)

    records: list[dict[str, Any]] = []
    counter = 0
    for code in codes:
        geom = geoms.get(code)
        if geom is None or geom.is_empty:
            continue
        entry = entries.get(code, {"id": code, "name": code, "display_name": code})
        role = roles.get(code, "world")
        tier = str(entry.get("tier") or "background")
        if role == "world" and geom.area < MIN_UNNAMED_AREA:
            continue
        target = 1 if role == "world" else province_count_for(role, tier, geom.area)
        parts = split_into_provinces(geom, target)
        if not parts:
            continue
        actor_anchor = compute_label_anchor(geom)
        anchors = [compute_label_anchor(part) for part in parts]
        order_index = sorted(range(len(parts)), key=lambda i: (anchors[i][0], anchors[i][1]))
        capital_index = min(
            range(len(parts)),
            key=lambda i: (
                (anchors[i][0] - actor_anchor[0]) ** 2 + (anchors[i][1] - actor_anchor[1]) ** 2
            ),
        )
        for position, part_index in enumerate(order_index, start=1):
            counter += 1
            province_id = f"{prefix}_{counter:04d}"
            part = parts[part_index]
            props = _province_properties(
                province_id,
                code,
                entry,
                role,
                position,
                len(parts),
                part,
                actor_anchor,
                geom.area,
                part_index == capital_index,
            )
            records.append({"properties": props, "geometry": part})
    _dedupe_province_overlaps(records)
    return records


def _dedupe_province_overlaps(records: list[dict[str, Any]]) -> None:
    """在 4 位小数网格吸附后，按记录顺序做差集，消除省份之间的微量重叠。"""

    originals = [record["geometry"] for record in records]
    tree = STRtree(originals)
    for index, record in enumerate(records):
        geom = originals[index]
        for candidate in tree.query(geom, predicate="intersects"):
            other_index = int(candidate)
            if other_index >= index:
                continue
            other = records[other_index]["geometry"]
            if other.is_empty or not geom.intersects(other):
                continue
            geom = _polygonal(geom.difference(other))
            if geom.is_empty:  # pragma: no cover - 极端退化兜底
                geom = originals[index]
                break
        record["geometry"] = geom


# --------------------------------------------------------------------------- #
# 输出资产
# --------------------------------------------------------------------------- #


def _feature(properties: Mapping[str, Any], geom: BaseGeometry) -> dict[str, Any]:
    return {
        "type": "Feature",
        "properties": dict(properties),
        "geometry": geom.__geo_interface__,
    }


def _collection(features: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features)}


def build_country_borders(
    records: Sequence[Mapping[str, Any]],
    entries: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for record in records:
        owner = record["properties"]["owner_id"]
        grouped.setdefault(owner, []).append(record["geometry"])

    features: list[dict[str, Any]] = []
    for owner, parts in grouped.items():
        merged = _polygonal(unary_union(parts))
        if merged.is_empty:  # pragma: no cover - 退化输入
            continue
        entry = entries.get(owner, {})
        features.append(
            _feature(
                {
                    "owner_id": owner,
                    "display_name": str(entry.get("display_name") or owner),
                    "tier": str(entry.get("tier") or "background"),
                    "label_anchor": compute_label_anchor(merged),
                },
                merged,
            )
        )
    return features


def _inscribed_radius(geom: BaseGeometry) -> float:
    polygons = list(_iter_polygons(geom))
    if not polygons:  # pragma: no cover - 退化输入
        return 0.0
    largest = max(polygons, key=lambda item: item.area)
    minx, miny, maxx, maxy = largest.bounds
    tolerance = max(min(max(maxx - minx, maxy - miny) / 40.0, 0.5), 0.01)
    try:
        point = polylabel(largest, tolerance=tolerance)
    except Exception:  # pragma: no cover - GEOS 退化输入
        point = largest.representative_point()
    if not largest.contains(point):
        point = largest.representative_point()
    try:
        return float(point.distance(largest.boundary))
    except Exception:  # pragma: no cover - 退化输入
        return 0.0


def _adaptive_buffer_distance(geom: BaseGeometry, tier: str) -> float:
    radius = _inscribed_radius(geom)
    cap = 2.5 if tier == "major" else 1.2
    span = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])
    return max(min(radius * 0.75, cap, span * 0.25), COORD_GRID * 8.0)


def build_inner_buffers(
    records: Sequence[Mapping[str, Any]],
    entries: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for record in records:
        grouped.setdefault(record["properties"]["owner_id"], []).append(record["geometry"])

    features: list[dict[str, Any]] = []
    for owner, parts in grouped.items():
        merged = _polygonal(unary_union(parts))
        if merged.is_empty:  # pragma: no cover - 退化输入
            continue
        tier_label = str(entries.get(owner, {}).get("tier") or "background")
        base = _adaptive_buffer_distance(merged, tier_label)
        rings: list[tuple[int, BaseGeometry]] | None = None
        for _attempt in range(5):
            if base <= COORD_GRID * 4:
                break
            rings = _buffer_rings(merged, base)
            if rings is not None:
                break
            base *= 0.6
        if rings is None:  # pragma: no cover - 极薄小国兜底
            continue
        for tier, ring in rings:
            features.append(
                _feature({"owner_id": owner, "tier": tier}, ring)
            )
    return features


def _buffer_rings(geom: BaseGeometry, base: float) -> list[tuple[int, BaseGeometry]] | None:
    distances = [base * 0.30, base * 0.55, base * 0.78]
    try:
        insets = [
            _polygonal(geom.buffer(-distance, quad_segs=2, join_style=2))
            for distance in distances
        ]
    except Exception:  # pragma: no cover - GEOS 退化输入
        return None
    if any(inset.is_empty for inset in insets):
        return None

    raw_rings = [
        _polygonal(geom.difference(insets[0])),
        _polygonal(insets[0].difference(insets[1])),
        _polygonal(insets[1].difference(insets[2])),
    ]
    rings: list[tuple[int, BaseGeometry]] = []
    for tier, ring in enumerate(raw_rings, start=1):
        if ring.is_empty:
            return None
        simplified = ring.simplify(TOLERANCE_NAMED, preserve_topology=True)
        snapped = _snap(simplified if not simplified.is_empty else ring)
        if snapped.is_empty:  # pragma: no cover - 退化输入
            return None
        rings.append((tier, snapped))
    return rings


def _shared_segments(geom_a: BaseGeometry, geom_b: BaseGeometry) -> BaseGeometry | None:
    try:
        shared = geom_a.boundary.intersection(geom_b.boundary)
    except Exception:  # pragma: no cover - GEOS 退化输入
        return None
    segments = list(_iter_lines(shared))
    if not segments:
        return None
    merged = segments[0] if len(segments) == 1 else MultiLineString(segments)
    snapped = set_precision(merged, COORD_GRID)
    lines = [line for line in _iter_lines(snapped)]
    if not lines:  # pragma: no cover - 退化输入
        return None
    return lines[0] if len(lines) == 1 else MultiLineString(lines)


def build_province_lines(
    records: Sequence[Mapping[str, Any]],
    adjacency: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    by_id = {record["properties"]["province_id"]: record for record in records}
    features: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for province_id in sorted(by_id):
        owner = by_id[province_id]["properties"]["owner_id"]
        for neighbour in adjacency.get(province_id, ()):
            if neighbour not in by_id:
                continue
            if by_id[neighbour]["properties"]["owner_id"] != owner:
                continue
            key = (min(province_id, neighbour), max(province_id, neighbour))
            if key in seen:
                continue
            seen.add(key)
            shared = _shared_segments(
                by_id[key[0]]["geometry"], by_id[key[1]]["geometry"]
            )
            if shared is None:
                continue
            features.append(
                _feature({"owner_id": owner, "provinces": [key[0], key[1]]}, shared)
            )
    return features


def build_index(
    records: Sequence[Mapping[str, Any]],
    adjacency: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    index: dict[str, Any] = {}
    for record in records:
        properties = dict(record["properties"])
        province_id = properties["province_id"]
        index[province_id] = {
            **properties,
            "adjacency": list(adjacency.get(province_id, [])),
            "dev_investment_progress": 0.0,
            "occupation_progress": 0.0,
            "peace_treaty_hooks": [],
            "building_slots": 0,
        }
    return index


def serialize_compact(document: Any) -> str:
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))


def serialize_pretty(document: Any) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)


def _write(path: Path, payload: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.write("\n")
    return len(payload.encode("utf-8"))


# --------------------------------------------------------------------------- #
# 单时代构建
# --------------------------------------------------------------------------- #


def build_era(era_key: str, *, verbose: bool = True) -> dict[str, Any]:
    """构建单个时代的全部 6 类资产并写盘，返回统计字典。"""

    spec = ERA_SPECS[era_key]
    entries, roles, raw, _world_props, patches = load_era_inputs(era_key)

    raw_union = _polygonal(unary_union(list(raw.values())))
    configured_order = list(entries)
    stats: dict[str, Any] = {
        "era_id": spec["era_id"],
        "patches": list(patches),
        "actors": len(raw),
        "province_count": 0,
        "files": {},
        "tolerance_scale": None,
    }

    records: list[dict[str, Any]] = []
    province_payload = ""
    for scale in TOLERANCE_SCALES:
        simplified = _simplify_all(raw, roles, scale)
        disjoint = _enforce_disjoint(simplified)
        healed = _heal_gaps(disjoint, raw_union)
        records = build_provinces_for_era(
            era_key, healed, entries, roles, order=configured_order
        )
        document = _collection(
            [
                _feature(record["properties"], record["geometry"])
                for record in records
            ]
        )
        province_payload = serialize_compact(document)
        stats["tolerance_scale"] = scale
        if len(province_payload.encode("utf-8")) <= MAX_PROVINCES_BYTES:
            break

    size = len(province_payload.encode("utf-8"))
    if size > MAX_PROVINCES_BYTES:  # pragma: no cover - 体积防线
        raise ValueError(
            f"{era_key}: provinces.geojson {size / 1024:.1f} KB 超出上限 "
            f"{MAX_PROVINCES_BYTES / 1024:.0f} KB"
        )

    geometries = {record["properties"]["province_id"]: record["geometry"] for record in records}
    adjacency = build_adjacency(geometries)
    if not verify_adjacency_symmetry(adjacency):  # pragma: no cover - 结构性错误
        raise ValueError(f"{era_key}: 邻接表未通过双向对称性校验")

    borders = build_country_borders(records, entries)
    buffers = build_inner_buffers(records, entries)
    lines = build_province_lines(records, adjacency)
    index = build_index(records, adjacency)

    out_dir = _resource(spec["out_dir"])
    sizes = {
        PROVINCES_FILE: _write(out_dir / PROVINCES_FILE, province_payload),
        BORDERS_FILE: _write(out_dir / BORDERS_FILE, serialize_compact(_collection(borders))),
        BUFFERS_FILE: _write(out_dir / BUFFERS_FILE, serialize_compact(_collection(buffers))),
        LINES_FILE: _write(out_dir / LINES_FILE, serialize_compact(_collection(lines))),
        ADJACENCY_FILE: _write(out_dir / ADJACENCY_FILE, serialize_pretty(adjacency)),
        INDEX_FILE: _write(out_dir / INDEX_FILE, serialize_compact(index)),
    }

    _validate_era_outputs(
        era_key, entries, roles, records, adjacency, borders, buffers, lines, sizes
    )

    stats.update(
        {
            "province_count": len(records),
            "adjacency_edges": sum(len(values) for values in adjacency.values()) // 2,
            "border_count": len(borders),
            "buffer_count": len(buffers),
            "line_count": len(lines),
            "files": sizes,
        }
    )

    if verbose:
        _print_era_summary(stats)
    return stats


def _validate_era_outputs(
    era_key: str,
    entries: Mapping[str, dict[str, Any]],
    roles: Mapping[str, str],
    records: Sequence[Mapping[str, Any]],
    adjacency: Mapping[str, Sequence[str]],
    borders: Sequence[Mapping[str, Any]],
    buffers: Sequence[Mapping[str, Any]],
    lines: Sequence[Mapping[str, Any]],
    sizes: Mapping[str, int],
) -> None:
    """构建期自检：数量契约、邻接对称、资产非空。"""

    if sizes[PROVINCES_FILE] > MAX_PROVINCES_BYTES:  # pragma: no cover - 体积防线
        raise ValueError(f"{era_key}: provinces.geojson 体积超限")

    counts: dict[str, int] = {}
    for record in records:
        owner = record["properties"]["owner_id"]
        counts[owner] = counts.get(owner, 0) + 1

    for code, entry in entries.items():
        tier = str(entry.get("tier") or "background")
        if tier in NON_TERRITORIAL_TIERS:
            continue
        role = roles.get(code, "world")
        if role == "world":
            continue
        if counts.get(code, 0) < 1:  # pragma: no cover - 数据不一致
            raise ValueError(f"{era_key}: 配置国家 {code} 未生成任何省份")
    if not borders or not buffers or not lines:  # pragma: no cover - 结构性错误
        raise ValueError(f"{era_key}: 国界/缓冲/省界线资产为空")

    tiers = {int(feature["properties"]["tier"]) for feature in buffers}
    if tiers != {1, 2, 3}:  # pragma: no cover - 结构性错误
        raise ValueError(f"{era_key}: 内缩缓冲档位不完整：{sorted(tiers)}")

    if len(adjacency) != len(records):  # pragma: no cover - 结构性错误
        raise ValueError(f"{era_key}: 邻接表未覆盖全部省份")


def _print_era_summary(stats: Mapping[str, Any]) -> None:
    files = stats["files"]
    print(f"\n[{stats['era_id']}] 省份 {stats['province_count']} 个，"
          f"邻接边 {stats['adjacency_edges']} 条，简化倍率 {stats['tolerance_scale']}")
    print(
        f"  国界面 {stats['border_count']} · 内缩缓冲 {stats['buffer_count']} · 省界线 {stats['line_count']}"
    )
    for name in (PROVINCES_FILE, BORDERS_FILE, BUFFERS_FILE, LINES_FILE, ADJACENCY_FILE, INDEX_FILE):
        print(f"  {name:32s} {files[name] / 1024:9.1f} KB")
    for patch in stats["patches"]:
        print(
            f"  补面 {patch['actor']} <- {patch['source']}: "
            f"{patch['area']} deg²（源剩 {patch['source_remaining_area']} deg²）"
        )


def build_all(*, verbose: bool = True) -> dict[str, Any]:
    results = {era_key: build_era(era_key, verbose=verbose) for era_key in ERA_KEYS}
    if verbose:
        print("\n汇总")
        for era_key, stats in results.items():
            print(
                f"  {stats['era_id']:18s} 省份 {stats['province_count']:4d} · "
                f"provinces.geojson {stats['files'][PROVINCES_FILE] / 1024:7.1f} KB"
            )
    return results


def _main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI 入口
    parser = argparse.ArgumentParser(description="构建四时代省级矢量几何资产")
    parser.add_argument(
        "--era",
        choices=[*ERA_KEYS, "all"],
        default="all",
        help="只构建指定时代（默认全部 4 个时代）",
    )
    parser.add_argument("--quiet", action="store_true", help="只输出汇总行")
    args = parser.parse_args(argv)

    if args.era == "all":
        build_all(verbose=not args.quiet)
    else:
        build_era(args.era, verbose=not args.quiet)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
