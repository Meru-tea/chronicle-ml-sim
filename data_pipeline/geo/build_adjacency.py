"""邻接表与标签锚点构建工具。

* :func:`compute_label_anchor` 使用 ``polylabel`` 求多边形视觉中心，保证锚点
  严格落在面积最大的多边形内部，并输出 MapLibre 需要的 ``[lng, lat]``。
* :func:`build_adjacency` 用 :class:`shapely.strtree.STRtree` 做空间索引，
  依据 ``touches`` 或共享边界长度判定邻接，并强校验双向对称性。

命令行示例::

    python -m data_pipeline.geo.build_adjacency \
        --geojson data/maps/era2/hre_entities.geojson \
        --out data/maps/era2/hre_adjacency.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from shapely.algorithms.polylabel import polylabel
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

MIN_SHARED_BORDER_DEG = 0.02


def _iter_polygons(geom: BaseGeometry | None):
    """递归展开 Polygon / MultiPolygon / GeometryCollection 中的多边形。"""

    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if not geom.is_empty and geom.area > 0:
            yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for part in geom.geoms:
            yield from _iter_polygons(part)


def _largest_polygon(geom: BaseGeometry) -> Polygon | None:
    polygons = list(_iter_polygons(geom))
    if not polygons:
        return None
    return max(polygons, key=lambda item: item.area)


def _round_anchor(polygon: Polygon, point: Point) -> list[float]:
    """把锚点四舍五入到 5 位小数；若舍入后不再严格落在多边形内部则回退。"""

    rounded = Point(round(float(point.x), 5), round(float(point.y), 5))
    if polygon.contains(rounded):
        return [float(rounded.x), float(rounded.y)]

    fallback = polygon.representative_point()
    rounded_fallback = Point(round(float(fallback.x), 5), round(float(fallback.y), 5))
    if polygon.contains(rounded_fallback):
        return [float(rounded_fallback.x), float(rounded_fallback.y)]
    if polygon.contains(fallback):
        # 极端退化（极窄条带）下优先保证“点在内部”这一硬约束。
        return [float(fallback.x), float(fallback.y)]
    return [float(point.x), float(point.y)]


def compute_label_anchor(geom: BaseGeometry) -> list[float]:
    """计算多边形的视觉中心锚点，返回 ``[lng, lat]``。

    先取面积最大的 Polygon，再用 ``polylabel`` 求“离边界最远”的内部点；
    若退化几何导致该点未被多边形覆盖，则回退到 ``representative_point``。
    """

    largest = _largest_polygon(geom)
    if largest is None:
        raise ValueError("compute_label_anchor 需要至少一个非空多边形")

    try:
        point = polylabel(largest, tolerance=0.01)
    except Exception:  # pragma: no cover - 仅在 GEOS 退化输入时触发
        point = largest.representative_point()

    if not largest.contains(point):
        point = largest.representative_point()
    if not largest.contains(point):  # pragma: no cover - 极端退化兜底
        if largest.contains(largest.centroid):
            point = largest.centroid
    return _round_anchor(largest, point)


def _shared_border_length(a: BaseGeometry, b: BaseGeometry) -> float:
    try:
        return float(a.boundary.intersection(b.boundary).length)
    except Exception:  # pragma: no cover - 无效几何兜底
        return 0.0


def _is_adjacent(
    a: BaseGeometry, b: BaseGeometry, min_shared_border_deg: float
) -> bool:
    if a.is_empty or b.is_empty:
        return False
    try:
        if a.touches(b):
            return True
    except Exception:  # pragma: no cover - 无效几何兜底
        pass
    return _shared_border_length(a, b) >= min_shared_border_deg


def verify_adjacency_symmetry(adj: Mapping[str, list[str]]) -> bool:
    """验证邻接表双向对称且无自环；违反时返回 ``False``。"""

    for code, neighbours in adj.items():
        if code in neighbours:
            return False
        for neighbour in neighbours:
            if neighbour not in adj:
                return False
            if code not in adj[neighbour]:
                return False
    return True


def build_adjacency(
    geometries: Mapping[str, BaseGeometry] | dict[str, BaseGeometry],
    min_shared_border_deg: float = MIN_SHARED_BORDER_DEG,
) -> dict[str, list[str]]:
    """构建无向邻接表。

    Parameters
    ----------
    geometries:
        ``{实体码: shapely 几何}``。
    min_shared_border_deg:
        共享边界长度阈值（度）。``touches`` 不成立但边界重叠足够长时仍判为邻接，
        用于吸收 GEOS 在切割/舍入后产生的亚像素缝隙。

    Returns
    -------
    dict
        每个实体都出现在结果字典中（孤立实体为空列表）；邻接列表去重并字典序排序。
    """

    items = list(geometries.items())
    adjacency: dict[str, set[str]] = {code: set() for code, _ in items}
    if len(items) < 2:
        return {code: [] for code in adjacency}

    codes = [code for code, _ in items]
    geoms = [geom for _, geom in items]
    tree = STRtree(geoms)

    for index, (code_a, geom_a) in enumerate(items):
        for candidate in tree.query(geom_a, predicate="intersects"):
            other = int(candidate)
            if other <= index:
                continue
            code_b, geom_b = items[other]
            if code_a == code_b:
                continue
            if not _is_adjacent(geom_a, geom_b, min_shared_border_deg):
                continue
            adjacency[code_a].add(code_b)
            adjacency[code_b].add(code_a)

    result = {code: sorted(neighbours) for code, neighbours in adjacency.items()}

    # 强校验：双向对称、无自环、无未知实体。
    if not verify_adjacency_symmetry(result):  # pragma: no cover - 结构性错误
        raise ValueError("邻接表未通过双向对称性校验")
    if set(result) != set(codes):  # pragma: no cover - 结构性错误
        raise ValueError("邻接表未覆盖全部实体")
    return result


def adjacency_from_geojson(path: str | Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """从 GeoJSON FeatureCollection 构建邻接表，返回 ``(邻接表, 原始文档)``。"""

    geojson_path = Path(path)
    with geojson_path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)

    geometries: dict[str, BaseGeometry] = {}
    for feature in document.get("features", []):
        code = feature.get("properties", {}).get("code")
        geometry = feature.get("geometry")
        if not code or not geometry:
            continue
        geometries[str(code)] = shape(geometry)
    return build_adjacency(geometries), document


def _main() -> int:  # pragma: no cover - CLI 入口
    parser = argparse.ArgumentParser(description="构建 GeoJSON 邻接表")
    parser.add_argument("--geojson", required=True, help="输入 FeatureCollection")
    parser.add_argument("--out", required=True, help="输出邻接 JSON")
    parser.add_argument(
        "--min-border", type=float, default=MIN_SHARED_BORDER_DEG, help="共享边界阈值（度）"
    )
    args = parser.parse_args()

    with Path(args.geojson).open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    geometries = {
        str(feature["properties"]["code"]): shape(feature["geometry"])
        for feature in document.get("features", [])
        if feature.get("geometry")
    }
    adjacency = build_adjacency(geometries, min_shared_border_deg=args.min_border)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(adjacency, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote {out_path} ({len(adjacency)} entities, "
          f"{sum(len(v) for v in adjacency.values()) // 2} edges)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
