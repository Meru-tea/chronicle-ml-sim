"""1348 年神圣罗马帝国政治地理拆分。

读取 ``data/maps/world_1400.geojson`` 中 ``code == "HRE"`` 的外环多边形，
按查理四世在位（1348 年）的史实优先级顺序，把整块 HRE 依次裁切成
7 个选帝侯 + 5 个核心世俗诸侯 + 5 个核心主教领 + 1 个中小诸侯/自由市联席
（``HRE_MINOR``），输出：

* ``data/maps/era2/hre_entities.geojson`` —— 18 个 Feature，属性含标签锚点
* ``data/maps/era2/hre_adjacency.json`` —— 双向对称邻接表

裁切采用“优先级顺序 + 差集”策略：先裁小块主教领与飞地，再从 ``remaining``
中扣除，最后剩下的整体作为 ``HRE_MINOR``。因此各实体在数学上互不重叠，
面积严格守恒。

运行::

    python -m data_pipeline.geo.build_hre_split
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from backend.paths import get_resource_path
from data_pipeline.geo.build_adjacency import (
    build_adjacency,
    compute_label_anchor,
    verify_adjacency_symmetry,
)

WORLD_1400_RESOURCE = "data/maps/world_1400.geojson"
ENTITIES_RESOURCE = "data/maps/era2/hre_entities.geojson"
ADJACENCY_RESOURCE = "data/maps/era2/hre_adjacency.json"

HRE_CODE = "HRE"
KM2_PER_DEG2_AT_49N = 111.32 * 111.32 * math.cos(math.radians(49.0))

# 每个实体由若干 ``(lng, lat, radius_deg)`` 圆盘种子构成。种子只决定裁切范围，
# 最终几何是种子与 ``remaining`` 的交集，因此不必手工描绘精确边界。
HRE_ENTITY_SPECS: dict[str, dict[str, Any]] = {
    "HRE_BOH": {
        "name": "Kingdom of Bohemia",
        "display_name": "波希米亚王国",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": True,
        "seeds": [
            (14.42, 50.09, 0.80),
            (16.60, 49.20, 0.65),
            (17.03, 51.11, 0.70),
            (14.47, 48.97, 0.42),
            (13.38, 49.75, 0.42),
            (17.90, 49.94, 0.34),
        ],
    },
    "HRE_BRA": {
        "name": "Margraviate of Brandenburg",
        "display_name": "勃兰登堡藩侯",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (13.40, 52.52, 0.75),
            (12.55, 52.41, 0.55),
            (11.86, 52.60, 0.50),
            (14.55, 52.35, 0.50),
            (14.33, 51.76, 0.40),
            (13.87, 53.32, 0.40),
        ],
    },
    "HRE_SAX": {
        "name": "Duchy of Saxe-Wittenberg",
        "display_name": "萨克森-维滕贝格",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (12.65, 51.87, 0.50),
            (13.00, 51.56, 0.32),
            (12.30, 52.00, 0.30),
        ],
    },
    "HRE_PAL": {
        "name": "Electoral Palatinate",
        "display_name": "普法尔茨选侯",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": False,
        # 莱茵普法尔茨 + 上普法尔茨飞地，刻意保持两块分离。
        "seeds": [
            (8.69, 49.41, 0.30),
            (8.47, 49.49, 0.25),
            (8.12, 49.75, 0.22),
            (11.86, 49.44, 0.42),
            (12.18, 49.45, 0.25),
        ],
    },
    "HRE_MAI": {
        "name": "Archbishopric of Mainz",
        "display_name": "美因茨大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (8.27, 50.00, 0.32),
            (9.15, 49.98, 0.35),
            (11.03, 50.98, 0.40),
        ],
    },
    "HRE_TRI": {
        "name": "Archbishopric of Trier",
        "display_name": "特里尔大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (6.64, 49.75, 0.35),
            (7.60, 50.36, 0.32),
        ],
    },
    "HRE_COL": {
        "name": "Archbishopric of Cologne",
        "display_name": "科隆大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": True,
        "is_hre_emperor": False,
        # 科隆-波恩 + 威斯特法伦（绍尔兰）飞地。
        "seeds": [
            (6.96, 50.94, 0.30),
            (7.10, 50.73, 0.22),
            (8.06, 51.40, 0.40),
            (8.10, 51.57, 0.25),
        ],
    },
    "HRE_AUT": {
        "name": "Duchy of Austria",
        "display_name": "奥地利公国",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (16.37, 48.21, 0.80),
            (14.29, 48.31, 0.60),
            (15.44, 47.07, 0.55),
            (11.40, 47.27, 0.50),
            (14.30, 46.62, 0.45),
        ],
    },
    "HRE_BAV": {
        "name": "Duchy of Bavaria",
        "display_name": "巴伐利亚公国",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (11.58, 48.14, 0.70),
            (12.10, 49.02, 0.55),
            (12.15, 48.54, 0.45),
            (10.90, 48.37, 0.45),
            (11.08, 49.45, 0.45),
            (13.43, 48.57, 0.35),
        ],
    },
    "HRE_WUR": {
        "name": "County of Wurttemberg",
        "display_name": "符腾堡伯爵领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.18, 48.78, 0.42),
            (9.05, 48.52, 0.30),
            (9.55, 48.90, 0.28),
        ],
    },
    "HRE_HES": {
        "name": "Landgraviate of Hesse",
        "display_name": "黑森方伯领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.49, 51.31, 0.45),
            (8.77, 50.81, 0.40),
            (8.65, 49.87, 0.35),
            (9.68, 50.55, 0.35),
        ],
    },
    "HRE_SAV": {
        "name": "County of Savoy",
        "display_name": "萨伏依伯爵领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (5.92, 45.56, 0.45),
            (7.69, 45.07, 0.45),
            (7.32, 45.74, 0.35),
            (6.14, 46.20, 0.30),
        ],
    },
    "HRE_SAL": {
        "name": "Archbishopric of Salzburg",
        "display_name": "萨尔茨堡大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (13.05, 47.81, 0.42),
            (12.85, 47.25, 0.32),
        ],
    },
    "HRE_WRZ": {
        "name": "Prince-Bishopric of Wurzburg",
        "display_name": "维尔茨堡主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.93, 49.79, 0.45),
            (10.20, 49.60, 0.30),
        ],
    },
    "HRE_MUN": {
        "name": "Prince-Bishopric of Munster",
        "display_name": "明斯特主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (7.63, 51.96, 0.45),
            (7.90, 51.70, 0.30),
        ],
    },
    "HRE_UTR": {
        "name": "Prince-Bishopric of Utrecht",
        "display_name": "乌得勒支主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (5.12, 52.09, 0.50),
            (5.55, 52.00, 0.35),
        ],
    },
    "HRE_BRE": {
        "name": "Archbishopric of Bremen",
        "display_name": "不来梅大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (8.80, 53.08, 0.45),
            (8.60, 53.30, 0.30),
        ],
    },
    "HRE_MINOR": {
        "name": "Imperial Estates and Free Cities",
        "display_name": "神罗中小诸侯与自由市联席",
        "regime_class": "federative",
        "tier": "background",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [],
    },
}

# 先裁小块的选帝侯主教领/飞地，再裁大块世俗诸侯；最后剩余即 HRE_MINOR。
CUT_PRIORITY: tuple[str, ...] = (
    "HRE_SAL",
    "HRE_WRZ",
    "HRE_MUN",
    "HRE_UTR",
    "HRE_BRE",
    "HRE_MAI",
    "HRE_TRI",
    "HRE_COL",
    "HRE_PAL",
    "HRE_WUR",
    "HRE_HES",
    "HRE_SAV",
    "HRE_SAX",
    "HRE_BRA",
    "HRE_BAV",
    "HRE_AUT",
    "HRE_BOH",
)


def extract_polygonal(geom: BaseGeometry | None) -> BaseGeometry:
    """只保留几何中的多边形部件（丢弃线/点噪声），返回 Polygon 或 MultiPolygon。"""

    if geom is None:
        return GeometryCollection()

    polygons: list[Polygon] = []

    def visit(item: BaseGeometry) -> None:
        if item.is_empty:
            return
        if isinstance(item, Polygon):
            if item.area > 0:
                polygons.append(item)
        elif isinstance(item, (MultiPolygon, GeometryCollection)):
            for child in item.geoms:
                visit(child)

    visit(geom)
    if not polygons:
        return GeometryCollection()
    if len(polygons) == 1:
        return polygons[0]
    return MultiPolygon(polygons)


def _valid_polygonal(geom: BaseGeometry | None) -> BaseGeometry:
    polygonal = extract_polygonal(geom)
    if polygonal.is_empty or polygonal.is_valid:
        return polygonal
    return extract_polygonal(make_valid(polygonal))


def load_hre_geometry(path: str | Path | None = None) -> BaseGeometry:
    """读取 ``world_1400.geojson`` 中全部 HRE 要素并合并为有效多边形。"""

    world_path = Path(path) if path is not None else get_resource_path(WORLD_1400_RESOURCE)
    with world_path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)

    hre_shapes = [
        shape(feature["geometry"])
        for feature in document.get("features", [])
        if feature.get("properties", {}).get("code") == HRE_CODE
        and feature.get("geometry")
    ]
    if not hre_shapes:
        raise ValueError(f"{world_path} 中未找到 code == {HRE_CODE!r} 的要素")

    merged = unary_union(hre_shapes) if len(hre_shapes) > 1 else hre_shapes[0]
    if not merged.is_valid:
        merged = make_valid(merged)
    geometry = _valid_polygonal(merged)
    if geometry.is_empty:
        raise ValueError("HRE 几何为空或不可提取多边形")
    return geometry


def _seed_geometry(seeds: list[tuple[float, float, float]]) -> BaseGeometry:
    if not seeds:
        return GeometryCollection()
    return unary_union(
        [Point(lng, lat).buffer(radius, quad_segs=8) for lng, lat, radius in seeds]
    )


def build_entity_geometries(hre: BaseGeometry) -> dict[str, BaseGeometry]:
    """按优先级顺序裁切 HRE，返回 ``{实体码: 几何}``（含 ``HRE_MINOR``）。"""

    remaining = _valid_polygonal(hre)
    parts: dict[str, BaseGeometry] = {}

    for code in CUT_PRIORITY:
        seeds = HRE_ENTITY_SPECS[code]["seeds"]
        seed_geom = _seed_geometry(seeds)
        part = _valid_polygonal(seed_geom.intersection(remaining))
        if part.is_empty:
            raise ValueError(f"{code} 的种子未与 HRE 相交，裁切结果为空")
        parts[code] = part
        remaining = _valid_polygonal(remaining.difference(part))

    minor = _valid_polygonal(remaining)
    if minor.is_empty:
        raise ValueError("HRE_MINOR 差集为空：种子覆盖了全部 HRE 领土")
    parts["HRE_MINOR"] = minor

    # 保持输出顺序与名册一致。
    return {code: parts[code] for code in HRE_ENTITY_SPECS}


def _feature(code: str, geom: BaseGeometry) -> dict[str, Any]:
    spec = HRE_ENTITY_SPECS[code]
    return {
        "type": "Feature",
        "properties": {
            "code": code,
            "name": spec["name"],
            "display_name": spec["display_name"],
            "regime_class": spec["regime_class"],
            "tier": spec["tier"],
            "is_elector": bool(spec["is_elector"]),
            "is_hre_emperor": bool(spec["is_hre_emperor"]),
            "hre_member": "member",
            "label_anchor": compute_label_anchor(geom),
        },
        "geometry": geom.__geo_interface__,
    }


def _polygon_count(geom: BaseGeometry) -> int:
    if isinstance(geom, Polygon):
        return 1
    if isinstance(geom, MultiPolygon):
        return len(geom.geoms)
    if isinstance(geom, GeometryCollection):
        return sum(1 for child in geom.geoms if isinstance(child, Polygon))
    return 0


def _max_pairwise_overlap_km2(parts: dict[str, BaseGeometry]) -> float:
    items = list(parts.items())
    worst = 0.0
    for index, (_, geom_a) in enumerate(items):
        for _, geom_b in items[index + 1 :]:
            if not geom_a.intersects(geom_b):
                continue
            overlap = _valid_polygonal(geom_a.intersection(geom_b)).area
            worst = max(worst, overlap * KM2_PER_DEG2_AT_49N)
    return worst


def validate_entities(
    hre: BaseGeometry, parts: dict[str, BaseGeometry]
) -> dict[str, Any]:
    """校验面积守恒、零重叠、几何有效性与飞地数量，返回统计字典。"""

    if set(parts) != set(HRE_ENTITY_SPECS):
        missing = set(HRE_ENTITY_SPECS) - set(parts)
        extra = set(parts) - set(HRE_ENTITY_SPECS)
        raise ValueError(f"实体名册不一致 missing={sorted(missing)} extra={sorted(extra)}")

    for code, geom in parts.items():
        if geom.is_empty:
            raise ValueError(f"{code} 几何为空")
        if not geom.is_valid:
            raise ValueError(f"{code} 几何无效")

    total_area = sum(geom.area for geom in parts.values())
    area_error = abs(hre.area - total_area) / hre.area if hre.area else 0.0
    if area_error >= 0.03:
        raise ValueError(f"面积不守恒：误差 {area_error:.2%}")

    max_overlap_km2 = _max_pairwise_overlap_km2(parts)
    if max_overlap_km2 >= 1.0:
        raise ValueError(f"实体两两重叠过大：{max_overlap_km2:.6f} km²")

    if not isinstance(parts["HRE_PAL"], MultiPolygon) or _polygon_count(
        parts["HRE_PAL"]
    ) < 2:
        raise ValueError("HRE_PAL 必须为含 2 块以上飞地的 MultiPolygon")

    minor_polygons = _polygon_count(parts["HRE_MINOR"])
    if minor_polygons < 3:
        raise ValueError(f"HRE_MINOR 外环多边形数 {minor_polygons} < 3")

    emperor_count = sum(
        1 for spec in HRE_ENTITY_SPECS.values() if spec["is_hre_emperor"]
    )
    if emperor_count != 1:
        raise ValueError("is_hre_emperor 必须且只能有一个实体")

    return {
        "entity_count": len(parts),
        "hre_area": hre.area,
        "parts_area": total_area,
        "area_error_pct": area_error * 100.0,
        "max_overlap_km2": max_overlap_km2,
        "minor_polygon_count": minor_polygons,
        "pal_polygon_count": _polygon_count(parts["HRE_PAL"]),
        "elector_count": sum(
            1 for spec in HRE_ENTITY_SPECS.values() if spec["is_elector"]
        ),
    }


def build_feature_collection(hre: BaseGeometry) -> dict[str, Any]:
    parts = build_entity_geometries(hre)
    features = [_feature(code, geom) for code, geom in parts.items()]
    return {"type": "FeatureCollection", "features": features}


def build_and_write(
    world_path: str | Path | None = None,
    entities_path: str | Path | None = None,
    adjacency_path: str | Path | None = None,
) -> dict[str, Any]:
    """完整构建流程：拆分 -> 校验 -> 写 GeoJSON -> 建邻接表 -> 写 JSON。"""

    hre = load_hre_geometry(world_path)
    parts = build_entity_geometries(hre)
    stats = validate_entities(hre, parts)

    adjacency = build_adjacency(parts)
    if not verify_adjacency_symmetry(adjacency):  # pragma: no cover - 结构性错误
        raise ValueError("邻接表未通过双向对称性校验")
    stats["adjacency_edges"] = sum(len(v) for v in adjacency.values()) // 2

    collection = {
        "type": "FeatureCollection",
        "features": [_feature(code, geom) for code, geom in parts.items()],
    }

    entities_out = (
        Path(entities_path) if entities_path is not None else get_resource_path(ENTITIES_RESOURCE)
    )
    adjacency_out = (
        Path(adjacency_path)
        if adjacency_path is not None
        else get_resource_path(ADJACENCY_RESOURCE)
    )
    entities_out.parent.mkdir(parents=True, exist_ok=True)
    adjacency_out.parent.mkdir(parents=True, exist_ok=True)

    with entities_out.open("w", encoding="utf-8") as handle:
        json.dump(collection, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    with adjacency_out.open("w", encoding="utf-8") as handle:
        json.dump(adjacency, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    stats["entities_path"] = str(entities_out)
    stats["adjacency_path"] = str(adjacency_out)
    return stats


def _print_summary(stats: dict[str, Any]) -> None:
    print("HRE 1348 拆分完成")
    print(f"  实体数            : {stats['entity_count']}（选帝侯 {stats['elector_count']}）")
    print(f"  HRE 面积          : {stats['hre_area']:.5f} deg²")
    print(f"  实体面积合计      : {stats['parts_area']:.5f} deg²")
    print(f"  面积误差          : {stats['area_error_pct']:.8f}%")
    print(f"  最大两两重叠      : {stats['max_overlap_km2']:.10f} km²")
    print(f"  HRE_PAL 多边形数  : {stats['pal_polygon_count']}")
    print(f"  HRE_MINOR 多边形数: {stats['minor_polygon_count']}")
    print(f"  邻接边数          : {stats['adjacency_edges']}")
    print(f"  -> {stats['entities_path']}")
    print(f"  -> {stats['adjacency_path']}")


def main() -> int:
    stats = build_and_write()
    _print_summary(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
