"""Milestone 2A 测试：历史国码别名表、邻接/锚点工具与 1348 HRE 政治地理拆分。

覆盖三层不变量：

1. 4 个剧本全部 11 组国码映射的双向解析、大小写无关、短前缀与未知码透传；
2. ``compute_label_anchor`` / ``build_adjacency`` 的几何与对称性契约；
3. ``data/maps/era2/hre_entities.geojson`` 的 33 实体名册、史实属性、
   零重叠/面积守恒、飞地结构，以及邻接表的双向对称性。
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    shape,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from backend.code_aliases import (
    load_code_aliases,
    resolve_actor_code,
    resolve_geo_code,
)
from backend.paths import get_resource_path
from data_pipeline.geo.build_adjacency import (
    build_adjacency,
    compute_label_anchor,
    verify_adjacency_symmetry,
)

# 独立于被测 JSON 的期望表，避免“实现与测试同源”导致的假通过。
EXPECTED_ALIASES: dict[str, dict[str, str]] = {
    "era1_ancient": {"CAR": "CARTHA"},
    "era2_renaissance": {
        "HUN": "KINGDO",
        "MAM": "MAMLUK",
        "BYZ": "BYZANT",
        "ARA": "ARAGN",
    },
    "era3_imperial": {
        "USA": "UNITED",
        "OTT": "OTTOMA",
        "JPN": "EMPIRE",
        "ITA": "KINGDO",
    },
    "era4_modern": {"RUS": "RUSSIA", "PRK": "KOREAD"},
}

ERA_WORLD_FILES = {
    "era1_ancient": "data/maps/world_bc400.geojson",
    "era2_renaissance": "data/maps/world_1400.geojson",
    "era3_imperial": "data/maps/world_1914.geojson",
    "era4_modern": "data/maps/world_1994.geojson",
}


HRE_ENTITIES_RESOURCE = "data/maps/era2/hre_entities.geojson"
HRE_ADJACENCY_RESOURCE = "data/maps/era2/hre_adjacency.json"
WORLD_1400_RESOURCE = "data/maps/world_1400.geojson"

EXPECTED_ENTITY_CODES = {
    # 七大选侯
    "HRE_BOH",
    "HRE_BRA",
    "HRE_SAX",
    "HRE_PAL",
    "HRE_MAI",
    "HRE_TRI",
    "HRE_COL",
    # 世俗核心邦
    "HRE_AUT",
    "HRE_BAV",
    "HRE_WUR",
    "HRE_HES",
    "HRE_SAV",
    # 教产邦
    "HRE_SAL",
    "HRE_WRZ",
    "HRE_MUN",
    "HRE_UTR",
    "HRE_BRE",
    # 细分后的次级诸侯 / 边区 / 伯国
    "HRE_HOL_NL",
    "HRE_BRB",
    "HRE_LUX",
    "HRE_LOR",
    "HRE_BAD",
    "HRE_SWI",
    "HRE_TYR",
    "HRE_BRU",
    "HRE_MEC",
    "HRE_POM",
    "HRE_HOL",
    "HRE_THU",
    "HRE_NUR",
    "HRE_CLE",
    # 聚合实体
    "HRE_ITA",
    "HRE_MINOR",
}

EXPECTED_ENTITY_MINOR_SUBDIVISIONS = {
    "HRE_HOL_NL",
    "HRE_BRB",
    "HRE_LUX",
    "HRE_LOR",
    "HRE_BAD",
    "HRE_SWI",
    "HRE_TYR",
    "HRE_BRU",
    "HRE_MEC",
    "HRE_POM",
    "HRE_HOL",
    "HRE_THU",
    "HRE_NUR",
    "HRE_CLE",
}

EXPECTED_ELECTORS = {
    "HRE_BOH",
    "HRE_BRA",
    "HRE_SAX",
    "HRE_PAL",
    "HRE_MAI",
    "HRE_TRI",
    "HRE_COL",
}

EXPECTED_SECULAR_CORE = {"HRE_AUT", "HRE_BAV", "HRE_WUR", "HRE_HES", "HRE_SAV"}

EXPECTED_THEOCRATIC_CORE = {
    "HRE_SAL",
    "HRE_WRZ",
    "HRE_MUN",
    "HRE_UTR",
    "HRE_BRE",
}

KM2_PER_DEG2_AT_49N = 111.32 * 111.32 * math.cos(math.radians(49.0))


# ---------------------------------------------------------------------------
# 1. 国码别名表
# ---------------------------------------------------------------------------


def test_load_code_aliases_covers_all_four_eras() -> None:
    aliases = load_code_aliases()
    assert set(aliases) == set(EXPECTED_ALIASES)
    assert aliases == EXPECTED_ALIASES
    # lru_cache：重复调用返回同一对象。
    assert load_code_aliases() is aliases


@pytest.mark.parametrize(
    ("era_id", "actor_code", "geo_code"),
    [
        (era_id, actor, geo)
        for era_id, mapping in EXPECTED_ALIASES.items()
        for actor, geo in mapping.items()
    ],
)
def test_alias_bidirectional_resolution(
    era_id: str, actor_code: str, geo_code: str
) -> None:
    short = era_id.split("_", 1)[0]

    for era_variant in (era_id, short, era_id.upper(), short.upper()):
        assert resolve_geo_code(era_variant, actor_code) == geo_code
        assert resolve_actor_code(era_variant, geo_code) == actor_code

    # 国码大小写无关。
    assert resolve_geo_code(era_id, actor_code.lower()) == geo_code
    assert resolve_geo_code(era_id, actor_code.title()) == geo_code
    assert resolve_actor_code(era_id, geo_code.lower()) == actor_code
    assert resolve_actor_code(era_id, geo_code.title()) == actor_code


def test_alias_unknown_codes_and_era_pass_through() -> None:
    assert resolve_geo_code("era2_renaissance", "zzz") == "ZZZ"
    assert resolve_geo_code("era2", " Ven ") == "VEN"
    assert resolve_actor_code("era2_renaissance", "ven") == "VEN"
    assert resolve_actor_code("era2", "unknown") == "UNKNOWN"
    # 未知剧本不做任何映射。
    assert resolve_geo_code("era9_future", "CAR") == "CAR"
    assert resolve_actor_code("", "CARTHA") == "CARTHA"


def test_alias_short_prefix_specificity() -> None:
    assert resolve_geo_code("era2", "HUN") == "KINGDO"
    assert resolve_geo_code("era3", "ITA") == "KINGDO"
    # 前缀不能跨剧本串味。
    assert resolve_geo_code("era3", "HUN") == "HUN"
    assert resolve_geo_code("era1", "USA") == "USA"


def _geojson_codes(resource: str) -> set[str]:
    with get_resource_path(resource).open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    return {
        str(feature["properties"]["code"])
        for feature in document.get("features", [])
        if feature.get("properties", {}).get("code")
    }


@pytest.mark.parametrize("era_id", list(EXPECTED_ALIASES))
def test_alias_target_geo_codes_exist_in_world_map(era_id: str) -> None:
    codes = _geojson_codes(ERA_WORLD_FILES[era_id])
    for geo_code in EXPECTED_ALIASES[era_id].values():
        assert geo_code in codes, f"{era_id} 的 GeoJSON 码 {geo_code} 不存在于地图中"


# ---------------------------------------------------------------------------
# 2. 标签锚点与邻接表工具
# ---------------------------------------------------------------------------



def test_compute_label_anchor_polygon_is_inside_and_lng_lat() -> None:
    polygon = Polygon(
        [(120.0, 30.0), (122.0, 30.0), (122.0, 31.0), (120.0, 31.0)]
    )
    anchor = compute_label_anchor(polygon)
    assert len(anchor) == 2
    assert isinstance(anchor[0], float) and isinstance(anchor[1], float)
    # 经度在前：锚点应落在东经 120~122、北纬 30~31。
    assert 120.0 < anchor[0] < 122.0
    assert 30.0 < anchor[1] < 31.0
    assert polygon.covers(Point(anchor[0], anchor[1]))


def test_compute_label_anchor_prefers_largest_multipolygon() -> None:
    huge = Polygon(
        [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    )
    tiny = Polygon(
        [(50.0, 50.0), (50.2, 50.0), (50.2, 50.2), (50.0, 50.2)]
    )
    multipolygon = MultiPolygon([tiny, huge])
    anchor = compute_label_anchor(multipolygon)
    assert huge.covers(Point(anchor[0], anchor[1]))
    assert 0.0 < anchor[0] < 4.0
    assert 0.0 < anchor[1] < 4.0


def test_compute_label_anchor_handles_geometry_collection() -> None:
    polygon = Polygon([(10.0, 10.0), (14.0, 10.0), (14.0, 12.0), (10.0, 12.0)])
    collection = GeometryCollection([LineString([(0, 0), (1, 1)]), polygon])
    anchor = compute_label_anchor(collection)
    assert polygon.covers(Point(anchor[0], anchor[1]))


def test_compute_label_anchor_rejects_empty_geometry() -> None:
    with pytest.raises(ValueError):
        compute_label_anchor(GeometryCollection())


def _square(x0: float, y0: float, size: float = 1.0) -> Polygon:
    return Polygon(
        [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)]
    )


def test_build_adjacency_touching_and_symmetry() -> None:
    geometries = {
        "A": _square(0.0, 0.0),
        "B": _square(1.0, 0.0),  # 与 A 共边，并与 C 在角点接触
        "C": _square(0.0, 1.0),  # 与 A 共边，并与 B 在角点接触
        "D": _square(5.0, 5.0),  # 孤立
    }
    adjacency = build_adjacency(geometries)
    assert set(adjacency) == set(geometries)
    assert adjacency["A"] == ["B", "C"]
    # shapely.touches 对“角点接触”同样成立，符合邻接判定契约。
    assert adjacency["B"] == ["A", "C"]
    assert adjacency["C"] == ["A", "B"]
    assert adjacency["D"] == []
    assert adjacency["D"] == []
    assert verify_adjacency_symmetry(adjacency) is True


def test_build_adjacency_sorted_and_deduplicated() -> None:
    geometries = {code: _square(index * 1.0, 0.0) for index, code in enumerate("CBA")}
    adjacency = build_adjacency(geometries)
    for neighbours in adjacency.values():
        assert neighbours == sorted(set(neighbours))
    assert adjacency["A"] == ["B"]
    assert adjacency["B"] == ["A", "C"]


def test_build_adjacency_gap_breaks_contact() -> None:
    geometries = {
        "A": _square(0.0, 0.0),
        "B": _square(1.01, 0.0),  # 1/100 度缝隙
    }
    adjacency = build_adjacency(geometries)
    assert adjacency["A"] == []
    assert adjacency["B"] == []


def test_build_adjacency_single_and_empty_inputs() -> None:
    assert build_adjacency({}) == {}
    assert build_adjacency({"A": _square(0.0, 0.0)}) == {"A": []}


def test_verify_adjacency_symmetry_detects_violations() -> None:
    assert verify_adjacency_symmetry({"A": ["B"], "B": ["A"]}) is True
    assert verify_adjacency_symmetry({"A": ["B"], "B": []}) is False
    assert verify_adjacency_symmetry({"A": ["A"]}) is False
    assert verify_adjacency_symmetry({"A": ["B"], "B": ["A"], "C": ["Z"]}) is False


# ---------------------------------------------------------------------------
# 3. HRE 1348 实体与邻接资产
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hre_document() -> dict[str, Any]:
    path = get_resource_path(HRE_ENTITIES_RESOURCE)
    assert path.exists(), f"缺少 {HRE_ENTITIES_RESOURCE}，请先运行构建脚本"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def features(hre_document: dict[str, Any]) -> list[dict[str, Any]]:
    assert hre_document.get("type") == "FeatureCollection"
    return hre_document["features"]


@pytest.fixture(scope="module")
def properties(features: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {feature["properties"]["code"]: feature["properties"] for feature in features}


@pytest.fixture(scope="module")
def geometries(features: list[dict[str, Any]]) -> dict[str, BaseGeometry]:
    return {
        feature["properties"]["code"]: shape(feature["geometry"])
        for feature in features
    }


def test_hre_roster_is_complete_and_unique(
    features: list[dict[str, Any]], properties: dict[str, dict[str, Any]]
) -> None:
    codes = [feature["properties"]["code"] for feature in features]
    assert len(features) == 33
    assert len(codes) == len(set(codes))
    assert set(codes) == EXPECTED_ENTITY_CODES
    assert set(properties) == EXPECTED_ENTITY_CODES


def test_hre_electors_are_exactly_seven(properties: dict[str, dict[str, Any]]) -> None:
    electors = {
        code for code, props in properties.items() if props["is_elector"] is True
    }
    assert electors == EXPECTED_ELECTORS
    assert len(electors) == 7


def test_hre_emperor_is_only_bohemia(properties: dict[str, dict[str, Any]]) -> None:
    emperors = [
        code for code, props in properties.items() if props["is_hre_emperor"]
    ]
    assert emperors == ["HRE_BOH"]
    assert sum(1 for props in properties.values() if props["is_hre_emperor"]) == 1
    assert properties["HRE_AUT"]["is_hre_emperor"] is False
    assert properties["HRE_BOH"]["display_name"] == "波希米亚王国"


def test_hre_required_properties_and_label_anchors(
    properties: dict[str, dict[str, Any]],
    geometries: dict[str, BaseGeometry],
) -> None:
    required = {
        "code",
        "name",
        "display_name",
        "regime_class",
        "tier",
        "is_elector",
        "is_hre_emperor",
        "hre_member",
        "label_anchor",
    }
    for code, props in properties.items():
        assert required <= set(props), f"{code} 缺少属性 {required - set(props)}"
        assert props["code"] == code
        assert props["hre_member"] == "member"
        assert isinstance(props["is_elector"], bool)
        assert isinstance(props["is_hre_emperor"], bool)
        assert any(
            "\u4e00" <= char <= "\u9fff" for char in props["display_name"]
        ), f"{code} display_name 不含中文"
        anchor = props["label_anchor"]
        assert isinstance(anchor, list) and len(anchor) == 2
        lng, lat = anchor
        assert -180.0 <= lng <= 180.0
        assert -90.0 <= lat <= 90.0
        assert geometries[code].covers(
            Point(lng, lat)
        ), f"{code} label_anchor 不在几何内部"


def test_hre_regime_classes_and_tiers(properties: dict[str, dict[str, Any]]) -> None:
    for code in EXPECTED_THEOCRATIC_CORE | {"HRE_MAI", "HRE_TRI", "HRE_COL"}:
        assert properties[code]["regime_class"] == "theocracy"
        assert properties[code]["tier"] == "minor"
    for code in EXPECTED_SECULAR_CORE | {"HRE_BOH", "HRE_BRA", "HRE_SAX", "HRE_PAL"}:
        assert properties[code]["regime_class"] == "absolutist"
    assert properties["HRE_MINOR"]["regime_class"] == "federative"
    assert properties["HRE_MINOR"]["tier"] == "background"
    assert properties["HRE_ITA"]["regime_class"] == "federative"
    assert properties["HRE_ITA"]["tier"] == "background"
    # 教产邦全集恰为 8 个：5 个核心教产邦 + 3 大教区。
    theocracies = {
        code for code, props in properties.items() if props["regime_class"] == "theocracy"
    }
    assert theocracies == EXPECTED_THEOCRATIC_CORE | {"HRE_MAI", "HRE_TRI", "HRE_COL"}


def test_hre_subdivided_minor_entities_regimes(
    properties: dict[str, dict[str, Any]],
) -> None:
    """细分后的 14 个次级实体：tier 均为 minor，政体落在合法集合内。"""

    assert EXPECTED_ENTITY_MINOR_SUBDIVISIONS <= set(EXPECTED_ENTITY_CODES)
    assert EXPECTED_ENTITY_MINOR_SUBDIVISIONS.isdisjoint(EXPECTED_THEOCRATIC_CORE)
    for code in EXPECTED_ENTITY_MINOR_SUBDIVISIONS:
        props = properties[code]
        assert props["tier"] == "minor", f"{code} tier 应为 minor"
        assert props["regime_class"] in {
            "absolutist",
            "federative",
            "mercantile_oligarchy",
        }, f"{code} 非法政体：{props['regime_class']}"
        assert props["is_elector"] is False, f"{code} 不应是选侯"
        assert props["is_hre_emperor"] is False, f"{code} 不应是皇帝"
    # 名册分类自洽：minor 细分实体 + 已知核心 = 除 2 个聚合体外全部实体。
    assert (
        EXPECTED_ENTITY_MINOR_SUBDIVISIONS
        | EXPECTED_THEOCRATIC_CORE
        | {"HRE_MAI", "HRE_TRI", "HRE_COL"}
        | EXPECTED_SECULAR_CORE
        | {"HRE_BOH", "HRE_BRA", "HRE_SAX", "HRE_PAL"}
        | {"HRE_ITA", "HRE_MINOR"}
    ) == EXPECTED_ENTITY_CODES


def test_hre_pal_has_two_separated_exclaves(geometries: dict[str, BaseGeometry]) -> None:
    pal = geometries["HRE_PAL"]
    assert isinstance(pal, MultiPolygon)
    assert len(pal.geoms) >= 2
    assert all(part.area > 0 for part in pal.geoms)
    # 莱茵普法尔茨（西）与上普法尔茨（东）确实分离。
    assert any(part.centroid.x < 9.0 for part in pal.geoms)
    assert any(part.centroid.x > 11.0 for part in pal.geoms)


def test_hre_minor_is_fragmented(geometries: dict[str, BaseGeometry]) -> None:
    minor = geometries["HRE_MINOR"]
    assert isinstance(minor, MultiPolygon)
    assert len(minor.geoms) >= 3
    assert all(part.exterior is not None for part in minor.geoms)


def test_hre_geometries_are_valid(geometries: dict[str, BaseGeometry]) -> None:
    for code, geom in geometries.items():
        assert not geom.is_empty
        assert geom.is_valid, f"{code} 几何无效"
        assert geom.area > 0


def test_hre_area_conservation(geometries: dict[str, BaseGeometry]) -> None:
    with get_resource_path(WORLD_1400_RESOURCE).open("r", encoding="utf-8") as handle:
        world = json.load(handle)
    hre_shapes = [
        shape(feature["geometry"])
        for feature in world["features"]
        if feature["properties"]["code"] == "HRE"
    ]
    hre = unary_union(hre_shapes)
    if not hre.is_valid:
        hre = make_valid(hre)

    parts_area = sum(geom.area for geom in geometries.values())
    relative_error = abs(hre.area - parts_area) / hre.area
    assert relative_error < 0.03
    assert relative_error < 0.001


def _polygonal_area(geom: BaseGeometry) -> float:
    if geom.is_empty:
        return 0.0
    if isinstance(geom, Polygon):
        return geom.area
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        return sum(_polygonal_area(child) for child in geom.geoms)
    return 0.0


def test_hre_entities_do_not_overlap(
    geometries: dict[str, BaseGeometry],
) -> None:
    items = list(geometries.items())
    worst_km2 = 0.0
    worst_pair = ""
    for index, (code_a, geom_a) in enumerate(items):
        for code_b, geom_b in items[index + 1 :]:
            if not geom_a.intersects(geom_b):
                continue
            overlap_deg2 = _polygonal_area(geom_a.intersection(geom_b))
            overlap_km2 = overlap_deg2 * KM2_PER_DEG2_AT_49N
            if overlap_km2 > worst_km2:
                worst_km2 = overlap_km2
                worst_pair = f"{code_a}/{code_b}"
    assert worst_km2 < 1.0, f"{worst_pair} 重叠 {worst_km2:.6f} km²"


def test_hre_adjacency_covers_all_entities_and_is_symmetric() -> None:
    path = get_resource_path(HRE_ADJACENCY_RESOURCE)
    assert path.exists(), f"缺少 {HRE_ADJACENCY_RESOURCE}，请先运行构建脚本"
    with path.open("r", encoding="utf-8") as handle:
        adjacency = json.load(handle)

    assert set(adjacency) == EXPECTED_ENTITY_CODES
    assert verify_adjacency_symmetry(adjacency) is True
    for code, neighbours in adjacency.items():
        assert neighbours, f"{code} 没有邻接实体"
        assert neighbours == sorted(set(neighbours))
        for neighbour in neighbours:
            assert neighbour in adjacency
            assert code in adjacency[neighbour]


def test_hre_adjacency_matches_geometry_contacts(
    geometries: dict[str, BaseGeometry],
) -> None:
    path = get_resource_path(HRE_ADJACENCY_RESOURCE)
    with path.open("r", encoding="utf-8") as handle:
        adjacency = json.load(handle)

    # 邻接表是几何接触的忠实超集/子集：任何实际接触都应被记录。
    for index, (code_a, geom_a) in enumerate(geometries.items()):
        for code_b, geom_b in list(geometries.items())[index + 1 :]:
            if geom_a.touches(geom_b):
                assert code_b in adjacency[code_a]
                assert code_a in adjacency[code_b]
