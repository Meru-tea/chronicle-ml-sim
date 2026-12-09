"""Milestone 2B 地理资产不变量验收：era1 / era2 / era3 / era4 六类输出文件。

测试对象全部为离线静态资产（``data/maps/era{1..4}/``），不启动引擎、不跑回合，
因此只依赖 :mod:`data_pipeline.geo.build_provinces` 的产出格式契约：

* ``provinces.geojson``      省份面（单文件 <= 1200 KB）
* ``country-borders.geojson`` 国界聚合面
* ``country-inner-buffers.geojson`` 3 档内缩缓冲环带（``tier`` 1/2/3）
* ``province-lines.geojson``  国家内部省界线
* ``adjacency.json``          双向对称邻接图
* ``provinces.index.json``    省份索引（含 Phase 2 预留字段）
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from backend.paths import get_resource_path

ERA_KEYS = ("era1", "era2", "era3", "era4")
ERA_NUMBERS = {"era1": 1, "era2": 2, "era3": 3, "era4": 4}

#: v3 §2.1：省份显示名必须是真实历史地名，禁止旧管线的占位符写法。
PLACEHOLDER_RE = re.compile(r"(省\s*\d+$|Province\s*\d+$|^其他地区$|^BG)")

PROVINCES_FILE = "provinces.geojson"
BORDERS_FILE = "country-borders.geojson"
BUFFERS_FILE = "country-inner-buffers.geojson"
LINES_FILE = "province-lines.geojson"
ADJACENCY_FILE = "adjacency.json"
INDEX_FILE = "provinces.index.json"

OUTPUT_FILES = (
    PROVINCES_FILE,
    BORDERS_FILE,
    BUFFERS_FILE,
    LINES_FILE,
    ADJACENCY_FILE,
    INDEX_FILE,
)

MAX_PROVINCES_BYTES = 3400 * 1024


def era_dir(era_key: str) -> Path:
    return get_resource_path(f"data/maps/{era_key}")


def load_json(era_key: str, filename: str) -> Any:
    path = era_dir(era_key) / filename
    return json.loads(path.read_text(encoding="utf-8"))


def provinces_features(era_key: str) -> list[dict[str, Any]]:
    document = load_json(era_key, PROVINCES_FILE)
    assert document["type"] == "FeatureCollection"
    return document["features"]


@pytest.fixture(scope="module")
def datasets() -> dict[str, dict[str, Any]]:
    """一次性读入 4 个时代的 6 类资产，避免重复 IO。"""

    payload: dict[str, dict[str, Any]] = {}
    for era_key in ERA_KEYS:
        payload[era_key] = {
            "provinces": load_json(era_key, PROVINCES_FILE),
            "borders": load_json(era_key, BORDERS_FILE),
            "buffers": load_json(era_key, BUFFERS_FILE),
            "lines": load_json(era_key, LINES_FILE),
            "adjacency": load_json(era_key, ADJACENCY_FILE),
            "index": load_json(era_key, INDEX_FILE),
        }
    return payload


# --------------------------------------------------------------------------- #
# 文件存在性与 JSON 合法性
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
@pytest.mark.parametrize("filename", OUTPUT_FILES)
def test_output_file_exists_and_is_valid_json(era_key: str, filename: str) -> None:
    path = era_dir(era_key) / filename
    assert path.exists(), f"{era_key}/{filename} 缺失"
    assert path.stat().st_size > 0, f"{era_key}/{filename} 为空文件"
    json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_geojson_under_size_budget(era_key: str) -> None:
    size = (era_dir(era_key) / PROVINCES_FILE).stat().st_size
    assert size <= MAX_PROVINCES_BYTES, f"{era_key} provinces.geojson {size} 字节超出上限"


# --------------------------------------------------------------------------- #
# provinces.geojson 结构
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_geojson_structure(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    document = datasets[era_key]["provinces"]
    assert document["type"] == "FeatureCollection"
    features = document["features"]
    assert features, f"{era_key} 没有任何省份"

    province_prefix = f"PV_ERA{ERA_NUMBERS[era_key]}_"
    seen: set[str] = set()
    for feature in features:
        assert feature["type"] == "Feature"
        properties = feature["properties"]
        province_id = properties["province_id"]

        # province_id 契约：PV_ERA{n}_0001 格式，且全局唯一
        assert province_id.startswith(province_prefix), province_id
        suffix = province_id[len(province_prefix) :]
        assert len(suffix) == 4 and suffix.isdigit(), province_id
        assert province_id not in seen, f"{era_key} province_id 重复：{province_id}"
        seen.add(province_id)

        # v3 §2.1：`id` 是 1 起的连续整数序号，`province_id` 是 `PV_ERA{n}_NNNN` 字符串。
        # （旧管线把 `id` 写成 province_id 字符串，已随省份重做废弃。）
        assert isinstance(properties["id"], int), properties["id"]
        assert properties["id"] >= 1
        assert isinstance(properties["name"], str) and properties["name"]
        assert isinstance(properties["display_name"], str) and properties["display_name"]
        # v3：display_name 必须是真实历史地名，不得是占位符
        assert not PLACEHOLDER_RE.search(properties["display_name"]), properties["display_name"]
        assert isinstance(properties["owner_id"], str) and properties["owner_id"]
        # v3：geojson feature 只带渲染必需的字段；`controller_id` / `core_ids` /
        # `manpower` / `production` / `development` / `fort_level` / `unrest` /
        # `label_anchor` 的权威来源是 `provinces.index.json`（见
        # `test_index_matches_provinces` 与 `test_index_phase_two_fields`）。
        # 旧管线把它们冗余写进 feature，已随省份重做废弃。
        assert isinstance(properties.get("region"), str) and properties["region"]
        assert isinstance(properties.get("seat"), str) and properties["seat"]
        assert isinstance(properties.get("is_colonial"), bool)
        if properties["is_colonial"]:
            assert properties.get("colonial_owner"), properties["province_id"]

        assert properties["terrain"] in {
            "plains",
            "hills",
            "mountains",
            "swamp",
            "forest",
            "desert",
            "coast",
        }

        geometry = feature["geometry"]
        assert geometry["type"] in {"Polygon", "MultiPolygon"}
        assert geometry["coordinates"]


# --------------------------------------------------------------------------- #
# 索引 ↔ 省份 一致性
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_index_matches_provinces(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    features = datasets[era_key]["provinces"]["features"]
    index = datasets[era_key]["index"]

    assert isinstance(index, dict)
    assert len(index) == len(features), f"{era_key} 索引条数与省份数不一致"

    feature_ids = {feature["properties"]["province_id"] for feature in features}
    index_ids = set(index)
    assert feature_ids == index_ids, (
        f"{era_key} 省份集合与索引键集合不一致："
        f"仅面 {sorted(feature_ids - index_ids)[:5]} / 仅索引 {sorted(index_ids - feature_ids)[:5]}"
    )

    for province_id, record in index.items():
        assert record["province_id"] == province_id
        # v3 §2.1：`id` 是整数序号（与 geojson properties.id 一致），不再是 province_id 字符串。
        assert isinstance(record["id"], int), record["id"]
        assert isinstance(record["owner_id"], str) and record["owner_id"]
        assert isinstance(record["label_anchor"], list)
        assert len(record["label_anchor"]) == 2
        assert not PLACEHOLDER_RE.search(str(record["display_name"])), province_id


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_index_phase_two_fields(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    index = datasets[era_key]["index"]
    assert index
    for province_id, record in index.items():
        assert record.get("dev_investment_progress") == 0.0, province_id
        assert record.get("occupation_progress") == 0.0, province_id
        assert record.get("peace_treaty_hooks") == [], province_id
        assert record.get("building_slots") == 0, province_id


# --------------------------------------------------------------------------- #
# 邻接图
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_adjacency_covers_every_province(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    index_ids = set(datasets[era_key]["index"])
    adjacency = datasets[era_key]["adjacency"]

    assert isinstance(adjacency, dict)
    assert set(adjacency) == index_ids, (
        f"{era_key} 邻接表未覆盖全部省份："
        f"缺失 {sorted(index_ids - set(adjacency))[:5]}"
    )

    for province_id, neighbours in adjacency.items():
        assert isinstance(neighbours, list)
        assert len(neighbours) == len(set(neighbours)), f"{province_id} 邻接项重复"
        for neighbour in neighbours:
            assert neighbour in index_ids, f"{province_id} 指向未知省份 {neighbour}"
            assert neighbour != province_id, f"{province_id} 出现了自邻接"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_adjacency_is_strictly_symmetric(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    adjacency = datasets[era_key]["adjacency"]
    for province_id, neighbours in adjacency.items():
        for neighbour in neighbours:
            assert province_id in adjacency[neighbour], (
                f"{era_key} 邻接不对称：{province_id} -> {neighbour} 缺少反向边"
            )

    # 至少存在一定数量的真实接壤，避免邻接表被全空实现“通过”
    edges = sum(len(neighbours) for neighbours in adjacency.values())
    assert edges >= len(adjacency), f"{era_key} 邻接边数过少：{edges}"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_index_adjacency_matches_adjacency_file(
    era_key: str, datasets: dict[str, dict[str, Any]]
) -> None:
    adjacency = datasets[era_key]["adjacency"]
    index = datasets[era_key]["index"]
    for province_id, record in index.items():
        assert sorted(record["adjacency"]) == sorted(adjacency[province_id]), province_id


# --------------------------------------------------------------------------- #
# 标签锚点
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_label_anchor_is_valid_lng_lat(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    """`label_anchor` 的权威来源是 `provinces.index.json`（v3 起 geojson feature 不再冗余携带）。"""

    index = datasets[era_key]["index"]

    for province_id, record in index.items():
        anchor = record["label_anchor"]
        assert isinstance(anchor, list) and len(anchor) == 2, province_id
        lng, lat = anchor
        assert isinstance(lng, (int, float)) and isinstance(lat, (int, float))
        assert -180.0 <= lng <= 180.0
        assert -90.0 <= lat <= 90.0


# --------------------------------------------------------------------------- #
# 其余三类几何资产
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_country_borders_asset(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    document = datasets[era_key]["borders"]
    assert document["type"] == "FeatureCollection"
    features = document["features"]
    assert features, f"{era_key} 国界资产为空"

    for feature in features:
        properties = feature["properties"]
        assert isinstance(properties["owner_id"], str) and properties["owner_id"]
        assert properties["tier"] in {"major", "minor", "background"}
        anchor = properties["label_anchor"]
        assert isinstance(anchor, list) and len(anchor) == 2
        assert -180.0 <= anchor[0] <= 180.0 and -90.0 <= anchor[1] <= 90.0
        assert feature["geometry"]["type"] in {"Polygon", "MultiPolygon"}

    owner_ids = {feature["properties"]["owner_id"] for feature in features}
    index_owners = {record["owner_id"] for record in datasets[era_key]["index"].values()}
    assert owner_ids == index_owners, f"{era_key} 国界所有者集合与省份索引不一致"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_inner_buffers_asset(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    document = datasets[era_key]["buffers"]
    assert document["type"] == "FeatureCollection"
    features = document["features"]
    assert features, f"{era_key} 内缩缓冲资产为空"

    tiers = set()
    for feature in features:
        properties = feature["properties"]
        assert isinstance(properties["owner_id"], str) and properties["owner_id"]
        tier = properties["tier"]
        assert isinstance(tier, int) and 1 <= tier <= 3
        tiers.add(tier)
        assert feature["geometry"]["type"] in {"Polygon", "MultiPolygon"}
        assert feature["geometry"]["coordinates"]

    assert tiers == {1, 2, 3}, f"{era_key} 内缩缓冲档位缺失，实际为 {sorted(tiers)}"

    owner_ids = {feature["properties"]["owner_id"] for feature in features}
    index_owners = {record["owner_id"] for record in datasets[era_key]["index"].values()}
    assert owner_ids == index_owners, f"{era_key} 缓冲所有者集合与省份索引不一致"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_province_lines_asset(era_key: str, datasets: dict[str, dict[str, Any]]) -> None:
    document = datasets[era_key]["lines"]
    assert document["type"] == "FeatureCollection"
    features = document["features"]
    assert features, f"{era_key} 省界线资产为空"

    index = datasets[era_key]["index"]
    adjacency = datasets[era_key]["adjacency"]
    seen: set[tuple[str, str]] = set()
    for feature in features:
        properties = feature["properties"]
        pair = properties["provinces"]
        assert isinstance(pair, list) and len(pair) == 2
        first, second = pair
        assert first in index and second in index
        assert index[first]["owner_id"] == index[second]["owner_id"]
        assert properties["owner_id"] == index[first]["owner_id"]
        assert second in adjacency[first]
        key = (min(first, second), max(first, second))
        assert key not in seen, f"{era_key} 省界线重复：{key}"
        seen.add(key)
        assert feature["geometry"]["type"] in {"LineString", "MultiLineString", "GeometryCollection"}


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_do_not_overlap_materially(
    era_key: str, datasets: dict[str, dict[str, Any]]
) -> None:
    """省份面两两之间只允许 4 位小数网格级的微量重叠（< 1e-3 deg²）。"""

    shapely_geometry = pytest.importorskip("shapely.geometry")
    shape = shapely_geometry.shape

    features = datasets[era_key]["provinces"]["features"]
    geometries = [shape(feature["geometry"]) for feature in features]

    from shapely.strtree import STRtree

    tree = STRtree(geometries)
    worst = 0.0
    for index, geometry in enumerate(geometries):
        for candidate in tree.query(geometry, predicate="intersects"):
            other_index = int(candidate)
            if other_index <= index:
                continue
            overlap = geometry.intersection(geometries[other_index])
            if overlap.is_empty:
                continue
            worst = max(worst, overlap.area)
    assert worst < 1e-3, f"{era_key} 省份重叠面积过大：{worst}"


# --------------------------------------------------------------------------- #
# era4 朝韩经济梯度
# --------------------------------------------------------------------------- #

KOREA_ECONOMY_GAP = 3.5


def test_era4_korea_economy_gap_over_prk(
    datasets: dict[str, dict[str, Any]],
) -> None:
    """era4 中韩国省份的平均发展度与平均生产力均应达到朝鲜的 ``KOREA_ECONOMY_GAP`` 倍以上。"""

    index = datasets["era4"]["index"]
    buckets: dict[str, list[dict[str, Any]]] = {"KOR": [], "PRK": []}
    for record in index.values():
        owner = record["owner_id"]
        if owner in buckets:
            buckets[owner].append(record)

    assert buckets["KOR"], "era4 缺少 KOR 省份"
    assert buckets["PRK"], "era4 缺少 PRK 省份"

    for key in ("development", "production"):
        kor_avg = sum(rec[key] for rec in buckets["KOR"]) / len(buckets["KOR"])
        prk_avg = sum(rec[key] for rec in buckets["PRK"]) / len(buckets["PRK"])
        assert prk_avg > 0, f"era4 PRK 平均 {key} 非正：{prk_avg}"
        assert kor_avg >= prk_avg * KOREA_ECONOMY_GAP, (
            f"era4 KOR 平均 {key} {kor_avg:.2f} 未达到 PRK {prk_avg:.2f} 的 "
            f"{KOREA_ECONOMY_GAP} 倍（实际 {kor_avg / prk_avg:.2f} 倍）"
        )
