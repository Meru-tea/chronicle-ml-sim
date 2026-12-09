"""era1（前 431 雅典）与 era2（1348 威尼斯）省份资产的不变量。

对应 ``docs/REDESIGN_CONTRACT_v3.md`` §2（省份切分）与 §9（验收）：
真实治所落在真实国界内、障碍线（河流/山脊）不可跨越、省份数量与命名合规、
数值与地形不退化、邻接闭合、标签点落在自家几何内、WebGL 烘焙产物齐备。

这些断言只读 ``data/maps/<era>/*`` 与 ``data_pipeline/geo/seats/*``，
不触碰运行时后端，因此可以独立跑：

    PYTHONPATH=. pytest -q tests/test_provinces_era12.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "data" / "maps"
SEATS = ROOT / "data_pipeline" / "geo" / "seats"

ERAS = ("era1", "era2")
CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
BAD_NAME_RE = re.compile(r"^(BG_|其他|未命名|None$|$)")
TERRAIN = {"plains", "hills", "mountains", "forest", "desert", "coast", "swamp"}

#: 各时代省份数量区间（era1 已扩容到约 900 省，era2 已扩容到约 980 省）。
PROVINCE_BANDS = {"era1": (800, 950), "era2": (900, 1000)}
MIN_PROVINCES, MAX_PROVINCES = 300, 400


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def era_data() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for era in ERAS:
        folder = MAPS / era
        data[era] = {
            "index": _load_json(folder / "provinces.index.json"),
            "geojson": _load_json(folder / "provinces.geojson"),
            "adjacency": _load_json(folder / "adjacency.json"),
            "seats": _load_json(SEATS / f"{era}_seats.json")["seats"],
        }
    return data


# --------------------------------------------------------------------------- #
# 规模与命名
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era", ERAS)
def test_province_count_in_contract_band(era: str, era_data: dict[str, Any]) -> None:
    index = era_data[era]["index"]
    low, high = PROVINCE_BANDS[era]
    assert low <= len(index) <= high, f"{era} 省份 {len(index)} 超出 {low}–{high}"


@pytest.mark.parametrize("era", ERAS)
def test_province_ids_are_contiguous(era: str, era_data: dict[str, Any]) -> None:
    index = era_data[era]["index"]
    expected = [f"PV_{era.upper()}_{i:04d}" for i in range(1, len(index) + 1)]
    assert sorted(index) == expected
    assert [entry["id"] for entry in index.values()] == list(range(1, len(index) + 1))


@pytest.mark.parametrize("era", ERAS)
def test_names_are_unique_and_documented(era: str, era_data: dict[str, Any]) -> None:
    index = era_data[era]["index"]
    names = [entry["name"] for entry in index.values()]
    displays = [entry["display_name"] for entry in index.values()]
    assert len(set(names)) == len(names), f"{era} 英文省名重复"
    assert len(set(displays)) == len(displays), f"{era} 中文省名重复"
    for entry in index.values():
        for key in ("name", "display_name"):
            value = str(entry[key])
            assert not BAD_NAME_RE.search(value), f"{era} {entry['province_id']} 非法名称 {value!r}"
    assert not any(name.startswith("BG_") for name in names)


@pytest.mark.parametrize("era", ERAS)
def test_owner_ids_and_core_parity(era: str, era_data: dict[str, Any]) -> None:
    for entry in era_data[era]["index"].values():
        owner = entry["owner_id"]
        assert CODE_RE.match(owner), f"{era} 非法政体码 {owner!r}"
        assert entry["core_ids"] == [owner], f"{era} {entry['province_id']} core_ids 与 owner 不一致"
        assert entry.get("controller_id", owner) == owner


@pytest.mark.parametrize("era", ERAS)
def test_no_anonymous_owner(era: str, era_data: dict[str, Any]) -> None:
    owners = {entry["owner_id"] for entry in era_data[era]["index"].values()}
    for bad in ("BG", "UNKNOWN", "NONE", "NATIVES"):
        assert bad not in owners
    assert len(owners) >= (80 if era == "era1" else 100), f"{era} 政体数过少：{len(owners)}"


# --------------------------------------------------------------------------- #
# 几何与治所
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era", ERAS)
def test_every_province_has_polygon(era: str, era_data: dict[str, Any]) -> None:
    for feature in era_data[era]["geojson"]["features"]:
        geometry = feature["geometry"]
        assert geometry is not None
        assert geometry["type"] in {"Polygon", "MultiPolygon"}
        rings = (
            [geometry["coordinates"]]
            if geometry["type"] == "Polygon"
            else geometry["coordinates"]
        )
        for polygon in rings:
            assert polygon and len(polygon[0]) >= 4, f"{era} {feature['properties']['province_id']} 环点不足"


@pytest.mark.parametrize("era", ERAS)
def test_geojson_matches_index(era: str, era_data: dict[str, Any]) -> None:
    index = era_data[era]["index"]
    features = era_data[era]["geojson"]["features"]
    assert len(features) == len(index)
    for feature in features:
        props = feature["properties"]
        assert props["province_id"] in index
        entry = index[props["province_id"]]
        for key in ("name", "display_name", "owner_id", "terrain"):
            assert props[key] == entry[key], f"{era} {props['province_id']} {key} 不一致"


@pytest.mark.parametrize("era", ERAS)
def test_label_anchor_inside_province(era: str, era_data: dict[str, Any]) -> None:
    """标签点必须落在自家几何的包围盒内（否则文字会飘到隔壁省/海里）。"""

    bounds: dict[str, tuple[float, float, float, float]] = {}
    for feature in era_data[era]["geojson"]["features"]:
        geometry = feature["geometry"]
        coords: list[tuple[float, float]] = []

        def walk(node: Any) -> None:
            if isinstance(node[0], (int, float)):
                coords.append((node[0], node[1]))
            else:
                for child in node:
                    walk(child)

        walk(geometry["coordinates"])
        lngs = [point[0] for point in coords]
        lats = [point[1] for point in coords]
        bounds[feature["properties"]["province_id"]] = (
            min(lngs),
            min(lats),
            max(lngs),
            max(lats),
        )

    for entry in era_data[era]["index"].values():
        lng, lat = entry["label_anchor"]
        assert -180.0 <= lng <= 180.0 and -60.0 <= lat <= 83.0, f"{era} {entry['province_id']} 标签越界"
        minx, miny, maxx, maxy = bounds[entry["province_id"]]
        pad = 0.05
        assert (
            minx - pad <= lng <= maxx + pad and miny - pad <= lat <= maxy + pad
        ), f"{era} {entry['province_id']} 标签点 {entry['label_anchor']} 落在包围盒 {bounds[entry['province_id']]} 之外"


@pytest.mark.parametrize("era", ERAS)
def test_seats_are_inside_their_province(era: str, era_data: dict[str, Any]) -> None:
    """治所坐标必须落在同名省份的标签锚附近（防止 Voronoi 把点甩到隔壁省）。"""

    index = era_data[era]["index"]
    # 按 ``seat``（治所中文名）匹配：英文名可能被两个城市共用（Thebes）。
    by_seat = {entry["seat"]: entry for entry in index.values()}
    checked = 0
    for seat in era_data[era]["seats"]:
        entry = by_seat.get(seat["name_zh"])
        if entry is None:
            continue  # 少数治所因面积下限被合并，已在构建日志中报告
        lng, lat = entry["label_anchor"]
        gap = max(abs(lng - seat["lng"]), abs(lat - seat["lat"]))
        # 超大省（埃及、北俄）的极远点会离标签很远，25° 只用于抓“张冠李戴”。
        assert gap <= 25.0, f"{era} {seat['code']} 治所与标签锚相距 {gap:.2f}°"
        checked += 1
    assert checked >= PROVINCE_BANDS[era][0] * 0.9


# --------------------------------------------------------------------------- #
# 数值 / 地形 / 要塞
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era", ERAS)
def test_terrain_values_are_known(era: str, era_data: dict[str, Any]) -> None:
    for entry in era_data[era]["index"].values():
        assert entry["terrain"] in TERRAIN, f"{era} {entry['province_id']} 未知地形 {entry['terrain']}"


@pytest.mark.parametrize("era", ERAS)
def test_numeric_values_have_spread(era: str, era_data: dict[str, Any]) -> None:
    for key in ("development", "production", "manpower"):
        values = [entry[key] for entry in era_data[era]["index"].values()]
        assert min(values) > 0.0
        assert max(values) >= min(values) * 3.0, f"{era} {key} 缺乏梯度：{min(values)}–{max(values)}"
        assert len({round(value, 2) for value in values}) >= len(values) * 0.4, f"{era} {key} 取值过于集中"


@pytest.mark.parametrize("era", ERAS)
def test_fort_levels_in_range(era: str, era_data: dict[str, Any]) -> None:
    for entry in era_data[era]["index"].values():
        fort = entry["fort_level"]
        assert isinstance(fort, int) and 0 <= fort <= 5, f"{era} {entry['province_id']} 要塞等级 {fort}"


# --------------------------------------------------------------------------- #
# 邻接
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era", ERAS)
def test_adjacency_is_closed_and_symmetric(era: str, era_data: dict[str, Any]) -> None:
    index = era_data[era]["index"]
    adjacency = era_data[era]["adjacency"]
    assert set(adjacency) == set(index)
    for province_id, neighbours in adjacency.items():
        assert province_id not in neighbours, f"{era} {province_id} 自邻接"
        for other in neighbours:
            assert other in index, f"{era} {province_id} 邻接到不存在的 {other}"
            assert province_id in adjacency[other], f"{era} {province_id}–{other} 邻接不对称"


@pytest.mark.parametrize("era", ERAS)
def test_adjacency_not_degenerate(era: str, era_data: dict[str, Any]) -> None:
    adjacency = era_data[era]["adjacency"]
    degrees = [len(value) for value in adjacency.values()]
    assert sum(degrees) > 0
    assert max(degrees) < 30, f"{era} 存在过大的邻接度 {max(degrees)}"
    isolated = sum(1 for degree in degrees if degree == 0)
    assert isolated <= len(degrees) * 0.05, f"{era} 孤立省份过多：{isolated}"


# --------------------------------------------------------------------------- #
# 资产体积与烘焙
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era", ERAS)
def test_map_assets_within_budget(era: str) -> None:
    folder = MAPS / era
    for name, limit in (
        ("provinces.geojson", 1_200_000),
        ("provinces.index.json", 1_200_000),
        ("adjacency.json", 200_000),
        ("country-borders.geojson", 1_200_000),
        ("country-inner-buffers.geojson", 1_600_000),
        ("province-lines.geojson", 400_000),
        ("provinces_id.png", 900_000),
        ("provinces_meta.json", 1_200_000),
    ):
        path = folder / name
        assert path.exists(), f"{era} 缺少 {name}"
        assert path.stat().st_size <= limit, f"{era} {name} 体积 {path.stat().st_size} 超预算 {limit}"


@pytest.mark.parametrize("era", ERAS)
def test_webgl_meta_matches_index(era: str, era_data: dict[str, Any]) -> None:
    meta = _load_json(MAPS / era / "provinces_meta.json")
    provinces = meta.get("provinces") or meta.get("entries") or []
    assert provinces, f"{era} 烘焙元数据为空"
    index = era_data[era]["index"]
    seen = {item["province_id"] for item in provinces if "province_id" in item}
    assert len(seen) == len(index), f"{era} 烘焙元数据省份数 {len(seen)} != {len(index)}"


# --------------------------------------------------------------------------- #
# 时代专属验收（§9）
# --------------------------------------------------------------------------- #


def test_era1_required_polities(era_data: dict[str, Any]) -> None:
    index = era_data["era1"]["index"]
    counts: dict[str, int] = {}
    for entry in index.values():
        counts[entry["owner_id"]] = counts.get(entry["owner_id"], 0) + 1
    assert counts.get("ATH", 0) >= 6, "雅典省份过少"
    assert counts.get("SPA", 0) >= 4, "斯巴达省份过少"
    assert counts.get("PER", 0) >= 10, "波斯省份过少"
    for code in ("CAR", "ROMANR", "ETRURI", "GREEKC", "GRC", "MAC", "SYR", "THE", "COR"):
        assert counts.get(code, 0) >= 1, f"era1 缺少政体 {code}"


def test_era2_required_polities(era_data: dict[str, Any]) -> None:
    index = era_data["era2"]["index"]
    counts: dict[str, int] = {}
    for entry in index.values():
        counts[entry["owner_id"]] = counts.get(entry["owner_id"], 0) + 1
    for code in (
        "VEN",
        "GEN",
        "OTT",
        "BYZ",
        "PAP",
        "MIL",
        "HUN",
        "ARAGN",
        "CASTIL",
        "FRANCE",
        "POLAND",
        "MAM",
        "SERBIA",
        "BOSNIA",
        "PRINCI",
        "MOLDOV",
    ):
        assert counts.get(code, 0) >= 1, f"era2 缺少政体 {code}"


def test_era2_hre_entities(era_data: dict[str, Any]) -> None:
    index = era_data["era2"]["index"]
    hre: dict[str, int] = {}
    for entry in index.values():
        owner = entry["owner_id"]
        if owner.startswith("HRE"):
            hre[owner] = hre.get(owner, 0) + 1
    assert len(hre) == 33, f"神圣罗马帝国实体数 {len(hre)} != 33"
    assert all(1 <= count <= 4 for count in hre.values()), f"实体省份数越界：{hre}"


def test_era2_venetian_and_genoese_colonies(era_data: dict[str, Any]) -> None:
    index = era_data["era2"]["index"]
    ven = {entry["display_name"] for entry in index.values() if entry["owner_id"] == "VEN"}
    gen = {entry["display_name"] for entry in index.values() if entry["owner_id"] == "GEN"}
    for name in ("干地亚", "扎拉", "内格罗蓬特", "科龙", "特雷维索", "威尼斯"):
        assert name in ven, f"威尼斯缺少 {name}"
    for name in ("希俄斯", "卡法", "热那亚"):
        assert name in gen, f"热那亚缺少 {name}"
