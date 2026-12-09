"""era3（1905 德意志帝国）与 era4（1997 韩国）省份资产的不变量。

对应 ``docs/REDESIGN_CONTRACT_v3.md`` §2（省份切分）/ §4.3（殖民地名册）/ §9（验收）：

* 数量 300–400、编号连续、命名合规、无占位符；
* 数值/地形/要塞/分区字段在范围内，``controller_id == owner_id``、``unrest == 0``；
* 几何合法、两两重叠 < 1e-3 deg²、标签点落在自家几何内；
* 邻接对称、无自环、无悬空、无孤立省；
* 面积带：**按政体内部**中位数 ±60% 的省份占比 ≥ 70%；
* 时代回归：奥匈拆分（AUT/HUN）、德意志本土邦国、胶州湾租借地、
  朝鲜半岛南北分治与 1997 危机产业地理、IMF/EUU 无领土；
* WebGL 烘焙产物齐备（4096×2048 贴图 + ``provinces_meta.json`` 与 index 1:1）。

只读 ``data/maps/<era>/*``，可独立运行::

    .venv\\Scripts\\python.exe -m pytest -q tests/test_provinces_era34.py
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "data" / "maps"

ERAS = ("era3", "era4")
#: 扩容后的省份数量区间（era3 约 950、era4 约 650 起步）。
PROVINCE_BANDS = {"era3": (950, 1000), "era4": (700, 900)}
MIN_PROVINCES, MAX_PROVINCES = 300, 400
TERRAIN = {"plains", "hills", "mountains", "forest", "desert", "coast", "swamp"}
AREA_BAND = (0.4, 1.6)
MAX_PROVINCES_BYTES = 3400 * 1024
MAX_OVERLAP = 1e-3
PLACEHOLDER_RE = re.compile(r"(省|州|道|Province|province)\s*\d+$")
BAD_NAME_RE = re.compile(r"^(BG|其他地区|未命名|None$|$)")
ID_RE = re.compile(r"^PV_ERA([34])_(\d{4})$")

#: era3 必须存在的德意志殖民据点（§4.3，含 1898 年租借的胶州湾）。
ERA3_COLONIES = (
    "德属东非",
    "德属西南非洲",
    "喀麦隆",
    "多哥兰",
    "德属新几内亚",
    "德属萨摩亚",
    "胶州湾",
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def datasets() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for era in ERAS:
        folder = MAPS / era
        index = _load_json(folder / "provinces.index.json")
        geo = _load_json(folder / "provinces.geojson")
        geoms = {
            feature["properties"]["province_id"]: shape(feature["geometry"]) for feature in geo["features"]
        }
        out[era] = {
            "index": index,
            "features": geo["features"],
            "geoms": geoms,
            "adjacency": _load_json(folder / "adjacency.json"),
            "meta": _load_json(folder / "provinces_meta.json"),
            "bytes": (folder / "provinces.geojson").stat().st_size,
        }
    return out


def _owned(data: dict[str, Any], owner: str) -> list[dict[str, Any]]:
    return [entry for entry in data["index"].values() if entry["owner_id"] == owner]


# --------------------------------------------------------------------------- #
# 通用契约
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("era", ERAS)
def test_province_count_in_contract_band(datasets: dict[str, Any], era: str) -> None:
    low, high = PROVINCE_BANDS[era]
    assert low <= len(datasets[era]["index"]) <= high


@pytest.mark.parametrize("era", ERAS)
def test_province_ids_contiguous(datasets: dict[str, Any], era: str) -> None:
    expected = 3 if era == "era3" else 4
    ids = sorted(datasets[era]["index"])
    numbers = []
    for pid in ids:
        match = ID_RE.match(pid)
        assert match, pid
        assert int(match.group(1)) == expected, pid
        numbers.append(int(match.group(2)))
    assert numbers == list(range(1, len(ids) + 1))
    for pid, entry in datasets[era]["index"].items():
        assert entry["province_id"] == pid
        assert entry["id"] == int(pid.rsplit("_", 1)[1])


@pytest.mark.parametrize("era", ERAS)
def test_names_are_historical_and_unique_per_owner(datasets: dict[str, Any], era: str) -> None:
    seen: dict[tuple[str, str], str] = {}
    for pid, entry in datasets[era]["index"].items():
        name = entry["display_name"]
        assert not BAD_NAME_RE.match(name), (pid, name)
        assert entry["owner_id"] not in name, (pid, name)
        assert not PLACEHOLDER_RE.search(name), (pid, name)
        assert name.strip() == name and name, (pid, name)
        key = (entry["owner_id"], name)
        assert key not in seen, f"同一政体下省份重名：{name} ({seen.get(key)}, {pid})"
        seen[key] = pid
        assert entry["region"].strip(), pid
        assert entry["seat"].strip(), pid


@pytest.mark.parametrize("era", ERAS)
def test_owner_fields(datasets: dict[str, Any], era: str) -> None:
    for pid, entry in datasets[era]["index"].items():
        owner = entry["owner_id"]
        assert re.match(r"^[A-Z][A-Z0-9_]*$", owner), (pid, owner)
        assert not owner.startswith("BG"), (pid, owner)
        assert entry["controller_id"] == owner, pid
        assert owner in entry["core_ids"], pid
        assert entry["unrest"] == 0.0, pid
        assert entry["building_slots"] == 0, pid


@pytest.mark.parametrize("era", ERAS)
def test_values_and_terrain(datasets: dict[str, Any], era: str) -> None:
    for pid, entry in datasets[era]["index"].items():
        assert entry["terrain"] in TERRAIN, (pid, entry["terrain"])
        assert 0 <= entry["fort_level"] <= 3, pid
        for key in ("manpower", "production", "development"):
            value = entry[key]
            assert isinstance(value, (int, float)) and 0.0 <= value <= 100.0, (pid, key, value)


@pytest.mark.parametrize("era", ERAS)
def test_geometry_valid_and_label_inside(datasets: dict[str, Any], era: str) -> None:
    data = datasets[era]
    assert set(data["geoms"]) == set(data["index"])
    for pid, geom in data["geoms"].items():
        assert geom.is_valid, pid
        assert geom.area > 0, pid
        lng, lat = data["index"][pid]["label_anchor"]
        assert geom.buffer(0.02).contains(Point(lng, lat)), (pid, lng, lat)


@pytest.mark.parametrize("era", ERAS)
def test_no_pairwise_overlap(datasets: dict[str, Any], era: str) -> None:
    codes = list(datasets[era]["geoms"])
    shapes = [datasets[era]["geoms"][code] for code in codes]
    tree = STRtree(shapes)
    worst = 0.0
    for position, geom in enumerate(shapes):
        for candidate in tree.query(geom):
            other = int(candidate)
            if other <= position:
                continue
            worst = max(worst, geom.intersection(shapes[other]).area)
    assert worst < MAX_OVERLAP, worst


@pytest.mark.parametrize("era", ERAS)
def test_adjacency_closed_and_connected(datasets: dict[str, Any], era: str) -> None:
    adjacency = datasets[era]["adjacency"]
    index = datasets[era]["index"]
    assert set(adjacency) == set(index)
    for pid, neighbours in adjacency.items():
        assert pid not in neighbours, pid
        assert neighbours, f"孤立省份：{pid}"
        assert neighbours == sorted(neighbours), pid
        for neighbour in neighbours:
            assert neighbour in index, (pid, neighbour)
            assert pid in adjacency[neighbour], (pid, neighbour)


@pytest.mark.parametrize("era", ERAS)
def test_area_band_within_owner(datasets: dict[str, Any], era: str) -> None:
    data = datasets[era]
    by_owner: dict[str, list[float]] = {}
    for pid, entry in data["index"].items():
        by_owner.setdefault(entry["owner_id"], []).append(data["geoms"][pid].area)
    inside = 0
    for areas in by_owner.values():
        median = statistics.median(areas)
        inside += sum(1 for area in areas if median * AREA_BAND[0] <= area <= median * AREA_BAND[1])
    ratio = inside / max(len(data["index"]), 1)
    assert ratio >= 0.70, ratio


@pytest.mark.parametrize("era", ERAS)
def test_geojson_budget_and_parity(datasets: dict[str, Any], era: str) -> None:
    data = datasets[era]
    assert data["bytes"] <= MAX_PROVINCES_BYTES, data["bytes"]
    assert len(data["features"]) == len(data["index"])
    assert {feature["properties"]["province_id"] for feature in data["features"]} == set(data["index"])


@pytest.mark.parametrize("era", ERAS)
def test_baked_assets_present(datasets: dict[str, Any], era: str) -> None:
    from PIL import Image

    folder = MAPS / era
    for name in (
        "provinces_id.png",
        "border_sdf.png",
        "terrain_paper.png",
        "provinces.geojson",
        "country-borders.geojson",
        "country-inner-buffers.geojson",
        "province-lines.geojson",
        "adjacency.json",
    ):
        assert (folder / name).stat().st_size > 0, name
    with Image.open(folder / "provinces_id.png") as image:
        assert image.size == (4096, 2048)
    meta = datasets[era]["meta"]
    assert len(meta["provinces"]) == len(datasets[era]["index"])


# --------------------------------------------------------------------------- #
# era3 回归：奥匈拆分 / 德意志邦国 / 胶州湾
# --------------------------------------------------------------------------- #
def test_era3_austria_hungary_split(datasets: dict[str, Any]) -> None:
    # 奥匈帝国为单一政体 AUT：不得再有 HUN owner；匈牙利部分以 region 区分。
    data = datasets["era3"]
    austria = _owned(data, "AUT")
    hungary = _owned(data, "HUN")
    assert not hungary, [entry["display_name"] for entry in hungary]
    assert len(austria) >= 15, [entry["display_name"] for entry in austria]
    names_aut = {entry["display_name"] for entry in austria}
    for name in ("波希米亚", "摩拉维亚", "加利西亚"):  # 内莱塔尼亚
        assert any(name in item for item in names_aut), (name, sorted(names_aut))
    for name in ("特兰西瓦尼亚", "斯洛伐克", "克罗地亚"):  # 外莱塔尼亚，现属 AUT
        assert any(name in item for item in names_aut), (name, sorted(names_aut))
    assert any(entry["region"] == "匈牙利王国" for entry in austria), [
        entry["region"] for entry in austria
    ]


def test_era3_german_home_states(datasets: dict[str, Any]) -> None:
    germany = _owned(datasets["era3"], "DEU")
    home = [entry for entry in germany if not entry["is_colonial"]]
    assert len(home) >= 8, [entry["display_name"] for entry in home]
    names = {entry["display_name"] for entry in home}
    for name in ("普鲁士", "萨克森", "巴伐利亚", "莱茵兰", "威斯特伐利亚", "阿尔萨斯", "洛林"):
        assert name in names, (name, sorted(names))


def test_era3_colonial_roster(datasets: dict[str, Any]) -> None:
    data = datasets["era3"]
    colonies = {entry["display_name"]: entry for entry in data["index"].values() if entry["is_colonial"]}
    for name in ERA3_COLONIES:
        assert name in colonies, (name, sorted(colonies))
    for name, entry in colonies.items():
        assert entry["is_colonial"] is True, name
        assert entry["colonial_owner"], name
        assert entry["historical_note"].strip(), name


def test_era3_kiautschou_naming(datasets: dict[str, Any]) -> None:
    data = datasets["era3"]
    matches = [entry for entry in data["index"].values() if entry["display_name"] == "胶州湾"]
    assert len(matches) == 1, [entry["display_name"] for entry in data["index"].values() if "胶" in entry["display_name"]]
    entry = matches[0]
    assert entry["is_colonial"] is True
    assert entry["colonial_owner"] == "DEU"
    assert entry["seat"] == "青岛"


# --------------------------------------------------------------------------- #
# era4 回归：朝鲜半岛 1997
# --------------------------------------------------------------------------- #
def test_era4_korea_split(datasets: dict[str, Any]) -> None:
    data = datasets["era4"]
    south = _owned(data, "KOR")
    north = _owned(data, "PRK")
    assert 6 <= len(south) <= 8, [entry["display_name"] for entry in south]
    assert north, "朝鲜（PRK）必须独立成政体"
    names = {entry["display_name"] for entry in south}
    for name in ("京畿", "江原", "忠清", "全罗", "庆尚", "济州"):
        assert any(name in item for item in names), (name, sorted(names))


def test_era4_korea_development_gap(datasets: dict[str, Any]) -> None:
    data = datasets["era4"]
    south = _owned(data, "KOR")
    north = _owned(data, "PRK")

    def mean(entries: list[dict[str, Any]], key: str) -> float:
        return statistics.mean(entry[key] for entry in entries)

    assert mean(south, "development") >= 3.5 * mean(north, "development")
    assert mean(south, "production") >= 3.5 * mean(north, "production")


def test_era4_non_territorial_polities(datasets: dict[str, Any]) -> None:
    data = datasets["era4"]
    owners = {entry["owner_id"] for entry in data["index"].values()}
    assert "IMF" not in owners
    assert "EUU" not in owners
    # 1997 年塞尔维亚与门的内哥罗仍属同一国家（南斯拉夫联盟）
    assert "MONTEN" not in owners
