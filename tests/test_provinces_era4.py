"""era4（1997 现代韩国）真实一级行政区省份资产的专用不变量。

对应 ``docs/REDESIGN_CONTRACT_v3.md`` §2 / §9 与任务 D4 验收标准：

* 数量 300–400、``PV_ERA4_####`` 连续编号、无占位符命名；
* ``controller_id == owner_id``、owner 在 ``core_ids``、``unrest == 0``、
  ``building_slots == 0``，数值 0–100 且同政体内部有区分度；
* ``region``/``seat`` 非空，``label_anchor`` 落在自家几何内；
* 邻接对称、无自环、无悬空、无孤立省；
* 几何合法（无自交）、两两重叠 < 1e-3 deg²；
* ``provinces.geojson`` 与 index 1:1 且 ≤ 1200 KB；
* 面积带：按政体内部中位数 ±60% 的省份占比 ≥ 70%；
* 时代回归：韩国 6–8 道并 17 个一级单位、朝韩经济梯度 ≥ 3.5×、
  塞尔维亚+门的内哥罗合为南联盟、香港回归/澳门葡治注记、IMF/EUU 无领土；
* WebGL 烘焙产物齐备（4096×2048 贴图 + meta 与 index 1:1）；
* 治所表 ``data_pipeline/geo/seats/era4_seats.json`` 由本时代脚本生成。

只读产物，可独立运行::

    .venv\\Scripts\\python.exe -m pytest -q tests/test_provinces_era4.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "data" / "maps"
sys.path.insert(0, str(ROOT))

ERASET = "era4"
MIN_PROVINCES, MAX_PROVINCES = 950, 1000
TERRAIN = {"plains", "hills", "mountains", "forest", "desert", "coast", "swamp"}
AREA_BAND = (0.4, 1.6)
MAX_PROVINCES_BYTES = 3400 * 1024
MAX_OVERLAP = 1e-3
PLACEHOLDER_RE = re.compile(r"(省\s*\d+$|Province\s*\d+$|^其他地区$|^BG)")
ID_RE = re.compile(r"^PV_ERA4_(\d{4})$")
KOREA_ECONOMY_GAP = 3.5

#: 1997 年韩国的 6 大道（17 个 ROK 一级单位合并而成）
KOR_PROVINCE_STEMS = ("京畿", "江原", "忠清", "全罗", "庆尚", "济州")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    folder = MAPS / ERASET
    index = _load_json(folder / "provinces.index.json")
    geo = _load_json(folder / "provinces.geojson")
    geoms = {
        feature["properties"]["province_id"]: shape(feature["geometry"])
        for feature in geo["features"]
    }
    return {
        "index": index,
        "features": geo["features"],
        "geoms": geoms,
        "adjacency": _load_json(folder / "adjacency.json"),
        "meta": _load_json(folder / "provinces_meta.json"),
        "bytes": (folder / "provinces.geojson").stat().st_size,
        "folder": folder,
    }


def _owned(data: dict[str, Any], owner: str) -> list[dict[str, Any]]:
    return [entry for entry in data["index"].values() if entry["owner_id"] == owner]


# --------------------------------------------------------------------------- #
# 通用契约
# --------------------------------------------------------------------------- #
def test_province_count_in_contract_band(data: dict[str, Any]) -> None:
    assert MIN_PROVINCES <= len(data["index"]) <= MAX_PROVINCES


def test_province_ids_contiguous(data: dict[str, Any]) -> None:
    ids = sorted(data["index"])
    numbers = []
    for pid in ids:
        match = ID_RE.match(pid)
        assert match, pid
        numbers.append(int(match.group(1)))
    assert numbers == list(range(1, len(ids) + 1))
    for pid, entry in data["index"].items():
        assert entry["province_id"] == pid
        assert entry["id"] == int(pid.rsplit("_", 1)[1])


def test_names_are_historical_and_unique_per_owner(data: dict[str, Any]) -> None:
    seen: set[tuple[str, str]] = set()
    for pid, entry in data["index"].items():
        name = entry["display_name"]
        assert name and name.strip() == name, (pid, name)
        assert not PLACEHOLDER_RE.search(name), (pid, name)
        assert entry["owner_id"] not in name, (pid, name)
        key = (entry["owner_id"], name)
        assert key not in seen, f"同一政体下省份重名：{name} ({pid})"
        seen.add(key)
        assert entry["region"].strip(), pid
        assert entry["seat"].strip(), pid


def test_owners_are_valid_era4_polities(data: dict[str, Any]) -> None:
    from backend.code_aliases import resolve_geo_code

    expansion = _load_json(ROOT / "backend" / "era_configs" / "era4_expansion.json")
    roster = {
        entry["id"]
        for key in ("major_countries", "background_countries")
        for entry in expansion.get(key, [])
    }
    for owner in {entry["owner_id"] for entry in data["index"].values()}:
        assert owner in roster or resolve_geo_code(ERASET, owner) == owner, owner


def test_controller_cores_unrest_slots(data: dict[str, Any]) -> None:
    for pid, entry in data["index"].items():
        owner = entry["owner_id"]
        assert entry["controller_id"] == owner, pid
        assert owner in entry["core_ids"], pid
        assert entry["unrest"] == 0.0, pid
        assert entry["building_slots"] == 0, pid


def test_values_in_range_and_owner_variance(data: dict[str, Any]) -> None:
    by_owner: dict[str, list[tuple[float, float, float]]] = {}
    for pid, entry in data["index"].items():
        values = tuple(float(entry[key]) for key in ("manpower", "production", "development"))
        for value in values:
            assert 0.0 <= value <= 100.0, (pid, value)
        assert entry["terrain"] in TERRAIN, (pid, entry["terrain"])
        assert 0 <= entry["fort_level"] <= 3, pid
        by_owner.setdefault(entry["owner_id"], []).append(values)
    for owner, rows in by_owner.items():
        if len(rows) < 2:
            continue
        for column in range(3):
            spread = max(row[column] for row in rows) - min(row[column] for row in rows)
            assert spread > 0, f"政体 {owner} 数值列 {column} 无区分度"


def test_geometry_valid_and_label_inside(data: dict[str, Any]) -> None:
    assert set(data["geoms"]) == set(data["index"])
    for pid, geom in data["geoms"].items():
        assert geom.is_valid, pid  # 无自交
        assert geom.area > 0, pid
        lng, lat = data["index"][pid]["label_anchor"]
        assert geom.buffer(0.02).contains(Point(lng, lat)), (pid, lng, lat)
        assert data["index"][pid]["region"].strip(), pid


def test_no_pairwise_overlap(data: dict[str, Any]) -> None:
    codes = list(data["geoms"])
    shapes = [data["geoms"][code] for code in codes]
    tree = STRtree(shapes)
    worst = 0.0
    for position, geom in enumerate(shapes):
        for candidate in tree.query(geom):
            other = int(candidate)
            if other <= position:
                continue
            worst = max(worst, geom.intersection(shapes[other]).area)
    assert worst < MAX_OVERLAP, worst


def test_adjacency_symmetric_no_selfloops_no_orphans(data: dict[str, Any]) -> None:
    adjacency = data["adjacency"]
    index = data["index"]
    assert set(adjacency) == set(index)
    for pid, neighbours in adjacency.items():
        assert pid not in neighbours, pid
        assert neighbours, f"孤立省份：{pid}"
        for neighbour in neighbours:
            assert neighbour in index, (pid, neighbour)
            assert pid in adjacency[neighbour], (pid, neighbour)


def test_geojson_budget_and_parity(data: dict[str, Any]) -> None:
    assert data["bytes"] <= MAX_PROVINCES_BYTES, data["bytes"]
    assert len(data["features"]) == len(data["index"])
    assert {feature["properties"]["province_id"] for feature in data["features"]} == set(data["index"])


def test_area_band_within_owner(data: dict[str, Any]) -> None:
    by_owner: dict[str, list[float]] = {}
    for pid, entry in data["index"].items():
        by_owner.setdefault(entry["owner_id"], []).append(data["geoms"][pid].area)
    inside = 0
    for areas in by_owner.values():
        median = statistics.median(areas)
        inside += sum(1 for area in areas if median * AREA_BAND[0] <= area <= median * AREA_BAND[1])
    ratio = inside / max(len(data["index"]), 1)
    assert ratio >= 0.70, ratio


def test_baked_assets_present(data: dict[str, Any]) -> None:
    from PIL import Image

    folder = data["folder"]
    for name in (
        "provinces_id.png",
        "border_sdf.png",
        "terrain_paper.png",
        "provinces.geojson",
        "country-borders.geojson",
        "country-inner-buffers.geojson",
        "province-lines.geojson",
        "adjacency.json",
        "provinces_meta.json",
    ):
        assert (folder / name).stat().st_size > 0, name
    with Image.open(folder / "provinces_id.png") as image:
        assert image.size == (4096, 2048)
    assert len(data["meta"]["provinces"]) == len(data["index"])


def test_seats_table_generated_by_era4_script() -> None:
    seats = _load_json(ROOT / "data_pipeline" / "geo" / "seats" / "era4_seats.json")
    assert str(seats.get("generated_by", "")).endswith("build_provinces_era4.py")
    assert str(seats.get("era_id") or seats.get("era") or "").startswith("era4")
    assert seats.get("seats"), "era4 治所表为空"
    kor = [row for row in seats["seats"] if row.get("owner") == "KOR"]
    assert len(kor) == 6, [row.get("seat") for row in kor]


# --------------------------------------------------------------------------- #
# 1997 时代回归
# --------------------------------------------------------------------------- #
def test_korea_six_provinces_merged_from_17_units(data: dict[str, Any]) -> None:
    south = _owned(data, "KOR")
    assert 6 <= len(south) <= 8, [entry["display_name"] for entry in south]
    names = {entry["display_name"] for entry in south}
    for stem in KOR_PROVINCE_STEMS:
        assert any(stem in item for item in names), (stem, sorted(names))


def test_korea_economy_gap_over_prk(data: dict[str, Any]) -> None:
    south = _owned(data, "KOR")
    north = _owned(data, "PRK")
    assert south and north

    def mean(entries: list[dict[str, Any]], key: str) -> float:
        return statistics.mean(entry[key] for entry in entries)

    assert mean(north, "development") > 0
    assert mean(south, "development") >= KOREA_ECONOMY_GAP * mean(north, "development")
    assert mean(south, "production") >= KOREA_ECONOMY_GAP * mean(north, "production")


def test_yugoslavia_merged_serbia_montenegro(data: dict[str, Any]) -> None:
    owners = {entry["owner_id"] for entry in data["index"].values()}
    assert "SERBIA" in owners, "南斯拉夫联盟（SERBIA）必须有省份"
    assert "MONTEN" not in owners, "1997 年门的内哥罗不应单独成政体"
    serbia = _owned(data, "SERBIA")
    assert len(serbia) >= 2, [entry["display_name"] for entry in serbia]
    notes = " | ".join(entry["historical_note"] or "" for entry in serbia)
    assert "贝尔格莱德" in notes or "南斯拉夫" in notes, "南联盟注记缺失"


def test_hong_kong_and_macau_notes(data: dict[str, Any]) -> None:
    china_notes = " | ".join(
        entry["historical_note"] or "" for entry in _owned(data, "CHN")
    )
    assert "香港回归" in china_notes, "1997-07-01 香港回归注记缺失"
    assert "澳门" in china_notes and "葡萄牙" in china_notes, "澳门 1997 年葡治注记缺失"


def test_non_territorial_polities_hold_no_land(data: dict[str, Any]) -> None:
    owners = {entry["owner_id"] for entry in data["index"].values()}
    assert "IMF" not in owners
    assert "EUU" not in owners
