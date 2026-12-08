"""生成 ``data_pipeline/geo/seats/era1_seats.json`` / ``era2_seats.json``。

输入：
* ``data/raw/seat_core.py`` —— 手工历史治所（真实地名 + 真实坐标 + 文献锚点数值）；
* ``data/raw/seat_pool.py`` —— 按地理大区组织的地名池（给无主地/次要区域命名）。

流程（每个时代一遍）：
1. 调 ``build_provinces_era1.build_territories(spec)`` 拿到「政体 -> territory」；
2. 核心治所校验：点必须落在自己政体的 territory 内，否则 snap 到最近的本政体
   陆地并按 1e-4 度取整（落不进则报错列出）；
3. 按 ``面积 / CHUNK`` 估算每个政体应得的省份数，扣掉已有核心治所得到缺额；
4. 缺额用「政体内地名池条目 + 经纬网格候选点」做**最远点采样**补齐
   （地名池未覆盖的地方用「大区+方位+地貌」地理名生成，绝不出现 BG/其他地区）。

用法::

    .venv\\Scripts\\python.exe data\\raw\\gen_seats.py            # 两个时代都写
    .venv\\Scripts\\python.exe data\\raw\\gen_seats.py --era era1
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from shapely import contains_xy
from shapely.geometry import Point
from shapely.ops import nearest_points
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.raw.seat_core import CORE1, CORE2  # noqa: E402
from data.raw.seat_pool import POOL, TERRAIN_CODE  # noqa: E402
from data_pipeline.geo.build_provinces_era1 import ERA1_SPEC, build_territories  # noqa: E402
from data_pipeline.geo.build_provinces_era2 import ERA2_SPEC  # noqa: E402
from data_pipeline.geo.province_lib import area_deg2  # noqa: E402

#: 每个政体「一个省」的目标面积（度²）。总面积 / CHUNK ≈ 省份数。
CHUNK: dict[str, float] = {"era1": 55.0, "era2": 85.0}
#: 网格候选点步长（度）。只在缺额无法用地名池填满时启用。
GRID_STEP = 1.0

REGION_EN: dict[str, str] = {
    "西伯利亚": "Siberia",
    "北极": "Arctic",
    "斯堪的纳维亚": "Scandinavia",
    "东欧": "Eastern Europe",
    "高卢": "Gaul",
    "不列颠": "Britain",
    "伊比利亚": "Iberia",
    "日耳曼": "Germania",
    "巴尔干": "Balkans",
    "安纳托利亚": "Anatolia",
    "高加索与伊朗": "Caucasus and Iran",
    "中亚与蒙古": "Central Asia",
    "中国": "China",
    "日本与朝鲜": "Japan and Korea",
    "印度": "India",
    "印度支那与南洋": "Indochina and Nusantara",
    "阿拉伯": "Arabia",
    "撒哈拉": "Sahara",
    "西非": "West Africa",
    "非洲": "Africa",
    "北美洲": "North America",
    "中美洲与加勒比": "Mesoamerica and Caribbean",
    "南美洲": "South America",
    "大洋洲": "Oceania",
    "大西洋与岛屿": "Atlantic Isles",
}

DIRS: list[tuple[str, str]] = [
    ("北部", "North"),
    ("南部", "South"),
    ("东部", "East"),
    ("西部", "West"),
    ("中部", "Central"),
    ("东北部", "North-East"),
    ("西北部", "North-West"),
    ("东南部", "South-East"),
    ("西南部", "South-West"),
]

FORMS: list[tuple[str, str]] = [
    ("平原", "Plain"),
    ("丘陵", "Hills"),
    ("山地", "Mountains"),
    ("河谷", "Valley"),
    ("海岸", "Coast"),
    ("盆地", "Basin"),
    ("高地", "Highland"),
    ("荒原", "Wasteland"),
    ("绿洲", "Oasis"),
    ("林原", "Woodland"),
    ("群岛", "Isles"),
    ("峡湾", "Fjords"),
]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #


def _territory_index(territories: dict[str, Any]) -> tuple[list[str], STRtree]:
    owners = list(territories)
    return owners, STRtree([territories[code] for code in owners])


def _owner_at(owners: Sequence[str], tree: STRtree, territories: dict[str, Any], x: float, y: float) -> str | None:
    point = Point(x, y)
    for hit in tree.query(point):
        code = owners[int(hit)]
        if territories[code].covers(point):
            return code
    return None


def _region_centroids() -> dict[str, tuple[float, float]]:
    centroids: dict[str, tuple[float, float]] = {}
    for region, entries in POOL.items():
        if not entries:
            continue
        xs = [row[2] for row in entries]
        ys = [row[3] for row in entries]
        centroids[region] = (sum(xs) / len(xs), sum(ys) / len(ys))
    return centroids


def _nearest_region(lng: float, lat: float, centroids: dict[str, tuple[float, float]]) -> str:
    return min(centroids, key=lambda key: (centroids[key][0] - lng) ** 2 + (centroids[key][1] - lat) ** 2)


def _spread(points: np.ndarray, existing: np.ndarray, count: int, named: np.ndarray) -> list[int]:
    """最远点采样：在 points 里挑 count 个彼此最分散的点（地名优先加权）。"""

    if len(points) == 0 or count <= 0:
        return []
    if len(existing):
        dist = np.sqrt(((points[:, None, :] - existing[None, :, :]) ** 2).sum(-1)).min(axis=1)
    else:
        dist = np.full(len(points), np.inf)
    weight = np.where(named, 1.25, 1.0)
    picks: list[int] = []
    alive = np.ones(len(points), dtype=bool)
    for _ in range(min(count, len(points))):
        score = np.where(alive, dist * weight, -1.0)
        index = int(np.argmax(score))
        if score[index] < 0:
            break
        picks.append(index)
        alive[index] = False
        weight[index] = 1.0
        dist = np.minimum(dist, np.sqrt(((points - points[index]) ** 2).sum(axis=1)))
    return picks


def _grid(lng0: float, lng1: float, lat0: float, lat1: float) -> np.ndarray:
    xs = np.arange(lng0 + GRID_STEP / 2, lng1, GRID_STEP)
    ys = np.arange(lat0 + GRID_STEP / 2, lat1, GRID_STEP)
    if xs.size == 0 or ys.size == 0:
        return np.empty((0, 2))
    mesh_x, mesh_y = np.meshgrid(xs, ys)
    return np.column_stack([mesh_x.ravel(), mesh_y.ravel()])


def _describe(region: str, index: int, used: set[str]) -> tuple[str, str]:
    """「大区+方位+地貌」地理名（地名池不足时的确定性命名，唯一）。"""

    combo = len(DIRS) * len(FORMS)
    for step in range(combo):
        spot = (index + step) % combo
        zh_dir, en_dir = DIRS[spot % len(DIRS)]
        zh_form, en_form = FORMS[(spot // len(DIRS)) % len(FORMS)]
        name_zh = f"{region}{zh_dir}{zh_form}"
        if name_zh in used:
            continue
        name_en = f"{REGION_EN.get(region, region)} {en_dir} {en_form}"
        return name_zh, name_en
    return f"{region}边缘{index}", f"{REGION_EN.get(region, region)} Margin {index}"


# --------------------------------------------------------------------------- #
# 生成
# --------------------------------------------------------------------------- #


#: 缓冲距离（度）：把「贴在边界上」的坐标推进到多边形内部，避免 Voronoi 丢点。
INSET_DEG = 0.08
#: 同一政体内两个治所的最小间距（度）；小于它会让其中一个的 Voronoi 元胞为空。
MIN_SEAT_GAP = 0.035


def _interior_point(geom: Any, point: Point) -> tuple[float, float]:
    """返回一个**严格落在 ``geom`` 内部**的坐标（尽量靠近 ``point``）。

    ``split_polygon_by_seats`` 只认落在多边形内部的治所，而 ``nearest_points``
    给出的是边界上的点；再四舍五入到 1e-4 就会掉到外面，导致该省「未落地」。
    """

    inner = geom.buffer(-INSET_DEG)
    if inner.is_empty:
        inner = geom.buffer(-INSET_DEG / 5.0)
    if inner.is_empty:
        candidate = geom.representative_point()
    else:
        candidate = nearest_points(point, inner)[1]
    if geom.covers(candidate):
        return round(candidate.x, 4), round(candidate.y, 4)
    candidate = geom.representative_point()
    return round(candidate.x, 4), round(candidate.y, 4)


def _place(geom: Any, placed: dict[str, list[tuple[float, float]]], owner: str, point: tuple[float, float]) -> tuple[float, float]:
    """在 ``geom`` 内部给治所找一个不与同政体其它治所重合的坐标。"""

    for step in (0.0, MIN_SEAT_GAP, MIN_SEAT_GAP * 2):
        for angle in (0, 45, 90, 135, 180, 225, 270, 315):
            dx = step * round(math.cos(math.radians(angle)), 6)
            dy = step * round(math.sin(math.radians(angle)), 6)
            candidate = (round(point[0] + dx, 4), round(point[1] + dy, 4))
            probe = Point(candidate)
            if not geom.contains(probe):
                continue
            if any(abs(candidate[0] - x) < MIN_SEAT_GAP and abs(candidate[1] - y) < MIN_SEAT_GAP for x, y in placed[owner]):
                continue
            placed[owner].append(candidate)
            return candidate
    placed[owner].append(point)
    return point



def generate(spec: Any, core: Sequence[dict], *, verbose: bool = True) -> tuple[list[dict], dict[str, Any]]:
    territories, _named, _leftover = build_territories(spec, verbose=False)
    owners, tree = _territory_index(territories)
    centroids = _region_centroids()

    rows: list[dict] = []
    used_names: set[str] = set()
    used_codes: set[str] = set()
    snapped: list[tuple[str, str, float]] = []
    placed: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)

    # ---- 1) 核心治所：校验所有权 + snap -------------------------------- #
    for seat in core:
        code = seat["code"].upper()
        owner = seat["owner"].upper()
        geom = territories.get(owner)
        if geom is None:
            raise SystemExit(f"[{spec.key}] 治所 {code} 的政体 {owner} 在底图上没有领地")
        point = Point(float(seat["lng"]), float(seat["lat"]))
        row = dict(seat)
        row["code"] = code
        row["owner"] = owner
        if not geom.covers(point):
            snapped.append((code, owner, round(point.distance(geom), 3)))
        good = _interior_point(geom, point)
        row["lng"], row["lat"] = _place(geom, placed, owner, good)
        if code in used_codes:
            raise SystemExit(f"[{spec.key}] 治所代码重复：{code}")
        used_codes.add(code)
        used_names.add(row["name_zh"])
        rows.append(row)

    have = collections.Counter(row["owner"] for row in rows)
    regions_by_owner: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in rows:
        regions_by_owner[row["owner"]][row["region"]] += 1

    # ---- 2) 地名池条目归属 -------------------------------------------- #
    pool_by_owner: dict[str, list[tuple[str, str, str, float, float, str]]] = collections.defaultdict(list)
    outside = 0
    for region, entries in POOL.items():
        for name_zh, name_en, lng, lat, tcode in entries:
            owner = _owner_at(owners, tree, territories, lng, lat)
            if owner is None:
                outside += 1
                continue
            pool_by_owner[owner].append((name_zh, name_en, region, float(lng), float(lat), tcode))

    # ---- 3) 缺额补齐 -------------------------------------------------- #
    chunk = float(os.environ.get("SEAT_CHUNK", CHUNK[spec.key]))
    plan: dict[str, int] = {}
    for owner, geom in territories.items():
        area = area_deg2(geom)
        target = max(1, int(round(area / chunk)))
        plan[owner] = max(have.get(owner, 0), target)

    auto_named = 0
    auto_grid = 0
    code_seq: collections.Counter = collections.Counter()
    for owner, geom in territories.items():
        need = plan[owner] - have.get(owner, 0)
        if need <= 0:
            continue
        existing = np.array([[row["lng"], row["lat"]] for row in rows if row["owner"] == owner], dtype=float)
        if existing.size == 0:
            existing = np.empty((0, 2), dtype=float)

        candidates: list[tuple[float, float, str, str, str, str, bool]] = []
        for name_zh, name_en, region, lng, lat, tcode in pool_by_owner.get(owner, []):
            if name_zh in used_names:
                continue
            candidates.append((lng, lat, name_zh, name_en, region, TERRAIN_CODE.get(tcode, "plains"), True))

        region_counter = regions_by_owner.get(owner) or collections.Counter(
            {_nearest_region(geom.representative_point().x, geom.representative_point().y, centroids): 1}
        )
        owner_region = region_counter.most_common(1)[0][0]

        if len(candidates) < need:
            minx, miny, maxx, maxy = geom.bounds
            grid = _grid(minx, miny, maxx, maxy)
            if len(grid):
                inside = contains_xy(geom, grid[:, 0], grid[:, 1])
                for x, y in grid[inside]:
                    candidates.append(
                        (float(x), float(y), "", "", owner_region, _heuristic_terrain(float(x), float(y)), False)
                    )

        if not candidates:
            # 退化地块（例如尼罗河以东的狭长荒漠）：用代表点兜底，保证每个政体都有省。
            point = geom.representative_point()
            candidates.append((float(point.x), float(point.y), "", "", owner_region, "desert", False))
        points = np.array([[c[0], c[1]] for c in candidates], dtype=float)
        named = np.array([c[6] for c in candidates], dtype=bool)
        picks = _spread(points, existing, need, named)
        index = 0
        for pick in picks:
            lng, lat, name_zh, name_en, region, terrain, is_named = candidates[pick]
            if is_named and name_zh not in used_names:
                auto_named += 1
            else:
                while True:
                    index += 1
                    name_zh, name_en = _describe(owner_region, index, used_names)
                    if name_zh not in used_names:
                        break
                region = owner_region
                terrain = _heuristic_terrain(float(lng), float(lat))
                auto_grid += 1
            used_names.add(name_zh)
            lng, lat = _place(geom, placed, owner, (round(float(lng), 4), round(float(lat), 4)))
            code_seq[owner] += 1
            code = f"{owner}_A{code_seq[owner]:03d}"
            used_codes.add(code)
            rows.append(
                {
                    "code": code,
                    "name_zh": name_zh,
                    "name_en": name_en,
                    "owner": owner,
                    "lng": lng,
                    "lat": lat,
                    "region": region,
                    "terrain": terrain,
                    "fort_level": 0,
                    "historical_note": "",
                }
            )

    stats = {
        "era": spec.key,
        "territories": len(territories),
        "seats": len(rows),
        "owners": len({row["owner"] for row in rows}),
        "named_pool": auto_named,
        "generated_geo": auto_grid,
        "snapped_core": snapped,
        "pool_outside": outside,
        "owners_without_seats": sorted(code for code in territories if have.get(code, 0) == 0),
    }
    if verbose:
        print(f"[{spec.key}] 治所 {len(rows)} 条；政体 {len(territories)} 个；地名池命名 {auto_named}；"
              f"生成地理名 {auto_grid}；核心治所 snap {len(snapped)}")
        for item in sorted(snapped, key=lambda row: -row[2]):
            print(f"    snap {item[0]} ({item[1]}) 距 {item[2]}°")
        if stats["owners_without_seats"]:
            print(f"    无核心治所政体（自动生成）：{stats['owners_without_seats']}")
    return rows, stats


def _heuristic_terrain(lng: float, lat: float) -> str:
    """网格候选点的地形（纬度/干旱带启发式，与 province_lib 的规则一致）。"""

    if -20.0 <= lng <= 62.0 and 12.0 <= lat <= 33.0:
        return "desert"
    if lat >= 55.0 or lat <= -25.0:
        return "forest"
    return "plains"


def write(path: Path, era_id: str, rows: Sequence[dict]) -> int:
    payload = {
        "era_id": era_id,
        "generator": "data/raw/gen_seats.py",
        "source": "data/raw/seat_core.py + data/raw/seat_pool.py",
        "seats": list(rows),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 era1/era2 治所表")
    parser.add_argument("--era", choices=("era1", "era2", "all"), default="all")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--chunk",
        type=float,
        default=None,
        help="覆盖「每省目标面积(度²)」；只用于标定省份总数，改完请把结果写回 CHUNK 常量",
    )
    args = parser.parse_args(argv)

    if args.chunk is not None:
        os.environ["SEAT_CHUNK"] = str(args.chunk)
    specs = {"era1": (ERA1_SPEC, CORE1), "era2": (ERA2_SPEC, CORE2)}
    keys = ["era1", "era2"] if args.era == "all" else [args.era]
    for key in keys:
        spec, core = specs[key]
        rows, stats = generate(spec, core, verbose=not args.quiet)
        path = Path(ROOT) / "data_pipeline" / "geo" / "seats" / f"{key}_seats.json"
        size = write(path, spec.era_id, rows)
        print(f"[{key}] -> {path.relative_to(ROOT)} ({size} B, {len(rows)} 省)")
        print(json.dumps({k: v for k, v in stats.items() if k != "snapped_core"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
