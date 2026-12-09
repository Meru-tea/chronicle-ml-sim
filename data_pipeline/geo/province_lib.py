"""省份重做共享库（era1–era4 共用）。

设计要点（见 docs/REDESIGN_CONTRACT_v3.md §2）：
- 真实历史治所表（seats）驱动省份划分与命名；禁止「XX省 N」「其他地区」类占位符。
- 几何来源二选一：
  * ``real_admin``  —— 真实一级行政区多边形（era3/era4，来自 Natural Earth admin-1），
    面积过小的相邻单元合并到目标面积带。
  * ``voronoi``     —— 在既有真实国界多边形内，用治所做种子做 Voronoi，
    并用河流/山脊线做硬边界切割（era1/era2）。
- 数值：``lore`` 锚点优先，缺失时按 面积 × 地形系数 插值；地形来自离线栅格或手工表。

本模块**不依赖** backend/，只依赖 shapely / numpy / Pillow（全部已在 .venv 中）。
所有函数纯函数化：输入几何与表，输出几何与记录，便于并行代理各自跑一个时代。
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.ops import unary_union
from shapely.strtree import STRtree

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

TERRAIN_VALUES: tuple[str, ...] = (
    "plains",
    "hills",
    "mountains",
    "forest",
    "desert",
    "coast",
    "swamp",
)

#: 面积带：每时代目标中位数（度²）与允许偏离倍数。
DEFAULT_AREA_TARGET = 2.0
DEFAULT_AREA_BAND = (0.4, 1.6)  # 中位数 × [0.4, 1.6]

#: 简化容差阶梯（度）。超出体积上限时逐级放宽。
TOLERANCE_LADDER: tuple[float, ...] = (0.02, 0.035, 0.05, 0.08, 0.12, 0.18)

#: provinces.geojson 体积上限（字节）。省份数提高到 600–800 后放宽到约 3.4 MB，
#: 仍不得超过契约的 3.5 MB/时代上限。
MAX_PROVINCES_BYTES = 3400 * 1024

COORD_DECIMALS = 4

#: 地形对数值的乘子（用于无锚点省份的插值）。
TERRAIN_FACTOR: dict[str, float] = {
    "plains": 1.15,
    "coast": 1.10,
    "forest": 0.95,
    "hills": 0.90,
    "mountains": 0.72,
    "swamp": 0.65,
    "desert": 0.45,
}


# --------------------------------------------------------------------------- #
# 记录
# --------------------------------------------------------------------------- #


@dataclass
class Seat:
    """一个历史治所 / 区域锚点。"""

    code: str
    name_en: str
    name_zh: str
    lng: float
    lat: float
    owner: str
    region: str = ""
    seat: str = ""
    note: str = ""
    #: 可选显式数值锚点（0–100）。缺失则插值。
    manpower: float | None = None
    production: float | None = None
    development: float | None = None
    terrain: str | None = None
    fort_level: int | None = None
    is_colonial: bool = False
    colonial_owner: str | None = None
    #: 仅 real_admin 模式：该治所对应的真实行政区名（用于匹配 NE admin-1）。
    admin_name: str = ""
    #: 仅 voronoi 模式：额外硬边界线（河流/山脊），WKT 或 [[lng,lat],...]。
    barrier: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def point(self) -> Point:
        return Point(self.lng, self.lat)


@dataclass
class ProvinceRecord:
    """provinces.index.json 的一条记录（未加 province_id / id）。"""

    name: str
    display_name: str
    owner_id: str
    region: str
    seat: str
    historical_note: str = ""
    manpower: float = 0.0
    production: float = 0.0
    development: float = 0.0
    terrain: str = "plains"
    fort_level: int = 0
    unrest: float = 0.0
    core_ids: list[str] = field(default_factory=list)
    is_colonial: bool = False
    colonial_owner: str | None = None
    label_anchor: list[float] = field(default_factory=lambda: [0.0, 0.0])
    adjacency: list[str] = field(default_factory=list)
    peace_treaty_hooks: list[str] = field(default_factory=list)
    building_slots: int = 0
    dev_investment_progress: float = 0.0
    occupation_progress: float = 0.0
    geometry: Any = None
    seat_code: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_index_entry(self, province_id: str, numeric_id: int) -> dict[str, Any]:
        return {
            "province_id": province_id,
            "id": numeric_id,
            "name": self.name,
            "display_name": self.display_name,
            "owner_id": self.owner_id,
            "controller_id": self.owner_id,
            "core_ids": list(dict.fromkeys([self.owner_id, *self.core_ids])),
            "manpower": round(float(self.manpower), 2),
            "production": round(float(self.production), 2),
            "development": round(float(self.development), 2),
            "terrain": self.terrain,
            "fort_level": int(self.fort_level),
            "unrest": round(float(self.unrest), 2),
            "label_anchor": [round(float(v), 5) for v in self.label_anchor],
            "adjacency": sorted(self.adjacency),
            "dev_investment_progress": round(float(self.dev_investment_progress), 2),
            "occupation_progress": round(float(self.occupation_progress), 2),
            "peace_treaty_hooks": list(self.peace_treaty_hooks),
            "building_slots": int(self.building_slots),
            "region": self.region,
            "seat": self.seat,
            "historical_note": self.historical_note,
            "is_colonial": bool(self.is_colonial),
            "colonial_owner": self.colonial_owner,
        }


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, payload: Any, *, indent: int | None = None) -> int:
    """写 JSON 并返回字节数。``indent=None`` 时紧凑输出。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=indent, separators=(",", ":") if indent is None else None)
    target.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def load_seats(path: str | Path) -> list[Seat]:
    """加载治所表。支持 ``{"seats": [...]}`` 或顶层 list。"""

    payload = load_json(path)
    rows = payload.get("seats", []) if isinstance(payload, Mapping) else payload
    seats: list[Seat] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        seats.append(
            Seat(
                code=str(row["code"]).strip().upper(),
                name_en=str(row.get("name_en") or row.get("name") or "").strip(),
                name_zh=str(row.get("name_zh") or row.get("display_name") or "").strip(),
                lng=float(row["lng"]),
                lat=float(row["lat"]),
                owner=str(row["owner"]).strip().upper(),
                region=str(row.get("region") or "").strip(),
                seat=str(row.get("seat") or row.get("name_zh") or row.get("name_en") or "").strip(),
                note=str(row.get("historical_note") or row.get("note") or "").strip(),
                manpower=_opt_float(row.get("manpower")),
                production=_opt_float(row.get("production")),
                development=_opt_float(row.get("development")),
                terrain=_opt_str(row.get("terrain")),
                fort_level=_opt_int(row.get("fort_level")),
                is_colonial=bool(row.get("is_colonial", False)),
                colonial_owner=_opt_str(row.get("colonial_owner")),
                admin_name=str(row.get("admin_name") or "").strip(),
                barrier=row.get("barrier"),
                extra=dict(row.get("extra") or {}),
            )
        )
    return seats


def _opt_float(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)


def _opt_int(value: Any) -> int | None:
    return None if value is None or value == "" else int(value)


def _opt_str(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value).strip()


def geojson_features(path: str | Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    return list(payload.get("features", []))


def feature_geometry(feature: Mapping[str, Any]) -> Any:
    return shape(feature["geometry"])


def feature_code(feature: Mapping[str, Any]) -> str:
    props = feature.get("properties") or {}
    return str(props.get("code") or "").strip().upper()


def feature_display_name(feature: Mapping[str, Any]) -> str:
    props = feature.get("properties") or {}
    return str(props.get("display_name") or props.get("name") or "").strip()


# --------------------------------------------------------------------------- #
# 几何工具
# --------------------------------------------------------------------------- #


def clean(geom: Any, tolerance: float = 0.0) -> Any:
    """make_valid + 去掉空/线/点 + 可选简化。"""

    if geom is None or geom.is_empty:
        return GeometryCollection()
    try:
        geom = geom.buffer(0)
    except Exception:  # pragma: no cover - shapely 偶发拓扑异常
        pass
    if not geom.is_valid:
        try:
            from shapely.validation import make_valid

            geom = make_valid(geom)
        except Exception:  # pragma: no cover
            geom = geom.buffer(0)
    if tolerance > 0:
        geom = geom.simplify(tolerance, preserve_topology=True)
    return _polygonal(geom)


def _polygonal(geom: Any) -> Any:
    if geom is None or geom.is_empty:
        return GeometryCollection()
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        parts = [_polygonal(g) for g in geom.geoms]
        parts = [p for p in parts if not p.is_empty]
        return unary_union(parts) if parts else GeometryCollection()
    return GeometryCollection()


def area_deg2(geom: Any) -> float:
    return float(geom.area) if geom is not None and not geom.is_empty else 0.0


def largest_part(geom: Any) -> Any:
    """返回最大的一块（用于 label anchor 与代表性点）。"""

    geom = _polygonal(geom)
    if geom.is_empty:
        return geom
    if isinstance(geom, Polygon):
        return geom
    parts = list(geom.geoms)
    return max(parts, key=lambda g: g.area) if parts else GeometryCollection()


def polylabel_anchor(geom: Any) -> list[float]:
    """可视中心点（优先 shapely.polylabel，缺失则回退 representative_point）。返回 [lng, lat]。"""

    part = largest_part(geom)
    if part.is_empty:
        return [0.0, 0.0]
    try:
        from shapely.algorithms.polylabel import polylabel

        point = polylabel(part, tolerance=0.01)
    except Exception:  # pragma: no cover
        point = part.representative_point()
    return [round(float(point.x), 5), round(float(point.y), 5)]


def representative_point(geom: Any) -> Point:
    part = largest_part(geom)
    if part.is_empty:
        return Point(0.0, 0.0)
    return part.representative_point()


def round_coords(geom: Any, decimals: int = COORD_DECIMALS) -> Any:
    """对坐标做四舍五入以压缩 geojson 体积。"""

    def _round(coords: Any) -> Any:
        if isinstance(coords[0], (int, float)):
            return [round(float(c), decimals) for c in coords]
        return [_round(c) for c in coords]

    if geom is None or geom.is_empty:
        return geom
    payload = mapping(geom)
    payload["coordinates"] = _round(payload["coordinates"])
    return shape(payload)


def simplify_to_budget(geom: Any, max_bytes: int = MAX_PROVINCES_BYTES) -> Any:
    """按容差阶梯简化，直到序列化体积 <= max_bytes。"""

    for tolerance in TOLERANCE_LADDER:
        candidate = round_coords(clean(geom, tolerance))
        if _geojson_bytes(candidate) <= max_bytes:
            return candidate
    return round_coords(clean(geom, TOLERANCE_LADDER[-1]))


def _geojson_bytes(geom: Any) -> int:
    return len(json.dumps(mapping(geom), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def densify(geom: Any, step: float) -> Any:
    """把边界按固定步长加密（用于平滑切割后的碎片）。"""

    def _seg(ring: Any) -> Any:
        return LineString(ring).segmentize(step)

    if geom is None or geom.is_empty:
        return geom
    if isinstance(geom, Polygon):
        exterior = _seg(geom.exterior.coords)
        interiors = [_seg(r.coords) for r in geom.interiors]
        return Polygon(exterior.coords, [i.coords for i in interiors])
    if isinstance(geom, MultiPolygon):
        return unary_union([densify(p, step) for p in geom.geoms])
    return geom


def bounds_of(geoms: Iterable[Any]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for geom in geoms:
        if geom is None or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        xs.extend([minx, maxx])
        ys.extend([miny, maxy])
    if not xs:
        return (-180.0, -90.0, 180.0, 90.0)
    return (min(xs), min(ys), max(xs), max(ys))


def clip_to(geom: Any, mask: Any) -> Any:
    if geom is None or geom.is_empty or mask is None or mask.is_empty:
        return GeometryCollection()
    try:
        return _polygonal(geom.intersection(mask))
    except Exception:  # pragma: no cover
        return GeometryCollection()


def subtract(geom: Any, cutter: Any) -> Any:
    if geom is None or geom.is_empty:
        return GeometryCollection()
    if cutter is None or cutter.is_empty:
        return geom
    try:
        return _polygonal(geom.difference(cutter))
    except Exception:  # pragma: no cover
        return geom


def voronoi_cells(seats: Sequence[Seat], envelope: Any) -> dict[str, Any]:
    """在 envelope 内为每个治所生成 Voronoi 单元。返回 code -> Polygon。

    **不要依赖 ``voronoi_diagram(ordered=True)``**（shapely 2.2 没有该参数）：
    单元与治所的对应关系一律用「治所点落在哪个单元内」判定，退化时用最近点。
    """

    from shapely.ops import voronoi_diagram

    points = [s.point for s in seats]
    if not points:
        return {}
    collection = GeometryCollection(points)
    try:
        diagram = voronoi_diagram(collection, envelope=envelope, ordered=True)
    except TypeError:  # shapely < 2.1 无 ordered 参数
        diagram = voronoi_diagram(collection, envelope=envelope)
    cells = [clean(g) for g in getattr(diagram, "geoms", []) if not g.is_empty]
    if not cells:
        return {}

    result: dict[str, Any] = {}
    # 1) 治所点落在单元内 → 直接归属（唯一且稳定）。
    for seat in seats:
        for cell in cells:
            if cell.contains(seat.point):
                existing = result.get(seat.code)
                result[seat.code] = clean(unary_union([existing, cell])) if existing else cell
                break
    # 2) 仍未归属的单元 → 归给最近的治所（按单元代表点）。
    for cell in cells:
        if any(cell.equals(assigned) for assigned in result.values()):
            continue
        centre = cell.representative_point()
        nearest = min(seats, key=lambda s: s.point.distance(centre))
        existing = result.get(nearest.code)
        result[nearest.code] = clean(unary_union([existing, cell])) if existing else cell
    return result


def split_polygon_by_seats(
    polygon: Any,
    seats: Sequence[Seat],
    *,
    barriers: Sequence[Any] = (),
    area_target: float = DEFAULT_AREA_TARGET,
    area_band: tuple[float, float] = DEFAULT_AREA_BAND,
) -> dict[str, Any]:
    """在**一个真实国界多边形内**用治所切分省份。返回 code -> 几何。

    硬边界纪律（barriers = 河流 / 山脊线）：
    1. polygon 先被 barriers 切成若干片区，**片区边界永不跨越 barrier**；
    2. 每个片区内独立处理：片区内治所不足或片区面积 ≤ max_area 时，整个片区归给
       片区内 Voronoi 权重最大的治所；
    3. 片区过大时，只用**治所点落在该片区内**的治所做 Voronoi 细分；
    4. 面积再平衡只在**同一片区内部**合并碎片，因此不会跨 barrier 合并。

    没有 barriers 时退化为「整个 polygon 一个片区」的普通 Voronoi 切分。
    """

    polygon = clean(polygon)
    if polygon.is_empty or not seats:
        return {}
    min_area = area_target * area_band[0]
    max_area = area_target * area_band[1]

    regions = [polygon]
    for barrier in barriers:
        line = barrier if isinstance(barrier, LineString) else LineString(barrier)
        if line.is_empty or line.length <= 0:
            continue
        next_regions: list[Any] = []
        for region in regions:
            next_regions.extend(_split_by_line(region, line))
        regions = [r for r in next_regions if not r.is_empty] or [polygon]

    # 片区 -> 治所 -> 几何；再平衡在片区内部做。
    per_region: list[dict[str, Any]] = []
    for region in regions:
        inside = [s for s in seats if region.contains(s.point)]
        if not inside:
            inside = [min(seats, key=lambda s: s.point.distance(representative_point(region)))]
        local_cells = voronoi_cells(inside, region.buffer(0.5))
        local: dict[str, list[Any]] = {s.code: [] for s in inside}
        for seat in inside:
            cell = local_cells.get(seat.code)
            part = clip_to(region, cell) if cell is not None and not cell.is_empty else GeometryCollection()
            if not part.is_empty:
                local[seat.code].append(part)
        # 片区内的残余面积归给片区内最近的治所（面积守恒，且不跨 barrier）。
        claimed = [g for parts in local.values() for g in parts]
        remainder = subtract(region, unary_union(claimed)) if claimed else region
        for part in _explode(remainder):
            centre = representative_point(part)
            nearest = min(inside, key=lambda s: s.point.distance(centre))
            local[nearest.code].append(part)
        merged = {
            code: clean(unary_union(parts))
            for code, parts in local.items()
            if parts and not clean(unary_union(parts)).is_empty
        }
        per_region.append(_rebalance(merged, min_area=min_area, max_area=max_area))

    out: dict[str, Any] = {}
    for region_map in per_region:
        for code, geom in region_map.items():
            if code in out:
                out[code] = clean(unary_union([out[code], geom]))
            else:
                out[code] = geom
    return out


def _split_by_line(region: Any, line: LineString) -> list[Any]:
    """用一条线把多边形切成若干片；线不与区域相交时返回原区域。"""

    try:
        from shapely.ops import split as _split

        pieces = _split(region, line)
    except Exception:  # pragma: no cover - 线不穿过区域时 shapely 抛错
        return [region]
    out = [clean(g) for g in getattr(pieces, "geoms", [])]
    out = [g for g in out if not g.is_empty]
    return out or [region]


def _explode(geom: Any) -> list[Any]:
    geom = _polygonal(geom)
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if not g.is_empty]


def _rebalance(cells: dict[str, Any], *, min_area: float, max_area: float) -> dict[str, Any]:
    """面积带再平衡：过小碎片并入共享边界最长的邻居（保留被并入者的 code 归属）。"""

    work = {code: geom for code, geom in cells.items() if geom is not None and not geom.is_empty}
    guard = 0
    while guard < 400:
        guard += 1
        small = [code for code, geom in work.items() if geom.area < min_area]
        if not small or len(work) <= 1:
            break
        code = min(small, key=lambda c: work[c].area)
        geom = work.pop(code)
        neighbours = [c for c, other in work.items() if other.distance(geom) < 0.02]
        if not neighbours:
            work[code] = geom
            break
        target = max(
            neighbours,
            key=lambda c: (
                work[c].boundary.intersection(geom.boundary).length,
                -work[c].area,
            ),
        )
        work[target] = clean(unary_union([work[target], geom]))
    return work


# --------------------------------------------------------------------------- #
# real_admin（era3 / era4）
# --------------------------------------------------------------------------- #


def match_admin_units(
    seats: Sequence[Seat],
    admin_features: Sequence[Mapping[str, Any]],
    *,
    name_keys: Sequence[str] = ("name", "name_en", "NAME", "admin", "adm1_name"),
    owner_keys: Sequence[str] = ("iso_a2", "iso_a3", "admin", "sovereignt", "ADMIN"),
) -> dict[str, list[dict[str, Any]]]:
    """把治所表匹配到真实行政区要素。返回 seat.code -> [feature, ...]。

    匹配策略（按优先级）：
    1. ``seat.admin_name`` 与行政区名归一化后相等；
    2. 治所点落在行政区多边形内；
    3. 行政区名与 ``seat.name_en`` 归一化后相等。
    """

    feats = list(admin_features)
    geoms = [clean(feature_geometry(f)) for f in feats]
    tree = STRtree(geoms)
    norm_names = [_normalize(_first_prop(f, name_keys)) for f in feats]

    out: dict[str, list[dict[str, Any]]] = {}
    for seat in seats:
        matches: list[dict[str, Any]] = []
        if seat.admin_name:
            wanted = _normalize(seat.admin_name)
            matches = [f for f, n in zip(feats, norm_names) if n == wanted]
        if not matches:
            hits = tree.query(seat.point)
            matches = [feats[int(i)] for i in hits if geoms[int(i)].contains(seat.point)]
        if not matches:
            wanted = _normalize(seat.name_en)
            matches = [f for f, n in zip(feats, norm_names) if n and n == wanted]
        out[seat.code] = matches
    return out


# --------------------------------------------------------------------------- #
# real_admin（era3 / era4）
# --------------------------------------------------------------------------- #


def match_admin_units(
    seats: Sequence[Seat],
    admin_features: Sequence[Mapping[str, Any]],
    *,
    name_keys: Sequence[str] = ("name", "name_en", "NAME", "admin", "adm1_name"),
    owner_keys: Sequence[str] = ("iso_a2", "iso_a3", "admin", "sovereignt", "ADMIN"),
) -> dict[str, list[dict[str, Any]]]:
    """把治所表匹配到真实行政区要素。返回 seat.code -> [feature, ...]。

    匹配策略（按优先级）：
    1. ``seat.admin_name`` 与行政区名归一化后相等；
    2. 治所点落在行政区多边形内；
    3. 行政区名与 ``seat.name_en`` 归一化后相等。
    """

    feats = list(admin_features)
    geoms = [clean(feature_geometry(f)) for f in feats]
    tree = STRtree(geoms)
    norm_names = [_normalize(_first_prop(f, name_keys)) for f in feats]

    out: dict[str, list[dict[str, Any]]] = {}
    for seat in seats:
        matches: list[dict[str, Any]] = []
        if seat.admin_name:
            wanted = _normalize(seat.admin_name)
            matches = [f for f, n in zip(feats, norm_names) if n == wanted]
        if not matches:
            hits = tree.query(seat.point)
            matches = [feats[int(i)] for i in hits if geoms[int(i)].contains(seat.point)]
        if not matches:
            wanted = _normalize(seat.name_en)
            matches = [f for f, n in zip(feats, norm_names) if n and n == wanted]
        out[seat.code] = matches
    return out


def merge_admin_units(
    units: Sequence[Mapping[str, Any]],
    *,
    area_target: float = DEFAULT_AREA_TARGET,
    area_band: tuple[float, float] = DEFAULT_AREA_BAND,
) -> Any:
    """把一组真实行政区合并成一个省份几何（保持 union 后的真实轮廓）。"""

    geoms = [clean(feature_geometry(u)) for u in units]
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms:
        return GeometryCollection()
    merged = clean(unary_union(geoms))
    min_area = area_target * area_band[0]
    if merged.area < min_area:
        return merged  # 由调用方决定是否并入邻居
    return merged


def _first_prop(feature: Mapping[str, Any], keys: Sequence[str]) -> str:
    props = feature.get("properties") or {}
    for key in keys:
        value = props.get(key)
        if value:
            return str(value)
    return ""


def _normalize(text: str) -> str:
    if not text:
        return ""
    folded = unicodedata.normalize("NFKD", str(text))
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return "".join(ch for ch in folded.lower() if ch.isalnum())


# --------------------------------------------------------------------------- #
# 数值与地形
# --------------------------------------------------------------------------- #


def assign_terrain(
    geom: Any,
    *,
    raster: Any = None,
    fallback: str = "plains",
    overrides: Mapping[str, str] | None = None,
    seat: Seat | None = None,
) -> str:
    """主导地形。优先级：治所显式 > 手工覆写 > 离线栅格 > 纬度/海岸启发式。"""

    if seat is not None and seat.terrain in TERRAIN_VALUES:
        return seat.terrain
    if overrides and seat is not None:
        for key in (seat.code, seat.name_en, seat.name_zh, seat.region):
            if key and key in overrides:
                return str(overrides[key])
    if raster is not None:
        value = _sample_raster(raster, geom)
        if value in TERRAIN_VALUES:
            return value
    return _heuristic_terrain(geom, fallback)


def _heuristic_terrain(geom: Any, fallback: str) -> str:
    part = largest_part(geom)
    if part.is_empty:
        return fallback
    minx, miny, maxx, maxy = part.bounds
    area = part.area
    if area < 0.12:
        return "coast"
    if -20.0 <= minx and maxx <= 62.0 and 12.0 <= miny and maxy <= 33.0:
        return "desert"
    if miny >= 55.0 or maxy <= -25.0:
        return "forest"
    return fallback


def _sample_raster(raster: Any, geom: Any) -> str | None:
    """raster: ``{"array": np.ndarray[H,W] of int, "bounds": (minx,miny,maxx,maxy), "classes": {int: str}}``。"""

    try:
        array = raster["array"]
        classes = raster["classes"]
        minx, miny, maxx, maxy = raster["bounds"]
    except Exception:
        return None
    point = representative_point(geom)
    height, width = array.shape[:2]
    col = int((point.x - minx) / max(maxx - minx, 1e-9) * (width - 1))
    row = int((maxy - point.y) / max(maxy - miny, 1e-9) * (height - 1))
    if not (0 <= row < height and 0 <= col < width):
        return None
    return classes.get(int(array[row, col]))


def assign_values(
    geom: Any,
    seat: Seat | None,
    *,
    country_baseline: Mapping[str, float] | None = None,
    area_median: float = DEFAULT_AREA_TARGET,
    terrain: str = "plains",
) -> tuple[float, float, float]:
    """返回 (manpower, production, development)，0–100。

    锚点优先（治所显式值 → 国家基线），否则 面积 × 地形系数 插值。
    """

    factor = TERRAIN_FACTOR.get(terrain, 1.0)
    area = area_deg2(geom)
    area_factor = min(1.6, max(0.4, area / max(area_median, 1e-6))) ** 0.35
    base = float((country_baseline or {}).get("development", 50.0))
    dev = base * factor * area_factor
    if seat is not None and seat.development is not None:
        dev = seat.development
    prod = dev * (0.85 if terrain != "coast" else 1.0)
    if seat is not None and seat.production is not None:
        prod = seat.production
    mp = dev * (1.05 if terrain in {"plains", "forest"} else 0.8)
    if seat is not None and seat.manpower is not None:
        mp = seat.manpower
    return (_clamp100(dev), _clamp100(prod), _clamp100(mp))


def _clamp100(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


# --------------------------------------------------------------------------- #
# 邻接
# --------------------------------------------------------------------------- #


def build_adjacency(geoms: Mapping[str, Any], *, min_shared: float = 0.002) -> dict[str, list[str]]:
    """共享边界长度 >= min_shared 视为相邻。返回对称、无自环的邻接表。"""

    codes = list(geoms)
    shapes = [geoms[c] for c in codes]
    tree = STRtree(shapes)
    adjacency: dict[str, set[str]] = {code: set() for code in codes}
    for i, code in enumerate(codes):
        geom = shapes[i]
        if geom.is_empty:
            continue
        for j in tree.query(geom):
            j = int(j)
            if j == i:
                continue
            other = shapes[j]
            if other.is_empty:
                continue
            try:
                shared = geom.boundary.intersection(other.boundary).length
            except Exception:  # pragma: no cover
                shared = 0.0
            if shared >= min_shared:
                adjacency[code].add(codes[j])
    for code in codes:
        for other in adjacency[code]:
            adjacency[other].add(code)
    return {code: sorted(values) for code, values in adjacency.items()}


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #


def build_province_records(
    cells: Mapping[str, Any],
    seats: Sequence[Seat],
    *,
    adjacency: Mapping[str, list[str]] | None = None,
    country_baselines: Mapping[str, Mapping[str, float]] | None = None,
    terrain_overrides: Mapping[str, str] | None = None,
    raster: Any = None,
    area_median: float = DEFAULT_AREA_TARGET,
) -> list[ProvinceRecord]:
    """把几何 + 治所表合成 ProvinceRecord 列表（未编号）。"""

    by_code = {s.code: s for s in seats}
    records: list[ProvinceRecord] = []
    for code, geom in cells.items():
        seat = by_code.get(code)
        if seat is None:
            continue
        terrain = assign_terrain(geom, raster=raster, overrides=terrain_overrides, seat=seat)
        manpower, production, development = assign_values(
            geom,
            seat,
            country_baseline=(country_baselines or {}).get(seat.owner),
            area_median=area_median,
            terrain=terrain,
        )
        records.append(
            ProvinceRecord(
                name=seat.name_en or code,
                display_name=seat.name_zh or seat.name_en or code,
                owner_id=seat.owner,
                region=seat.region or seat.name_zh or seat.name_en,
                seat=seat.seat or seat.name_zh or seat.name_en,
                historical_note=seat.note,
                manpower=manpower,
                production=production,
                development=development,
                terrain=terrain,
                fort_level=seat.fort_level if seat.fort_level is not None else _fort_default(geom, seat),
                core_ids=[seat.owner],
                is_colonial=seat.is_colonial,
                colonial_owner=seat.colonial_owner or (seat.owner if seat.is_colonial else None),
                label_anchor=polylabel_anchor(geom),
                adjacency=list((adjacency or {}).get(code, [])),
                geometry=geom,
                seat_code=code,
                extra=dict(seat.extra),
            )
        )
    return records


def _fort_default(geom: Any, seat: Seat) -> int:
    if seat.extra.get("fort_level") is not None:
        return int(seat.extra["fort_level"])
    return 1 if (seat.extra.get("is_capital") or seat.extra.get("is_fort")) else 0


def number_provinces(records: Sequence[ProvinceRecord], era_prefix: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """编号并产出 (index_json, geojson_features)。编号顺序按 owner → region → name 稳定排序。

    ``record.adjacency`` 以治所 code 为键；本函数负责改写成 ``province_id``，
    并保证邻接对称、无自环、全部指向存在的 province_id。
    """

    ordered = sorted(records, key=lambda r: (r.owner_id, r.region, r.display_name, r.name))
    code_to_pid = {record.seat_code: f"PV_{era_prefix.upper()}_{i:04d}" for i, record in enumerate(ordered, start=1)}

    index: dict[str, Any] = {}
    features: list[dict[str, Any]] = []
    for i, record in enumerate(ordered, start=1):
        province_id = code_to_pid[record.seat_code]
        index[province_id] = record.to_index_entry(province_id, i)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "province_id": province_id,
                    "id": i,
                    "name": record.name,
                    "display_name": record.display_name,
                    "owner_id": record.owner_id,
                    "region": record.region,
                    "seat": record.seat,
                    "terrain": record.terrain,
                    "is_colonial": record.is_colonial,
                    "colonial_owner": record.colonial_owner,
                },
                "geometry": mapping(round_coords(record.geometry)),
            }
        )

    # 邻接改写 + 对称化
    remapped: dict[str, set[str]] = {pid: set() for pid in index}
    for record in ordered:
        pid = code_to_pid[record.seat_code]
        for neighbour_code in record.adjacency:
            other = code_to_pid.get(neighbour_code)
            if other and other != pid:
                remapped[pid].add(other)
    for pid, others in remapped.items():
        for other in others:
            remapped[other].add(pid)
    for pid, entry in index.items():
        entry["adjacency"] = sorted(remapped[pid])

    return index, features


def write_province_geojson(path: str | Path, features: Sequence[Mapping[str, Any]], *, max_bytes: int = MAX_PROVINCES_BYTES) -> int:
    """写 provinces.geojson；若超体积上限则整体降容差重写。"""

    payload = {"type": "FeatureCollection", "features": list(features)}
    size = dump_json(path, payload)
    if size <= max_bytes:
        return size
    for tolerance in TOLERANCE_LADDER:
        shrunk = []
        for feature in features:
            geom = clean(shape(feature["geometry"]), tolerance)
            shrunk.append({**feature, "geometry": mapping(round_coords(geom))})
        payload = {"type": "FeatureCollection", "features": shrunk}
        size = dump_json(path, payload)
        if size <= max_bytes:
            return size
    return size


__all__ = [
    "COORD_DECIMALS",
    "DEFAULT_AREA_BAND",
    "DEFAULT_AREA_TARGET",
    "MAX_PROVINCES_BYTES",
    "TERRAIN_FACTOR",
    "TERRAIN_VALUES",
    "TOLERANCE_LADDER",
    "ProvinceRecord",
    "Seat",
    "area_deg2",
    "assign_terrain",
    "assign_values",
    "bounds_of",
    "build_adjacency",
    "build_province_records",
    "clean",
    "clip_to",
    "densify",
    "dump_json",
    "feature_code",
    "feature_display_name",
    "feature_geometry",
    "geojson_features",
    "largest_part",
    "load_json",
    "load_seats",
    "match_admin_units",
    "merge_admin_units",
    "number_provinces",
    "polylabel_anchor",
    "representative_point",
    "round_coords",
    "simplify_to_budget",
    "split_polygon_by_seats",
    "subtract",
    "voronoi_cells",
    "write_province_geojson",
]
