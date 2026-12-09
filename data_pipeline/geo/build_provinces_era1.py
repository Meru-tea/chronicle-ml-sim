"""era1（公元前 431 年，伯罗奔尼撒战争爆发）省份重建。

设计要点（对应 ``docs/REDESIGN_CONTRACT_v3.md`` §2 / §9 Q19–Q21）：

* **真实国界为骨**：直接读 ``data/maps/world_bc400.geojson``，不做任何重绘；
* **治所表为肉**：``data_pipeline/geo/seats/era1_seats.json``（手工治所 + 无主地
  地理大区治所），每省一个治所；
* **切分只用共享库**：``province_lib.split_polygon_by_seats``（Voronoi + 面积再平衡），
  本模块只补充「政体territory 归属」这一层——即先决定每块真实国界地块属于谁，
  再逐政体调用 Voronoi；
* **手工覆盖**：``TERRITORY_BOXES`` 用经纬度矩形对剧情关键政体做开局归属覆盖
  （雅典/斯巴达/叙拉古/迦太基/罗马/波斯等），底图缺口（马其顿、叙拉古、希腊殖民地）
  也由这里补；
* **硬边界**：``BARRIERS`` 里的山脊线（阿尔卑斯、喀尔巴阡、品都斯、托罗斯、扎格罗斯、
  高加索、喜马拉雅）与主要河川在切分时作为不可跨越的界线。

用法::

    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_provinces_era1
    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_provinces_era1 --no-bake

本模块附带 ``run_era_build`` 通用引擎，era2 的 ``build_provinces_era2.py`` 复用它
（只换数据表），以保证两个时代的算法完全一致。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from shapely import set_precision
from shapely.algorithms.polylabel import polylabel
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from backend.code_aliases import resolve_actor_code, resolve_geo_code
from backend.paths import get_resource_path
from data_pipeline.geo.province_lib import (
    MAX_PROVINCES_BYTES,
    TERRAIN_FACTOR,
    TERRAIN_VALUES,
    Seat,
    area_deg2,
    build_adjacency,
    build_province_records,
    clean,
    clip_to,
    dump_json,
    feature_code,
    feature_geometry,
    geojson_features,
    load_json,
    load_seats,
    number_provinces,
    polylabel_anchor,
    split_polygon_by_seats,
    subtract,
    write_province_geojson,
)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

COORD_GRID = 1e-4
BORDER_TOLERANCE = 0.02
MIN_PIECE_AREA = 1e-4

#: WebGL 贴图的投影裁剪窗口（见 ``bake_webgl_maps``）：纬度 −60 以南、82 以北的陆地
#: 在图上不可见，若仍切成省份只会白占省份额度，故先裁掉（南极洲不再并入巴塔哥尼亚）。
PROJECTION_BOX = (-180.0, -60.0, 180.0, 82.0)


# --------------------------------------------------------------------------- #
# 时代规格：数据表
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EraSpec:
    """一个时代的重建规格（全部数据表）。"""

    key: str
    era_id: str
    prefix: str
    world_file: str
    seats_file: str
    #: 底图要素码（geo code）-> 归属政体码。未列出的按 ``resolve_actor_code`` 结果。
    owner_alias: Mapping[str, str]
    #: 面积过小的底层政体：并入邻近大政体（其地名仍保留在省份名里）。
    merge_small: Mapping[str, str]
    #: 开局归属覆盖：(政体码, (minx, miny, maxx, maxy))，**按优先级排序**，先到先得。
    territory_boxes: Sequence[tuple[str, tuple[float, float, float, float]]]
    #: 政体经济基线（development 基准，0–100）。
    owner_dev: Mapping[str, float]
    #: 政体显示名 / tier 覆盖（缺省从剧本配置读）。
    owner_names: Mapping[str, str] = field(default_factory=dict)
    owner_tiers: Mapping[str, str] = field(default_factory=dict)
    #: 非矩形历史疆域：(政体码, 多边形)。在 territory_boxes 之前认领，
    #: 用于替代把塞尔维亚/保加利亚画成方块的国家级矩形。
    territory_polygons: Sequence[tuple[str, Any]] = ()
    #: 硬边界（山脊/河川）：(名字, [(lng, lat), ...])。
    barriers: Sequence[tuple[str, Sequence[Sequence[float]]]] = ()
    #: HRE 实体 GeoJSON（era2 才用），作为**输入**按实体切分。
    hre_entities: str | None = None
    default_dev: float = 18.0


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #


def _resource(rel: str) -> Path:
    return Path(get_resource_path(rel))


def _stable_unit(*parts: str) -> float:
    """稳定伪随机（0–1），用于给没有显式锚点的省份做小幅数值浮动。"""

    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def _parts(geom: BaseGeometry | None) -> list[BaseGeometry]:
    """拆成多边形列表（丢掉线/点/空）。"""

    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty]
    if isinstance(geom, GeometryCollection):
        out: list[BaseGeometry] = []
        for part in geom.geoms:
            out.extend(_parts(part))
        return out
    return []


def _snap(geom: BaseGeometry) -> BaseGeometry:
    """坐标量化到 4 位小数网格，消除切片产生的 1e-16 级缝隙/重叠。"""

    if geom is None or geom.is_empty:
        return GeometryCollection()
    snapped = set_precision(geom, COORD_GRID)
    return clean(snapped)


def _feature(props: Mapping[str, Any], geom: BaseGeometry) -> dict[str, Any]:
    return {"type": "Feature", "properties": dict(props), "geometry": mapping(geom)}


def _collection(features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features)}


def _write(path: Path, payload: Any, *, indent: int | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=indent, separators=None if indent else (",", ":"))
    path.write_text(text + "\n", encoding="utf-8")
    return len((text + "\n").encode("utf-8"))


# --------------------------------------------------------------------------- #
# 剧本配置 / 政体元数据
# --------------------------------------------------------------------------- #


def load_polity_meta(era_key: str, era_id: str) -> dict[str, dict[str, Any]]:
    """读剧本配置里的政体列表（major / hre / background），返回 code -> 元数据。"""

    expansion = load_json(_resource(f"backend/era_configs/{era_key}_expansion.json"))
    meta: dict[str, dict[str, Any]] = {}
    groups = ("major_countries", "hre_entities", "background_countries")
    for group in groups:
        for row in expansion.get(group, []) or []:
            code = str(row.get("id") or "").strip().upper()
            if not code:
                continue
            meta[code] = {
                "code": code,
                "name": str(row.get("name") or code),
                "display_name": str(row.get("display_name") or row.get("name") or code),
                "tier": str(row.get("tier") or "background"),
                "economy": float((row.get("initial_metrics") or {}).get("economy", 50.0)),
                "group": group,
            }
    del era_id
    return meta


def _tier_for(spec: EraSpec, code: str, meta: Mapping[str, dict[str, Any]]) -> str:
    if code in spec.owner_tiers:
        return str(spec.owner_tiers[code])
    record = meta.get(code)
    if record:
        tier = str(record["tier"])
        if tier in {"major", "minor", "background"}:
            return tier
        return "minor" if tier == "regional" else "background"
    return "background"


def _display_name(spec: EraSpec, code: str, meta: Mapping[str, dict[str, Any]]) -> str:
    if code in spec.owner_names:
        return str(spec.owner_names[code])
    record = meta.get(code)
    if record:
        return str(record["display_name"])
    return code


# --------------------------------------------------------------------------- #
# 领土归属：真实国界 -> 政体
# --------------------------------------------------------------------------- #


def load_land(world_file: str) -> tuple[list[tuple[str, BaseGeometry]], list[BaseGeometry]]:
    """读世界底图，返回 (有名要素 [(code, geom)], BG 无名地块 [geom])。

    陆地先裁到 ``PROJECTION_BOX``：南极洲（完全在 lat −60 以南）与 82°N 以北的
    北极岛群在 WebGL 贴图里不可见，留着只会白占省份额度。
    """

    window = box(*PROJECTION_BOX)
    named: list[tuple[str, BaseGeometry]] = []
    unnamed: list[BaseGeometry] = []
    for feature in geojson_features(_resource(world_file)):
        code = feature_code(feature).strip().upper()
        geom = clean(clip_to(clean(feature_geometry(feature)), window))
        if geom.is_empty or geom.area < MIN_PIECE_AREA:
            continue
        if code.startswith("BG"):
            unnamed.append(geom)
        else:
            named.append((code, geom))
    return named, unnamed


def owner_of(spec: EraSpec, geo_code: str) -> str:
    """底图要素码 -> 省份归属政体码（先别名、再小政体合并）。"""

    code = geo_code.strip().upper()
    if code in spec.owner_alias:
        return spec.owner_alias[code]
    actor = resolve_actor_code(spec.era_id, code)
    if actor in spec.merge_small:
        return spec.merge_small[actor]
    return actor


def build_territories(
    spec: EraSpec,
    *,
    verbose: bool = False,
) -> tuple[dict[str, BaseGeometry], list[tuple[str, BaseGeometry]], list[BaseGeometry]]:
    """把真实国界切成「政体 -> territory」，返回 (territories, named, unnamed)。

    规则（契约 §9 Q4「国界沿用现有底图，只对剧情关键政体做开局手工覆盖」）：

    1. ``TERRITORY_BOXES`` 按优先级顺序认领矩形内的陆地（先到先得）；
    2. 其余陆地按底图要素归属，经 ``resolve_actor_code`` + 小政体合并得到政体；
    3. 剩余 ``BG_*`` 无名地块**整块并入最近的真实政体**（禁匿名省）。
    """

    named, unnamed = load_land(spec.world_file)
    land = clean(unary_union([geom for _code, geom in named] + unnamed))
    territories: dict[str, BaseGeometry] = {}
    claimed: BaseGeometry = GeometryCollection()

    for owner, polygon in spec.territory_polygons:
        piece = clean(polygon.intersection(land))
        piece = subtract(piece, claimed)
        if piece.is_empty:
            continue
        territories[owner] = clean(unary_union([territories.get(owner, GeometryCollection()), piece]))
        claimed = clean(unary_union([claimed, piece]))

    for owner, (minx, miny, maxx, maxy) in spec.territory_boxes:
        piece = clip_to(land, box(minx, miny, maxx, maxy))
        piece = subtract(piece, claimed)
        if piece.is_empty:
            continue
        territories[owner] = clean(unary_union([territories.get(owner, GeometryCollection()), piece]))
        claimed = clean(unary_union([claimed, piece]))

    if spec.hre_entities:
        # HRE 实体是**输入地块**（契约 §9 Q13）：先按实体划分，再在各实体内部
        # Voronoi 切分，绝不重绘实体边界。大实体先取，重叠处由大实体优先。
        entities: list[tuple[str, BaseGeometry]] = []
        for feature in geojson_features(_resource(spec.hre_entities)):
            code = feature_code(feature).strip().upper()
            geom = clean(feature_geometry(feature))
            if not geom.is_empty:
                entities.append((code, geom))
        entities.sort(key=lambda item: -item[1].area)
        for code, geom in entities:
            piece = subtract(geom, claimed)
            if piece.is_empty or piece.area < MIN_PIECE_AREA:
                continue
            territories[code] = clean(unary_union([territories.get(code, GeometryCollection()), piece]))
            claimed = clean(unary_union([claimed, piece]))

    for geo_code, geom in named:
        owner = owner_of(spec, geo_code)
        piece = subtract(geom, claimed)
        if piece.is_empty:
            continue
        territories[owner] = clean(unary_union([territories.get(owner, GeometryCollection()), piece]))
        claimed = clean(unary_union([claimed, piece]))

    leftover_all = subtract(land, claimed)
    leftover: list[BaseGeometry] = []
    for part in _parts(leftover_all):
        if part.area < MIN_PIECE_AREA:
            continue
        # 整块并入最近的真实政体（含南极洲：并入最近的巴塔哥尼亚）。
        nearest = min(
            territories,
            key=lambda code: (part.distance(territories[code]), -territories[code].area),
        )
        territories[nearest] = clean(unary_union([territories[nearest], part]))
        leftover.append(part)

    if verbose:
        print(f"[territory] {len(territories)} 个政体，无名地块并入 {len(leftover)} 块")
    return territories, named, leftover


# --------------------------------------------------------------------------- #
# 硬边界
# --------------------------------------------------------------------------- #


def _barrier_lines(spec: EraSpec) -> list[LineString]:
    lines: list[LineString] = []
    for _name, points in spec.barriers:
        line = LineString([(float(x), float(y)) for x, y in points])
        if line.length > 0:
            lines.append(line)
    return lines


def _barriers_for(geom: BaseGeometry, lines: Sequence[LineString], limit: int = 6) -> list[LineString]:
    """挑出真正穿过该 territory 的硬边界线（最多 ``limit`` 条，取穿过长度最长的）。"""

    picked: list[tuple[float, LineString]] = []
    for line in lines:
        if not geom.intersects(line):
            continue
        inside = clip_to(line, geom)
        length = float(inside.length) if not inside.is_empty else 0.0
        if length <= 0.5:  # 只是擦边，不构成边界
            continue
        picked.append((length, line))
    picked.sort(key=lambda item: item[0], reverse=True)
    return [line for _length, line in picked[:limit]]


# --------------------------------------------------------------------------- #
# 切分
# --------------------------------------------------------------------------- #


def _band_for(spec: EraSpec, codes: set[str]) -> tuple[float, float]:
    """面积带。

    ``province_lib`` 的片区规则是「片区面积 ≤ ``area_target × band[1]`` 时不细分，
    整片归给权重最大的治所」，所以 ``band[1]`` 必须 < 2，否则一个只有 2–3 个治所
    的真实小国（突尼斯、瓦拉几亚）永远只剩一个省，首都名会被吃掉。

    ``band[0]`` 决定碎片合并阈值：雅典的德莫只有 0.09 度²，故对有手工数据的政体
    放宽到 0.25，其余政体 0.35。
    """

    documented = codes <= set(spec.owner_dev) and len(codes) == 1
    return (0.25, 1.2) if documented else (0.35, 1.5)


#: 自动生成的地块码形如 ``ATH_A003``（``gen_seats.py`` 的规则）；这类名字是
#: 地理描述，可以被历史地名替换，历史地名之间则不能互相抢。
GENERIC_CODE_RE = re.compile(r"_A\d{3}$")


def _restore_missing(
    cells: dict[str, BaseGeometry], seats: Sequence[Seat]
) -> list[str]:
    """把在障碍线切分中“丢掉”的历史治所重新变成独立省份。

    ``province_lib.split_polygon_by_seats`` 的片区规则是：片区内治所不足、或片区
    面积不超过 ``max_area`` 时，**整个片区归给权重最大的那个治所**。于是同一片区
    里的其它真实城市（Sardis、Gordion、Memphis、Damascus …）就没有自己的省了。

    补救顺序（都不新造几何，只做 Voronoi 对半切或改名）：

    1. 覆盖该点的元胞是**自动生成**的名字 → 直接改名（历史名字换掉地理描述）；
    2. 覆盖该点的元胞是**另一个历史城市** → 两者对半切（``split_polygon_by_seats``），
       两边都保住名字；切不动（面积太小/几何退化）才继续找别的元胞；
    3. 同政体 0.25° 内还有自动生成名的元胞 → 改名过去；
    4. 都不行才放弃，记进返回值。
    """

    cell_owner = {seat.code: seat.owner for seat in seats if seat.code in cells}
    by_code = {seat.code: seat for seat in seats}
    missing: list[str] = []
    assigned: set[str] = set()

    def stealable(code: str) -> bool:
        return bool(GENERIC_CODE_RE.search(code)) and code not in assigned

    def rename(holder: str, seat: Seat) -> None:
        geom = cells.pop(holder)
        cell_owner.pop(holder, None)
        cells[seat.code] = clean(geom)
        cell_owner[seat.code] = seat.owner

    def halve(holder: str, seat: Seat) -> bool:
        holder_seat = by_code.get(holder)
        if holder_seat is None or holder_seat.owner != seat.owner:
            return False
        pair = split_polygon_by_seats(
            cells[holder],
            [holder_seat, seat],
            area_target=area_deg2(cells[holder]) / 2.0,
            area_band=(0.2, 3.0),
        )
        mine = pair.get(seat.code)
        theirs = pair.get(holder)
        if mine is None or theirs is None or mine.is_empty or mine.area < MIN_PIECE_AREA:
            return False
        cells[seat.code] = clean(mine)
        cells[holder] = clean(theirs)
        cell_owner[seat.code] = seat.owner
        return True

    for seat in seats:
        if seat.code in cells:
            continue
        point = Point(seat.lng, seat.lat)
        covering = [cid for cid, geom in cells.items() if geom.covers(point)]
        done = False
        for holder in covering:
            if stealable(holder):
                rename(holder, seat)
                done = True
                break
        if not done:
            for holder in covering:
                if halve(holder, seat):
                    done = True
                    break
        if not done:
            near = sorted(
                (geom.distance(point), cid)
                for cid, geom in cells.items()
                if stealable(cid) and cell_owner.get(cid) == seat.owner
            )
            if near and near[0][0] <= 0.25:
                rename(near[0][1], seat)
                done = True
        if not done:
            missing.append(seat.code)
            continue
        assigned.add(seat.code)
    return sorted(missing)


def split_territories(
    spec: EraSpec,
    territories: Mapping[str, BaseGeometry],
    seats: Sequence[Seat],
    *,
    verbose: bool = False,
) -> tuple[dict[str, BaseGeometry], list[str], list[str]]:
    """逐政体调用 ``split_polygon_by_seats``，返回 (cells, 空 territory, 无地治所)。"""

    by_owner: dict[str, list[Seat]] = {}
    for seat in seats:
        by_owner.setdefault(seat.owner, []).append(seat)
    barrier_lines = _barrier_lines(spec)

    cells: dict[str, BaseGeometry] = {}
    empty_owners: list[str] = []
    for owner, territory in territories.items():
        owner_seats = by_owner.get(owner, [])
        if not owner_seats:
            if territory.area > 0.05:
                empty_owners.append(owner)
            continue
        target = territory.area / max(len(owner_seats), 1)
        local = split_polygon_by_seats(
            territory,
            owner_seats,
            barriers=_barriers_for(territory, barrier_lines),
            area_target=max(target, 1e-4),
            area_band=_band_for(spec, {owner}),
        )
        for code, geom in local.items():
            geom = _snap(geom)
            if geom.is_empty or geom.area < MIN_PIECE_AREA:
                continue
            cells[code] = clean(unary_union([cells.get(code, GeometryCollection()), geom]))

    known = {seat.code for seat in seats}
    missing = _restore_missing(cells, seats)
    homeless = sorted(code for code in cells if code not in known)
    if verbose:
        print(
            f"[split] 省份 {len(cells)}；无治所政体 {len(empty_owners)}；"
            f"未落地产省份 {len(missing)}"
        )
    del homeless
    return cells, empty_owners, missing


# --------------------------------------------------------------------------- #
# 数值 / 地形
# --------------------------------------------------------------------------- #


def country_baselines(
    spec: EraSpec, meta: Mapping[str, dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """政体级 development 基线（剧本 economy 缩放 + 手工表优先）。"""

    baselines: dict[str, dict[str, float]] = {}
    for code, record in meta.items():
        economy = float(record.get("economy", 50.0))
        baselines[code] = {"development": max(6.0, min(95.0, economy * 0.82 + 4.0))}
    for code, dev in spec.owner_dev.items():
        baselines[code] = {"development": float(dev)}
    return baselines


def terrain_overrides_from_seats(seats: Sequence[Seat]) -> dict[str, str]:
    return {seat.code: seat.terrain for seat in seats if seat.terrain in TERRAIN_VALUES}


def _apply_fallback_values(
    spec: EraSpec,
    cells: Mapping[str, BaseGeometry],
    seats: Sequence[Seat],
    baselines: Mapping[str, Mapping[str, float]],
    area_median: float,
) -> dict[str, tuple[float, float, float]]:
    """给每个有地的治所定一组稳定、有方差的数值（不是 index%4 循环）。

    优先级：**文献锚点（治所显式值）** > 政体基线 × 地形系数 × 面积因子 × 稳定抖动。
    ``province_lib.assign_values`` 的返回值顺序与其 docstring 不一致（实际返回
    ``(dev, prod, mp)``，而 ``build_province_records`` 按 ``(mp, prod, dev)`` 解包），
    因此这里统一按正确语义重算一遍并直接写回记录。
    """

    values: dict[str, tuple[float, float, float]] = {}
    for seat in seats:
        geom = cells.get(seat.code)
        if geom is None:
            continue
        terrain = seat.terrain if seat.terrain in TERRAIN_VALUES else "plains"
        base = float(baselines.get(seat.owner, {}).get("development", spec.default_dev))
        area = area_deg2(geom)
        area_factor = min(1.5, max(0.45, area / max(area_median, 1e-6))) ** 0.30
        jitter = 0.82 + 0.36 * _stable_unit(spec.key, seat.code)
        if seat.development is not None:
            dev = float(seat.development)
        else:
            dev = base * TERRAIN_FACTOR.get(terrain, 1.0) * area_factor * jitter
        if seat.production is not None:
            prod = float(seat.production)
        else:
            prod = dev * (0.92 if terrain == "coast" else 0.78)
        if seat.manpower is not None:
            mp = float(seat.manpower)
        else:
            mp = dev * (1.05 if terrain in {"plains", "forest"} else 0.72)
        values[seat.code] = (round(mp, 2), round(prod, 2), round(dev, 2))
    return values


# --------------------------------------------------------------------------- #
# 附属资产：国界 / 内缩缓冲 / 省界线段
# --------------------------------------------------------------------------- #


def _inscribed_radius(geom: BaseGeometry) -> float:
    polygons = _parts(geom)
    if not polygons:
        return 0.0
    largest = max(polygons, key=lambda item: item.area)
    minx, miny, maxx, maxy = largest.bounds
    tolerance = max(min(max(maxx - minx, maxy - miny) / 40.0, 0.5), 0.01)
    try:
        point = polylabel(largest, tolerance=tolerance)
    except Exception:  # pragma: no cover - GEOS 退化
        point = largest.representative_point()
    if not largest.contains(point):
        point = largest.representative_point()
    try:
        return float(point.distance(largest.boundary))
    except Exception:  # pragma: no cover
        return 0.0


def _adaptive_buffer(geom: BaseGeometry, tier: str) -> float:
    radius = _inscribed_radius(geom)
    cap = 2.5 if tier == "major" else 1.2
    span = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])
    return max(min(radius * 0.75, cap, span * 0.25), COORD_GRID * 8.0)


def _buffer_rings(geom: BaseGeometry, base: float) -> list[tuple[int, BaseGeometry]] | None:
    distances = [base * 0.30, base * 0.55, base * 0.78]
    try:
        insets = [clean(geom.buffer(-d, quad_segs=2, join_style=2)) for d in distances]
    except Exception:  # pragma: no cover
        return None
    if any(inset.is_empty for inset in insets):
        return None
    raw = [
        clean(geom.difference(insets[0])),
        clean(insets[0].difference(insets[1])),
        clean(insets[1].difference(insets[2])),
    ]
    rings: list[tuple[int, BaseGeometry]] = []
    for tier, ring in enumerate(raw, start=1):
        if ring.is_empty:
            return None
        simplified = ring.simplify(BORDER_TOLERANCE, preserve_topology=True)
        snapped = _snap(simplified if not simplified.is_empty else ring)
        if snapped.is_empty:
            return None
        rings.append((tier, snapped))
    return rings


def build_country_borders(
    records: Sequence[Mapping[str, Any]],
    spec: EraSpec,
    meta: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for record in records:
        grouped.setdefault(record["properties"]["owner_id"], []).append(record["geometry"])
    features: list[dict[str, Any]] = []
    for owner in sorted(grouped):
        merged = clean(unary_union(grouped[owner]))
        if merged.is_empty:
            continue
        features.append(
            _feature(
                {
                    "owner_id": owner,
                    "display_name": _display_name(spec, owner, meta),
                    "tier": _tier_for(spec, owner, meta),
                    "label_anchor": polylabel_anchor(merged),
                },
                merged.simplify(BORDER_TOLERANCE, preserve_topology=True),
            )
        )
    return features


def build_inner_buffers(
    records: Sequence[Mapping[str, Any]],
    spec: EraSpec,
    meta: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for record in records:
        grouped.setdefault(record["properties"]["owner_id"], []).append(record["geometry"])
    features: list[dict[str, Any]] = []
    for owner in sorted(grouped):
        merged = clean(unary_union(grouped[owner]))
        if merged.is_empty:
            continue
        base = _adaptive_buffer(merged, _tier_for(spec, owner, meta))
        rings = None
        for _attempt in range(5):
            if base <= COORD_GRID * 4:
                break
            rings = _buffer_rings(merged, base)
            if rings is not None:
                break
            base *= 0.6
        if rings is None:
            continue
        for tier, ring in rings:
            features.append(_feature({"owner_id": owner, "tier": tier}, ring))
    return features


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
            try:
                shared = by_id[key[0]]["geometry"].boundary.intersection(
                    by_id[key[1]]["geometry"].boundary
                )
            except Exception:  # pragma: no cover
                continue
            if shared.is_empty:
                continue
            # 两个省在**一个点**上相接时 boundary 交集是 Point，线段资产里不能收。
            segments = [
                g
                for g in getattr(shared, "geoms", [shared])
                if not g.is_empty and g.geom_type in {"LineString", "LinearRing"}
            ]
            if not segments:
                continue
            merged = segments[0] if len(segments) == 1 else MultiLineString(segments)
            snapped = set_precision(merged, COORD_GRID)
            lines = [g for g in getattr(snapped, "geoms", [snapped]) if not g.is_empty]
            if not lines:
                continue
            features.append(
                _feature(
                    {"owner_id": owner, "provinces": [key[0], key[1]]},
                    lines[0] if len(lines) == 1 else MultiLineString(lines),
                )
            )
    return features


# --------------------------------------------------------------------------- #
# 单时代构建
# --------------------------------------------------------------------------- #


def run_era_build(spec: EraSpec, *, bake: bool = True, verbose: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    era_dir = _resource(f"data/maps/{spec.key}")
    era_dir.mkdir(parents=True, exist_ok=True)
    meta = load_polity_meta(spec.key, spec.era_id)
    seats = load_seats(_resource(spec.seats_file))
    if verbose:
        print(f"[{spec.key}] 治所 {len(seats)} 条，政体元数据 {len(meta)} 个")

    territories, _named, _leftover = build_territories(spec, verbose=verbose)
    cells, empty_owners, missing = split_territories(spec, territories, seats, verbose=verbose)

    baselines = country_baselines(spec, meta)
    area_median = sorted(area_deg2(geom) for geom in cells.values())
    median = area_median[len(area_median) // 2] if area_median else 1.0

    adjacency = build_adjacency(cells)
    overrides = terrain_overrides_from_seats(seats)
    records = build_province_records(
        cells,
        seats,
        adjacency=adjacency,
        country_baselines=baselines,
        terrain_overrides=overrides,
        area_median=median,
    )
    fallback = _apply_fallback_values(spec, cells, seats, baselines, median)
    for record in records:
        if record.seat_code in fallback:
            mp, prod, dev = fallback[record.seat_code]
            record.manpower, record.production, record.development = mp, prod, dev

    index, features = number_provinces(records, spec.prefix)
    geojson_path = era_dir / "provinces.geojson"
    geojson_bytes = write_province_geojson(geojson_path, features)
    index_bytes = dump_json(era_dir / "provinces.index.json", index, indent=2)

    adj_path = era_dir / "adjacency.json"
    adjacency_payload = {pid: list(entry["adjacency"]) for pid, entry in index.items()}
    adjacency_bytes = _write(adj_path, adjacency_payload, indent=2)

    # 附属资产：用 (properties, geometry) 的轻量记录形状复用同一套算法。
    shapes_records = [
        {
            "properties": {
                "province_id": pid,
                "owner_id": entry["owner_id"],
                "display_name": entry["display_name"],
            },
            "geometry": shape(feature_geo) if False else None,
        }
        for pid, entry in ()
    ]
    del shapes_records

    province_shapes = {
        f["properties"]["province_id"]: (f["properties"], shape(f["geometry"])) for f in features
    }
    light_records = [
        {"properties": props, "geometry": geom} for props, geom in province_shapes.values()
    ]
    borders = build_country_borders(light_records, spec, meta)
    buffers = build_inner_buffers(light_records, spec, meta)
    lines = build_province_lines(light_records, adjacency_payload)
    borders_bytes = _write(era_dir / "country-borders.geojson", _collection(borders))
    buffers_bytes = _write(era_dir / "country-inner-buffers.geojson", _collection(buffers))
    lines_bytes = _write(era_dir / "province-lines.geojson", _collection(lines))

    hre_bytes = 0
    if spec.hre_entities:
        hre_path = _resource(f"data/maps/{spec.key}/hre_entities.geojson")
        if hre_path.exists():
            entities = geojson_features(hre_path)
            geoms = {feature_code(f): clean(feature_geometry(f)) for f in entities}
            hre_bytes = dump_json(
                era_dir / "hre_adjacency.json", build_adjacency(geoms), indent=2
            )

    stats: dict[str, Any] = {
        "era": spec.key,
        "provinces": len(index),
        "owners": len({entry["owner_id"] for entry in index.values()}),
        "median_area": round(median, 3),
        "geojson_bytes": geojson_bytes,
        "index_bytes": index_bytes,
        "adjacency_bytes": adjacency_bytes,
        "borders_bytes": borders_bytes,
        "buffers_bytes": buffers_bytes,
        "lines_bytes": lines_bytes,
        "hre_adjacency_bytes": hre_bytes,
        "empty_owners": empty_owners,
        "missing_seats": missing,
        "seconds": round(time.perf_counter() - started, 1),
    }

    baked = False
    if bake:
        from data_pipeline.geo.bake_webgl_maps import bake_era

        bake_era(spec.key)
        baked = True
    stats["baked"] = baked

    # 自检摘要
    areas = sorted(area_deg2(geom) for geom in cells.values())
    band = (median * 0.4, median * 1.6)
    within = sum(1 for value in areas if band[0] <= value <= band[1])
    stats["area_median"] = round(median, 3)
    stats["area_min"] = round(areas[0], 4) if areas else 0.0
    stats["area_max"] = round(areas[-1], 2) if areas else 0.0
    stats["within_band_pct"] = round(100.0 * within / max(len(areas), 1), 1)
    if verbose:
        print(
            f"[{spec.key}] 省份 {stats['provinces']} / 政体 {stats['owners']}；"
            f"中位面积 {stats['area_median']:.3f}，面积带内 {stats['within_band_pct']:.1f}%；"
            f"geojson {geojson_bytes / 1024:.0f} KB；耗时 {stats['seconds']:.1f}s"
        )
        if missing:
            print(f"  未落地产省份（{len(missing)}）：{missing[:12]}")
        if empty_owners:
            print(f"  有地无治所政体（{len(empty_owners)}）：{empty_owners[:12]}")
    return stats


# --------------------------------------------------------------------------- #
# era1 数据
# --------------------------------------------------------------------------- #

#: 底图要素码 -> 归属政体码。底图上缺失的剧情政体由 TERRITORY_BOXES 补。
ERA1_OWNER_ALIAS: dict[str, str] = {
    "CARTHA": "CAR",
}
# 说明：前 431 年的底图政体（奥尔梅克、查文、塔斯马尼亚、贝冢人等）都是**真实
# 考古文化/政体**，一律保留为独立政体，不并入邻近大国 —— 地块名与政体名一致，
# 也避免把「塔斯马尼亚」变成某帝国的行省（契约 §2.4 禁止匿名省）。

#: 小政体合并（actor code -> 目标政体）；``ERA1_OWNER_ALIAS`` 已覆盖底图码。
ERA1_MERGE_SMALL: dict[str, str] = {}

#: 开局归属覆盖：按优先级排序，先到先得（矩形 = minx, miny, maxx, maxy）。
ERA1_BOXES: list[tuple[str, tuple[float, float, float, float]]] = [
    # --- 雅典：阿提卡 + 海外殖民地（利姆诺斯/伊姆布罗斯/斯基罗斯/优卑亚/塞斯托斯） ---
    ("ATH", (23.30, 37.55, 24.20, 38.30)),
    ("ATH", (22.80, 38.30, 24.70, 39.15)),
    ("ATH", (24.80, 39.70, 26.10, 40.40)),
    ("ATH", (26.10, 40.00, 27.10, 40.60)),
    # --- 科林斯 / 底比斯 / 斯巴达（伯罗奔尼撒） ---
    ("COR", (22.55, 37.65, 23.10, 38.05)),
    ("THE", (22.75, 38.05, 23.60, 38.50)),
    ("SPA", (21.20, 36.30, 23.30, 38.20)),
    # --- 马其顿（底图无 MAC 要素） ---
    ("MAC", (21.50, 39.90, 24.90, 41.60)),
    # --- 叙拉古 / 迦太基 ---
    ("SYR", (12.90, 36.50, 15.70, 38.40)),
    ("CAR", (8.30, 32.00, 12.00, 37.60)),
    ("CAR", (12.00, 37.30, 13.10, 38.30)),
    ("CAR", (8.00, 38.60, 9.90, 41.30)),
    ("CAR", (8.30, 41.20, 9.90, 43.20)),
    ("CAR", (0.50, 38.50, 3.50, 40.20)),
    # --- 意大利 ---
    ("ROMANR", (12.10, 41.30, 13.00, 42.10)),
    ("ETRURI", (10.80, 42.10, 12.60, 43.30)),
    ("SAMNIT", (13.80, 40.70, 16.20, 42.10)),
    ("SABINI", (12.60, 42.10, 13.60, 42.90)),
    ("BOII", (10.30, 43.90, 12.40, 45.40)),
    # --- 希腊殖民地 ---
    ("GREEKC", (15.20, 37.80, 18.60, 41.30)),
    ("GREEKC", (4.60, 42.80, 6.20, 43.70)),
    ("GREEKC", (20.50, 31.80, 23.50, 33.40)),
    ("GREEKC", (30.50, 46.00, 32.50, 47.20)),
    ("GREEKC", (35.50, 44.80, 37.20, 45.90)),
    # --- 拜占庭：提洛同盟的赫勒斯滂支点（底图将它归色雷斯） ---
    ("ATH", (28.55, 40.70, 29.35, 41.30)),
]

ERA1_BARRIERS: list[tuple[str, list[tuple[float, float]]]] = [
    ("Alps", [(6.0, 44.2), (7.0, 45.2), (9.0, 46.2), (11.0, 46.8), (13.5, 46.6), (16.0, 46.5)]),
    ("Pyrenees", [(-1.8, 43.3), (0.5, 42.8), (1.8, 42.5), (3.2, 42.4)]),
    ("Balkans", [(22.4, 43.4), (24.0, 43.0), (26.0, 42.7), (27.8, 42.6)]),
    ("Pindus", [(20.6, 39.8), (21.0, 39.0), (21.4, 38.2)]),
    ("Carpathians", [(22.5, 49.3), (24.0, 47.8), (25.5, 46.5), (26.0, 45.4)]),
    ("Taurus", [(29.5, 36.8), (32.5, 37.0), (35.5, 37.5), (38.5, 38.2)]),
    ("Zagros", [(45.5, 36.0), (47.5, 34.0), (49.5, 31.5), (52.0, 29.0)]),
    ("Caucasus", [(39.5, 43.2), (42.0, 42.8), (44.5, 42.2), (47.0, 41.4)]),
    ("Elburz", [(48.5, 36.6), (51.5, 36.4), (54.5, 36.7), (57.0, 37.4)]),
    ("Himalaya", [(74.0, 34.5), (78.0, 33.0), (82.0, 30.5), (88.0, 28.2), (94.0, 28.0)]),
    ("HinduKush", [(66.0, 35.0), (69.0, 35.8), (71.5, 36.4)]),
    ("TianShan", [(70.0, 42.2), (75.0, 42.4), (80.0, 42.6), (85.0, 43.2)]),
    ("Urals", [(59.0, 51.5), (59.5, 55.0), (60.0, 59.0), (60.5, 63.0)]),
    ("Nile", [(31.2, 30.0), (31.6, 27.0), (32.4, 24.0), (32.9, 21.0)]),
    ("Euphrates", [(38.0, 37.5), (40.0, 35.5), (42.0, 34.0), (44.0, 32.0), (46.5, 31.0)]),
    ("Tigris", [(42.0, 37.2), (44.0, 35.0), (45.5, 33.0), (47.5, 31.0)]),
    ("Indus", [(73.5, 34.0), (71.5, 31.0), (69.0, 27.5), (67.5, 24.5)]),
    ("Danube", [(9.0, 48.8), (13.0, 48.4), (17.0, 47.8), (20.5, 45.5), (24.5, 44.0), (28.0, 45.2)]),
    ("Rhine", [(8.0, 47.6), (7.6, 49.5), (6.8, 51.0), (6.0, 52.0)]),
    ("Apennines", [(8.0, 44.4), (9.5, 44.0), (11.0, 43.2), (12.5, 42.2), (13.8, 41.2), (15.0, 40.2), (16.0, 39.5)]),
    ("Atlas", [(-8.0, 32.0), (-4.0, 33.0), (0.0, 34.0), (4.0, 35.0), (8.0, 35.0)]),
    ("Altai", [(85.0, 49.0), (88.0, 48.0), (90.0, 47.0), (92.0, 46.0)]),
    ("YellowRiver", [(103.0, 37.0), (107.0, 35.0), (111.0, 35.0), (115.0, 37.0), (118.0, 38.0)]),
    ("Yangtze", [(97.0, 29.0), (102.0, 29.0), (107.0, 30.0), (112.0, 30.5), (117.0, 31.0), (121.0, 31.5)]),
    ("Ganges", [(78.0, 26.5), (82.0, 25.5), (86.0, 25.0), (90.0, 23.0)]),
    ("Meseta", [(-5.0, 40.5), (-2.0, 39.5), (0.5, 38.5)]),
    ("Andes", [(-72.0, 2.0), (-74.5, -6.0), (-70.0, -15.0), (-68.5, -25.0), (-70.5, -35.0)]),
    ("Appalachians", [(-84.0, 34.0), (-80.5, 37.0), (-77.5, 40.0), (-74.0, 43.0)]),
]

ERA1_OWNER_DEV: dict[str, float] = {
    "ATH": 56.0,
    "SPA": 50.0,
    "THE": 46.0,
    "COR": 52.0,
    "SYR": 50.0,
    "MAC": 38.0,
    "CAR": 54.0,
    "PER": 62.0,
    "ROMANR": 44.0,
    "ETRURI": 40.0,
    "GREEKC": 46.0,
    "GRC": 42.0,
    "SAMNIT": 30.0,
    "SABINI": 28.0,
    "BOII": 26.0,
    # --- 无主地 / 部落（development 基准，直接决定 frontier 省的数值） ---
    "PALEOS": 6.0,
    "ARCTIC": 4.0,
    "KHOISA": 8.0,
    "SAHARA": 9.0,
    "FINNOU": 7.0,
    "AUSTRA": 6.0,
    "SUBARC": 6.0,
    "WESTAF": 18.0,
    "XIONGN": 12.0,
    "SAVANN": 9.0,
    "MANIOC": 11.0,
    "EASTER": 15.0,
    "AUSTROAS": 26.0,
    "AMAZON": 9.0,
    "PLAINB": 8.0,
    "PROTOT": 12.0,
    "HALLST": 30.0,
    "DESERT": 9.0,
    "HINDUK": 40.0,
    "PAMPAS": 7.0,
    "SCYTHI": 15.0,
    "ZHOUST": 42.0,
    "MAIZEF": 17.0,
    "SAAMI": 6.0,
    "AUSTRO": 15.0,
    "PROTOA": 9.0,
    "PLATEA": 8.0,
    "PAPUAN": 9.0,
    "ANDEAN": 13.0,
    "DONGHU": 10.0,
    "PROTOTHA": 17.0,
    "ZHANGZ": 14.0,
    "NORTHA": 9.0,
    "GERMAN": 12.0,
    "GOJOSE": 24.0,
    "MAGADH": 44.0,
    "CARIBB": 7.0,
    "CELTS": 15.0,
    "PLAINP": 11.0,
    "PATAGO": 5.0,
    "ETHIOP": 30.0,
    "KUSH": 28.0,
    "ADENAC": 15.0,
    "CHORRE": 15.0,
    "AINU": 8.0,
    "LATEJO": 11.0,
    "CARTHA": 54.0,
}

ERA1_OWNER_NAMES: dict[str, str] = {
    "CAR": "迦太基",
    "MAC": "马其顿王国",
    "SYR": "叙拉古",
    "PER": "波斯帝国",
    "ATH": "雅典",
    "SPA": "斯巴达",
    "COR": "科林斯",
    "THE": "底比斯",
    "GRC": "希腊本土同盟",
    "GREEKC": "希腊殖民城邦",
    "ROMANR": "罗马共和国",
    "ETRURI": "伊特鲁里亚联盟",
}

ERA1_OWNER_TIERS: dict[str, str] = {
    "MAC": "major",
    "SYR": "minor",
    "PER": "major",
    "ATH": "major",
    "SPA": "major",
    "COR": "major",
    "THE": "major",
    "GRC": "background",
    "GREEKC": "background",
    "ROMANR": "minor",
    "ETRURI": "background",
    "CAR": "major",
}

ERA1_SPEC = EraSpec(
    key="era1",
    era_id="era1_ancient",
    prefix="ERA1",
    world_file="data/maps/world_bc400.geojson",
    seats_file="data_pipeline/geo/seats/era1_seats.json",
    owner_alias=ERA1_OWNER_ALIAS,
    merge_small=ERA1_MERGE_SMALL,
    territory_boxes=ERA1_BOXES,
    owner_dev=ERA1_OWNER_DEV,
    owner_names=ERA1_OWNER_NAMES,
    owner_tiers=ERA1_OWNER_TIERS,
    barriers=ERA1_BARRIERS,
    default_dev=18.0,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="重建 era1（前 431 年）省份数据")
    parser.add_argument("--no-bake", action="store_true", help="跳过 WebGL 贴图烘焙")
    parser.add_argument("--quiet", action="store_true", help="少打印")
    args = parser.parse_args(argv)
    stats = run_era_build(ERA1_SPEC, bake=not args.no_bake, verbose=not args.quiet)
    print(json.dumps({k: v for k, v in stats.items() if k not in {"empty_owners"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
