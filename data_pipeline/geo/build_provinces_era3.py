"""era3（1905 德意志帝国时代）省份数据构建 —— 真实一级行政区（Plan B）。

数据来源
--------
* ``data/raw/ne_10m_admin_1_states_provinces.geojson``
  （Natural Earth 10m admin-1；下载方式与日期见 ``data/raw/README.md``）；
* ``data/maps/world_1914.geojson`` —— 底图国界（省份必须落在其内，形态以底图为准）。

流程
----
1. 底图要素 → 「掩膜组」（mask group）。宗主国 / 殖民地用 ``group_owners`` 归并；
   共享同一块底图的多政体（奥匈帝国）用 ``group_owners`` 同时容纳两个 owner。
2. 治所表（``seats/era3_seats.json``）：手工行 + 自动行。自动行按面积预算（二分求解
   尺度 T 使全局省数落在 300–400）挑选真实行政区作治所。
3. 每个 admin-1 单元按与掩膜组重叠面积归组，再按 ``province_lib.match_admin_units``
   （行政区名 → 点落面 → 英文名）归治所；未被显式匹配的单元并入同组最近治所
   （= 同级相邻单元合并）。
4. 省份几何 = 单元并集 ∩ 掩膜组；掩膜组内未被覆盖的碎面按距离补给最近省份，
   保证面积守恒、无空洞。
5. 小于面积带下界（中位数 ×0.4）的省份并入同政体同组、共享边界最长的邻省。
6. 简化 → 先到先得差集（零重叠）→ 缝隙回填 → 写 6 类资产并重烘 4 张 WebGL 贴图。

确定性 / 幂等
-------------
* 无随机数；``seats/era3_seats.json`` 已存在时不重写（``--refresh-seats`` 强制重建）。
* 同一输入重复运行产出逐字节一致的文件。

运行::

    .venv\\Scripts\\python.exe data_pipeline/geo/build_provinces_era3.py
    .venv\\Scripts\\python.exe data_pipeline/geo/build_provinces_era3.py --refresh-seats
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 脚本直跑兜底
    sys.path.insert(0, str(ROOT))

from shapely import set_precision  # noqa: E402
from shapely.geometry import Point, box, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402

from backend.code_aliases import resolve_actor_code  # noqa: E402
from data_pipeline.geo import build_provinces as bp  # noqa: E402
from data_pipeline.geo import province_lib as pl  # noqa: E402

#: 目标省数：600–800 省扩容后 era3 取 800（前端 LUT 支持 1024，上限 1000）。
TARGET_PROVINCES = 800

#: 治所表自签名：只复用本脚本产出的文件（同名路径可能被并发任务覆盖）
SEATS_MARKER = "d2-era3-v4"


def _seats_ok(path: Path, spec: Mapping[str, Any]) -> bool:
    """治所表是否由本脚本为当前 spec 生成（防止复用他人/他版的表）。"""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    target = int(spec.get("target_provinces", TARGET_PROVINCES))
    return payload.get("builder") == SEATS_MARKER and int(payload.get("target", -1)) == target

#: 单掩膜组自动省份数上限，防止个别巨型国家吃掉全部预算
MAX_AUTO_PER_POLITY = 120

#: 面积带下 / 上界（相对中位数）
AREA_BAND = (0.4, 1.6)

MIN_FEATURE_AREA = 0.02  # deg²：底图要素小于此值不单独成组
MIN_CELL_AREA = 1e-4  # deg²：省份面积下限
MIN_UNIT_OVERLAP = 0.02  # admin-1 单元与掩膜重叠不足 2% 视为无主

GEOMETRY_BUDGET_BYTES = 2800 * 1024  # 几何部分预算（属性另占约 250 B/省；总量 <3.5 MB）

#: 读入 admin-1 时的预简化容差（度）；10m 数据原图过密
ADMIN_PRESIMPLIFY = 0.01

#: 殖民地名册（map_code -> owner/display_name/loyalty/...）。``do_not_map``
#: 中的自治领与 1905 年尚未取得的地区（摩洛哥、利比亚、古巴等）不映射。
COLONIES_ERA3_PATH = ROOT / "data_pipeline" / "geo" / "colonies_era3.json"


def _load_colonies_era3() -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(COLONIES_ERA3_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    do_not = set(payload.get("do_not_map") or ())
    out: dict[str, dict[str, Any]] = {}
    for entry in payload.get("colonies") or ():
        code = str(entry.get("map_code") or "").strip().upper()
        if not code or code in do_not:
            continue
        out[code] = dict(entry)
    return out


COLONIES_ERA3: dict[str, dict[str, Any]] = _load_colonies_era3()

#: 掩膜组 -> owner：殖民地代码归宗主；AUT 单独收为 ("AUT",)（奥匈帝国一国，
#: 不再有 HUN 政体，匈牙利部分以 region="匈牙利王国" 区分）。
GROUP_OWNERS_FROM_COLONIES: dict[str, tuple[str, ...]] = {
    code: (str(entry.get("owner") or "").strip().upper(),)
    for code, entry in COLONIES_ERA3.items()
    if str(entry.get("owner") or "").strip()
}

_FRENCHWE_UNITS: dict[str, str] = {
    "Senegal": "塞内加尔",
    "Mauritania": "毛里塔尼亚",
    "Mali": "法属苏丹",
    "Guinea": "几内亚",
    "Ivory Coast": "科特迪瓦",
    "Benin": "达荷美",
    "Burkina Faso": "上沃尔特",
    "Niger": "尼日尔",
}
_FRENCHEQ_UNITS: dict[str, str] = {
    "Gabon": "加蓬",
    "Republic of the Congo": "中刚果",
    "Central African Republic": "乌班吉沙里",
    "Chad": "乍得",
}
_BENGAL_NAMES = {"West Bengal", "Bihar", "Jharkhand", "Odisha"}
_BOMBAY_NAMES = {"Maharashtra", "Gujarat", "Goa", "Dadra and Nagar Haveli and Daman and Diu"}
_MADRAS_NAMES = {"Tamil Nadu", "Andhra Pradesh", "Telangana", "Kerala", "Puducherry"}
_PUNJAB_NAMES = {
    "Punjab", "Haryana", "Himachal Pradesh", "Delhi", "Chandigarh",
    "Jammu and Kashmir", "Ladakh", "K.P.", "F.A.T.A.", "Northern Areas", "Azad Kashmir",
}
_CENTRAL_NAMES = {"Madhya Pradesh", "Chhattisgarh"}
_HUNGARIAN_CROWN_COUNTRIES = {"Hungary", "Slovakia", "Romania", "Croatia", "Ukraine", "Serbia"}


def _historical_region(group_code: str, props: Mapping[str, Any], lat: float) -> str | None:
    """大型殖民地按历史子单元归 region；无对应时返回 None（由调用方兜底）。"""

    country = str(props.get("admin") or "")
    name = str(props.get("name") or "")
    if group_code == "FRENCHWE":
        return _FRENCHWE_UNITS.get(country)
    if group_code == "FRENCHEQ":
        return _FRENCHEQ_UNITS.get(country)
    if group_code == "FRENCHIN":
        if country == "Cambodia":
            return "柬埔寨"
        if country == "Laos":
            return "老挝"
        if country == "Vietnam":
            if lat >= 19.8:
                return "东京"
            if lat >= 11.8:
                return "安南"
            return "交趾支那"
        return None
    if group_code == "BRITISHR":
        if country == "Myanmar":
            return "缅甸"
        if country == "Bangladesh":
            return "孟加拉"
        if country == "Pakistan":
            if name == "Punjab" or name in _PUNJAB_NAMES:
                return "旁遮普"
            if name == "Sind":
                return "孟买"
            return "英属印度"
        if country == "India":
            if name in _BENGAL_NAMES:
                return "孟加拉"
            if name in _BOMBAY_NAMES:
                return "孟买"
            if name in _MADRAS_NAMES:
                return "马德拉斯"
            if name in _PUNJAB_NAMES:
                return "旁遮普"
            if name in _CENTRAL_NAMES:
                return "中央省"
            return "英属印度"
        return None
    if group_code == "NIGERI":
        return "北尼日利亚" if lat >= 9.0 else "南尼日利亚"
    if group_code == "AUT" and country in _HUNGARIAN_CROWN_COUNTRIES:
        return "匈牙利王国"
    return None


def _region_for_unit(group: "MaskGroup", props: Mapping[str, Any], lat: float) -> str:
    historical = _historical_region(group.code, props, lat)
    if historical:
        return historical
    colony = COLONIES_ERA3.get(group.code)
    if colony:
        return str(colony.get("display_name") or group.display_name)
    return group.display_name

#: 简化容差阶梯：在 province_lib 基础上追加更粗的档位以守住体积上限
SIMPLIFY_LADDER = (*pl.TOLERANCE_LADDER, 0.25, 0.35, 0.5)

#: 地形规则表（按顺序命中；末尾兜底 plains）。bbox = (minx, miny, maxx, maxy)
TERRAIN_RULES: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("mountains", (-82.0, 8.0, -70.0, 12.0)),  # 安第斯北段
    ("mountains", (-73.0, -42.0, -65.0, -18.0)),  # 安第斯南段
    ("mountains", (65.0, 25.0, 105.0, 40.0)),  # 喜马拉雅 / 帕米尔 / 天山
    ("mountains", (95.0, 25.0, 110.0, 35.0)),  # 横断山
    ("mountains", (40.0, 35.0, 50.0, 43.0)),  # 高加索
    ("mountains", (125.0, 38.0, 131.0, 43.0)),  # 长白山
    ("mountains", (127.0, 34.0, 130.0, 39.0)),  # 朝鲜半岛东部
    ("mountains", (-10.0, 36.0, 3.0, 44.0)),  # 比利牛斯 / 伊比利亚山地
    ("mountains", (5.5, 43.5, 16.0, 47.8)),  # 阿尔卑斯
    ("mountains", (22.0, 36.0, 30.0, 42.0)),  # 巴尔干 / 品都斯
    ("mountains", (-112.0, 30.0, -104.0, 50.0)),  # 落基山
    ("mountains", (70.0, 33.0, 78.0, 37.0)),  # 喀喇昆仑
    ("forest", (60.0, 52.0, 180.0, 75.0)),  # 西伯利亚针叶林
    ("forest", (-125.0, 45.0, -60.0, 60.0)),  # 加拿大针叶林
    ("forest", (10.0, -10.0, 40.0, 5.0)),  # 刚果盆地
    ("forest", (-70.0, -15.0, -45.0, 5.0)),  # 亚马逊
    ("forest", (95.0, -8.0, 145.0, 12.0)),  # 马来群岛雨林
    ("forest", (20.0, -12.0, 45.0, 0.0)),  # 米翁波林
    ("swamp", (-90.0, 12.0, -82.0, 22.0)),  # 尤卡坦-佩滕湿地
    ("swamp", (30.0, 4.0, 36.0, 12.0)),  # 苏德沼泽
    ("desert", (-20.0, 12.0, 40.0, 32.0)),  # 撒哈拉
    ("desert", (35.0, 12.0, 60.0, 32.0)),  # 阿拉伯 / 努比亚沙漠
    ("desert", (55.0, 30.0, 90.0, 48.0)),  # 中亚沙漠
    ("desert", (-72.0, -30.0, -62.0, -20.0)),  # 阿塔卡马
    ("desert", (110.0, -32.0, 145.0, -18.0)),  # 澳大利亚荒漠
    ("desert", (-118.0, 24.0, -100.0, 38.0)),  # 北美西南
    ("hills", (28.0, 47.0, 44.0, 56.0)),  # 东欧丘陵
    ("hills", (105.0, 20.0, 125.0, 40.0)),  # 华北丘陵
    ("hills", (-10.0, 4.0, 10.0, 15.0)),  # 西非高地
    ("plains", (-180.0, -90.0, 180.0, 90.0)),  # 兜底
)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #


def _parts(geom: Any) -> list[Any]:
    return [part for part in bp._iter_polygons(geom) if part.area >= 1e-7]


def _polys(geom: Any) -> Any:
    return bp._polygonal(geom)


def _norm(text: str) -> str:
    return pl._normalize(text)


def _resource(path: str | Path) -> Path:
    return Path(path) if Path(path).is_absolute() else (ROOT / path)


def read_features(path: str | Path) -> list[dict[str, Any]]:
    return pl.geojson_features(_resource(path))


def _log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------- #
# 掩膜组
# --------------------------------------------------------------------------- #


class MaskGroup:
    """一块底图多边形 + 它能容纳的 owner 代码。"""

    __slots__ = ("code", "owners", "geom", "props")

    def __init__(self, code: str, owners: Sequence[str], geom: Any, props: Mapping[str, Any]) -> None:
        self.code = code
        self.owners = tuple(owners)
        self.geom = geom
        self.props = dict(props)

    @property
    def area(self) -> float:
        return pl.area_deg2(self.geom)

    @property
    def display_name(self) -> str:
        return str(self.props.get("display_name") or self.props.get("name") or self.code)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"MaskGroup({self.code}, {self.owners}, {self.area:.2f}deg²)"


def load_admin_units(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """读取 Natural Earth admin-1，剔除退化要素。"""

    features: list[dict[str, Any]] = []
    for feature in read_features(spec["admin_source"]):
        # 10m 数据海岸线极细，先做 0.01° 预简化：顶点数降一个数量级，轮廓不变
        geom = pl.clean(pl.feature_geometry(feature), ADMIN_PRESIMPLIFY)
        if geom.is_empty or geom.area < 1e-5:
            continue
        features.append({"properties": dict(feature.get("properties") or {}), "geometry": geom})
    return features


def _admin_keys(feature: Mapping[str, Any]) -> set[str]:
    props = feature.get("properties") or {}
    keys: set[str] = set()
    for key in ("name", "name_en", "name_zh"):
        value = props.get(key)
        if value:
            keys.add(_norm(str(value)))
    return keys


def build_groups(spec: Mapping[str, Any], admin: Sequence[Mapping[str, Any]]) -> list[MaskGroup]:
    """底图要素 → 掩膜组；再叠加 ``derived_masks`` / ``manual_polygons``（从宿主扣除）。"""

    groups: list[MaskGroup] = []
    group_owners: Mapping[str, Sequence[str]] = spec.get("group_owners", {})
    excluded = set(spec.get("exclude_codes", ()))
    excluded_prefixes = tuple(spec.get("exclude_prefixes", ("BG",)))
    for feature in read_features(spec["base_map"]):
        code = pl.feature_code(feature)
        if not code or code in excluded or code.startswith(excluded_prefixes):
            continue
        geom = pl.clean(pl.feature_geometry(feature))
        if geom.area < MIN_FEATURE_AREA:
            continue
        owners = group_owners.get(code)
        if owners is None:
            owners = (resolve_actor_code(spec["era_id"], code),)
        groups.append(MaskGroup(code, owners, geom, feature.get("properties") or {}))

    extra: list[MaskGroup] = []
    for item in spec.get("derived_masks", ()):
        names = {_norm(str(name)) for name in item["admin_names"]}
        country = _norm(str(item.get("admin_country") or ""))
        parts = [
            unit["geometry"]
            for unit in admin
            if _admin_keys(unit) & names
            and (not country or _norm(str((unit["properties"] or {}).get("admin", ""))) == country)
        ]
        if not parts:
            raise ValueError(f"derived_masks {item['code']}: 未找到 admin-1 单元 {item['admin_names']}")
        geom = _polys(unary_union(parts))
        hosts = [g for g in groups if g.code in set(item.get("cut_from", ()))]
        if hosts:
            host_geom = unary_union([host.geom for host in hosts])
            geom = _polys(geom.intersection(host_geom))
            for host in hosts:
                host.geom = pl.subtract(host.geom, geom)
        extra.append(
            MaskGroup(item["code"], item.get("owners", ()), geom, {"display_name": item.get("display_name", "")})
        )

    manual: list[MaskGroup] = []
    for item in spec.get("manual_polygons", ()):
        minx, miny, maxx, maxy = item["bbox"]
        geom = box(minx, miny, maxx, maxy)
        hosts = [g for g in groups if g.code in set(item.get("cut_from", ()))]
        if hosts:
            # 只保留宿主政体的实际领土（例如巴登大公国只在德意志帝国境内）
            geom = _polys(geom.intersection(unary_union([host.geom for host in hosts])))
            for host in hosts:
                host.geom = pl.subtract(host.geom, geom)
        manual.append(
            MaskGroup(item["code"], item.get("owners", ()), geom, {"display_name": item.get("display_name", "")})
        )

    if extra:
        cutter = unary_union([g.geom for g in extra])
        for group in groups:
            group.geom = pl.subtract(group.geom, cutter)
        groups.extend(extra)
    groups.extend(manual)
    # 扣减后可能变空；dedupe by code 保持稳定顺序
    out: list[MaskGroup] = []
    seen: set[str] = set()
    for group in groups:
        if group.geom.is_empty or group.area < MIN_FEATURE_AREA:
            continue
        if group.code in seen:
            continue
        seen.add(group.code)
        out.append(group)
    return out


def classify_admin_units(admin: Sequence[Mapping[str, Any]], groups: Sequence[MaskGroup]) -> list[int | None]:
    """每个 admin-1 单元归到「重叠面积最大」的掩膜组；重叠不足阈值视为无主。"""

    geoms = [g.geom for g in groups]
    tree = STRtree(geoms)
    assignment: list[int | None] = []
    for unit in admin:
        geom = unit["geometry"]
        best_index: int | None = None
        best_area = 0.0
        for hit in tree.query(geom):
            index = int(hit)
            try:
                overlap = geom.intersection(geoms[index]).area
            except Exception:  # pragma: no cover - GEOS 退化
                continue
            if overlap > best_area + 1e-12:
                best_index, best_area = index, overlap
        if best_index is None or best_area < MIN_UNIT_OVERLAP * max(geom.area, 1e-9):
            assignment.append(None)
        else:
            assignment.append(best_index)
    return assignment


# --------------------------------------------------------------------------- #
# 治所表构造
# --------------------------------------------------------------------------- #


def S(
    code: str,
    name_zh: str,
    name_en: str,
    admin_name: str,
    owner: str,
    region: str,
    country: str = "",
    **opts: Any,
) -> dict[str, Any]:
    """构造一条治所行；``admin_name`` 必须等于 Natural Earth admin-1 的 ``name``。"""

    row: dict[str, Any] = {
        "code": code,
        "name_zh": name_zh,
        "name_en": name_en,
        "admin_name": admin_name,
        "owner": owner,
        "region": region,
    }
    if country:
        row["admin_country"] = country
    for key, value in opts.items():
        if value is None or value == "":
            continue
        row[key] = value
    return row


def terrain_for(geom: Any, rules: Sequence[tuple[str, tuple[float, float, float, float]]] = TERRAIN_RULES) -> str:
    point = pl.representative_point(geom)
    x, y = float(point.x), float(point.y)
    for terrain, (minx, miny, maxx, maxy) in rules:
        if minx <= x <= maxx and miny <= y <= maxy:
            return terrain
    return "plains"


def _admin_index(admin: Sequence[Mapping[str, Any]]) -> tuple[dict[tuple[str, str], int], dict[str, list[int]]]:
    by_pair: dict[tuple[str, str], int] = {}
    by_name: dict[str, list[int]] = {}
    for index, unit in enumerate(admin):
        props = unit.get("properties") or {}
        name = _norm(str(props.get("name") or ""))
        country = _norm(str(props.get("admin") or ""))
        if not name:
            continue
        by_name.setdefault(name, []).append(index)
        by_pair.setdefault((name, country), index)
    return by_pair, by_name


def _unit_point(admin: Sequence[Mapping[str, Any]], index: int) -> tuple[float, float]:
    point = pl.representative_point(admin[index]["geometry"])
    return round(float(point.x), 4), round(float(point.y), 4)


def resolve_manual_row(
    row: Mapping[str, Any],
    admin: Sequence[Mapping[str, Any]],
    by_pair: Mapping[tuple[str, str], int],
    by_name: Mapping[str, list[int]],
) -> int | None:
    """把 ``admin_name``(+ 国家) 解析成唯一 admin-1 单元；支持宽松子串匹配。

    ``admin_name`` 为空表示该治所没有 admin-1 锚点（手工多边形，如胶州湾），返回 ``None``。
    """

    wanted = _norm(str(row.get("admin_name") or ""))
    if not wanted:
        return None
    country = _norm(str(row.get("admin_country") or ""))
    if country and (wanted, country) in by_pair:
        return by_pair[(wanted, country)]
    if wanted in by_name:
        candidates = list(by_name[wanted])
    else:
        candidates = []
        if len(wanted) >= 5:
            for name, indexes in by_name.items():
                if len(name) >= 5 and (wanted in name or name in wanted):
                    candidates.extend(indexes)
        candidates = sorted(set(candidates))
    if country:
        narrowed = [
            index
            for index in candidates
            if _norm(str((admin[index].get("properties") or {}).get("admin", ""))) == country
        ]
        if narrowed:
            candidates = narrowed
    if not candidates:
        raise ValueError(
            f"治所 {row['code']}: admin-1 找不到 admin_name={row.get('admin_name')!r} "
            f"country={row.get('admin_country')!r}"
        )
    # 多个候选时取面积最大者（主体单元），保证确定性
    return max(candidates, key=lambda index: (admin[index]["geometry"].area, -index))


def _owner_groups(groups: Sequence[MaskGroup]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        for owner in group.owners:
            out.setdefault(owner, []).append(index)
    return out


def _pick_spread(
    units: Sequence[int],
    admin: Sequence[Mapping[str, Any]],
    count: int,
    used: set[int],
) -> list[int]:
    """最远点采样（面积加权）从候选单元里挑 count 个，避开 used。"""

    pool = [index for index in units if index not in used]
    if not pool:
        return []
    points = {index: pl.representative_point(admin[index]["geometry"]) for index in pool}
    chosen: list[int] = [
        max(pool, key=lambda index: (admin[index]["geometry"].area, _norm(str(admin[index]["properties"].get("name", "")))))
    ]
    while len(chosen) < count:
        best_index, best_score = None, -1.0
        for index in pool:
            if index in chosen:
                continue
            distance = min(points[index].distance(points[c]) for c in chosen)
            score = distance * (pl.area_deg2(admin[index]["geometry"]) ** 0.25)
            if score > best_score + 1e-12:
                best_index, best_score = index, score
        if best_index is None:
            break
        chosen.append(best_index)
    return chosen


def _seat_from_unit(
    code: str,
    admin: Sequence[Mapping[str, Any]],
    index: int,
    owner: str,
    region: str,
    name_zh: str | None = None,
    **opts: Any,
) -> dict[str, Any]:
    props = admin[index]["properties"]
    lng, lat = _unit_point(admin, index)
    zh = name_zh or str(props.get("name_zh") or "").strip() or str(props.get("name") or owner)
    row = {
        "code": code,
        "name_zh": zh,
        "name_en": str(props.get("name_en") or props.get("name") or owner),
        "admin_name": str(props.get("name") or ""),
        "admin_country": str(props.get("admin") or ""),
        "owner": owner,
        "region": region,
        "lng": lng,
        "lat": lat,
        "seat": zh,
    }
    for key, value in opts.items():
        if value is None or value == "":
            continue
        row[key] = value
    return row


def build_seats(
    spec: Mapping[str, Any],
    groups: Sequence[MaskGroup],
    admin: Sequence[Mapping[str, Any]],
    assignment: Sequence[int | None],
    *,
    target: int = TARGET_PROVINCES,
) -> dict[str, Any]:
    """手工行 + 自动行 → 治所表 JSON。"""

    by_pair, by_name = _admin_index(admin)
    manual = [dict(row) for row in spec.get("manual_seats", ())]
    used_units: set[int] = set()
    manual_count: dict[str, int] = {}
    manual_group_counts: dict[int, int] = {}
    used_names: set[str] = {str(row["name_zh"]) for row in manual}

    for row in manual:
        index = resolve_manual_row(row, admin, by_pair, by_name)
        group_index: int | None = None
        if index is None:
            # 无 admin-1 锚点（如胶州湾租借地，只能手工给点）
            if "lng" not in row or "lat" not in row:
                raise ValueError(f"治所 {row['code']}: 无 admin_name 时必须给 lng/lat")
            row.setdefault("seat", row["name_zh"])
        else:
            row["admin_name"] = str((admin[index].get("properties") or {}).get("name") or row["admin_name"])
            row["admin_country"] = str(
                (admin[index].get("properties") or {}).get("admin") or row.get("admin_country") or ""
            )
            lng, lat = _unit_point(admin, index)
            row["lng"], row["lat"] = lng, lat
            row.setdefault("seat", row["name_zh"])
            used_units.add(index)
            group_index = assignment[index] if index < len(assignment) else None
        if group_index is None:
            point = Point(float(row.get("lng", 0.0)), float(row.get("lat", 0.0)))
            dedicated = [
                gi
                for gi, group in enumerate(groups)
                if len(group.code) >= 4
                and str(row["owner"]) in group.owners
                and (str(row["code"]) == group.code or str(row["code"]).endswith(group.code))
            ]
            if len(dedicated) == 1:
                group_index = dedicated[0]
            else:
                containing = [
                    gi
                    for gi, group in enumerate(groups)
                    if str(row["owner"]) in group.owners and group.geom.contains(point)
                ]
                if containing:
                    group_index = min(containing, key=lambda gi: groups[gi].area)
        if group_index is not None:
            manual_group_counts[group_index] = manual_group_counts.get(group_index, 0) + 1
        manual_count[row["owner"]] = manual_count.get(row["owner"], 0) + 1

    owners = _owner_groups(groups)
    pinned: Mapping[str, int] = spec.get("auto_targets", {})
    del pinned  # 按掩膜组面积配额分配（殖民地组不能被宗主本土手工省数挤掉）

    # 掩膜组 → 可用 admin 单元（未被手工占用的）
    group_units: dict[int, list[int]] = {}
    for group_index in range(len(groups)):
        group_units[group_index] = [
            index
            for index, assigned in enumerate(assignment)
            if assigned == group_index and index not in used_units
        ]

    unit_areas = [pl.area_deg2(unit["geometry"]) for unit in admin]

    def effective_candidates(group_index: int, scale: float) -> list[int]:
        """过滤掉远小于目标面积的单元（香港区县、直辖市小单元等）。

        这类单元单独成省必被 merge_undersized 并掉，白白吃掉配额；被过滤的
        单元在拼装阶段仍会归入同组最近治所，面积不丢失。全组都小于阈值时
        （小岛国、欧洲小国）回退到全部候选。
        """

        candidates = group_units.get(group_index) or []
        threshold = 0.08 * scale
        filtered = [index for index in candidates if unit_areas[index] >= threshold]
        return filtered if filtered else candidates

    def desired(group_index: int, scale: float) -> int:
        candidates = effective_candidates(group_index, scale)
        manual_in_group = manual_group_counts.get(group_index, 0)
        if not candidates:
            return 0 if manual_in_group else 1  # 无 admin 锚点时生成兜底治所
        # 本组面积配额减去本组手工省数；无手工省的掩膜组至少 1 省（保证面积守恒）
        want = int(round(groups[group_index].area / scale)) - manual_in_group
        if manual_in_group == 0:
            want = max(1, want)
        return max(0, min(len(candidates), MAX_AUTO_PER_POLITY, want))

    def total_for(scale: float) -> int:
        total = len(manual)
        for group_index in range(len(groups)):
            total += desired(group_index, scale)
        return total

    # 治所数按目标上浮 8% 生成：拼装丢弃与 merge_undersized 约损耗 6–8%，
    # 使最终省份数落在 TARGET_PROVINCES（800）附近，而非治所数本身。
    seat_goal = int(round(target * 1.08)) if target == TARGET_PROVINCES else target
    lo, hi = 3.0, 900.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if total_for(mid) > seat_goal:
            lo = mid
        else:
            hi = mid
    scale = hi
    _log(f"  · 面积预算尺度 T={scale:.2f} deg²（手工 {len(manual)} 省，目标 {target}，治所预算 {seat_goal}）")

    # 自动行：按掩膜组逐组补足（殖民地组 region/is_colonial 按该组名册写入）
    auto_rows: list[dict[str, Any]] = []
    for group_index, group in enumerate(groups):
        if not group.owners:
            continue
        owner = group.owners[0]
        want = desired(group_index, scale)
        if want <= 0:
            continue
        colony = COLONIES_ERA3.get(group.code)
        fallback_region = _region_for_unit(group, {}, 0.0)
        units = effective_candidates(group_index, scale)
        if not units:
            # 无真实行政区可用 → 生成一个无 admin 锚点的兜底治所（整块掩膜成一省）
            if not manual_group_counts.get(group_index):
                anchor = pl.representative_point(_polys(group.geom))
                region = fallback_region
                name_zh = region if region not in used_names else f"{region}·{group.display_name}"
                if name_zh in used_names:
                    name_zh = f"{name_zh}·{group.code}"
                used_names.add(name_zh)
                row: dict[str, Any] = {
                    "code": f"{owner}_G{group_index:03d}_F",
                    "name_zh": name_zh,
                    "name_en": group.display_name,
                    "admin_name": "",
                    "owner": owner,
                    "region": region,
                    "lng": round(float(anchor.x), 4),
                    "lat": round(float(anchor.y), 4),
                    "seat": name_zh,
                    "terrain": terrain_for(group.geom),
                }
                if colony:
                    row["is_colonial"] = True
                    row["colonial_owner"] = owner
                    row["historical_note"] = str(colony.get("historical_note") or f"{region}，1905 年属{owner}殖民体系。")
                auto_rows.append(row)
            continue
        picked = _pick_spread(units, admin, want, set())
        for order_index, unit_index in enumerate(picked, start=1):
            props = admin[unit_index]["properties"]
            _, unit_lat = _unit_point(admin, unit_index)
            region = _region_for_unit(group, props, unit_lat)
            name_zh = str(props.get("name_zh") or "").strip() or str(props.get("name") or "")
            if name_zh in used_names:
                name_zh = f"{name_zh}·{region}"
            if name_zh in used_names:
                continue
            used_names.add(name_zh)
            opts: dict[str, Any] = {"terrain": terrain_for(admin[unit_index]["geometry"])}
            if colony:
                opts["is_colonial"] = True
                opts["colonial_owner"] = owner
                opts["historical_note"] = str(
                    colony.get("historical_note") or f"{region}，1905 年属{owner}殖民体系。"
                )
            auto_rows.append(
                _seat_from_unit(
                    f"{owner}_G{group_index:03d}_{order_index:02d}",
                    admin,
                    unit_index,
                    owner,
                    region,
                    name_zh,
                    **opts,
                )
            )

    rows = manual + auto_rows
    return {
        "era_id": spec["era_id"],
        "generated_by": "data_pipeline/geo/build_provinces_era3.py",
        "admin_source": spec["admin_source"],
        "base_map": spec["base_map"],
        "area_scale_deg2": round(scale, 4),
        "target": target,
        "seat_goal": seat_goal,
        "seats": rows,
    }


# --------------------------------------------------------------------------- #
# 拼装省份几何
# --------------------------------------------------------------------------- #


def assign_seats_to_groups(
    seats: Sequence[Any],
    groups: Sequence[MaskGroup],
    admin: Sequence[Mapping[str, Any]],
    assignment: Sequence[int | None],
    explicit: Mapping[str, Sequence[Mapping[str, Any]]],
    index_of: Mapping[int, int],
) -> dict[str, int | None]:
    """每个治所归到哪个掩膜组：显式匹配的单元多数票 → 点在掩膜内 → 最近掩膜。"""

    out: dict[str, int | None] = {}
    for seat in seats:
        # 手工多边形 / 派生掩膜的治所按 code 后缀直接归组（K_KIAUTSCHOU→KIAUTSCHOU）
        dedicated = [
            index
            for index, group in enumerate(groups)
            if len(group.code) >= 4
            and seat.owner in group.owners
            and (seat.code == group.code or seat.code.endswith(group.code) or seat.code.endswith("_" + group.code))
        ]
        if len(dedicated) == 1:
            out[seat.code] = dedicated[0]
            continue
        votes: dict[int, int] = {}
        for feature in explicit.get(seat.code, ()) or ():
            index = index_of.get(id(feature))
            if index is None:
                continue
            group_index = assignment[index]
            if group_index is None:
                continue
            if seat.owner not in groups[group_index].owners:
                continue
            votes[group_index] = votes.get(group_index, 0) + 1
        if votes:
            out[seat.code] = sorted(votes.items(), key=lambda kv: (kv[1], -kv[0]))[-1][0]
            continue
        candidates = [index for index, group in enumerate(groups) if seat.owner in group.owners]
        if not candidates:
            out[seat.code] = None
            continue
        containing = [index for index in candidates if groups[index].geom.contains(seat.point)]
        if containing:
            out[seat.code] = min(containing, key=lambda index: groups[index].area)
            continue
        out[seat.code] = min(candidates, key=lambda index: (groups[index].geom.distance(seat.point), index))
    return out


def assemble_cells(
    groups: Sequence[MaskGroup],
    admin: Sequence[Mapping[str, Any]],
    assignment: Sequence[int | None],
    seats: Sequence[Any],
    group_of_seat: Mapping[str, int | None],
    explicit: Mapping[str, Sequence[Mapping[str, Any]]],
    index_of: Mapping[int, int],
) -> dict[str, Any]:
    """单元 → 治所，并按掩膜组裁切，最后回填掩膜内残余面积。"""

    feature_seat: dict[int, str] = {}
    for seat in seats:
        group_index = group_of_seat.get(seat.code)
        if group_index is None:
            continue
        for feature in explicit.get(seat.code, ()) or ():
            index = index_of.get(id(feature))
            if index is None or assignment[index] != group_index:
                continue
            feature_seat.setdefault(index, seat.code)

    seats_in_group: dict[int, list[Any]] = {}
    for seat in seats:
        group_index = group_of_seat.get(seat.code)
        if group_index is None:
            continue
        seats_in_group.setdefault(group_index, []).append(seat)

    unclaimed: list[int] = []
    for index, group_index in enumerate(assignment):
        if group_index is None or index in feature_seat:
            continue
        candidates = seats_in_group.get(group_index)
        if not candidates:
            continue
        point = pl.representative_point(admin[index]["geometry"])
        best = min(candidates, key=lambda s: (s.point.distance(point), s.code))
        feature_seat[index] = best.code

    grouped: dict[str, list[Any]] = {}
    for index, code in feature_seat.items():
        grouped.setdefault(code, []).append(admin[index]["geometry"])

    cells: dict[str, Any] = {}
    group_seats: dict[int, int] = {}
    for seat in seats:
        group_index = group_of_seat.get(seat.code)
        if group_index is not None:
            group_seats[group_index] = group_seats.get(group_index, 0) + 1
    for seat in seats:
        parts = grouped.get(seat.code)
        group_index = group_of_seat.get(seat.code)
        if group_index is None:
            continue
        if not parts:
            # 派生/手工掩膜（如胶州湾、德属新几内亚）常整块落在宿主组的一个 unit 里，
            # 该 unit 会被判给宿主组；此时若组内只有一个治所，整块掩膜就归它。
            if group_seats.get(group_index) != 1:
                continue
            geom = _polys(groups[group_index].geom)
            if geom.area >= MIN_CELL_AREA:
                cells[seat.code] = geom
            continue
        geom = _polys(unary_union(parts))
        geom = _polys(geom.intersection(groups[group_index].geom))
        if geom.area >= MIN_CELL_AREA:
            cells[seat.code] = geom

    # 掩膜内未被任何省份覆盖的碎面 → 补给最近省份（面积守恒、无空洞）
    claimed = unary_union([*cells.values()]) if cells else None
    per_group: dict[int, list[str]] = {}
    for code in cells:
        per_group.setdefault(int(group_of_seat[code]), []).append(code)
    for group_index, codes in sorted(per_group.items()):
        if claimed is None:
            continue
        remainder = groups[group_index].geom.difference(claimed)
        pieces = [part for part in _parts(remainder) if part.area >= 1e-6]
        if not pieces:
            continue
        codes_sorted = sorted(codes)
        tree = STRtree([cells[code] for code in codes_sorted])
        for piece in pieces:
            target = codes_sorted[int(tree.nearest(piece))]
            cells[target] = _polys(unary_union([cells[target], piece]))
    return cells


def merge_undersized(
    cells: dict[str, Any],
    owner_of: Mapping[str, str],
    group_of: Mapping[str, int | None],
    *,
    rounds: int = 16,
    protected: frozenset[str] | set[str] = frozenset(),
) -> dict[str, Any]:
    """把小于面积带下界的省份并入同政体同组、共享边界最长的邻省。

    面积带按**政体内部**中位数计算：俄国与安道尔的省份本就不可比，
    用全球中位数会把欧洲小邦的历史省份并成一个。
    """

    for _ in range(rounds):
        areas = [pl.area_deg2(geom) for geom in cells.values()]
        if not areas:
            break
        by_owner: dict[str, list[float]] = {}
        for code in cells:
            by_owner.setdefault(owner_of[code], []).append(pl.area_deg2(cells[code]))
        median_of = {owner: statistics.median(values) for owner, values in by_owner.items()}
        small = sorted(
            (code for code in cells if pl.area_deg2(cells[code]) < median_of[owner_of[code]] * AREA_BAND[0]),
            key=lambda c: (cells[c].area, c),
        )
        if not small:
            break
        adjacency = pl.build_adjacency(cells)
        merged = False
        for code in small:
            if code not in cells:
                continue
            low = median_of[owner_of[code]] * AREA_BAND[0]
            high = median_of[owner_of[code]] * AREA_BAND[1]
            if code in protected or pl.area_deg2(cells[code]) >= low:
                continue
            candidates = [
                other
                for other in adjacency.get(code, ())
                if other in cells
                and owner_of[other] == owner_of[code]
                and group_of.get(other) == group_of.get(code)
                and pl.area_deg2(cells[code]) + pl.area_deg2(cells[other]) <= high
            ]
            if not candidates:
                continue
            target = min(candidates, key=lambda other: (pl.area_deg2(cells[other]), other))
            cells[target] = _polys(unary_union([cells[target], cells[code]]))
            del cells[code]
            merged = True
        if not merged:
            break
    return cells


def connect_components(
    cells: Mapping[str, Any],
    adjacency: Mapping[str, Sequence[str]],
    owner_of: Mapping[str, str],
) -> dict[str, list[str]]:
    """同政体内被海/山隔开的多个连通块之间补一条邻接边，避免孤岛省份。"""

    edges: dict[str, set[str]] = {code: set(neighbours) for code, neighbours in adjacency.items()}
    for code in cells:
        edges.setdefault(code, set())
    by_owner: dict[str, list[str]] = {}
    for code in sorted(cells):
        by_owner.setdefault(owner_of[code], []).append(code)

    for owner, codes in sorted(by_owner.items()):
        code_set = set(codes)
        seen: set[str] = set()
        components: list[list[str]] = []
        for start in codes:
            if start in seen:
                continue
            stack = [start]
            component: list[str] = []
            seen.add(start)
            while stack:
                current = stack.pop()
                component.append(current)
                for other in edges.get(current, ()):
                    if other in code_set and other not in seen:
                        seen.add(other)
                        stack.append(other)
            components.append(sorted(component))
        if len(components) <= 1:
            continue
        components.sort(key=lambda comp: (-sum(cells[c].area for c in comp), comp))
        connected: list[str] = list(components[0])
        for component in components[1:]:
            connected_sorted = sorted(connected)
            tree = STRtree([cells[c] for c in connected_sorted])
            best: tuple[float, str, str] | None = None
            for code in component:
                position = int(tree.nearest(cells[code]))
                neighbour = connected_sorted[position]
                distance = cells[code].distance(cells[neighbour])
                if best is None or (distance, code, neighbour) < best:
                    best = (distance, code, neighbour)
            if best is not None:
                edges.setdefault(best[1], set()).add(best[2])
                edges.setdefault(best[2], set()).add(best[1])
            connected.extend(component)

    # 单一省份政体（冰岛、夏威夷、马耳他……）没有任何同政体邻省：补一条最近的跨海邻接边
    lonely = [code for code in sorted(cells) if not edges.get(code)]
    if lonely and len(cells) > 1:
        lonely_set = set(lonely)
        others = [code for code in sorted(cells) if code not in lonely_set] or sorted(cells)
        tree = STRtree([cells[code] for code in others])
        for code in lonely:
            neighbour = others[int(tree.nearest(cells[code]))]
            if neighbour == code:
                continue
            edges.setdefault(code, set()).add(neighbour)
            edges.setdefault(neighbour, set()).add(code)
    return {code: sorted(values) for code, values in edges.items()}


def snap_valid(geom: Any) -> Any:
    """吸附到 4 位小数网格并保证合法；输出坐标与 ``round_coords`` 完全一致，序列化不会再破坏拓扑。"""

    grid = 10.0 ** (-pl.COORD_DECIMALS)
    snapped = pl.clean(geom, 0.0)
    try:
        snapped = set_precision(snapped, grid)
    except Exception:  # pragma: no cover - GEOS 退化
        pass
    return pl.clean(snapped, 0.0)


def geometry_bytes(geoms: Iterable[Any]) -> int:
    """按导出格式（4 位小数）估算几何 JSON 体积。"""

    payload = {"type": "FeatureCollection", "features": [{"geometry": pl.mapping(pl.round_coords(g))} for g in geoms]}
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def finalize_geometries(cells: Mapping[str, Any], owner_of: Mapping[str, str]) -> dict[str, Any]:
    """简化 + 先到先得差集 + 缝隙回填 + 网格吸附，按体积预算挑容差。"""

    order = sorted(cells, key=lambda code: (owner_of[code], code))
    # 排序后再并集：unary_union 对输入顺序敏感，固定顺序才能逐字节幂等
    raw_union = _polys(unary_union([cells[code] for code in order]))
    chosen: dict[str, Any] | None = None
    chosen_tolerance = 0.0
    for tolerance in SIMPLIFY_LADDER:
        simplified = {code: bp._simplify_geometry(cells[code], tolerance) for code in order}
        disjoint = bp._enforce_disjoint(simplified)
        healed = bp._heal_gaps(disjoint, raw_union)
        snapped = {code: snap_valid(geom) for code, geom in healed.items() if code in healed}
        size = geometry_bytes(snapped.values())
        chosen, chosen_tolerance = snapped, tolerance
        _log(f"  · 容差 {tolerance:.3f}° → 几何 {size / 1024:.0f} KB")
        if size <= GEOMETRY_BUDGET_BYTES:
            break
    if chosen is None:  # pragma: no cover - 极端退化
        return dict(cells)
    _log(f"  · 采用简化容差 {chosen_tolerance:.3f}°")
    return {code: chosen[code] for code in order if code in chosen and not chosen[code].is_empty}


# --------------------------------------------------------------------------- #
# 写盘
# --------------------------------------------------------------------------- #


def polity_entries(config_path: str | Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(_resource(config_path).read_text(encoding="utf-8"))
    entries: dict[str, dict[str, Any]] = {}
    for key in ("major_countries", "background_countries"):
        for item in payload.get(key, ()):
            code = str(item.get("id") or "").upper()
            if not code:
                continue
            entries[code] = {
                "display_name": str(item.get("display_name") or item.get("name") or code),
                "tier": str(item.get("tier") or ("major" if key == "major_countries" else "background")),
            }
    return entries


def write_outputs(
    spec: Mapping[str, Any],
    index: Mapping[str, Any],
    features: Sequence[Mapping[str, Any]],
    seats: Sequence[Any],
    cells: Mapping[str, Any],
    *,
    bake: bool = True,
) -> dict[str, Any]:
    out_dir = _resource(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    index_bytes = pl.dump_json(out_dir / "provinces.index.json", index)
    geojson_features = list(features)
    geojson_bytes = pl.write_province_geojson(out_dir / "provinces.geojson", geojson_features)

    adjacency = {pid: list(entry.get("adjacency") or ()) for pid, entry in index.items()}
    pl.dump_json(out_dir / "adjacency.json", adjacency, indent=None)

    entries = polity_entries(spec["config"])
    for owner in {entry["owner_id"] for entry in index.values()}:
        entries.setdefault(owner, {"display_name": owner, "tier": "background"})

    def _geom_of(feature: Mapping[str, Any]) -> Any:
        """把导出的 GeoJSON 几何还原成 shapely 对象，并强制合法（4 位小数取整可能自交）。"""

        return pl.clean(shape(feature["geometry"]), 0.0)

    # owner 的展示名 / 层级来自配置，几何用新生成的省份面
    border_records = [
        {"properties": {"owner_id": feature["properties"]["owner_id"]}, "geometry": _geom_of(feature)}
        for feature in geojson_features
    ]
    border_features = bp.build_country_borders(border_records, entries)
    pl.dump_json(out_dir / "country-borders.geojson", bp._collection(border_features))

    buffer_features = bp.build_inner_buffers(border_records, entries)
    pl.dump_json(out_dir / "country-inner-buffers.geojson", bp._collection(buffer_features))

    line_records = [
        {
            "properties": {"province_id": f["properties"]["province_id"], "owner_id": f["properties"]["owner_id"]},
            "geometry": _geom_of(f),
        }
        for f in geojson_features
    ]
    line_features = bp.build_province_lines(line_records, adjacency)
    pl.dump_json(out_dir / "province-lines.geojson", bp._collection(line_features))

    meta: dict[str, Any] = {}
    if bake:
        from data_pipeline.geo.bake_webgl_maps import bake_era

        meta = bake_era(str(spec["era_key"]), output_dir=out_dir)

    areas = sorted(pl.area_deg2(cells[code]) for code in cells)
    median = statistics.median(areas) if areas else 0.0
    # 面积带按政体内部判定（见 merge_undersized 的说明）
    per_owner_areas: dict[str, list[float]] = {}
    owner_by_code = {seat.code: seat.owner for seat in seats}
    for code in cells:
        per_owner_areas.setdefault(owner_by_code.get(code, ""), []).append(pl.area_deg2(cells[code]))
    in_band = 0
    for owner, values in per_owner_areas.items():
        local = statistics.median(values)
        in_band += sum(1 for area in values if local * AREA_BAND[0] <= area <= local * AREA_BAND[1])
    counts: dict[str, int] = {}
    for entry in index.values():
        counts[entry["owner_id"]] = counts.get(entry["owner_id"], 0) + 1
    return {
        "era": spec["era_key"],
        "provinces": len(index),
        "owners": len(counts),
        "geojson_bytes": geojson_bytes,
        "index_bytes": index_bytes,
        "borders_bytes": (out_dir / "country-borders.geojson").stat().st_size,
        "buffers_bytes": (out_dir / "country-inner-buffers.geojson").stat().st_size,
        "lines_bytes": (out_dir / "province-lines.geojson").stat().st_size,
        "adjacency_bytes": (out_dir / "adjacency.json").stat().st_size,
        "area_median": round(median, 4),
        "area_band": AREA_BAND,
        "in_band": in_band,
        "in_band_ratio": round(in_band / max(len(areas), 1), 4),
        "counts": dict(sorted(counts.items())),
        "meta_provinces": len(meta.get("provinces", ()) or ()),
    }


# --------------------------------------------------------------------------- #
# subjects_era3.json 生成（殖民地名册）
# --------------------------------------------------------------------------- #

_COLONY_CODE_SLUG: dict[str, str] = {
    "BRITISHR": "BRITISH_RAJ", "BRITIS": "BRITISH_EAST_AFRICA", "BRITISHS": "BRITISH_SOMALILAND",
    "BRITISHP": "BRITISH_PROTECTORATES", "ANGLOE": "ANGLO_EGYPTIAN_SUDAN", "EGYPT": "EGYPT",
    "CEYLON": "CEYLON", "GAMBIA": "GAMBIA", "GOLDCO": "GOLD_COAST", "NIGERI": "NIGERIA",
    "SIERRA": "SIERRA_LEONE", "RHODES": "RHODESIA", "UGANDA": "UGANDA", "MALAYA": "MALAYA",
    "BRUNEI": "BRUNEI", "MALTA": "MALTA", "FIJI": "FIJI", "MALAWI": "NYASALAND",
    "LESOTH": "BASUTOLAND", "BOTSWA": "BECHUANALAND", "SWAZIL": "SWAZILAND", "BARBAD": "BARBADOS",
    "ANTIGU": "ANTIGUA", "DOMINICA": "DOMINICA", "GRENAD": "GRENADA", "SAINTK": "SAINT_KITTS",
    "SAINTL": "SAINT_LUCIA", "SAINTV": "SAINT_VINCENT", "MONTSE": "MONTSERRAT", "ANGUIL": "ANGUILLA",
    "BELIZE": "BRITISH_HONDURAS", "GUYANA": "BRITISH_GUIANA", "TONGA": "TONGA",
    "FRENCHWE": "FRENCH_WEST_AFRICA", "FRENCHEQ": "FRENCH_EQUATORIAL_AFRICA", "FRENCHIN": "FRENCH_INDOCHINA",
    "ALGERI": "ALGERIA", "TUNISI": "TUNISIA", "MADAGA": "MADAGASCAR", "FRENCH": "FRENCH_GUIANA",
    "GUADEL": "GUADELOUPE", "MARTIN": "MARTINIQUE", "DJIBOU": "DJIBOUTI", "SAINTB": "SAINT_BARTHELEMY",
    "SAINTM": "SAINT_MARTIN", "WALLIS": "WALLIS_AND_FUTUNA",
    "GERMAN": "GERMAN_SOUTHWEST_AFRICA", "GERMANEA": "GERMAN_EAST_AFRICA", "KAMERU": "KAMERUN",
    "TOGOLA": "TOGOLAND", "SAMOA": "GERMAN_SAMOA",
    "ITALIA": "ITALIAN_SOMALILAND", "ERITRE": "ERITREA", "BELGIA": "CONGO",
    "NETHERLA": "DUTCH_EAST_INDIES", "NETHERLAND": "DUTCH_ANTILLES", "SURINA": "SURINAME",
    "ANGOLA": "ANGOLA", "MOZAMB": "MOZAMBIQUE", "PORTUGUE": "PORTUGUESE_GUINEA",
    "SPANIS": "SPANISH_GUINEA", "SPANISHS": "SPANISH_SAHARA", "SPANISHM": "SPANISH_MOROCCO",
    "RIODEO": "RIO_DE_ORO", "AMERIC": "AMERICAN_SAMOA", "PHILIP": "PHILIPPINES",
    "PUERTO": "PUERTO_RICO", "ICELAN": "ICELAND",
}
_COLONY_UNIT_SLUG: dict[str, str] = {
    "塞内加尔": "SENEGAL", "毛里塔尼亚": "MAURITANIA", "法属苏丹": "FRENCH_SUDAN", "几内亚": "GUINEA",
    "科特迪瓦": "IVORY_COAST", "达荷美": "DAHOMEY", "上沃尔特": "UPPER_VOLTA", "尼日尔": "NIGER",
    "加蓬": "GABON", "中刚果": "MIDDLE_CONGO", "乌班吉沙里": "UBANGI_SHARI", "乍得": "CHAD",
    "交趾支那": "COCHINCHINA", "安南": "ANNAM", "东京": "TONKIN", "柬埔寨": "CAMBODIA", "老挝": "LAOS",
    "孟加拉": "BENGAL", "孟买": "BOMBAY", "马德拉斯": "MADRAS", "旁遮普": "PUNJAB",
    "中央省": "CENTRAL_PROVINCES", "缅甸": "BURMA", "北尼日利亚": "NORTHERN_NIGERIA", "南尼日利亚": "SOUTHERN_NIGERIA",
    "台湾": "TAIWAN", "朝鲜": "CHOSEN", "德属新几内亚": "GERMAN_NEW_GUINEA", "胶州湾": "KIAUTSCHOU",
}
_COLONY_UNIT_CODE: dict[str, str] = {
    "塞内加尔": "FRENCHWE", "毛里塔尼亚": "FRENCHWE", "法属苏丹": "FRENCHWE", "几内亚": "FRENCHWE",
    "科特迪瓦": "FRENCHWE", "达荷美": "FRENCHWE", "上沃尔特": "FRENCHWE", "尼日尔": "FRENCHWE",
    "加蓬": "FRENCHEQ", "中刚果": "FRENCHEQ", "乌班吉沙里": "FRENCHEQ", "乍得": "FRENCHEQ",
    "交趾支那": "FRENCHIN", "安南": "FRENCHIN", "东京": "FRENCHIN", "柬埔寨": "FRENCHIN", "老挝": "FRENCHIN",
    "孟加拉": "BRITISHR", "孟买": "BRITISHR", "马德拉斯": "BRITISHR", "旁遮普": "BRITISHR",
    "中央省": "BRITISHR", "缅甸": "BRITISHR", "北尼日利亚": "NIGERI", "南尼日利亚": "NIGERI",
}
_COLONY_UNIT_EN: dict[str, str] = {
    "塞内加尔": "Senegal", "毛里塔尼亚": "Mauritania", "法属苏丹": "French Sudan", "几内亚": "Guinea",
    "科特迪瓦": "Ivory Coast", "达荷美": "Dahomey", "上沃尔特": "Upper Volta", "尼日尔": "Niger",
    "加蓬": "Gabon", "中刚果": "Middle Congo", "乌班吉沙里": "Ubangi-Shari", "乍得": "Chad",
    "交趾支那": "Cochinchina", "安南": "Annam", "东京": "Tonkin", "柬埔寨": "Cambodia", "老挝": "Laos",
    "孟加拉": "Bengal", "孟买": "Bombay", "马德拉斯": "Madras", "旁遮普": "Punjab",
    "中央省": "Central Provinces", "缅甸": "Burma", "北尼日利亚": "Northern Nigeria", "南尼日利亚": "Southern Nigeria",
}


def generate_subjects_era3(index: Mapping[str, Any]) -> int:
    """由重建后的省份索引生成 ``backend/era_configs/subjects_era3.json``。

    一条殖民地名册条目对应一个 ``(colonial_owner, region)`` 组；既有德属条目
    （colony_id 与历史注记）按 (owner, region) 原样保留。自治领与 ``do_not_map``
    代码不在名册内是因为它们从未被标为殖民地省份。
    """

    out_path = ROOT / "backend" / "era_configs" / "subjects_era3.json"
    existing: list[dict[str, Any]] = []
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            existing = [dict(row) for row in (payload.get("colonies") or ()) if isinstance(row, Mapping)]
        except (OSError, ValueError):
            existing = []
    existing_by_key = {
        (str(row.get("owner") or "").upper(), str(row.get("region") or "")): row for row in existing
    }
    display_to_code = {
        str(entry.get("display_name") or ""): code for code, entry in COLONIES_ERA3.items() if entry.get("display_name")
    }

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for province_id in sorted(index):
        entry = index[province_id]
        if not entry.get("is_colonial"):
            continue
        owner = str(entry.get("colonial_owner") or entry.get("owner_id") or "").upper()
        region = str(entry.get("region") or "")
        if owner and region:
            groups.setdefault((owner, region), []).append(entry)

    colonies: list[dict[str, Any]] = []
    for (owner, region), members in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[1][0].get("province_id", ""), kv[0][1])):
        code = _COLONY_UNIT_CODE.get(region) or display_to_code.get(region)
        colony_entry = COLONIES_ERA3.get(code or "", {})
        preserved = existing_by_key.get((owner, region))
        anchor = next((m for m in members if str(m.get("display_name")) == region), members[0])
        if preserved is None:
            # 旧德属喀麦隆条目 region 写“喀麦隆”、省份 region 为“德属喀麦隆”，按显示名兜底匹配以保留注记。
            member_names = {str(m.get("display_name") or "") for m in members}
            for row in existing:
                if (
                    str(row.get("owner") or "").upper() == owner
                    and str(row.get("display_name") or "") in member_names
                    and (owner, str(row.get("region") or "")) not in groups
                ):
                    preserved = row
                    break
        if preserved:
            colony_id = str(preserved.get("colony_id") or "")
            loyalty = float(preserved.get("loyalty", colony_entry.get("loyalty", 45)))
            investment = float(preserved.get("investment", colony_entry.get("investment", 20)))
            unrest = float(preserved.get("unrest", colony_entry.get("unrest", 20)))
            note = str(preserved.get("historical_note") or colony_entry.get("historical_note") or anchor.get("historical_note") or "")
        else:
            slug = _COLONY_CODE_SLUG.get(code or "", "")
            unit_slug = _COLONY_UNIT_SLUG.get(region, "")
            if code and region in _COLONY_UNIT_CODE and unit_slug:
                colony_id = f"{owner}_{slug}_{unit_slug}" if slug else f"{owner}_{unit_slug}"
            elif code and slug:
                colony_id = f"{owner}_{slug}"
            elif unit_slug:
                colony_id = f"{owner}_{unit_slug}"
            else:
                colony_id = f"{owner}_{region}"
            loyalty = float(colony_entry.get("loyalty", 45))
            investment = float(colony_entry.get("investment", 20))
            unrest = float(colony_entry.get("unrest", 20))
            if region in _COLONY_UNIT_CODE:
                note = str(anchor.get("historical_note") or colony_entry.get("historical_note") or f"{region}，1905 年属{owner}殖民体系。")
            else:
                note = str(colony_entry.get("historical_note") or anchor.get("historical_note") or f"{region}，1905 年属{owner}殖民体系。")

        regions: list[str] = []

        def _add(value: Any) -> None:
            text = str(value or "").strip()
            if text and text not in regions:
                regions.append(text)

        _add(region)
        _add(anchor.get("display_name") if str(anchor.get("display_name")) == region else region)
        if region in _COLONY_UNIT_CODE:
            _add(_COLONY_UNIT_EN.get(region))
        elif code:
            _add(_COLONY_CODE_SLUG.get(code, "").replace("_", " ").title())
            _add(code)
        _add(anchor.get("name"))
        if preserved:
            for value in preserved.get("regions") or ():
                _add(value)
        colonies.append(
            {
                "colony_id": colony_id,
                "display_name": region,
                "region": region,
                "owner": owner,
                "regions": regions,
                "loyalty": round(loyalty, 1),
                "investment": round(investment, 1),
                "unrest": round(unrest, 1),
                "historical_note": note,
            }
        )

    # 既有德属条目若其 region 不再有对应省份组（不应发生）仍保留，避免历史注记丢失。
    seen_ids = {row["colony_id"] for row in colonies}
    for row in existing:
        if str(row.get("owner") or "").upper() == "DEU" and str(row.get("colony_id") or "") not in seen_ids:
            colonies.append(row)
            seen_ids.add(str(row.get("colony_id") or ""))

    payload = {
        "_note": "era3 1905 年殖民地名册：由重建省份的 (colonial_owner, region) 组生成；英国、法国、德国、意大利、比利时、荷兰、葡萄牙、西班牙、美国与丹麦的殖民地/保护地条目。自治领（加拿大、澳大利亚、新西兰、南非联邦）与 1905 年尚未取得的摩洛哥、利比亚、古巴等不在名册内。德属条目保留开局原有 colony_id 与历史注记。",
        "era_id": "era3_imperial",
        "subjects": [],
        "colonies": colonies,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log(f"  · 殖民地名册 {len(colonies)} 条 → {out_path.relative_to(ROOT)}")
    return len(colonies)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def build_era(spec: Mapping[str, Any], *, refresh_seats: bool = False, bake: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    era_key = str(spec["era_key"])
    _log(f"===== {era_key} ({spec['era_id']}) 真实行政区重建")

    admin = load_admin_units(spec)
    _log(f"  · admin-1 单元 {len(admin)}")
    groups = build_groups(spec, admin)
    _log(f"  · 掩膜组 {len(groups)}，总面积 {sum(g.area for g in groups):.0f} deg²")
    assignment = classify_admin_units(admin, groups)
    owned = sum(1 for item in assignment if item is not None)
    _log(f"  · 单元归组 {owned}/{len(assignment)}")

    seats_path = _resource(spec["seats_path"])
    if refresh_seats or not seats_path.exists() or not _seats_ok(seats_path, spec):
        payload = build_seats(spec, groups, admin, assignment)
        payload["builder"] = SEATS_MARKER
        seats_path.parent.mkdir(parents=True, exist_ok=True)
        seats_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        _log(f"  · 写入治所表 {seats_path.relative_to(ROOT)}（{len(payload['seats'])} 行）")
    else:
        _log(f"  · 复用治所表 {seats_path.relative_to(ROOT)}")

    seats = pl.load_seats(seats_path)
    _log(f"  · 治所 {len(seats)}")

    explicit = pl.match_admin_units(seats, admin)
    # 同名 admin-1 单元消歧：普通名（Northern/Central/Saint Andrew 等）在多个
    # 殖民地重复，按 admin_name 全匹配会把治所判到别国口岸。治所点落在哪个
    # 单元内，那个才是它锚定的单元；其余同名单元交还给各自治所。
    _seat_by_code = {seat.code: seat for seat in seats}
    explicit = {
        code: (
            [feature for feature in feats if feature["geometry"].contains(_seat_by_code[code].point)] or list(feats)
        )
        for code, feats in explicit.items()
        if code in _seat_by_code
    }
    index_of = {id(feature): position for position, feature in enumerate(admin)}
    group_of = assign_seats_to_groups(seats, groups, admin, assignment, explicit, index_of)

    cells = assemble_cells(groups, admin, assignment, seats, group_of, explicit, index_of)
    _log(f"  · 初始省份 {len(cells)}，面积中位数 {statistics.median([pl.area_deg2(g) for g in cells.values()]):.3f} deg²")

    owner_of = {seat.code: seat.owner for seat in seats}
    protected = {str(row["code"]) for row in spec.get("manual_seats", ())}
    cells = merge_undersized(cells, owner_of, group_of, protected=protected)
    _log(f"  · 合并小省后 {len(cells)}")

    cells = finalize_geometries(cells, owner_of)
    _log(f"  · 几何清理后 {len(cells)}")

    alive = [seat for seat in seats if seat.code in cells]
    for seat in alive:
        if seat.terrain not in pl.TERRAIN_VALUES:
            seat.terrain = terrain_for(cells[seat.code])
    adjacency = pl.build_adjacency(cells)
    adjacency = connect_components(cells, adjacency, owner_of)

    areas = [pl.area_deg2(cells[code]) for code in cells]
    area_median = statistics.median(areas)
    baselines = {owner: {"development": float(spec.get("default_baseline", 26.0))} for owner in set(owner_of.values())}
    for owner, value in (spec.get("country_baselines") or {}).items():
        baselines[owner] = {"development": float(value)}
    records = pl.build_province_records(
        cells,
        alive,
        adjacency=adjacency,
        country_baselines=baselines,
        area_median=area_median,
    )
    # province_lib.assign_values 的返回顺序是 (dev, prod, mp)，而 build_province_records
    # 按 (mp, prod, dev) 解包，导致 development 与 manpower 互换；此处纠正（不改库）。
    for record in records:
        record.development, record.manpower = record.manpower, record.development
    index, features = pl.number_provinces(records, f"ERA{spec['era_number']}")
    _log(f"  · 编号省份 {len(index)}")
    colony_count = generate_subjects_era3(index)

    stats = write_outputs(spec, index, features, alive, cells, bake=bake)
    stats["colonies"] = colony_count
    stats["elapsed_s"] = round(time.perf_counter() - started, 1)
    stats["seat_count"] = len(seats)
    stats["area_scale_deg2"] = json.loads(seats_path.read_text(encoding="utf-8")).get("area_scale_deg2")
    _log(
        f"  · 完成 {stats['provinces']} 省 / {stats['owners']} 政体 / geojson {stats['geojson_bytes'] / 1024:.0f} KB "
        f"/ 面积中位数 {stats['area_median']} deg² / 带内 {stats['in_band_ratio'] * 100:.1f}% / {stats['elapsed_s']}s"
    )
    return stats


# --------------------------------------------------------------------------- #
# era3 治所表（1905 / 1914 年政治地图）
# --------------------------------------------------------------------------- #

DEU = "DEU"
AUT = "AUT"
OTT = "OTT"
QNG = "QNG"
JPN = "JPN"
GBR = "GBR"
FRA = "FRA"
ITA = "ITA"
ESP = "SPAIN"
PRT = "PORTUG"
NLD = "NETHER"
BEL = "BELGIU"
SWI = "SWITZE"
SWE = "SWEDEN"
NOR = "NORWAY"
DEN = "DENMAR"
SRB = "SERBIA"
MNT = "MONTEN"
BGR = "BULGAR"
ROM = "ROMANI"
GRC = "GREECE"
ALB = "ALBANI"
LUX = "LUXEMB"
PER = "PERSIA"
MAR = "MOROCC"
MEX = "MEXICO"
BRA = "BRAZIL"

MANUAL_SEATS_ERA3: list[dict[str, Any]] = [
    # ---------------- 德意志帝国 ----------------
    S("D_BERLIN", "柏林", "Berlin", "Berlin", DEU, "勃兰登堡", "Germany",
      note="1871 年成为帝国首都，1888 年后人口逾百万，是欧洲增长最快的工业都市。",
      development=88, production=62, manpower=44, terrain="plains", fort_level=2),
    S("D_BRANDENBURG", "勃兰登堡", "Brandenburg", "Brandenburg", DEU, "勃兰登堡", "Germany",
      note="易北河与奥得河之间的普鲁士核心领地，柏林环抱其中。",
      development=58, production=52, terrain="plains", fort_level=1),
    S("D_POMMERN", "波美拉尼亚", "Pomerania", "West Pomeranian", DEU, "波美拉尼亚", "Poland",
      note="波罗的海沿岸农业省，斯德丁为港口与造船中心；含梅克伦堡。",
      development=46, production=44, terrain="plains"),
    S("D_POSEN", "波森", "Posen", "Greater Poland", DEU, "波森", "Poland",
      note="1793 年并入普鲁士的波兰故地，德意志化政策与波兰民族运动在此交锋。",
      development=42, production=40, terrain="plains"),
    S("D_SCHLESIEN", "西里西亚", "Silesia", "Silesian", DEU, "西里西亚", "Poland",
      note="上西里西亚煤铁产区，1905 年已是帝国第二大工业地带。",
      development=64, production=78, manpower=52, terrain="hills", fort_level=1),
    S("D_OSTPREUSSEN", "普鲁士", "Prussia", "Warmian-Masurian", DEU, "普鲁士", "Poland",
      note="普鲁士公国故地（东普鲁士），柯尼斯堡为波罗的海要塞与谷物贸易港，霍亨索伦王朝的龙兴之地。",
      development=42, production=40, terrain="plains", fort_level=2),
    S("D_WESTPREUSSEN", "西普鲁士", "West Prussia", "Pomeranian", DEU, "西普鲁士", "Poland",
      note="但泽为波罗的海门户；1772 年第一次瓜分波兰后归属普鲁士。",
      development=46, production=44, terrain="plains"),
    S("D_SACHSEN", "萨克森", "Saxony", "Sachsen", DEU, "萨克森", "Germany",
      note="王国治所德累斯顿，纺织、机械与瓷器业发达；含图林根诸邦。",
      development=66, production=68, terrain="hills"),
    S("D_BAYERN", "巴伐利亚", "Bavaria", "Bayern", DEU, "巴伐利亚", "Germany",
      note="德意志帝国第二大邦国，慕尼黑为艺术之都，农业与啤酒业并盛。",
      development=60, production=56, terrain="plains"),
    S("D_WUERTTEMBERG", "符腾堡", "Württemberg", "Baden-Württemberg", DEU, "施瓦本", "Germany",
      note="内卡河流域的机械与精密制造业带，斯图加特为王国都城，博世与戴姆勒的工场在此兴起。",
      development=62, production=60, terrain="hills"),
    S("D_BADEN", "巴登", "Baden", "", DEU, "施瓦本", "Germany",
      note="莱茵河上游的大公国，曼海姆与卡尔斯鲁厄为铁路与机械工业城；巴登巴登为欧洲疗养胜地。",
      development=56, production=52, terrain="hills", lng=8.05, lat=48.05),
    S("D_HESSEN", "黑森", "Hesse", "Hessen", DEU, "黑森", "Germany",
      note="莱茵-美因河交汇处，法兰克福为帝国金融与铁路枢纽。",
      development=64, production=58, terrain="hills"),
    S("D_RHEINLAND", "莱茵兰", "Rhine Province", "Rheinland-Pfalz", DEU, "莱茵兰", "Germany",
      note="莱茵河中游的葡萄园、化工与航运，科布伦茨与美因茨为要塞与铁路枢纽。",
      development=64, production=62, terrain="hills", fort_level=1),
    S("D_WESTFALEN", "威斯特伐利亚", "Westphalia", "Nordrhein-Westfalen", DEU, "威斯特伐利亚", "Germany",
      note="鲁尔煤田造就帝国最强的重工业带，克虏伯与蒂森的高炉在此；多特蒙德为煤铁枢纽。",
      development=82, production=92, manpower=66, terrain="hills", fort_level=1),
    S("D_HANNOVER", "汉诺威", "Hanover", "Niedersachsen", DEU, "汉诺威", "Germany",
      note="北德平原的农业与石油产地；不来梅、汉堡两大自由市为海外贸易门户。",
      development=56, production=52, terrain="plains"),
    S("D_SCHLESWIG", "石勒苏益格-荷尔斯泰因", "Schleswig-Holstein", "Schleswig-Holstein", DEU, "石勒苏益格", "Germany",
      note="1864 年普丹战争夺取的两公国；基尔运河 1895 年通航，是帝国海军基地。",
      development=50, production=46, terrain="coast", fort_level=1),
    S("D_ELSASS", "阿尔萨斯", "Alsace", "Bas-Rhin", DEU, "阿尔萨斯", "France",
      note="1871 年普法战争后自法国割让，斯特拉斯堡为要塞与莱茵河航运枢纽；法语居民的政治诉求持续不断。",
      development=56, production=58, manpower=40, terrain="hills", fort_level=2),
    S("D_LOTHRINGEN", "洛林", "Lorraine", "Moselle", DEU, "洛林", "France",
      note="1871 年割让的德语区（梅斯一带），洛林铁矿与钢铁业是帝国军备的原料基地。",
      development=52, production=66, manpower=38, terrain="hills", fort_level=2),

    # ---------------- 奥匈帝国：奥地利部分 ----------------
    S("A_WIEN", "维也纳", "Vienna", "Wien", AUT, "奥地利", "Austria",
      note="哈布斯堡双元帝国的首都，1905 年人口逾 190 万，音乐、医学与咖啡馆之都。",
      development=86, production=58, manpower=48, terrain="plains", fort_level=2),
    S("A_NIEDEROEST", "下奥地利", "Lower Austria", "Niederösterreich", AUT, "奥地利", "Austria",
      note="多瑙河畔的帝国核心，维也纳盆地四周为阿尔卑斯前山。",
      development=54, production=50, terrain="plains"),
    S("A_OBEROEST", "上奥地利", "Upper Austria", "Oberösterreich", AUT, "奥地利", "Austria",
      note="林茨为多瑙河航运与钢铁中心，盐与铁矿自中世纪即已开采。",
      development=50, production=48, terrain="hills"),
    S("A_SALZBURG", "萨尔茨堡", "Salzburg", "Salzburg", AUT, "阿尔卑斯", "Austria",
      note="阿尔卑斯北麓的盐业与朝圣之城，莫扎特故乡。",
      development=44, production=36, terrain="mountains"),
    S("A_TIROL", "蒂罗尔", "Tyrol", "Tirol", AUT, "阿尔卑斯", "Austria",
      note="因斯布鲁克扼守布伦纳山口，是维也纳通往意大利的战略走廊。",
      development=42, production=34, terrain="mountains", fort_level=1),
    S("A_KAERNTEN", "克恩滕", "Carinthia", "Kärnten", AUT, "阿尔卑斯", "Austria",
      note="东阿尔卑斯山间盆地，铅锌矿与林业为支柱。",
      development=40, production=36, terrain="mountains"),
    S("A_STEIERMARK", "施泰尔马克", "Styria", "Steiermark", AUT, "阿尔卑斯", "Austria",
      note="格拉茨为东南前线重镇，铁矿石与林业支撑地方工业。",
      development=44, production=44, terrain="hills"),
    S("A_BOEHMEN", "波希米亚", "Bohemia", "Středočeský", AUT, "波希米亚", "Czech Republic",
      note="帝国工业心脏：布拉格、皮尔森与北波希米亚褐煤带贡献了奥匈近半工业产值。",
      development=70, production=76, manpower=58, terrain="hills"),
    S("A_MAEHREN", "摩拉维亚", "Moravia", "Jihomoravský", AUT, "摩拉维亚", "Czech Republic",
      note="布尔诺的纺织与机械工业，斯拉夫民族运动在此尤为活跃。",
      development=58, production=62, terrain="hills"),
    S("A_GALIZIEN", "加利西亚", "Galicia", "Lesser Poland", AUT, "加利西亚", "Poland",
      note="1772 年自波兰瓜分所得，人口稠密而贫困，克拉科夫为文化中心；东部为鲁塞尼亚人聚居区。",
      development=32, production=30, manpower=46, terrain="plains"),
    S("A_DALMATIEN", "达尔马提亚", "Dalmatia", "Splitsko-Dalmatinska", AUT, "达尔马提亚", "Croatia",
      note="亚得里亚海东岸狭长地带，斯普利特与杜布罗夫尼克为港；帝国海军基地在普拉。",
      development=30, production=26, terrain="coast"),
    S("A_BOSNIEN", "波斯尼亚-黑塞哥维那", "Bosnia and Herzegovina", "Sarajevo", AUT, "波斯尼亚", "Bosnia and Herzegovina",
      note="1878 年奥匈占领、1908 年正式吞并；萨拉热窝是多民族交汇点。",
      development=28, production=26, terrain="mountains", fort_level=1),

    # ---------------- 奥匈帝国：匈牙利部分 ----------------
    S("H_BUDAPEST", "布达佩斯", "Budapest", "Budapest", AUT, "匈牙利王国", "Hungary",
      note="1873 年布达与佩斯合并，是多瑙河上的第二都城，面粉与机械工业兴盛。",
      development=74, production=60, manpower=46, terrain="plains", fort_level=1),
    S("H_TISZA", "蒂萨河畔", "Tisza", "Bács-Kiskun", AUT, "匈牙利王国", "Hungary",
      note="匈牙利大平原的谷物与牲畜产区，塞格德为蒂萨河航运中心。",
      development=44, production=54, terrain="plains"),
    S("H_DONAU", "外多瑙", "Transdanubia", "Gyor-Moson-Sopron", AUT, "匈牙利王国", "Hungary",
      note="多瑙河以西的农业与葡萄酒产区，杰尔为机车与纺织工业城。",
      development=44, production=40, terrain="hills"),
    S("H_SLOWAKEI", "斯洛伐克", "Slovakia", "Bratislavský", AUT, "匈牙利王国", "Slovakia",
      note="上匈牙利高地，布拉迪斯拉发为多瑙河港；斯洛伐克民族运动在 19 世纪兴起。",
      development=38, production=40, terrain="hills"),
    S("H_SIEBENBUERGEN", "特兰西瓦尼亚", "Transylvania", "Cluj", AUT, "匈牙利王国", "Romania",
      note="匈牙利王冠领地的东部高原，罗马尼亚族占多数，匈牙利贵族与塞克勒人杂居。",
      development=32, production=32, terrain="mountains"),
    S("H_KROATIEN", "克罗地亚-斯拉沃尼亚", "Croatia-Slavonia", "Grad Zagreb", AUT, "匈牙利王国", "Croatia",
      note="1868 年克罗地亚-匈牙利折衷方案后的自治王国，萨格勒布为都会。",
      development=40, production=36, terrain="hills"),
    S("H_BANAT", "巴纳特", "Banat", "Timiş", AUT, "匈牙利王国", "Romania",
      note="蒂萨河以东、多瑙河以北的富庶农业区， Temesvár（蒂米什瓦拉）为铁路与面粉工业城。",
      development=34, production=38, terrain="plains"),
    S("H_KARPATEN", "喀尔巴阡鲁塞尼亚", "Carpathian Ruthenia", "Transcarpathia", AUT, "匈牙利王国", "Ukraine",
      note="匈牙利东北角的山地边区，鲁塞尼亚（罗辛）农民以林业与畜牧为生。",
      development=22, production=20, terrain="mountains"),

    # ---------------- 奥斯曼帝国（1914 年边界） ----------------
    S("O_ISTANBUL", "君士坦丁堡", "Constantinople", "Istanbul", OTT, "鲁米利亚", "Turkey",
      note="奥斯曼帝国首都，博斯普鲁斯海峡扼黑海出口；1908 年青年土耳其党人在此发动革命。",
      development=70, production=52, manpower=44, terrain="coast", fort_level=3),
    S("O_IZMIR", "伊兹密尔", "Smyrna", "Izmir", OTT, "安纳托利亚", "Turkey",
      note="爱琴海东岸的最大港口，希腊人与亚美尼亚人经营烟草、无花果与地毯贸易。",
      development=52, production=48, terrain="coast"),
    S("O_ANKARA", "安卡拉", "Ankara", "Ankara", OTT, "安纳托利亚", "Turkey",
      note="安纳托利亚高原中部的谷物集散地，1905 年仍只是铁路沿线的地方城市。",
      development=32, production=28, terrain="plains"),
    S("O_KONYA", "科尼亚", "Konya", "Konya", OTT, "安纳托利亚", "Turkey",
      note="塞尔柱旧都，高原农业与伊斯兰学术中心；巴格达铁路 1904 年通抵此地。",
      development=26, production=26, terrain="plains"),
    S("O_ERZURUM", "埃尔祖鲁姆", "Erzurum", "Erzurum", OTT, "亚美尼亚高地", "Turkey",
      note="东部高原的军事要塞，扼守通往高加索的门户。",
      development=22, production=20, terrain="mountains", fort_level=2),
    S("O_TRABZON", "特拉布宗", "Trebizond", "Trabzon", OTT, "黑海沿岸", "Turkey",
      note="黑海东南岸港口，与俄国高加索的转口贸易繁忙。",
      development=32, production=28, terrain="coast"),
    S("O_ADANA", "阿达纳", "Adana", "Adana", OTT, "奇里乞亚", "Turkey",
      note="奇里乞亚平原的棉花产区，巴格达铁路在此穿越托罗斯山。",
      development=34, production=34, terrain="plains"),
    S("O_ALEPPO", "阿勒颇", "Aleppo", "Aleppo", OTT, "叙利亚", "Syria",
      note="黎凡特内陆的贸易枢纽，丝织与棉纺业面向安纳托利亚与美索不达米亚。",
      development=36, production=34, terrain="plains"),
    S("O_DAMASCUS", "大马士革", "Damascus", "Damascus", OTT, "叙利亚", "Syria",
      note="叙利亚行省首府，汉志铁路 1908 年通车后成为朝觐与商贸中转站。",
      development=34, production=30, terrain="plains"),
    S("O_BEIRUT", "贝鲁特", "Beirut", "Beirut", OTT, "黎巴嫩", "Lebanon",
      note="地中海东岸港口，叙利亚沿岸的丝绸出口与传教士学校集中地。",
      development=32, production=26, terrain="coast"),
    S("O_BAGHDAD", "巴格达", "Baghdad", "Baghdad", OTT, "美索不达米亚", "Iraq",
      note="巴格达铁路的南端终点，底格里斯河航运与枣椰贸易重镇。",
      development=28, production=26, terrain="plains"),
    S("O_BASRA", "巴士拉", "Basra", "Al-Basrah", OTT, "美索不达米亚", "Iraq",
      note="波斯湾头的河港，英印商人在此经营航运与石油勘探。",
      development=26, production=24, terrain="swamp"),
    S("O_HIJAZ", "汉志", "Hejaz", "Makkah", OTT, "汉志", "Saudi Arabia",
      note="麦加与麦地那所在，汉志铁路自大马士革通抵麦地那；1916 年阿拉伯起义爆发地。",
      development=20, production=16, terrain="desert"),

    # ---------------- 大清帝国 ----------------
    S("C_ZHILI", "直隶", "Zhili", "Hebei", QNG, "华北", "China",
      note="京畿直隶，天津为北洋通商口岸与铁路枢纽；1900 年庚子之役后驻有列强军队。",
      development=48, production=46, manpower=56, terrain="plains"),
    S("C_SHANDONG", "山东", "Shandong", "Shandong", QNG, "华北", "China",
      note="济南、烟台与青岛并立，德国租借胶州湾后在此修筑胶济铁路。",
      development=48, production=46, terrain="plains"),
    S("C_SHANXI", "山西", "Shanxi", "Shanxi", QNG, "华北", "China",
      note="太行山中的煤铁之乡，票号（山西钱庄）网络曾执全国金融牛耳。",
      development=36, production=52, terrain="hills"),
    S("C_HENAN", "河南", "Henan", "Henan", QNG, "中原", "China",
      note="黄河中下游农业核心，京汉铁路纵贯；1905 年仍以小麦与棉花输出为主。",
      development=40, production=40, terrain="plains"),
    S("C_SHAANXI", "陕西", "Shaanxi", "Shaanxi", QNG, "西北", "China",
      note="关中平原与西安旧都，1900 年慈禧西狩驻跸于此。",
      development=28, production=26, terrain="hills"),
    S("C_GANSU", "甘肃", "Gansu", "Gansu", QNG, "西北", "China",
      note="河西走廊要冲，兰州为皮毛与茶叶转口枢纽；含青海办事大臣辖区。",
      development=20, production=18, terrain="desert"),
    S("C_JIANGSU", "江苏", "Jiangsu", "Jiangsu", QNG, "江南", "China",
      note="两江总督驻地，上海租界已成远东金融与纺织中心；漕运与盐业富甲天下。",
      development=64, production=68, manpower=58, terrain="plains"),
    S("C_ANHUI", "安徽", "Anhui", "Anhui", QNG, "江南", "China",
      note="江淮之间的稻米与茶叶产区，芜湖为米市。",
      development=38, production=38, terrain="plains"),
    S("C_ZHEJIANG", "浙江", "Zhejiang", "Zhejiang", QNG, "江南", "China",
      note="杭州、宁波为丝茶出口口岸，钱塘江流域商业资本活跃。",
      development=52, production=50, terrain="hills"),
    S("C_JIANGXI", "江西", "Jiangxi", "Jiangxi", QNG, "江南", "China",
      note="景德镇瓷器与鄱阳湖稻米，赣江为南北货运通道。",
      development=36, production=40, terrain="hills"),
    S("C_FUJIAN", "福建", "Fujian", "Fujian", QNG, "华南", "China",
      note="福州、厦门为通商口岸，闽南华侨汇款滋养地方。",
      development=38, production=34, terrain="mountains"),
    S("C_HUBEI", "湖北", "Hubei", "Hubei", QNG, "华中", "China",
      note="武汉三镇为长江中游枢纽，汉阳铁厂与湖北枪炮厂是洋务运动遗产。",
      development=46, production=48, terrain="plains"),
    S("C_HUNAN", "湖南", "Hunan", "Hunan", QNG, "华中", "China",
      note="湘江流域稻米与锑矿，长沙为维新运动重镇。",
      development=36, production=34, terrain="hills"),
    S("C_GUANGDONG", "广东", "Guangdong", "Guangdong", QNG, "华南", "China",
      note="广州十三行旧地与香港转口贸易圈；1905 年粤汉铁路尚在修筑。",
      development=54, production=50, manpower=48, terrain="coast"),
    S("C_GUANGXI", "广西", "Guangxi", "Guangxi", QNG, "华南", "China",
      note="西江上游的边陲省份，1905 年仍以农业与土司地区为主。",
      development=26, production=24, terrain="hills"),
    S("C_SICHUAN", "四川", "Sichuan", "Sichuan", QNG, "西南", "China",
      note="成都平原与重庆开埠后的长江上游贸易，井盐与丝绸为大宗。",
      development=44, production=42, terrain="hills"),
    S("C_YUNNAN", "云南", "Yunnan", "Yunnan", QNG, "西南", "China",
      note="滇越铁路 1910 年通车前的马帮商道，个旧锡矿为财政命脉。",
      development=24, production=24, terrain="mountains"),
    S("C_GUIZHOU", "贵州", "Guizhou", "Guizhou", QNG, "西南", "China",
      note="云贵高原东缘的山地省份，交通闭塞、以鸦片与木材为输出。",
      development=18, production=16, terrain="mountains"),
    S("C_FENGTIAN", "奉天", "Fengtian", "Liaoning", QNG, "东北", "China",
      note="盛京将军辖区，1905 年日俄战争后日本势力渗入南满铁路沿线。",
      development=34, production=42, terrain="plains"),
    S("C_JILIN", "吉林", "Jilin", "Jilin", QNG, "东北", "China",
      note="松花江流域的旗地与移民垦区，长春为中东铁路枢纽。",
      development=28, production=32, terrain="forest"),
    S("C_HEILONGJIANG", "黑龙江", "Heilongjiang", "Heilongjiang", QNG, "东北", "China",
      note="中东铁路沿线的新垦区，哈尔滨因俄国侨民而迅速崛起。",
      development=24, production=28, terrain="forest"),
    S("C_XINJIANG", "新疆", "Xinjiang", "Xinjiang", QNG, "西北", "China",
      note="1884 年建省后的西北边陲，喀什与伊犁为对俄贸易口岸。",
      development=14, production=12, terrain="desert"),
    S("C_XIZANG", "西藏", "Tibet", "Xizang", QNG, "西藏", "China",
      note="拉萨为政教中心，1904 年英军远征后开亚东商埠；高寒牧业为主。",
      development=8, production=6, terrain="mountains"),

    # ---------------- 大日本帝国 ----------------
    S("J_KANTO", "关东", "Kanto", "Tokyo", JPN, "本州", "Japan",
      note="东京为帝国首都，京滨工业带集中造船、纺织与军工。",
      development=68, production=62, manpower=52, terrain="plains"),
    S("J_CHUBU", "中部", "Chubu", "Aichi", JPN, "本州", "Japan",
      note="名古屋与丰田式的纺织机械业，木曾川水力发电初兴。",
      development=50, production=56, terrain="hills"),
    S("J_KANSAI", "关西", "Kansai", "Ōsaka", JPN, "本州", "Japan",
      note="大阪为「东洋曼彻斯特」，阪神工业带与神户港支撑出口。",
      development=58, production=62, terrain="coast"),
    S("J_CHUGOKU", "中国四国", "Chugoku-Shikoku", "Hiroshima", JPN, "本州", "Japan",
      note="濑户内海沿岸的造船与盐业，吴海军工厂为帝国海军核心。",
      development=42, production=46, terrain="coast"),
    S("J_KYUSHU", "九州", "Kyushu", "Fukuoka", JPN, "九州", "Japan",
      note="八幡制铁所 1901 年投产，筑丰煤田支撑北九州重工业。",
      development=44, production=52, terrain="hills"),
    S("J_TOHOKU", "东北", "Tohoku", "Miyagi", JPN, "本州", "Japan",
      note="本州北部的稻米与养蚕区，仙台为旧伊达藩城下町。",
      development=32, production=30, terrain="hills"),
    S("J_HOKKAIDO", "北海道", "Hokkaido", "Hokkaidō", JPN, "北海道", "Japan",
      note="1869 年设开拓使后的移民垦殖地，煤矿、渔业与乳业为支柱。",
      development=26, production=28, terrain="forest"),
    S("J_TAIWAN", "台湾", "Taiwan", "Taipei City", JPN, "台湾", "Taiwan",
      note="1895 年《马关条约》割让，总督府推行糖业与樟脑专卖。",
      development=32, production=40, terrain="hills", is_colonial=True, colonial_owner="JPN"),
    S("J_CHOSEN", "朝鲜", "Choson", "Gyeonggi", JPN, "朝鲜", "South Korea",
      note="1910 年《日韩合并条约》后成为殖民地，京畿道设朝鲜总督府。",
      development=28, production=32, terrain="hills", is_colonial=True, colonial_owner="JPN"),

    # ---------------- 大英帝国 ----------------
    S("G_LONDON", "伦敦", "London", "Westminster", GBR, "英格兰", "United Kingdom",
      note="世界金融与航运中心，泰晤士河畔的码头区吞吐全球贸易。",
      development=94, production=70, manpower=50, terrain="plains", fort_level=2),
    S("G_LANCASHIRE", "兰开夏", "Lancashire", "Lancashire", GBR, "英格兰", "United Kingdom",
      note="曼彻斯特与利物浦构成的棉纺与航运心脏，19 世纪「世界工厂」核心。",
      development=78, production=86, terrain="hills"),
    S("G_YORKSHIRE", "约克", "Yorkshire", "Leeds", GBR, "英格兰", "United Kingdom",
      note="利兹与布拉德福德的毛纺业，煤田与铁路机车制造并盛。",
      development=66, production=76, terrain="hills"),
    S("G_MIDLANDS", "米德兰兹", "Midlands", "Birmingham", GBR, "英格兰", "United Kingdom",
      note="伯明翰的金属加工与「黑乡」煤铁，是英国制造业腹地。",
      development=64, production=78, terrain="hills"),
    S("G_SCOTLAND", "苏格兰", "Scotland", "Highland", GBR, "苏格兰", "United Kingdom",
      note="克莱德河畔的造船业世界第一，格拉斯哥为帝国第二大城市。",
      development=56, production=58, terrain="mountains"),
    S("G_IRELAND", "爱尔兰", "Ireland", "Dublin", GBR, "爱尔兰", "Ireland",
      note="1801 年并入联合王国；都柏林为工商业中心，土地问题与自治运动持续发酵。",
      development=34, production=32, terrain="plains"),
    S("G_WALES", "威尔士", "Wales", "Cardiff", GBR, "威尔士", "United Kingdom",
      note="南威尔士煤田与加的夫港输出全球最多的煤炭。",
      development=48, production=56, terrain="hills"),

    # ---------------- 法兰西第三共和国 ----------------
    S("F_PARIS", "巴黎", "Paris", "Paris", FRA, "法兰西岛", "France",
      note="塞纳河畔的首都与时尚、金融中心，1900 年世界博览会接待五千万人次。",
      development=88, production=62, manpower=46, terrain="plains", fort_level=2),
    S("F_NORMANDIE", "诺曼底", "Normandy", "Seine-Maritime", FRA, "诺曼底", "France",
      note="鲁昂与勒阿弗尔的棉纺与跨大西洋航运。",
      development=58, production=54, terrain="coast"),
    S("F_BRETAGNE", "布列塔尼", "Brittany", "Finistère", FRA, "布列塔尼", "France",
      note="半岛渔港与农牧区，布雷斯特为海军基地。",
      development=40, production=38, terrain="coast"),
    S("F_AQUITAINE", "阿基坦", "Aquitaine", "Gironde", FRA, "阿基坦", "France",
      note="波尔多的葡萄酒贸易与加龙河航运。",
      development=46, production=44, terrain="plains"),
    S("F_LANGUEDOC", "南部-比利牛斯", "Midi-Pyrenees", "Haute-Garonne", FRA, "南部", "France",
      note="图卢兹的航空与化工萌芽，南运河连接地中海与大西洋。",
      development=42, production=38, terrain="plains"),
    S("F_PROVENCE", "普罗旺斯", "Provence", "Bouches-du-Rhône", FRA, "普罗旺斯", "France",
      note="马赛为地中海最大商港，罗讷河三角洲的工业与港口相连。",
      development=50, production=48, terrain="coast"),
    S("F_RHONE", "罗讷-阿尔卑斯", "Rhone-Alpes", "Rhône", FRA, "罗讷", "France",
      note="里昂的丝绸与化工，水力发电与机械制造兴起。",
      development=56, production=58, terrain="hills"),
    S("F_BOURGOGNE", "勃艮第", "Burgundy", "Côte-d'Or", FRA, "勃艮第", "France",
      note="第戎为葡萄酒与铁路枢纽，索恩河连接北部与地中海。",
      development=42, production=40, terrain="hills"),
    S("F_CHAMPAGNE", "香槟", "Champagne", "Marne", FRA, "香槟", "France",
      note="兰斯的羊毛纺织与香槟酒业，1914 年成为西线战场。",
      development=44, production=42, terrain="plains"),
    S("F_NORD", "北方", "Nord", "Nord", FRA, "北方", "France",
      note="里尔-鲁贝工业区，煤田与纺织业密集，是法国工业化程度最高之地。",
      development=72, production=80, terrain="plains"),
    S("F_LOIRE", "卢瓦尔", "Loire", "Loire-Atlantique", FRA, "卢瓦尔", "France",
      note="南特与圣纳泽尔的造船与航运，卢瓦尔河谷农业富庶。",
      development=46, production=46, terrain="coast"),

    # ---------------- 意大利王国 ----------------
    S("I_PIEMONTE", "皮埃蒙特", "Piedmont", "Turin", ITA, "皮埃蒙特", "Italy",
      note="都灵为统一运动的旧都与菲亚特前身的机械工业所在地。",
      development=52, production=56, terrain="plains"),
    S("I_LOMBARDIA", "伦巴第", "Lombardy", "Milano", ITA, "伦巴第", "Italy",
      note="米兰为金融与纺织、机械工业中心，波河平原灌溉农业发达。",
      development=66, production=74, terrain="plains"),
    S("I_VENETO", "威尼托", "Veneto", "Venezia", ITA, "威尼托", "Italy",
      note="威尼斯港与波河三角洲农业，帕多瓦、维罗纳为铁路节点。",
      development=48, production=48, terrain="coast"),
    S("I_EMILIA", "艾米利亚", "Emilia", "Bologna", ITA, "艾米利亚", "Italy",
      note="博洛尼亚与帕尔马的食品机械与农业合作社传统。",
      development=46, production=48, terrain="plains"),
    S("I_TOSCANA", "托斯卡纳", "Tuscany", "Firenze", ITA, "托斯卡纳", "Italy",
      note="佛罗伦萨与里窝那的航运，埃尔特铁矿与大理石开采。",
      development=44, production=40, terrain="hills"),
    S("I_LAZIO", "拉齐奥", "Lazio", "Roma", ITA, "拉齐奥", "Italy",
      note="罗马为首都与天主教中枢，政府机关与旅游业支撑城市经济。",
      development=46, production=38, terrain="hills"),
    S("I_NAPOLI", "那不勒斯", "Naples", "Napoli", ITA, "南方", "Italy",
      note="南意大利最大港口，1904 年伊尔瓦钢铁厂在此设厂。",
      development=38, production=36, terrain="coast"),
    S("I_SICILIA", "西西里", "Sicily", "Palermo", ITA, "西西里", "Italy",
      note="柑橘与硫磺出口，巴勒莫与墨西拿为港口；1908 年墨西拿地震重创。",
      development=30, production=28, terrain="coast"),
    S("I_SARDEGNA", "撒丁", "Sardinia", "Cagliari", ITA, "撒丁", "Italy",
      note="伊格莱西亚斯铅锌矿与牧业，卡利亚里为海军基地。",
      development=24, production=22, terrain="hills"),

    # ---------------- 伊比利亚 ----------------
    S("E_MADRID", "马德里", "Madrid", "Madrid", ESP, "卡斯蒂利亚", "Spain",
      note="西班牙王国首都，政府与金融集中于中央高原。",
      development=46, production=34, terrain="plains"),
    S("E_CATALUNA", "加泰罗尼亚", "Catalonia", "Barcelona", ESP, "加泰罗尼亚", "Spain",
      note="巴塞罗那的纺织业与工会运动，是西班牙工业化程度最高的地区。",
      development=58, production=64, terrain="coast"),
    S("E_ANDALUCIA", "安达卢西亚", "Andalusia", "Sevilla", ESP, "安达卢西亚", "Spain",
      note="瓜达尔基维尔河谷的橄榄与葡萄酒，里奥廷托矿区的英国资本。",
      development=32, production=30, terrain="plains"),
    S("E_EUSKADI", "巴斯克", "Basque Country", "Bizkaia", ESP, "巴斯克", "Spain",
      note="毕尔巴鄂的铁矿与高炉，是西班牙钢铁工业的发源地。",
      development=48, production=60, terrain="hills"),
    S("E_GALICIA", "加利西亚", "Galicia", "La Coruña", ESP, "加利西亚", "Spain",
      note="西北角的渔港与农牧区，海外移民汇款回流。",
      development=26, production=24, terrain="coast"),
    S("E_VALENCIA", "瓦伦西亚", "Valencia", "Valencia", ESP, "瓦伦西亚", "Spain",
      note="柑橘与稻米产区，瓦伦西亚港输出葡萄酒与干果。",
      development=36, production=34, terrain="coast"),
    S("E_CASTILLA", "卡斯蒂利亚-莱昂", "Castile and Leon", "Valladolid", ESP, "卡斯蒂利亚", "Spain",
      note="杜罗河畔的小麦产区，铁路枢纽巴利亚多利德。",
      development=28, production=26, terrain="plains"),
    S("E_MELILLA", "梅利利亚", "Melilla", "Melilla", ESP, "西属摩洛哥", "Spain",
      note="西班牙在摩洛哥北部的势力范围（1912 年保护国前身），梅利利亚为地中海要塞与铁矿出口港。",
      development=18, production=16, terrain="coast", is_colonial=True, colonial_owner="SPAIN"),
    S("P_LISBOA", "里斯本", "Lisbon", "Lisboa", PRT, "葡萄牙", "Portugal",
      note="葡萄牙首都与帝国航线起点，塔霍河口为天然良港。",
      development=40, production=32, terrain="coast"),
    S("P_PORTO", "波尔图", "Porto", "Porto", PRT, "葡萄牙", "Portugal",
      note="杜罗河口的波特酒贸易与纺织业。",
      development=36, production=34, terrain="coast"),
    S("P_ALENTEJO", "阿连特茹", "Alentejo", "Évora", PRT, "葡萄牙", "Portugal",
      note="南部的软木橡树与小麦大庄园。",
      development=22, production=20, terrain="plains"),

    # ---------------- 低地国家 / 瑞士 / 北欧 ----------------
    S("N_HOLLAND", "荷兰", "Holland", "Noord-Holland", NLD, "荷兰", "Netherlands",
      note="阿姆斯特丹的航运、银行与殖民地贸易，鹿特丹为莱茵河出海口。",
      development=70, production=62, terrain="coast"),
    S("N_BRABANT", "布拉班特", "Brabant", "Noord-Brabant", NLD, "荷兰", "Netherlands",
      note="南部天主教省份的纺织与农业，埃因霍温的灯泡业初起。",
      development=54, production=50, terrain="plains"),
    S("B_VLAANDEREN", "弗兰德斯", "Flanders", "East Flanders", BEL, "佛兰德", "Belgium",
      note="根特与安特卫普的棉纺与港口，安特卫普为世界钻石中心。",
      development=64, production=66, terrain="plains"),
    S("B_WALLONIE", "瓦隆", "Wallonia", "Hainaut", BEL, "瓦隆", "Belgium",
      note="桑布尔-默兹河谷的煤铁带，19 世纪欧洲大陆最早的工业化地区之一。",
      development=60, production=72, terrain="hills"),
    S("W_ZUERICH", "苏黎世", "Zurich", "Zürich", SWI, "瑞士", "Switzerland",
      note="瑞士的银行与机械制造中心，铁路网枢纽。",
      development=62, production=56, terrain="hills"),
    S("W_BERN", "伯尔尼", "Bern", "Bern", SWI, "瑞士", "Switzerland",
      note="联邦首都与钟表业发源地，侏罗山谷的精密制造。",
      development=54, production=52, terrain="mountains"),
    S("W_TICINO", "提契诺", "Ticino", "Ticino", SWI, "瑞士", "Switzerland",
      note="阿尔卑斯南麓的意大利语州，圣哥达隧道 1882 年通车。",
      development=40, production=36, terrain="mountains"),
    S("V_STOCKHOLM", "斯德哥尔摩", "Stockholm", "Stockholm", SWE, "瑞典", "Sweden",
      note="瑞典首都与波罗的海航运中心，钢铁与造船业兴起。",
      development=56, production=50, terrain="coast"),
    S("V_GOTEBORG", "哥德堡", "Gothenburg", "Västra Götaland", SWE, "瑞典", "Sweden",
      note="西海岸港口与 SKF 轴承、沃尔沃前身的机械工业。",
      development=50, production=54, terrain="coast"),
    S("V_NORRLAND", "诺尔兰", "Norrland", "Norrbotten", SWE, "瑞典", "Sweden",
      note="北部的铁矿与林业，基律纳铁矿经铁路运往不冻港吕勒奥。",
      development=30, production=36, terrain="forest"),
    S("Y_OSLO", "奥斯陆", "Oslo", "Oslo", NOR, "挪威", "Norway",
      note="挪威首都，航运与造船业面向北海与远洋。",
      development=44, production=40, terrain="coast"),
    S("Y_TROMS", "特罗姆斯", "Troms", "Troms", NOR, "挪威", "Norway",
      note="北极圈内的渔业与捕鲸港，特罗姆瑟为极地探险基地。",
      development=22, production=22, terrain="coast"),
    S("K_SJAELLAND", "西兰", "Zealand", "Hovedstaden", DEN, "丹麦", "Denmark",
      note="哥本哈根为丹麦首都与波罗的海门户，乳业合作社经济发达。",
      development=56, production=48, terrain="coast"),
    S("K_JYLLAND", "日德兰", "Jutland", "Midtjylland", DEN, "丹麦", "Denmark",
      note="半岛的农业与畜牧业，埃斯比约港面向北海。",
      development=46, production=42, terrain="plains"),

    # ---------------- 巴尔干 ----------------
    S("R_BEOGRAD", "贝尔格莱德", "Belgrade", "Grad Beograd", SRB, "塞尔维亚", "Republic of Serbia",
      note="塞尔维亚王国首都，多瑙河与萨瓦河交汇的要塞城。",
      development=30, production=26, terrain="plains", fort_level=2),
    S("R_NIS", "尼什", "Nis", "Nišavski", SRB, "塞尔维亚", "Republic of Serbia",
      note="摩拉瓦河谷的铁路与军事重镇，通往萨洛尼卡的要道。",
      development=24, production=22, terrain="hills"),
    S("M_PODGORICA", "黑山", "Montenegro", "Podgorica", MNT, "黑山", "Montenegro",
      note="1878 年柏林会议承认独立的山地小国，采蒂涅为旧都。",
      development=18, production=16, terrain="mountains"),
    S("U_SOFIA", "索菲亚", "Sofia", "Sofia", BGR, "保加利亚", "Bulgaria",
      note="1878 年自治、1908 年独立的保加利亚首都。",
      development=30, production=26, terrain="plains"),
    S("U_PLOVDIV", "普罗夫迪夫", "Plovdiv", "Plovdiv", BGR, "保加利亚", "Bulgaria",
      note="马里查河谷的烟草与玫瑰油产区，东鲁米利亚旧都。",
      development=26, production=26, terrain="plains"),
    S("T_BUCURESTI", "布加勒斯特", "Bucharest", "Bucharest", ROM, "罗马尼亚", "Romania",
      note="瓦拉几亚平原上的「小巴黎」，1905 年油田开始工业化开采。",
      development=32, production=28, terrain="plains"),
    S("T_MOLDOVA", "摩尔达维亚", "Moldavia", "Iasi", ROM, "摩尔达维亚", "Romania",
      note="普鲁特河以东的旧公国核心，雅西为文化中心。",
      development=22, production=22, terrain="plains"),
    S("X_ATTIKI", "阿提卡", "Attica", "Attiki", GRC, "希腊", "Greece",
      note="雅典为王国首都，1896 年首届现代奥运会在此举行。",
      development=36, production=30, terrain="coast"),
    S("X_MAKEDONIA", "马其顿", "Macedonia", "Kentriki Makedonia", GRC, "希腊", "Greece",
      note="1913 年巴尔干战争后自奥斯曼夺取，萨洛尼卡为爱琴海大港。",
      development=28, production=26, terrain="coast"),
    S("L_TIRANA", "地拉那", "Tirana", "Tiranë", ALB, "阿尔巴尼亚", "Albania",
      note="1912 年宣布独立的阿尔巴尼亚，山地农牧与地方部族政治为主。",
      development=16, production=14, terrain="mountains"),
    S("Z_LUXEMBOURG", "卢森堡", "Luxembourg", "Luxembourg", LUX, "卢森堡", "Luxembourg",
      note="1839 年伦敦条约后的中立大公国，铁矿与钢铁业依托洛林矿区。",
      development=48, production=56, terrain="hills"),

    # ---------------- 波斯 / 摩洛哥 ----------------
    S("P_TEHRAN", "德黑兰", "Tehran", "Tehran", PER, "波斯", "Iran",
      note="卡扎尔王朝首都，1907 年英俄协定划分势力范围。",
      development=30, production=24, terrain="plains"),
    S("P_TABRIZ", "大不里士", "Tabriz", "East Azarbaijan", PER, "波斯", "Iran",
      note="西北重镇，通往俄国高加索的贸易门户。",
      development=26, production=22, terrain="hills"),
    S("P_ISFAHAN", "伊斯法罕", "Isfahan", "Esfahan", PER, "波斯", "Iran",
      note="萨法维旧都，纺织与桥梁水利工程仍在。",
      development=24, production=22, terrain="plains"),
    S("P_FARS", "法尔斯", "Fars", "Fars", PER, "波斯", "Iran",
      note="设拉子与波斯波利斯所在，1908 年马斯贾德苏莱曼油田出油。",
      development=22, production=20, terrain="desert"),
    S("P_KHORASAN", "呼罗珊", "Khorasan", "Razavi Khorasan", PER, "波斯", "Iran",
      note="马什哈德为什叶派朝圣地，与俄属中亚接壤。",
      development=20, production=18, terrain="desert"),
    S("O_FES", "非斯", "Fez", "Fès - Boulemane", MAR, "摩洛哥", "Morocco",
      note="摩洛哥古都，1905 年法国势力已渗入；皮革与手工业发达。",
      development=22, production=20, terrain="hills"),
    S("O_MARRAKECH", "马拉喀什", "Marrakesh", "Marrakech - Tensift - Al Haouz", MAR, "摩洛哥", "Morocco",
      note="南部商道枢纽，阿特拉斯山地的柏柏尔部落地区。",
      development=20, production=18, terrain="plains"),
    S("O_RABAT", "拉巴特", "Rabat", "Rabat - Salé - Zemmour - Zaer", MAR, "摩洛哥", "Morocco",
      note="大西洋岸的苏丹驻地，1912 年成为法属保护地首府。",
      development=22, production=18, terrain="coast"),
    S("O_TANGER", "丹吉尔", "Tangier", "Tanger - Tétouan", MAR, "摩洛哥", "Morocco",
      note="直布罗陀海峡南岸的国际共管港，走私与外交活动频繁。",
      development=24, production=20, terrain="coast"),

    # ---------------- 美洲 ----------------
    S("Q_MEXICO", "墨西哥城", "Mexico City", "Distrito Federal", MEX, "墨西哥", "Mexico",
      note="迪亚斯统治下的波菲里奥时代，铁路与外资矿业主导。",
      development=34, production=30, terrain="plains"),
    S("Q_NUEVOLEON", "新莱昂", "Nuevo Leon", "Nuevo León", MEX, "墨西哥", "Mexico",
      note="蒙特雷的钢铁与酿造业，北部工业中心。",
      development=30, production=34, terrain="hills"),
    S("Q_JALISCO", "哈利斯科", "Jalisco", "Jalisco", MEX, "墨西哥", "Mexico",
      note="瓜达拉哈拉的农业与纺织业，龙舌兰酒产区。",
      development=26, production=24, terrain="hills"),
    S("Q_VERACRUZ", "韦拉克鲁斯", "Veracruz", "Veracruz", MEX, "墨西哥", "Mexico",
      note="墨西哥湾主港，石油与咖啡出口。",
      development=28, production=30, terrain="coast"),
    S("Q_YUCATAN", "尤卡坦", "Yucatan", "Yucatán", MEX, "墨西哥", "Mexico",
      note="剑麻（龙舌兰纤维）单一出口经济，玛雅人聚居。",
      development=20, production=22, terrain="swamp"),
    S("B_RIO", "里约热内卢", "Rio de Janeiro", "Rio de Janeiro", BRA, "巴西", "Brazil",
      note="1902–1906 年帕雷拉·帕索斯改革后的首都，咖啡出口与港口现代化。",
      development=32, production=28, terrain="coast"),
    S("B_SAOPAULO", "圣保罗", "Sao Paulo", "São Paulo", BRA, "巴西", "Brazil",
      note="咖啡经济与意大利移民涌入，铁路网自桑托斯港向内陆延伸。",
      development=34, production=34, terrain="hills"),
    S("B_MINAS", "米纳斯吉拉斯", "Minas Gerais", "Minas Gerais", BRA, "巴西", "Brazil",
      note="金矿与铁矿旧区，贝洛奥里藏特 1897 年新建为州府。",
      development=22, production=26, terrain="hills"),
    S("B_BAHIA", "巴伊亚", "Bahia", "Bahia", BRA, "巴西", "Brazil",
      note="萨尔瓦多的蔗糖与烟草旧经济，黑人文化中心。",
      development=20, production=20, terrain="coast"),
    S("B_PERNAMBUCO", "伯南布哥", "Pernambuco", "Pernambuco", BRA, "巴西", "Brazil",
      note="累西腓的蔗糖与棉花出口，东北部旱灾频仍。",
      development=18, production=18, terrain="coast"),
    S("B_AMAZONAS", "亚马孙", "Amazonas", "Amazonas", BRA, "巴西", "Brazil",
      note="马瑙斯的橡胶繁荣（1879–1912），亚马孙河航运网的中心。",
      development=16, production=22, terrain="forest"),

    # ---------------- 德意志帝国殖民地 ----------------
    S("K_DOA", "德属东非", "German East Africa", "Dar-Es-Salaam", DEU, "德属东非", "United Republic of Tanzania",
      note="1885 年建置的德属东非（坦噶尼喀、卢旺达-乌隆迪），剑麻与咖啡种植园经济，1905 年马及马及起义。",
      development=16, production=14, terrain="hills", is_colonial=True, colonial_owner="DEU"),
    S("K_SWA", "德属西南非洲", "German South-West Africa", "Khomas", DEU, "德属西南非洲", "Namibia",
      note="1884 年建置，楚阿帕与奥塔维的铜矿、钻石（1908）；1904 年赫雷罗与纳马种族灭绝战争。",
      development=14, production=16, terrain="desert", is_colonial=True, colonial_owner="DEU"),
    S("K_KAMERUN", "喀麦隆", "Kamerun", "Littoral", DEU, "德属喀麦隆", "Cameroon",
      note="1884 年建置的保护国，杜阿拉为贸易港，可可与橡胶种植园沿铁路伸展。",
      development=14, production=14, terrain="forest", is_colonial=True, colonial_owner="DEU"),
    S("K_TOGO", "多哥兰", "Togoland", "Maritime", DEU, "多哥兰", "Togo",
      note="1884 年建置的「模范殖民地」，洛美为港口，椰子与棉花出口。",
      development=14, production=12, terrain="forest", is_colonial=True, colonial_owner="DEU"),
    S("K_NEUGUINEA", "德属新几内亚", "German New Guinea", "Madang", DEU, "德属新几内亚", "Papua New Guinea",
      note="1884 年建置的威廉皇帝领地，椰干与珍珠贸易，拉包尔为行政中心。",
      development=10, production=10, terrain="forest", is_colonial=True, colonial_owner="DEU"),
    S("K_BISMARCK", "俾斯麦群岛", "Bismarck Archipelago", "East New Britain", DEU, "德属新几内亚", "Papua New Guinea",
      note="新不列颠、新爱尔兰与马努斯群岛，1900 年后并入德属新几内亚。",
      development=8, production=8, terrain="forest", is_colonial=True, colonial_owner="DEU"),
    S("K_SAMOA", "德属萨摩亚", "German Samoa", "Tuamasaga", DEU, "德属萨摩亚", "Samoa",
      note="1900 年英德美三国条约后归德国的萨摩亚西部，阿皮亚为港，椰干与可可出口。",
      development=10, production=8, terrain="coast", is_colonial=True, colonial_owner="DEU"),
    S("K_KIAUTSCHOU", "胶州湾", "Kiautschou", "", DEU, "胶州湾", "",
      note="1898 年《胶澳租借条约》租借德国 99 年，青岛为自由港与远东舰队基地；1914 年被日本攻占。",
      development=26, production=22, terrain="coast", fort_level=2,
      is_colonial=True, colonial_owner="DEU", lng=120.383, lat=36.067, seat="青岛"),

    # ---------------- 大型殖民地的历史子单元（治所锚点 + region 子单元） ----------------
    # 法属西非八殖民地（1905 年联邦成员）
    S("CWE_SENEGAL", "塞内加尔", "Senegal", "Dakar", FRA, "塞内加尔", "Senegal",
      note="法属西非联邦的始封殖民地，达喀尔为联邦港口与花生贸易中心；圣路易曾为旧都。",
      development=20, production=18, terrain="coast", is_colonial=True, colonial_owner="FRA"),
    S("CWE_MAURITANIA", "毛里塔尼亚", "Mauritania", "Nouakchott", FRA, "毛里塔尼亚", "Mauritania",
      note="1903 年后纳入法属西非的撒哈拉殖民地，阿拉伯-柏柏尔酋长与法国驻军共治，阿拉伯胶为主要出口。",
      development=10, production=10, terrain="desert", is_colonial=True, colonial_owner="FRA"),
    S("CWE_SUDAN", "法属苏丹", "French Sudan", "Bamako", FRA, "法属苏丹", "Mali",
      note="1892 年征服的苏丹地区，巴马科为尼日尔河上游商站，棉花与花生种植园扩张中。",
      development=14, production=12, terrain="hills", is_colonial=True, colonial_owner="FRA"),
    S("CWE_GUINEE", "几内亚", "Guinea", "Conakry", FRA, "几内亚", "Guinea",
      note="1891 年建置的殖民地，科纳克里港出口花生与棕榈油，内陆仍在军事平定中。",
      development=14, production=12, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    S("CWE_IVOIRE", "科特迪瓦", "Ivory Coast", "Lagunes", FRA, "科特迪瓦", "Ivory Coast",
      note="1893 年建置的象牙海岸殖民地，阿比让泻湖港为可可与木材出口门户。",
      development=16, production=14, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    S("CWE_DAHOMEY", "达荷美", "Dahomey", "Ouémé", FRA, "达荷美", "Benin",
      note="1894 年征服达荷美王国后建置，波多诺伏为首府，棕榈油为主要出口。",
      development=14, production=12, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    S("CWE_VOLTA", "上沃尔特", "Upper Volta", "Kadiogo", FRA, "上沃尔特", "Burkina Faso",
      note="1919 年正式建置的上沃尔特（1919 年前属法属苏丹与尼日尔），瓦加杜古为莫西人高原中心，劳工输出地。",
      development=12, production=10, terrain="hills", is_colonial=True, colonial_owner="FRA"),
    S("CWE_NIGER", "尼日尔", "Niger", "Niamey", FRA, "尼日尔", "Niger",
      note="1900 年后军事占领的尼日尔地区，尼亚美为尼日尔河中游商站，放牧与花生贸易为主。",
      development=10, production=10, terrain="desert", is_colonial=True, colonial_owner="FRA"),
    # 法属赤道非洲四殖民地
    S("CEQ_GABON", "加蓬", "Gabon", "Estuaire", FRA, "加蓬", "Gabon",
      note="法属赤道非洲的沿海殖民地，利伯维尔为海军站，奥果韦河流域木材与橡胶贸易兴盛。",
      development=14, production=12, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    S("CEQ_CONGO", "中刚果", "Middle Congo", "Brazzaville", FRA, "中刚果", "Republic of the Congo",
      note="1910 年建置的中刚果（刚果-布拉柴维尔），布拉柴维尔为赤道非洲总督府驻地，刚果-海洋铁路筑路中。",
      development=14, production=12, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    S("CEQ_OUBANGUI", "乌班吉沙里", "Ubangi-Shari", "Bangui", FRA, "乌班吉沙里", "Central African Republic",
      note="1903 年从法属刚果分出的乌班吉沙里特区，班吉为乌班吉河港，橡胶征购引发人道危机。",
      development=10, production=10, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    S("CEQ_TCHAD", "乍得", "Chad", "Chari-Baguirmi", FRA, "乍得", "Chad",
      note="1900 年拉米战死后纳入法属赤道非洲的乍得军区，恩贾梅纳（堡垒拉米）为乍得湖商路枢纽。",
      development=8, production=8, terrain="desert", is_colonial=True, colonial_owner="FRA"),
    # 法属印度支那五部分
    S("CIN_COCHIN", "交趾支那", "Cochinchina", "Hồ Chí Minh city", FRA, "交趾支那", "Vietnam",
      note="1862 年割让的湄公河三角洲殖民地，西贡为稻米与橡胶出口中心，堤岸华人商业兴盛。",
      development=24, production=22, terrain="plains", is_colonial=True, colonial_owner="FRA"),
    S("CIN_ANNAM", "安南", "Annam", "Thừa Thiên - Huế", FRA, "安南", "Vietnam",
      note="1883 年后的保护国中部，安南都护府驻顺化，阮朝宫廷与法国驻军并存，海防与岘港为商埠。",
      development=18, production=16, terrain="hills", is_colonial=True, colonial_owner="FRA"),
    S("CIN_TONKIN", "东京", "Tonkin", "Ha Noi", FRA, "东京", "Vietnam",
      note="1884 年后的保护国北部，河内为印度支那总督府驻地，红河三角洲稻作与海防煤矿为支柱。",
      development=20, production=18, terrain="plains", is_colonial=True, colonial_owner="FRA"),
    S("CIN_CAMBO", "柬埔寨", "Cambodia", "Phnom Penh", FRA, "柬埔寨", "Cambodia",
      note="1863 年的保护国，诺罗敦国王治下的金边为法国驻节地，柚木与胡椒出口。",
      development=16, production=14, terrain="plains", is_colonial=True, colonial_owner="FRA"),
    S("CIN_LAOS", "老挝", "Laos", "Vientiane", FRA, "老挝", "Laos",
      note="1893 年自暹罗割得的老挝保护地，万象为驻节地，湄公河流域柚木与鸦片贸易。",
      development=10, production=10, terrain="forest", is_colonial=True, colonial_owner="FRA"),
    # 英属印度各总统辖区 / 省份
    S("RAJ_BENGAL", "孟加拉", "Bengal", "West Bengal", GBR, "孟加拉", "India",
      note="英属印度的核心总统辖区，加尔各答为帝国第二都城，黄麻与茶叶贸易经此。",
      development=34, production=30, terrain="plains", is_colonial=True, colonial_owner="GBR"),
    S("RAJ_BOMBAY", "孟买", "Bombay", "Maharashtra", GBR, "孟买", "India",
      note="西海岸的总统辖区，孟买为棉纺织与远东航运中心，通往内陆的铁路在此汇集。",
      development=34, production=32, terrain="coast", is_colonial=True, colonial_owner="GBR"),
    S("RAJ_MADRAS", "马德拉斯", "Madras", "Tamil Nadu", GBR, "马德拉斯", "India",
      note="南印度总统辖区，马德拉斯市为棉布与咖啡出口港，尼尔基里山避暑地为官僚休养所。",
      development=30, production=28, terrain="coast", is_colonial=True, colonial_owner="GBR"),
    S("RAJ_PUNJAB", "旁遮普", "Punjab", "Punjab", GBR, "旁遮普", "India",
      note="西北边境的锡克故地，拉合尔为文化中心，运河灌溉区产小麦与棉花，为印度陆军主要兵源地。",
      development=28, production=26, terrain="plains", is_colonial=True, colonial_owner="GBR"),
    S("RAJ_CENTRAL", "中央省", "Central Provinces", "Madhya Pradesh", GBR, "中央省", "India",
      note="1861 年合并的中央省，纳格浦为棉花集散地，森林与矿产资源丰富，人口稀疏。",
      development=20, production=18, terrain="forest", is_colonial=True, colonial_owner="GBR"),
    S("RAJ_BURMA", "缅甸", "Burma", "Yangon", GBR, "缅甸", "Myanmar",
      note="1886 年并入英属印度的缅甸省，仰光为大米出口与柚木贸易中心，独立运动暗流涌动。",
      development=24, production=22, terrain="plains", is_colonial=True, colonial_owner="GBR"),
    # 尼日利亚南北保护地
    S("NIG_NORTH", "北尼日利亚", "Northern Nigeria", "Kano", GBR, "北尼日利亚", "Nigeria",
      note="1900 年皇家尼日尔公司移交后的北部保护地，卡诺为豪萨商贸古城，地面花生经拉各斯出口。",
      development=16, production=14, terrain="hills", is_colonial=True, colonial_owner="GBR"),
    S("NIG_SOUTH", "南尼日利亚", "Southern Nigeria", "Lagos", GBR, "南尼日利亚", "Nigeria",
      note="1900 年建置的南部保护地，拉各斯为殖民地首府，尼日尔河三角洲棕榈油出口繁荣。",
      development=18, production=16, terrain="forest", is_colonial=True, colonial_owner="GBR"),
    # 德属非洲殖民地的历史地区（各至少 2–4 省）
    S("K_TANGANYIKA", "坦噶尼喀", "Tanganyika", "Tabora", DEU, "德属东非", "United Republic of Tanzania",
      note="德属东非内陆重镇塔波拉，坦噶尼喀铁路与奴隶贸易旧路在此交汇，剑麻种植园向内地扩张。",
      development=12, production=10, terrain="hills", is_colonial=True, colonial_owner="DEU"),
    S("K_RUANDA", "卢旺达-乌隆迪", "Ruanda-Urundi", "Gitega", DEU, "德属东非", "Burundi",
      note="德属东非西北的卢旺达-乌隆迪驻地，基特加为乌隆迪王国都城，咖啡与畜牧为主。",
      development=10, production=10, terrain="hills", is_colonial=True, colonial_owner="DEU"),
    S("K_SWA_ERONGO", "埃龙戈", "Erongo", "Erongo", DEU, "德属西南非洲", "Namibia",
      note="德属西南非洲大西洋沿岸地区，斯瓦科普蒙德为主要港口，鲸油与铜矿经此出口。",
      development=12, production=12, terrain="desert", is_colonial=True, colonial_owner="DEU"),
    S("K_SWA_OTJO", "奥乔宗朱帕", "Otjozondjupa", "Otjozondjupa", DEU, "德属西南非洲", "Namibia",
      note="德属西南非洲中部牧区，奥塔维铜矿与铁路线支撑畜牧殖民经济，赫雷罗人故地。",
      development=10, production=10, terrain="desert", is_colonial=True, colonial_owner="DEU"),
    S("K_KAM_CENTRE", "中部区", "Centre", "Centre", DEU, "德属喀麦隆", "Cameroon",
      note="德属喀麦隆内陆中部地区，亚奥德为高原行政中心，可可种植园沿铁路扩张。",
      development=12, production=12, terrain="forest", is_colonial=True, colonial_owner="DEU"),
    S("K_KAM_ADAMAWA", "阿达马瓦", "Adamawa", "Adamaoua", DEU, "德属喀麦隆", "Cameroon",
      note="德属喀麦隆北部高原，阿达马瓦为富尔贝人酋长国地区，牛皮与棉花经约拉商路南运。",
      development=10, production=10, terrain="hills", is_colonial=True, colonial_owner="DEU"),
    S("K_TOGO_CENTRE", "中央大区", "Centrale", "Centre", DEU, "多哥兰", "Togo",
      note="多哥兰中部大区，索科德为山地商站，可可与棉花种植沿洛美-帕利梅铁路延伸。",
      development=12, production=10, terrain="hills", is_colonial=True, colonial_owner="DEU"),
    S("K_TOGO_KARA", "卡拉区", "Kara", "Kara", DEU, "多哥兰", "Togo",
      note="多哥兰北部卡拉区，卡拉为北部行政中心，山药与棉花贸易为主，劳工南下输出。",
      development=10, production=10, terrain="hills", is_colonial=True, colonial_owner="DEU"),
]

SPEC_ERA3: dict[str, Any] = {
    "era_key": "era3",
    "era_id": "era3_imperial",
    "era_number": 3,
    "admin_source": "data/raw/ne_10m_admin_1.geojson",
    "base_map": "data/maps/world_1914.geojson",
    "config": "backend/era_configs/era3_expansion.json",
    "output_dir": "data/maps/era3",
    "seats_path": "data_pipeline/geo/seats/era3_seats.json",
    "target_provinces": TARGET_PROVINCES,
    "default_baseline": 24.0,
    "exclude_prefixes": ("BG",),
    # 殖民地代码全部归宗主（名册见 COLONIES_ERA3）；奥匈帝国为单一政体 AUT，
    # 匈牙利部分以 region="匈牙利王国" 区分，不再有 HUN owner。
    "group_owners": {**GROUP_OWNERS_FROM_COLONIES, "AUT": ("AUT",)},
    "derived_masks": [
        {
            "code": "DEU_NG",
            "owners": ("DEU",),
            "display_name": "德属新几内亚",
            "admin_names": (
                "Madang",
                "Morobe",
                "East Sepik",
                "Sandaun",
                "New Ireland",
                "East New Britain",
                "West New Britain",
                "Manus",
                "North Solomons",
            ),
            "admin_country": "Papua New Guinea",
            "cut_from": ("PAPUAN",),
        }
    ],
    "manual_polygons": [
        {
            # 巴登大公国（1918 年前的西南角）；莱茵河以东、巴塞尔以北、48.55°N 以南
            "code": "BADEN",
            "owners": ("DEU",),
            "display_name": "巴登",
            "bbox": (7.50, 47.55, 9.15, 48.55),
            "cut_from": ("DEU",),
        },
        {
            "code": "KIAUTSCHOU",
            "owners": ("DEU",),
            "display_name": "胶州湾",
            # 胶澳租借地（含青岛）：约 120.30–120.52°E / 36.00–36.30°N
            "bbox": (120.30, 36.00, 120.52, 36.30),
        }
    ],
    "manual_seats": MANUAL_SEATS_ERA3,
    # 一律按面积配额分配（``provinces = round(area / T)``，小政体至少 1 省）
    "auto_targets": {},
    "country_baselines": {
        "DEU": 72,
        "GBR": 78,
        "FRA": 64,
        "USA": 66,
        "AUT": 56,
        "ITA": 46,
        "RUS": 40,
        "JPN": 48,
        "OTT": 32,
        "QNG": 30,
        "PERSIA": 26,
        "SPAIN": 34,
        "PORTUG": 30,
        "NETHER": 56,
        "BELGIU": 60,
        "SWITZE": 54,
        "SWEDEN": 42,
        "NORWAY": 36,
        "DENMAR": 48,
        "SERBIA": 28,
        "MONTEN": 24,
        "BULGAR": 30,
        "ROMANI": 30,
        "GREECE": 30,
        "ALBANI": 22,
        "LUXEMB": 44,
        "MEXICO": 30,
        "BRAZIL": 26,
        "ARGENT": 34,
        "CHILE": 32,
        "GERMAN": 16,
        "GERMANEA": 16,
        "KAMERU": 14,
        "TOGOLA": 14,
        "SAMOA": 10,
        "DEU_NG": 10,
    },
}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python data_pipeline/geo/build_provinces_era3.py",
        description="用 Natural Earth admin-1 重建 era3（1905 德意志帝国时代）省份数据。",
    )
    parser.add_argument("--refresh-seats", action="store_true", help="强制重建 seats/era3_seats.json")
    parser.add_argument("--seats-only", action="store_true", help="只生成治所表并打印统计，不写地图资产")
    parser.add_argument("--no-bake", action="store_true", help="跳过 WebGL 贴图烘焙")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seats_only:
        admin = load_admin_units(SPEC_ERA3)
        groups = build_groups(SPEC_ERA3, admin)
        assignment = classify_admin_units(admin, groups)
        payload = build_seats(SPEC_ERA3, groups, admin, assignment)
        seats_path = _resource(SPEC_ERA3["seats_path"])
        seats_path.parent.mkdir(parents=True, exist_ok=True)
        seats_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        owners: dict[str, int] = {}
        for row in payload["seats"]:
            owners[row["owner"]] = owners.get(row["owner"], 0) + 1
        _log(f"治所 {len(payload['seats'])} 行 / {len(owners)} 政体 → {seats_path}")
        for owner, count in sorted(owners.items(), key=lambda kv: (-kv[1], kv[0])):
            _log(f"  {owner:10s} {count}")
        return 0
    stats = build_era(SPEC_ERA3, refresh_seats=args.refresh_seats, bake=not args.no_bake)
    print(json.dumps({k: v for k, v in stats.items() if k != "counts"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
