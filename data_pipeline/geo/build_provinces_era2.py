"""era2（1348 年，黑死病前夕）省份重建。

算法与 ``build_provinces_era1`` 完全一致（同一个 ``run_era_build`` 引擎），
本模块只提供数据表：

* 底图 ``data/maps/world_1400.geojson``（1400 年，最接近 1348 年的公开底图）；
* **HRE 33 实体** 直接读 ``data/maps/era2/hre_entities.geojson``（作为输入地块，
  先按实体归属，再在实体内部 Voronoi 切分），不重绘任何边界；
* ``TERRITORY_BOXES`` 修正 1348 年的关键事实：
  - 威尼斯只有威尼斯城 + 特雷维索（帕多瓦/维罗纳/弗留利/费拉拉不属于威尼斯）；
  - 奥斯曼只占色雷斯 + 比提尼亚（保加利亚属第二保加利亚帝国 ``BULGAR``，
    安纳托利亚内陆归诸贝伊国 / 罗姆残余）；
  - 米兰公国从神圣罗马帝国的伦巴底代牧区里切出；
  - 热那亚＝利古里亚 + 科西嘉北端 + 希俄斯 + 卡法；
  - 教宗国＝罗马 + 拉文纳 + 阿维尼翁（教廷驻地）；
  - 威尼斯海外领地＝克里特、达尔马提亚（扎拉/斯帕拉托）、摩登-科龙、内格罗蓬特。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

from backend.paths import get_resource_path
from data_pipeline.geo import province_lib as pl
from data_pipeline.geo.build_provinces_era1 import (
    ERA1_BARRIERS,
    EraSpec,
    build_territories,
    run_era_build,
)

ROOT = Path(__file__).resolve().parents[2]

#: --refresh-seats 后的治所总数目标（基础手工/既有治所约 385 条，补足到约 1150（名义）；
#: HRE 每实体 4 省上限与候选单元数会使实际约 970 条，Voronoi 后省份数目标约 950）。
TARGET_SEATS_TOTAL = 1150

#: era2 追加硬边界（意大利半岛 / 巴尔干 / 莱茵-易北-奥得河系），
#: 与 ERA1_BARRIERS 合并后传给引擎；era1 本身不受影响。
ERA2_EXTRA_BARRIERS: list[tuple[str, list[tuple[float, float]]]] = [
    ("Apennines", [(8.0, 44.4), (9.5, 44.0), (11.0, 43.2), (12.5, 42.2), (13.8, 41.2), (15.0, 40.2), (16.0, 39.5)]),
    ("Po", [(7.2, 45.1), (9.0, 45.0), (10.5, 45.0), (12.2, 44.9)]),
    ("DinaricAlps", [(13.5, 45.6), (15.0, 44.8), (16.5, 43.8), (18.0, 42.8), (19.3, 42.0)]),
    ("PindusSouth", [(20.8, 40.5), (21.2, 39.5), (21.5, 38.5), (22.0, 37.5)]),
    ("BalkanMountains", [(22.3, 43.2), (24.0, 42.8), (25.8, 42.9), (27.5, 42.9), (28.5, 43.2)]),
    ("Rhodope", [(21.8, 41.9), (23.0, 41.8), (24.2, 41.4), (25.0, 41.2)]),
    ("MoravaVardar", [(21.0, 44.0), (21.8, 42.8), (22.3, 41.8), (22.2, 40.8)]),
    ("Elbe", [(9.5, 53.3), (11.0, 53.2), (12.5, 53.0), (13.5, 52.2), (14.5, 51.5)]),
    ("Oder", [(14.2, 53.8), (14.6, 52.8), (15.0, 51.8), (16.0, 50.8)]),
    ("Moselle", [(6.0, 49.6), (6.4, 49.9), (6.8, 50.3), (7.2, 50.6)]),
    ("Sava", [(15.0, 45.8), (17.0, 45.2), (19.5, 44.9), (20.9, 44.8)]),
    ("Maritsa", [(23.0, 42.2), (25.0, 41.9), (26.5, 41.3)]),
    ("Oxus", [(62.0, 37.5), (65.0, 38.5), (68.0, 39.5), (70.0, 40.0)]),
    ("SyrDarya", [(60.0, 44.0), (65.0, 43.0), (70.0, 42.0), (75.0, 41.0)]),
    ("AnatolianRidge", [(30.0, 38.0), (33.0, 37.5), (36.0, 38.0), (39.0, 38.5)]),
]
ERA2_BARRIERS: list[tuple[str, list[tuple[float, float]]]] = [*ERA1_BARRIERS, *ERA2_EXTRA_BARRIERS]

_GENERATED_CODE_RE = re.compile(r"_B\d{3}$")

def _strip_admin_suffix_era2(name_zh: str) -> str:
    """剥离现代一级行政区后缀（省/州/市/自治区……），只保留真实地名根部。

    1348 年的省份名不应出现「山西省」「广西壮族自治区」式现代建制名；
    剥离后如「山西」「广西」既是地名也是当时行省治下区域的通称。
    """

    name = str(name_zh or "").strip()
    for _ in range(3):
        stripped = name
        for suffix in ("特别行政区", "自治区", "自治州", "自治省", "共和国", "边疆区", "大区", "地区", "省", "州", "市"):
            if name.endswith(suffix) and len(name) - len(suffix) >= 2:
                stripped = name[: -len(suffix)]
                break
        if stripped == name:
            break
        name = stripped
    return name


#: 重点手调区域（意大利 / 巴尔干 / 莱茵）：命中的政体至少补 2 个治所（若有候选单元）。
_FOCUS_BOXES: tuple[tuple[float, float, float, float], ...] = (
    (7.0, 37.5, 19.0, 47.0),   # 意大利半岛
    (18.0, 39.0, 30.0, 46.5),  # 巴尔干
    (5.0, 47.0, 11.0, 52.5),   # 莱茵河中上游
)


def _bounds_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _terrain_for_new(lng: float, lat: float) -> str:
    if -20.0 <= lng <= 35.0 and 16.0 <= lat <= 30.0:
        return "desert"
    if 35.0 <= lng <= 60.0 and 12.0 <= lat <= 30.0:
        return "desert"
    if 112.0 <= lng <= 145.0 and -28.0 <= lat <= -18.0:
        return "desert"
    mountain_boxes = (
        (5.0, 43.0, 16.0, 48.0), (8.0, 38.0, 18.0, 44.5), (17.0, 45.0, 27.0, 50.0),
        (20.0, 41.0, 30.0, 44.0), (-2.0, 42.0, 3.5, 43.5), (65.0, 25.0, 105.0, 42.0),
        (-75.0, -40.0, -65.0, 0.0), (-115.0, 30.0, -104.0, 52.0),
    )
    for box in mountain_boxes:
        if box[0] <= lng <= box[2] and box[1] <= lat <= box[3]:
            return "mountains"
    if lat >= 52.0 and -170.0 <= lng <= 180.0 and abs(lng) > 30.0:
        return "forest"
    return "plains"


def refresh_era2_seats(spec: EraSpec, *, target_total: int = TARGET_SEATS_TOTAL) -> int:
    """在既有治所表基础上补足 admin-1 治所（``_B###``），确定性生成。

    既有手工/自动治所全部保留；上一轮生成的 ``_B###`` 行先剔除再重建，
    因此重复运行幂等。新治所点取 admin-1 单元与 1400 年政体领土的交集
    代表点，命名用该单元的中文名（``name_zh``）；政体边界不变。
    """

    seats_path = Path(get_resource_path(spec.seats_file))
    payload = json.loads(seats_path.read_text(encoding="utf-8"))
    base_rows = [dict(row) for row in payload.get("seats", ()) if not _GENERATED_CODE_RE.search(str(row.get("code") or ""))]

    territories, _named, _leftover = build_territories(spec, verbose=False)

    admin: list[dict[str, Any]] = []
    for feature in pl.geojson_features(ROOT / "data/raw/ne_10m_admin_1.geojson"):
        geom = pl.clean(pl.feature_geometry(feature), 0.01)
        if geom.is_empty or geom.area < 1e-5:
            continue
        admin.append({"properties": dict(feature.get("properties") or {}), "geometry": geom})

    owners_sorted = sorted(territories)
    territory_geoms = [territories[owner] for owner in owners_sorted]
    tree = STRtree(territory_geoms)
    # admin 单元 -> 政体（最大重叠）
    owner_of_unit: dict[int, str] = {}
    for index, unit in enumerate(admin):
        geom = unit["geometry"]
        best_owner: str | None = None
        best_area = 0.0
        for hit in tree.query(geom):
            owner = owners_sorted[int(hit)]
            try:
                overlap = geom.intersection(territory_geoms[int(hit)]).area
            except Exception:  # pragma: no cover - GEOS 退化
                continue
            if overlap > best_area + 1e-12:
                best_owner, best_area = owner, overlap
        if best_owner is not None and best_area >= 0.02 * max(geom.area, 1e-9):
            owner_of_unit[index] = best_owner

    # 政体显示名（region 标签）：优先本模块表，其次 hre_entities，再次剧本配置/世界底图。
    owner_labels: dict[str, str] = dict(ERA2_OWNER_NAMES)
    hre_path = ROOT / "data/maps/era2/hre_entities.geojson"
    if hre_path.exists():
        for feature in pl.geojson_features(hre_path):
            props = feature.get("properties") or {}
            code = str(props.get("code") or "").upper()
            if code:
                owner_labels.setdefault(code, str(props.get("display_name") or props.get("name") or code))
    try:
        for feature in pl.geojson_features(ROOT / "data/maps/world_1400.geojson"):
            props = feature.get("properties") or {}
            code = str(props.get("code") or "").upper()
            if code:
                owner_labels.setdefault(code, str(props.get("display_name") or props.get("name") or code))
    except Exception:  # pragma: no cover
        pass

    by_owner_base: dict[str, list[dict[str, Any]]] = {}
    for row in base_rows:
        by_owner_base.setdefault(str(row.get("owner") or "").upper(), []).append(row)

    used_zh = {str(row.get("name_zh") or "") for row in base_rows}
    used_en = {str(row.get("name_en") or "") for row in base_rows}
    used_codes = {str(row.get("code") or "") for row in base_rows}

    weights = {owner: math.sqrt(max(territories[owner].area, 0.0)) for owner in owners_sorted}
    total_weight = sum(weights.values()) or 1.0
    extra_budget = max(0, target_total - len(base_rows))

    new_rows: list[dict[str, Any]] = []
    for owner in owners_sorted:
        territory = territories[owner]
        existing = by_owner_base.get(owner, [])
        # 候选单元：归属本政体、未被同政体既有治所占用、有中文名
        base_points = [Point(float(row["lng"]), float(row["lat"])) for row in existing if "lng" in row and "lat" in row]
        candidates: list[dict[str, Any]] = []
        for index, unit_owner in owner_of_unit.items():
            if unit_owner != owner:
                continue
            props = admin[index]["properties"]
            name_zh = str(props.get("name_zh") or "").strip()
            if not name_zh:
                continue
            unit_geom = admin[index]["geometry"]
            if any(unit_geom.contains(point) for point in base_points):
                continue
            inter = pl.clip_to(unit_geom, territory)
            if inter.is_empty or inter.area < 1e-4:
                continue
            point = pl.representative_point(inter)
            if base_points and min(point.distance(p) for p in base_points) < 0.12:
                continue
            candidates.append(
                {"index": index, "props": props, "point": point, "area": float(inter.area), "name_zh": name_zh}
            )
        candidates.sort(key=lambda c: (-c["area"], c["name_zh"], float(c["point"].x), float(c["point"].y)))

        want = int(round(extra_budget * weights[owner] / total_weight)) if extra_budget else 0
        bounds = territory.bounds
        if any(_bounds_overlap(bounds, box) for box in _FOCUS_BOXES):
            want = max(want, 2)
        if not existing:
            want = max(want, 1)
        if owner.startswith("HRE"):
            want = min(want, max(0, 4 - len(existing)))
        want = min(want, len(candidates))
        if want <= 0:
            continue

        chosen_points = list(base_points)
        chosen: list[dict[str, Any]] = []
        pool = list(candidates)
        while len(chosen) < want and pool:
            best: dict[str, Any] | None = None
            best_score = -1.0
            for cand in pool:
                if chosen_points:
                    dist = min(cand["point"].distance(p) for p in chosen_points)
                else:
                    dist = 1.0
                score = dist * (cand["area"] ** 0.25)
                if score > best_score + 1e-12:
                    best, best_score = cand, score
            if best is None:
                break
            chosen.append(best)
            chosen_points.append(best["point"])
            pool.remove(best)

        label = owner_labels.get(owner, owner)
        seq = 0
        for cand in chosen:
            props = cand["props"]
            name_zh = _strip_admin_suffix_era2(cand["name_zh"])
            name_en = str(props.get("name_en") or props.get("name") or "").strip()
            if name_zh in used_zh:
                alt_zh = f"{name_zh}·{label}"
                if alt_zh in used_zh:
                    continue
                name_zh = alt_zh
            if name_en in used_en:
                alt_en = f"{name_en} ({props.get('admin') or owner})"
                if alt_en in used_en:
                    continue
                name_en = alt_en
            seq += 1
            code = f"{owner}_B{seq:03d}"
            while code in used_codes:
                seq += 1
                code = f"{owner}_B{seq:03d}"
            used_codes.add(code)
            used_zh.add(name_zh)
            used_en.add(name_en)
            lng, lat = float(cand["point"].x), float(cand["point"].y)
            new_rows.append(
                {
                    "code": code,
                    "name_zh": name_zh,
                    "name_en": name_en,
                    "owner": owner,
                    "lng": round(lng, 4),
                    "lat": round(lat, 4),
                    "region": label,
                    "terrain": _terrain_for_new(lng, lat),
                    "fort_level": 0,
                    "is_colonial": False,
                    "colonial_owner": None,
                    "historical_note": f"{name_zh}，{label}治下的一级行政区区域（1400 年底图内）。",
                }
            )

    payload["seats"] = base_rows + new_rows
    seats_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[era2-seats] 治所 {len(base_rows)} + 新增 {len(new_rows)} = {len(base_rows) + len(new_rows)}")
    return len(new_rows)

#: 底图要素码 -> 归属政体码。
#:
#: 只做「代码归一」：``ARAGN`` 在 ``code_aliases.json`` 里会被解析成剧本短码
#: ``ARA``，而 ``era2_expansion.json`` 与旧存档都用 ``ARAGN``，故强制保持。
#: 其余小政体**一律不合并**：底图上每个政治体都是真实历史政体（波美拉尼亚、
#: 塞尔维亚、穆沙萨等），保留它们才能让地块名与政体名一致（契约 §2.4 禁匿名省）。
ERA2_OWNER_ALIAS: dict[str, str] = {
    "ARAGN": "ARAGN",
    # 底图 BULGAR 是伏尔加保加尔汗国；巴尔干第二保加利亚由多边形另行认领。
    "BULGAR": "VOLGAB",
}

ERA2_MERGE_SMALL: dict[str, str] = {}

def _ne_country_union(codes: Sequence[str]):
    """Natural Earth admin-1 单元按 adm0_a3 合并成国家轮廓（离线、确定性）。"""
    units = pl.geojson_features("data/raw/ne_10m_admin_1.geojson")
    parts = [
        pl.feature_geometry(unit)
        for unit in units
        if str((unit.get("properties") or {}).get("adm0_a3") or "") in set(codes)
    ]
    return pl.clean(unary_union(parts))


def _ne_named_union(a3: str, names: Sequence[str]):
    """Natural Earth 单元按 adm0_a3 + 英文/本地名精确匹配并集（历史疆域近似）。

    用于替代矩形框 territory_boxes：边界沿现代一级行政区轮廓，与真实海岸线/
    山脊线贴合，不再出现跨陆地的直线方块边。名称取 NE ``name`` 字段原文。
    """
    wanted = {pl._normalize(str(n)) for n in names}
    units = pl.geojson_features("data/raw/ne_10m_admin_1.geojson")
    parts = []
    for unit in units:
        props = unit.get("properties") or {}
        if str(props.get("adm0_a3") or "") != a3:
            continue
        keys = {pl._normalize(str(props.get(k) or "")) for k in ("name", "name_en")}
        if keys & wanted:
            parts.append(pl.feature_geometry(unit))
    if not parts:
        raise ValueError(f"_ne_named_union({a3}): 未匹配到任何单元 {list(names)}")
    return pl.clean(unary_union(parts))


#: 1348 年巴尔干历史疆域：不再用矩形框，改用现代国家轮廓的并集，
#: 避免塞尔维亚/保加利亚在图上成为标准方块。
ERA2_POLYGONS = [
    ("SERBIA", _ne_country_union(("SRB", "KOS", "MKD"))),
    ("BULGAR", _ne_country_union(("BGR",))),
    # 米兰公国（维斯孔蒂领地）：伦巴底各省 + 帕尔马/皮亚琴察 + 诺瓦拉/韦尔切利/亚历山德里亚。
    ("MIL", _ne_named_union("ITA", (
        "Milano", "Monza e Brianza", "Como", "Bergamo", "Brescia", "Cremona", "Mantova",
        "Pavia", "Lodi", "Varese", "Lecco", "Sondrio", "Parma", "Piacenza",
        "Novara", "Vercelli", "Alessandria",
    ))),
    # 热那亚本土：利古里亚四省；北科西嘉另以 Haute-Corse 单元认领。
    ("GEN", _ne_named_union("ITA", ("Genova", "Savona", "Imperia", "La Spezia"))),
    ("GEN", _ne_named_union("FRA", ("Haute-Corse",))),
    # 教宗阿维尼翁：沃克吕兹省（康塔-韦纳桑近似），替代矩形_enclave。
    ("PAP", _ne_named_union("FRA", ("Vaucluse",))),
    # 威尼斯本土（Terraferma 起点）：威尼斯 + 特雷维索 + 贝卢诺。
    ("VEN", _ne_named_union("ITA", ("Venezia", "Treviso", "Belluno"))),
    # 撒丁（阿尔博雷亚裁判区）：全岛 NE 单元并集扣除卡利亚里单元（南端仍归阿拉贡，
    # 由其矩形框在多边形之后认领），海岸轮廓远比底图简化形细致。
    ("SARDIN", _ne_named_union("ITA", (
        "Sassari", "Nuoro", "Olbia-Tempio", "Oristrano",
        "Medio Campidano", "Carbonia-Iglesias", "Ogliastra",
    ))),
    # 特拉比松帝国：庞图斯沿海诸省。
    ("BYZ", _ne_named_union("TUR", ("Trabzon", "Rize", "Giresun", "Ordu", "Gümüshane", "Bayburt"))),
    # 罗姆残余（塞尔柱中间带）：中安纳托利亚诸省。
    ("SELJUK", _ne_named_union("TUR", (
        "Konya", "Karaman", "Aksaray", "Nigde", "Nevsehir", "Kayseri", "Kirsehir",
        "Ankara", "Çankiri", "Yozgat", "Sivas",
    ))),
    # 安纳托利亚诸贝伊国：西部沿海内陆诸省（不含奥斯曼比提尼亚 Bursa 一带）。
    ("BEYLIK", _ne_named_union("TUR", (
        "Izmir", "Aydin", "Mugla", "Denizli", "Burdur", "Isparta", "Afyonkarahisar",
        "Usak", "Kütahya", "Manisa", "Balikesir", "Antalya",
    ))),
]

#: 开局归属覆盖（按优先级排序，先到先得）。
ERA2_BOXES: list[tuple[str, tuple[float, float, float, float]]] = [
    # --- 威尼斯海外领地（必须排在拜占庭之前：摩登-科龙、内格罗蓬特是拜占庭
    #     疆域内的威尼斯飞地，1348 年仍属威尼斯） ---
    ("VEN", (23.40, 34.70, 26.50, 35.80)),  # 克里特
    ("VEN", (13.40, 42.50, 16.20, 45.30)),  # 达尔马提亚（扎拉/斯帕拉托）
    ("VEN", (17.85, 42.40, 18.35, 42.90)),  # 拉古萨（威尼斯贡赋城市，非殖民地）
    ("VEN", (21.30, 36.50, 22.30, 37.20)),  # 摩登-科龙
    ("VEN", (23.30, 38.20, 24.70, 39.15)),  # 内格罗蓬特（优卑亚）
    # --- 拜占庭：君士坦丁堡、塞萨洛尼基、摩里亚、伊庇鲁斯、特拉比松 ---
    ("BYZ", (28.45, 40.80, 29.35, 41.30)),
    ("BYZ", (22.40, 40.30, 23.60, 41.00)),
    ("BYZ", (21.40, 36.40, 23.40, 37.70)),
    ("BYZ", (19.90, 38.80, 21.60, 40.40)),
    # --- 奥斯曼：色雷斯 + 比提尼亚（不给保加利亚、不给安纳托利亚内陆） ---
    ("OTT", (25.60, 40.40, 28.50, 42.10)),
    ("OTT", (29.00, 39.90, 31.30, 41.20)),
    # --- 热那亚海外据点：希俄斯、卡法（本土与北科西嘉已由多边形认领） ---
    ("GEN", (25.90, 38.00, 26.60, 38.60)),  # 希俄斯 + 旧福西亚（对岸的热那亚据点福西亚）
    ("GEN", (34.80, 44.70, 35.90, 45.40)),
    # --- 教宗国：罗马、拉文纳、阿维尼翁 ---
    ("PAP", (11.80, 41.50, 13.20, 42.40)),
    ("PAP", (11.90, 44.20, 12.60, 44.70)),
    # --- 阿拉贡：撒丁的卡利亚里（阿尔博雷亚裁判区另立 SARDIN，岛体已多边形认领） ---
    ("ARAGN", (8.70, 38.80, 9.60, 39.60)),
]

ERA2_OWNER_NAMES: dict[str, str] = {
    "BYZ": "拜占庭帝国",
    "HUN": "匈牙利王国",
    "MAM": "马穆鲁克苏丹国",
    "ARAGN": "阿拉贡王冠",
    "HRE_MINOR": "帝国自由市与小邦",
    "HRE_ITA": "帝国意大利代牧区",
    "SELJUK": "罗姆苏丹国残余",
    "BEYLIK": "安纳托利亚诸贝伊国",
    "BULGAR": "第二保加利亚帝国",
    "SERBIA": "塞尔维亚帝国",
    "VOLGAB": "伏尔加保加尔汗国",
    "PRINCI": "瓦拉几亚公国",
    "MOLDOV": "摩尔达维亚公国",
    # 1348 年中国为元朝（1400 年底图作明朝，属年份错位，显示名以 1348 为准）。
    "GREATK": "元朝",
}

ERA2_OWNER_TIERS: dict[str, str] = {
    "HUN": "major",
    "BYZ": "minor",
    "MAM": "major",
    "ARAGN": "major",
    "VEN": "major",
    "GEN": "major",
    "OTT": "major",
    "PAP": "major",
    "MIL": "major",
    "FRANCE": "major",
    "POLAND": "major",
    "CASTIL": "major",
    "SERBIA": "major",
}

ERA2_OWNER_DEV: dict[str, float] = {
    # --- 剧本政体（config 里也有一份，这里给出更贴近 1348 年的手工业/商业水平） ---
    "VEN": 62.0,
    "GEN": 56.0,
    "OTT": 40.0,
    "PAP": 44.0,
    "MIL": 52.0,
    "HUN": 40.0,
    "ARAGN": 46.0,
    "BYZ": 34.0,
    "MAM": 52.0,
    "FRANCE": 44.0,
    "CASTIL": 40.0,
    "POLAND": 34.0,
    "BOSNIA": 26.0,
    "CYPRUS": 30.0,
    "SICILY": 34.0,
    "SARDIN": 22.0,
    "CORSIC": 18.0,
    "BEYLIK": 28.0,
    "PORTUG": 38.0,
    # --- 底图上的其它政体（非剧本国家，仍为合法省份归属） ---
    "SIBERI": 6.0,
    "GREATK": 52.0,
    "KALMAR": 26.0,
    "BANTUP": 10.0,
    "AUSTRA": 6.0,
    "THULE": 5.0,
    "WHITEH": 16.0,
    "TIMURI": 40.0,
    "EASTER": 12.0,
    "WESTAF": 20.0,
    "SUBARC": 5.0,
    "PLAINB": 8.0,
    "SAVANN": 8.0,
    "AMAZON": 7.0,
    "SULTAN": 44.0,
    "CHAGAT": 20.0,
    "BLUEHO": 18.0,
    "KHOISA": 7.0,
    "ATHABA": 5.0,
    "PAMPAS": 6.0,
    "TIBET": 18.0,
    "NOVGOR": 26.0,
    "MALI": 24.0,
    "SMI": 5.0,
    "PLATEA": 7.0,
    "DORSET": 5.0,
    "HAFSID": 34.0,
    "PAGAN": 30.0,
    "SRIVIJ": 30.0,
    "NORTHA": 6.0,
    "DESERT": 6.0,
    "ANDEANHU": 7.0,
    "ENGLIS": 34.0,
    "MADAGA": 8.0,
    "ANDEAN": 18.0,
    "MAKKUR": 20.0,
    "AYMARA": 14.0,
    "PATAGO": 5.0,
    "KANEMB": 18.0,
    "INNU": 6.0,
    "ETHIOP": 28.0,
    "MINORH": 30.0,
    "SHOGUN": 34.0,
    "ISLAMI": 28.0,
    "MAORI": 6.0,
    "HADRAMAUT": 22.0,
    "KASHMI": 20.0,
    "CARIBB": 6.0,
    "SELJUK": 28.0,
    "MOROCC": 30.0,
    "SUKHOT": 26.0,
    "KHMERE": 30.0,
    "AYUTTH": 26.0,
    "IVIT": 26.0,
    "AINUS": 8.0,
    "GREATZ": 20.0,
    "TEUTON": 24.0,
    "KEDIRI": 24.0,
    "YEMEN": 24.0,
    "TAINO": 6.0,
    "ALWA": 18.0,
    "MERINA": 12.0,
    "BEOTHUK": 5.0,
    "ORISSA": 26.0,
    "MUSCAT": 22.0,
    "MAYACI": 16.0,
    "SCOTLA": 20.0,
    "BENIN": 20.0,
    "CHAMPA": 20.0,
    "CHOLAE": 26.0,
    "ZAPOTE": 16.0,
    "PRINCI": 20.0,
    "ACEH": 22.0,
    "PANDYA": 22.0,
    "BULGAR": 22.0,
    "VOLGAB": 14.0,
    "SERBIA": 32.0,
    "CHIMEM": 18.0,
    "TASMAN": 5.0,
    "MOLDOV": 18.0,
    "MIXTEC": 14.0,
    "CALOOS": 7.0,
    "SINHAL": 24.0,
    "SHOA": 16.0,
    "GEORGI": 22.0,
    "GRANAD": 24.0,
    "BRITAN": 20.0,
    "HAINAN": 14.0,
    "TREBIZ": 24.0,
    "SARDIN": 22.0,
    "TUITON": 12.0,
    "GUANAH": 6.0,
    "NAVARR": 22.0,
    "SHUAR": 8.0,
    "POLYNE": 10.0,
    "KALINA": 6.0,
    "GUANCH": 6.0,
    "HRE": 50.0,
    "HRE_MINOR": 44.0,
    "HRE_ITA": 50.0,
}

ERA2_SPEC = EraSpec(
    key="era2",
    era_id="era2_renaissance",
    prefix="ERA2",
    world_file="data/maps/world_1400.geojson",
    seats_file="data_pipeline/geo/seats/era2_seats.json",
    owner_alias=ERA2_OWNER_ALIAS,
    merge_small=ERA2_MERGE_SMALL,
    territory_boxes=ERA2_BOXES,
    territory_polygons=ERA2_POLYGONS,
    owner_dev=ERA2_OWNER_DEV,
    owner_names=ERA2_OWNER_NAMES,
    owner_tiers=ERA2_OWNER_TIERS,
    barriers=ERA2_BARRIERS,
    hre_entities="data/maps/era2/hre_entities.geojson",
    default_dev=18.0,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="重建 era2（1348 年）省份数据")
    parser.add_argument("--no-bake", action="store_true", help="跳过 WebGL 贴图烘焙")
    parser.add_argument("--quiet", action="store_true", help="少打印")
    parser.add_argument("--refresh-seats", action="store_true", help="在既有治所表基础上补足 admin-1 治所（名义约 1150 条）")
    args = parser.parse_args(argv)
    if args.refresh_seats:
        refresh_era2_seats(ERA2_SPEC)
    stats = run_era_build(ERA2_SPEC, bake=not args.no_bake, verbose=not args.quiet)
    print(json.dumps({k: v for k, v in stats.items() if k not in {"empty_owners"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
