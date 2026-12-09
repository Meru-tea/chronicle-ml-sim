"""era4（1997 年，现代韩国）真实一级行政区省份重建。

照抄 :mod:`data_pipeline.geo.build_provinces_era3` 的 real_admin 流程结构：

1. 读底图 ``data/maps/world_1994.geojson``，为每个目标政体（KOR/PRK/USA/JPN/CHN/
   RUS + 14 个亚洲背景国 + 塞尔维亚[南联盟]）生成**掩膜组**（SERBIA = 塞尔维亚 +
   门的内哥罗合并，1997 年南联盟）；IMF / EUU 为非领土政体，不给省份；
2. 读 Natural Earth 10m admin-1（``data/raw/ne_10m_admin_1.geojson``，离线），
   按 ``adm0_a3`` 过滤出 21 个政体的行政区单元并归到重叠面积最大的掩膜；
3. 治所表 ``data_pipeline/geo/seats/era4_seats.json``：
   * KOR 为**手工 6 道**（京畿/江原/忠清/全罗/庆尚/济州，由 17 个真实一级行政区
     合并而成），带 1997 金融危机产业锚点（首尔金融财阀总部、蔚山现代重工造船、
     浦项制铁、龟尾电子、大邱纺织、釜山港）；
   * 其余政体按「面积预算」自动选点：先用二分搜索求全局面积尺度 T，使总省数
     落在 300–400；单政体按掩膜面积 / T 决定省数，超大的行政区单元用
     :func:`province_lib.split_polygon_by_seats` 拆分，零碎单元按邻接贪心装箱，
     保证「政体内中位数 ±60%」面积带 ≥70% 落带；
4. 几何 = 单元并集 ∩ 底图掩膜（底图有而 NE 没覆盖的面积按最近省份回填，面积守恒），
   小省并入同政体共享边界最长的邻居，简化 → 先到先得差集 → 缝隙回填 → 网格吸附；
5. 经 :mod:`data_pipeline.geo.build_provinces` 输出 6 类资产（含
   ``country-borders.geojson`` / ``country-inner-buffers.geojson`` /
   ``province-lines.geojson`` / ``adjacency.json``），最后
   :func:`bake_webgl_maps.bake_era` 重烘 era4 WebGL 贴图。

全部离线、确定性（固定排序键、无随机数），重复运行幂等。

运行::

    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_provinces_era4
    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_provinces_era4 --refresh-seats
    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_provinces_era4 --no-bake
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 脚本直跑兜底
    sys.path.insert(0, str(ROOT))

from shapely import set_precision  # noqa: E402
from shapely.geometry import Point, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402

from data_pipeline.geo import build_provinces as bp  # noqa: E402
from data_pipeline.geo import province_lib as pl  # noqa: E402

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

ERA_KEY = "era4"
ERA_ID = "era4_modern"
ERA_NUMBER = 4
ERA_PREFIX = "ERA4"

#: 主政体计划省数（合并损耗后最终约 680 省）；加世界背景后总量目标约 978（见
#: ``BACKGROUND_TARGET_TOTAL``），控制在前端 LUT 1023 以内。
TOTAL_RANGE = (720, 900)
TARGET_TOTAL = 800

#: 单政体省份数上限（防止美国/俄罗斯吃掉全部预算）
MAX_PER_OWNER = 120

#: 面积带（政体内中位数 ±60%）
AREA_BAND = (0.4, 1.6)

MIN_FEATURE_AREA = 0.02  # deg²：底图要素过小不成组
MIN_CELL_AREA = 1e-4  # deg²：省份面积下限
MIN_UNIT_OVERLAP = 0.02  # admin-1 单元与掩膜重叠不足 2% 视为无主

GEOMETRY_BUDGET_BYTES = 3500 * 1024

ADMIN_PRESIMPLIFY = 0.01
SIMPLIFY_LADDER = (*pl.TOLERANCE_LADDER, 0.25, 0.35, 0.5)

#: 单元贪心装箱时的跨海/跨山桥接距离（deg）
ISLAND_BRIDGE = 0.35

#: 一个行政区单元最大拆分数（防止萨哈/阿拉斯加被拆出几十个碎片）
MAX_SPLIT_PIECES = 24

#: 底图 / NE 数据源与输出
BASE_MAP = "data/maps/world_1994.geojson"
ADMIN_SOURCE = "data/raw/ne_10m_admin_1.geojson"
CONFIG = "backend/era_configs/era4_expansion.json"
SEATS_PATH = "data_pipeline/geo/seats/era4_seats.json"
OUTPUT_DIR = "data/maps/era4"

# --------------------------------------------------------------------------- #
# 目标政体：底图码 + Natural Earth adm0_a3 + 1997 年发展基线
# （1997 背景：东亚金融危机；HK 已回归中国；澳门仍属葡萄牙；南联盟 = 塞+黑）
# --------------------------------------------------------------------------- #

OWNER_SPECS: dict[str, dict[str, Any]] = {
    "KOR": dict(
        display="韩国",
        geo_codes=("KOR",),
        adm0_a3=("KOR",),
        baseline=60.0,  # 手工治所自带锚点，基线仅兜底
    ),
    "PRK": dict(display="朝鲜", geo_codes=("KOREAD",), adm0_a3=("PRK",), baseline=11.0),
    "USA": dict(display="美国", geo_codes=("USA",), adm0_a3=("USA",), baseline=78.0),
    "JPN": dict(display="日本", geo_codes=("JPN",), adm0_a3=("JPN",), baseline=74.0),
    "CHN": dict(display="中国", geo_codes=("CHN",), adm0_a3=("CHN",), baseline=32.0),
    "RUS": dict(display="俄罗斯", geo_codes=("RUSSIA",), adm0_a3=("RUS",), baseline=30.0),
    "INDIA": dict(display="印度", geo_codes=("INDIA",), adm0_a3=("IND",), baseline=16.0),
    "INDONE": dict(display="印度尼西亚", geo_codes=("INDONE",), adm0_a3=("IDN",), baseline=21.0),
    "THAILA": dict(display="泰国", geo_codes=("THAILA",), adm0_a3=("THA",), baseline=27.0),
    "VIETNA": dict(display="越南", geo_codes=("VIETNA",), adm0_a3=("VNM",), baseline=18.0),
    "PHILIP": dict(display="菲律宾", geo_codes=("PHILIP",), adm0_a3=("PHL",), baseline=20.0),
    "MALAYS": dict(display="马来西亚", geo_codes=("MALAYS",), adm0_a3=("MYS",), baseline=32.0),
    "MONGOL": dict(display="蒙古", geo_codes=("MONGOL",), adm0_a3=("MNG",), baseline=8.0),
    "KAZAKH": dict(display="哈萨克斯坦", geo_codes=("KAZAKH",), adm0_a3=("KAZ",), baseline=24.0),
    "PAKIST": dict(display="巴基斯坦", geo_codes=("PAKIST",), adm0_a3=("PAK",), baseline=17.0),
    "BANGLA": dict(display="孟加拉国", geo_codes=("BANGLA",), adm0_a3=("BGD",), baseline=12.0),
    "BURMA": dict(display="缅甸", geo_codes=("BURMA",), adm0_a3=("MMR",), baseline=10.0),
    "CAMBOD": dict(display="柬埔寨", geo_codes=("CAMBOD",), adm0_a3=("KHM",), baseline=9.0),
    "LAOS": dict(display="老挝", geo_codes=("LAOS",), adm0_a3=("LAO",), baseline=9.0),
    "AFGHAN": dict(display="阿富汗", geo_codes=("AFGHAN",), adm0_a3=("AFG",), baseline=6.0),
    # 1997 年南斯拉夫联盟共和国 = 塞尔维亚 + 门的内哥罗（黑山），单一政体
    "SERBIA": dict(
        display="南斯拉夫",
        geo_codes=("SERBIA", "MONTEN"),
        adm0_a3=("SRB", "MNE"),
        baseline=26.0,
    ),
}

#: 1997 世界背景政体：不在 21 个主政体内的底图国家/属地。名称由底图属性填充。
BACKGROUND_NAMES: dict[str, str] = {}

#: 世界背景总量目标（含 21 主政体）：在前端 LUT 1023 上限内取 978。
BACKGROUND_TARGET_TOTAL = 978

#: 优先展开真实一级行政区的背景政体：底图码 -> Natural Earth ``adm0_a3``。
#: 名单为题面点名的欧洲/非洲中东/美洲大洋洲主要国家；其余背景政体与微型
#: 国家仍为 1 省。瑞士底图要素退化（单点），其几何由 NE 单元并集恢复。
BACKGROUND_ADMIN1: dict[str, str] = {
    # 欧洲
    "FRANCE": "FRA", "GERMAN": "DEU", "UNITEDKI": "GBR", "ITALY": "ITA",
    "SPAIN": "ESP", "POLAND": "POL", "UKRAIN": "UKR", "TURKEY": "TUR",
    "SWEDEN": "SWE", "NORWAY": "NOR", "FINLAN": "FIN", "ROMANI": "ROU",
    "GREECE": "GRC", "PORTUG": "PRT", "NETHER": "NLD", "BELGIU": "BEL",
    "SWITZE": "CHE", "AUSTRI": "AUT", "CZECHR": "CZE", "HUNGAR": "HUN",
    "IRELAN": "IRL", "DENMAR": "DNK", "BULGAR": "BGR", "CROATI": "HRV",
    "SLOVAK": "SVK", "SLOVEN": "SVN", "LITHUA": "LTU", "LATVIA": "LVA",
    "ESTONI": "EST", "BYELAR": "BLR", "ALBANI": "ALB", "BOSNIA": "BIH",
    "MACEDO": "MKD", "MOLDOV": "MDA",
    # 非洲 / 中东
    "EGYPT": "EGY", "ALGERI": "DZA", "MOROCC": "MAR", "NIGERI": "NGA",
    "SOUTHA": "ZAF", "ETHIOP": "ETH", "KENYA": "KEN", "TANZAN": "TZA",
    "SUDAN": "SDN", "SAUDIA": "SAU", "IRAN": "IRN", "IRAQ": "IRQ",
    "SYRIA": "SYR", "LIBYA": "LBY", "TUNISI": "TUN", "ANGOLA": "AGO",
    "MOZAMB": "MOZ", "MADAGA": "MDG", "GHANA": "GHA", "MALI": "MLI",
    "NIGER": "NER", "CHAD": "TCD", "UGANDA": "UGA", "SOMALI": "SOM",
    "YEMEN": "YEM", "JORDAN": "JOR", "ZAIRE": "COD", "ZAMBIA": "ZMB",
    "CAMERO": "CMR",
    # 大洋洲 / 美洲
    "AUSTRA": "AUS", "NEWZEA": "NZL", "CANADA": "CAN", "MEXICO": "MEX",
    "BRAZIL": "BRA", "ARGENT": "ARG", "CHILE": "CHL", "PERU": "PER",
    "COLOMB": "COL", "VENEZU": "VEN", "BOLIVI": "BOL", "ECUADO": "ECU",
    "URUGUA": "URY", "PARAGU": "PRY",
}


# --------------------------------------------------------------------------- #
# 地形规则表（按顺序命中；末尾兜底 plains）。bbox = (minx, miny, maxx, maxy)
# 要求：太白山脉/朝鲜半岛东部=mountains、沿海小块=coast（启发式）、华北平原=plains
# --------------------------------------------------------------------------- #

TERRAIN_RULES_ERA4: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("mountains", (127.0, 35.3, 129.7, 38.8)),  # 太白山脉（韩东南—朝鲜江原）
    ("mountains", (125.5, 40.5, 131.0, 43.6)),  # 长白山 / 盖马高原
    ("mountains", (130.0, 31.0, 146.0, 46.0)),  # 日本列岛山地
    ("mountains", (65.0, 25.0, 105.0, 40.0)),  # 喜马拉雅 / 帕米尔 / 青藏
    ("mountains", (74.0, 40.0, 82.5, 45.5)),  # 天山中段（伊犁—准噶尔阿拉套）
    ("mountains", (-115.0, 31.0, -104.0, 49.0)),  # 落基山
    ("mountains", (-84.0, 33.0, -75.0, 42.5)),  # 阿巴拉契亚
    ("hills", (18.5, 41.5, 23.5, 46.5)),  # 巴尔干 / 塞尔维亚山地
    ("plains", (113.5, 31.5, 120.8, 40.6)),  # 华北平原
    ("plains", (119.5, 40.0, 134.5, 48.5)),  # 东北平原（松辽）
    ("hills", (104.0, 21.5, 122.5, 33.5)),  # 江南丘陵
    ("hills", (105.0, 32.0, 125.0, 42.0)),  # 黄土高原 / 内蒙古高原南缘
    ("desert", (88.0, 40.0, 100.5, 47.5)),  # 戈壁
    ("desert", (55.0, 30.0, 80.0, 48.0)),  # 中亚沙漠（咸海—巴尔喀什）
    ("desert", (69.0, 24.0, 75.5, 30.0)),  # 塔尔沙漠
    ("plains", (76.5, 23.5, 89.5, 29.5)),  # 恒河平原
    ("hills", (72.5, 13.5, 81.5, 22.5)),  # 德干高原
    ("forest", (60.0, 52.0, 180.0, 75.0)),  # 西伯利亚针叶林
    ("forest", (-170.0, 52.0, -130.0, 72.0)),  # 阿拉斯加
    ("forest", (92.0, 8.0, 109.0, 22.5)),  # 中南半岛季风林
    ("forest", (95.0, -8.0, 145.0, 12.0)),  # 马来群岛雨林
    ("forest", (117.0, 5.0, 127.5, 19.0)),  # 菲律宾群岛
    ("plains", (-104.0, 29.0, -96.0, 49.0)),  # 北美大平原
    ("plains", (124.3, 38.4, 127.2, 41.2)),  # 平安道/黄海西岸平原
    ("plains", (-180.0, -90.0, 180.0, 90.0)),  # 兜底
)


def terrain_for(geom: Any, rules: Sequence[tuple[str, tuple[float, float, float, float]]] = TERRAIN_RULES_ERA4) -> str:
    point = pl.representative_point(geom)
    x, y = float(point.x), float(point.y)
    if pl.area_deg2(geom) < 0.12:  # 沿海小块 → coast（与 _heuristic_terrain 一致）
        return "coast"
    for terrain, (minx, miny, maxx, maxy) in rules:
        if minx <= x <= maxx and miny <= y <= maxy:
            return terrain
    return "plains"


# --------------------------------------------------------------------------- #
# era4 手工治所表：韩国 6 道（17 个真实一级行政区合并）
# --------------------------------------------------------------------------- #


def _manual(
    code: str,
    name_zh: str,
    name_en: str,
    admin_name: str,
    units: Sequence[str],
    lng: float,
    lat: float,
    seat: str,
    region: str,
    **opts: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "code": code,
        "name_zh": name_zh,
        "name_en": name_en,
        "admin_name": admin_name,
        "owner": "KOR",
        "region": region,
        "lng": lng,
        "lat": lat,
        "seat": seat,
        "extra": {"units": list(units), "piece_of": None, "manual": True},
    }
    row.update({k: v for k, v in opts.items() if v not in (None, "")})
    return row


MANUAL_SEATS_ERA4: list[dict[str, Any]] = [
    _manual(
        "KOR-GYEONGGI",
        "京畿道",
        "Gyeonggi",
        "Gyeonggi",
        ["KOR-2498", "KOR-2497", "KOR-2495"],
        127.028, 37.263,
        "水原",
        "韩国",
        development=95, production=84, manpower=64, terrain="plains", fort_level=2,
        historical_note=(
            "1997 年大韩民国的金融与财阀中枢：首尔都会区集中全国约 1/4 人口与三星、"
            "现代、LG 总部，韩宝、起亚等大财团相继破产，1997-11-21 政府向 IMF 申请救助；"
            "仁川为西海岸门户港，1997-07-01 香港回归后东北亚金融格局重构。"
        ),
    ),
    _manual(
        "KOR-GANGWON",
        "江原道",
        "Gangwon",
        "Gangwon",
        ["KOR-2496"],
        127.730, 37.881,
        "春川",
        "韩国",
        development=46, production=38, manpower=40, terrain="mountains", fort_level=0,
        historical_note=(
            "太白山脉纵贯南北，雪岳山为国立公园度假胜地；旌善、太白煤田自 1980 年代末"
            "起持续衰落，春川、原州为机械与食品工业中心。"
        ),
    ),
    _manual(
        "KOR-CHUNGCHEONG",
        "忠清道",
        "Chungcheong",
        "Daejeon",
        ["KOR-2502", "KOR-2494", "KOR-2503", "KOR-5129"],
        127.384, 36.351,
        "大田",
        "韩国",
        development=62, production=56, manpower=46, terrain="plains", fort_level=1,
        historical_note=(
            "忠清北道 + 忠清南道合并省：大田广域市为大德研究开发特区（韩国『科学技术之都』），"
            "清州、天安为新兴产业带，锦江与牙山湾平原为粮食基地，鸡龙台驻扎韩国三军本部。"
        ),
    ),
    _manual(
        "KOR-JEOLLA",
        "全罗道",
        "Jeolla",
        "South Jeolla",
        ["KOR-2499", "KOR-2506", "KOR-2500"],
        126.853, 35.160,
        "光州",
        "韩国",
        development=52, production=46, manpower=44, terrain="plains", fort_level=0,
        historical_note=(
            "全罗北道 + 全罗南道合并省：西南粮仓（湖南平原为韩国水稻主产区），"
            "光阳制铁所与丽水炼油基地、群山出口工业区；1997 年光州工业圈仍在消化"
            "『地域差别』的政治遗产。"
        ),
    ),
    _manual(
        "KOR-GYEONGSANG",
        "庆尚道",
        "Gyeongsang",
        "North Gyeongsang",
        ["KOR-2509", "KOR-2505", "KOR-2507", "KOR-2508", "KOR-2504"],
        128.601, 35.871,
        "大邱",
        "韩国",
        development=74, production=96, manpower=60, terrain="hills", fort_level=1,
        historical_note=(
            "庆尚北道 + 庆尚南道合并省（含釜山/大邱/蔚山/浦项）：东南工业走廊——"
            "蔚山现代重工为世界最大造船厂，浦项制铁（POSCO）、龟尾电子工业区、"
            "大邱纤维纺织业、釜山港为韩国出口引擎；1997 年末出口下滑、造船订单锐减，"
            "危机重创重化工业带。"
        ),
    ),
    _manual(
        "KOR-JEJU",
        "济州道",
        "Jeju",
        "Jeju",
        ["KOR-2510"],
        126.531, 33.499,
        "济州",
        "韩国",
        development=44, production=36, manpower=30, terrain="coast", fort_level=0,
        historical_note=(
            "济州岛：韩国最大岛屿（2006 年设特别自治道），1997 年以柑橘、渔业与观光业为支柱，"
            "汉拿山（1947 米）为韩国最高峰。"
        ),
    ),
]

# --------------------------------------------------------------------------- #
# 朝鲜（PRK）：6 个手工省（平安/黄海/江原/慈江/两江/咸镜），1997 年苦难行军背景
# --------------------------------------------------------------------------- #


def _manual_prk(
    code: str,
    name_zh: str,
    name_en: str,
    admin_name: str,
    units: Sequence[str],
    lng: float,
    lat: float,
    seat: str,
    **opts: Any,
) -> dict[str, Any]:
    row = _manual(code, name_zh, name_en, admin_name, units, lng, lat, seat, "朝鲜", **opts)
    row["owner"] = "PRK"
    return row


MANUAL_SEATS_ERA4.extend(
    [
        _manual_prk(
            "PRK-PYONGAN",
            "平安道",
            "Pyeongan",
            "P'yongan-namdo",
            ["PRK-3305", "PRK-3312", "PRK-3313"],
            125.750, 39.030,
            "平壤",
            development=28, production=26, manpower=34, terrain="plains", fort_level=2,
            historical_note=(
                "朝鲜民主主义人民共和国首都圈（平安南道 + 平安北道 + 平壤直辖市）："
                "1994 年金日成逝世后由金正日『先军政治』接班，1997-10 就任朝鲜劳动党总书记；"
                "粮食危机（苦难行军）持续，南浦港为对外贸易窗口，平壤集中军需与轻工业。"
            ),
        ),
        _manual_prk(
            "PRK-HWANGHAE",
            "黄海道",
            "Hwanghae",
            "Hwanghae-namdo",
            ["PRK-3304", "PRK-3303"],
            125.910, 38.020,
            "海州",
            development=14, production=13, manpower=18, terrain="plains", fort_level=0,
            historical_note=(
                "黄海南北道：西海岸粮仓与黄海钢铁联合企业所（松林制铁），"
                "开城位于最南端、朝韩军事分界线（38 度线）近旁；1997 年海州港粮食援助卸货点。"
            ),
        ),
        _manual_prk(
            "PRK-KANGWON",
            "江原道",
            "Kangwon",
            "Kangwŏn-do",
            ["PRK-3308"],
            127.440, 39.160,
            "元山",
            development=12, production=11, manpower=15, terrain="mountains", fort_level=0,
            historical_note=(
                "朝鲜江原道：元山港为东海岸军港与粮食基地，金刚山旅游区（1998 年才对外开放）；"
                "太白山脉北段与朝鲜东部海岸平原。"
            ),
        ),
        _manual_prk(
            "PRK-CHAGANG",
            "慈江道",
            "Chagang",
            "Chagang-do",
            ["PRK-3310"],
            126.920, 40.980,
            "江界",
            development=10, production=10, manpower=14, terrain="mountains", fort_level=0,
            historical_note=(
                "慈江道：鸭绿江中游军需工业与林区，江界为军需工厂集中地，"
                "与中国吉林省接壤；山地占比逾九成。"
            ),
        ),
        _manual_prk(
            "PRK-RYANGGANG",
            "两江道",
            "Ryanggang",
            "Ryanggang",
            ["PRK-3314"],
            128.190, 41.240,
            "惠山",
            development=9, production=9, manpower=13, terrain="mountains", fort_level=0,
            historical_note=(
                "两江道：白头山（长白山）天池与惠山青年铜矿，1990 年代饥荒最严重的地区之一，"
                "中朝边境茂山铁矿（对岸）为对华贸易要道。"
            ),
        ),
        _manual_prk(
            "PRK-HAMGYONG",
            "咸镜道",
            "Hamgyong",
            "Hamgyŏng-bukto",
            ["PRK-3307", "PRK-3311", "PRK-5495"],
            129.430, 42.920,
            "清津",
            development=15, production=14, manpower=18, terrain="mountains", fort_level=0,
            historical_note=(
                "咸镜南北道 + 罗先直辖市：清津为金策制铁所与化工基地，1990 年代重工业几近崩溃、"
                "饥荒重灾区；罗先（罗津-先锋）1991 年设自由经济贸易地带；兴南肥料/维尼纶联合企业"
                "在咸镜南道。"
            ),
        ),
    ]
)

# --------------------------------------------------------------------------- #
# 中国（CHN）：海南 / 台湾独立设省，香港 / 澳门独立设区（手工省级单元）
# --------------------------------------------------------------------------- #


def _manual_chn(
    code: str,
    name_zh: str,
    name_en: str,
    admin_name: str,
    units: Sequence[str],
    lng: float,
    lat: float,
    seat: str,
    **opts: Any,
) -> dict[str, Any]:
    row = _manual(code, name_zh, name_en, admin_name, units, lng, lat, seat, "中国", **opts)
    row["owner"] = "CHN"
    return row


MANUAL_SEATS_ERA4.extend(
    [
        _manual_chn(
            "CHN-HAINAN",
            "海南省",
            "Hainan",
            "Hainan",
            ["CHN-1775"],
            110.320, 20.030,
            "海口",
            development=36, production=30, manpower=30, terrain="coast", fort_level=1,
            historical_note="海南岛，1988 年建省，1997 年以旅游、橡胶与热带农业为支柱，海口为省会。",
        ),
        _manual_chn(
            "CHN-TAIWAN",
            "台湾省",
            "Taiwan",
            "Taipei City",
            [
                "TWN-1168", "TWN-1162", "TWN-1161", "TWN-1165", "TWN-1174", "TWN-1169",
                "TWN-1176", "TWN-1170", "TWN-1160", "TWN-1156", "TWN-1158", "TWN-1177",
                "TWN-1172", "TWN-1163", "TWN-1167", "TWN-1164", "TWN-3415", "TWN-3414",
                "TWN-1173", "TWN-1166", "TWN-1171",
            ],
            121.560, 25.030,
            "台北",
            development=58, production=50, manpower=44, terrain="hills", fort_level=1,
            historical_note=(
                "覆盖全岛及澎湖、金门等离岛的省级单元；本图按 1994 年底图边界并入中国版图绘制"
                "（1997 年由台湾当局实际管辖）。"
            ),
        ),
        _manual_chn(
            "CHN-HONGKONG",
            "香港特别行政区",
            "Hong Kong SAR",
            "Central and Western",
            [
                "HKG-5168", "HKG-5170", "HKG-5156", "HKG-5153", "HKG-5154", "HKG-5155",
                "HKG-5165", "HKG-5169", "HKG-5163", "HKG-5162", "HKG-5161", "HKG-5158",
                "HKG-5157", "HKG-5159", "HKG-5164", "HKG-5166", "HKG-5167", "HKG-5160",
            ],
            114.170, 22.320,
            "香港",
            development=88, production=62, manpower=34, terrain="coast", fort_level=0,
            historical_note=(
                "1997-07-01 香港回归中国，设香港特别行政区；亚洲金融危机中联系汇率制度"
                "经受投机冲击，维多利亚港为国际金融与转口贸易中心。"
            ),
        ),
        _manual_chn(
            "CHN-MACAO",
            "澳门",
            "Macao",
            "Macau",
            ["MAC+00?"],
            113.560, 22.150,
            "澳门",
            development=48, production=34, manpower=20, terrain="coast", fort_level=0,
            historical_note=(
                "澳门 1997 年仍为葡萄牙管治（1976 年《澳门组织章程》后称『葡萄牙管治下的"
                "中国领土』），将于 1999-12-20 回归中国并设澳门特别行政区。"
            ),
        ),
    ]
)

#: 关键点位注记：最终几何包含该点的省份会追加历史注记
POINT_NOTES: tuple[tuple[tuple[float, float], str], ...] = (
    (
        (114.170, 22.300),
        "1997-07-01 香港回归中国（此前为英国直辖殖民地），设香港特别行政区；"
        "亚洲金融危机中联系汇率制度经受投机冲击。",
    ),
    (
        (113.550, 22.300),  # 珠江口西岸（澳门对岸），点注记随所属省份落笔
        "澳门 1997 年仍为葡萄牙管治（1976 年《澳门组织章程》后称『葡萄牙管治下的中国领土』），"
        "将于 1999-12-20 回归中国。",
    ),
    (
        (121.000, 23.700),  # 台湾
        "台湾 1997 年由台湾当局实际管辖；本图按 1994 年底图边界并入中国版图绘制。",
    ),
    (
        (20.460, 44.820),
        "贝尔格莱德为南斯拉夫联盟共和国首都（1992 年由塞尔维亚与门的内哥罗组成），"
        "1997 年科索沃阿族武装冲突初起；米洛舍维奇任期于 7 月届满转任南联盟总统。",
    ),
)


# --------------------------------------------------------------------------- #
# 基础工具（与 era3 保持一致）
# --------------------------------------------------------------------------- #

ROOT = ROOT  # noqa: PLW0127 - 显式保留模块级 ROOT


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


def snap_valid(geom: Any) -> Any:
    """吸附到 4 位小数网格并保证合法（与 era3 / write_province_geojson 一致）。"""

    grid = 10.0 ** (-pl.COORD_DECIMALS)
    snapped = pl.clean(geom, 0.0)
    try:
        snapped = set_precision(snapped, grid)
    except Exception:  # pragma: no cover - GEOS 退化
        pass
    return pl.clean(snapped, 0.0)


def geometry_bytes(geoms: Iterable[Any]) -> int:
    payload = {"type": "FeatureCollection", "features": [{"geometry": pl.mapping(pl.round_coords(g))} for g in geoms]}
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# --------------------------------------------------------------------------- #
# 输入加载
# --------------------------------------------------------------------------- #


def load_base_features() -> dict[str, Any]:
    features: dict[str, Any] = {}
    for feature in read_features(BASE_MAP):
        code = pl.feature_code(feature)
        if not code:
            continue
        geom = pl.clean(pl.feature_geometry(feature))
        if geom.is_empty:
            continue
        existing = features.get(code)
        features[code] = _polys(unary_union([existing, geom])) if existing is not None else geom
    return features


def _stable_unit_bg(*parts: str) -> float:
    import hashlib

    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def load_background_world(
    base_features: Mapping[str, Any],
    existing_cells: Mapping[str, Any],
    admin: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """为 21 个主政体之外的 1997 国家/属地补背景省。

    背景政体不进入外交/战争注册表，但拥有省份几何、国名、颜色与地图标签，
    owner 仍用底图 code。``BACKGROUND_ADMIN1`` 名单内的优先国家按真实
    Natural Earth 一级行政区展开：单元（与国界的交集）多于配额时，
    最小的单元就近并入邻近单元直至配额；配额由国土面积与单元数加权、
    在 ``BACKGROUND_TARGET_TOTAL`` 总量内分配。其余背景政体与微型国家
    仍为 1 省；admin-1 无法匹配时同样保留 1 省。总量控制在 LUT 1023 内。
    """

    covered = {str(code) for spec in OWNER_SPECS.values() for code in spec["geo_codes"]}
    claimed = pl.clean(unary_union([*existing_cells.values()])) if existing_cells else None

    display_of: dict[str, str] = {}
    english_of: dict[str, str] = {}
    for feature in read_features(BASE_MAP):
        props = dict(feature.get("properties") or {})
        code0 = str(props.get("code") or "").strip().upper()
        if code0 and code0 not in display_of:
            display_of[code0] = str(props.get("display_name") or props.get("name") or code0)
            english_of[code0] = str(props.get("name") or code0)

    units_by_a3: dict[str, list[tuple[Mapping[str, Any], Any]]] = {}
    if admin:
        for unit in admin:
            props = unit.get("properties") or {}
            a3 = str(props.get("adm0_a3") or "").strip().upper()
            if a3:
                units_by_a3.setdefault(a3, []).append((props, unit["geometry"]))

    def _ne_union(a3: str) -> Any:
        parts = [geom for _props, geom in units_by_a3.get(a3, ())]
        return pl.clean(unary_union(parts)) if parts else None

    # 国别底图几何（先扣主政体已占面积）；优先国家底图退化时用 NE 并集恢复。
    country_geom: dict[str, Any] = {}
    for code in sorted(base_features):
        if code in covered or code in {"IMF", "EUU"} or code.startswith("BG"):
            continue
        geom = base_features[code]
        if claimed is not None:
            geom = pl.subtract(geom, claimed)
        if pl.area_deg2(geom) < MIN_FEATURE_AREA and code in BACKGROUND_ADMIN1:
            fallback = _ne_union(BACKGROUND_ADMIN1[code])
            if fallback is not None:
                geom = pl.clean(unary_union([geom, fallback]))
                if claimed is not None:
                    geom = pl.subtract(geom, claimed)
        if geom.is_empty or pl.area_deg2(geom) < MIN_FEATURE_AREA:
            continue
        country_geom[code] = geom

    def _kept_units(code: str, geom: Any) -> list[tuple[Mapping[str, Any], Any, float]]:
        a3 = BACKGROUND_ADMIN1.get(code, "")
        out: list[tuple[Mapping[str, Any], Any, float]] = []
        for props, unit_geom in units_by_a3.get(a3, ()):
            inter = pl.clip_to(unit_geom, geom)
            area = pl.area_deg2(inter)
            if not inter.is_empty and area >= 0.02:
                out.append((props, inter, area))
        return out

    prio_codes = [code for code in sorted(country_geom) if code in BACKGROUND_ADMIN1]
    kept_by_code = {code: _kept_units(code, country_geom[code]) for code in prio_codes}
    nonprio_count = len([code for code in country_geom if code not in BACKGROUND_ADMIN1])

    # 配额：总量目标减主政体现有省与非优先背景省后，按 面积^0.35 × 单元数^0.30 分配。
    budget = BACKGROUND_TARGET_TOTAL - len(existing_cells) - nonprio_count
    alloc: dict[str, int] = {}
    if prio_codes and budget >= 1:
        weights: dict[str, float] = {}
        for code in prio_codes:
            area_c = pl.area_deg2(country_geom[code])
            weights[code] = (max(area_c, 1e-6) ** 0.35) * (max(len(kept_by_code[code]), 1) ** 0.30)
        total_weight = sum(weights.values()) or 1.0

        def _min_alloc(code: str) -> int:
            return 2 if (pl.area_deg2(country_geom[code]) >= 4.0 and len(kept_by_code[code]) >= 2) else 1

        def _cap_alloc(code: str) -> int:
            return max(_min_alloc(code), min(len(kept_by_code[code]) or 1, 24))

        for code in prio_codes:
            want = int(round(budget * weights[code] / total_weight))
            alloc[code] = max(_min_alloc(code), min(_cap_alloc(code), want))
        guard = 0
        while sum(alloc.values()) > budget and guard < 10000:
            guard += 1
            candidates = [c for c in prio_codes if alloc[c] > _min_alloc(c)]
            if not candidates:
                break
            pick = max(candidates, key=lambda c: (alloc[c] - _min_alloc(c), weights[c], c))
            alloc[pick] -= 1
        guard = 0
        while sum(alloc.values()) < budget and guard < 10000:
            guard += 1
            candidates = [c for c in prio_codes if alloc[c] < _cap_alloc(c)]
            if not candidates:
                break
            pick = max(candidates, key=lambda c: (weights[c] / max(alloc[c], 1), c))
            alloc[pick] += 1

    seats: list[Any] = []
    cells: dict[str, Any] = {}
    for code in sorted(country_geom):
        display = display_of.get(code) or code
        BACKGROUND_NAMES[code] = display
        geom = country_geom[code]
        if claimed is not None:
            geom = pl.subtract(geom, claimed)
        if geom.is_empty or pl.area_deg2(geom) < MIN_FEATURE_AREA:
            continue

        clusters: list[tuple[Any, Mapping[str, Any], float]] | None = None
        if code in BACKGROUND_ADMIN1 and admin:
            kept = _kept_units(code, geom)
            if kept:
                clusters = [(g, p, a) for p, g, a in kept]
                target_n = max(1, alloc.get(code, 1))
                # 最小的单元就近合并，直至达到配额（种子取较大单元，保持真实地名）。
                while len(clusters) > target_n:
                    seed_name = lambda item: str(item[1].get("name") or "")
                    smallest = min(range(len(clusters)), key=lambda i: (clusters[i][2], seed_name(clusters[i])))
                    point = pl.representative_point(clusters[smallest][0])
                    others = [j for j in range(len(clusters)) if j != smallest]
                    nearest = min(
                        others,
                        key=lambda j: (
                            point.distance(pl.representative_point(clusters[j][0])),
                            seed_name(clusters[j]),
                        ),
                    )
                    g_small, _p_small, a_small = clusters[smallest]
                    g_near, p_near, a_near = clusters[nearest]
                    seed_props = clusters[smallest][1] if a_small > a_near else p_near
                    merged = (pl.clean(unary_union([g_small, g_near])), seed_props, a_small + a_near)
                    clusters = [item for k, item in enumerate(clusters) if k not in (smallest, nearest)]
                    clusters.append(merged)
                # 国界内未被任何单元覆盖的残余就近补给（面积守恒）。
                if clusters:
                    covered_union = unary_union([g for g, _p, _a in clusters])
                    remainder = geom.difference(covered_union)
                    for piece in _parts(remainder):
                        if piece.area < 1e-6:
                            continue
                        centre = pl.representative_point(piece)
                        best = min(
                            range(len(clusters)),
                            key=lambda j: (centre.distance(pl.representative_point(clusters[j][0])), j),
                        )
                        g0, p0, a0 = clusters[best]
                        clusters[best] = (pl.clean(unary_union([g0, piece])), p0, a0 + piece.area)

        if clusters:
            used_zh_local: set[str] = set()
            ordered = sorted(
                clusters,
                key=lambda item: str(item[1].get("name_zh") or item[1].get("name") or display),
            )
            for order_index, (cluster_geom, props, _area) in enumerate(ordered, start=1):
                if cluster_geom.is_empty or pl.area_deg2(cluster_geom) < MIN_CELL_AREA:
                    continue
                raw_zh = str(props.get("name_zh") or props.get("name_en") or props.get("name") or display).strip()
                zh = _strip_admin_suffix(raw_zh) or raw_zh
                if zh in used_zh_local:
                    zh = f"{zh}·{display}"
                used_zh_local.add(zh)
                en = str(props.get("name_en") or props.get("name") or display).strip()
                point = pl.representative_point(cluster_geom)
                cluster_area = pl.area_deg2(cluster_geom)
                jitter = _stable_unit_bg(code, zh)
                seat = pl.Seat(
                    code=f"W_{code}_{order_index:02d}",
                    name_en=en,
                    name_zh=zh,
                    lng=float(point.x),
                    lat=float(point.y),
                    owner=code,
                    region=display,
                    seat=zh,
                    development=min(70.0, max(5.0, 5.0 + math.sqrt(cluster_area) * 3.0 + jitter * 6.0)),
                    production=min(65.0, max(5.0, 5.0 + math.sqrt(cluster_area) * 2.5 + jitter * 5.0)),
                    manpower=min(85.0, max(5.0, 5.0 + math.sqrt(cluster_area) * 4.0 + jitter * 7.0)),
                    terrain=terrain_for(cluster_geom),
                    note=f"1997 年世界背景政体：{display}一级行政区「{raw_zh}」。",
                )
                seats.append(seat)
                cells[seat.code] = cluster_geom
            if cells:
                claimed = pl.clean(unary_union([claimed, geom])) if claimed is not None else geom
                continue

        point = geom.representative_point()
        area = pl.area_deg2(geom)
        seat = pl.Seat(
            code=f"W_{code}",
            name_en=english_of.get(code, display),
            name_zh=display,
            lng=float(point.x),
            lat=float(point.y),
            owner=code,
            region=display,
            seat=display,
            development=min(55.0, max(5.0, 5.0 + math.sqrt(area) * 3.0)),
            production=min(50.0, max(5.0, 5.0 + math.sqrt(area) * 2.5)),
            manpower=min(80.0, max(5.0, 5.0 + math.sqrt(area) * 4.0)),
            terrain=terrain_for(geom),
            note=f"1997 年世界背景政体：{display}。",
        )
        seats.append(seat)
        cells[seat.code] = geom
        claimed = pl.clean(unary_union([claimed, geom])) if claimed is not None else geom
    return seats, cells


def load_admin_units() -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    for feature in read_features(ADMIN_SOURCE):
        geom = pl.clean(pl.feature_geometry(feature), ADMIN_PRESIMPLIFY)
        if geom.is_empty or geom.area < 1e-5:
            continue
        features.append({"properties": dict(feature.get("properties") or {}), "geometry": geom})
    return features


def build_owner_masks(base_features: Mapping[str, Any], admin: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """owner → 掩膜几何（SERBIA = SERBIA + MONTEN）。

    底图（1994）边界与 Natural Earth 之间存在局部出入（如中朝图们江口）：
    对“确认属于该政体”的 admin-1 单元（与底图掩膜重叠 ≥ 5%），用完整单元
    外扩掩膜，并从其它政体掩膜中扣除，保证底图误差不会把邻国土地划进来
    （NE 中 Crimea 的 adm0_a3 为 RUS，但与 1994 底图俄罗斯掩膜无重叠，
    不会被外扩，克里米亚在 era4 仍属乌克兰底图绘制范围）。
    """

    owner_by_a3: dict[str, str] = {}
    for owner, spec in OWNER_SPECS.items():
        for a3 in spec["adm0_a3"]:
            owner_by_a3[a3] = owner
    # 1994 底图把台湾/香港/澳门画在中国版图内：三者 NE 单元归 CHN（手工设省/特区）。
    owner_by_a3.update({"TWN": "CHN", "HKG": "CHN", "MAC": "CHN"})

    masks: dict[str, Any] = {}
    for owner, spec in OWNER_SPECS.items():
        parts = [base_features[code] for code in spec["geo_codes"] if code in base_features]
        missing = [code for code in spec["geo_codes"] if code not in base_features]
        if missing:
            raise ValueError(f"owner {owner}: 底图 {BASE_MAP} 缺少码 {missing}")
        masks[owner] = pl.clean(unary_union(parts))

    extensions: dict[str, list[Any]] = {owner: [] for owner in masks}
    for unit in admin:
        a3 = str((unit.get("properties") or {}).get("adm0_a3") or "")
        owner = owner_by_a3.get(a3)
        if owner is None:
            continue
        geom = unit["geometry"]
        try:
            overlap = geom.intersection(masks[owner]).area
        except Exception:  # pragma: no cover - GEOS 退化
            continue
        # 台湾/香港/澳门三地按 1994 底图归中国：澳门底图要素缺失，强制纳入掩膜。
        forced = owner == "CHN" and a3 in ("TWN", "HKG", "MAC")
        if forced or (overlap >= 0.05 * geom.area and overlap > 1e-6):
            extensions[owner].append(geom)

    extended: dict[str, Any] = {}
    for owner in sorted(masks):
        geom = pl.clean(unary_union([masks[owner], *extensions[owner]])) if extensions[owner] else masks[owner]
        others_ext = [
            part
            for other in sorted(masks)
            if other != owner
            for part in extensions[other]
        ]
        if others_ext:
            geom = pl.subtract(geom, unary_union(others_ext))
        extended[owner] = geom
    return extended


def classify_admin_units(admin: Sequence[Mapping[str, Any]], masks: Mapping[str, Any]) -> list[str | None]:
    """每个 admin-1 单元归到重叠面积最大的政体掩膜；重叠不足阈值视为无主。

    优先按 ``adm0_a3`` 归属（只要与该政体掩膜有任何重叠），避免底图边界
    误差把罗先（Rasŏn）这类边境小单元划给邻国。
    """

    owner_by_a3: dict[str, str] = {}
    for owner, spec in OWNER_SPECS.items():
        for a3 in spec["adm0_a3"]:
            owner_by_a3[a3] = owner
    owner_by_a3.update({"TWN": "CHN", "HKG": "CHN", "MAC": "CHN"})
    owners = sorted(masks)
    geoms = [masks[owner] for owner in owners]
    tree = STRtree(geoms)
    assignment: list[str | None] = []
    for unit in admin:
        geom = unit["geometry"]
        a3 = str((unit.get("properties") or {}).get("adm0_a3") or "")
        preferred = owner_by_a3.get(a3)
        if preferred is not None:
            try:
                if geom.intersection(masks[preferred]).area > 1e-6:
                    assignment.append(preferred)
                    continue
            except Exception:  # pragma: no cover - GEOS 退化
                pass
        best_owner: str | None = None
        best_area = 0.0
        for hit in tree.query(geom):
            index = int(hit)
            try:
                overlap = geom.intersection(geoms[index]).area
            except Exception:  # pragma: no cover - GEOS 退化
                continue
            if overlap > best_area + 1e-12:
                best_owner, best_area = owners[index], overlap
        if best_owner is None or best_area < MIN_UNIT_OVERLAP * max(geom.area, 1e-9):
            assignment.append(None)
        else:
            assignment.append(best_owner)
    return assignment


# --------------------------------------------------------------------------- #
# 面积预算 + 单元装箱 + 拆分规划（治所表构造）
# --------------------------------------------------------------------------- #


def _unit_sort_key(admin: Sequence[Mapping[str, Any]], index: int) -> tuple[float, str]:
    props = admin[index].get("properties") or {}
    return (pl.area_deg2(admin[index]["geometry"]), _norm(str(props.get("name") or "")))


def _unit_adjacency(
    admin: Sequence[Mapping[str, Any]], units: Sequence[int], *, bridge: float = ISLAND_BRIDGE
) -> dict[int, set[int]]:
    """admin-1 单元邻接图：共享边界 >= 0.005 或距离 <= bridge（跨海峡视为可拼装）。"""

    shapes = [admin[index]["geometry"] for index in units]
    tree = STRtree(shapes)
    out: dict[int, set[int]] = {index: set() for index in units}
    for position, index in enumerate(units):
        geom = shapes[position]
        for hit in tree.query(geom):
            hit = int(hit)
            other = units[hit]
            if other == index:
                continue
            other_geom = shapes[hit]
            try:
                shared = geom.boundary.intersection(other_geom.boundary).length
            except Exception:  # pragma: no cover - GEOS 退化
                shared = 0.0
            if shared >= 0.005 or (bridge > 0 and geom.distance(other_geom) <= bridge):
                out[index].add(other)
    return out


def pack_units(
    admin: Sequence[Mapping[str, Any]],
    units: Sequence[int],
    target: float,
    adjacency: Mapping[int, set[int]],
) -> list[list[int]]:
    """面积预算贪心装箱：按面积降序开簇，沿单元邻接图吸收相邻单元，直到达到预算。"""

    remaining = sorted(units, key=lambda index: (-_unit_sort_key(admin, index)[0], _unit_sort_key(admin, index)[1]))
    remaining_set = set(remaining)
    area_of = {index: pl.area_deg2(admin[index]["geometry"]) for index in units}
    clusters: list[list[int]] = []
    while remaining_set:
        seed = max(remaining_set, key=lambda index: (area_of[index], -index))
        cluster = [seed]
        cluster_area = area_of[seed]
        remaining_set.discard(seed)
        cap = 1.25 * target
        while True:
            neighbours: set[int] = set()
            for member in cluster:
                neighbours |= set(adjacency.get(member, ()))
            candidates = [
                index
                for index in sorted(neighbours & remaining_set)
                if cluster_area + area_of[index] <= cap
            ]
            if candidates:
                pick = max(candidates, key=lambda index: (area_of[index], -index))
                cluster.append(pick)
                cluster_area += area_of[pick]
                remaining_set.discard(pick)
                continue
            if cluster_area >= 0.55 * target:
                break
            if cap < 1.65 * target:
                cap = 1.65 * target
                continue
            break
        clusters.append(cluster)
    return clusters


def _strip_admin_suffix(name: str) -> str:
    for suffix in ("特别行政区", "自治州", "自治区", "自治省", "共和国", "边疆区", "自治道", "广域市", "特别市", "直辖区", "地区", "州", "省", "道", "府", "县", "郡", "市"):
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return name


#: 16 方位（自东逆时针）：大单元拆片按点位落入的罗盘扇区命名，
#: 避免同一大单元的十余片全部挤在“西南部·N”的编号占位名里。
_DIRECTION16_ZH: tuple[str, ...] = (
    "东", "东偏北", "东北", "北偏东", "北", "北偏西", "西北", "西偏北",
    "西", "西偏南", "西南", "南偏西", "南", "南偏东", "东南", "东偏南",
)
_DIRECTION16_EN: tuple[str, ...] = (
    "E", "ENE", "NE", "NNE", "N", "NNW", "NW", "WNW",
    "W", "WSW", "SW", "SSW", "S", "SSE", "SE", "ESE",
)


def _direction_word(point: Point, centroid: Point) -> str:
    dx = point.x - centroid.x
    dy = point.y - centroid.y
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return "中"
    import math

    index = int(round(math.degrees(math.atan2(dy, dx)) / 22.5)) % 16
    return _DIRECTION16_ZH[index]


def _direction_en(word: str) -> str:
    if word == "中":
        return "C"
    return _DIRECTION16_EN[_DIRECTION16_ZH.index(word)]


def _interior_points(geom: Any, count: int) -> list[Point]:
    """确定性采样：多面 polylabel + 网格过滤，再最远点采样取 count 个内点。"""

    parts = _parts(geom)
    candidates: list[Point] = []
    for part in parts:
        try:
            anchor = pl.polylabel_anchor(part)
            candidates.append(Point(anchor[0], anchor[1]))
        except Exception:  # pragma: no cover - polylabel 偶发失败
            candidates.append(pl.representative_point(part))
    if len(candidates) < count:
        minx, miny, maxx, maxy = geom.bounds
        step = max((geom.area / max(count, 1)) ** 0.5 / 2.0, 0.08)
        rows = int((maxy - miny) / step) + 1
        cols = int((maxx - minx) / step) + 1
        for row in range(rows):
            for col in range(cols):
                point = Point(minx + (col + 0.5) * step, miny + (row + 0.5) * step)
                if len(candidates) >= count + 400:  # 候选上限，保证速度
                    break
                if geom.contains(point):
                    candidates.append(point)
    if not candidates:
        return [pl.representative_point(geom)]
    # 去重（同点）
    unique: list[Point] = []
    seen: set[tuple[float, float]] = set()
    for point in candidates:
        key = (round(point.x, 4), round(point.y, 4))
        if key in seen:
            continue
        seen.add(key)
        unique.append(point)
    if len(unique) <= count:
        return sorted(unique, key=lambda p: (p.x, p.y))
    # 最远点采样：先取最靠近质心的点，再反复取离已选点集最远者（并列取 x,y 最小）
    centroid = geom.centroid
    chosen = [min(unique, key=lambda p: (p.distance(centroid), p.x, p.y))]
    while len(chosen) < count:
        best_point, best_distance = None, -1.0
        for point in unique:
            distance = min(point.distance(c) for c in chosen)
            if distance > best_distance + 1e-12:
                best_point, best_distance = point, distance
        if best_point is None:  # pragma: no cover
            break
        chosen.append(best_point)
    return sorted(chosen, key=lambda p: (p.x, p.y))


def plan_owner_seats(
    owner: str,
    admin: Sequence[Mapping[str, Any]],
    unit_indexes: Sequence[int],
    mask: Any,
    count: int,
    *,
    used_names: set[str],
) -> list[dict[str, Any]]:
    """为政体规划 ``count`` 个自动治所：超大单元拆分 + 零碎单元贪心装箱。"""

    spec = OWNER_SPECS[owner]
    region = str(spec["display"])
    rows: list[dict[str, Any]] = []
    if not unit_indexes or count <= 0:
        return rows
    mask_area = pl.area_deg2(mask)
    target = mask_area / max(count, 1)

    area_of = {index: pl.area_deg2(admin[index]["geometry"]) for index in unit_indexes}
    oversized = sorted(
        (index for index in unit_indexes if area_of[index] >= 1.7 * target),
        key=lambda index: (-area_of[index], _norm(str((admin[index]["properties"] or {}).get("name") or ""))),
    )
    normal = [index for index in unit_indexes if index not in set(oversized)]
    adjacency = _unit_adjacency(admin, unit_indexes)

    # --- 超大单元：拆成 n 片，每片一个治所 -------------------------------
    claimed: dict[int, int] = {}
    for index in oversized:
        pieces = max(2, int(round(area_of[index] / target)))
        pieces = min(pieces, MAX_SPLIT_PIECES, len(unit_indexes) - len(claimed))
        if pieces <= 1:
            normal.append(index)
            continue
        claimed[index] = pieces
        parent_props = admin[index]["properties"] or {}
        parent_zh = str(parent_props.get("name_zh") or "").strip() or str(parent_props.get("name") or region)
        parent_en = str(parent_props.get("name_en") or parent_props.get("name") or owner)
        base_zh = _strip_admin_suffix(parent_zh)
        base_en = _strip_admin_suffix(parent_en)
        points = _interior_points(admin[index]["geometry"], pieces)
        centroid = admin[index]["geometry"].centroid
        for order, point in enumerate(points, start=1):
            word = _direction_word(point, centroid)
            zh = f"{base_zh}{word}部"
            suffix = 2
            while zh in used_names:
                zh = f"{base_zh}{word}部·{suffix}"
                suffix += 1
            used_names.add(zh)
            rows.append(
                {
                    "code": f"{owner}S{len(rows) + 1:02d}",
                    "name_zh": zh,
                    "name_en": f"{base_en} ({_direction_en(word)})" if base_en else owner,
                    "admin_name": str(parent_props.get("name") or ""),
                    "owner": owner,
                    "region": region,
                    "lng": round(float(point.x), 4),
                    "lat": round(float(point.y), 4),
                    "seat": zh,
                    "terrain": terrain_for(admin[index]["geometry"]),
                    "extra": {"units": [], "piece_of": str(parent_props.get("adm1_code") or ""), "manual": False},
                }
            )

    # --- 零碎单元：贪心装箱成簇，每簇一个治所 ---------------------------
    clusters = pack_units(admin, normal, target, adjacency)
    for cluster in clusters:
        seed = max(cluster, key=lambda index: (area_of[index], -index))
        props = admin[seed]["properties"] or {}
        zh = str(props.get("name_zh") or "").strip() or str(props.get("name") or "").strip()
        if not zh:
            zh = str(props.get("name_en") or props.get("name") or region)
        if not zh:
            zh = region
        original = zh
        suffix = 2
        while zh in used_names:
            zh = f"{original}·{region}" if f"{original}·{region}" not in used_names else f"{original}·{region}{suffix}"
            suffix += 1
        used_names.add(zh)
        anchor = pl.polylabel_anchor(admin[seed]["geometry"])
        rows.append(
            {
                "code": f"{owner}S{len(rows) + 1:02d}",
                "name_zh": zh,
                "name_en": str(props.get("name_en") or props.get("name") or owner),
                "admin_name": str(props.get("name") or ""),
                "owner": owner,
                "region": region,
                "lng": round(float(anchor[0]), 4),
                "lat": round(float(anchor[1]), 4),
                "seat": zh,
                "terrain": terrain_for(admin[seed]["geometry"]),
                "extra": {
                    "units": [str((admin[index]["properties"] or {}).get("adm1_code") or "") for index in sorted(cluster)],
                    "piece_of": None,
                    "manual": False,
                },
            }
        )
    return rows


def build_seats(
    admin: Sequence[Mapping[str, Any]],
    masks: Mapping[str, Any],
    assignment: Sequence[str | None],
    *,
    target: int = TARGET_TOTAL,
) -> dict[str, Any]:
    """手工行（KOR 6 道）+ 预算自动行 → era4_seats.json。"""

    manual = [dict(row) for row in MANUAL_SEATS_ERA4]
    manual_units: set[int] = set()
    code_to_index: dict[str, int] = {}
    for index, unit in enumerate(admin):
        unit_code = str((unit.get("properties") or {}).get("adm1_code") or "")
        if unit_code:
            code_to_index[unit_code] = index

    # 手工行解析：校验 admin_name 可在 NE 中匹配（match_admin_units 同策略），
    # 并把簇成员 (extra.units) 映射回 admin 索引。
    for row in manual:
        if "lng" not in row or "lat" not in row:
            raise ValueError(f"手工治所 {row['code']} 缺少 lng/lat")
        for unit_code in row["extra"]["units"]:
            index = code_to_index.get(str(unit_code))
            if index is None:
                raise ValueError(f"手工治所 {row['code']}: admin-1 找不到单元 {unit_code}")
            manual_units.add(index)

    owners = sorted({owner for owner in assignment if owner is not None})
    missing = sorted(set(OWNER_SPECS) - set(owners))
    if missing:
        raise ValueError(f"以下政体没有任何 admin-1 单元落在掩膜内：{missing}")

    owner_units: dict[str, list[int]] = {owner: [] for owner in owners}
    for index, owner in enumerate(assignment):
        if owner is not None and index not in manual_units:
            owner_units[owner].append(index)

    manual_count = {owner: 0 for owner in OWNER_SPECS}
    for row in manual:
        manual_count[str(row["owner"])] += 1

    def desired(owner: str, scale: float) -> int:
        candidates = owner_units.get(owner) or []
        if not candidates:
            return 0
        area = pl.area_deg2(masks[owner])
        want = max(1, int(round(area / scale))) - manual_count.get(owner, 0)
        # 不再以候选单元数封顶：大政体（美/中/俄/印）配额可超过其 admin-1
        # 单元数，超额部分由 plan_owner_seats 拆分大单元成多片实现。
        return max(0, min(MAX_PER_OWNER, want))

    def total_for(scale: float) -> int:
        total = len(manual)
        for owner in owners:
            total += desired(owner, scale)
        return total

    lo, hi = 0.5, 400.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if total_for(mid) > target:
            lo = mid
        else:
            hi = mid
    scale = hi
    total = total_for(scale)
    if not (TOTAL_RANGE[0] <= total <= TOTAL_RANGE[1]):
        raise ValueError(f"面积预算失败：总省数 {total} 超出 {TOTAL_RANGE}（scale={scale:.2f}）")
    _log(f"  · 面积预算尺度 T={scale:.2f} deg²，预算省数 {total}（目标 {target}）")

    auto_rows: list[dict[str, Any]] = []
    used_names = {str(row["name_zh"]) for row in manual}
    for owner in owners:
        want = desired(owner, scale)
        rows = plan_owner_seats(owner, admin, owner_units[owner], masks[owner], want, used_names=used_names)
        auto_rows.extend(rows)

    return {
        "era_id": ERA_ID,
        "generated_by": "data_pipeline/geo/build_provinces_era4.py",
        "admin_source": ADMIN_SOURCE,
        "base_map": BASE_MAP,
        "area_scale_deg2": round(scale, 4),
        "target": target,
        "planned_total": total,
        "seats": manual + auto_rows,
    }


# --------------------------------------------------------------------------- #
# 拼装省份几何
# --------------------------------------------------------------------------- #


def assemble_cells(
    owner: str,
    admin: Sequence[Mapping[str, Any]],
    unit_indexes: Sequence[int],
    mask: Any,
    seats: Sequence[Any],
    *,
    area_target: float,
) -> dict[str, Any]:
    """单元 → 治所（簇成员整块归并、超大单元拆分、无主单元归最近治所），再回填掩膜残余。"""

    by_code = {seat.code: seat for seat in seats}
    code_to_index: dict[str, int] = {}
    for index in unit_indexes:
        unit_code = str((admin[index].get("properties") or {}).get("adm1_code") or "")
        if unit_code:
            code_to_index[unit_code] = index

    claims: dict[int, list[str]] = {}
    for seat in seats:
        extra = seat.extra or {}
        for unit_code in extra.get("units") or ():
            index = code_to_index.get(str(unit_code))
            if index is not None:
                claims.setdefault(index, []).append(seat.code)
        piece_of = str(extra.get("piece_of") or "")
        if piece_of:
            index = code_to_index.get(piece_of)
            if index is not None:
                claims.setdefault(index, []).append(seat.code)

    cells: dict[str, Any] = {}
    assigned_units: set[int] = set()

    def _add(code: str, geom: Any) -> None:
        if geom is None or geom.is_empty:
            return
        cells[code] = _polys(unary_union([cells[code], geom])) if code in cells else _polys(geom)

    for index in sorted(unit_indexes):
        claimants = claims.get(index, [])
        geom = pl.clip_to(admin[index]["geometry"], mask)
        if geom.is_empty:
            continue
        if not claimants:
            continue  # 稍后归给最近治所
        if len(claimants) == 1:
            _add(claimants[0], geom)
        else:
            seat_list = [by_code[c] for c in sorted(set(claimants), key=lambda c: by_code[c].code)]
            pieces = pl.split_polygon_by_seats(
                geom, seat_list, area_target=area_target, area_band=AREA_BAND
            )
            for code, piece in pieces.items():
                _add(code, piece)
        assigned_units.add(index)

    # 未被任何治所声明的单元 → 同政体最近治所（按代表点距离）
    owner_seats = sorted((seat for seat in seats if seat.owner == owner), key=lambda s: s.code)
    for index in sorted(set(unit_indexes) - assigned_units):
        geom = pl.clip_to(admin[index]["geometry"], mask)
        if geom.is_empty:
            continue
        point = pl.representative_point(geom)
        best = min(owner_seats, key=lambda s: (s.point.distance(point), s.code))
        _add(best.code, geom)
        assigned_units.add(index)

    # 掩膜内未被覆盖的残余（底图边界 / NE 缺口 / 科索沃等）→ 最近省份（面积守恒）
    if cells:
        claimed_union = unary_union([*cells.values()])
        remainder = mask.difference(claimed_union)
        for piece in _parts(remainder):
            if piece.area < 1e-6:
                continue
            codes = sorted(cells)
            tree = STRtree([cells[code] for code in codes])
            target = codes[int(tree.nearest(piece))]
            cells[target] = _polys(unary_union([cells[target], piece]))
    return {code: geom for code, geom in cells.items() if pl.area_deg2(geom) >= MIN_CELL_AREA}


def merge_undersized(
    cells: dict[str, Any],
    owner_of: Mapping[str, str],
    *,
    rounds: int = 16,
    protected: frozenset[str] | set[str] = frozenset(),
) -> dict[str, Any]:
    """小于面积带下界的省份并入同政体、共享边界最长（退化时距离最近）的邻省。

    面积带按**政体内部**中位数计算：朝鲜半岛的道与俄罗斯的联邦主体本就不可比。
    """

    for _ in range(rounds):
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
            if code in protected:
                continue
            low = median_of[owner_of[code]] * AREA_BAND[0]
            high = median_of[owner_of[code]] * AREA_BAND[1]
            own_area = pl.area_deg2(cells[code])
            if own_area >= low:
                continue
            same_owner = [
                other
                for other in cells
                if other != code and owner_of[other] == owner_of[code]
                and own_area + pl.area_deg2(cells[other]) <= high
            ]
            touching = [other for other in same_owner if other in adjacency.get(code, ())]
            if touching:
                target = max(
                    touching,
                    key=lambda other: (cells[other].boundary.intersection(cells[code].boundary).length, -pl.area_deg2(cells[other])),
                )
            elif same_owner:
                tree = STRtree([cells[other] for other in sorted(same_owner)])
                keys = sorted(same_owner)
                target = keys[int(tree.nearest(cells[code]))]
            else:
                continue
            cells[target] = _polys(unary_union([cells[target], cells[code]]))
            del cells[code]
            merged = True
        if not merged:
            break
    return cells


def finalize_geometries(cells: Mapping[str, Any], owner_of: Mapping[str, str]) -> dict[str, Any]:
    """简化 + 先到先得差集 + 缝隙回填 + 网格吸附，按体积预算挑容差。"""

    raw_union = _polys(unary_union([*cells.values()]))
    order = sorted(cells, key=lambda code: (owner_of[code], code))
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

    # 单一省份政体（没有同政体邻省）补一条最近的跨海邻接边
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
    # 1997 南联盟（塞尔维亚 + 门的内哥罗）不在 era4_expansion 中，但拥有省份几何
    entries.setdefault("SERBIA", {"display_name": OWNER_SPECS["SERBIA"]["display"], "tier": "background"})
    return entries


def write_outputs(
    index: Mapping[str, Any],
    features: Sequence[Mapping[str, Any]],
    seats: Sequence[Any],
    cells: Mapping[str, Any],
    *,
    bake: bool = True,
) -> dict[str, Any]:
    out_dir = _resource(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_bytes = pl.dump_json(out_dir / "provinces.index.json", index)
    geojson_features = list(features)
    geojson_bytes = pl.write_province_geojson(out_dir / "provinces.geojson", geojson_features)

    adjacency = {pid: list(entry.get("adjacency") or ()) for pid, entry in index.items()}
    pl.dump_json(out_dir / "adjacency.json", adjacency, indent=None)

    entries = polity_entries(CONFIG)
    for owner in {entry["owner_id"] for entry in index.values()}:
        display = (
            OWNER_SPECS.get(owner, {}).get("display")
            or BACKGROUND_NAMES.get(owner)
            or owner
        )
        entries.setdefault(owner, {"display_name": display, "tier": "background"})

    def _geom_of(feature: Mapping[str, Any]) -> Any:
        return pl.clean(shape(feature["geometry"]), 0.0)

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

        meta = bake_era(ERA_KEY, output_dir=out_dir)

    # 面积带：按政体内中位数 ±60% 判定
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
    areas = sorted(pl.area_deg2(cells[code]) for code in cells)
    return {
        "era": ERA_KEY,
        "provinces": len(index),
        "owners": len(counts),
        "geojson_bytes": geojson_bytes,
        "index_bytes": index_bytes,
        "borders_bytes": (out_dir / "country-borders.geojson").stat().st_size,
        "buffers_bytes": (out_dir / "country-inner-buffers.geojson").stat().st_size,
        "lines_bytes": (out_dir / "province-lines.geojson").stat().st_size,
        "adjacency_bytes": (out_dir / "adjacency.json").stat().st_size,
        "area_median": round(statistics.median(areas) if areas else 0.0, 4),
        "area_band": AREA_BAND,
        "in_band": in_band,
        "in_band_ratio": round(in_band / max(len(areas), 1), 4),
        "counts": dict(sorted(counts.items())),
        "meta_provinces": len(meta.get("provinces", ()) or ()),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def _append_point_notes(records: list[Any]) -> None:
    """给包含关键点位的省份追加历史注记（香港/澳门/台湾/平壤/贝尔格莱德）。"""

    for (lng, lat), note in POINT_NOTES:
        point = Point(lng, lat)
        hits = [record for record in records if record.geometry is not None and record.geometry.contains(point)]
        if not hits:
            continue
        target = min(hits, key=lambda r: pl.area_deg2(r.geometry))
        target.historical_note = (
            f"{target.historical_note}；{note}" if target.historical_note else note
        )


def build_era(*, refresh_seats: bool = False, bake: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    _log(f"===== {ERA_KEY} ({ERA_ID}) 真实一级行政区重建")

    admin = load_admin_units()
    _log(f"  · admin-1 单元 {len(admin)}")
    base_features = load_base_features()
    masks = build_owner_masks(base_features, admin)
    assignment = classify_admin_units(admin, masks)
    assigned = sum(1 for item in assignment if item is not None)
    _log(f"  · 单元归组 {assigned}/{len(assignment)}")

    seats_path = _resource(SEATS_PATH)
    if refresh_seats or not seats_path.exists():
        payload = build_seats(admin, masks, assignment)
        seats_path.parent.mkdir(parents=True, exist_ok=True)
        seats_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        _log(f"  · 写入治所表 {seats_path.relative_to(ROOT)}（{len(payload['seats'])} 行）")
    else:
        _log(f"  · 复用治所表 {seats_path.relative_to(ROOT)}")

    seats = pl.load_seats(seats_path)
    _log(f"  · 治所 {len(seats)}")

    owner_of = {seat.code: seat.owner for seat in seats}
    # 校验：治所 owner 必须在目标政体内（防手误）
    unknown = sorted({seat.owner for seat in seats} - set(OWNER_SPECS))
    if unknown:
        raise ValueError(f"治所表含未知政体 {unknown}")

    cells: dict[str, Any] = {}
    protected: set[str] = set()
    for owner in sorted(OWNER_SPECS):
        owner_seats = [seat for seat in seats if seat.owner == owner]
        if not owner_seats:
            raise ValueError(f"政体 {owner} 没有治所")
        unit_indexes = [index for index, item in enumerate(assignment) if item == owner]
        if not unit_indexes:
            raise ValueError(f"政体 {owner} 没有可用的 admin-1 单元")
        manual_codes = {str(row["code"]) for row in MANUAL_SEATS_ERA4}
        protected |= manual_codes & {seat.code for seat in owner_seats}
        owner_cells = assemble_cells(owner, admin, unit_indexes, masks[owner], owner_seats, area_target=pl.area_deg2(masks[owner]) / max(len(owner_seats), 1))
        cells.update(owner_cells)
        _log(f"  · {owner}: 治所 {len(owner_seats)} → 单元 {len(unit_indexes)} → 省份 {len(owner_cells)}")

    cells = merge_undersized(cells, owner_of, protected=protected)
    _log(f"  · 合并小省后 {len(cells)}")
    dropped = sorted(set(owner_of.values() or ()) - {owner_of[code] for code in cells})
    cells = {code: cells[code] for code in cells if code in owner_of}
    if dropped:
        _log(f"  · 警告：省份几何为空的政体 {dropped}")

    # 补全 1997 世界背景：优先国家按 admin-1 展开，其余国家/属地各 1 省。
    background_seats, background_cells = load_background_world(base_features, cells, admin)
    for seat in background_seats:
        owner_of[seat.code] = seat.owner
    seats.extend(background_seats)
    cells.update(background_cells)
    _log(f"  · 世界背景政体 {len(background_seats)} 个 → 总省数 {len(cells)}")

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
    baselines = {
        owner: {"development": float(spec["baseline"])} for owner, spec in OWNER_SPECS.items()
    }
    for seat in background_seats:
        baselines.setdefault(seat.owner, {"development": float(seat.development or 20.0)})
    records = pl.build_province_records(
        cells,
        alive,
        adjacency=adjacency,
        country_baselines=baselines,
        area_median=area_median,
    )
    # province_lib.build_province_records 把 assign_values 返回的 (dev, prod, mp)
    # 按顺序解包成了 (manpower, production, development)（era3 同样如此，不可改动库）：
    # 对带显式锚点的治所（韩国/朝鲜手工省），这里按原意回填数值。
    seat_by_code = {seat.code: seat for seat in alive}
    for record in records:
        seat = seat_by_code[record.seat_code]
        if seat.development is not None:
            record.development = pl._clamp100(seat.development)
        if seat.production is not None:
            record.production = pl._clamp100(seat.production)
        if seat.manpower is not None:
            record.manpower = pl._clamp100(seat.manpower)
    _append_point_notes(records)
    index, features = pl.number_provinces(records, ERA_PREFIX)
    _log(f"  · 编号省份 {len(index)}")

    stats = write_outputs(index, features, alive, cells, bake=bake)
    stats["elapsed_s"] = round(time.perf_counter() - started, 1)
    stats["seat_count"] = len(seats)

    # 朝韩经济梯度摘要
    kor = [e for e in index.values() if e["owner_id"] == "KOR"]
    prk = [e for e in index.values() if e["owner_id"] == "PRK"]
    if kor and prk:
        stats["kor_avg_dev"] = round(sum(e["development"] for e in kor) / len(kor), 2)
        stats["kor_avg_prod"] = round(sum(e["production"] for e in kor) / len(kor), 2)
        stats["prk_avg_dev"] = round(sum(e["development"] for e in prk) / len(prk), 2)
        stats["prk_avg_prod"] = round(sum(e["production"] for e in prk) / len(prk), 2)
    stats["kor_names"] = sorted(e["display_name"] for e in kor)
    final_counts: dict[str, int] = {}
    for entry in index.values():
        final_counts[entry["owner_id"]] = final_counts.get(entry["owner_id"], 0) + 1
    stats["non_territorial"] = {k: final_counts.get(k, 0) for k in ("IMF", "EUU")}
    _log(
        f"  · 完成 {stats['provinces']} 省 / {stats['owners']} 政体 / geojson {stats['geojson_bytes'] / 1024:.0f} KB "
        f"/ 面积中位数 {stats['area_median']} deg² / 带内 {stats['in_band_ratio'] * 100:.1f}% / {stats['elapsed_s']}s"
    )
    _log(
        f"  · KOR {stats.get('kor_avg_dev')} vs PRK {stats.get('prk_avg_dev')} (dev)，"
        f"{stats.get('kor_avg_prod')} vs {stats.get('prk_avg_prod')} (prod)；IMF/EUU 省数 {stats['non_territorial']}"
    )
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="era4（1997）真实行政区省份重建")
    parser.add_argument("--refresh-seats", action="store_true", help="强制重建治所表")
    parser.add_argument("--no-bake", action="store_true", help="跳过 WebGL 贴图烘焙")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    build_era(refresh_seats=args.refresh_seats, bake=not args.no_bake)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
