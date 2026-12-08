"""1348 年神圣罗马帝国政治地理拆分（多点加权 Voronoi 镶嵌）。

读取 ``data/maps/world_1400.geojson`` 中 ``code == "HRE"`` 的多边形，按查理四世
在位（1348 年）的史实格局，把整块 HRE 一次性剖分为 **33 个严丝合缝的实体**：

* 7 位选帝侯（波希米亚 / 勃兰登堡 / 萨克森-维滕贝格 / 普法尔茨 / 美因茨 /
  特里尔 / 科隆）；
* 5 个核心世俗诸侯（奥地利 / 巴伐利亚 / 符腾堡 / 黑森 / 萨伏依）；
* 5 个核心主教领（萨尔茨堡 / 维尔茨堡 / 明斯特 / 乌得勒支 / 不来梅）；
* 14 个从旧 ``HRE_MINOR`` 巨块中拆出的史实实体（荷兰 / 布拉班特 / 卢森堡 /
  洛林 / 巴登 / 瑞士联邦 / 蒂罗尔 / 不伦瑞克 / 梅克伦堡 / 波美拉尼亚 /
  荷尔斯泰因 / 图林根-韦廷 / 纽伦堡 / 克莱沃）；
* :data:`IMPERIAL_ITALY_CODE`（帝国意大利：伦巴底与托斯卡纳的帝国代牧区，
  1348 年法理上仍属帝国，是旧 ``HRE_MINOR`` 里最大的一块非德意志领土）；
* :data:`MINOR_CODE`（仅保留散落小块的帝国自由市 / 施瓦本小邦飞地）。

几何算法
--------
1. 每个实体携带一组 ``(lng, lat)`` **城市样点**（不再使用圆形半径）；
2. 全部样点一次性做 **多点半平面 Voronoi 镶嵌**（``shapely.voronoi_polygons``
   ``ordered=True``），再把每个单元与 HRE 外环求交 —— 由于 Voronoi 单元天然
   互不重叠且覆盖全平面，交出来的 HRE 剖分同样 **零重叠、零缝隙**；
3. 对单元边界做 **确定性低幅正弦微扰**（顶点加密到 :data:`BOUNDARY_EDGE_STEP_DEG`
   后按位置叠加双谐波位移，落在 HRE 外环上的顶点保持不动），消除 Voronoi 直线
   带来的“直边感”，得到自然折线边界；
4. 同一实体的多个单元求并，得到多块飞地（``HRE_PAL`` 的莱茵普法尔茨与上普法
   尔茨飞地、``HRE_MINOR`` 的星散自由市等因此天然不连续）；
5. 最后做一次“顺序差集 + 缝隙回填”作为数值兜底，把浮点误差压到 0。

运行::

    python -m data_pipeline.geo.build_hre_split
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

from shapely import voronoi_polygons
from shapely.geometry import (
    GeometryCollection,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    shape,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from backend.paths import get_resource_path
from data_pipeline.geo.build_adjacency import (
    build_adjacency,
    compute_label_anchor,
    verify_adjacency_symmetry,
)

WORLD_1400_RESOURCE = "data/maps/world_1400.geojson"
ENTITIES_RESOURCE = "data/maps/era2/hre_entities.geojson"
ADJACENCY_RESOURCE = "data/maps/era2/hre_adjacency.json"

HRE_CODE = "HRE"
MINOR_CODE = "HRE_MINOR"
IMPERIAL_ITALY_CODE = "HRE_ITA"
KM2_PER_DEG2_AT_49N = 111.32 * 111.32 * math.cos(math.radians(49.0))

# --- 边界微扰参数（全部为确定性常数，无随机数） ---------------------------- #
#: 单元边界加密步长（度）。0.06° ≈ 6.7 km，足够承载 3 个谐波周期。
BOUNDARY_EDGE_STEP_DEG = 0.06
#: 位移振幅（度）。0.022° ≈ 2.1 km，远小于单元特征尺寸，不会自交。
BOUNDARY_WARP_AMPLITUDE = 0.022
#: 判定“顶点落在 HRE 外环上”的容差（度）。
BOUNDARY_ON_OUTLINE_EPS = 1e-7
#: 双谐波波数（单位：弧度 / 度）。
WARP_HARMONICS: tuple[tuple[float, float, float, float], ...] = (
    # (x 方向波数, y 方向波数, 相位, 权重)
    (0.72, 1.94, 0.35, 0.62),
    (-2.71, 3.37, 1.42, 0.38),
)

# --- HRE_MINOR 面积份额约束 ---------------------------------------------- #
#: 超过该份额时把过大的自由市单元再切一刀让给邻邦。
MINOR_SHARE_TARGET_MAX = 0.105
MINOR_SHARE_HARD_MIN = 0.055
MINOR_SHARE_HARD_MAX = 0.125
MINOR_MIN_POLYGONS = 4
#: 单个自由市样点单元格的面积份额上限（仅在无法拆分时用作兜底）。
MINOR_CELL_SHARE_MAX = 0.018
#: 单块 ``HRE_MINOR`` 飞地的面积份额上限；超过就插入邻邦样点把它隔开。
MINOR_PIECE_SHARE_MAX = 0.020
#: 允许继续切分的最小单元面积（deg²），低于此值视为已足够碎。
MINOR_CELL_MIN_AREA_DEG2 = 0.05
#: 切分迭代上限（每次迭代增加一个邻邦样点）。
MINOR_SPLIT_MAX_ITERATIONS = 28
#: 新样点落在“自由市样点 → 最远顶点”连线上的比例。
MINOR_SPLIT_RATIO = 0.55
#: 新增样点与既有样点的最小间距（度）。
MINOR_SPLIT_MIN_GAP_DEG = 0.05
#: 切分样点的归属偏好区：落在这些框内的新样点强制归指定实体。
#: 多瑙河以南的施瓦本/阿尔高自由市与小邦，史实上处在哈布斯堡“前奥地利”
#: （Vorderösterreich）的影响下，所以不交给符腾堡。
SPLIT_OWNER_ZONES: tuple[tuple[float, float, float, float, str], ...] = (
    (9.30, 11.10, 47.30, 48.10, "HRE_AUT"),  # 阿尔高 / 上施瓦本
    (9.30, 11.10, 46.40, 47.30, "HRE_AUT"),  # 阿尔卑斯北麓
)

# --------------------------------------------------------------------------- #
# 名册：每个实体 = 元数据 + 一组城市样点（lng, lat）
# --------------------------------------------------------------------------- #

HRE_ENTITY_SPECS: dict[str, dict[str, Any]] = {
    # ---------------- 7 位选帝侯 ---------------- #
    "HRE_BOH": {
        "name": "Kingdom of Bohemia",
        "display_name": "波希米亚王国",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": True,
        "seeds": [
            (14.42, 50.09),  # 布拉格
            (16.60, 49.20),  # 布尔诺
            (17.03, 51.11),  # 弗罗茨瓦夫
            (14.47, 48.97),  # 布杰约维采
            (13.38, 49.75),  # 皮尔森
            (17.90, 49.94),  # 奥帕瓦
            (14.43, 51.18),  # 包岑（上卢萨蒂亚）
            (12.87, 50.08),  # 海布（埃格尔）
        ],
    },
    "HRE_BRA": {
        "name": "Margraviate of Brandenburg",
        "display_name": "勃兰登堡藩侯",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (13.40, 52.52),  # 柏林
            (12.55, 52.41),  # 哈弗尔河畔勃兰登堡
            (14.55, 52.35),  # 奥得河畔法兰克福
            (13.87, 53.32),  # 普伦茨劳（乌克马克）
            (14.33, 51.76),  # 科特布斯（下卢萨蒂亚）
        ],
    },
    "HRE_SAX": {
        "name": "Duchy of Saxe-Wittenberg",
        "display_name": "萨克森-维滕贝格",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (12.65, 51.87),  # 维滕贝格
            (13.02, 51.56),  # 托尔高
            (12.55, 52.16),  # 贝尔齐希
        ],
    },
    "HRE_PAL": {
        "name": "Electoral Palatinate",
        "display_name": "普法尔茨选侯",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": True,
        "is_hre_emperor": False,
        # 莱茵普法尔茨（西）+ 上普法尔茨（东）：刻意保持两块不连续飞地。
        "seeds": [
            (8.69, 49.41),  # 海德堡
            (8.12, 49.75),  # 阿尔蔡
            (11.86, 49.44),  # 安贝格（上普法尔茨）
            (12.32, 49.33),  # 诺伊堡
        ],
    },
    "HRE_MAI": {
        "name": "Archbishopric of Mainz",
        "display_name": "美因茨大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (8.27, 50.00),  # 美因茨
            (9.15, 49.98),  # 阿沙芬堡
            (10.06, 51.38),  # 海利根施塔特（艾希斯费尔德飞地）
        ],
    },
    "HRE_TRI": {
        "name": "Archbishopric of Trier",
        "display_name": "特里尔大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (6.64, 49.75),  # 特里尔
            (7.60, 50.36),  # 科布伦茨
        ],
    },
    "HRE_COL": {
        "name": "Archbishopric of Cologne",
        "display_name": "科隆大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": True,
        "is_hre_emperor": False,
        "seeds": [
            (6.96, 50.94),  # 科隆
            (7.16, 50.72),  # 波恩
            (8.06, 51.44),  # 索斯特（威斯特法伦公国）
            (7.19, 51.61),  # 雷克林豪森
        ],
    },
    # ---------------------------- 核心世俗诸侯 ---------------------------- #
    "HRE_AUT": {
        "name": "Duchy of Austria",
        "display_name": "奥地利公国",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (16.37, 48.21),  # 维也纳
            (14.29, 48.31),  # 林茨
            (15.44, 47.07),  # 格拉茨
            (14.31, 46.62),  # 克拉根福（克恩顿）
            (7.85, 47.99),  # 弗赖堡（前奥地利）
            (7.35, 47.87),  # 恩西斯海姆（阿尔萨斯前奥地利）
        ],
    },
    "HRE_BAV": {
        "name": "Duchy of Bavaria",
        "display_name": "巴伐利亚公国",
        "regime_class": "absolutist",
        "tier": "major",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (11.58, 48.14),  # 慕尼黑
            (12.10, 49.02),  # 雷根斯堡
            (12.15, 48.54),  # 兰茨胡特
            (11.42, 48.76),  # 英戈尔施塔特
            (13.43, 48.57),  # 帕绍
        ],
    },
    "HRE_WUR": {
        "name": "County of Wurttemberg",
        "display_name": "符腾堡伯爵领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.18, 48.78),  # 斯图加特
            (9.05, 48.52),  # 图宾根
            (9.68, 48.72),  # 格平根
        ],
    },
    "HRE_HES": {
        "name": "Landgraviate of Hesse",
        "display_name": "黑森方伯领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.49, 51.31),  # 卡塞尔
            (8.77, 50.81),  # 马尔堡
            (9.28, 51.12),  # 弗里茨拉尔
        ],
    },
    "HRE_SAV": {
        "name": "County of Savoy",
        "display_name": "萨伏依伯爵领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (5.92, 45.56),  # 尚贝里
            (7.69, 45.07),  # 都灵
            (7.32, 45.74),  # 奥斯塔
            (6.14, 46.20),  # 日内瓦
            (6.63, 46.52),  # 洛桑（沃州）
        ],
    },
    # ---------------------------- 核心主教领 ------------------------------ #
    "HRE_SAL": {
        "name": "Archbishopric of Salzburg",
        "display_name": "萨尔茨堡大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (13.05, 47.81),  # 萨尔茨堡
            (13.45, 47.38),  # 拉德施塔特
        ],
    },
    "HRE_WRZ": {
        "name": "Prince-Bishopric of Wurzburg",
        "display_name": "维尔茨堡主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.93, 49.79),  # 维尔茨堡
            (10.20, 49.62),  # 基青根
        ],
    },
    "HRE_MUN": {
        "name": "Prince-Bishopric of Munster",
        "display_name": "明斯特主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (7.63, 51.96),  # 明斯特
            (7.17, 51.94),  # 科斯费尔德
        ],
    },
    "HRE_UTR": {
        "name": "Prince-Bishopric of Utrecht",
        "display_name": "乌得勒支主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (5.12, 52.09),  # 乌得勒支
            (5.39, 52.16),  # 阿默斯福特
            (6.09, 52.51),  # 兹沃勒（上艾瑟尔）
            (6.57, 53.22),  # 格罗宁根
            (5.80, 53.20),  # 吕伐登（弗里斯兰）
        ],
    },
    "HRE_BRE": {
        "name": "Archbishopric of Bremen",
        "display_name": "不来梅大主教领",
        "regime_class": "theocracy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (8.80, 53.08),  # 不来梅
            (9.48, 53.60),  # 施塔德
        ],
    },
    # --------------------- 14 个从旧 HRE_MINOR 拆出的实体 ------------------ #
    "HRE_HOL_NL": {
        "name": "County of Holland and Zeeland",
        "display_name": "荷兰与泽兰伯国",
        "regime_class": "mercantile_oligarchy",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (4.67, 51.81),  # 多德雷赫特
            (4.64, 52.38),  # 哈勒姆
            (4.30, 52.08),  # 海牙
            (3.70, 51.55),  # 米德尔堡（泽兰）
        ],
    },
    "HRE_BRB": {
        "name": "Duchy of Brabant",
        "display_name": "布拉班特公国",
        "regime_class": "federative",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (4.35, 50.85),  # 布鲁塞尔
            (4.40, 51.22),  # 安特卫普
            (4.70, 50.88),  # 鲁汶
            (4.78, 51.59),  # 布雷达
        ],
    },
    "HRE_LUX": {
        "name": "County of Luxembourg",
        "display_name": "卢森堡伯国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (6.13, 49.61),  # 卢森堡
            (5.72, 50.00),  # 巴斯托涅
            (5.46, 50.39),  # 迪尔比
        ],
    },
    "HRE_LOR": {
        "name": "Duchy of Lorraine",
        "display_name": "洛林公国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (6.18, 48.69),  # 南锡
            (6.18, 49.12),  # 梅斯
            (6.45, 48.17),  # 埃皮纳勒
        ],
    },
    "HRE_BAD": {
        "name": "Margraviate of Baden",
        "display_name": "巴登藩侯领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (8.24, 48.76),  # 巴登-巴登
            (8.47, 48.99),  # 杜尔拉赫
            (7.94, 48.47),  # 奥芬堡
        ],
    },
    "HRE_SWI": {
        "name": "Old Swiss Confederacy",
        "display_name": "瑞士联邦",
        "regime_class": "federative",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (8.54, 47.37),  # 苏黎世
            (7.45, 46.95),  # 伯尔尼
            (8.31, 47.05),  # 卢塞恩
            (8.65, 47.02),  # 施维茨
            (7.59, 47.56),  # 巴塞尔
        ],
    },
    "HRE_TYR": {
        "name": "County of Tyrol",
        "display_name": "蒂罗尔伯国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (11.40, 47.27),  # 因斯布鲁克
            (11.35, 46.50),  # 博岑
            (11.66, 46.72),  # 布里克森
            (11.12, 46.07),  # 特伦托
        ],
    },
    "HRE_BRU": {
        "name": "Duchy of Brunswick-Luneburg",
        "display_name": "不伦瑞克-吕讷堡公国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (10.53, 52.27),  # 不伦瑞克
            (10.41, 53.25),  # 吕讷堡
            (10.08, 52.62),  # 策勒
            (9.94, 51.53),  # 哥廷根
        ],
    },
    "HRE_MEC": {
        "name": "Duchy of Mecklenburg",
        "display_name": "梅克伦堡公国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (11.46, 53.63),  # 什未林
            (12.10, 54.09),  # 罗斯托克
            (13.26, 53.56),  # 新勃兰登堡（施塔加德）
        ],
    },
    "HRE_POM": {
        "name": "Duchy of Pomerania",
        "display_name": "波美拉尼亚公国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (14.55, 53.43),  # 什切青
            (12.95, 54.20),  # 施特拉尔松德
            (15.03, 53.34),  # 施塔尔加德
            (13.35, 54.00),  # 格赖夫斯瓦尔德
            (16.18, 54.19),  # 科沙林
            (17.02, 54.47),  # 斯武普斯克
        ],
    },
    "HRE_HOL": {
        "name": "County of Holstein",
        "display_name": "荷尔斯泰因伯国",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (10.13, 54.32),  # 基尔
            (9.51, 53.93),  # 伊策霍
            (9.86, 54.08),  # 伦茨堡
        ],
    },
    "HRE_THU": {
        "name": "Landgraviate of Thuringia and Wettin Lands",
        "display_name": "图林根与韦廷领地",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (11.03, 50.98),  # 埃尔福特
            (13.74, 51.05),  # 德累斯顿
            (13.47, 51.16),  # 迈森
            (12.37, 51.34),  # 莱比锡
            (12.50, 50.72),  # 茨维考（福格特兰）
        ],
    },
    "HRE_NUR": {
        "name": "Burgraviate of Nuremberg",
        "display_name": "纽伦堡城堡伯爵领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (11.08, 49.45),  # 纽伦堡
            (10.57, 49.30),  # 安斯巴赫
            (11.58, 49.95),  # 拜罗伊特
        ],
    },
    "HRE_CLE": {
        "name": "County of Cleves",
        "display_name": "克莱沃伯爵领",
        "regime_class": "absolutist",
        "tier": "minor",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (6.14, 51.79),  # 克莱沃
            (6.62, 51.66),  # 韦塞尔
            (6.76, 51.43),  # 杜伊斯堡
        ],
    },
    # ------------------------- 帝国意大利（法理属地） ---------------------- #
    "HRE_ITA": {
        "name": "Imperial Italy (Lombardy and Tuscany)",
        "display_name": "帝国意大利代牧区",
        "regime_class": "federative",
        "tier": "background",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (9.19, 45.46),  # 米兰
            (10.79, 45.16),  # 曼托瓦
            (10.99, 45.44),  # 维罗纳
            (11.88, 45.41),  # 帕多瓦
            (11.25, 43.77),  # 佛罗伦萨
            (11.33, 43.32),  # 锡耶纳
            (10.40, 43.72),  # 比萨
        ],
    },
    # ------------------ 星散自由市 / 施瓦本小邦飞地（残块） ---------------- #
    MINOR_CODE: {
        "name": "Imperial Free Cities and Swabian Minor Estates",
        "display_name": "帝国自由市与施瓦本小邦",
        "regime_class": "federative",
        "tier": "background",
        "is_elector": False,
        "is_hre_emperor": False,
        "seeds": [
            (7.75, 48.58),  # 斯特拉斯堡
            (7.79, 48.82),  # 哈格辕（阿尔萨斯十城）
            (7.45, 48.26),  # 施莱特施塔特
            (7.34, 47.75),  # 米尔豪森
            (7.36, 48.08),  # 科尔马
            (8.36, 49.63),  # 沃尔姆斯
            (8.43, 49.32),  # 施派尔
            (9.22, 49.14),  # 海尔布隆
            (9.74, 49.11),  # 施瓦比施哈尔
            (8.87, 48.75),  # 魏尔德施塔特
            (8.63, 48.17),  # 罗特魏尔
            (9.79, 48.10),  # 比伯拉赫
            (10.32, 49.07),  # 丁克尔斯比尔
            (10.90, 48.37),  # 奥格斯堡
            (10.78, 48.72),  # 多瑙沃特
            (9.99, 48.40),  # 乌尔姆
            (10.18, 47.99),  # 梅明根
            (10.31, 47.73),  # 肯普滕
            (10.62, 47.88),  # 考夫博伊伦
            (10.49, 48.85),  # 讷德林根
            (8.68, 50.11),  # 法兰克福
            (6.08, 50.78),  # 亚琛
            (7.47, 51.51),  # 多特蒙德
            (10.43, 51.91),  # 戈斯拉尔
            (10.45, 51.21),  # 米尔豪森（图林根）
            (9.99, 53.55),  # 汉堡
            (10.69, 53.87),  # 吕贝克
        ],
    },
}


# --------------------------------------------------------------------------- #
# 几何工具
# --------------------------------------------------------------------------- #


def _iter_polygons(geom: BaseGeometry | None) -> Iterator[Polygon]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if not geom.is_empty and geom.area > 0:
            yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for part in geom.geoms:
            yield from _iter_polygons(part)


def extract_polygonal(geom: BaseGeometry | None) -> BaseGeometry:
    """只保留几何中的多边形部件（丢弃线/点噪声），返回 Polygon 或 MultiPolygon。"""

    polygons = list(_iter_polygons(geom))
    if not polygons:
        return GeometryCollection()
    if len(polygons) == 1:
        return polygons[0]
    return MultiPolygon(polygons)


def _valid_polygonal(geom: BaseGeometry | None) -> BaseGeometry:
    polygonal = extract_polygonal(geom)
    if polygonal.is_empty or polygonal.is_valid:
        return polygonal
    return extract_polygonal(make_valid(polygonal))


def _polygon_count(geom: BaseGeometry) -> int:
    return sum(1 for _ in _iter_polygons(geom))


def load_hre_geometry(path: str | Path | None = None) -> BaseGeometry:
    """读取 ``world_1400.geojson`` 中全部 HRE 要素并合并为有效多边形。"""

    world_path = Path(path) if path is not None else get_resource_path(WORLD_1400_RESOURCE)
    with world_path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)

    hre_shapes = [
        shape(feature["geometry"])
        for feature in document.get("features", [])
        if feature.get("properties", {}).get("code") == HRE_CODE
        and feature.get("geometry")
    ]
    if not hre_shapes:
        raise ValueError(f"{world_path} 中未找到 code == {HRE_CODE!r} 的要素")

    merged = unary_union(hre_shapes) if len(hre_shapes) > 1 else hre_shapes[0]
    if not merged.is_valid:
        merged = make_valid(merged)
    geometry = _valid_polygonal(merged)
    if geometry.is_empty:
        raise ValueError("HRE 几何为空或不可提取多边形")
    return geometry


# --------------------------------------------------------------------------- #
# 边界确定性微扰
# --------------------------------------------------------------------------- #


def _warp_offset(x: float, y: float) -> tuple[float, float]:
    """位置 → 位移（度）。双谐波叠加，确定性、连续、无随机数。"""

    dx = 0.0
    dy = 0.0
    for kx, ky, phase, weight in WARP_HARMONICS:
        dx += weight * math.sin(ky * y + kx * x + phase)
        dy += weight * math.cos(kx * x - ky * y + phase * 1.7)
    scale = BOUNDARY_WARP_AMPLITUDE / sum(item[3] for item in WARP_HARMONICS)
    return dx * scale, dy * scale


def _densify_ring(
    coords: Sequence[tuple[float, float]], step: float
) -> list[tuple[float, float]]:
    """按固定步长线性加密闭合环；加密方式只依赖单条线段端点，保证共享边一致。"""

    if len(coords) < 2:
        return list(coords)
    dense: list[tuple[float, float]] = []
    for index in range(len(coords) - 1):
        x0, y0 = coords[index]
        x1, y1 = coords[index + 1]
        dense.append((x0, y0))
        length = math.hypot(x1 - x0, y1 - y0)
        if length <= step:
            continue
        pieces = int(math.ceil(length / step))
        for part in range(1, pieces):
            ratio = part / pieces
            dense.append((x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio))
    dense.append(coords[-1])
    return dense


def _warp_ring(
    ring: Sequence[tuple[float, float]],
    hre_boundary: BaseGeometry,
    *,
    on_outline: Any,
) -> list[tuple[float, float]]:
    dense = _densify_ring(list(ring), BOUNDARY_EDGE_STEP_DEG)
    warped: list[tuple[float, float]] = []
    for x, y in dense:
        if on_outline(x, y):
            warped.append((x, y))
            continue
        dx, dy = _warp_offset(x, y)
        warped.append((x + dx, y + dy))
    if warped and warped[0] != warped[-1]:
        warped.append(warped[0])
    return warped


def _warp_geometry(
    geom: BaseGeometry,
    hre_boundary: BaseGeometry,
    on_outline: Any,
) -> BaseGeometry:
    """对多边形的内部边界顶点施加确定性微扰，落在外环上的顶点保持不动。"""

    polygons: list[Polygon] = []
    for polygon in _iter_polygons(geom):
        exterior = _warp_ring(polygon.exterior.coords, hre_boundary, on_outline=on_outline)
        holes = [
            _warp_ring(interior.coords, hre_boundary, on_outline=on_outline)
            for interior in polygon.interiors
        ]
        try:
            candidate = Polygon(exterior, holes)
        except Exception:  # pragma: no cover - 退化几何兜底
            polygons.append(polygon)
            continue
        if not candidate.is_valid or candidate.area <= 0:
            polygons.append(polygon)
            continue
        polygons.append(candidate)
    if not polygons:
        return geom
    return extract_polygonal(unary_union(polygons))


def _make_outline_predicate(hre: BaseGeometry) -> Any:
    """构造“点是否落在 HRE 外环上”的快速判定（按顶点哈希 + 精确距离兜底）。"""

    boundary = hre.boundary
    keys: set[tuple[float, float]] = set()
    rings: list[Sequence[tuple[float, float]]] = []

    def collect(geom: BaseGeometry) -> None:
        if geom.is_empty:
            return
        if isinstance(geom, Polygon):
            rings.append(list(geom.exterior.coords))
            for interior in geom.interiors:
                rings.append(list(interior.coords))
        elif isinstance(geom, (MultiPolygon, GeometryCollection)):
            for part in geom.geoms:
                collect(part)

    collect(hre)
    for ring in rings:
        for x, y in ring:
            keys.add((round(float(x), 9), round(float(y), 9)))

    def on_outline(x: float, y: float) -> bool:
        if (round(float(x), 9), round(float(y), 9)) in keys:
            return True
        return boundary.distance(Point(x, y)) <= BOUNDARY_ON_OUTLINE_EPS

    return on_outline


# --------------------------------------------------------------------------- #
# 多点半平面 Voronoi 镶嵌
# --------------------------------------------------------------------------- #


def _seed_points() -> list[tuple[str, float, float]]:
    """按名册顺序展开全部城市样点，返回 ``[(实体码, lng, lat), ...]``。"""

    points: list[tuple[str, float, float]] = []
    for code, spec in HRE_ENTITY_SPECS.items():
        for lng, lat in spec["seeds"]:
            points.append((code, float(lng), float(lat)))
    if not points:
        raise ValueError("名册中没有任何城市样点")
    coords = {(round(lng, 6), round(lat, 6)) for _, lng, lat in points}
    if len(coords) != len(points):
        raise ValueError("名册中出现了重复城市样点（Voronoi 会丢单元）")
    return points


def _voronoi_cells(
    hre: BaseGeometry, points: Sequence[tuple[str, float, float]]
) -> list[BaseGeometry]:
    """一次性 Voronoi 镶嵌并与 HRE 求交，返回与 ``points`` 同序的单元。"""

    multipoint = MultiPoint([(lng, lat) for _, lng, lat in points])
    extent = hre.envelope.buffer(1.0)
    cells = voronoi_polygons(multipoint, extend_to=extent, ordered=True)
    cell_list = list(_iter_polygons(cells))
    if len(cell_list) != len(points):  # pragma: no cover - GEOS API 兜底
        raise RuntimeError(
            f"Voronoi 单元数 {len(cell_list)} 与样点数 {len(points)} 不一致"
        )
    return [_valid_polygonal(cell.intersection(hre)) for cell in cell_list]


def _group_cells(
    codes: Sequence[str], cells: Sequence[BaseGeometry]
) -> dict[str, BaseGeometry]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for code, cell in zip(codes, cells):
        if cell.is_empty:
            continue
        grouped.setdefault(code, []).append(cell)
    parts: dict[str, BaseGeometry] = {}
    for code in HRE_ENTITY_SPECS:
        pieces = grouped.get(code)
        if not pieces:
            raise ValueError(f"{code} 的城市样点没有分到任何 HRE 领土")
        parts[code] = _valid_polygonal(unary_union(pieces))
    empty = [code for code, geom in parts.items() if geom.is_empty or geom.area <= 0]
    if empty:  # pragma: no cover - 上游已拦
        raise ValueError(f"以下实体几何为空：{empty}")
    return parts


def _shared_border(a: BaseGeometry, b: BaseGeometry) -> float:
    if a.is_empty or b.is_empty or not a.intersects(b):
        return 0.0
    try:
        return float(a.boundary.intersection(b.boundary).length)
    except Exception:  # pragma: no cover - GEOS 退化输入
        return 0.0


def _trim_minor(
    parts: dict[str, BaseGeometry], hre: BaseGeometry, target_max: float
) -> int:
    """把过大的自由市单元让给边界最长的邻邦，保证 HRE_MINOR 只剩“星散小块”。

    返回被让出的单元数。
    """

    total = hre.area
    trimmed = 0
    while True:
        minor = parts[MINOR_CODE]
        pieces = sorted(_iter_polygons(minor), key=lambda item: item.area, reverse=True)
        if minor.area / total <= target_max or len(pieces) <= MINOR_MIN_POLYGONS:
            break
        biggest = pieces[0]
        neighbours = [
            (code, _shared_border(biggest, geom))
            for code, geom in parts.items()
            if code != MINOR_CODE
        ]
        code, border = max(neighbours, key=lambda item: item[1])
        if border <= 0.0:  # pragma: no cover - 退化输入
            break
        parts[code] = _valid_polygonal(unary_union([parts[code], biggest]))
        parts[MINOR_CODE] = _valid_polygonal(
            unary_union(pieces[1:]) if len(pieces) > 1 else GeometryCollection()
        )
        trimmed += 1
    return trimmed


def _group_cell_unions(
    points: Sequence[tuple[str, float, float]], cells: Sequence[BaseGeometry]
) -> dict[str, BaseGeometry]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for (code, _, _), cell in zip(points, cells):
        if cell.is_empty:
            continue
        grouped.setdefault(code, []).append(cell)
    return {code: _valid_polygonal(unary_union(pieces)) for code, pieces in grouped.items()}


def _farthest_vertex(
    cell: BaseGeometry, seed: tuple[float, float]
) -> tuple[float, float] | None:
    best: tuple[float, float] | None = None
    best_distance = -1.0
    for polygon in _iter_polygons(cell):
        for x, y in polygon.exterior.coords:
            distance = (x - seed[0]) ** 2 + (y - seed[1]) ** 2
            if distance > best_distance:
                best_distance = distance
                best = (float(x), float(y))
    return best


def _longest_shared_midpoint(
    left: BaseGeometry, right: BaseGeometry, clip: BaseGeometry
) -> tuple[float, float] | None:
    """两个相邻 Voronoi 单元的公共边长中点（最长那一段的中位点）。"""

    try:
        shared = left.boundary.intersection(right.boundary)
    except Exception:  # pragma: no cover - GEOS 退化输入
        return None
    if shared.is_empty:
        return None
    if clip is not None and not clip.is_empty:
        try:
            clipped = shared.intersection(clip)
            if not clipped.is_empty:
                shared = clipped
        except Exception:  # pragma: no cover - GEOS 退化输入
            pass
    segments: list[Any] = []
    if hasattr(shared, "geoms"):
        segments = [part for part in shared.geoms if part.length > 0]
    elif getattr(shared, "length", 0.0) > 0:
        segments = [shared]
    if not segments:
        return None
    longest = max(segments, key=lambda part: part.length)
    midpoint = longest.interpolate(0.5, normalized=True)
    return (float(midpoint.x), float(midpoint.y))


def _pick_split_point(
    hre: BaseGeometry,
    all_points: Sequence[tuple[str, float, float]],
    minor_cells: Sequence[tuple[tuple[str, float, float], BaseGeometry]],
    piece: BaseGeometry,
) -> tuple[float, float] | None:
    """在最大那块 ``HRE_MINOR`` 飞地内部找一个能把两个自由市隔开的点。"""

    inside = [
        (point, cell)
        for point, cell in minor_cells
        if cell.intersects(piece) and not cell.intersection(piece).is_empty
    ]
    candidates: list[tuple[float, float]] = []

    # 首选：相邻两座自由市公共边的中点（插一个邻邦样点就能把它们隔开）。
    best_pair: tuple[float, float] | None = None
    best_border = 0.0
    for index, (_, cell_a) in enumerate(inside):
        for _, cell_b in inside[index + 1 :]:
            border = _shared_border(cell_a, cell_b)
            if border <= best_border:
                continue
            midpoint = _longest_shared_midpoint(cell_a, cell_b, piece)
            if midpoint is None:
                continue
            best_border = border
            best_pair = midpoint
    if best_pair is not None:
        candidates.append(best_pair)

    # 次选：最大单元“样点 → 最远顶点”连线上的分点。
    if inside:
        (_, seed_lng, seed_lat), biggest_cell = max(
            inside, key=lambda item: item[1].area
        )
        farthest = _farthest_vertex(biggest_cell, (seed_lng, seed_lat))
        if farthest is not None:
            for ratio in (MINOR_SPLIT_RATIO, 0.72, 0.34):
                candidates.append(
                    (
                        seed_lng + (farthest[0] - seed_lng) * ratio,
                        seed_lat + (farthest[1] - seed_lat) * ratio,
                    )
                )

    for candidate in candidates:
        if not hre.covers(Point(candidate)):
            continue
        gap = min(
            math.hypot(candidate[0] - lng, candidate[1] - lat)
            for _, lng, lat in all_points
        )
        if gap >= MINOR_SPLIT_MIN_GAP_DEG:
            return candidate
    return None


def _split_oversized_minor_cells(
    hre: BaseGeometry, points: Sequence[tuple[str, float, float]]
) -> list[tuple[str, float, float]]:
    """把过大的自由市飞地再切一刀，让给边界最长的邻邦。

    自由市的样点保持不动，只在两块自由市之间（或“样点 → 最远顶点”连线
    的分点）插入一个 **邻邦** 的新样点，再重跑一次 Voronoi。这样相邻的
    自由市不会熔成一大块，``HRE_MINOR`` 始终是“星散小块”。全程确定性，
    无随机数。

    返回新增的 ``[(实体码, lng, lat), ...]``（按插入顺序）。
    """

    total = hre.area
    all_points: list[tuple[str, float, float]] = list(points)
    extra: list[tuple[str, float, float]] = []
    #: 各邻邦已经“吸收”了几次切分，用于均摊，避免一块飞地全被同一家吃下。
    absorbed: dict[str, int] = {}

    for _ in range(MINOR_SPLIT_MAX_ITERATIONS):
        cells = _voronoi_cells(hre, all_points)
        minor_cells = [
            (point, cell)
            for point, cell in zip(all_points, cells)
            if point[0] == MINOR_CODE and not cell.is_empty
        ]
        if not minor_cells:  # pragma: no cover - 名册错误
            break

        unions = _group_cell_unions(all_points, cells)
        minor_union = unions.get(MINOR_CODE)
        if minor_union is None or minor_union.is_empty:  # pragma: no cover - 退化
            break
        share = minor_union.area / total
        pieces = sorted(
            _iter_polygons(minor_union), key=lambda item: item.area, reverse=True
        )
        largest_piece = pieces[0]
        if (
            share <= MINOR_SHARE_TARGET_MAX
            and largest_piece.area / total <= MINOR_PIECE_SHARE_MAX
        ):
            break
        if largest_piece.area <= MINOR_CELL_MIN_AREA_DEG2:
            break

        neighbours = [
            (code, _shared_border(largest_piece, geom) / (1 + absorbed.get(code, 0)))
            for code, geom in unions.items()
            if code != MINOR_CODE
        ]
        if not neighbours:  # pragma: no cover - 退化输入
            break
        owner, score = max(neighbours, key=lambda item: item[1])
        if score <= 0.0:  # pragma: no cover - 退化输入
            break

        new_point = _pick_split_point(hre, all_points, minor_cells, largest_piece)
        if new_point is None:  # pragma: no cover - 退化输入
            break

        for x_min, x_max, y_min, y_max, zone_owner in SPLIT_OWNER_ZONES:
            if x_min <= new_point[0] <= x_max and y_min <= new_point[1] <= y_max:
                owner = zone_owner
                break

        absorbed[owner] = absorbed.get(owner, 0) + 1
        extra.append((owner, new_point[0], new_point[1]))
        all_points.append((owner, new_point[0], new_point[1]))

    return extra


def _enforce_disjoint(parts: dict[str, BaseGeometry]) -> dict[str, BaseGeometry]:
    """按名册顺序做“先到先得”差集，消除浮点级重叠。"""

    items = list(parts.items())
    resolved: dict[str, BaseGeometry] = {}
    for index, (code, geom) in enumerate(items):
        current = geom
        for previous_code, previous in items[:index]:
            previous_geom = resolved.get(previous_code)
            if previous_geom is None or previous_geom.is_empty:
                continue
            if not current.intersects(previous_geom):
                continue
            current = _valid_polygonal(current.difference(previous_geom))
            if current.is_empty:  # pragma: no cover - 退化几何兜底
                current = geom
                break
        resolved[code] = current
    return resolved


def _heal_gaps(
    parts: dict[str, BaseGeometry], hre: BaseGeometry
) -> dict[str, BaseGeometry]:
    """把剖分残留的缝隙碎片并入最近实体，保证面积严格守恒。"""

    claimed = _valid_polygonal(unary_union(list(parts.values())))
    gaps = _valid_polygonal(hre.difference(claimed))
    if gaps.is_empty:
        return dict(parts)

    items = list(parts.items())
    additions: dict[str, list[BaseGeometry]] = {}
    for piece in _iter_polygons(gaps):
        target = min(
            items,
            key=lambda item: item[1].distance(piece) if not item[1].is_empty else math.inf,
        )[0]
        additions.setdefault(target, []).append(piece)

    healed: dict[str, BaseGeometry] = {}
    for code, geom in parts.items():
        extra = additions.get(code)
        healed[code] = (
            _valid_polygonal(unary_union([geom, *extra])) if extra else geom
        )
    return healed


def build_entity_geometries(hre: BaseGeometry) -> dict[str, BaseGeometry]:
    """Voronoi 镶嵌 → 边界微扰 → 合并 → 修剪 → 兜底，返回 ``{实体码: 几何}``。"""

    points = _seed_points()

    for code, lng, lat in points:
        if not hre.covers(Point(lng, lat)):  # pragma: no cover - 名册错误
            distance = hre.distance(Point(lng, lat))
            raise ValueError(
                f"{code} 的城市样点 ({lng}, {lat}) 不在 HRE 内（距离 {distance:.4f}°）"
            )

    # 自由市只保留“小块”：过大的单元由邻邦样点再切一刀（确定性迭代）。
    points = points + _split_oversized_minor_cells(hre, points)
    codes = [code for code, _, _ in points]

    cells = _voronoi_cells(hre, points)
    on_outline = _make_outline_predicate(hre)
    hre_boundary = hre.boundary
    warped = [
        _warp_geometry(cell, hre_boundary, on_outline) if not cell.is_empty else cell
        for cell in cells
    ]

    parts = _group_cells(codes, warped)
    _trim_minor(parts, hre, MINOR_SHARE_TARGET_MAX)
    parts = _enforce_disjoint(parts)
    parts = _heal_gaps(parts, hre)
    # 保持输出顺序与名册一致。
    return {code: parts[code] for code in HRE_ENTITY_SPECS}


# --------------------------------------------------------------------------- #
# 输出与校验
# --------------------------------------------------------------------------- #


def _label_anchor(code: str, geom: BaseGeometry) -> list[float]:
    """标签锚点优先落在该实体的**首府样点**上（史实首府），否则回退 polylabel。"""

    for lng, lat in HRE_ENTITY_SPECS[code]["seeds"]:
        if geom.covers(Point(float(lng), float(lat))):
            return [round(float(lng), 5), round(float(lat), 5)]
    return compute_label_anchor(geom)


def _feature(code: str, geom: BaseGeometry) -> dict[str, Any]:
    spec = HRE_ENTITY_SPECS[code]
    return {
        "type": "Feature",
        "properties": {
            "code": code,
            "name": spec["name"],
            "display_name": spec["display_name"],
            "regime_class": spec["regime_class"],
            "tier": spec["tier"],
            "is_elector": bool(spec["is_elector"]),
            "is_hre_emperor": bool(spec["is_hre_emperor"]),
            "hre_member": "member",
            "label_anchor": _label_anchor(code, geom),
        },
        "geometry": geom.__geo_interface__,
    }


def _max_pairwise_overlap_km2(parts: dict[str, BaseGeometry]) -> float:
    items = list(parts.items())
    worst = 0.0
    for index, (_, geom_a) in enumerate(items):
        for _, geom_b in items[index + 1 :]:
            if not geom_a.intersects(geom_b):
                continue
            overlap = _valid_polygonal(geom_a.intersection(geom_b)).area
            worst = max(worst, overlap * KM2_PER_DEG2_AT_49N)
    return worst


def validate_entities(
    hre: BaseGeometry, parts: dict[str, BaseGeometry]
) -> dict[str, Any]:
    """校验面积守恒、零重叠、几何有效性、飞地结构与名册契约。"""

    if set(parts) != set(HRE_ENTITY_SPECS):
        missing = set(HRE_ENTITY_SPECS) - set(parts)
        extra = set(parts) - set(HRE_ENTITY_SPECS)
        raise ValueError(f"实体名册不一致 missing={sorted(missing)} extra={sorted(extra)}")

    for code, geom in parts.items():
        if geom.is_empty:
            raise ValueError(f"{code} 几何为空")
        if not geom.is_valid:
            raise ValueError(f"{code} 几何无效")
        if geom.area <= 0:
            raise ValueError(f"{code} 面积为 0")

    total_area = sum(geom.area for geom in parts.values())
    area_error = abs(hre.area - total_area) / hre.area if hre.area else 0.0
    if area_error >= 0.001:
        raise ValueError(f"面积不守恒：误差 {area_error:.2%}")

    max_overlap_km2 = _max_pairwise_overlap_km2(parts)
    if max_overlap_km2 >= 1.0:
        raise ValueError(f"实体两两重叠过大：{max_overlap_km2:.6f} km²")

    pal = parts["HRE_PAL"]
    if not isinstance(pal, MultiPolygon) or len(pal.geoms) < 2:
        raise ValueError("HRE_PAL 必须为含 2 块以上飞地的 MultiPolygon")
    if not any(part.centroid.x < 9.0 for part in pal.geoms):
        raise ValueError("HRE_PAL 缺少莱茵普法尔茨（西）飞地")
    if not any(part.centroid.x > 11.0 for part in pal.geoms):
        raise ValueError("HRE_PAL 缺少上普法尔茨（东）飞地")

    minor_polygons = _polygon_count(parts[MINOR_CODE])
    if minor_polygons < MINOR_MIN_POLYGONS:
        raise ValueError(f"{MINOR_CODE} 外环多边形数 {minor_polygons} < {MINOR_MIN_POLYGONS}")
    minor_share = parts[MINOR_CODE].area / hre.area
    if not MINOR_SHARE_HARD_MIN <= minor_share <= MINOR_SHARE_HARD_MAX:
        raise ValueError(
            f"{MINOR_CODE} 面积份额 {minor_share:.2%} 不在 "
            f"{MINOR_SHARE_HARD_MIN:.1%}..{MINOR_SHARE_HARD_MAX:.1%}"
        )

    emperor_count = sum(1 for spec in HRE_ENTITY_SPECS.values() if spec["is_hre_emperor"])
    if emperor_count != 1:
        raise ValueError("is_hre_emperor 必须且只能有一个实体")
    elector_count = sum(1 for spec in HRE_ENTITY_SPECS.values() if spec["is_elector"])
    if elector_count != 7:
        raise ValueError(f"选帝侯数量应为 7，实际 {elector_count}")

    areas = {code: geom.area / hre.area for code, geom in parts.items()}
    return {
        "entity_count": len(parts),
        "hre_area": hre.area,
        "parts_area": total_area,
        "area_error_pct": area_error * 100.0,
        "max_overlap_km2": max_overlap_km2,
        "minor_polygon_count": minor_polygons,
        "minor_share_pct": minor_share * 100.0,
        "pal_polygon_count": len(pal.geoms) if isinstance(pal, MultiPolygon) else 1,
        "elector_count": elector_count,
        "entity_shares": areas,
        "multi_part_entities": {
            code: _polygon_count(geom)
            for code, geom in parts.items()
            if _polygon_count(geom) > 1
        },
    }


def build_feature_collection(hre: BaseGeometry) -> dict[str, Any]:
    parts = build_entity_geometries(hre)
    features = [_feature(code, geom) for code, geom in parts.items()]
    return {"type": "FeatureCollection", "features": features}


def build_and_write(
    world_path: str | Path | None = None,
    entities_path: str | Path | None = None,
    adjacency_path: str | Path | None = None,
) -> dict[str, Any]:
    """完整构建流程：镶嵌拆分 -> 校验 -> 写 GeoJSON -> 建邻接表 -> 写 JSON。"""

    hre = load_hre_geometry(world_path)
    parts = build_entity_geometries(hre)
    stats = validate_entities(hre, parts)

    adjacency = build_adjacency(parts)
    if not verify_adjacency_symmetry(adjacency):  # pragma: no cover - 结构性错误
        raise ValueError("邻接表未通过双向对称性校验")
    isolated = [code for code, neighbours in adjacency.items() if not neighbours]
    if isolated:  # pragma: no cover - 名册错误
        raise ValueError(f"以下实体没有任何邻邦：{isolated}")
    stats["adjacency_edges"] = sum(len(v) for v in adjacency.values()) // 2

    collection = {
        "type": "FeatureCollection",
        "features": [_feature(code, geom) for code, geom in parts.items()],
    }

    entities_out = (
        Path(entities_path)
        if entities_path is not None
        else get_resource_path(ENTITIES_RESOURCE)
    )
    adjacency_out = (
        Path(adjacency_path)
        if adjacency_path is not None
        else get_resource_path(ADJACENCY_RESOURCE)
    )
    entities_out.parent.mkdir(parents=True, exist_ok=True)
    adjacency_out.parent.mkdir(parents=True, exist_ok=True)

    with entities_out.open("w", encoding="utf-8") as handle:
        json.dump(collection, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    with adjacency_out.open("w", encoding="utf-8") as handle:
        json.dump(adjacency, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    stats["entities_path"] = str(entities_out)
    stats["adjacency_path"] = str(adjacency_out)
    return stats


def _print_summary(stats: dict[str, Any]) -> None:
    print("HRE 1348 拆分完成（多点 Voronoi 镶嵌）")
    print(f"  实体数            : {stats['entity_count']}（选帝侯 {stats['elector_count']}）")
    print(f"  HRE 面积          : {stats['hre_area']:.5f} deg²")
    print(f"  实体面积合计      : {stats['parts_area']:.5f} deg²")
    print(f"  面积误差          : {stats['area_error_pct']:.10f}%")
    print(f"  最大两两重叠      : {stats['max_overlap_km2']:.10f} km²")
    print(f"  HRE_PAL 多边形数  : {stats['pal_polygon_count']}")
    print(f"  HRE_MINOR 多边形数: {stats['minor_polygon_count']}")
    print(f"  HRE_MINOR 面积份额: {stats['minor_share_pct']:.2f}%")
    print(f"  邻接边数          : {stats['adjacency_edges']}")
    shares = sorted(stats["entity_shares"].items(), key=lambda item: item[1], reverse=True)
    print("  面积份额 Top8     : " + ", ".join(
        f"{code} {share:.1%}" for code, share in shares[:8]
    ))
    print("  面积份额 Bottom8  : " + ", ".join(
        f"{code} {share:.1%}" for code, share in shares[-8:]
    ))
    multi = stats["multi_part_entities"]
    print(f"  多块飞地实体      : {len(multi)} 个 → {multi}")
    print(f"  -> {stats['entities_path']}")
    print(f"  -> {stats['adjacency_path']}")


def main() -> int:
    stats = build_and_write()
    _print_summary(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
