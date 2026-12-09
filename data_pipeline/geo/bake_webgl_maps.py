"""Milestone 1：离线烘焙 WebGL 地图贴图与元数据（100% 本地、零在线请求）。

为 ``era1`` / ``era2`` / ``era3`` / ``era4`` 四个时代在 ``data/maps/eraN/`` 目录内
生成 4 类静态资产：

* ``provinces_id.png``   4096×2048 RGB24 —— 严格无抗锯齿的省份索引图
  （R/G/B 三通道按小端序打包 ``idx``，``0`` 为海洋）；
* ``border_sdf.png``     4096×2048 RGBA8 —— 省级/国界/海岸有符号距离场 + 陆地掩膜；
* ``terrain_paper.png``  4096×2048 RGB24 —— 羊皮纸纤维 + 山体阴影 + 海图晕渲底图；
* ``provinces_meta.json`` —— 贴图契约 + 省份/国家标注元数据。

统一投影（等经纬度，裁去南极冰盖）::

    bounds = [-180.0, -60.0, 180.0, 82.0]   # min_lon, min_lat, max_lon, max_lat
    x = (lon + 180.0) / 360.0 * W
    y = (82.0 - lat) / 142.0 * H            # 图像 y 向下（南），不做 Y 轴翻转

UV 约定（配合前端 Three.js ``texture.flipY = false``）：``u = x / W``、
``v = y / H``，即 ``u`` 西→东、``v`` 北→南。

运行方式::

    .venv\\Scripts\\python.exe -m data_pipeline.geo.bake_webgl_maps
    .venv\\Scripts\\python.exe -m data_pipeline.geo.bake_webgl_maps --era era2
    .venv\\Scripts\\python.exe -m data_pipeline.geo.bake_webgl_maps --width 4096 --height 2048

本模块只依赖 ``numpy`` / ``scipy`` / ``Pillow`` / ``shapely``，不引入 GDAL/OpenCV
等重型 GIS 依赖；所有噪声均由固定种子派生，任意机器、任意进程结果完全一致。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.algorithms.polylabel import polylabel
from shapely.geometry import Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from backend.palette import country_color
from backend.paths import get_resource_path

# --------------------------------------------------------------------------- #
# 1. 全局常量：时代、投影、通道归一化尺度
# --------------------------------------------------------------------------- #

ERA_KEYS: tuple[str, ...] = ("era1", "era2", "era3", "era4")
ERA_ID_FALLBACK: dict[str, str] = {
    "era1": "era1_ancient",
    "era2": "era2_renaissance",
    "era3": "era3_imperial",
    "era4": "era4_modern",
}

DEFAULT_WIDTH = 4096
DEFAULT_HEIGHT = 2048

#: ``(min_lon, min_lat, max_lon, max_lat)``：裁去南极冰盖（-60° 以南）。
BOUNDS: tuple[float, float, float, float] = (-180.0, -60.0, 180.0, 82.0)
SPAN_LON = BOUNDS[2] - BOUNDS[0]
SPAN_LAT = BOUNDS[3] - BOUNDS[1]

#: 省级边界距离归一化尺度（像素）。
PROVINCE_DIST_NORM_PX = 24.0
#: 国界距离 / 海岸距离归一化尺度（像素）。
COUNTRY_DIST_NORM_PX = 32.0
COAST_DIST_NORM_PX = 32.0

OCEAN_RGB = (0, 0, 0)

# --------------------------------------------------------------------------- #
# 2. 视觉常量：羊皮纸 / 海洋 / 地形高程
# --------------------------------------------------------------------------- #

LAND_PAPER_RGB = np.array([219.0, 206.0, 178.0], dtype=np.float32)
OCEAN_BASE_RGB = np.array([174.0, 190.0, 191.0], dtype=np.float32)
SHALLOW_TINT_RGB = np.array([30.0, 10.0, -20.0], dtype=np.float32)
DEEP_TINT_RGB = np.array([26.0, 30.0, 24.0], dtype=np.float32)
ROCK_RGB = np.array([203.0, 197.0, 184.0], dtype=np.float32)
TUNDRA_RGB = np.array([208.0, 212.0, 208.0], dtype=np.float32)

#: 省份 ``terrain`` 属性 → 基础海拔（0..1，仅用于塑造连续高程场）。
TERRAIN_ELEVATION: dict[str, float] = {
    "mountains": 0.92,
    "hills": 0.52,
    "forest": 0.34,
    "plains": 0.20,
    "desert": 0.24,
    "marsh": 0.12,
    "coast": 0.08,
}
TERRAIN_FALLBACK_ELEVATION = 0.26

#: 省份 ``terrain`` 属性 → 羊皮纸底色（暖米黄系，保证正片叠底后不发灰）。
TERRAIN_PAPER_RGB: dict[str, tuple[float, float, float]] = {
    "plains": (230.0, 217.0, 188.0),
    "forest": (214.0, 211.0, 180.0),
    "hills": (224.0, 212.0, 184.0),
    "mountains": (207.0, 201.0, 187.0),
    "marsh": (213.0, 215.0, 189.0),
    "coast": (228.0, 218.0, 193.0),
    "desert": (234.0, 216.0, 177.0),
}
TERRAIN_FALLBACK_PAPER = (223.0, 211.0, 184.0)

# --------------------------------------------------------------------------- #
# 3. 精选国家主色（P 社历史美学；未列出的国家回退 backend.palette 确定性色）
# --------------------------------------------------------------------------- #

COUNTRY_COLOR_OVERRIDES: dict[str, dict[str, str]] = {
    "era1": {
        "ATH": "#3f6fa8",
        "SPA": "#8c3b3b",
        "PER": "#b08a2e",
        "CAR": "#6b4a7a",
        "MAC": "#7a5c2e",
        "ROMANR": "#7b2f2f",
        "SYR": "#6a7f4a",
        "THE": "#4a6b8a",
        "COR": "#8a6a3a",
        "ETRURI": "#8a5a4a",
        "MIL": "#5a6f8c",
    },
    "era2": {
        "VEN": "#a32e2e",
        "GEN": "#c88a2e",
        "OTT": "#2f754f",
        "PAP": "#d4c082",
        "FRA": "#2b5c9e",
        "FRANCE": "#2b5c9e",
        "MIL": "#5a6f8c",
        "HUN": "#7b4a4a",
        "POLAND": "#b0524a",
        "BYZ": "#7a3a5a",
        "MAM": "#c0a050",
        "ARAGN": "#c9a14a",
        "CASTIL": "#a86a3a",
        "PORTUG": "#4a7a5a",
        "ENGLIS": "#8a4a5a",
        "SCOTLA": "#5a6a8a",
        "SICILY": "#c8a048",
        "SARDIN": "#a07a4a",
        "CORSIC": "#7a8a6a",
        "NAVARR": "#8a4a6a",
        "GRANAD": "#a04a4a",
        "MOROCC": "#6a7a4a",
        "HAFSID": "#5a7a5a",
        "BOSNIA": "#7a6a4a",
        "TEUTON": "#4a4a4a",
        "CYPRUS": "#c8a860",
        "TREBIZ": "#6a5a7a",
        "GEORGI": "#8a5a4a",
        "SELJUK": "#4a7a6a",
        "MOLDOV": "#7a7a4a",
        "PRINCI": "#8a6a4a",
        "BEYLIK": "#7a8a6a",
        "HRE_BOH": "#c48d32",
        "HRE_HAB": "#d6c8bc",
        "HRE_AUT": "#d6c8bc",
        "HRE_BRA": "#4a607a",
        "HRE_MINOR": "#8d8b74",
        "HRE_SAX": "#6f8a4a",
        "HRE_PAL": "#8a6a9e",
        "HRE_MAI": "#b06a4a",
        "HRE_TRI": "#7a6a4a",
        "HRE_COL": "#8a4a3a",
        "HRE_BAV": "#5f7fa0",
        "HRE_WUR": "#a06a5a",
        "HRE_HES": "#5a7a6a",
        "HRE_SAV": "#7a5a6a",
        "HRE_SAL": "#c0a86a",
        "HRE_WRZ": "#a08a5a",
        "HRE_MUN": "#8a7a5a",
        "HRE_UTR": "#6a7a8a",
        "HRE_BRE": "#7a6a5a",
    },
    "era3": {
        "DEU": "#4a5568",
        "GBR": "#a03a3a",
        "FRA": "#3a5fa0",
        "RUS": "#4a6b4a",
        "AUT": "#c0a06a",
        "OTT": "#6a7a4a",
        "ITA": "#7a9a6a",
        "USA": "#3a5a8a",
        "JPN": "#b04a4a",
        "CHN": "#b08a3a",
        "QNG": "#a06a4a",
        "BELGIU": "#b08a4a",
        "NETHERLA": "#d08a3a",
        "NETHER": "#d08a3a",
        "LUXEMB": "#6a9ab0",
        "SWITZE": "#a04a4a",
        "SERBIA": "#6a5a8a",
        "MONTEN": "#7a4a4a",
        "BRAZIL": "#4a8a5a",
        "CANADA": "#a04a4a",
        "AUSTRA": "#c08a4a",
        "ARGENT": "#6a9ac0",
        "MEXICO": "#5a8a4a",
        "PERSIA": "#7a8a5a",
        "ARABIA": "#c0a06a",
        "MONGOL": "#a08a6a",
        "EGYPT": "#c0a860",
    },
    "era4": {
        "KOR": "#4a7aa8",
        "PRK": "#a04a4a",
        "USA": "#3a5a8a",
        "JPN": "#b04a4a",
        "CHN": "#b08a3a",
        "RUS": "#5a6b8a",
        "INDIA": "#c08a3a",
        "BRAZIL": "#4a8a5a",
        "CANADA": "#a04a4a",
        "AUSTRA": "#c08a4a",
        "ARGENT": "#6a9ac0",
        "MEXICO": "#5a8a4a",
        "IRAN": "#7a8a5a",
        "SAUDIA": "#c0a06a",
        "TURKEY": "#8a4a5a",
        "INDONE": "#b04a4a",
        "NIGERIA": "#5a8a4a",
        "EGYPT": "#c0a860",
        "SOUTHA": "#c08a4a",
        "KAZAKH": "#6a9ab0",
        "MONGOL": "#a08a6a",
        "VIETNA": "#b05a4a",
        "THAILA": "#8a6a9e",
        "PAKIST": "#4a7a5a",
    },
}

#: 未定地区 / 南极洲等背景实体的统一低饱和色。
BACKGROUND_COLOR = "#b9b3a2"

# --------------------------------------------------------------------------- #
# 4. era2 重点省份历史中文地名（按 1348 年政治地理显式映射）
# --------------------------------------------------------------------------- #

ERA2_HISTORICAL_NAMES: dict[str, str] = {
    # 意大利半岛
    "PV_ERA2_0001": "威尼托",
    "PV_ERA2_0002": "弗留利",
    "PV_ERA2_0003": "特伦蒂诺",
    "PV_ERA2_0004": "利古里亚",
    "PV_ERA2_0005": "热那亚",
    "PV_ERA2_0006": "卢尼贾纳",
    "PV_ERA2_0013": "罗马",
    "PV_ERA2_0014": "翁布里亚",
    "PV_ERA2_0015": "阿布鲁佐",
    "PV_ERA2_0016": "那不勒斯",
    "PV_ERA2_0017": "蒙费拉托",
    "PV_ERA2_0018": "米兰",
    "PV_ERA2_0019": "科莫",
    "PV_ERA2_0064": "托斯卡纳",
    "PV_ERA2_0077": "西西里",
    "PV_ERA2_0078": "撒丁",
    "PV_ERA2_0079": "科西嘉",
    # 巴尔干 / 地中海东部
    "PV_ERA2_0007": "马其顿",
    "PV_ERA2_0008": "色雷斯",
    "PV_ERA2_0009": "君士坦丁堡",
    "PV_ERA2_0010": "安纳托利亚",
    "PV_ERA2_0011": "科尼亚",
    "PV_ERA2_0012": "安卡拉",
    "PV_ERA2_0066": "雅典",
    "PV_ERA2_0067": "开罗",
    "PV_ERA2_0068": "耶路撒冷",
    "PV_ERA2_0075": "波斯尼亚",
    "PV_ERA2_0076": "塞浦路斯",
    "PV_ERA2_0187": "突尼斯",
    # 匈牙利 / 波兰 / 东欧
    "PV_ERA2_0020": "达尔马提亚",
    "PV_ERA2_0021": "巴奇卡",
    "PV_ERA2_0022": "布达",
    "PV_ERA2_0023": "上匈牙利",
    "PV_ERA2_0024": "巴纳特",
    "PV_ERA2_0025": "特兰西瓦尼亚",
    "PV_ERA2_0073": "克拉科夫",
    "PV_ERA2_0074": "波列西耶",
    # 伊比利亚 / 西欧
    "PV_ERA2_0026": "穆尔西亚",
    "PV_ERA2_0027": "巴伦西亚",
    "PV_ERA2_0028": "阿拉贡",
    "PV_ERA2_0029": "加泰罗尼亚",
    "PV_ERA2_0030": "鲁西永",
    "PV_ERA2_0069": "法兰西岛",
    "PV_ERA2_0070": "里昂",
    "PV_ERA2_0071": "卡斯蒂利亚",
    "PV_ERA2_0072": "莱昂",
    "PV_ERA2_0081": "葡萄牙",
    "PV_ERA2_0166": "布列塔尼",
    "PV_ERA2_0178": "英格兰",
    "PV_ERA2_0181": "格拉纳达",
    "PV_ERA2_0209": "摩洛哥",
    "PV_ERA2_0212": "纳瓦拉",
    "PV_ERA2_0225": "苏格兰",
    # 神圣罗马帝国 18 实体
    "PV_ERA2_0031": "布拉格",
    "PV_ERA2_0032": "摩拉维亚",
    "PV_ERA2_0033": "西里西亚",
    "PV_ERA2_0034": "奥帕瓦",
    "PV_ERA2_0035": "蒂罗尔",
    "PV_ERA2_0036": "施蒂里亚",
    "PV_ERA2_0037": "上奥地利",
    "PV_ERA2_0038": "维也纳",
    "PV_ERA2_0039": "勃兰登堡",
    "PV_ERA2_0040": "柏林",
    "PV_ERA2_0041": "波美拉尼亚",
    "PV_ERA2_0042": "新边区",
    "PV_ERA2_0043": "马格德堡",
    "PV_ERA2_0044": "维滕贝格",
    "PV_ERA2_0045": "迈森",
    "PV_ERA2_0046": "普法尔茨",
    "PV_ERA2_0047": "海德堡",
    "PV_ERA2_0048": "上普法尔茨",
    "PV_ERA2_0049": "美因茨",
    "PV_ERA2_0050": "特里尔",
    "PV_ERA2_0051": "科隆",
    "PV_ERA2_0052": "纽伦堡",
    "PV_ERA2_0053": "慕尼黑",
    "PV_ERA2_0054": "下巴伐利亚",
    "PV_ERA2_0055": "帕绍",
    "PV_ERA2_0056": "符腾堡",
    "PV_ERA2_0057": "黑森",
    "PV_ERA2_0058": "萨伏依",
    "PV_ERA2_0059": "萨尔茨堡",
    "PV_ERA2_0060": "维尔茨堡",
    "PV_ERA2_0061": "明斯特",
    "PV_ERA2_0062": "乌得勒支",
    "PV_ERA2_0063": "不来梅",
    "PV_ERA2_0065": "卢萨蒂亚",
}

_PLACEHOLDER_SUFFIX_RE = re.compile(r"\s*(?:省\s*\d+|Province\s*\d+)\s*$", re.IGNORECASE)

# --------------------------------------------------------------------------- #
# 5. 内置真实主要山脉脊线（lon, lat）+ 高斯带宽（度）+ 振幅
# --------------------------------------------------------------------------- #

MOUNTAIN_RANGES: tuple[tuple[str, tuple[tuple[float, float], ...], float, float], ...] = (
    ("alps", ((5.9, 45.4), (7.6, 46.0), (9.2, 46.4), (10.6, 46.7), (12.0, 46.9),
              (13.4, 47.1), (14.8, 47.4), (16.2, 47.6)), 0.85, 1.00),
    ("apennines", ((7.9, 44.4), (9.3, 44.2), (10.8, 43.4), (12.2, 42.4),
                   (13.4, 41.4), (14.6, 40.4), (15.7, 39.7)), 0.55, 0.78),
    ("carpathians", ((17.6, 49.4), (19.2, 49.2), (20.7, 49.3), (22.0, 48.9),
                     (23.2, 48.3), (24.5, 47.6), (25.8, 46.8)), 0.75, 0.86),
    ("pyrenees", ((-1.6, 43.2), (0.1, 42.8), (1.6, 42.6), (2.8, 42.4)), 0.42, 0.72),
    ("balkans", ((20.6, 43.1), (21.9, 42.5), (23.1, 42.2), (24.6, 41.7),
                 (25.6, 41.1)), 0.55, 0.62),
    ("anatolia", ((29.2, 40.1), (31.2, 39.6), (33.2, 39.1), (35.2, 38.7),
                  (37.2, 38.2), (39.4, 38.0), (41.4, 38.4)), 0.85, 0.72),
    ("caucasus", ((40.0, 43.5), (42.2, 42.9), (44.2, 42.7), (46.2, 42.4),
                  (48.0, 41.8)), 0.6, 0.98),
    ("urals", ((58.2, 64.5), (59.0, 61.0), (59.6, 57.8), (58.6, 54.8),
               (57.4, 51.8)), 0.9, 0.6),
    ("himalaya", ((73.5, 35.8), (76.5, 34.0), (79.5, 31.5), (82.5, 29.8),
                  (85.8, 28.6), (89.0, 28.0), (92.0, 28.2), (95.2, 29.2)), 0.75, 1.15),
    ("tibet", ((79.5, 34.4), (83.5, 33.4), (87.5, 32.5), (91.5, 31.8),
               (95.5, 31.4), (99.0, 31.0)), 1.9, 0.72),
    ("tianshan", ((69.5, 42.2), (73.5, 42.5), (77.5, 42.8), (81.5, 43.0),
                  (85.5, 43.2)), 0.7, 0.9),
    ("altai", ((85.8, 49.2), (87.8, 48.2), (89.8, 47.2), (91.8, 46.6)), 0.7, 0.78),
    ("taebaek", ((126.9, 38.6), (127.9, 37.6), (128.4, 36.6), (128.7, 35.6)), 0.32, 0.6),
    ("japan", ((140.6, 42.6), (140.0, 40.2), (139.0, 37.7), (138.0, 36.2),
               (136.6, 35.2), (135.0, 34.2), (133.0, 33.6)), 0.45, 0.68),
    ("rockies", ((-118.0, 55.0), (-116.0, 50.0), (-114.0, 45.0), (-112.0, 40.0),
                 (-110.0, 36.0), (-108.0, 33.0)), 1.2, 0.9),
    ("andes", ((-72.0, 10.0), (-75.0, -5.0), (-77.0, -15.0), (-70.0, -25.0),
               (-70.0, -35.0), (-71.0, -45.0)), 0.9, 0.95),
    ("atlas", ((-8.0, 32.0), (-4.0, 33.0), (0.0, 34.0), (4.0, 35.0), (8.0, 35.0)), 0.7, 0.55),
    ("zagros", ((45.8, 36.2), (48.0, 33.2), (51.0, 30.2), (54.0, 28.2)), 0.75, 0.7),
    ("ethiopia", ((37.0, 14.0), (39.0, 10.0), (40.0, 6.0)), 0.85, 0.62),
    ("cameroon", ((9.0, 6.0), (12.0, 4.0), (15.0, 2.0)), 0.8, 0.42),
    ("south-africa", ((28.0, -30.0), (30.0, -27.0), (31.0, -24.0)), 0.8, 0.5),
    ("australia-east", ((148.0, -36.0), (150.0, -31.0), (147.0, -25.0),
                        (145.0, -20.0)), 0.9, 0.5),
    ("new-zealand", ((172.0, -44.0), (173.0, -41.0), (176.0, -39.0)), 0.5, 0.7),
    ("scandes", ((7.0, 61.0), (10.0, 63.0), (14.0, 66.0), (17.0, 68.0)), 0.9, 0.7),
    ("scottish-highlands", ((-5.0, 57.0), (-4.0, 56.0)), 0.5, 0.35),
    ("iberia-central", ((-4.0, 40.0), (-2.0, 39.0)), 0.6, 0.36),
    ("madagascar", ((47.0, -14.0), (47.5, -19.0), (46.8, -24.0)), 0.5, 0.6),
    ("borneo", ((113.0, 3.0), (115.5, 1.0), (117.0, -1.0)), 0.9, 0.38),
    ("new-guinea", ((137.0, -4.0), (141.0, -5.0), (145.0, -6.0)), 0.8, 0.62),
)


# --------------------------------------------------------------------------- #
# 6. 基础工具：数据读取、投影、几何遍历
# --------------------------------------------------------------------------- #


def _log(message: str) -> None:
    """统一进度输出（保持 stdout 可被 pytest 安全捕获）。"""
    print(f"[bake] {message}", flush=True)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _seed_for(*parts: str) -> int:
    """把任意字符串组合折叠为 32 位确定性随机种子。"""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def project_xy(lon: float, lat: float, width: int, height: int) -> tuple[float, float]:
    """经纬度 → 像素坐标（左上角原点，y 向南递增）。"""
    x = (float(lon) - BOUNDS[0]) / SPAN_LON * width
    y = (BOUNDS[3] - float(lat)) / SPAN_LAT * height
    return x, y


def project_ring(
    ring: Iterable[Sequence[float]], width: int, height: int
) -> list[tuple[float, float]]:
    """把 GeoJSON 外环/内环投影为像素坐标环。"""
    return [project_xy(point[0], point[1], width, height) for point in ring]


def _ring_area_px(ring: Sequence[tuple[float, float]]) -> float:
    """鞋带公式：像素坐标环的有向面积（绝对值为像素面积）。"""
    if len(ring) < 3:
        return 0.0
    total = 0.0
    x0, y0 = ring[0]
    for x1, y1 in ring[1:]:
        total += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return total * 0.5


def iter_polygons(geometry: BaseGeometry | None) -> Iterator[Polygon]:
    """递归展开 ``Polygon`` / ``MultiPolygon`` / ``GeometryCollection``。"""
    if geometry is None or geometry.is_empty:
        return
    geom_type = geometry.geom_type
    if geom_type == "Polygon":
        yield geometry  # type: ignore[misc]
    elif geom_type in {"MultiPolygon", "GeometryCollection"}:
        for part in geometry.geoms:  # type: ignore[attr-defined]
            yield from iter_polygons(part)


def encode_idx(idx: int) -> tuple[int, int, int]:
    """整数索引 → RGB 三元组（小端序）。"""
    return (idx & 0xFF, (idx >> 8) & 0xFF, (idx >> 16) & 0xFF)


def decode_id_grid(canvas: Image.Image) -> np.ndarray:
    """RGB 索引图 → ``int32`` 索引矩阵。"""
    rgb = np.asarray(canvas, dtype=np.uint8).astype(np.int32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16)


def _resize(
    array: np.ndarray,
    size: tuple[int, int],
    resample: int = Image.BILINEAR,
) -> np.ndarray:
    """``float32`` 数组确定性重采样到 ``(height, width)``（PIL C 实现，跨平台稳定）。"""
    height, width = size
    image = Image.fromarray(np.ascontiguousarray(array, dtype=np.float32), mode="F")
    if image.size != (width, height):
        image = image.resize((width, height), resample)
    return np.array(image, dtype=np.float32, copy=True)


def _value_noise(
    size: tuple[int, int],
    seed: int,
    base_shape: tuple[int, int] = (4, 8),
    octaves: int = 6,
    persistence: float = 0.55,
    resample: int = Image.BICUBIC,
) -> np.ndarray:
    """多八度 value noise fBm（白噪声网格 + 双三次/双线性上采样），值域约 ``[0, 1]``。

    全部随机量由 ``numpy.random.default_rng(seed)`` 产生，固定种子即固定结果。
    """
    height, width = size
    rng = np.random.default_rng(seed)
    total = np.zeros(size, dtype=np.float32)
    amplitude = 1.0
    norm = 0.0
    grid_h, grid_w = base_shape
    for _ in range(octaves):
        grid_h = max(2, min(height, grid_h))
        grid_w = max(2, min(width, grid_w))
        layer = rng.random((grid_h, grid_w), dtype=np.float32)
        total += amplitude * _resize(layer, size, resample)
        norm += amplitude
        amplitude *= persistence
        grid_h *= 2
        grid_w *= 2
    return total / max(norm, 1e-6)


def _fbm_centered(size: tuple[int, int], seed: int, **kwargs: Any) -> np.ndarray:
    """以 0 为中心的 fBm（值域约 ``[-0.5, 0.5]``）。"""
    return _value_noise(size, seed, **kwargs) - 0.5


# --------------------------------------------------------------------------- #
# 7. 省份记录与光栅化
# --------------------------------------------------------------------------- #


@dataclass
class ProvinceRecord:
    """一个省份在烘焙过程中的全部中间数据。"""

    idx: int
    province_id: str
    owner_id: str
    properties: dict[str, Any]
    geometry: BaseGeometry
    terrain: str
    polylabel_px: tuple[float, float]
    area_px: int = 0


def _largest_polygon(geometry: BaseGeometry, width: int, height: int) -> Polygon | None:
    """返回投影后像素面积最大的子多边形（用于 polylabel 与主轴）。"""
    best: Polygon | None = None
    best_area = -1.0
    for polygon in iter_polygons(geometry):
        area = abs(_ring_area_px(project_ring(polygon.exterior.coords, width, height)))
        if area > best_area:
            best, best_area = polygon, area
    return best


def _polylabel_px(polygon: Polygon, width: int, height: int) -> tuple[float, float]:
    """像素空间 polylabel（视觉中心，保证落在多边形内部）。"""
    ring = project_ring(polygon.exterior.coords, width, height)
    projected = Polygon(ring)
    if not projected.is_valid:
        projected = projected.buffer(0)
    if projected.is_empty:
        return (width * 0.5, height * 0.5)
    try:
        point = polylabel(projected, tolerance=1.0)
    except Exception:  # pragma: no cover - 极端退化几何兜底
        point = projected.representative_point()
    return (float(point.x), float(point.y))


def build_records(
    era_key: str,
    width: int,
    height: int,
) -> tuple[list[ProvinceRecord], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """读取 ``provinces.geojson`` / ``provinces.index.json`` 并构造省份记录。"""
    era_dir = get_resource_path(f"data/maps/{era_key}")
    index: dict[str, Any] = _load_json(era_dir / "provinces.index.json")
    geojson: dict[str, Any] = _load_json(era_dir / "provinces.geojson")

    features: dict[str, dict[str, Any]] = {}
    for feature in geojson.get("features", []):
        props = feature.get("properties") or {}
        province_id = str(props.get("province_id") or props.get("id") or "")
        if province_id and province_id not in features:
            features[province_id] = feature

    records: list[ProvinceRecord] = []
    for idx, province_id in enumerate(sorted(index), start=1):
        entry = index[province_id]
        feature = features.get(province_id)
        if feature is None:
            raise ValueError(f"{era_key}: 省份 {province_id} 在 provinces.geojson 中缺失")
        geometry = shape(feature["geometry"])
        largest = _largest_polygon(geometry, width, height)
        if largest is None:
            px, py = width * 0.5, height * 0.5
        else:
            px, py = _polylabel_px(largest, width, height)
        records.append(
            ProvinceRecord(
                idx=idx,
                province_id=province_id,
                owner_id=str(entry.get("owner_id") or ""),
                properties=entry,
                geometry=geometry,
                terrain=str(entry.get("terrain") or ""),
                polylabel_px=(px, py),
            )
        )
    return records, index, geojson, features


def rasterize_province_ids(
    records: Sequence[ProvinceRecord], width: int, height: int
) -> Image.Image:
    """严格关闭抗锯齿地把省份索引绘制到 RGB 画布。

    策略：按像素面积从大到小绘制；每个多边形先填外环，再把内洞填回 ``0``（海洋）。
    由于“洞内的省”必然比“含洞的省”面积更小，会在此后被覆盖绘制，因此嵌套/飞地
    关系天然正确，且不产生任何灰边或混合像素。
    """
    canvas = Image.new("RGB", (width, height), OCEAN_RGB)
    draw = ImageDraw.Draw(canvas)
    items: list[tuple[float, int, list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    for record in records:
        for polygon in iter_polygons(record.geometry):
            shell = project_ring(polygon.exterior.coords, width, height)
            holes = [project_ring(ring.coords, width, height) for ring in polygon.interiors]
            items.append((abs(_ring_area_px(shell)), record.idx, shell, holes))
    items.sort(key=lambda item: item[0], reverse=True)
    for _area, idx, shell, holes in items:
        color = encode_idx(idx)
        draw.polygon(shell, fill=color)
        for hole in holes:
            if len(hole) >= 3:
                draw.polygon(hole, fill=OCEAN_RGB)
    return canvas


def enforce_min_pixels(
    canvas: Image.Image,
    records: Sequence[ProvinceRecord],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """保证每个省份至少 1 像素：零像素省份在 polylabel 附近就近补点。

    相邻迷你省份的 polylabel 可能落在同一像素（或 3×3 邻域互相重叠），
    固定矩形补丁会互相覆盖导致永不收敛；因此逐像素螺旋就近补点：
    只占用海洋像素或像素数 ≥3 的省份像素，且不与本轮已补像素冲突。

    返回 ``(id_grid, counts)``。投影裁去南极冰盖后，``南极洲`` 等完全位于 ``-60°``
    以南的省份会被钉在图像最近的合法像素上（仍保留索引与元数据）。
    """
    ids = decode_id_grid(canvas)
    size = len(records) + 1
    draw = ImageDraw.Draw(canvas)
    for _attempt in range(4):
        counts = np.bincount(ids.ravel(), minlength=size)
        missing = [record for record in records if counts[record.idx] == 0]
        if not missing:
            break
        painted: set[tuple[int, int]] = set()
        for record in missing:
            x = min(max(record.polylabel_px[0], 1.0), width - 2.0)
            y = min(max(record.polylabel_px[1], 1.0), height - 2.0)
            cx, cy = int(round(x)), int(round(y))
            target = _nearest_paintable_pixel(ids, counts, painted, cx, cy, width, height)
            if target is not None:
                px, py = target
                draw.point((px, py), fill=encode_idx(record.idx))
                ids[py, px] = record.idx
                painted.add(target)
            else:  # pragma: no cover - 兜底：退化回 3×3 实心块
                draw.rectangle((cx - 1, cy - 1, cx + 1, cy + 1), fill=encode_idx(record.idx))
                y0, y1 = max(cy - 1, 0), min(cy + 2, height)
                x0, x1 = max(cx - 1, 0), min(cx + 2, width)
                ids[y0:y1, x0:x1] = record.idx
        ids = decode_id_grid(canvas)
    counts = np.bincount(ids.ravel(), minlength=size)
    return ids, counts


def _nearest_paintable_pixel(
    ids: np.ndarray,
    counts: np.ndarray,
    painted: set[tuple[int, int]],
    cx: int,
    cy: int,
    width: int,
    height: int,
    radius: int = 32,
) -> tuple[int, int] | None:
    """从 ``(cx, cy)`` 螺旋向外找最近可补点像素。

    可补点 = 不在本轮已补集合中，且当前为海洋（0）或归属省份像素数 ≥3
    （抢走 1 像素后仍不为零）。
    """
    for r in range(0, radius + 1):
        y0, y1 = max(cy - r, 0), min(cy + r + 1, height)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, width)
        for py in range(y0, y1):
            for px in range(x0, x1):
                if r > 0 and abs(px - cx) != r and abs(py - cy) != r:
                    continue  # 只看外环，内环已在更小半径处理
                if (px, py) in painted:
                    continue
                owner = int(ids[py, px])
                if owner == 0 or counts[owner] >= 3:
                    return (px, py)
    return None


def _neighbor_diff(grid: np.ndarray) -> np.ndarray:
    """标记与 8 邻域存在不同取值的像素（边界像素集合）。"""
    diff = np.zeros(grid.shape, dtype=bool)
    for axis, other in ((0, 1), (1, 0)):
        if axis == 0:
            left = grid[:-1, :]
            right = grid[1:, :]
        else:
            left = grid[:, :-1]
            right = grid[:, 1:]
        mismatch = left != right
        if axis == 0:
            diff[:-1, :] |= mismatch
            diff[1:, :] |= mismatch
        else:
            diff[:, :-1] |= mismatch
            diff[:, 1:] |= mismatch
    for dy in (1,):
        for dx in (1,):
            a = grid[:-dy, :-dx]
            b = grid[dy:, dx:]
            mismatch = a != b
            diff[:-dy, :-dx] |= mismatch
            diff[dy:, dx:] |= mismatch
            a = grid[:-dy, dx:]
            b = grid[dy:, :-dx]
            mismatch = a != b
            diff[:-dy, dx:] |= mismatch
            diff[dy:, :-dx] |= mismatch
    return diff


# --------------------------------------------------------------------------- #
# 8. border_sdf.png
# --------------------------------------------------------------------------- #


def bake_border_sdf(
    id_grid: np.ndarray,
    owner_grid: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 4 通道 SDF：省级边界 / 有符号海岸 / 国界 / 陆地掩膜。

    返回 ``(rgba, d_land_to_coast, d_ocean_to_coast)``，后两者供地形底图复用。
    """
    land = id_grid > 0

    # --- R：到最近“不同省份像素”（含海洋）的欧氏距离 ---------------------
    province_edges = _neighbor_diff(id_grid)
    dist_province = ndimage.distance_transform_edt(~province_edges)
    dist_province += 1.0  # 边界像素自身到相邻异省像素的距离约为 1
    red = np.where(land, np.clip(dist_province / PROVINCE_DIST_NORM_PX, 0.0, 1.0) * 255.0, 0.0)

    # --- G：有符号海岸距离（陆地为正、海洋为负，海岸线 ≈ 128） ------------
    dist_land_to_coast = ndimage.distance_transform_edt(land)
    dist_ocean_to_coast = ndimage.distance_transform_edt(~land)
    signed = np.where(land, dist_land_to_coast, -dist_ocean_to_coast) / COAST_DIST_NORM_PX
    green = np.clip(0.5 + 0.5 * signed, 0.0, 1.0) * 255.0

    # --- B：到最近不同“国家归属像素”（含异国与海洋）的距离 --------------
    country_edges = _neighbor_diff(owner_grid)
    dist_country = ndimage.distance_transform_edt(~country_edges)
    dist_country += 1.0
    blue = np.where(land, np.clip(dist_country / COUNTRY_DIST_NORM_PX, 0.0, 1.0) * 255.0, 0.0)

    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = np.rint(np.clip(red, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 1] = np.rint(np.clip(green, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 2] = np.rint(np.clip(blue, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 3] = np.where(land, 255, 0).astype(np.uint8)

    del dist_province, dist_country, red, green, blue, signed
    return rgba, dist_land_to_coast.astype(np.float32), dist_ocean_to_coast.astype(np.float32)


# --------------------------------------------------------------------------- #
# 9. terrain_paper.png
# --------------------------------------------------------------------------- #


def _ridged_multifractal(
    size: tuple[int, int],
    seed: int,
    base_shape: tuple[int, int] = (32, 64),
    octaves: int = 6,
    persistence: float = 0.55,
) -> np.ndarray:
    """Ridged multifractal（脊状分形）：产生树状分叉的岩脊纹理，值域约 ``[0, 1]``。

    每一层取 ``(1 - |noise|)` 的平方作为“脊”，并用该脊值调制下一层权重，
    使细节只堆积在脊线附近，形成自然的分水岭结构（经典 Musgrave 方法）。
    """
    height, width = size
    rng = np.random.default_rng(seed)
    total = np.zeros(size, dtype=np.float32)
    weight = np.ones(size, dtype=np.float32)
    amplitude = 1.0
    norm = 0.0
    grid_h, grid_w = base_shape
    for _ in range(octaves):
        grid_h = max(2, min(height, grid_h))
        grid_w = max(2, min(width, grid_w))
        layer = rng.random((grid_h, grid_w), dtype=np.float32) * 2.0 - 1.0
        upsampled = _resize(layer, size, Image.BICUBIC)
        crest = np.square(1.0 - np.abs(np.clip(upsampled, -1.0, 1.0)))
        total += amplitude * crest * weight
        weight = np.clip(crest * 1.6, 0.0, 1.0)
        norm += amplitude
        amplitude *= persistence
        grid_h *= 2
        grid_w *= 2
    return total / max(norm, 1e-6)


def _ridge_field(width: int, height: int, seed: int) -> np.ndarray:
    """真实主要山脉的连续高斯脊线场（长程平滑，无省界阶梯）。"""
    cw = max(96, width // 4)
    ch = max(64, height // 4)
    lons = BOUNDS[0] + (np.arange(cw, dtype=np.float64) + 0.5) / cw * SPAN_LON
    lats = BOUNDS[3] - (np.arange(ch, dtype=np.float64) + 0.5) / ch * SPAN_LAT
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    lon_grid = lon_grid.astype(np.float32)
    lat_grid = lat_grid.astype(np.float32)

    field = np.zeros((ch, cw), dtype=np.float32)
    for _name, points, sigma, amplitude in MOUNTAIN_RANGES:
        # 最窄山系也要保证 ~8 px 宽的脊带，否则窄高斯只会得到“一条黑线 + 一圈亮边”。
        sigma = max(sigma, 0.62)
        nearest = np.full((ch, cw), np.inf, dtype=np.float32)
        for (lon0, lat0), (lon1, lat1) in zip(points, points[1:]):
            scale = float(np.cos(np.radians((lat0 + lat1) * 0.5)))
            ax = np.float32((lon1 - lon0) * scale)
            ay = np.float32(lat1 - lat0)
            px = (lon_grid - np.float32(lon0)) * np.float32(scale)
            py = lat_grid - np.float32(lat0)
            denom = float(ax * ax + ay * ay)
            if denom < 1e-9:
                dist = np.hypot(px, py)
            else:
                t = np.clip((px * ax + py * ay) / denom, 0.0, 1.0)
                dist = np.hypot(px - t * ax, py - t * ay)
            np.minimum(nearest, dist, out=nearest)
        core = np.exp(-np.square(nearest / np.float32(sigma)))
        skirt = np.exp(-np.square(nearest / np.float32(sigma * 2.4)))
        field += amplitude * (0.78 * core + 0.40 * skirt).astype(np.float32)

    ridge = _resize(field, (height, width), Image.BICUBIC)
    # 脊线破碎：避免规则高斯带，加入确定性 ridged noise。
    broken = _value_noise((height, width), seed, base_shape=(24, 48), octaves=6,
                          persistence=0.58, resample=Image.BICUBIC)
    ridge *= 0.72 + 0.62 * broken
    return np.clip(ridge, 0.0, 2.4).astype(np.float32)


def bake_terrain_paper(
    id_grid: np.ndarray,
    records: Sequence[ProvinceRecord],
    dist_land_to_coast: np.ndarray,
    dist_ocean_to_coast: np.ndarray,
    era_key: str,
    width: int,
    height: int,
) -> np.ndarray:
    """烘焙复古羊皮纸 + 山体阴影 + 海洋深度晕渲底图（RGB24，确定性）。"""
    seed = _seed_for("terrain-paper", era_key)
    land = id_grid > 0
    size = (height, width)
    n = len(records)

    # --- 9.1 省份地形属性栅格化（基础高程 + 底色） ------------------------
    elevation_lut = np.zeros(n + 1, dtype=np.float32)
    color_lut = np.zeros((n + 1, 3), dtype=np.float32)
    color_lut[0] = OCEAN_BASE_RGB
    for record in records:
        elevation_lut[record.idx] = TERRAIN_ELEVATION.get(
            record.terrain, TERRAIN_FALLBACK_ELEVATION
        )
        color_lut[record.idx] = TERRAIN_PAPER_RGB.get(record.terrain, TERRAIN_FALLBACK_PAPER)

    base_elevation = np.take(elevation_lut, id_grid)
    base_color = np.take(color_lut, id_grid, axis=0)

    # --- 9.2 连续高程场：省属性 + 山脉脊线 + 多频噪声 --------------------
    ridge = _ridge_field(width, height, _seed_for("ridge", era_key))
    broad = _fbm_centered(size, _seed_for("elev-broad", era_key), base_shape=(6, 12),
                          octaves=4, persistence=0.6, resample=Image.BICUBIC)
    medium = _fbm_centered(size, _seed_for("elev-medium", era_key), base_shape=(48, 96),
                           octaves=4, persistence=0.55, resample=Image.BICUBIC)
    fine = _fbm_centered(size, _seed_for("elev-fine", era_key), base_shape=(128, 256),
                         octaves=4, persistence=0.55, resample=Image.BILINEAR)

    # 省属性只保留“长波”成分（两档大 sigma 平滑），彻底消除省界硬阶梯。
    base_wide = ndimage.gaussian_filter(base_elevation, 40.0)
    base_mid = ndimage.gaussian_filter(base_elevation, 20.0)
    elevation = (
        0.34 * base_wide
        + 0.18 * base_mid
        + 1.00 * ridge
        + 0.44 * broad
        + 0.14 * medium
        + 0.04 * fine
    )
    # 山脉区域的 ridged multifractal：分形岩脊只堆在高脊线附近，避免“管状”阴影。
    ridge_mask = np.clip(ridge * 1.6, 0.0, 1.0) ** 0.8
    rugged = _ridged_multifractal(size, _seed_for("rugged", era_key), base_shape=(28, 56),
                                  octaves=7, persistence=0.58)
    rugged_detail = _ridged_multifractal(size, _seed_for("rugged-fine", era_key),
                                          base_shape=(120, 240), octaves=5, persistence=0.52)
    elevation += (0.74 * rugged + 0.20 * rugged_detail) * ridge_mask
    elevation = ndimage.gaussian_filter(elevation, 1.2) * land
    elevation = np.clip(elevation, 0.0, 2.6)

    # --- 9.3 315° 方位 / 45° 高度角 Lambertian 山体阴影 -------------------
    # 高程以“相对单位”给出：乘以增益把坡度换算成可见的法线扰动（经验值）。
    gy, gx = np.gradient(elevation)
    gain = 13.0
    gxs = gx * gain
    gys = gy * gain
    inv = 1.0 / np.sqrt(gxs * gxs + gys * gys + 1.0)
    # 光照方向：西北（图像坐标 x 向右、y 向下 → 光来自 (-x, -y)），高度角 45°。
    intensity = (0.5 * gxs + 0.5 * gys + math.sqrt(0.5)) * inv
    # 轻度 Lambertian 明暗（0.70–1.14），避免压暗后正片叠底发脏。
    shade = 0.74 + 0.38 * np.clip(intensity, 0.0, 1.0)
    # 坡度墨线：只勾极陡岩壁，起“刻线”作用，不复刻整条山脉。
    slope = np.hypot(gx, gy)
    ink = np.clip((slope - 0.045) * 12.0, 0.0, 1.0) * 0.18

    # --- 9.4 陆地配色：羊皮纸底色 + 地形微调 + 高程岩石 + 纤维噪声 ---------
    smooth_color = ndimage.gaussian_filter(base_color, sigma=(14.0, 14.0, 0.0))
    terrain_tint = smooth_color - LAND_PAPER_RGB
    land_rgb = LAND_PAPER_RGB + 0.60 * terrain_tint

    rock_weight = np.clip((elevation - 0.42) / 0.95, 0.0, 1.0) ** 1.15 * 0.55
    land_rgb = land_rgb * (1.0 - rock_weight[..., None]) + ROCK_RGB * rock_weight[..., None]

    lat_rows = (BOUNDS[3] - (np.arange(height, dtype=np.float32) + 0.5) / height * SPAN_LAT)
    tundra_weight = np.clip((lat_rows - 52.0) / 22.0, 0.0, 1.0) ** 1.3 * 0.34
    land_rgb = land_rgb * (1.0 - tundra_weight[:, None, None]) + TUNDRA_RGB * tundra_weight[:, None, None]

    fiber = _fbm_centered(size, _seed_for("fiber", era_key), base_shape=(8, 16),
                          octaves=7, persistence=0.55, resample=Image.BILINEAR)
    mottle = _fbm_centered(size, _seed_for("mottle", era_key), base_shape=(5, 10),
                           octaves=3, persistence=0.6, resample=Image.BICUBIC)
    paper_grain = _fbm_centered(size, _seed_for("paper-grain", era_key), base_shape=(256, 512),
                                octaves=2, persistence=0.5, resample=Image.BILINEAR)
    land_rgb += (fiber * 9.0 + mottle * 10.0 + paper_grain * 3.0)[..., None]

    land_rgb *= shade[..., None]
    land_rgb *= (1.0 - ink)[..., None]

    # 海岸细墨线：靠岸陆地略压暗，强化海图轮廓。
    coast_ink = np.clip(1.0 - dist_land_to_coast / 4.0, 0.0, 1.0) * 0.10
    land_rgb *= (1.0 - coast_ink)[..., None]

    # --- 9.5 海洋：深度晕渲 + 近岸暖晕 ----------------------------------
    shallow = np.exp(-dist_ocean_to_coast / 15.0)
    deep = np.power(np.clip(dist_ocean_to_coast / 300.0, 0.0, 1.0), 0.8)
    ocean_rgb = (
        OCEAN_BASE_RGB
        + shallow[..., None] * SHALLOW_TINT_RGB
        - deep[..., None] * DEEP_TINT_RGB
    )
    ocean_rgb += (fiber * 4.0 + mottle * 5.0)[..., None]
    # 浅海细碎波纹（确定性低频噪声，避免大面积死板）。
    waves = _fbm_centered(size, _seed_for("waves", era_key), base_shape=(96, 192),
                          octaves=3, persistence=0.55, resample=Image.BILINEAR)
    ocean_rgb += (waves * 5.0)[..., None]

    output = np.where(land[..., None], land_rgb, ocean_rgb)

    # --- 9.6 经纬网格（每 15°）与纸张边缘颗粒 ---------------------------
    graticule = np.ones(size, dtype=np.float32)
    for lon in range(int(BOUNDS[0]), int(BOUNDS[2]) + 1, 15):
        x = int(round((lon - BOUNDS[0]) / SPAN_LON * width)) % width
        factor = 0.952 if lon == 0 else 0.978
        graticule[:, x] *= factor
    for lat in range(-60, int(BOUNDS[3]) + 1, 15):
        y = int(round((BOUNDS[3] - lat) / SPAN_LAT * height))
        if 0 <= y < height:
            factor = 0.952 if lat == 0 else 0.978
            graticule[y, :] *= factor
    output *= graticule[..., None]

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    edge = np.minimum(
        np.minimum(xs, width - 1 - xs)[None, :],
        np.minimum(ys, height - 1 - ys)[:, None],
    )
    edge_weight = np.clip(edge / 110.0, 0.0, 1.0)
    vignette = 0.87 + 0.13 * edge_weight
    grain = _fbm_centered(size, _seed_for("grain", era_key), base_shape=(512, 1024),
                          octaves=2, persistence=0.5, resample=Image.BILINEAR)
    output *= vignette[..., None]
    output += (grain * (1.0 - edge_weight) * 18.0)[..., None]

    return np.rint(np.clip(output, 0.0, 255.0)).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 10. provinces_meta.json
# --------------------------------------------------------------------------- #


#: 国家显示名覆写：底图码与剧本政体码不一致（别名截断）时，``_collect_country_names``
#: 会把首个省份名当成国名（例如 era2 的 HUN 曾显示为省份“克宁”）。这里按政体码
#: 显式给出真实国家名，保证 meta 中任何国家名都不等于省份名、也不等于政体码。
COUNTRY_NAME_OVERRIDES: dict[str, dict[str, str]] = {
    "era1": {
        "CAR": "迦太基",
        "COR": "科林斯城邦",
        "MAC": "马其顿王国",
        "MAGADH": "摩揭陀王国",
        "OLMEC": "奥尔梅克王国",
        "SPA": "斯巴达城邦",
        "SYR": "叙拉古王国",
        "THE": "底比斯城邦",
    },
    "era2": {
        "HUN": "匈牙利王国",
        "BYZ": "拜占庭帝国",
        "MAM": "马穆鲁克苏丹国",
        "MIL": "米兰公国",
        "SERBIA": "塞尔维亚帝国",
        "BULGAR": "第二保加利亚帝国",
        "VOLGAB": "伏尔加保加尔汗国",
        "GREATK": "元朝",
        "NOVGOR": "诺夫哥罗德共和国",
        "AYUTTH": "阿瑜陀耶王国",
        "BRITAN": "不列颠",
        "CHAMPA": "占城国",
        "GRANAD": "格拉纳达王国",
        "GREATZ": "大津巴布韦王国",
        "HADRAM": "哈德拉毛苏丹国",
        "HAINAN": "琼州",
        "PAGAN": "蒲甘王国",
        "ACEH": "亚齐苏丹国",
    },
    "era3": {
        "AUT": "奥匈帝国",
        "HUN": "匈牙利王国",
        "ITA": "意大利王国",
        "JPN": "日本帝国",
        "OTT": "奥斯曼帝国",
        "USA": "美利坚合众国",
        "LUXEMB": "卢森堡大公国",
        "MONTEN": "黑山王国",
        "NETHER": "荷兰王国",
        "FRENCH": "法属圭亚那总督区",
        "GUADEL": "瓜德罗普总督区",
        "MARTIN": "马提尼克总督区",
        "PUERTO": "波多黎各总督区",
        "SAKHAL": "萨哈林岛政权",
    },
    "era4": {
        "PRK": "朝鲜民主主义人民共和国",
        "RUS": "俄罗斯联邦",
        "KOR": "大韩民国",
        "CHN": "中华人民共和国",
        "USA": "美利坚合众国",
        "JPN": "日本国",
        "INDIA": "印度共和国",
    },
}


def _strip_placeholder(name: str) -> str:
    """从 ``"威尼斯共和国省 1"`` / ``"VEN Province 2"`` 中剥离占位后缀。"""
    stripped = _PLACEHOLDER_SUFFIX_RE.sub("", str(name)).strip()
    return stripped or str(name)


def _collect_country_names(
    era_key: str,
    config: dict[str, Any],
    hre_properties: dict[str, dict[str, Any]],
    index: dict[str, Any],
) -> dict[str, str]:
    """汇总国家代码 → 中文显示名（世界 GeoJSON > HRE 名册 > 剧本配置 > 省份名推断）。"""
    names: dict[str, str] = {}

    world_file = {
        "era1": "data/maps/world_bc400.geojson",
        "era2": "data/maps/world_1400.geojson",
        "era3": "data/maps/world_1914.geojson",
        "era4": "data/maps/world_1994.geojson",
    }[era_key]
    world_path = get_resource_path(world_file)
    if world_path.exists():
        for feature in _load_json(world_path).get("features", []):
            props = feature.get("properties") or {}
            code = str(props.get("code") or "")
            if code:
                names[code] = str(
                    props.get("display_name") or props.get("name") or code
                )

    for code, props in hre_properties.items():
        names[code] = str(props.get("display_name") or props.get("name") or code)

    def _visit(entry: Any) -> None:
        if not isinstance(entry, dict):
            return
        code = entry.get("code") or entry.get("country_id") or entry.get("id")
        if code:
            names[str(code)] = str(
                entry.get("display_name") or entry.get("name") or names.get(str(code), code)
            )

    _visit({"code": config.get("player_country"), "display_name": config.get("player_country_name")})
    for key in ("neighbors", "minor_polities"):
        for entry in config.get(key) or []:
            _visit(entry)
    configured_countries = config.get("countries")
    if isinstance(configured_countries, dict):
        for entry in configured_countries.values():
            _visit(entry)

    # 省份名兜底：``owner`` 的首个省名去掉 “省 N / Province N” 后缀。
    for entry in index.values():
        owner = str(entry.get("owner_id") or "")
        if owner and owner not in names:
            names[owner] = _strip_placeholder(str(entry.get("display_name") or owner))

    # 显式覆写最后生效：别名政体（HUN/AUT/PRK/RUS 等）不得落回省份名或政体码。
    for code, display_name in COUNTRY_NAME_OVERRIDES.get(era_key, {}).items():
        names[code] = display_name

    return names


def _country_color(era_key: str, era_id: str, country_id: str) -> str:
    override = COUNTRY_COLOR_OVERRIDES.get(era_key, {}).get(country_id)
    if override:
        return override
    if country_id.startswith("BG") or country_id in {"HRE"}:
        return BACKGROUND_COLOR
    return country_color(era_id, country_id)


def _principal_axis(
    polygon_px: Polygon, width: int
) -> tuple[float, float]:
    """多边形外环 PCA → ``(轴倾角_deg, 主轴跨度_uv)``。"""
    coords = np.asarray(polygon_px.exterior.coords, dtype=np.float64)
    if coords.shape[0] < 4:
        return (0.0, 0.0)
    centered = coords - coords.mean(axis=0, keepdims=True)
    covariance = (centered.T @ centered) / max(coords.shape[0] - 1, 1)
    try:
        _values, vectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError:  # pragma: no cover - 数值退化兜底
        return (0.0, 0.0)
    axis = vectors[:, -1]
    angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
    while angle > 90.0:
        angle -= 180.0
    while angle <= -90.0:
        angle += 180.0
    angle = max(-48.0, min(48.0, angle))
    projection = centered @ axis
    span_uv = float(projection.max() - projection.min()) / float(width)
    return (round(angle, 2), round(span_uv, 6))


def _label_anchors(
    geometry: BaseGeometry, width: int, height: int, min_zoom: float
) -> list[dict[str, Any]]:
    """合并国土几何 → 取面积前 1–2 个显著连通块 → polylabel + 主轴标注锚点。"""
    parts: list[Polygon] = []
    for polygon in iter_polygons(geometry):
        ring = project_ring(polygon.exterior.coords, width, height)
        if len(ring) < 3:
            continue
        projected = Polygon(ring)
        if not projected.is_valid:
            projected = projected.buffer(0)
        for piece in iter_polygons(projected):
            if piece.area > 4.0:
                parts.append(piece)
    if not parts:
        return []
    parts.sort(key=lambda item: item.area, reverse=True)
    selected = [parts[0]]
    if len(parts) > 1 and parts[1].area >= parts[0].area * 0.30:
        selected.append(parts[1])

    anchors: list[dict[str, Any]] = []
    for part in selected:
        point = polylabel(part, tolerance=2.0)
        angle, span_uv = _principal_axis(part, width)
        anchors.append(
            {
                "polylabel_uv": [
                    round(float(point.x) / width, 6),
                    round(float(point.y) / height, 6),
                ],
                "axis_angle_deg": angle,
                "axis_span_uv": span_uv,
                "area_px": int(round(part.area)),
                "min_zoom": min_zoom,
            }
        )
    return anchors


def _min_zoom_for(
    area_px: int, hre_tier: str | None, tier: str
) -> tuple[str, float]:
    """按国土像素面积与 HRE 层级确定 ``tier`` 与标签显现阈值。"""
    if hre_tier == "background":
        return ("background", 2.4)
    if area_px >= 52000:
        return ("superpower", 1.0)
    if area_px >= 12000:
        return ("major", 1.2)
    if hre_tier in {"minor", "major"} and tier in {"major", "minor"}:
        return ("minor" if hre_tier == "minor" else "major", 2.4)
    if area_px >= 2600:
        return ("regional", 2.4)
    return ("minor", 3.8)


def build_meta(
    era_key: str,
    era_id: str,
    width: int,
    height: int,
    records: Sequence[ProvinceRecord],
    index: dict[str, Any],
    hre_properties: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """构造 ``provinces_meta.json`` 内容。"""
    config_path = get_resource_path(f"backend/era_configs/{era_key}.json")
    config: dict[str, Any] = _load_json(config_path) if config_path.exists() else {}
    names = _collect_country_names(era_key, config, hre_properties, index)

    # --- 国家归属分组（按首个省份 idx 排序，保证稳定编号） ----------------
    grouped: dict[str, list[ProvinceRecord]] = {}
    for record in records:
        grouped.setdefault(record.owner_id, []).append(record)
    ordered_countries = sorted(grouped, key=lambda cid: grouped[cid][0].idx)
    country_num = {cid: position for position, cid in enumerate(ordered_countries, start=1)}

    province_entries: list[dict[str, Any]] = []
    for record in records:
        props = record.properties
        # 显示名一律取 provinces.index.json 的真实历史地名。
        # 不再套用 ERA2_HISTORICAL_NAMES（按旧 province_id 硬编码，新数据下会错配），
        # 也不再剥离「省 N」后缀——占位符已在数据层根除。
        display_name = str(props.get("display_name") or props.get("name") or record.province_id)
        province_entries.append(
            {
                "idx": record.idx,
                "province_id": record.province_id,
                "rgb": list(encode_idx(record.idx)),
                "owner_id": record.owner_id,
                "controller_id": str(props.get("controller_id") or record.owner_id),
                "core_ids": [str(cid) for cid in (props.get("core_ids") or [record.owner_id])],
                "display_name": display_name,
                "terrain": record.terrain,
                "manpower": float(props.get("manpower") or 0.0),
                "production": float(props.get("production") or 0.0),
                "development": float(props.get("development") or 0.0),
                "fort_level": int(props.get("fort_level") or 0),
                "unrest": float(props.get("unrest") or 0.0),
                "polylabel_uv": [
                    round(min(max(record.polylabel_px[0] / width, 0.0), 1.0), 6),
                    round(min(max(record.polylabel_px[1] / height, 0.0), 1.0), 6),
                ],
                "area_px": int(record.area_px),
                "adjacency": [str(item) for item in (props.get("adjacency") or [])],
                # v3 新增：真实地名与殖民地标记（见 docs/REDESIGN_CONTRACT_v3.md §2.2）
                "name": str(props.get("name") or display_name),
                "region": str(props.get("region") or ""),
                "seat": str(props.get("seat") or display_name),
                "historical_note": str(props.get("historical_note") or ""),
                "is_colonial": bool(props.get("is_colonial", False)),
                "colonial_owner": props.get("colonial_owner"),
            }
        )

    era_meta = config.get("era_meta") or {}
    player_code = str(config.get("player_country") or "")
    neighbor_codes = {
        str(entry.get("code")) for entry in (config.get("neighbors") or []) if entry.get("code")
    }

    countries: dict[str, Any] = {}
    for country_id in ordered_countries:
        members = grouped[country_id]
        total_area = int(sum(record.area_px for record in members))
        hre_props = hre_properties.get(country_id)
        hre_tier = str(hre_props.get("tier")) if hre_props else None
        forced_tier = "major" if country_id in neighbor_codes or country_id == player_code else "minor"
        if country_id.startswith("BG"):
            forced_tier = "background"
        tier, min_zoom = _min_zoom_for(total_area, hre_tier, forced_tier)
        if hre_props and hre_props.get("is_elector"):
            min_zoom = max(min_zoom, 2.4)
        if country_id.startswith("BG"):
            min_zoom = 3.8

        # 国家标注锚点只取本土（非殖民）省份：否则法国/英国/德国的国名
        # 会被面积更大的殖民地（法属西非、英属印度、德属东非）抢走，
        # 欧洲本土反而没有国名。全为殖民地时才回退到全部成员。
        anchor_members = [
            record
            for record in members
            if not bool(record.properties.get("is_colonial", False))
        ] or list(members)
        geometry: BaseGeometry | None = None
        try:
            geometry = unary_union([record.geometry for record in anchor_members])
        except Exception:  # pragma: no cover - 退化几何兜底
            geometry = None
        anchors = (
            _label_anchors(geometry, width, height, min_zoom) if geometry is not None else []
        )
        if not anchors:
            anchor_province = max(anchor_members, key=lambda item: item.area_px)
            anchors = [
                {
                    "polylabel_uv": [
                        round(min(max(anchor_province.polylabel_px[0] / width, 0.0), 1.0), 6),
                        round(min(max(anchor_province.polylabel_px[1] / height, 0.0), 1.0), 6),
                    ],
                    "axis_angle_deg": 0.0,
                    "axis_span_uv": 0.0,
                    "area_px": int(anchor_province.area_px),
                    "min_zoom": min_zoom,
                }
            ]

        countries[country_id] = {
            "country_num_id": country_num[country_id],
            "display_name": names.get(country_id, country_id),
            "color": _country_color(era_key, era_id, country_id),
            "tier": tier,
            "is_hre_member": bool(
                hre_props or country_id == "HRE" or country_id.startswith("HRE_")
            ),
            "is_hre_emperor": bool(hre_props.get("is_hre_emperor")) if hre_props else False,
            "is_colony_owner": any(
                bool(record.properties.get("is_colonial", False)) for record in members
            ),
            "province_indices": [record.idx for record in members],
            "label_anchors": anchors,
        }

    return {
        "era_id": era_id,
        "era_prefix": era_key,
        "version": 1,
        "projection": {
            "type": "equirectangular",
            "width": width,
            "height": height,
            "bounds": list(BOUNDS),
            "flip_y": False,
        },
        "textures": {
            "provinces_id": f"/data/maps/{era_key}/provinces_id.png",
            "terrain_paper": f"/data/maps/{era_key}/terrain_paper.png",
            "border_sdf": f"/data/maps/{era_key}/border_sdf.png",
        },
        "provinces": province_entries,
        "countries": countries,
    }


# --------------------------------------------------------------------------- #
# 11. 单时代烘焙与 CLI
# --------------------------------------------------------------------------- #


def _era_id_for(era_key: str) -> str:
    config_path = get_resource_path(f"backend/era_configs/{era_key}.json")
    if config_path.exists():
        era_id = _load_json(config_path).get("era_id")
        if era_id:
            return str(era_id)
    return ERA_ID_FALLBACK[era_key]


def _save_png(array: np.ndarray, path: Path, mode: str, compress_level: int = 6) -> None:
    image = Image.fromarray(array, mode=mode)
    image.save(path, format="PNG", optimize=False, compress_level=compress_level)
    _log(f"写入 {path.name}: {path.stat().st_size / 1024 / 1024:.2f} MB ({mode} {image.width}×{image.height})")


def bake_era(
    era_key: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """烘焙单个时代的全部四类资产，返回写出的 ``provinces_meta`` 字典。"""
    if era_key not in ERA_KEYS:
        raise ValueError(f"未知时代 {era_key!r}，可选 {ERA_KEYS}")
    started = time.perf_counter()
    era_id = _era_id_for(era_key)
    era_dir = Path(output_dir) if output_dir is not None else get_resource_path(
        f"data/maps/{era_key}"
    )
    era_dir.mkdir(parents=True, exist_ok=True)
    _log(f"===== {era_key} ({era_id}) @ {width}×{height} → {era_dir}")

    records, index, _geojson, _features = build_records(era_key, width, height)
    _log(f"读取省份 {len(records)} 个（{time.perf_counter() - started:.1f}s）")

    hre_path = get_resource_path(f"data/maps/{era_key}/hre_entities.geojson")
    hre_properties: dict[str, dict[str, Any]] = {}
    if hre_path.exists():
        for feature in _load_json(hre_path).get("features", []):
            props = feature.get("properties") or {}
            code = props.get("code")
            if code:
                hre_properties[str(code)] = dict(props)

    # --- provinces_id.png ------------------------------------------------
    canvas = rasterize_province_ids(records, width, height)
    id_grid, counts = enforce_min_pixels(canvas, records, width, height)
    for record in records:
        record.area_px = int(counts[record.idx])
    _save_png(np.asarray(canvas, dtype=np.uint8), era_dir / "provinces_id.png", "RGB", 9)
    missing = [record.province_id for record in records if record.area_px <= 0]
    if missing:  # pragma: no cover - enforce_min_pixels 已兜底
        raise RuntimeError(f"{era_key}: 省份索引缺失像素 {missing[:5]}")

    # --- 国家归属矩阵 -----------------------------------------------------
    owner_codes = sorted({record.owner_id for record in records},
                         key=lambda cid: next(r.idx for r in records if r.owner_id == cid))
    owner_num = {code: position for position, code in enumerate(owner_codes, start=1)}
    owner_lut = np.zeros(len(records) + 1, dtype=np.int32)
    for record in records:
        owner_lut[record.idx] = owner_num[record.owner_id]
    owner_grid = np.take(owner_lut, id_grid)

    # --- border_sdf.png ---------------------------------------------------
    rgba, dist_land, dist_ocean = bake_border_sdf(id_grid, owner_grid, width, height)
    _save_png(rgba, era_dir / "border_sdf.png", "RGBA", 6)
    del rgba

    # --- terrain_paper.png ------------------------------------------------
    terrain = bake_terrain_paper(
        id_grid, records, dist_land, dist_ocean, era_key, width, height
    )
    _save_png(terrain, era_dir / "terrain_paper.png", "RGB", 6)
    del terrain, dist_land, dist_ocean

    # --- provinces_meta.json ---------------------------------------------
    meta = build_meta(era_key, era_id, width, height, records, index, hre_properties)
    meta_path = era_dir / "provinces_meta.json"
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _log(
        f"写入 provinces_meta.json: {meta_path.stat().st_size / 1024:.0f} KB "
        f"（{len(meta['provinces'])} 省 / {len(meta['countries'])} 国）"
    )
    _log(f"===== {era_key} 完成，用时 {time.perf_counter() - started:.1f}s")
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m data_pipeline.geo.bake_webgl_maps",
        description="离线烘焙 WebGL 地图贴图（provinces_id / border_sdf / terrain_paper）与元数据。",
    )
    parser.add_argument(
        "--era",
        action="append",
        choices=list(ERA_KEYS),
        default=None,
        help="仅烘焙指定时代（可重复；默认全部四时代）",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="贴图宽度（默认 4096）")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="贴图高度（默认 2048）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.width <= 0 or args.height <= 0:
        print("width/height 必须为正整数", file=sys.stderr)
        return 2
    era_keys = tuple(dict.fromkeys(args.era or ERA_KEYS))
    for era_key in era_keys:
        bake_era(era_key, width=args.width, height=args.height)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
