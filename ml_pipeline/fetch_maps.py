"""下载并标准化四时代历史底图为轻量 GeoJSON（data/maps/）。

数据源：aourednik/historical-basemaps（CC-BY-SA），原始档落盘 data/raw/。
输出严格遵循 docs/CONTRACT.md 第 2 节：
    properties = {code, name, display_name, is_actor, centroid[lat, lng]}

用法：
    python ml_pipeline/fetch_maps.py [--force]

设计要点：
- 原始底图缺失的剧本政体（古希腊四城邦、热那亚）用近似历史经纬度多边形补齐，
  并从上级政体（Greek city-states / Holy Roman Empire 等）中差集扣除，避免多边形重叠
  导致点击命中不确定。
- 历史疆域修正（TERRITORY_MERGES）：1914 底图把中国拆成 Manchu Empire / Xinjiang /
  Tibet 三块，统一 unary_union 为「大清帝国」(QNG)；1994 底图单列 Taiwan，并入 CHN。
- 非政体要素按 CN_NAMES 输出规范中文 display_name，玩家悬停任意国家都能看到中文名。
- code 由英文名派生且保证全局唯一（同名多面合并，异名撞码自动加长前缀）。
- 简化使用 shapely.simplify(preserve_topology=True)，按“最精细且 <600KB”自适应选容差。
- 输出要素顺序：背景政体在前、is_actor 政体在后（Leaflet 后绘制者在上，保证可点击）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from shapely.geometry import Point, Polygon, box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MAP_DIR = ROOT / "data" / "maps"

BASE_URL = (
    "https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_{tag}.geojson"
)
SIZE_LIMIT = 2400 * 1024
COORD_PRECISION = 4

# 近似历史范围多边形，坐标顺序 [lng, lat]（GeoJSON 原生顺序）
# 用于补齐原始底图缺失/不可点击的剧本政体。
MANUAL_POLYGONS: dict[str, list[tuple[str, str, str, list[list[float]]]]] = {
    "bc400": [
        (
            "ATH",
            "Attica",
            "雅典",
            [
                [23.55, 38.12], [23.75, 38.20], [23.95, 38.10], [24.05, 37.85],
                [23.90, 37.62], [23.60, 37.68], [23.45, 37.90], [23.55, 38.12],
            ],
        ),
        (
            "SPA",
            "Laconia",
            "斯巴达",
            [
                [22.30, 37.45], [22.60, 37.40], [22.75, 37.10], [22.70, 36.75],
                [22.45, 36.60], [22.25, 36.90], [22.20, 37.20], [22.30, 37.45],
            ],
        ),
        (
            "COR",
            "Corinthia",
            "科林斯",
            [
                [22.55, 37.98], [23.10, 38.02], [23.12, 37.80], [22.80, 37.72],
                [22.57, 37.80], [22.55, 37.98],
            ],
        ),
        (
            "THE",
            "Boeotia",
            "底比斯",
            [
                [22.80, 38.35], [23.15, 38.50], [23.55, 38.45], [23.55, 38.16],
                [23.10, 38.12], [22.82, 38.20], [22.80, 38.35],
            ],
        ),
    ],
    "1400": [
        (
            "GEN",
            "Republic of Genoa",
            "热那亚共和国",
            [
                [7.50, 44.45], [8.20, 44.58], [8.80, 44.50], [9.30, 44.40],
                [9.90, 44.20], [9.85, 43.95], [8.70, 43.85], [7.90, 43.95],
                [7.50, 44.15], [7.50, 44.45],
            ],
        ),
    ],
    "1994": [
        (
            "IMF",
            "International Monetary Fund",
            "国际货币基金组织",
            [
                [-77.10, 38.95], [-76.95, 38.95], [-76.95, 38.85],
                [-77.10, 38.85], [-77.10, 38.95],
            ],
        ),
    ],
}

# 补齐多边形需要从其上级政体扣除的 code（差集，避免重叠命中）
CARVE_FROM: dict[str, dict[str, set[str]]] = {
    "bc400": {"ATH": {"GRC"}, "SPA": {"GRC"}, "COR": {"GRC"}, "THE": {"GRC"}},
    "1400": {"GEN": {"HRE", "VEN", "PAP"}},
    "1994": {"IMF": {"USA"}},
}

# 活跃政体：原始 NAME -> (标准 code, 中文显示名)
ACTORS: dict[str, dict[str, tuple[str, str]]] = {
    "bc400": {
        "Achaemenid Empire": ("PER", "波斯帝国"),
        "Greek city-states": ("GRC", "希腊城邦"),
    },
    "1400": {
        "Venice": ("VEN", "威尼斯共和国"),
        "Ottoman Empire": ("OTT", "奥斯曼帝国"),
        "Holy Roman Empire": ("HRE", "神圣罗马帝国"),
        "Papal States": ("PAP", "教皇国"),
    },
    "1914": {
        "German Empire": ("DEU", "德意志帝国"),
        "United Kingdom of Great Britain and Ireland": ("GBR", "大英帝国"),
        "France": ("FRA", "法兰西第三共和国"),
        "Russian Empire": ("RUS", "俄罗斯帝国"),
        "Austro-Hungarian Empire": ("AUT", "奥匈帝国"),
    },
    "1994": {
        "Korea, Republic of": ("KOR", "韩国"),
        "United States": ("USA", "美国"),
        "Japan": ("JPN", "日本"),
        "China": ("CHN", "中国"),
    },
}

# 历史疆域合并：把被底图拆开的多边形并回统一政体。
# members 为原始 NAME 集合，全部 unary_union 到同一 code。
TERRITORY_MERGES: dict[str, dict[str, dict[str, Any]]] = {
    "1914": {
        "QNG": {
            "name": "Qing Empire",
            "display_name": "大清帝国",
            "is_actor": False,
            "members": {
                "Manchu Empire",
                "Qing Empire",
                "China",
                "Republic of China",
                "Xinjiang",
                "Sinkiang",
                "Tibet",
                "Taiwan",
                "Hong Kong",
                "Macau",
                "Macao",
            },
        },
    },
    "1994": {
        "CHN": {
            "name": "China",
            "display_name": "中国",
            "is_actor": True,
            "members": {
                "China",
                "Taiwan",
                "Republic of China",
                "Hong Kong",
                "Macau",
                "Macao",
            },
        },
    },
}

# 全部 20 个剧本核心政体（用于生成后断言）
CORE_ACTOR_CODES = {
    "ATH", "SPA", "PER", "COR", "THE",
    "VEN", "OTT", "GEN", "HRE", "PAP",
    "DEU", "GBR", "FRA", "RUS", "AUT",
    "KOR", "USA", "JPN", "CHN", "IMF",
}

# 英文 NAME -> 规范中文显示名（覆盖四份底图中的主要国家/地区与历史政权）
CN_NAMES: dict[str, str] = {
    # —— 现代国家（1994 底图全集）——
    "Afghanistan": "阿富汗",
    "Albania": "阿尔巴尼亚",
    "Algeria": "阿尔及利亚",
    "American Samoa": "美属萨摩亚",
    "Andorra": "安道尔",
    "Angola": "安哥拉",
    "Anguilla": "安圭拉",
    "Antigua and Barbuda": "安提瓜和巴布达",
    "Argentina": "阿根廷",
    "Armenia": "亚美尼亚",
    "Australia": "澳大利亚",
    "Austria": "奥地利",
    "Azerbaijan": "阿塞拜疆",
    "Bahamas": "巴哈马",
    "Bangladesh": "孟加拉国",
    "Barbados": "巴巴多斯",
    "Belgium": "比利时",
    "Belize": "伯利兹",
    "Benin": "贝宁",
    "Bhutan": "不丹",
    "Bolivia": "玻利维亚",
    "Bosnia and Herzegovina": "波斯尼亚和黑塞哥维那",
    "Botswana": "博茨瓦纳",
    "Brazil": "巴西",
    "Brunei": "文莱",
    "Bulgaria": "保加利亚",
    "Burkina Faso": "布基纳法索",
    "Burma": "缅甸",
    "Burundi": "布隆迪",
    "Byelarus": "白俄罗斯",
    "Cambodia": "柬埔寨",
    "Cameroon": "喀麦隆",
    "Canada": "加拿大",
    "Central African Republic": "中非共和国",
    "Chad": "乍得",
    "Chile": "智利",
    "China": "中国",
    "Colombia": "哥伦比亚",
    "Congo": "刚果",
    "Costa Rica": "哥斯达黎加",
    "Croatia": "克罗地亚",
    "Cuba": "古巴",
    "Cyprus": "塞浦路斯",
    "Czech Republic": "捷克",
    "Denmark": "丹麦",
    "Djibouti": "吉布提",
    "Dominica": "多米尼克",
    "Dominican Republic": "多米尼加",
    "Ecuador": "厄瓜多尔",
    "Egypt": "埃及",
    "El Salvador": "萨尔瓦多",
    "Equatorial Guinea": "赤道几内亚",
    "Eritrea": "厄立特里亚",
    "Estonia": "爱沙尼亚",
    "Ethiopia": "埃塞俄比亚",
    "Fiji": "斐济",
    "Finland": "芬兰",
    "France": "法国",
    "French Guiana": "法属圭亚那",
    "Gabon": "加蓬",
    "Gambia, The": "冈比亚",
    "Georgia": "格鲁吉亚",
    "Germany": "德国",
    "Ghana": "加纳",
    "Greece": "希腊",
    "Greenland": "格陵兰",
    "Grenada": "格林纳达",
    "Guadeloupe": "瓜德罗普",
    "Guatemala": "危地马拉",
    "Guinea": "几内亚",
    "Guinea-Bissau": "几内亚比绍",
    "Guyana": "圭亚那",
    "Haiti": "海地",
    "Honduras": "洪都拉斯",
    "Hong Kong": "香港",
    "Hungary": "匈牙利",
    "Iceland": "冰岛",
    "India": "印度",
    "Indonesia": "印度尼西亚",
    "Iran": "伊朗",
    "Iraq": "伊拉克",
    "Ireland": "爱尔兰",
    "Israel": "以色列",
    "Italy": "意大利",
    "Ivory Coast": "科特迪瓦",
    "Jamaica": "牙买加",
    "Japan": "日本",
    "Jordan": "约旦",
    "Kazakhstan": "哈萨克斯坦",
    "Kenya": "肯尼亚",
    "Korea, Democratic People's Republic of": "朝鲜",
    "Korea, Republic of": "韩国",
    "Kuwait": "科威特",
    "Kyrgyzstan": "吉尔吉斯斯坦",
    "Laos": "老挝",
    "Latvia": "拉脱维亚",
    "Lebanon": "黎巴嫩",
    "Lesotho": "莱索托",
    "Liberia": "利比里亚",
    "Libya": "利比亚",
    "Liechtenstein": "列支敦士登",
    "Lithuania": "立陶宛",
    "Luxembourg": "卢森堡",
    "Macedonia": "马其顿",
    "Madagascar": "马达加斯加",
    "Malawi": "马拉维",
    "Malaysia": "马来西亚",
    "Mali": "马里",
    "Malta": "马耳他",
    "Martinique": "马提尼克",
    "Mauritania": "毛里塔尼亚",
    "Mexico": "墨西哥",
    "Moldova": "摩尔多瓦",
    "Mongolia": "蒙古",
    "Montenegro": "黑山",
    "Montserrat": "蒙特塞拉特",
    "Morocco": "摩洛哥",
    "Mozambique": "莫桑比克",
    "Namibia": "纳米比亚",
    "Nepal": "尼泊尔",
    "Netherlands": "荷兰",
    "Netherlands Antilles": "荷属安的列斯",
    "New Zealand": "新西兰",
    "Nicaragua": "尼加拉瓜",
    "Niger": "尼日尔",
    "Nigeria": "尼日利亚",
    "Niue": "纽埃",
    "Norway": "挪威",
    "Oman": "阿曼",
    "Pakistan": "巴基斯坦",
    "Panama": "巴拿马",
    "Papua New Guinea": "巴布亚新几内亚",
    "Paraguay": "巴拉圭",
    "Peru": "秘鲁",
    "Philippines": "菲律宾",
    "Poland": "波兰",
    "Portugal": "葡萄牙",
    "Puerto Rico": "波多黎各",
    "Qatar": "卡塔尔",
    "Rapa Nui": "复活节岛",
    "Romania": "罗马尼亚",
    "Russia": "俄罗斯",
    "Rwanda": "卢旺达",
    "Saint Barthelemy": "圣巴泰勒米",
    "Saint Kitts and Nevis": "圣基茨和尼维斯",
    "Saint Lucia": "圣卢西亚",
    "Saint Martin": "圣马丁",
    "Saint Vincent and the Grenadines": "圣文森特和格林纳丁斯",
    "Samoa": "萨摩亚",
    "Saudi Arabia": "沙特阿拉伯",
    "Senegal": "塞内加尔",
    "Serbia": "塞尔维亚",
    "Sierra Leone": "塞拉利昂",
    "Slovakia": "斯洛伐克",
    "Slovenia": "斯洛文尼亚",
    "Somalia": "索马里",
    "South Africa": "南非",
    "Spain": "西班牙",
    "Sri Lanka": "斯里兰卡",
    "Sudan": "苏丹",
    "Suriname": "苏里南",
    "Swaziland": "斯威士兰",
    "Sweden": "瑞典",
    "Switzerland": "瑞士",
    "Syria": "叙利亚",
    "Taiwan": "中国台湾",
    "Tajikistan": "塔吉克斯坦",
    "Tanzania, United Republic of": "坦桑尼亚",
    "Thailand": "泰国",
    "Togo": "多哥",
    "Tonga": "汤加",
    "Trinidad": "特立尼达",
    "Tunisia": "突尼斯",
    "Turkey": "土耳其",
    "Turkish Cypriot-administered area": "北塞浦路斯",
    "Turkmenistan": "土库曼斯坦",
    "Turks and Caicos Islands": "特克斯和凯科斯群岛",
    "Uganda": "乌干达",
    "Ukraine": "乌克兰",
    "United Arab Emirates": "阿拉伯联合酋长国",
    "United Kingdom": "英国",
    "United States": "美国",
    "United States Virgin Islands": "美属维尔京群岛",
    "Uruguay": "乌拉圭",
    "Uzbekistan": "乌兹别克斯坦",
    "Venezuela": "委内瑞拉",
    "Vietnam": "越南",
    "Wallis and Futuna Islands": "瓦利斯和富图纳",
    "Western Sahara": "西撒哈拉",
    "Yemen": "也门",
    "Zaire": "扎伊尔",
    "Zambia": "赞比亚",
    "Zimbabwe": "津巴布韦",
    # —— 1914 底图特有（殖民地名 / 帝国名）——
    "Abyssinia": "阿比西尼亚",
    "Anglo-Egyptian Sudan": "英埃苏丹",
    "Arabia (Nejd)": "阿拉伯（内志）",
    "Austro-Hungarian Empire": "奥匈帝国",
    "Belgian Congo": "比属刚果",
    "British East Africa": "英属东非",
    "British Protectorate": "英国保护地",
    "British Raj": "英属印度",
    "British Somaliland": "英属索马里兰",
    "Ceylon": "锡兰",
    "Dominion of Newfoundland": "纽芬兰自治领",
    "Empire of Japan": "大日本帝国",
    "French Equatorial Africa": "法属赤道非洲",
    "French Indochina": "法属印度支那",
    "French West Africa": "法属西非",
    "German E. Africa (Tanganyika)": "德属东非",
    "German Empire": "德意志帝国",
    "German South-West Africa": "德属西南非洲",
    "Gold Coast": "黄金海岸",
    "Grand Duchy of Finland": "芬兰大公国",
    "Italian Somaliland": "意属索马里兰",
    "Kamerun": "德属喀麦隆",
    "Kingdom of Italy": "意大利王国",
    "Madagascar (France)": "马达加斯加（法属）",
    "Malaya": "马来亚",
    "Manchu Empire": "大清帝国",
    "Netherlands Indies": "荷属东印度",
    "Ottoman Empire": "奥斯曼帝国",
    "Persia": "波斯",
    "Portuguese Guinea": "葡属几内亚",
    "Rattanakosin Kingdom": "暹罗",
    "Rhodesia": "罗德西亚",
    "Rio De Oro": "里奥德奥罗",
    "Russian Empire": "俄罗斯帝国",
    "Sakhalin (RU)": "萨哈林（俄属）",
    "Spanish Guinea": "西属几内亚",
    "Spanish Morocco": "西属摩洛哥",
    "Spanish Sahara": "西属撒哈拉",
    "Tibet": "西藏",
    "Togoland": "多哥兰",
    "United Kingdom of Great Britain and Ireland": "大英帝国",
    "Xinjiang": "新疆",
    # —— 1400 底图 ——
    "Aceh": "亚齐",
    "Ainus": "阿伊努",
    "Alwa": "阿勒瓦",
    "Amazon hunter-gatherers": "亚马逊狩猎采集民",
    "Andean hunter-gatherers": "安第斯狩猎采集民",
    "Andean states and chiefdoms": "安第斯诸国与酋邦",
    "Aragón": "阿拉贡",
    "Athabaskan": "阿萨巴斯卡人",
    "Australian aboriginal hunter-gatherers": "澳洲原住民狩猎采集者",
    "Aymara kingdoms": "艾马拉诸王国",
    "Ayutthaya": "阿瑜陀耶",
    "Bantu peoples": "班图人",
    "Benin": "贝宁王国",
    "Beothuk": "贝奥图克人",
    "Beylik of Aydin": "艾登贝伊国",
    "Blue Horde": "蓝帐汗国",
    "Bosnia": "波斯尼亚",
    "Britany": "布列塔尼",
    "Bulgar Khanate": "伏尔加保加尔汗国",
    "Byzantine Empire": "拜占庭帝国",
    "Caloosahatchee culture": "卡卢萨哈奇文化",
    "Caribbean hunter-gatherers": "加勒比狩猎采集民",
    "Castile": "卡斯蒂利亚",
    "Chagatai Khanate": "察合台汗国",
    "Champa": "占城",
    "Chimú Empire": "奇穆帝国",
    "Chola Empire": "朱罗帝国",
    "Chūzan": "中山国",
    "Corsica": "科西嘉",
    "Desert hunter-gatherers": "沙漠狩猎采集民",
    "Dorset": "多塞特文化",
    "Eastern North American hunter-gatherers": "北美东部狩猎采集民",
    "English territory": "英格兰领地",
    "Granada": "格拉纳达",
    "Great Khanate": "明朝",
    "Great Zimbabwe": "大津巴布韦",
    "Guanahatabeyes": "瓜纳哈塔贝人",
    "Guanches": "关契人",
    "Hadramaut": "哈德拉毛",
    "Hafsid Caliphate": "哈夫斯王朝",
    "Hainan": "海南",
    "Hokuzan": "北山国",
    "Holy Roman Empire": "神圣罗马帝国",
    "Innu": "因努人",
    "Islamic city-states": "伊斯兰城邦",
    "Kalinago": "卡利纳戈人",
    "Kalmar Union": "卡尔马联盟",
    "Kanem-Bornu": "卡涅姆-博尔努",
    "Kashmir and Ladakh": "克什米尔与拉达克",
    "Kediri": "谏义里",
    "Khmer Empire": "高棉帝国",
    "Khoisan": "科伊桑人",
    "Kingdom of Hungary": "匈牙利王国",
    "Makkura": "马库拉",
    "Mali": "马里帝国",
    "Mamluke Sultanate": "马穆鲁克苏丹国",
    "Maori": "毛利人",
    "Maya city-states": "玛雅城邦",
    "Merina Kingdom": "梅里纳王国",
    "Mixtec Empire": "米斯特克帝国",
    "Muscat": "马斯喀特",
    "Nanzan": "南山国",
    "Navarre": "纳瓦拉",
    "North American Pacific foraging, hunting and fishing peoples": "北美太平洋沿岸渔猎民",
    "Novgorod": "诺夫哥罗德",
    "Orissa": "奥里萨",
    "Pagan": "蒲甘",
    "Pampas cultures": "潘帕斯文化",
    "Pandya state": "潘地亚",
    "Papal States": "教皇国",
    "Patagonian shellfish and marine mammal hunters": "巴塔哥尼亚渔猎民",
    "Plain bison hunters": "平原野牛猎手",
    "Plateau fichers and hunter gatherers": "高原渔猎民",
    "Poland-Lithuania": "波兰-立陶宛",
    "Polynesians": "波利尼西亚人",
    "Principality of Wallachia": "瓦拉几亚公国",
    "Sardinia": "撒丁岛",
    "Savanna hunter-gatherers": "稀树草原狩猎采集民",
    "Scotland": "苏格兰",
    "Seljuk Caliphate": "塞尔柱帝国",
    "Shoa": "绍阿",
    "Shogun Japan (Kamakura)": "日本幕府（镰仓）",
    "Shuar": "舒阿尔人",
    "Siberians": "西伯利亚诸族",
    "Sicily": "西西里",
    "Sinhalese kingdom": "僧伽罗王国",
    "Srivijaya Empire": "三佛齐帝国",
    "Subarctic forest hunter-gatherers": "亚寒带森林狩猎采集民",
    "Sukhothai": "素可泰",
    "Sultanate of Delhi": "德里苏丹国",
    "Sámi": "萨米人",
    "Taino": "泰诺人",
    "Tasmanian hunter-gatherers": "塔斯马尼亚狩猎采集者",
    "Teutonic Knights": "条顿骑士团",
    "Thule": "图勒文化",
    "Timurid Empire": "帖木儿帝国",
    "Trebizond": "特拉比松",
    "Tuʻi Tonga Empire": "图伊汤加帝国",
    "Venice": "威尼斯共和国",
    "West African cereal farmers": "西非谷物农民",
    "White Horde": "白帐汗国",
    "Zapotec Empire": "萨波特克帝国",
    "minor Hindu and Buddhist kingdoms": "印度教与佛教小国",
    "Đại Việt": "大越",
    # —— 公元前 400 年底图 ——
    "Achaemenid Empire": "波斯帝国",
    "Adena Culture": "阿登纳文化",
    "Ainu": "阿伊努",
    "Arctic marine mammal hunters": "北极海洋哺乳动物猎手",
    "Austro-Asiatic rice cultures": "南亚语系稻作文化",
    "Austronesians": "南岛民族",
    "Bell-shaped burials culture": "钟形墓文化",
    "Blemmyes": "布莱米耶人",
    "Boii": "波伊人",
    "Brushed Pottery culture": "刷纹陶文化",
    "Carthaginian Empire": "迦太基帝国",
    "Celts": "凯尔特人",
    "Chavin": "查文文化",
    "Chorrera": "乔雷拉文化",
    "Curonians": "库尔什人",
    "Donghu tribes": "东胡部落",
    "Eastern Masurian culture": "东马祖里文化",
    "Ethiopian highland farmers": "埃塞俄比亚高原农民",
    "Etrurians": "伊特鲁里亚人",
    "Finno-Ugric taiga hunter-gatherers": "芬兰-乌戈尔针叶林狩猎采集民",
    "Germanic tribes": "日耳曼部落",
    "Glades Culture": "格莱兹文化",
    "Gojoseon": "古朝鲜",
    "Greek city-states": "希腊城邦",
    "Greek colonies": "希腊殖民地",
    "Hallstatt culture": "哈尔施塔特文化",
    "Hindu kingdoms": "印度教诸国",
    "Kush": "库施",
    "Late Jomon culture": "绳文时代晚期文化",
    "Magadha": "摩揭陀",
    "Maize farmers": "玉米农民",
    "Manioc farmers": "木薯农民",
    "Milograd culture": "米洛格拉德文化",
    "Olmec": "奥尔梅克",
    "Paleo-Inuit": "古因纽特人",
    "Paleo-Siberian hunter-gatherers": "古西伯利亚狩猎采集民",
    "Papuan neolithic farmers": "巴布亚新石器农民",
    "Paracas": "帕拉卡斯文化",
    "Plain-Pottery culture": "素面陶文化",
    "Pomeranian culture": "波美拉尼亚文化",
    "Proto-Altaic pastoralists": "原始阿尔泰牧人",
    "Proto-Thai cultures": "原始泰族文化",
    "Proto-Tibetan cultures": "原始藏族文化",
    "Roman Republic": "罗马共和国",
    "Saami": "萨米人",
    "Sabini": "萨宾人",
    "Saharan pastoral nomads": "撒哈拉游牧民族",
    "Sambian-Nothangian culture": "桑比亚-诺坦吉亚文化",
    "Samnites": "萨莫奈人",
    "Scythians": "斯基泰人",
    "Shellfish gatherers": "贝类采集者",
    "Simhala": "僧伽罗",
    "Wankarani": "万卡拉尼文化",
    "Western Masurian culture": "西马祖里文化",
    "Xiongnu": "匈奴",
    "Yayoi": "弥生文化",
    "Zapotec": "萨波特克",
    "Zhangzhung Kingdom": "象雄王国",
    "Zhou states": "周朝列国",
}

SIMPLIFY_TOLERANCES = (0.0, 0.005, 0.01, 0.018, 0.03, 0.05, 0.08, 0.12)


def download(tag: str, force: bool = False) -> Path:
    """下载原始 GeoJSON 到 data/raw/，已存在则复用。"""
    dest = RAW_DIR / f"world_{tag}.geojson"
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        print(f"[skip] {dest.name} ({dest.stat().st_size} B)")
        return dest
    url = BASE_URL.format(tag=tag)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "chronicle-ml-sim/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    dest.write_bytes(payload)
    print(f"[get ] {url} -> {dest.name} ({len(payload)} B)")
    return dest


def _round_coords(node: Any) -> Any:
    if isinstance(node, (int, float)):
        return round(float(node), COORD_PRECISION)
    if isinstance(node, (list, tuple)):
        return [_round_coords(v) for v in node]
    return node


def _largest_centroid(geom: BaseGeometry) -> tuple[float, float]:
    """取最大面要素的质心，返回 [lat, lng]；退化时用 representative_point。"""
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    parts = [p for p in parts if not p.is_empty and p.area > 0] or parts
    biggest = max(parts, key=lambda p: p.area)
    point = biggest.centroid if biggest.area > 0 else biggest.representative_point()
    return round(point.y, 4), round(point.x, 4)


def _unique_code(name: str, idx: int, owner: dict[str, str]) -> str:
    """由英文名派生稳定且唯一的 code（异名撞码时逐步加长前缀）。"""
    letters = "".join(ch for ch in name.upper() if "A" <= ch <= "Z")
    if not letters:
        base, seq = f"BG_{idx}", 2
        while base in owner:
            base, seq = f"BG_{idx}_{seq}", seq + 1
        return base
    for size in (6, 8, 10, 12, 16, len(letters)):
        candidate = letters[:size]
        if owner.get(candidate, name) == name:
            return candidate
    candidate, seq = f"{letters}_{idx}", 2
    while candidate in owner:
        candidate, seq = f"{letters}_{idx}_{seq}", seq + 1
    return candidate


def build_era(tag: str, raw_path: Path) -> dict[str, Any]:
    src = json.loads(raw_path.read_text(encoding="utf-8"))
    actor_map = ACTORS.get(tag, {})
    manual = MANUAL_POLYGONS.get(tag, [])
    carve = CARVE_FROM.get(tag, {})
    merge_specs = TERRITORY_MERGES.get(tag, {})
    member_to_code = {
        member: code for code, spec in merge_specs.items() for member in spec["members"]
    }

    # code -> 聚合几何（同名/同组多要素合并，避免 map_states 重复键）
    merged: dict[str, dict[str, Any]] = {}
    # 预留剧本政体 code，避免自动生成的 code 抢占
    code_owner: dict[str, str] = {code: "" for code, _ in actor_map.values()}
    code_owner.update({code: "" for code in merge_specs})
    name_targets: dict[str, tuple[str, str, str, bool]] = {}

    for idx, feat in enumerate(src.get("features", [])):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        try:
            geom = shape(geom_raw)
        except Exception:
            continue
        if geom.is_empty:
            continue
        raw_name = (feat.get("properties") or {}).get("NAME")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None

        target = name_targets.get(name) if name else None
        if target is None:
            if name is not None and name in member_to_code:
                code = member_to_code[name]
                spec = merge_specs[code]
                target = (code, spec["name"], spec["display_name"], spec["is_actor"])
            elif name is None and tag == "1994" and (
                (119.3 <= geom.centroid.x <= 122.3 and 21.7 <= geom.centroid.y <= 25.5)
                or (113.4 <= geom.centroid.x <= 114.6 and 22.0 <= geom.centroid.y <= 22.6)
            ):
                spec = merge_specs["CHN"]
                target = ("CHN", spec["name"], spec["display_name"], spec["is_actor"])
            elif name is not None and name in actor_map:
                code, display = actor_map[name]
                target = (code, name, display, True)
            else:
                key = name or f"BG_{idx}"
                code = _unique_code(key, idx, code_owner)
                display = CN_NAMES.get(key)
                if display is None:
                    # 底图中未命名的碎片（南极洲、零散岛屿等）给中性中文标签
                    display = "南极洲" if geom.centroid.y < -60 else "其他地区"
                target = (code, key, display, False)
            if name is not None:
                name_targets[name] = target
            code_owner.setdefault(target[0], target[1])

        code, cname, display, is_actor = target
        slot = merged.get(code)
        if slot is None:
            merged[code] = {
                "code": code,
                "name": cname,
                "display_name": display,
                "is_actor": is_actor,
                "geom": geom,
            }
        else:
            slot["geom"] = unary_union([slot["geom"], geom])
            slot["is_actor"] = slot["is_actor"] or is_actor

    # 补齐剧本政体多边形
    for code, name, display, ring in manual:
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if code in merged:
            merged[code]["geom"] = unary_union([merged[code]["geom"], poly])
            merged[code]["is_actor"] = True
        else:
            merged[code] = {
                "code": code,
                "name": name,
                "display_name": display,
                "is_actor": True,
                "geom": poly,
            }
        # 从上级政体中扣除，保证点击命中唯一
        for parent in carve.get(code, ()):  # 差集
            if parent in merged and parent != code:
                parent_geom = merged[parent]["geom"].difference(poly)
                if not parent_geom.is_empty:
                    merged[parent]["geom"] = parent_geom

    features_geom = [v for v in merged.values() if not v["geom"].is_empty]
    # 背景在前、政体在后（后者绘制在上层）
    features_geom.sort(key=lambda v: (v["is_actor"], v["code"]))

    for tol in SIMPLIFY_TOLERANCES:
        out_features = []
        for item in features_geom:
            geom = item["geom"]
            # 小多边形（补齐全）不参与粗简化
            local_tol = 0.0 if geom.area < 1.0 else tol
            if local_tol:
                geom = geom.simplify(local_tol, preserve_topology=True)
            if geom.is_empty:
                continue
            if geom.geom_type == "GeometryCollection":
                polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
                if not polys:
                    continue
                geom = unary_union(polys)
            geom = shape(_round_coords(mapping(geom)))
            lat, lng = _largest_centroid(geom)
            out_features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "code": item["code"],
                        "name": item["name"],
                        "display_name": item["display_name"],
                        "is_actor": item["is_actor"],
                        "centroid": [lat, lng],
                    },
                    "geometry": _round_coords(mapping(geom)),
                }
            )
        payload = json.dumps(
            {"type": "FeatureCollection", "features": out_features},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(payload) < SIZE_LIMIT or tol == SIMPLIFY_TOLERANCES[-1]:
            break

    print(f"[size] {tag}: {len(out_features)} features, {len(payload) / 1024:.1f} KB, tol={tol}")
    return json.loads(payload), len(payload)


def _validate_era(tag: str, collection: dict[str, Any], size: int) -> None:
    """生成后断言：体积、code 唯一、20 政体齐全、中国疆域合并结果正确。"""
    assert size < SIZE_LIMIT, f"world_{tag}.geojson 超出 {SIZE_LIMIT // 1024}KB"
    features = collection["features"]
    by_code: dict[str, dict[str, Any]] = {}
    for feat in features:
        props = feat["properties"]
        assert props["code"] not in by_code, f"{tag} 出现重复 code：{props['code']}"
        by_code[props["code"]] = feat
        assert props["name"] and props["display_name"], f"{tag} 缺少 name/display_name"
        lat, lng = props["centroid"]
        assert -90 <= lat <= 90 and -180 <= lng <= 180, f"{tag} {props['code']} centroid 非法"

    expected = {code for code, _ in ACTORS.get(tag, {}).values()}
    actors = {code for code, feat in by_code.items() if feat["properties"]["is_actor"]}
    assert expected <= actors, f"{tag} 缺少剧本政体：{expected - actors}"

    if tag == "1914":
        qing = by_code.get("QNG")
        assert qing is not None, "1914 缺少统一的大清帝国要素（QNG）"
        assert qing["properties"]["display_name"] == "大清帝国"
        assert qing["properties"]["is_actor"] is False
        leftover = {feat["properties"]["name"] for feat in features} & {
            "Xinjiang", "Sinkiang", "Tibet", "Manchu Empire", "Republic of China", "China",
        }
        assert not leftover, f"1914 仍存在拆分多边形：{leftover}"
        geom = shape(qing["geometry"])
        for lon, lat in ((87.6, 43.8), (90.0, 30.5), (112.0, 32.0)):
            assert geom.contains(Point(lon, lat)), f"QNG 疆域缺少 ({lon}, {lat})"

    if tag == "1994":
        china = by_code["CHN"]
        assert china["properties"]["display_name"] == "中国"
        assert china["properties"]["is_actor"] is True
        names = {feat["properties"]["name"] for feat in features}
        assert "Taiwan" not in names and "TWN" not in by_code, "1994 仍存在独立的台湾要素"
        assert "Hong Kong" not in names and "HONGKO" not in by_code, "1994 仍存在独立的香港要素"
        china_geom = shape(china["geometry"])
        assert china_geom.contains(Point(121.0, 23.7)), "CHN 未包含台湾几何"
        assert china_geom.distance(Point(114.17, 22.32)) < 0.15, "CHN 未包含香港几何"
        tw_box = box(119.3, 21.7, 122.2, 25.4)
        tw_strays = [
            feat["properties"]["code"]
            for feat in features
            if feat["properties"]["code"] != "CHN" and shape(feat["geometry"]).intersects(tw_box)
        ]
        assert not tw_strays, f"1994 台湾范围内仍有未并入 CHN 的碎片：{tw_strays}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="强制重新下载原始数据")
    args = parser.parse_args()

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    seen_actors: set[str] = set()
    for tag in ("bc400", "1400", "1914", "1994"):
        raw_path = download(tag, force=args.force)
        collection, size = build_era(tag, raw_path)
        _validate_era(tag, collection, size)
        seen_actors |= {
            feat["properties"]["code"]
            for feat in collection["features"]
            if feat["properties"]["is_actor"]
        }
        dest = MAP_DIR / f"world_{tag}.geojson"
        dest.write_text(
            json.dumps(collection, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        manifest.append(
            {
                "file": dest.name,
                "source": BASE_URL.format(tag=tag),
                "features": len(collection["features"]),
                "bytes": size,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
    missing = CORE_ACTOR_CODES - seen_actors
    assert not missing, f"四份底图合计缺少核心政体：{missing}"
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
