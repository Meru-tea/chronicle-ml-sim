"""首都坐标表回归：真实首都 → 本政体省份吸附、中文名、星标 UV。

覆盖四套 ``backend/era_configs/capital_seats_era{1..4}.json``：

* 每条首都都落在本政体拥有的省份上（``owner_id == code``）；
* 主要政体的首都名与坐标和参考资料一致（era4 日本=东京、美国=华盛顿等）；
* era3 / era4 的每个有领土政体都有首都，不再回落到发展度最高省；
* ``assign_capital_provinces`` 优先使用坐标表，并把 ``capital_uv`` 写给地图星标。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import polities as polity_registry

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "backend" / "era_configs"
MAPS_DIR = ROOT / "data" / "maps"
ERA_KEYS = ("era1", "era2", "era3", "era4")

#: 关键政体首都名（中文）——era4 以 1997 年剧本为准，近年代首都另行修正。
EXPECTED_NAMES = {
    "era1": {
        "ATH": "雅典",
        "ROMANR": "罗马",
        "MAGADH": "华氏城",
        "ZHOUST": "洛邑",
        "CAR": "迦太基",
        "PER": "波斯波利斯",
        "MAC": "佩拉",
        "SPA": "斯巴达",
        "THE": "底比斯",
        "GRC": "德尔斐",
    },
    "era2": {
        "GREATK": "大都",
        "FRANCE": "巴黎",
        "ENGLIS": "伦敦",
        "KALMAR": "哥本哈根",
        "TIMURI": "撒马尔罕",
        "SULTAN": "德里",
        "NOVGOR": "诺夫哥罗德",
        "SHOGUN": "镰仓",
        "IVIT": "河内",
        "BULGAR": "特尔诺沃",
        "VOLGAB": "保加尔",
        "SERBIA": "斯科普里",
        "WHITEH": "昔格纳克",
    },
    "era3": {
        "RUS": "圣彼得堡",
        "USA": "华盛顿",
        "QNG": "北京",
        "JPN": "东京",
        "ITA": "罗马",
        "BELGIU": "布鲁塞尔",
        "DENMAR": "哥本哈根",
        "ARGENT": "布宜诺斯艾利斯",
        "PERU": "利马",
        "COLOMB": "波哥大",
        "CHILE": "圣地亚哥",
        "VENEZU": "加拉加斯",
        "BOLIVI": "苏克雷",
        "RATTAN": "曼谷",
        "PARAGU": "亚松森",
        "ECUADO": "基多",
        "URUGUA": "蒙得维的亚",
        "NEPAL": "加德满都",
        "NEWZEA": "惠灵顿",
        "AFGHAN": "喀布尔",
        "ABYSSI": "亚的斯亚贝巴",
        "CANADA": "渥太华",
        "AUSTRA": "墨尔本",
        "GRANDD": "赫尔辛基",
        "SAKHAL": "亚历山德罗夫斯克",
        "SOUTHA": "开普敦",
    },
    "era4": {
        "JPN": "东京",
        "USA": "华盛顿",
        "RUS": "莫斯科",
        "CHN": "北京",
        "KOR": "首尔",
        "PRK": "平壤",
        "UNITEDKI": "伦敦",
        "FRANCE": "巴黎",
        "INDIA": "新德里",
        "GERMAN": "柏林",
        "ITALY": "罗马",
        "BRAZIL": "巴西利亚",
        "CANADA": "渥太华",
        "AUSTRA": "堪培拉",
        "MEXICO": "墨西哥城",
        "TURKEY": "安卡拉",
        "EGYPT": "开罗",
        "NIGERI": "阿布贾",
        "ZAIRE": "金沙萨",
        "INDONE": "雅加达",
        "BURMA": "仰光",
        "KAZAKH": "阿斯塔纳",
        "VIETNA": "河内",
        "THAILA": "曼谷",
        "IRAN": "德黑兰",
        "PAKIST": "伊斯兰堡",
        "UKRAIN": "基辅",
        "SAUDIA": "利雅得",
        "SOUTHA": "比勒陀利亚",
    },
}

#: 关键首都坐标（lon, lat）；容差 0.1° ≈ 11 km。
EXPECTED_COORDS = {
    "era4": {
        "JPN": (139.75, 35.68),
        "USA": (-77.05, 38.89),
        "RUS": (37.60, 55.75),
        "CHN": (116.38, 39.92),
        "KOR": (126.98, 37.55),
        "UNITEDKI": (-0.08, 51.50),
        "FRANCE": (2.33, 48.87),
        "INDIA": (77.20, 28.60),
    },
    "era3": {
        "RUS": (30.3351, 59.9343),
        "USA": (-77.0369, 38.9072),
        "JPN": (139.6917, 35.6895),
        "QNG": (116.4074, 39.9042),
        "ITA": (12.4964, 41.9028),
        "AUSTRA": (144.9631, -37.8136),
    },
    "era2": {
        "GREATK": (116.4074, 39.9042),
        "FRANCE": (2.3522, 48.8566),
        "KALMAR": (12.5683, 55.6761),
        "TIMURI": (66.9597, 39.6270),
        "WHITEH": (66.60, 44.80),
    },
    "era1": {
        "ATH": (23.7275, 37.9838),
        "ROMANR": (12.4964, 41.9028),
        "MAGADH": (85.137, 25.594),
        "ZHOUST": (112.62, 34.72),
    },
}


def _load_seats(era: str) -> dict[str, dict]:
    return json.loads(
        (CONFIG_DIR / f"capital_seats_{era}.json").read_text(encoding="utf-8")
    )


def _load_province_index(era: str) -> dict[str, dict]:
    return json.loads(
        (MAPS_DIR / era / "provinces.index.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("era", ERA_KEYS)
def test_capital_seats_are_owned_and_chinese(era: str) -> None:
    seats = _load_seats(era)
    index = _load_province_index(era)
    assert seats, f"{era} 首都表为空"
    for code, item in seats.items():
        name = str(item.get("name") or "")
        assert name, f"{era} {code} 缺少首都中文名"
        assert not re.search(r"[A-Za-z]", name), f"{era} {code} 首都名含英文：{name}"
        pid = str(item.get("province_id") or "")
        province = index.get(pid)
        assert province is not None, f"{era} {code} 首都省 {pid} 不存在"
        assert str(province.get("owner_id") or "").upper() == code.upper(), (
            f"{era} {code} 首都省 {pid} 属于 {province.get('owner_id')}"
        )
        assert float(item.get("distance") or 0.0) <= 2.2


@pytest.mark.parametrize("era", ("era3", "era4"))
def test_every_territorial_polity_has_a_capital(era: str) -> None:
    owners = {
        str(province.get("owner_id") or "").upper()
        for province in _load_province_index(era).values()
        if province.get("owner_id")
    }
    seats = _load_seats(era)
    assert owners <= set(seats), f"{era} 缺少首都的政体：{sorted(owners - set(seats))}"


@pytest.mark.parametrize("era", ERA_KEYS)
def test_key_capital_names(era: str) -> None:
    seats = _load_seats(era)
    for code, expected in EXPECTED_NAMES[era].items():
        assert code in seats, f"{era} 缺少 {code}"
        assert seats[code]["name"] == expected, f"{era} {code} 首都名应为 {expected}"


@pytest.mark.parametrize("era", ERA_KEYS)
def test_key_capital_coordinates(era: str) -> None:
    seats = _load_seats(era)
    for code, (lon, lat) in EXPECTED_COORDS.get(era, {}).items():
        item = seats[code]
        assert abs(float(item["lon"]) - lon) <= 0.1, f"{era} {code} 经度偏移"
        assert abs(float(item["lat"]) - lat) <= 0.1, f"{era} {code} 纬度偏移"


def test_era2_display_name_overrides() -> None:
    expansion = json.loads(
        (CONFIG_DIR / "era2_expansion.json").read_text(encoding="utf-8")
    )
    overrides = expansion.get("province_owner_names") or {}
    assert overrides.get("BULGAR") == "第二保加利亚帝国"
    assert overrides.get("VOLGAB") == "伏尔加保加尔汗国"
    assert overrides.get("SERBIA") == "塞尔维亚帝国"


def test_assign_capital_uses_seat_coordinates() -> None:
    state = SimpleNamespace(
        era_id="era4_modern",
        polities={"JPN": {"kind": "state", "tier": "great"}},
        provinces={
            "PV_ERA4_0417": {
                "owner_id": "JPN",
                "display_name": "栃木县",
                "label_anchor": [139.44951, 36.15954],
                "development": 1.0,
                "production": 1.0,
                "manpower": 1.0,
            }
        },
    )
    polity_registry.assign_capital_provinces(state)
    polity = state.polities["JPN"]
    assert polity["capital_province"] == "PV_ERA4_0417"
    assert polity["capital_name"] == "东京"
    assert polity["capital_anchor"] == [139.75, 35.68]
    assert state.provinces["PV_ERA4_0417"]["is_capital"] is True
    uv = polity["capital_uv"]
    assert abs(uv[0] - (139.75 + 180.0) / 360.0) < 1e-6
    assert abs(uv[1] - (82.0 - 35.68) / 142.0) < 1e-6


def test_assign_capital_falls_back_when_point_is_in_foreign_province() -> None:
    """底图边界简化时（底比斯坐标落进雅典省），星标用本省锚点而非邻国点位。"""

    state = SimpleNamespace(
        era_id="era1_ancient",
        polities={"THE": {"kind": "state", "tier": "major"}},
        provinces={
            "PV_ERA1_0847": {
                "owner_id": "THE",
                "display_name": "底比斯",
                "label_anchor": [23.2425, 38.1075],
                "development": 1.0,
                "production": 1.0,
                "manpower": 1.0,
            }
        },
    )
    polity_registry.assign_capital_provinces(state)
    polity = state.polities["THE"]
    assert polity["capital_province"] == "PV_ERA1_0847"
    assert polity["capital_name"] == "底比斯"
    assert polity["capital_anchor"] == [23.2425, 38.1075]
