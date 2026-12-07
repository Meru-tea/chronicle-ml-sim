"""省份聚合、国家容器、关系矩阵、背景国压力与配色（M1 纯域模块）单元测试。

覆盖：
- `backend/province.py`：核心省 1.15× 人力加成、沦陷未控省 0.45× 惩罚、自治度上限 0.90、
  财政收入精确公式、科技指数饱和、归属过滤与空集合边界；
- `backend/palette.py`：`#rrggbb` 格式、跨调用确定性、同剧本多国色差；
- `backend/countries.py`：`era1.json` 多国构造、N×N 关系矩阵对称性、
  `get_relation` / `adjust_relation` 限幅、`compute_systemic_pressure` 时代权重递增。
"""

from __future__ import annotations

import colorsys
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# 允许从任意工作目录运行（pytest rootdir 不保证等于仓库根）
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.countries import (
    ERA_BACKGROUND_CONFIG,
    METRIC_KEYS,
    STANCE_SEVERITY,
    adjust_relation,
    build_initial_countries,
    build_relations_matrix,
    compute_systemic_pressure,
    get_relation,
)
from backend.palette import GOLDEN_ANGLE_DEG, country_color, country_palette
from backend.province import aggregate_country_provinces, province_autonomy

REPO_ROOT = _REPO_ROOT
ERA1_CONFIG = json.loads((REPO_ROOT / "backend" / "era_configs" / "era1.json").read_text(encoding="utf-8"))
HEX_RE = re.compile(r"^#[0-9a-f]{6}$")


def make_province(
    province_id: str,
    owner_id: str,
    *,
    controller_id: str | None = None,
    core_ids: list[str] | None = None,
    manpower: float = 10.0,
    production: float = 5.0,
    development: float = 20.0,
    unrest: float = 0.0,
) -> dict[str, object]:
    return {
        "id": province_id,
        "owner_id": owner_id,
        "controller_id": controller_id,
        "core_ids": core_ids or [],
        "manpower": manpower,
        "production": production,
        "development": development,
        "unrest": unrest,
    }


# ---------------------------------------------------------------------------
# backend/province.py
# ---------------------------------------------------------------------------


def test_core_province_manpower_bonus_is_1_15x():
    core = aggregate_country_provinces(
        "A", [make_province("p1", "A", core_ids=["A"], manpower=20.0, production=0.0, development=0.0)]
    )
    non_core = aggregate_country_provinces(
        "A", [make_province("p2", "A", core_ids=[], manpower=20.0, production=0.0, development=0.0)]
    )
    assert core["manpower_pool"] == pytest.approx(23.0)
    assert non_core["manpower_pool"] == pytest.approx(20.0)
    assert core["manpower_pool"] == pytest.approx(non_core["manpower_pool"] * 1.15)


def test_occupied_non_core_province_manpower_penalty_is_0_45x():
    occupied = aggregate_country_provinces(
        "A",
        [make_province("p1", "A", controller_id="B", core_ids=["A"], manpower=20.0, production=0.0, development=0.0)],
    )
    assert occupied["manpower_pool"] == pytest.approx(20.0 * 1.15 * 0.45)
    # controller_id 缺省（None）视为本国控制，不触发沦陷惩罚
    default_controller = aggregate_country_provinces(
        "A", [make_province("p2", "A", controller_id=None, core_ids=["A"], manpower=20.0)]
    )
    assert default_controller["manpower_pool"] == pytest.approx(23.0)


def test_manpower_mixed_provinces_sum():
    provinces = [
        make_province("core", "A", core_ids=["A"], manpower=20.0, production=0.0, development=0.0),
        make_province("plain", "A", core_ids=[], manpower=20.0, production=0.0, development=0.0),
        make_province("occupied", "A", controller_id="B", core_ids=["A"], manpower=20.0, production=0.0, development=0.0),
        make_province("foreign", "B", core_ids=["B"], manpower=100.0, production=0.0, development=0.0),
    ]
    result = aggregate_country_provinces("A", provinces)
    assert result["manpower_pool"] == pytest.approx(23.0 + 20.0 + 20.0 * 1.15 * 0.45)
    assert result["province_count"] == 3


def test_autonomy_cap_and_components():
    assert province_autonomy(is_core=True, is_occupied=False) == pytest.approx(0.35)
    assert province_autonomy(is_core=False, is_occupied=False) == pytest.approx(0.65)
    assert province_autonomy(is_core=True, is_occupied=True) == pytest.approx(0.60)
    # 非核心 + 被占领 = 0.35 + 0.30 + 0.25 = 0.90（正好落在上限）
    assert province_autonomy(is_core=False, is_occupied=True) == pytest.approx(0.90)
    assert province_autonomy(is_core=False, is_occupied=True) <= 0.90


def test_revenue_formula_exact_core_controlled():
    province = make_province("p1", "A", core_ids=["A"], production=10.0, development=100.0, manpower=0.0)
    result = aggregate_country_provinces("A", [province], tax_rate=0.5)
    effective = 10.0 * (1.0 - 0.35)
    assert result["revenue"] == pytest.approx(effective * 0.5 * (1.0 + 0.02 * 100.0 / 100.0))
    assert result["revenue"] == pytest.approx(3.315)
    assert result["development_total"] == pytest.approx(100.0)


def test_revenue_formula_exact_non_core_occupied_autonomy_cap():
    province = make_province(
        "p1", "A", controller_id="B", core_ids=[], production=10.0, development=50.0, manpower=0.0
    )
    result = aggregate_country_provinces("A", [province], tax_rate=0.5)
    # 自治度封顶 0.90 → 有效产出仅剩 10%
    assert result["revenue"] == pytest.approx(1.0 * 0.5 * (1.0 + 0.02 * 50.0 / 100.0))
    assert result["revenue"] == pytest.approx(0.505)


def test_revenue_scales_with_tax_rate():
    province = make_province("p1", "A", core_ids=["A"], production=10.0, development=0.0, manpower=0.0)
    low = aggregate_country_provinces("A", [province], tax_rate=0.2)
    high = aggregate_country_provinces("A", [province], tax_rate=0.8)
    assert high["revenue"] == pytest.approx(low["revenue"] * 4.0)
    # 负税率按 0 截断
    negative = aggregate_country_provinces("A", [province], tax_rate=-0.5)
    assert negative["revenue"] == pytest.approx(0.0)


def test_technology_monotonic_and_saturating():
    techs = []
    for development in (0.0, 5.0, 20.0, 60.0, 120.0, 500.0):
        province = make_province(
            "p", "A", core_ids=["A"], production=5.0, development=development, manpower=0.0
        )
        result = aggregate_country_provinces("A", [province])
        techs.append(result["technology"])
        assert 20.0 <= result["technology"] < 100.0
    assert all(b > a for a, b in zip(techs, techs[1:]))
    # Dev=0 且 Production=0 时严格回到下限
    empty_dev = aggregate_country_provinces(
        "A", [make_province("p", "A", core_ids=["A"], production=0.0, development=0.0)]
    )
    assert empty_dev["technology"] == pytest.approx(20.0)
    # 自定义上下限
    custom = aggregate_country_provinces(
        "A",
        [make_province("p", "A", core_ids=["A"], production=20.0, development=30.0)],
        tech_floor=30.0,
        tech_cap=80.0,
    )
    assert 30.0 <= custom["technology"] < 80.0


def test_technology_formula_matches_design():
    province = make_province("p", "A", core_ids=["A"], production=8.0, development=40.0, manpower=0.0)
    result = aggregate_country_provinces("A", [province], tech_floor=20.0, tech_cap=100.0, prod_ref=10.0)
    exponent = -0.02 * (0.6 * 40.0 + 0.4 * (8.0 / 10.0))
    expected = 20.0 + 80.0 * (1.0 - pow(2.718281828459045, exponent))
    assert result["technology"] == pytest.approx(expected, rel=1e-9)


def test_unrest_mean_and_clamping():
    provinces = [
        make_province("p1", "A", core_ids=["A"], unrest=10.0),
        make_province("p2", "A", core_ids=["A"], unrest=90.0),
        make_province("p3", "A", core_ids=["A"], unrest=150.0),
    ]
    result = aggregate_country_provinces("A", provinces)
    assert result["unrest_mean"] == pytest.approx((10.0 + 90.0 + 100.0) / 3.0)
    assert result["province_count"] == 3


def test_no_owned_provinces_returns_zero_placeholder():
    empty = aggregate_country_provinces("A", [])
    assert empty == {
        "country_id": "A",
        "manpower_pool": 0.0,
        "revenue": 0.0,
        "development_total": 0.0,
        "technology": 20.0,
        "unrest_mean": 0.0,
        "province_count": 0,
    }
    assert aggregate_country_provinces("A", {}, tech_floor=35.0)["technology"] == pytest.approx(35.0)
    # 有省份但无一归属 A
    assert aggregate_country_provinces("A", [make_province("p", "B")])["province_count"] == 0


def test_multi_country_mixed_provinces_filtering():
    provinces = [
        make_province("a1", "A", core_ids=["A"], production=4.0, development=10.0),
        make_province("a2", "A", core_ids=["A"], production=6.0, development=30.0),
        make_province("b1", "B", core_ids=["B"], production=8.0, development=40.0),
        make_province("b2", "B", core_ids=["B"], production=2.0, development=20.0),
    ]
    a = aggregate_country_provinces("A", provinces)
    b = aggregate_country_provinces("B", provinces)
    assert a["province_count"] == 2 and b["province_count"] == 2
    assert a["development_total"] == pytest.approx(40.0)
    assert b["development_total"] == pytest.approx(60.0)
    # 归属过滤独立于顺序：整个数据集与仅本国子集等价
    assert a["revenue"] == pytest.approx(aggregate_country_provinces("A", provinces[0:2])["revenue"])


def test_provinces_input_shapes_equivalent():
    provinces = {
        "p1": make_province("p1", "A", core_ids=["A"], manpower=12.0, production=3.0, development=25.0),
        "p2": make_province("p2", "A", core_ids=[], controller_id="B", manpower=8.0, production=4.0, development=15.0),
    }
    from_dict = aggregate_country_provinces("A", provinces)
    from_list = aggregate_country_provinces("A", list(provinces.values()))
    assert from_dict == pytest.approx(from_list)
    # 属性对象（Pydantic 模型 / SimpleNamespace）同样可用
    objects = [SimpleNamespace(**province) for province in provinces.values()]
    assert aggregate_country_provinces("A", objects) == pytest.approx(from_dict)


# ---------------------------------------------------------------------------
# backend/palette.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("era_id", "country_id"),
    [
        ("era1_ancient", "ATH"),
        ("era1_ancient", "SPA"),
        ("era2_renaissance", "VEN"),
        ("era3_imperial", "DEU"),
        ("era4_modern", "KOR"),
    ],
)
def test_country_color_format(era_id: str, country_id: str):
    color = country_color(era_id, country_id)
    assert HEX_RE.match(color)
    assert color == color.lower()
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    assert all(0 <= channel <= 255 for channel in (red, green, blue))


def test_country_color_is_deterministic():
    assert country_color("era1_ancient", "ATH") == country_color("era1_ancient", "ATH")
    palette = country_palette("era1_ancient", ["ATH", "SPA", "PER"])
    assert palette["ATH"] == country_color("era1_ancient", "ATH")
    assert country_palette("era1_ancient", ["ATH", "SPA", "PER"]) == palette


def test_country_colors_are_distinguishable_within_one_era():
    codes = ["ATH", "SPA", "PER", "COR", "THE", "SYR", "MAC", "ETRURI", "BOII", "HALLST"]
    colors = country_palette("era1_ancient", codes)
    assert len(set(colors.values())) == len(codes)
    for color in colors.values():
        assert HEX_RE.match(color)


def test_country_color_hls_ranges():
    codes = ["A", "B", "C", "D", "E", "F"]
    for code in codes:
        color = country_color("era4_modern", code)
        red, green, blue = (int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
        _hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
        # 8-bit 量化误差容差
        assert 0.47 <= saturation <= 0.69
        assert 0.41 <= lightness <= 0.57


def test_country_color_varies_by_era_and_id():
    baseline = country_color("era1_ancient", "ATH")
    assert country_color("era2_renaissance", "ATH") != baseline
    assert country_color("era1_ancient", "SPA") != baseline
    assert GOLDEN_ANGLE_DEG == pytest.approx(137.50776405003785)


# ---------------------------------------------------------------------------
# backend/countries.py
# ---------------------------------------------------------------------------


def test_era_background_config_matches_plan():
    assert set(ERA_BACKGROUND_CONFIG) == {
        "era1_ancient",
        "era2_renaissance",
        "era3_imperial",
        "era4_modern",
    }
    densities = [ERA_BACKGROUND_CONFIG[era]["bg_density"] for era in ERA_BACKGROUND_CONFIG]
    weights = [ERA_BACKGROUND_CONFIG[era]["bg_influence_weight"] for era in ERA_BACKGROUND_CONFIG]
    assert densities == [0.35, 0.55, 0.75, 0.90]
    assert weights == [0.15, 0.30, 0.55, 0.70]
    for config in ERA_BACKGROUND_CONFIG.values():
        assert set(config["kappa"]) == set(METRIC_KEYS)


def test_stance_severity_table():
    assert STANCE_SEVERITY == {
        "independent": 0.0,
        "trade_charter": 0.0,
        "guaranteed": 0.1,
        "pressured": 0.45,
        "defending": 0.85,
        "vassal": 0.55,
        "annexed": 1.0,
    }


def test_build_initial_countries_from_era1_config():
    countries = build_initial_countries(ERA1_CONFIG)
    neighbor_codes = {neighbor["code"] for neighbor in ERA1_CONFIG["neighbors"]}
    assert ERA1_CONFIG["player_country"] in countries
    assert neighbor_codes <= set(countries)

    player = countries[ERA1_CONFIG["player_country"]]
    assert player["tier"] == "major"
    assert player["metrics"] == ERA1_CONFIG["initial_state"]
    assert player["cinc"] == pytest.approx(ERA1_CONFIG["player_cinc"])
    assert player["color"] == country_color("era1_ancient", ERA1_CONFIG["player_country"])
    assert player["is_player"] is True
    assert player["regime_class"] == "direct_democracy"

    for code in neighbor_codes:
        entry = countries[code]
        assert entry["tier"] == "major"
        assert entry["is_player"] is False
        assert entry["color"] == country_color("era1_ancient", code)
        assert HEX_RE.match(entry["color"])
        for field in ("id", "name", "display_name", "regime_class", "stability", "reputation", "cinc", "provinces"):
            assert field in entry
        assert 0.0 <= entry["reputation"] <= 100.0
        assert entry["stability"] == 0.0

    sparta = countries["SPA"]
    assert sparta["display_name"] == "斯巴达"
    assert sparta["cinc"] == pytest.approx(0.1)


def test_build_initial_countries_merges_minor_polities_and_countries():
    config = {
        "era_id": "era4_modern",
        "player_country": "KOR",
        "player_country_name": "韩国",
        "player_cinc": 0.2,
        "initial_state": {"economy": 60.0, "military": 55.0, "society": 58.0, "diplomacy": 62.0},
        "neighbors": [{"code": "JPN", "name": "Japan", "display_name": "日本", "cinc": 0.12}],
        "minor_polities": [{"code": "SGP", "name": "Singapore", "display_name": "新加坡"}],
        "countries": {
            "PRK": {"name": "North Korea", "display_name": "朝鲜", "tier": "minor", "cinc": 0.05},
            "KOR": {"name": "duplicated", "display_name": "重复条目"},
        },
    }
    countries = build_initial_countries(config)
    assert countries["KOR"]["display_name"] == "韩国"  # 不覆盖玩家国
    assert countries["SGP"]["tier"] == "minor"
    assert countries["PRK"]["tier"] == "minor"
    assert countries["JPN"]["tier"] == "major"
    assert countries["PRK"]["color"] == country_color("era4_modern", "PRK")
    # 未提供指标时使用中性缺省
    assert countries["JPN"]["metrics"] == {key: 50.0 for key in METRIC_KEYS}


def test_build_relations_matrix_symmetric_from_config():
    countries = build_initial_countries(ERA1_CONFIG)
    matrix = build_relations_matrix(countries.keys(), config=ERA1_CONFIG)
    ids = list(countries)

    assert set(matrix) == set(ids)
    for a in ids:
        assert set(matrix[a]) == set(ids)
        assert matrix[a][a] == pytest.approx(100.0)
        for b in ids:
            assert matrix[a][b] == matrix[b][a]
            assert -100.0 <= matrix[a][b] <= 100.0

    # 玩家与邻国的初始关系正确写入
    for neighbor in ERA1_CONFIG["neighbors"]:
        assert get_relation(matrix, ERA1_CONFIG["player_country"], neighbor["code"]) == pytest.approx(
            float(neighbor["initial_relation"])
        )
    assert get_relation(matrix, "ATH", "PER") == pytest.approx(10.0)
    # 非玩家对（邻国之间）落在默认关系
    assert get_relation(matrix, "SPA", "PER") == pytest.approx(0.0)


def test_build_relations_matrix_default_relation_and_clamp():
    matrix = build_relations_matrix(["A", "B", "C"], default_relation=-500.0)
    assert matrix["A"]["A"] == pytest.approx(100.0)
    assert matrix["A"]["B"] == pytest.approx(-100.0)
    assert matrix["B"]["C"] == pytest.approx(-100.0)
    high = build_relations_matrix(["A", "B"], default_relation=500.0)
    assert high["A"]["B"] == pytest.approx(100.0)
    neutral = build_relations_matrix(["A", "B"], default_relation=12.5)
    assert neutral["A"]["B"] == pytest.approx(12.5)
    assert neutral["B"]["A"] == pytest.approx(12.5)


def test_build_relations_matrix_initial_pairs_symmetric_and_clamped():
    matrix = build_relations_matrix(
        ["A", "B", "C"],
        {("A", "B"): 60.0, ("A", "C"): -500.0, ("B", "B"): 10.0},
    )
    assert matrix["A"]["B"] == pytest.approx(60.0)
    assert matrix["B"]["A"] == pytest.approx(60.0)
    assert matrix["A"]["C"] == pytest.approx(-100.0)
    assert matrix["C"]["A"] == pytest.approx(-100.0)
    # 自关系永远为 100
    assert matrix["B"]["B"] == pytest.approx(100.0)


def test_build_relations_matrix_auto_includes_config_ids():
    matrix = build_relations_matrix(["ATH"], config=ERA1_CONFIG)
    neighbor_codes = {neighbor["code"] for neighbor in ERA1_CONFIG["neighbors"]}
    assert neighbor_codes <= set(matrix)
    assert get_relation(matrix, "ATH", "SPA") == pytest.approx(-65.0)


def test_get_relation_fallbacks():
    matrix = {"A": {"A": 100.0, "B": 20.0}, "B": {"B": 100.0}}
    assert get_relation(matrix, "A", "A") == pytest.approx(100.0)
    assert get_relation(matrix, "A", "B") == pytest.approx(20.0)
    # 反向回退
    assert get_relation(matrix, "B", "A") == pytest.approx(20.0)
    # 完全缺失 → default
    assert get_relation(matrix, "A", "C", default=-7.5) == pytest.approx(-7.5)
    assert get_relation({}, "X", "Y") == pytest.approx(0.0)


def test_adjust_relation_symmetric_and_clamped():
    matrix = build_relations_matrix(["A", "B", "C"], {("A", "B"): 95.0, ("A", "C"): -95.0})
    assert adjust_relation(matrix, "A", "B", 20.0) == pytest.approx(100.0)
    assert matrix["B"]["A"] == pytest.approx(100.0)
    assert adjust_relation(matrix, "A", "C", -20.0) == pytest.approx(-100.0)
    assert matrix["C"]["A"] == pytest.approx(-100.0)
    # 非对称写入
    updated = adjust_relation(matrix, "A", "C", 25.0, symmetric=False)
    assert updated == pytest.approx(-75.0)
    assert matrix["A"]["C"] == pytest.approx(-75.0)
    assert matrix["C"]["A"] == pytest.approx(-100.0)
    # 自关系恒为 100
    assert adjust_relation(matrix, "A", "A", -50.0) == pytest.approx(100.0)


def test_adjust_relation_creates_missing_entries():
    matrix: dict[str, dict[str, float]] = {}
    assert adjust_relation(matrix, "X", "Y", 30.0) == pytest.approx(30.0)
    assert get_relation(matrix, "Y", "X") == pytest.approx(30.0)
    assert matrix["X"]["X"] == pytest.approx(100.0)
    assert matrix["Y"]["Y"] == pytest.approx(100.0)


SYSTEMIC_STATES = [
    {"stance": "pressured", "gdp": 10.0},
    {"stance": "defending", "gdp": 30.0},
    {"stance": "annexed", "gdp": 60.0},
]


def test_compute_systemic_pressure_era_weight_increases():
    pressures = [
        compute_systemic_pressure(era, SYSTEMIC_STATES)["pressure"]
        for era in ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")
    ]
    assert all(b > a for a, b in zip(pressures, pressures[1:]))
    assert pressures[0] < pressures[-1]
    for era, pressure in zip(ERA_BACKGROUND_CONFIG, pressures):
        expected_severity = (0.1 * 0.45 + 0.3 * 0.85 + 0.6 * 1.0)
        assert pressure == pytest.approx(ERA_BACKGROUND_CONFIG[era]["bg_influence_weight"] * expected_severity)


def test_compute_systemic_pressure_metric_deltas_and_weight():
    result = compute_systemic_pressure("era3_imperial", SYSTEMIC_STATES)
    assert result["weight"] == pytest.approx(0.55)
    assert set(result["metric_deltas"]) == set(METRIC_KEYS)
    kappa = ERA_BACKGROUND_CONFIG["era3_imperial"]["kappa"]
    for metric in METRIC_KEYS:
        assert result["metric_deltas"][metric] == pytest.approx(round(kappa[metric] * result["pressure"], 4))
        assert result["metric_deltas"][metric] <= 0.0
    assert result["pressure"] > 0.0


def test_compute_systemic_pressure_input_shapes_and_edges():
    as_list = compute_systemic_pressure("era2_renaissance", SYSTEMIC_STATES)
    as_dict = compute_systemic_pressure("era2_renaissance", {"b1": SYSTEMIC_STATES[0], "b2": SYSTEMIC_STATES[1], "b3": SYSTEMIC_STATES[2]})
    assert as_list == as_dict
    # gdp 缺失回退 military_strength，再回退 1.0
    fallback_mil = compute_systemic_pressure("era1_ancient", [{"stance": "pressured", "military_strength": 10.0}])
    explicit_gdp = compute_systemic_pressure("era1_ancient", [{"stance": "pressured", "gdp": 10.0}])
    assert fallback_mil == explicit_gdp
    default_gdp = compute_systemic_pressure("era1_ancient", [{"stance": "pressured"}])
    assert default_gdp["pressure"] == pytest.approx(0.15 * 0.45)
    # 空集合
    empty = compute_systemic_pressure("era4_modern", [])
    assert empty["pressure"] == 0.0
    assert empty["metric_deltas"] == {metric: 0.0 for metric in METRIC_KEYS}
    # 全部独立 → 无压力
    independent = compute_systemic_pressure("era4_modern", [{"stance": "independent", "gdp": 5.0}])
    assert independent["pressure"] == pytest.approx(0.0)
    # 全部吞并 → 达到该时代权重上限
    annexed = compute_systemic_pressure("era4_modern", [{"stance": "annexed", "gdp": 5.0}])
    assert annexed["pressure"] == pytest.approx(0.70)
    # 未知立场按 0 计
    unknown = compute_systemic_pressure("era4_modern", [{"stance": "mysterious", "gdp": 5.0}])
    assert unknown["pressure"] == pytest.approx(0.0)


def test_compute_systemic_pressure_era_prefix_and_zero_gdp():
    assert compute_systemic_pressure("era3", SYSTEMIC_STATES) == compute_systemic_pressure(
        "era3_imperial", SYSTEMIC_STATES
    )
    assert compute_systemic_pressure("era1_ancient", SYSTEMIC_STATES) == compute_systemic_pressure(
        "era1", SYSTEMIC_STATES
    )
    zero = compute_systemic_pressure("era2_renaissance", [{"stance": "annexed", "gdp": 0.0}])
    assert zero["pressure"] == 0.0


def test_compute_systemic_pressure_duck_typed_states():
    objects = [SimpleNamespace(**state) for state in SYSTEMIC_STATES]
    assert compute_systemic_pressure("era1_ancient", objects) == compute_systemic_pressure(
        "era1_ancient", SYSTEMIC_STATES
    )
