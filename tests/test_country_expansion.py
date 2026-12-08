"""Milestone 2B 扩编配置验收：``backend/era_configs/era{1..4}_expansion.json``。

校验两层契约：

1. **配置层** —— 每时代主要国数量、国家对象字段齐全、``regime_class`` / ``tier``
   落在 :class:`backend.schemas.CountryState` 的 Literal 取值范围内；
2. **几何层** —— 配置里所有有领土的国家（主要国 / 背景国 / HRE 实体）都能在
   ``data/maps/era{N}/provinces.geojson`` 中找到属于它的省份，主要国省份数 3..8。
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pytest

from backend.paths import get_resource_path

ERA_KEYS = ("era1", "era2", "era3", "era4")
EXPANSION_FILES = {era_key: f"backend/era_configs/{era_key}_expansion.json" for era_key in ERA_KEYS}
PROVINCES_FILES = {era_key: f"data/maps/{era_key}/provinces.geojson" for era_key in ERA_KEYS}

VALID_REGIME_CLASSES = {
    "direct_democracy",
    "mercantile_oligarchy",
    "constitutional_monarchy",
    "presidential_market",
    "theocracy",
    "absolutist",
    "federative",
}
VALID_TIERS = {"major", "minor", "background", "non_territorial", "aggregate"}
VALID_HRE_MEMBERSHIP = {"none", "member", "de_jure"}
NON_TERRITORIAL_TIERS = {"non_territorial", "aggregate"}

REQUIRED_COUNTRY_KEYS = {
    "id",
    "name",
    "display_name",
    "regime_id",
    "regime_class",
    "tier",
    "is_hre_emperor",
    "hre_member",
    "initial_metrics",
    "military_profile",
    "ai_profile",
}
REQUIRED_TOP_LEVEL_KEYS = {
    "era_id",
    "player_country",
    "major_countries",
    "background_countries",
    "initial_relations",
    "initial_treaties",
}
METRIC_KEYS = {"economy", "military", "society", "diplomacy"}


def load_expansion(era_key: str) -> dict[str, Any]:
    path = get_resource_path(EXPANSION_FILES[era_key])
    return json.loads(path.read_text(encoding="utf-8"))


def load_province_owner_counts(era_key: str) -> Counter:
    path = get_resource_path(PROVINCES_FILES[era_key])
    document = json.loads(path.read_text(encoding="utf-8"))
    return Counter(
        feature["properties"]["owner_id"] for feature in document["features"]
    )


@pytest.fixture(scope="module")
def expansions() -> dict[str, dict[str, Any]]:
    return {era_key: load_expansion(era_key) for era_key in ERA_KEYS}


@pytest.fixture(scope="module")
def owner_counts() -> dict[str, Counter]:
    return {era_key: load_province_owner_counts(era_key) for era_key in ERA_KEYS}


# --------------------------------------------------------------------------- #
# 配置层校验
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_expansion_has_required_top_level_fields(era_key: str, expansions: dict[str, Any]) -> None:
    document = expansions[era_key]
    missing = REQUIRED_TOP_LEVEL_KEYS - set(document)
    assert not missing, f"{era_key} 配置缺少字段：{sorted(missing)}"
    assert isinstance(document["era_id"], str) and document["era_id"]
    assert isinstance(document["player_country"], str) and document["player_country"]
    assert isinstance(document["major_countries"], list)
    assert isinstance(document["background_countries"], list)
    assert isinstance(document["initial_relations"], dict)
    assert isinstance(document["initial_treaties"], list)


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_at_least_six_major_countries(era_key: str, expansions: dict[str, Any]) -> None:
    majors = expansions[era_key]["major_countries"]
    assert len(majors) >= 6, f"{era_key} 主要国只有 {len(majors)} 个"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_country_objects_follow_country_state_contract(
    era_key: str, expansions: dict[str, Any]
) -> None:
    document = expansions[era_key]
    countries = list(document["major_countries"]) + list(document["background_countries"])
    countries += list(document.get("hre_entities", []))

    # HRE 实体可以同时出现在 major_countries 中（如 HRE_BOH / HRE_AUT），
    # 因此按“每份名单内部唯一”校验，而不是跨名单唯一。
    hre_ids = {entity["id"] for entity in document.get("hre_entities", [])}
    major_ids = {country["id"] for country in document["major_countries"]}
    assert len(major_ids) == len(document["major_countries"]), f"{era_key} major_countries 内部重复"
    background_ids = {country["id"] for country in document["background_countries"]}
    assert len(background_ids) == len(
        document["background_countries"]
    ), f"{era_key} background_countries 内部重复"
    assert len(hre_ids) == len(document.get("hre_entities", [])), f"{era_key} hre_entities 内部重复"
    assert not (major_ids & background_ids), f"{era_key} 主要国与背景国重叠"

    ids: set[str] = set()
    for country in countries:
        missing = REQUIRED_COUNTRY_KEYS - set(country)
        assert not missing, f"{era_key}/{country.get('id')} 缺少字段：{sorted(missing)}"

        code = country["id"]
        assert isinstance(code, str) and code and code == code.upper()
        if code in ids:
            # 唯一允许的重复：同一 HRE 实体既列在 major_countries 又列在 hre_entities
            assert code in hre_ids, f"{era_key} 国家码重复：{code}"
        ids.add(code)

        assert isinstance(country["name"], str) and country["name"]
        assert isinstance(country["display_name"], str) and country["display_name"]
        assert isinstance(country["regime_id"], str) and country["regime_id"]

        assert country["regime_class"] in VALID_REGIME_CLASSES, (
            f"{era_key}/{code} 非法 regime_class：{country['regime_class']}"
        )
        assert country["tier"] in VALID_TIERS, f"{era_key}/{code} 非法 tier：{country['tier']}"
        assert isinstance(country["is_hre_emperor"], bool)
        assert country["hre_member"] in VALID_HRE_MEMBERSHIP

        metrics = country["initial_metrics"]
        assert isinstance(metrics, dict)
        assert set(metrics) == METRIC_KEYS, f"{era_key}/{code} 指标字段异常：{sorted(metrics)}"
        for key, value in metrics.items():
            assert isinstance(value, (int, float)), f"{era_key}/{code}.{key} 非数值"
            assert 0 <= value <= 100, f"{era_key}/{code}.{key} 越界：{value}"

        military = country["military_profile"]
        assert isinstance(military, dict) and military
        ai = country["ai_profile"]
        assert isinstance(ai, dict) and ai


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_major_countries_declare_valid_tier(era_key: str, expansions: dict[str, Any]) -> None:
    """主要国名单允许出现非领土实体（era4 的 IMF / EUU），其余必须是 ``major``。"""

    territorial = 0
    for country in expansions[era_key]["major_countries"]:
        if country["tier"] in NON_TERRITORIAL_TIERS:
            continue
        assert country["tier"] == "major", f"{era_key}/{country['id']} tier 不是 major"
        territorial += 1
    assert territorial >= 6, f"{era_key} 领土型主要国只有 {territorial} 个"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_initial_relations_are_symmetric(era_key: str, expansions: dict[str, Any]) -> None:
    relations = expansions[era_key]["initial_relations"]
    assert relations, f"{era_key} 初始关系为空"
    known = {country["id"] for country in expansions[era_key]["major_countries"]}
    known |= {country["id"] for country in expansions[era_key]["background_countries"]}
    known |= {country["id"] for country in expansions[era_key].get("hre_entities", [])}

    for first, neighbours in relations.items():
        assert first in known, f"{era_key} 关系主体未知：{first}"
        assert isinstance(neighbours, dict)
        for second, value in neighbours.items():
            assert second in known, f"{era_key} 关系对象未知：{second}"
            assert second != first, f"{era_key} 出现了自关系：{first}"
            assert -100 <= value <= 100, f"{era_key} 关系值越界：{first}-{second}={value}"
            assert relations.get(second, {}).get(first) == value, (
                f"{era_key} 关系不对称：{first}-{second}"
            )


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_player_country_is_a_major(era_key: str, expansions: dict[str, Any]) -> None:
    document = expansions[era_key]
    major_ids = {country["id"] for country in document["major_countries"]}
    assert document["player_country"] in major_ids


# --------------------------------------------------------------------------- #
# 几何层校验
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_territorial_countries_have_provinces(
    era_key: str, expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    document = expansions[era_key]
    counts = owner_counts[era_key]
    countries = list(document["major_countries"]) + list(document["background_countries"])

    for country in countries:
        if country["tier"] in NON_TERRITORIAL_TIERS:
            continue
        code = country["id"]
        assert counts.get(code, 0) >= 1, f"{era_key}/{code} 没有生成任何省份"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_major_countries_own_provinces(
    era_key: str, expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    """v3 决策 Q5：省份数**由历史决定**，旧的「3..8」硬上限已删除。

    era3 的德意志帝国按 1914 邦国拆分后有 20+ 省；era4 韩国按道拆分有 6–8 省。
    改为只断言「每个领土主要国至少拥有 1 个省份」，具体省份数与名称由
    `tests/test_provinces_era{12,34,4}.py` 按每时代期望表断言。
    """

    counts = owner_counts[era_key]
    for country in expansions[era_key]["major_countries"]:
        if country["tier"] in NON_TERRITORIAL_TIERS:
            continue
        code = country["id"]
        number = counts.get(code, 0)
        assert number >= 1, f"{era_key}/{code} 没有任何省份"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_background_countries_own_provinces(
    era_key: str, expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    """v3 决策 Q5：旧「1..3」上限已删除（era2 拜占庭拆出君士坦丁堡/塞萨洛尼基/摩里亚后有 6 省）。"""

    counts = owner_counts[era_key]
    for country in expansions[era_key]["background_countries"]:
        if country["tier"] in NON_TERRITORIAL_TIERS:
            continue
        code = country["id"]
        number = counts.get(code, 0)
        assert number >= 1, f"{era_key}/{code} 没有任何省份"


# --------------------------------------------------------------------------- #
# 时代特有校验
# --------------------------------------------------------------------------- #


def test_era1_hand_carved_countries_present(
    expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    counts = owner_counts["era1"]
    major_ids = {country["id"] for country in expansions["era1"]["major_countries"]}
    background_ids = {country["id"] for country in expansions["era1"]["background_countries"]}
    for code in ("SYR", "MAC"):
        assert code in major_ids, f"era1 缺少主要国 {code}"
        assert counts.get(code, 0) >= 1, f"era1/{code} 没有省份"
    assert "CAR" in major_ids
    assert counts.get("CAR", 0) >= 1
    for code in ("GREEKC", "GRC"):
        assert code in background_ids, f"era1 缺少背景国 {code}"
        assert counts.get(code, 0) >= 1, f"era1/{code} 被补面吃空"


def test_era2_hre_system(
    expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    document = expansions["era2"]
    entities = document.get("hre_entities") or []
    assert len(entities) == 33, f"era2 HRE 实体数量应为 33，实际 {len(entities)}"

    entity_ids = {entity["id"] for entity in entities}
    for code in ("HRE_BOH", "HRE_AUT", "HRE_MINOR"):
        assert code in entity_ids, f"era2 缺少 HRE 实体 {code}"
    # 细分后的次级实体也应全部在册。
    for code in (
        "HRE_HOL_NL",
        "HRE_BRB",
        "HRE_LUX",
        "HRE_LOR",
        "HRE_BAD",
        "HRE_SWI",
        "HRE_TYR",
        "HRE_BRU",
        "HRE_MEC",
        "HRE_POM",
        "HRE_HOL",
        "HRE_THU",
        "HRE_NUR",
        "HRE_CLE",
        "HRE_ITA",
    ):
        assert code in entity_ids, f"era2 缺少细分 HRE 实体 {code}"

    system = document.get("hre_system") or {}
    assert system.get("emperor") == "HRE_BOH"
    assert len(system.get("electors") or []) == 7
    assert set(system.get("emperor_candidates") or []) == {"HRE_BOH", "HRE_AUT"}
    assert system.get("austria_dynastic_merge") is True

    emperors = [entity["id"] for entity in entities if entity["is_hre_emperor"]]
    assert len(emperors) == 1, f"era2 应恰有 1 位神罗皇帝，实际 {emperors}"
    assert emperors[0] == "HRE_BOH"

    flags = {entity["id"]: entity["is_hre_emperor"] for entity in entities}
    assert flags["HRE_BOH"] is True
    assert flags["HRE_AUT"] is False

    counts = owner_counts["era2"]
    for entity in entities:
        assert counts.get(entity["id"], 0) >= 1, f"era2/{entity['id']} HRE 实体没有省份"


def test_era2_key_actors_present(
    expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    document = expansions["era2"]
    known = {country["id"] for country in document["major_countries"]}
    known |= {country["id"] for country in document["background_countries"]}
    known |= {entity["id"] for entity in document["hre_entities"]}
    counts = owner_counts["era2"]
    for code in ("MIL", "HUN", "ARAGN", "BYZ", "MAM"):
        assert code in known, f"era2 配置缺少 {code}"
        assert counts.get(code, 0) >= 1, f"era2/{code} 没有省份"


def test_era3_key_actors_present(
    expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    major_ids = {country["id"] for country in expansions["era3"]["major_countries"]}
    counts = owner_counts["era3"]
    for code in ("OTT", "ITA", "USA", "JPN"):
        assert code in major_ids, f"era3 缺少主要国 {code}"
        assert counts.get(code, 0) >= 1, f"era3/{code} 没有省份"


def test_era4_non_territorial_and_aggregate_actors(
    expansions: dict[str, Any], owner_counts: dict[str, Counter]
) -> None:
    document = expansions["era4"]
    tiers = {country["id"]: country["tier"] for country in document["major_countries"]}
    assert tiers["IMF"] == "non_territorial"
    assert tiers["EUU"] == "aggregate"

    counts = owner_counts["era4"]
    assert counts.get("IMF", 0) == 0, "era4 IMF 不应拥有省份"
    assert counts.get("EUU", 0) == 0, "era4 EUU 不应拥有省份"

    for code in ("RUS", "PRK", "KOR", "USA", "JPN", "CHN"):
        assert code in tiers, f"era4 缺少主要国 {code}"
        assert counts.get(code, 0) >= 1, f"era4/{code} 没有省份"
