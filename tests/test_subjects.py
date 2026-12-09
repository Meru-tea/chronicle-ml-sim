"""属国（附庸 / 朝贡国）与殖民地契约测试（docs/REDESIGN_CONTRACT_v3.md §4）。

纯模块测试：用最小 fake state 驱动 `backend.subjects`，不启动 FastAPI。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import subjects as S  # noqa: E402

ERA_IDS = ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #


def _state(**overrides) -> SimpleNamespace:
    state = SimpleNamespace(
        era_id="era1_ancient",
        current_turn=1,
        year=-431,
        config={"player_country": "ATH"},
        provinces={
            "PV_ERA1_0001": {
                "province_id": "PV_ERA1_0001",
                "region": "Chios",
                "display_name": "希俄斯",
                "owner_id": "CHIOS",
                "controller_id": "CHIOS",
                "core_ids": ["CHIOS"],
                "manpower": 30.0,
                "production": 40.0,
                "development": 45.0,
            },
            "PV_ERA1_0002": {
                "province_id": "PV_ERA1_0002",
                "region": "Lemnos",
                "display_name": "利姆诺斯",
                "owner_id": "ATH",
                "controller_id": "ATH",
                "core_ids": ["ATH"],
                "manpower": 25.0,
                "production": 30.0,
                "development": 35.0,
            },
            "PV_ERA1_0003": {
                "province_id": "PV_ERA1_0003",
                "region": "Attica",
                "display_name": "阿卡奈",
                "owner_id": "ATH",
                "controller_id": "ATH",
                "core_ids": ["ATH"],
                "manpower": 50.0,
                "production": 55.0,
                "development": 60.0,
            },
        },
        countries={
            "CHIOS": {
                "display_name": "希俄斯",
                "metrics": {"economy": 50.0},
                "standing_army": 3.0,
            }
        },
        polities={},
        map_states={},
        minor_states={},
        relations={"ATH": {"CHIOS": 40.0}, "CHIOS": {"ATH": 40.0}},
        metrics={"economy": 50.0, "military": 50.0, "society": 50.0, "diplomacy": 50.0},
        stability=0.5,
        reputation=60.0,
        sliders={"league_tribute": 50.0},
        diplomacy_points=6,
        territory_overrides={},
        subjects={},
        colonies={},
    )
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


def _snapshot(state: SimpleNamespace) -> str:
    return json.dumps(
        {
            "subjects": state.subjects,
            "colonies": state.colonies,
            "points": state.diplomacy_points,
            "relations": state.relations,
            "provinces": state.provinces,
            "overrides": state.territory_overrides,
        },
        sort_keys=True,
        default=str,
    )


# --------------------------------------------------------------------------- #
# 名册（§4.3）
# --------------------------------------------------------------------------- #


def test_era1_roster_matches_contract() -> None:
    catalog = S.load_era_subjects("era1_ancient")
    assert len(catalog["subjects"]) == 7, "era1 应有 7 个提洛同盟朝贡国"
    assert len(catalog["colonies"]) == 5, "era1 应有 5 个雅典屯垦区"
    names = {str(row["display_name"]) for row in catalog["colonies"]}
    assert {"利姆诺斯", "因布罗斯", "斯库罗斯", "优卑亚屯垦区", "赫勒斯滂"} <= names
    assert all(str(row["type"]) == "tributary" for row in catalog["subjects"])


def test_era2_roster_matches_contract() -> None:
    catalog = S.load_era_subjects("era2_renaissance")
    assert len(catalog["subjects"]) == 1
    assert catalog["subjects"][0]["display_name"] == "拉古萨"
    names = {str(row["display_name"]) for row in catalog["colonies"]}
    assert {"克里特", "达尔马提亚", "摩东-科龙", "内格罗蓬特"} <= names
    assert all(str(row["owner"]) == "VEN" for row in catalog["colonies"])


def test_era3_roster_includes_kiautschou() -> None:
    catalog = S.load_era_subjects("era3_imperial")
    assert catalog["subjects"] == [], "德意志 1905 无欧洲附庸"
    # 1905 名册现在覆盖全部殖民帝国，不再只有德国 7 块。
    assert len(catalog["colonies"]) >= 7
    names = {str(row["display_name"]) for row in catalog["colonies"]}
    assert "胶州湾" in names, "胶州湾必须在名册中（1914 底图缺失，需手工补）"
    german = [row for row in catalog["colonies"] if str(row.get("owner")) == "DEU"]
    assert len(german) == 7, "德意志帝国 1905 应有 7 块殖民地"
    assert {"胶州湾", "德属东非", "德属西南非洲", "德属喀麦隆", "多哥兰", "德属新几内亚", "德属萨摩亚"} <= {
        str(row["display_name"]) for row in german
    }


def test_era4_roster_is_empty() -> None:
    catalog = S.load_era_subjects("era4_modern")
    assert catalog["subjects"] == []
    assert catalog["colonies"] == []


@pytest.mark.parametrize("era_id", ERA_IDS)
def test_roster_loads_for_every_era(era_id: str) -> None:
    catalog = S.load_era_subjects(era_id)
    assert isinstance(catalog["subjects"], list)
    assert isinstance(catalog["colonies"], list)
    assert catalog["note"], f"{era_id} 名册缺史料说明"


def test_unknown_era_degrades_to_empty() -> None:
    catalog = S.load_era_subjects("era9_unknown")
    assert catalog["subjects"] == []
    assert catalog["colonies"] == []


# --------------------------------------------------------------------------- #
# 初始化与省份匹配
# --------------------------------------------------------------------------- #


def test_init_subjects_matches_by_region() -> None:
    state = _state()
    S.init_subjects(state)
    assert state.subjects["CHIOS"]["provinces"] == ["PV_ERA1_0001"]
    assert state.colonies["ATH_LEMNOS"]["provinces"] == ["PV_ERA1_0002"]


def test_init_subjects_marks_colonial_provinces() -> None:
    state = _state()
    S.init_subjects(state)
    lemnos = state.provinces["PV_ERA1_0002"]
    assert lemnos["is_colonial"] is True
    assert lemnos["colonial_owner"] == "ATH"


def test_init_subjects_records_unmatched_regions() -> None:
    """省份数据是旧版时匹配不到，必须记 `unmatched_regions` 而不是崩。"""

    state = _state()
    S.init_subjects(state)
    assert state.subjects["LESBOS"]["provinces"] == []
    assert state.subjects["LESBOS"]["unmatched_regions"], "未匹配区域必须暴露给前端"


def test_init_subjects_never_raises_on_empty_provinces() -> None:
    state = _state(provinces={})
    S.init_subjects(state)  # 不抛异常
    assert state.subjects
    assert all(row["provinces"] == [] for row in state.subjects.values())


# --------------------------------------------------------------------------- #
# 忠诚度三档（§4.1）
# --------------------------------------------------------------------------- #


def test_loyalty_below_rebel_threshold_releases_subject() -> None:
    state = _state()
    S.init_subjects(state)
    state.subjects["CHIOS"]["loyalty"] = 20.0
    result = S.step_subjects(state)
    assert "CHIOS" not in state.subjects, "忠诚 <25 应脱离"
    assert any("希俄斯" in text for text in result["events"])


def test_loyalty_above_obedient_threshold_allows_levy() -> None:
    state = _state()
    S.init_subjects(state)
    subject = state.subjects["CHIOS"]
    subject["type"] = "vassal"
    subject["loyalty"] = 90.0
    # `init_subjects` 对附庸默认置 `troops_available=True`；这里显式重置以隔离
    # 「本回合已征召」这个独立门槛。
    subject["troops_available"] = True
    availability = S.subject_action_availability(state, "CHIOS", "levy_subject_troops")
    assert availability["allowed"] is True, availability["gate_reason"]


def test_levy_blocked_after_already_levied_this_turn() -> None:
    state = _state()
    S.init_subjects(state)
    subject = state.subjects["CHIOS"]
    subject["type"] = "vassal"
    subject["loyalty"] = 90.0
    subject["troops_available"] = True
    first = S.act_subject(state, "CHIOS", "levy_subject_troops")
    assert first["success"] is True
    second = S.subject_action_availability(state, "CHIOS", "levy_subject_troops")
    assert second["allowed"] is False
    assert "已征召" in second["gate_reason"]


def test_loyalty_mid_band_blocks_levy_but_keeps_subject() -> None:
    state = _state()
    S.init_subjects(state)
    subject = state.subjects["CHIOS"]
    subject["type"] = "vassal"
    subject["loyalty"] = 50.0
    availability = S.subject_action_availability(state, "CHIOS", "levy_subject_troops")
    assert availability["allowed"] is False
    S.step_subjects(state)
    assert "CHIOS" in state.subjects, "25–75 区间不得脱离"


def test_tributary_never_provides_troops() -> None:
    state = _state()
    S.init_subjects(state)
    state.subjects["CHIOS"]["loyalty"] = 95.0
    availability = S.subject_action_availability(state, "CHIOS", "levy_subject_troops")
    assert availability["allowed"] is False
    assert "朝贡国不出兵" in availability["gate_reason"]


def test_league_tribute_slider_drives_tributary_loyalty() -> None:
    """era1：同盟赋税滑块越高，朝贡国忠诚越低（§4.3）。"""

    high = _state(sliders={"league_tribute": 90.0})
    low = _state(sliders={"league_tribute": 10.0})
    for state in (high, low):
        S.init_subjects(state)
        state.subjects["CHIOS"]["loyalty"] = 60.0
        S.step_subjects(state)
    assert high.subjects["CHIOS"]["loyalty"] < low.subjects["CHIOS"]["loyalty"]


def test_higher_tribute_rate_lowers_loyalty() -> None:
    harsh = _state()
    lenient = _state()
    for state in (harsh, lenient):
        S.init_subjects(state)
        state.subjects["CHIOS"]["loyalty"] = 60.0
    harsh.subjects["CHIOS"]["tribute_rate"] = 90.0
    lenient.subjects["CHIOS"]["tribute_rate"] = 10.0
    S.step_subjects(harsh)
    S.step_subjects(lenient)
    assert harsh.subjects["CHIOS"]["loyalty"] < lenient.subjects["CHIOS"]["loyalty"]


# --------------------------------------------------------------------------- #
# 整合（§4.1）
# --------------------------------------------------------------------------- #


def test_integration_requires_relation_and_loyalty() -> None:
    state = _state()
    S.init_subjects(state)
    subject = state.subjects["CHIOS"]
    subject["type"] = "vassal"
    subject["loyalty"] = 90.0
    # 关系不足
    state.relations["ATH"]["CHIOS"] = 50.0
    state.relations["CHIOS"]["ATH"] = 50.0
    blocked = S.subject_action_availability(state, "CHIOS", "integrate_subject")
    assert blocked["allowed"] is False
    assert "关系" in blocked["gate_reason"]
    # 忠诚不足
    state.relations["ATH"]["CHIOS"] = 100.0
    state.relations["CHIOS"]["ATH"] = 100.0
    subject["loyalty"] = 60.0
    blocked_loyalty = S.subject_action_availability(state, "CHIOS", "integrate_subject")
    assert blocked_loyalty["allowed"] is False
    assert "忠诚" in blocked_loyalty["gate_reason"]


def test_integration_completes_and_transfers_provinces() -> None:
    state = _state()
    S.init_subjects(state)
    subject = state.subjects["CHIOS"]
    subject["type"] = "vassal"
    subject["loyalty"] = 90.0
    subject["provinces"] = ["PV_ERA1_0001"]
    state.relations["ATH"]["CHIOS"] = 100.0
    state.relations["CHIOS"]["ATH"] = 100.0

    for _ in range(S.INTEGRATION_TURNS):
        if "CHIOS" not in state.subjects:
            break
        state.current_turn += 1
        S.step_subjects(state)

    assert "CHIOS" not in state.subjects, "整合完成后属国应从注册表移除"
    province = state.provinces["PV_ERA1_0001"]
    assert province["owner_id"] == "ATH"
    assert province["controller_id"] == "ATH"
    assert "ATH" in province["core_ids"]
    assert state.territory_overrides["CHIOS"]["status"] == "annexed"


# --------------------------------------------------------------------------- #
# 动作与状态不变性
# --------------------------------------------------------------------------- #


def test_failed_action_does_not_mutate_state() -> None:
    state = _state()
    S.init_subjects(state)
    before = _snapshot(state)
    result = S.act_subject(state, "CHIOS", "levy_subject_troops")
    assert result["success"] is False
    assert _snapshot(state) == before, "失败动作不得改 state"


def test_unknown_action_is_rejected_without_mutation() -> None:
    state = _state()
    S.init_subjects(state)
    before = _snapshot(state)
    result = S.act_subject(state, "CHIOS", "not_a_real_action")
    assert result["success"] is False
    assert _snapshot(state) == before


def test_action_on_foreign_subject_is_rejected() -> None:
    state = _state()
    S.init_subjects(state)
    state.subjects["CHIOS"]["overlord"] = "SPA"
    result = S.act_subject(state, "CHIOS", "adjust_tribute")
    assert result["success"] is False
    assert "不是我国属国" in result["message"]


def test_successful_action_spends_points_and_mutates() -> None:
    state = _state()
    S.init_subjects(state)
    points_before = state.diplomacy_points
    loyalty_before = state.subjects["CHIOS"]["loyalty"]
    result = S.act_subject(state, "CHIOS", "send_advisor")
    assert result["success"] is True
    assert state.diplomacy_points == points_before - S.SUBJECT_ACTIONS["send_advisor"]["cost"]
    assert state.subjects["CHIOS"]["loyalty"] > loyalty_before


def test_insufficient_points_blocks_action() -> None:
    state = _state(diplomacy_points=0)
    S.init_subjects(state)
    availability = S.subject_action_availability(state, "CHIOS", "send_advisor")
    assert availability["allowed"] is False
    assert "外交点数不足" in availability["gate_reason"]


def test_release_subject_clears_sovereignty() -> None:
    state = _state()
    S.init_subjects(state)
    state.polities["CHIOS"] = {"sovereign_of": "ATH", "subject_type": "tributary"}
    result = S.act_subject(state, "CHIOS", "release_subject")
    assert result["success"] is True
    assert "CHIOS" not in state.subjects
    assert state.polities["CHIOS"]["sovereign_of"] is None
    assert state.polities["CHIOS"]["subject_type"] is None


def test_depose_requires_low_loyalty() -> None:
    state = _state()
    S.init_subjects(state)
    state.subjects["CHIOS"]["loyalty"] = 80.0
    blocked = S.subject_action_availability(state, "CHIOS", "depose_subject")
    assert blocked["allowed"] is False
    state.subjects["CHIOS"]["loyalty"] = 10.0
    allowed = S.subject_action_availability(state, "CHIOS", "depose_subject")
    assert allowed["allowed"] is True


# --------------------------------------------------------------------------- #
# 殖民地
# --------------------------------------------------------------------------- #


def test_colony_actions_require_ownership() -> None:
    state = _state()
    S.init_subjects(state)
    state.colonies["ATH_LEMNOS"]["owner"] = "PER"
    availability = S.colony_action_availability(state, "ATH_LEMNOS", "invest_colony")
    assert availability["allowed"] is False
    assert "非我国殖民地" in availability["gate_reason"]


def test_invest_colony_raises_investment() -> None:
    state = _state()
    S.init_subjects(state)
    before = state.colonies["ATH_LEMNOS"]["investment"]
    result = S.act_colony(state, "ATH_LEMNOS", "invest_colony")
    assert result["success"] is True
    assert state.colonies["ATH_LEMNOS"]["investment"] > before


def test_cede_colony_transfers_provinces() -> None:
    state = _state()
    S.init_subjects(state)
    result = S.act_colony(state, "ATH_LEMNOS", "cede_colony", {"target": "PER"})
    assert result["success"] is True
    assert state.colonies["ATH_LEMNOS"]["owner"] == "PER"
    province = state.provinces["PV_ERA1_0002"]
    assert province["owner_id"] == "PER"
    assert province["colonial_owner"] == "PER"


def test_cede_colony_without_target_is_rejected() -> None:
    state = _state()
    S.init_subjects(state)
    before = _snapshot(state)
    result = S.act_colony(state, "ATH_LEMNOS", "cede_colony", {})
    assert result["success"] is False
    assert _snapshot(state) == before


def test_colony_lookup_helpers() -> None:
    state = _state()
    S.init_subjects(state)
    assert S.is_colonial_province(state, "PV_ERA1_0002") is True
    assert S.is_colonial_province(state, "PV_ERA1_0003") is False
    assert S.colonial_owner_of(state, "PV_ERA1_0002") == "ATH"
    assert S.colony_provinces(state)["ATH_LEMNOS"] == ["PV_ERA1_0002"]


# --------------------------------------------------------------------------- #
# 收入与军事贡献（§4.1）
# --------------------------------------------------------------------------- #


def test_subject_income_is_positive_and_bounded() -> None:
    state = _state()
    S.init_subjects(state)
    income = S.subject_income(state)
    assert income["economy"] > 0.0
    # 单附庸 + 特许的设计值上限：旧固定分红是每附庸 +0.8 经济
    assert income["economy"] < 0.8 * len(state.subjects) + 5.0
    assert set(income["per_subject"]) == set(state.subjects) | set(state.colonies)


def test_rebellious_colony_yields_zero() -> None:
    state = _state()
    S.init_subjects(state)
    colony = state.colonies["ATH_LEMNOS"]
    colony["independence_progress"] = S.COLONY_INDEPENDENCE_REBEL
    income = S.subject_income(state)
    assert income["per_subject"]["ATH_LEMNOS"]["economy"] == pytest.approx(0.0)


def test_subject_income_ignores_foreign_subjects() -> None:
    state = _state()
    S.init_subjects(state)
    state.subjects["CHIOS"]["overlord"] = "SPA"
    income = S.subject_income(state)
    assert "CHIOS" not in income["per_subject"]


def test_military_contribution_only_from_obedient_vassals() -> None:
    state = _state()
    S.init_subjects(state)
    subject = state.subjects["CHIOS"]
    subject["type"] = "vassal"
    subject["loyalty"] = 90.0
    assert S.subject_military_contribution(state, "ATH") > 0.0

    subject["loyalty"] = 40.0
    assert S.subject_military_contribution(state, "ATH") == pytest.approx(0.0)

    subject["loyalty"] = 90.0
    subject["type"] = "tributary"
    assert S.subject_military_contribution(state, "ATH") == pytest.approx(0.0)


def test_military_contribution_ignores_other_overlords() -> None:
    state = _state()
    S.init_subjects(state)
    state.subjects["CHIOS"]["type"] = "vassal"
    state.subjects["CHIOS"]["loyalty"] = 90.0
    state.subjects["CHIOS"]["overlord"] = "SPA"
    assert S.subject_military_contribution(state, "ATH") == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #


def test_serialize_exposes_unmatched_regions() -> None:
    state = _state()
    S.init_subjects(state)
    subjects = S.serialize_subjects(state)
    colonies = S.serialize_colonies(state)
    assert len(subjects) == 7
    assert len(colonies) == 5
    assert all("unmatched_regions" in row for row in subjects)
    assert all("colony_id" in row for row in colonies)
    assert all("code" in row for row in subjects)


def test_serialize_on_empty_state_is_empty_list() -> None:
    state = SimpleNamespace(subjects={}, colonies={})
    assert S.serialize_subjects(state) == []
    assert S.serialize_colonies(state) == []
