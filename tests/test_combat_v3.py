"""v3 战力模型契约测试（docs/REDESIGN_CONTRACT_v3.md §6）。

覆盖：
* `combat_features` 的省份聚合与特征向量（核心省 ×1.15 / 占领省 ×0.45 必须与
  `backend/province.py` 常量同源）；
* 四时代 `bundle_v3.joblib` 的 metadata、特征名与分类器存在性；
* **量纲回归**：运行期典型输入必须落在训练 1%–99% 分位内（era2 旧模型死于此）；
* 标签语义：只有 era3 有真实战争结果分类器，其余必须是 `lanchester_prior`；
* `predict_war_outcome` 的 `method` 字段与最小单调守卫；
* v1 默认路径行为不变。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import inference as inference_module  # noqa: E402
from backend import military  # noqa: E402
from backend import province as province_module  # noqa: E402
from ml_pipeline import combat_features as cf  # noqa: E402

ERAS = ("era1", "era2", "era3", "era4")
ERA_IDS = {
    "era1": "era1_ancient",
    "era2": "era2_renaissance",
    "era3": "era3_imperial",
    "era4": "era4_modern",
}


# --------------------------------------------------------------------------- #
# combat_features
# --------------------------------------------------------------------------- #


def _province(
    owner: str,
    *,
    province_id: str,
    manpower: float = 40.0,
    production: float = 35.0,
    development: float = 45.0,
    terrain: str = "plains",
    fort_level: int = 0,
    is_colonial: bool = False,
) -> dict:
    """省份夹具。

    `province_id` 必须显式给出：`combat_features._province_id` 优先读
    `province["province_id"]` / `["id"]`，只在两者都缺失时回退到字典键。
    """

    return {
        "province_id": province_id,
        "owner_id": owner,
        "controller_id": owner,
        "manpower": manpower,
        "production": production,
        "development": development,
        "terrain": terrain,
        "fort_level": fort_level,
        "is_colonial": is_colonial,
        "core_ids": [owner],
    }


def test_province_aggregates_uses_province_module_constants() -> None:
    """核心省 ×1.15 / 占领省 ×0.45 必须与 backend.province 同源，不许各写一份。"""

    assert cf.CORE_MANPOWER_BONUS == pytest.approx(province_module.CORE_MANPOWER_BONUS)
    assert cf.OCCUPIED_MANPOWER_RATIO == pytest.approx(province_module.OCCUPIED_MANPOWER_RATIO)


def test_province_aggregates_core_vs_occupied() -> None:
    provinces = {
        "P1": _province("AAA", province_id="P1", manpower=50.0),
        "P2": _province("AAA", province_id="P2", manpower=30.0),
        "P3": _province("BBB", province_id="P3", manpower=40.0),
    }
    agg = cf.province_aggregates(provinces, "AAA", {"P2": "BBB"})

    # `core_manpower` = Σ manpower × (核心 ? 1.15 : 1.0) × (沦陷 ? 0.45 : 1.0)
    # 注意两个乘子**同时**作用于核心省：被占领的核心省是 1.15 × 0.45，不是 0.45。
    expected_core = (
        50.0 * cf.CORE_MANPOWER_BONUS
        + 30.0 * cf.CORE_MANPOWER_BONUS * cf.OCCUPIED_MANPOWER_RATIO
    )
    assert agg["core_manpower"] == pytest.approx(expected_core)
    assert agg["core_manpower"] == pytest.approx(73.025)
    # `manpower_total` 是未加权的原始总量。
    assert agg["manpower_total"] == pytest.approx(80.0)
    assert agg["occupied_ratio"] == pytest.approx(0.5)
    # 敌国省份不计入
    assert agg["province_count"] == pytest.approx(2.0)


def test_province_aggregates_non_core_gets_no_bonus() -> None:
    """非核心省不得拿 ×1.15 加成。"""

    provinces = {
        "P1": _province("AAA", province_id="P1", manpower=50.0),
        "P2": {**_province("AAA", province_id="P2", manpower=30.0), "core_ids": ["ZZZ"]},
    }
    agg = cf.province_aggregates(provinces, "AAA", None)
    assert agg["core_manpower"] == pytest.approx(50.0 * cf.CORE_MANPOWER_BONUS + 30.0)


def test_province_aggregates_empty_owner_is_zero_not_crash() -> None:
    agg = cf.province_aggregates({"P1": _province("AAA", province_id="P1")}, "ZZZ", None)
    assert agg["manpower_total"] == pytest.approx(0.0)
    assert agg["occupied_ratio"] == pytest.approx(0.0)
    assert agg["development_total"] == pytest.approx(0.0)


def test_province_aggregates_colonial_supply_separated() -> None:
    provinces = {
        "P1": _province("AAA", province_id="P1", production=40.0),
        "P2": _province("AAA", province_id="P2", production=60.0, is_colonial=True),
    }
    agg = cf.province_aggregates(provinces, "AAA", None)
    assert agg["colonial_supply"] > 0.0
    assert agg["production_total"] == pytest.approx(100.0)


def test_combat_feature_vector_key_order_and_finiteness() -> None:
    provinces = {
        "P1": _province("AAA", province_id="P1", manpower=50.0, development=60.0, terrain="mountains", fort_level=2),
        "P2": _province("BBB", province_id="P2", manpower=35.0, development=40.0, terrain="plains"),
    }
    agg_self = cf.province_aggregates(provinces, "AAA", None)
    agg_enemy = cf.province_aggregates(provinces, "BBB", None)

    vector = cf.combat_feature_vector(agg_self, agg_enemy, 1.5, 0.5)

    assert tuple(vector) == tuple(cf.COMBAT_V3_FEATURE_NAMES)
    assert len(vector) == len(cf.COMBAT_V3_FEATURE_NAMES)
    for name, value in vector.items():
        assert math.isfinite(float(value)), f"{name} 非有限值：{value}"


def test_combat_feature_vector_diff_sign() -> None:
    """己方更强 → `core_manpower_diff` 为正、两个份额比落在 (0.5, 1.0)。"""

    provinces = {
        "P1": _province("AAA", province_id="P1", manpower=80.0),
        "P2": _province("BBB", province_id="P2", manpower=20.0),
    }
    agg_self = cf.province_aggregates(provinces, "AAA", None)
    agg_enemy = cf.province_aggregates(provinces, "BBB", None)
    vector = cf.combat_feature_vector(agg_self, agg_enemy, 0.0, 0.0)
    assert vector["core_manpower_diff"] > 0.0
    # `manpower_ratio` 是「己方份额」而非倍数：己方更强 → 落在 (0.5, 1.0)。
    assert 0.5 < vector["manpower_ratio"] < 1.0
    # `cinc_ratio` 由 `aggregate_cinc` 复算（经 NCP 权重与缩放），与人力份额不同源，
    # 但方向必须一致。
    assert 0.5 < vector["cinc_ratio"] < 1.0
    assert vector["cinc_diff"] > 0.0


def test_lanchester_prior_is_monotonic() -> None:
    weak = cf.lanchester_prior(0.05, 0.20)
    even = cf.lanchester_prior(0.12, 0.12)
    strong = cf.lanchester_prior(0.20, 0.05)
    assert weak < even < strong
    assert 0.0 <= weak <= 1.0
    assert 0.0 <= strong <= 1.0
    assert even == pytest.approx(0.5, abs=1e-6)


# --------------------------------------------------------------------------- #
# bundle_v3
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era", ERAS)
def test_bundle_v3_exists_with_schema_3(era: str) -> None:
    path = ROOT / "models" / era / "bundle_v3.joblib"
    assert path.exists(), f"缺少 {path}"
    bundle = joblib.load(path)
    assert bundle.get("feature_schema_version") == 3
    assert bundle.get("model_bundle") == "v3"


@pytest.mark.parametrize("era", ERAS)
def test_bundle_v3_combat_feature_names_match_module(era: str) -> None:
    bundle = joblib.load(ROOT / "models" / era / "bundle_v3.joblib")
    assert tuple(bundle["combat_feature_names"]) == tuple(cf.COMBAT_V3_FEATURE_NAMES)


@pytest.mark.parametrize("era", ERAS)
def test_bundle_v3_has_quantiles_for_every_feature(era: str) -> None:
    """量纲守卫的前提：每个特征都必须有训练分位数。"""

    bundle = joblib.load(ROOT / "models" / era / "bundle_v3.joblib")
    quantiles = bundle.get("combat_feature_quantiles") or {}
    for name in cf.COMBAT_V3_FEATURE_NAMES:
        assert name in quantiles, f"{era} 缺 {name} 的训练分位数"
        entry = quantiles[name]
        assert "q01" in entry and "q99" in entry
        assert float(entry["q01"]) <= float(entry["q99"])


def test_only_era3_has_war_outcome_classifier() -> None:
    """标签语义（§6）：只有 era3 有真实战争胜负标签，其余必须是 Lanchester 先验。"""

    for era in ERAS:
        bundle = joblib.load(ROOT / "models" / era / "bundle_v3.joblib")
        metrics = json.loads((ROOT / "models" / era / "metrics.json").read_text(encoding="utf-8"))
        section = metrics.get("war_outcome_model_v3")
        assert section, f"{era} metrics.json 缺 war_outcome_model_v3"
        if era == "era3":
            assert bundle.get("war_outcome_model") is not None
            assert str(bundle.get("war_outcome_method")) == "rbf_svm_calibrated"
            assert section.get("method") == "rbf_svm_calibrated"
        else:
            assert bundle.get("war_outcome_model") is None, f"{era} 不应有战争结果分类器"
            assert str(bundle.get("war_outcome_method")) == "lanchester_prior"
            assert section.get("method") == "lanchester_prior"


@pytest.mark.parametrize("era", ERAS)
def test_ncp_weights_are_simplex(era: str) -> None:
    metrics = json.loads((ROOT / "models" / era / "metrics.json").read_text(encoding="utf-8"))
    weights = metrics["war_outcome_model_v3"]["ncp_weights"]["weights"]
    assert len(weights) == 6
    assert all(w >= 0.0 for w in weights)
    # metrics.json 以 6 位小数存储，容差按存储精度给。
    assert sum(weights) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("era", ERAS)
def test_military_reads_metrics_weights(era: str) -> None:
    metrics = json.loads((ROOT / "models" / era / "metrics.json").read_text(encoding="utf-8"))
    expected = tuple(metrics["war_outcome_model_v3"]["ncp_weights"]["weights"])
    military.clear_ncp_weights_cache()
    actual = tuple(military.ncp_weights(ERA_IDS[era]))
    # military 读的是 metrics.json 顶层 `ncp_weights` 段并重新归一化
    assert len(actual) == 6
    assert sum(actual) == pytest.approx(1.0, abs=1e-9)
    assert actual == pytest.approx(expected, abs=1e-5)


def test_metrics_top_level_ncp_weights_present() -> None:
    """`backend.military._metrics_weights` 读的是顶层 `ncp_weights` 段。"""

    for era in ERAS:
        metrics = json.loads((ROOT / "models" / era / "metrics.json").read_text(encoding="utf-8"))
        assert metrics.get("ncp_weights"), f"{era} metrics.json 缺顶层 ncp_weights"


# --------------------------------------------------------------------------- #
# 量纲回归（era2 旧模型死于此）
# --------------------------------------------------------------------------- #


def _runtime_typical_vector() -> dict[str, float]:
    """运行期典型输入：`predict_war_outcome(player_strength, enemy_strength)` 的标量中性模式。

    §6 的运行期入口只传两个国力标量，因此走 `combat_feature_vector(None, None,
    cinc_self=..., cinc_enemy=...)` 分支：省份派生维度取训练「中性行」的值（0），
    `manpower_ratio` / `cinc_ratio` 用国力份额近似。
    """

    return cf.combat_feature_vector(
        None, None, 0.0, 0.0, cinc_self=0.12, cinc_enemy=0.08
    )


@pytest.mark.parametrize("era", ERAS)
def test_runtime_inputs_fall_inside_training_quantiles(era: str) -> None:
    """运行期量纲必须落在训练 1%–99% 分位内。

    era2 旧模型的病根：训练用 `gdppc × pop`（1e7 量级），推理用 `cinc × (...)`
    （0.04 量级），标准化后 `strength_diff` 退化为常数，模型只靠 `ratio` 工作。
    """

    bundle = joblib.load(ROOT / "models" / era / "bundle_v3.joblib")
    quantiles = bundle["combat_feature_quantiles"]
    vector = _runtime_typical_vector()

    for name in cf.COMBAT_V3_FEATURE_NAMES:
        entry = quantiles[name]
        low, high = float(entry["q01"]), float(entry["q99"])
        value = float(vector[name])
        assert low <= value <= high, (
            f"{era}.{name}={value:.4g} 落在训练 1%–99% 分位 [{low:.4g}, {high:.4g}] 之外"
            "——训练/推理量纲不一致"
        )


@pytest.mark.parametrize("era", ERAS)
def test_runtime_ratio_uses_cinc_scale_not_gdp_scale(era: str) -> None:
    """运行期 `manpower_ratio` 必须落在 [0,1] 的份额区间，不得是 1e7 量级。"""

    vector = _runtime_typical_vector()
    assert 0.0 <= vector["manpower_ratio"] <= 1.0
    assert 0.0 <= vector["cinc_ratio"] <= 1.0
    assert vector["cinc_diff"] == pytest.approx(0.04, abs=1e-9)


#: 训练集中结构性恒为零的维度：历史面板没有属国 / 殖民地信息，
#: 这两维在训练矩阵里必为常数，**不能**作为「量纲退化」判据。
STRUCTURALLY_ZERO = frozenset(
    {"occupied_ratio_self", "occupied_ratio_enemy", "subject_troops_diff", "colonial_supply_diff"}
)


@pytest.mark.parametrize("era", ERAS)
def test_quantile_spread_is_not_degenerate(era: str) -> None:
    """承载信息的维度分位区间不得坍缩成一点（否则该维在线上退化为常数）。"""

    bundle = joblib.load(ROOT / "models" / era / "bundle_v3.joblib")
    quantiles = bundle["combat_feature_quantiles"]
    degenerate = [
        name
        for name in cf.COMBAT_V3_FEATURE_NAMES
        if name not in STRUCTURALLY_ZERO
        and abs(float(quantiles[name]["q99"]) - float(quantiles[name]["q01"])) < 1e-9
    ]
    assert not degenerate, f"{era} 这些特征在训练集中是常数：{degenerate}"


@pytest.mark.parametrize("era", ERAS)
def test_structurally_zero_features_are_documented(era: str) -> None:
    """结构性零维必须真的为零（防止「看起来有特征」的死特征被误当信号）。"""

    bundle = joblib.load(ROOT / "models" / era / "bundle_v3.joblib")
    quantiles = bundle["combat_feature_quantiles"]
    for name in STRUCTURALLY_ZERO:
        entry = quantiles[name]
        assert float(entry["q01"]) == pytest.approx(0.0, abs=1e-9), f"{era}.{name} q01"
        assert float(entry["q99"]) == pytest.approx(0.0, abs=1e-9), f"{era}.{name} q99"


# --------------------------------------------------------------------------- #
# predict_war_outcome
# --------------------------------------------------------------------------- #


def test_predict_war_outcome_v3_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v3")

    gateway = inference_module.ModelGateway("era3_imperial")
    assert gateway.fallback_mode is False
    assert gateway.metadata()["model_bundle"] == "v3"
    assert gateway.metadata()["feature_schema_version"] == 3
    result = gateway.predict_war_outcome(0.12, 0.08)
    assert result["method"] == "rbf_svm_calibrated"

    for era_id in ("era1_ancient", "era2_renaissance", "era4_modern"):
        other = inference_module.ModelGateway(era_id)
        assert other.fallback_mode is False
        assert other.metadata()["model_bundle"] == "v3"
        outcome = other.predict_war_outcome(0.12, 0.08)
        assert outcome["method"] == "lanchester_prior", (
            f"{era_id} 无真实战争标签，不得报 rbf_svm"
        )


def test_v3_monotonic_guard_never_lets_weak_side_win(monkeypatch: pytest.MonkeyPatch) -> None:
    """最小单调守卫：实力占优方胜率必须 > 0.5，弱势方 < 0.5。"""

    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v3")
    for era_id in ERA_IDS.values():
        gateway = inference_module.ModelGateway(era_id)
        stronger = gateway.predict_war_outcome(0.20, 0.05)
        weaker = gateway.predict_war_outcome(0.05, 0.20)
        even = gateway.predict_war_outcome(0.12, 0.12)
        assert stronger["attacker_win_rate"] >= 0.52, era_id
        assert weaker["attacker_win_rate"] <= 0.48, era_id
        assert even["attacker_win_rate"] == pytest.approx(0.5, abs=1e-6), era_id
        assert stronger["attacker_win_rate"] + stronger["defender_win_rate"] == pytest.approx(
            1.0, abs=1e-3
        )


def test_v1_remains_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHRONICLE_MODEL_BUNDLE", raising=False)
    gateway = inference_module.ModelGateway("era3_imperial")
    metadata = gateway.metadata()
    assert metadata["model_bundle"] == "v1"
    assert metadata["feature_schema_version"] == 1
    assert gateway.fallback_mode is False
    result = gateway.predict_war_outcome(0.12, 0.08)
    assert result["method"] == "rbf_svm"


def test_v2_still_selectable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v2")
    gateway = inference_module.ModelGateway("era3_imperial")
    metadata = gateway.metadata()
    assert metadata["model_bundle"] == "v2"
    assert metadata["feature_schema_version"] == 2


# --------------------------------------------------------------------------- #
# combat_power_v3
# --------------------------------------------------------------------------- #


def test_combat_power_v3_monotonic_in_manpower() -> None:
    weak = military.combat_power_v3(core_manpower=20.0)
    strong = military.combat_power_v3(core_manpower=80.0)
    assert weak < strong


def test_combat_power_v3_occupation_reduces_power() -> None:
    intact = military.combat_power_v3(core_manpower=60.0, occupied_ratio=0.0)
    occupied = military.combat_power_v3(core_manpower=60.0, occupied_ratio=0.6)
    assert occupied < intact


def test_combat_power_v3_subject_troops_increase_power() -> None:
    alone = military.combat_power_v3(core_manpower=60.0, subject_troops=0.0)
    helped = military.combat_power_v3(core_manpower=60.0, subject_troops=5.0)
    assert helped > alone


def test_combat_power_v3_is_finite_and_positive() -> None:
    value = military.combat_power_v3(
        core_manpower=0.0, occupied_ratio=1.0, terrain_factor=0.4, supply_index=0.0
    )
    assert math.isfinite(value)
    assert value > 0.0
