"""Stage 4 后半程：四时代 ``bundle_v2.joblib`` 契约 + ``ModelGateway`` v1|v2 灰度切换。

覆盖：
1. 四时代 v2 bundle 存在、含全部 ``REQUIRED_BUNDLE_KEYS``、``feature_schema_version=2``
   且 ``feature_names`` 尾部含 4 个玩法特征；
2. GMM 阈值按留出分布分位数重标定，异常率严格落在 3%–8%；
3. ``ModelGateway`` 在 ``v1`` / ``v2`` 间切换（env 覆盖 + config 指定），v2 模式下
   ``predict_preview`` / ``predict_war_risk`` / ``predict_macro`` / ``predict_xray``
   对完整 v2 特征与仅 v1 特征均稳定返回有限数值，``fallback_mode is False``；
4. v2 bundle 缺失或损坏时自动安全回退 v1（绝不抛错）；
5. ``CHRONICLE_MODEL_BUNDLE=v2`` 下四时代经 ``SimulationEngine`` 完整开局 + 推演回合。
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.engine import SimulationEngine  # noqa: E402
from backend.inference import (  # noqa: E402
    REQUIRED_BUNDLE_KEYS,
    V2_EXTRA_FEATURES,
    ModelGateway,
)

ERA_IDS = ("era1_ancient", "era2_renaissance", "era3_imperial", "era4_modern")
SHORT_DIRS = {
    "era1_ancient": "era1",
    "era2_renaissance": "era2",
    "era3_imperial": "era3",
    "era4_modern": "era4",
}
MODELS_ROOT = _REPO_ROOT / "models"
CONFIG_DIR = _REPO_ROOT / "backend" / "era_configs"
GMM_RATE_RANGE = (0.03, 0.08)


def _bundle_v2_path(era_id: str) -> Path:
    return MODELS_ROOT / SHORT_DIRS[era_id] / "bundle_v2.joblib"


def _era_config(era_id: str) -> dict[str, Any]:
    return json.loads((CONFIG_DIR / f"{SHORT_DIRS[era_id]}.json").read_text(encoding="utf-8"))


def _context(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float], list[dict[str, Any]]]:
    state = dict(config["initial_state"])
    sliders = {str(item["key"]): float(item.get("default", 50.0)) for item in config["sliders"]}
    neighbors = [
        {
            "code": str(item["code"]),
            "relation": float(item.get("initial_relation", 0.0)),
            "cinc": float(item.get("cinc", 0.05)),
        }
        for item in config["neighbors"]
    ]
    return state, sliders, neighbors


def _assert_finite(value: Any, label: str) -> None:
    assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{label} 非数值：{value!r}"
    assert math.isfinite(float(value)), f"{label} 非有限值：{value!r}"


# --------------------------------------------------------------------------- 1
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_bundle_v2_exists_with_full_contract(era_id: str) -> None:
    path = _bundle_v2_path(era_id)
    assert path.exists(), f"缺少 {path}，请先运行 python -m ml_pipeline.train_v2"

    bundle = joblib.load(path)
    assert isinstance(bundle, dict)
    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    assert not missing, f"{era_id} bundle_v2 缺少契约键：{missing}"
    assert bundle["era_id"] == era_id
    assert bundle["model_bundle"] == "v2"
    assert bundle["feature_schema_version"] == 2

    feature_names = [str(name) for name in bundle["feature_names"]]
    for name in V2_EXTRA_FEATURES:
        assert name in feature_names, f"{era_id} 缺少 v2 特征 {name}"
    assert list(bundle["v2_extra_features"]) == list(V2_EXTRA_FEATURES)
    # v1 特征在前、v2 四维追加在后，保证 LDA / CART 既有可解释路径不受影响
    base_names = [str(name) for name in bundle["base_feature_names"]]
    assert feature_names[: len(base_names)] == base_names
    assert feature_names[len(base_names) :] == list(V2_EXTRA_FEATURES)
    assert bundle["scaler"].n_features_in_ == len(feature_names)

    # 十类模型必须真实可用，战局模型仍为 2 列 [diff, ratio] RBF SVC
    assert set(bundle["cabinet_models"]) == {
        "linear_minister",
        "tree_minister",
        "svm_minister",
        "neural_minister",
    }
    assert set(bundle["macro_regressor"]) == {"economy", "military", "society", "diplomacy"}
    outcome = bundle["war_outcome_model"]
    assert outcome.named_steps["clf"].kernel == "rbf"
    assert outcome.named_steps["clf"].n_features_in_ == 2
    assert bundle["knn_reference"], "knn_reference 不能为空"
    assert set(bundle["knn_reference"][0]["features"]) >= set(V2_EXTRA_FEATURES)
    assert bundle["feature_importances"]

    for name, default in bundle["v2_feature_defaults"].items():
        report = bundle["v2_feature_report"][name]
        assert report["min"] <= default <= report["max"], f"{era_id}/{name} 缺省值落在观测区间外"


# --------------------------------------------------------------------------- 2
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_bundle_v2_gmm_calibration_in_target_range(era_id: str) -> None:
    bundle = joblib.load(_bundle_v2_path(era_id))
    calibration = bundle["gmm_calibration"]
    low, high = GMM_RATE_RANGE
    rate = float(calibration["anomaly_rate"])
    percentile = float(calibration["percentile"])
    assert low <= rate <= high, f"{era_id} GMM 异常率 {rate} 越界 [{low}, {high}]"
    assert low * 100 <= percentile <= high * 100, f"{era_id} 校准分位点 {percentile} 越界"
    assert math.isfinite(float(bundle["gmm_threshold"]))
    assert calibration["holdout_rows"] > 0
    assert 0.0 <= float(calibration["train_anomaly_rate"]) <= 0.20


# --------------------------------------------------------------------------- 3
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_gateway_switches_between_v1_and_v2(era_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _era_config(era_id)

    monkeypatch.delenv("CHRONICLE_MODEL_BUNDLE", raising=False)
    baseline = ModelGateway(era_id, config)
    assert baseline.fallback_mode is False
    assert baseline.metadata()["model_bundle"] == "v1"
    assert baseline.metadata()["feature_schema_version"] == 1
    assert baseline.bundle_path.name == "bundle.joblib"
    assert baseline.v2_extra_feature_names == []

    # 环境变量覆盖
    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v2")
    upgraded = ModelGateway(era_id, config)
    assert upgraded.fallback_mode is False
    assert upgraded.metadata()["model_bundle"] == "v2"
    assert upgraded.metadata()["feature_schema_version"] == 2
    assert upgraded.bundle_path.name == "bundle_v2.joblib"
    assert set(upgraded.v2_extra_feature_names) == set(V2_EXTRA_FEATURES)

    # era_config 指定（env 优先，清空后回落到 config）
    monkeypatch.delenv("CHRONICLE_MODEL_BUNDLE", raising=False)
    configured = ModelGateway(era_id, {**config, "model_bundle": "v2"})
    assert configured.metadata()["model_bundle"] == "v2"

    # env 显式回切 v1 也必须立刻生效
    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v1")
    reverted = ModelGateway(era_id, {**config, "model_bundle": "v2"})
    assert reverted.metadata()["model_bundle"] == "v1"
    assert reverted.metadata()["feature_schema_version"] == 1


# --------------------------------------------------------------------------- 3b
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_v2_gateway_predictions_with_full_and_v1_only_features(
    era_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v2")
    config = _era_config(era_id)
    gateway = ModelGateway(era_id, config)
    assert gateway.fallback_mode is False
    assert gateway.model_status == "trained"

    v1_state, sliders, neighbors = _context(config)
    full_state = dict(v1_state)
    full_state.update(
        {"stability": -1.2, "reputation": 32.0, "technology": 68.0, "manpower_ratio": 0.72}
    )

    for label, state in (("v1-only", v1_state), ("full-v2", full_state)):
        preview = gateway.predict_preview(state, sliders, neighbors)
        _assert_finite(preview["stacking_consensus"]["war_risk"], f"{label} stacking")
        assert 0.0 <= float(preview["stacking_consensus"]["war_risk"]) <= 1.0
        assert set(preview["cabinet_predictions"]) == {
            "linear_minister",
            "tree_minister",
            "svm_minister",
            "neural_minister",
        }
        for key, item in preview["cabinet_predictions"].items():
            _assert_finite(item["war_risk"], f"{label} cabinet/{key}")
        _assert_finite(preview["gmm_anomaly_score"], f"{label} gmm")
        _assert_finite(preview["bayes_crisis_prob"], f"{label} bayes")
        assert isinstance(preview["is_anomaly"], bool)

        macro = gateway.predict_macro(state, sliders, neighbors)
        assert set(macro) == {"economy", "military", "society", "diplomacy"}
        for metric, value in macro.items():
            _assert_finite(value, f"{label} macro/{metric}")

        risk = gateway.predict_war_risk(state, sliders, neighbors, target=neighbors[0])
        assert risk["method"] == "logistic_regression"
        _assert_finite(risk["probability"], f"{label} war_risk")
        assert risk["attributions"] and risk["coefficients"]
        for name in gateway.v2_extra_feature_names:
            assert name in risk["coefficients"]

        xray = gateway.predict_xray(state, sliders, neighbors)
        _assert_finite(xray["lda_projection"]["x"], f"{label} lda.x")
        _assert_finite(xray["lda_projection"]["y"], f"{label} lda.y")
        assert xray["lda_projection"]["boundary_status"] in {"safe", "crisis"}
        assert xray["cart_path"], "CART 必须遍历真实树路径"
        assert len(xray["knn_matches"]) == 3
        assert xray["feature_importances"]

        lda_scalar = gateway.predict_lda_scalar(state, sliders, neighbors)
        _assert_finite(lda_scalar, f"{label} lda scalar")

        clusters = gateway.get_cluster_assignments(state, sliders, neighbors)
        assert clusters, f"{label} 缺少 cluster_assignments"
        for code, item in clusters.items():
            assert isinstance(item["cluster_id"], int)
            _assert_finite(item["svm_win_rate"], f"{label} cluster/{code}")
            _assert_finite(item["gmm_score"], f"{label} cluster/{code} gmm")

    outcome = gateway.predict_war_outcome(0.22, 0.11)
    assert outcome["method"] == "rbf_svm"
    assert 0.0 <= float(outcome["attacker_win_rate"]) <= 1.0

    # 缺省值必须与训练分布中性中心一致
    defaults = {
        "stability": 0.0,
        "reputation": 50.0,
        "technology": 50.0,
        "manpower_ratio": 0.5,
    }
    vector = gateway._vector(gateway._feature_dict(v1_state, sliders, neighbors))
    for name, default in defaults.items():
        index = gateway.feature_names.index(name)
        assert vector[0][index] == pytest.approx(default)


# --------------------------------------------------------------------------- 4
def test_missing_or_corrupt_v2_bundle_falls_back_to_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    era_id = "era1_ancient"
    config = _era_config(era_id)
    models_root = tmp_path / "models"
    target = models_root / "era1"
    target.mkdir(parents=True)
    source = MODELS_ROOT / "era1"
    shutil.copy2(source / "bundle.joblib", target / "bundle.joblib")
    shutil.copy2(source / "metrics.json", target / "metrics.json")

    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v2")

    # v2 缺失：安全回退 v1，应用不崩
    missing = ModelGateway(era_id, config, models_root=models_root)
    assert missing.fallback_mode is False
    assert missing.model_status == "trained"
    assert missing.metadata()["model_bundle"] == "v1"
    assert missing.metadata()["feature_schema_version"] == 1
    assert missing.bundle_path.name == "bundle.joblib"
    assert missing.metadata()["bundle_selection_note"]
    state, sliders, neighbors = _context(config)
    _assert_finite(missing.predict_macro(state, sliders, neighbors)["economy"], "fallback macro")

    # v2 损坏：仍回退 v1
    (target / "bundle_v2.joblib").write_bytes(b"not-a-joblib-bundle")
    corrupt = ModelGateway(era_id, config, models_root=models_root)
    assert corrupt.fallback_mode is False
    assert corrupt.metadata()["model_bundle"] == "v1"
    assert corrupt.bundle_path.name == "bundle.joblib"
    assert corrupt.load_error is None
    risk = corrupt.predict_war_risk(state, sliders, neighbors)
    _assert_finite(risk["probability"], "corrupt-fallback war risk")


# --------------------------------------------------------------------------- 4b
@pytest.mark.parametrize("era_id", ERA_IDS)
def test_engine_full_opening_and_turns_under_v2(
    era_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHRONICLE_MODEL_BUNDLE", "v2")
    engine = SimulationEngine()
    start = engine.start_era(era_id)
    assert start["model_status"]["model_bundle"] == "v2"
    assert start["model_status"]["feature_schema_version"] == 2
    assert start["model_status"]["fallback_mode"] is False
    assert start["model_status"]["model_status"] == "trained"

    defaults = {
        str(item["key"]): float(item.get("default", 50.0))
        for item in start["era_meta"]["slider_defs"]
    }
    turns_played = 0
    for _ in range(4):
        state = engine.state
        assert state is not None
        active = state.active_event
        option_id = None
        if active and active.get("options"):
            option_id = str(active["options"][0]["id"])
        result = engine.next_turn(defaults, option_id)
        turns_played += 1
        assert result["model_status"]["model_bundle"] == "v2"
        assert result["model_status"]["fallback_mode"] is False
        for metric, value in result["state_metrics"].items():
            _assert_finite(value, f"{era_id} turn metric {metric}")
        assert result["map_states"], "回合结束后 map_states 不能为空"
        if result["is_game_over"]:
            break

    assert turns_played >= 1
    xray = engine.get_xray()
    _assert_finite(xray["lda_projection"]["x"], f"{era_id} engine xray lda")
    assert xray["model_status"]["model_bundle"] == "v2"
    guide = engine.get_models_guide()
    assert guide["model_status"][era_id]["model_bundle"] == "v2"
