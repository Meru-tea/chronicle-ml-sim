"""风险通道语义 / 战争胜负可信度 / 宏回归可靠性 / 异常宽限 / AI 开战通道回归。

真实 bundle 直接经 :class:`ModelGateway` 加载；引擎测试用
:class:`backend.engine.SimulationEngine`，不经过 HTTP。
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine import SimulationEngine  # noqa: E402
from backend.inference import ModelGateway  # noqa: E402

CONFIG_DIR = ROOT / "backend" / "era_configs"
MODELS_ROOT = ROOT / "models"
ERA3 = "era3_imperial"


@lru_cache(maxsize=None)
def _gateway(short_era: str) -> ModelGateway:
    config = json.loads((CONFIG_DIR / f"{short_era}.json").read_text(encoding="utf-8"))
    gateway = ModelGateway(config["era_id"], config, models_root=MODELS_ROOT)
    assert gateway.fallback_mode is False, f"{short_era} 未加载真实 bundle：{gateway.load_error}"
    return gateway


def _state_sliders_neighbors(short_era: str) -> tuple[dict[str, Any], dict[str, float], list[dict[str, Any]]]:
    config = json.loads((CONFIG_DIR / f"{short_era}.json").read_text(encoding="utf-8"))
    state = dict(config["initial_state"])
    sliders = {
        str(item["key"]): float(item.get("default", 50.0))
        for item in config["sliders"]
    }
    neighbors = [
        {
            "code": str(item["code"]),
            "relation": float(item.get("initial_relation", 0.0)),
            "cinc": float(item.get("cinc", 0.05)),
        }
        for item in config["neighbors"]
    ]
    return state, sliders, neighbors


@pytest.mark.parametrize(
    ("short_era", "onset_source", "crisis_source"),
    [
        ("era3", "model", "model"),
        ("era1", "rules", "model"),
        ("era2", "rules", "model"),
        ("era4", "rules", "model"),
    ],
)
def test_risk_channel_sources(
    short_era: str, onset_source: str, crisis_source: str
) -> None:
    gateway = _gateway(short_era)
    state, sliders, neighbors = _state_sliders_neighbors(short_era)
    channels = gateway.predict_risk_channels(state, sliders, neighbors)
    assert set(channels) == {"war_onset", "crisis"}
    for name in ("war_onset", "crisis"):
        assert set(channels[name]) == {"probability", "label", "source"}
        assert 0.0 <= float(channels[name]["probability"]) <= 1.0
    assert channels["war_onset"]["source"] == onset_source
    assert channels["crisis"]["source"] == crisis_source


def test_batched_war_risk_matches_legacy_probabilities() -> None:
    gateway = _gateway("era3")
    state, sliders, neighbors = _state_sliders_neighbors("era3")
    target = neighbors[0]
    bilateral, global_risk = gateway.predict_war_risk_pair(
        state, sliders, neighbors, target
    )
    legacy_bilateral = gateway.predict_war_risk(
        state, sliders, [target], target=target
    )["probability"]
    legacy_global = gateway.predict_war_risk(
        state, sliders, neighbors, target=target
    )["probability"]
    assert bilateral == pytest.approx(legacy_bilateral, abs=1e-3)
    assert global_risk == pytest.approx(legacy_global, abs=1e-3)


def test_war_outcome_trust_and_untrusted_prior() -> None:
    assert _gateway("era3").war_outcome_trusted is True
    for short_era in ("era1", "era2", "era4"):
        gateway = _gateway(short_era)
        assert gateway.war_outcome_trusted is False
        outcome = gateway.predict_war_outcome(0.1, 0.2)
        assert outcome["method"] == "rbf_svm"
        assert outcome["method_detail"] == "untrusted_label_prior"
        assert outcome["svm_used"] is False
        assert gateway.metadata()["war_outcome_trusted"] is False


def test_trusted_era3_uses_fused_rbf_svm() -> None:
    gateway = _gateway("era3")
    outcome = gateway.predict_war_outcome(0.1, 0.2)
    assert outcome["svm_used"] is True
    assert outcome["method_detail"] == "rbf_svm_fused"


def test_macro_reliability_flags_negative_r2() -> None:
    era3 = _gateway("era3")
    assert era3.macro_reliability == {
        "economy": True,
        "military": False,
        "society": False,
        "diplomacy": False,
    }
    # era1 经济/军事/外交测试集 R² 为负，只有社会指标为正。
    era1 = _gateway("era1")
    assert era1.macro_reliability["economy"] is False
    assert era1.macro_reliability["military"] is False
    assert era1.macro_reliability["diplomacy"] is False
    assert era1.macro_reliability["society"] is True


def test_predict_macro_step_zeroes_unreliable_metrics() -> None:
    gateway = _gateway("era3")
    state, sliders, neighbors = _state_sliders_neighbors("era3")
    deltas = gateway.predict_macro_step(state, sliders, neighbors)
    assert set(deltas) == {"economy", "military", "society", "diplomacy"}
    for metric, reliable in gateway.macro_reliability.items():
        if not reliable:
            assert deltas[metric] == 0.0
    assert gateway.metadata()["macro_reliability"] == gateway.macro_reliability


def test_optional_calibrator_is_applied_without_being_required() -> None:
    gateway = _gateway("era1")
    assert gateway.metadata()["war_risk_calibrated"] is True
    assert gateway.metadata()["stacking_calibrated"] is True

    class _Calibrator:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.array([0.9 for _ in X], dtype=float)

    bundle = gateway.bundle
    assert bundle is not None
    original_calibrator = bundle.get("war_risk_calibrator")
    original_stacking = bundle.pop("stacking_calibrator", None)
    bundle["war_risk_calibrator"] = _Calibrator()
    bundle["war_outcome_trusted"] = True
    try:
        assert gateway._apply_calibrator("war_risk_calibrator", 0.1) == pytest.approx(0.9)
        assert gateway.metadata()["war_risk_calibrated"] is True
        assert gateway.risk_threshold(0.68) == pytest.approx(0.9)
        # 无 stacking_calibrator 时阈值原样返回；有校准器时按单调映射处理。
        assert gateway.risk_threshold(0.62, "stacking") == pytest.approx(0.62)
        # bundle 显式键优先于 metrics（era1 指标本应判 False）。
        assert gateway.war_outcome_trusted is True
        state, sliders, neighbors = _state_sliders_neighbors("era1")
        risk = gateway.predict_war_risk(state, sliders, neighbors)
        assert risk["calibrated"] is True
        assert risk["probability"] == pytest.approx(0.9)
        expected_logit = np.log(0.9 / 0.1)
        assert risk["logit"] == pytest.approx(expected_logit, abs=1e-3)
        assert risk["raw_logit"] != pytest.approx(risk["logit"])
    finally:
        if original_calibrator is None:
            bundle.pop("war_risk_calibrator", None)
        else:
            bundle["war_risk_calibrator"] = original_calibrator
        if original_stacking is not None:
            bundle["stacking_calibrator"] = original_stacking
        bundle.pop("war_outcome_trusted", None)


def test_era3_anomaly_grace_only_after_first_turn() -> None:
    engine = SimulationEngine()
    engine.start_era(ERA3)
    # 因果 MID 特征重训后，1905 初始状态不再落在 GMM 5% 尾部；本测试只验证
    # “首回合豁免 / 次回合惩罚”的计账，因此显式把 GMM 阈值抬到当前状态之上。
    gateway = engine.state.gateway
    original_threshold = float(gateway.bundle["gmm_threshold"])
    gateway.bundle["gmm_threshold"] = original_threshold + 5.0
    try:
        preview = engine.preview_turn(ERA3, {})
        assert preview["is_anomaly"] is True
        assert preview["anomaly_penalty_applied"] is False
        assert preview["risk_channels"]["war_onset"]["source"] == "model"

        first = engine.next_turn({}, None)
        assert first["current_turn"] == 2
        assert first["is_anomaly"] is True
        assert first["anomaly_penalty_applied"] is False
        assert any("豁免" in note for note in first["turn_summary"])

        second = engine.next_turn({}, None)
        assert second["is_anomaly"] is True
        assert second["anomaly_penalty_applied"] is True
    finally:
        gateway.bundle["gmm_threshold"] = original_threshold


def test_xray_exposes_risk_channels_trust_and_macro_reliability() -> None:
    engine = SimulationEngine()
    engine.start_era(ERA3)
    xray = engine.get_xray()
    assert set(xray["risk_channels"]) == {"war_onset", "crisis"}
    assert xray["risk_channels"]["war_onset"]["source"] == "model"
    assert xray["risk_channels"]["crisis"]["source"] == "model"
    assert xray["war_outcome_trusted"] is True
    assert xray["macro_reliability"]["economy"] is True
    assert xray["model_status"]["war_outcome_trusted"] is True
    assert xray["model_status"]["macro_reliability"] == xray["macro_reliability"]


def test_engine_maps_war_threshold_through_calibrator() -> None:
    engine = SimulationEngine()
    engine.start_era(ERA3)
    state = engine.state
    assert state is not None
    gateway = state.gateway
    assert gateway.risk_semantics == "war_onset"

    class _SqrtCalibrator:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.sqrt(np.asarray(X, dtype=float).reshape(-1))

    bundle = gateway.bundle
    assert bundle is not None
    bundle["war_risk_calibrator"] = _SqrtCalibrator()
    calibrated_threshold = gateway.risk_threshold(0.68)
    assert calibrated_threshold == pytest.approx(float(np.sqrt(0.68)))
    assert calibrated_threshold > 0.68

    # 其余邻国同盟化，只留 GBR 一个候选；风险 0.75 高于历史 0.68 但低于校准阈值。
    for neighbor in state.neighbors:
        neighbor["status"] = "allied"
    britain = next(n for n in state.neighbors if n["code"] == "GBR")
    britain["status"] = "active"
    britain["relation"] = -60.0
    britain["truce_until_turn"] = 0
    britain["war_risk"] = 0.001
    britain["war_onset_risk"] = 0.75
    state.current_turn = 3

    truce_backup = SimulationEngine._stash_player_truce(state)
    try:
        prediction = gateway.predict_cabinet_and_stacking(
            state.metrics, state.sliders, state.neighbors
        )
        summary: list[str] = []
        first: list[dict[str, Any]] = []
        engine._run_ai_neighbors(state, prediction, summary, first)
        assert not [item for item in first if item.get("kind") == "war"]

        britain["war_onset_risk"] = 0.95
        second: list[dict[str, Any]] = []
        engine._run_ai_neighbors(state, prediction, summary, second)
        assert [item for item in second if item.get("kind") == "war"]
    finally:
        bundle.pop("war_risk_calibrator", None)
        SimulationEngine._restore_player_truce(state, truce_backup)


def test_ai_declaration_reads_war_onset_risk_not_legacy_war_risk() -> None:
    engine = SimulationEngine()
    engine.start_era("era1_ancient")
    state = engine.state
    assert state is not None
    # 其余邻国全部同盟化，隔离出斯巴达一个候选；legacy war_risk 故意压到 0.001。
    for neighbor in state.neighbors:
        neighbor["status"] = "allied"
    sparta = next(n for n in state.neighbors if n["code"] == "SPA")
    sparta["status"] = "active"
    sparta["relation"] = -80.0
    sparta["truce_until_turn"] = 0
    sparta["war_risk"] = 0.001
    sparta["war_onset_risk"] = 0.99
    state.current_turn = 3

    # era1 开局玩家本体有合成互不侵犯停战；AI 宣战路径不自动清除，先临时清零。
    truce_backup = SimulationEngine._stash_player_truce(state)
    try:
        prediction = state.gateway.predict_cabinet_and_stacking(
            state.metrics, state.sliders, state.neighbors
        )
        summary: list[str] = []
        dispatches: list[dict[str, Any]] = []
        engine._run_ai_neighbors(state, prediction, summary, dispatches)
    finally:
        SimulationEngine._restore_player_truce(state, truce_backup)

    war_dispatches = [item for item in dispatches if item.get("kind") == "war"]
    assert any(item.get("actor_code") == "SPA" for item in war_dispatches), dispatches
    assert sparta["status"] == "at_war"
