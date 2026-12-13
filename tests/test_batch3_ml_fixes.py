"""第 3 批回归：ML 推理一致性、可解释性纠偏与训练产物同步。

覆盖：
1. ``ModelGateway._load()`` 单调降级（v1/v2 损坏绝不升级到 v3）；
2. CART 负阈值保留负号，``cart_is_crisis`` 与 ``badge_cart`` 同源；
3. ``GameState.ml_state()`` 透传 v2 玩法特征；
4. X-Ray 复用加载期预计算的 LDA 投影缓存并透出 ``macro_reliability``；
5. 邻国战力不再被玩家 ``military`` 污染。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.engine import GameState, SimulationEngine
from backend.inference import REQUIRED_BUNDLE_KEYS, ModelGateway

ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = ROOT / "models"
CONFIG_DIR = ROOT / "backend" / "era_configs"


def _era_config(short_era: str = "era1") -> dict[str, Any]:
    return json.loads((CONFIG_DIR / f"{short_era}.json").read_text(encoding="utf-8"))


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# 1. 单调降级
# ---------------------------------------------------------------------------
def _make_broken(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"this is not a joblib bundle")


def test_load_v2_never_upgrades_to_v3_when_v2_corrupt(tmp_path: Path) -> None:
    _copy(MODELS_ROOT / "era1" / "bundle.joblib", tmp_path / "era1" / "bundle.joblib")
    _make_broken(tmp_path / "era1" / "bundle_v2.joblib")
    _copy(MODELS_ROOT / "era1" / "bundle_v3.joblib", tmp_path / "era1" / "bundle_v3.joblib")

    config = _era_config("era1")
    config["model_bundle"] = "v2"
    gateway = ModelGateway(config["era_id"], config, models_root=tmp_path)

    # 旧实现会在 v2 损坏后继续尝试 v3；单调链要求只允许 v2 → v1。
    assert gateway.model_bundle == "v1"
    assert gateway.fallback_mode is False
    assert gateway.bundle_path.name == "bundle.joblib"


def test_load_v1_never_upgrades_to_any_higher_bundle(tmp_path: Path) -> None:
    # 故意只放 v2/v3，不放 v1：请求 v1 时必须诚实降级，不得偷用 v3。
    _copy(MODELS_ROOT / "era1" / "bundle_v2.joblib", tmp_path / "era1" / "bundle_v2.joblib")
    _copy(MODELS_ROOT / "era1" / "bundle_v3.joblib", tmp_path / "era1" / "bundle_v3.joblib")

    config = _era_config("era1")
    config["model_bundle"] = "v1"
    gateway = ModelGateway(config["era_id"], config, models_root=tmp_path)

    assert gateway.fallback_mode is True
    assert gateway.bundle is None
    assert gateway.model_status == "untrained"


def test_load_v3_monotonically_falls_back_to_v2(tmp_path: Path) -> None:
    _copy(MODELS_ROOT / "era1" / "bundle.joblib", tmp_path / "era1" / "bundle.joblib")
    _copy(MODELS_ROOT / "era1" / "bundle_v2.joblib", tmp_path / "era1" / "bundle_v2.joblib")
    _make_broken(tmp_path / "era1" / "bundle_v3.joblib")

    config = _era_config("era1")
    config["model_bundle"] = "v3"
    gateway = ModelGateway(config["era_id"], config, models_root=tmp_path)

    assert gateway.model_bundle == "v2"
    assert gateway.fallback_mode is False
    assert gateway.bundle_path.name == "bundle_v2.joblib"


def test_load_v3_accepts_valid_v3_bundle(tmp_path: Path) -> None:
    _copy(MODELS_ROOT / "era1" / "bundle.joblib", tmp_path / "era1" / "bundle.joblib")
    _copy(MODELS_ROOT / "era1" / "bundle_v3.joblib", tmp_path / "era1" / "bundle_v3.joblib")

    config = _era_config("era1")
    config["model_bundle"] = "v3"
    gateway = ModelGateway(config["era_id"], config, models_root=tmp_path)

    assert gateway.model_bundle == "v3"
    assert gateway.bundle_path.name == "bundle_v3.joblib"


# ---------------------------------------------------------------------------
# 2. CART 负阈值 + cart_is_crisis / badge_cart 一致
# ---------------------------------------------------------------------------
def _negative_threshold_bundle(tmp_path: Path) -> dict[str, Any]:
    scaler = StandardScaler()
    scaler.mean_ = np.array([0.0])
    scaler.scale_ = np.array([10.0])
    scaler.var_ = np.array([100.0])
    scaler.n_features_in_ = 1
    tree = DecisionTreeClassifier(random_state=0, max_depth=1).fit(
        np.array([[-2.0], [-1.5], [-0.5], [0.5]]),
        np.array([1, 1, 0, 0]),
    )
    bundle: dict[str, Any] = {key: None for key in REQUIRED_BUNDLE_KEYS}
    bundle.update(
        {
            "era_id": "era1_ancient",
            "feature_names": ["military"],
            "scaler": scaler,
            "cart_model": tree,
            "feature_importances": {"military": 1.0},
            "model_bundle": "v1",
            "feature_schema_version": 1,
        }
    )
    path = tmp_path / "era1" / "bundle.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return bundle


def test_cart_negative_threshold_keeps_minus_sign(tmp_path: Path) -> None:
    _negative_threshold_bundle(tmp_path)
    config = _era_config("era1")
    gateway = ModelGateway(config["era_id"], config, models_root=tmp_path)

    verdict, path, leaf_class, is_crisis = gateway._cart_verdict(
        np.array([[-2.0]]), {"military": -20.0}
    )

    assert path, "CART 必须给出决策路径"
    threshold = float(path[0]["threshold"])
    assert threshold < 0.0, f"负阈值被取了绝对值：{threshold}"
    assert f"{threshold}" in verdict
    assert abs(threshold) != pytest.approx(threshold)
    assert leaf_class == "1"
    assert is_crisis is True


def test_cart_is_crisis_drives_badge_cart(tmp_path: Path) -> None:
    _negative_threshold_bundle(tmp_path)
    config = _era_config("era1")
    gateway = ModelGateway(config["era_id"], config, models_root=tmp_path)
    _, _, leaf_class, is_crisis = gateway._cart_verdict(
        np.array([[-2.0]]), {"military": -20.0}
    )
    assert is_crisis is True
    assert leaf_class == "1"

    def _evaluate(crisis: bool) -> bool:
        class _FakeGateway:
            def get_xray_payload(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                return {
                    "cart_is_crisis": crisis,
                    "cart_leaf_class": "1" if crisis else "0",
                    "stacking_consensus": {"war_risk": 0.2},
                    "is_anomaly": False,
                    "war_risk": 0.2,
                    "lda_projection": {"boundary_status": "safe"},
                    "knn_matches": [{"country": "x"}],
                    "cabinet_predictions": {},
                    "bayes_crisis_prob": 0.1,
                }

            def get_cluster_assignments(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                return {"PLAYER": {"cluster_id": 1, "svm_win_rate": 0.7}}

        engine = SimulationEngine()
        engine.state = SimpleNamespace(
            metrics={},
            sliders={},
            neighbors=[],
            ml_state=lambda: {},
            gateway=_FakeGateway(),
            config={
                "player_country": "PLAYER",
                "ml_badges": [{"id": "badge_cart", "label": "CART"}],
            },
        )
        badges = engine._evaluate_badges(engine.state)
        return bool(badges[0]["unlocked"])

    assert _evaluate(True) is False
    assert _evaluate(False) is True


# ---------------------------------------------------------------------------
# 3. GameState.ml_state
# ---------------------------------------------------------------------------
def test_ml_state_exposes_v2_features() -> None:
    state = GameState(
        era_id="era3_imperial",
        config={"player_country": "PLY"},
        gateway=None,  # type: ignore[arg-type]
        current_turn=1,
        year=1900,
        metrics={"economy": 61.0, "military": 55.0, "society": 58.0, "diplomacy": 52.0},
        sliders={},
        budget_limit=60.0,
        diplomacy_points=3,
        neighbors=[],
    )
    state.stability = 1.25
    state.reputation = 66.0
    state.countries["PLY"] = {
        "technology": 73.0,
        "standing_army": 30.0,
        "manpower_pool": 60.0,
    }

    payload = state.ml_state()

    for key in ("stability", "reputation", "technology", "manpower_ratio"):
        assert key in payload
    assert payload["economy"] == pytest.approx(61.0)
    assert payload["stability"] == pytest.approx(1.25)
    assert payload["reputation"] == pytest.approx(66.0)
    assert payload["technology"] == pytest.approx(73.0)
    assert payload["manpower_ratio"] == pytest.approx(0.5)


def test_ml_state_defaults_when_country_fields_missing() -> None:
    state = GameState(
        era_id="era1_ancient",
        config={"player_country": "PLY"},
        gateway=None,  # type: ignore[arg-type]
        current_turn=1,
        year=-400,
        metrics={"economy": 50.0, "military": 50.0, "society": 50.0, "diplomacy": 50.0},
        sliders={},
        budget_limit=60.0,
        diplomacy_points=3,
        neighbors=[],
    )
    payload = state.ml_state()
    assert payload["technology"] == pytest.approx(50.0)
    assert payload["manpower_ratio"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4. X-Ray LDA 缓存 + macro_reliability
# ---------------------------------------------------------------------------
def _real_gateway(short_era: str = "era3") -> tuple[ModelGateway, dict[str, Any]]:
    config = json.loads((CONFIG_DIR / f"{short_era}.json").read_text(encoding="utf-8"))
    gateway = ModelGateway(config["era_id"], config, models_root=MODELS_ROOT)
    assert gateway.fallback_mode is False, gateway.load_error
    return gateway, config


def test_xray_reuses_precomputed_lda_projection_cache() -> None:
    gateway, config = _real_gateway("era3")
    cache = gateway._xray_projection_cache
    assert cache is not None
    assert cache["safe_points"] or cache["crisis_points"]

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

    payload = gateway.get_xray_payload(state, sliders, neighbors)

    # 缓存对象在请求期间未被重建；散点直接复用加载期预计算坐标。
    assert gateway._xray_projection_cache is cache
    projection = payload["lda_projection"]
    assert projection["safe_points"] == cache["safe_points"]
    assert projection["crisis_points"] == cache["crisis_points"]
    assert "macro_reliability" in payload
    reliability = payload["macro_reliability"]
    assert set(reliability) == {"economy", "military", "society", "diplomacy"}


# ---------------------------------------------------------------------------
# 5. 敌军战力不被玩家 military 污染
# ---------------------------------------------------------------------------
def test_cluster_enemy_strength_uses_neighbor_military() -> None:
    gateway, config = _real_gateway("era3")
    state = dict(config["initial_state"])
    state["military"] = 50.0
    sliders = {
        str(item["key"]): float(item.get("default", 50.0))
        for item in config["sliders"]
    }
    strong = {"code": "STRONG", "relation": 0.0, "cinc": 0.12, "military": 95.0}
    weak = {"code": "WEAK", "relation": 0.0, "cinc": 0.12, "military": 5.0}

    assignments = gateway.get_cluster_assignments(state, sliders, [strong, weak])

    # 攻击方（玩家）对更强敌国的胜率必须更低；旧实现两个邻国都复用玩家军事值，
    # 因此两者胜率完全相同。
    assert assignments["STRONG"]["svm_win_rate"] < assignments["WEAK"]["svm_win_rate"]

    # 改变玩家军事不应改变「同一邻国自身军备决定敌军战力」这一事实：
    # 两个邻国的胜率差仍必须存在。
    state["military"] = 90.0
    shifted = gateway.get_cluster_assignments(state, sliders, [strong, weak])
    assert shifted["STRONG"]["svm_win_rate"] < shifted["WEAK"]["svm_win_rate"]
