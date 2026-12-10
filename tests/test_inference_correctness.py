"""推断可解释性回归：CART 原始量纲、叶节点概率、参考年份覆盖与分布外诊断。

真实 bundle 直接经 :class:`ModelGateway` 加载；不构造合成模型，确保断言覆盖
``models/era{1,3}/bundle.joblib`` 的实际 scaler / CART / RBF SVM 输出。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.inference import ModelGateway  # noqa: E402

SHORT_ERAS = ("era1", "era3")
CONFIG_DIR = ROOT / "backend" / "era_configs"
MODELS_ROOT = ROOT / "models"


def _load_gateway(short_era: str) -> tuple[ModelGateway, dict[str, Any], dict[str, float], list[dict[str, Any]]]:
    config = json.loads((CONFIG_DIR / f"{short_era}.json").read_text(encoding="utf-8"))
    gateway = ModelGateway(config["era_id"], config, models_root=MODELS_ROOT)
    assert gateway.fallback_mode is False, f"{short_era} 未加载真实 bundle：{gateway.load_error}"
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
    return gateway, state, sliders, neighbors


@pytest.mark.parametrize("short_era", SHORT_ERAS)
def test_cart_path_displays_raw_feature_units(short_era: str) -> None:
    gateway, state, sliders, neighbors = _load_gateway(short_era)
    payload = gateway.get_xray_payload(state, sliders, neighbors)
    path = payload["cart_path"]
    assert path, "真实 CART 必须遍历出决策路径"

    for step in path:
        assert "value_scaled" in step and "threshold_scaled" in step
        if step["feature"] in sliders:
            # 滑条原始量纲 0–100；z 分数不可能是这个区间内的默认值。
            assert 0.0 <= float(step["value"]) <= 100.0, step
            assert float(step["value"]) == pytest.approx(sliders[step["feature"]])
            assert float(step["value"]) != pytest.approx(float(step["value_scaled"]))

    if short_era == "era1":
        civic = next(step for step in path if step["feature"] == "civic_admin")
        assert 0.0 <= float(civic["value"]) <= 100.0
        assert float(civic["value"]) != pytest.approx(float(civic["value_scaled"]))


@pytest.mark.parametrize("short_era", SHORT_ERAS)
def test_cart_leaf_probability_is_model_probability(short_era: str) -> None:
    gateway, state, sliders, neighbors = _load_gateway(short_era)
    payload = gateway.get_xray_payload(state, sliders, neighbors)
    probability = payload["cart_leaf_probability"]
    assert probability is not None
    assert 0.0 <= float(probability) <= 1.0
    assert payload["cart_leaf_class"]
    assert "史官" in payload["cart_verdict"]


@pytest.mark.parametrize("short_era", SHORT_ERAS)
def test_metadata_knn_reference_year_range(short_era: str) -> None:
    gateway, *_ = _load_gateway(short_era)
    metadata = gateway.metadata()
    assert metadata["knn_reference_count"] > 0
    year_range = metadata["knn_reference_year_range"]
    assert isinstance(year_range, list) and len(year_range) == 2
    assert year_range[0] <= year_range[1]
    if short_era == "era1":
        # 参考样本纳入 -500/-400 世纪分箱，覆盖 -431..-403 剧本窗口。
        assert year_range[1] == -400
        assert year_range[0] < -1000


@pytest.mark.parametrize("short_era", SHORT_ERAS)
def test_war_outcome_method_detail(short_era: str) -> None:
    gateway, *_ = _load_gateway(short_era)
    outcome = gateway.predict_war_outcome(0.1, 0.2)
    assert outcome["method"] == "rbf_svm"
    assert outcome["method_detail"] in {
        "rbf_svm_fused",
        "lanchester_prior",
        "heuristic_fallback",
        "untrusted_label_prior",
    }
    assert isinstance(outcome["svm_used"], bool)


@pytest.mark.parametrize("short_era", SHORT_ERAS)
def test_feature_ood_diagnostics(short_era: str) -> None:
    gateway, state, sliders, neighbors = _load_gateway(short_era)
    payload = gateway.get_xray_payload(state, sliders, neighbors)
    ood = payload["feature_ood"]
    assert ood["max_abs_z"] > 0.0
    assert isinstance(ood["is_ood"], bool)
    assert isinstance(ood["features"], list)
    assert 0 < len(ood["features"]) <= 5
    for item in ood["features"]:
        assert set(item) == {"feature", "z"}
        assert isinstance(item["z"], float)
