"""第 4 批代码卫生回归：公共模块抽离、日志化兜底、缓存边界与侧车保护。

覆盖：
1. ``EngineError`` 单一真源（``backend.errors``）与 ``backend.engine`` re-export 同源；
2. ``backend.state_utils.clamp`` 对 ``NaN`` / ``±Inf`` 的安全回退（绝不返回 ``100.0``）；
3. ``backend.province_actions`` 不再延迟导入 ``backend.engine``（循环导入已打破）；
4. 各域模块 ``_clamp`` 别名与 ``state_utils.clamp`` 同源；
5. ``backend.regime.ml_diagnostics`` / ``backend.wars.cede_border_provinces`` 公开别名；
6. ``ml_pipeline.train_common.carry_over_sidecars`` 完整保留既有侧车字段；
7. ``ml_pipeline.train_common.atomic_dump_joblib`` 原子落盘可回读。
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import errors as errors_module  # noqa: E402
from backend import engine as engine_module  # noqa: E402
from backend import state_utils  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. EngineError 单一真源 + 循环导入
# --------------------------------------------------------------------------- #
def test_engine_error_is_single_identity() -> None:
    assert engine_module.EngineError is errors_module.EngineError
    exc = engine_module.EngineError("boom", 409)
    assert isinstance(exc, errors_module.EngineError)
    assert exc.status_code == 409
    assert exc.message == "boom"
    assert str(exc) == "boom"


def _imported_modules(path: Path) -> set[str]:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(("." * int(node.level or 0)) + (node.module or ""))
    return modules


def test_errors_module_has_no_internal_dependencies() -> None:
    """``backend.errors`` 必须零内部依赖（否则又会出现循环导入）。"""
    modules = _imported_modules(ROOT / "backend" / "errors.py")
    assert not {name for name in modules if name.startswith(("backend", "."))}


def test_province_actions_imports_without_loading_engine() -> None:
    """独立进程导入 province_actions 不应拉起 backend.engine（循环已打破）。"""
    code = (
        "import sys;"
        "import backend.province_actions;"
        "assert 'backend.engine' not in sys.modules, sorted(sys.modules);"
        "from backend.errors import EngineError;"
        "assert backend.province_actions._engine_error('x', 404).status_code == 404"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_state_utils_is_stdlib_only() -> None:
    modules = _imported_modules(ROOT / "backend" / "state_utils.py")
    assert not {name for name in modules if name.startswith(("backend", "."))}


# --------------------------------------------------------------------------- #
# 2. clamp 的 NaN / Inf 防护
# --------------------------------------------------------------------------- #
def test_clamp_rejects_nan_and_infinity() -> None:
    assert state_utils.clamp(float("nan"), 0, 100) == 0.0
    assert state_utils.clamp(float("inf"), 0, 100) == 0.0
    assert state_utils.clamp(float("-inf"), 0, 100) == 0.0
    assert state_utils.clamp("not-a-number", 0, 100) == 0.0
    # 关键回归：非有限值绝不能落到上界 100.0
    assert state_utils.clamp(float("nan"), 0, 100) != 100.0
    assert math.isfinite(state_utils.clamp(float("inf"), 0, 100))


def test_clamp_honours_bounds_and_default() -> None:
    assert state_utils.clamp(150, 0, 100) == 100
    assert state_utils.clamp(-5, 0, 100) == 0
    assert state_utils.clamp(42.5, 0, 100) == 42.5
    assert state_utils.clamp(150, 0, 1.0) == 1.0
    assert state_utils.clamp(float("nan"), 0, 100, default=50.0) == 50.0
    assert state_utils.clamp(float("inf"), 10, 100, default=25.0) == 25.0


def test_numeric_helpers_are_finite_safe() -> None:
    assert state_utils.as_float("1.5") == 1.5
    assert state_utils.as_float(float("nan"), 7.0) == 7.0
    assert state_utils.as_float(float("inf"), 7.0) == 7.0
    assert state_utils.as_int("3") == 3
    assert state_utils.as_int(float("nan"), 9) == 9
    assert state_utils.as_mapping({"a": 1}) == {"a": 1}
    assert state_utils.as_mapping(None) == {}
    assert state_utils.as_list((1, 2)) == [1, 2]
    assert state_utils.as_list(None) == []
    assert 0.0 <= state_utils.hash_unit("A", 1) < 1.0
    assert state_utils.hash_unit("A", 1) == state_utils.hash_unit("A", 1)
    assert state_utils.sigmoid(0.0) == pytest.approx(0.5)
    assert state_utils.sigmoid(float("nan")) == 0.5


def test_domain_modules_reuse_shared_clamp() -> None:
    from backend import minor_country_fsm, peace, polities, province, subjects, wars

    for module in (minor_country_fsm, peace, polities, province, subjects, wars):
        assert module._clamp is state_utils.clamp, module.__name__


# --------------------------------------------------------------------------- #
# 3. 公开名称（去掉私有下划线）
# --------------------------------------------------------------------------- #
def test_public_aliases_for_former_private_helpers() -> None:
    from backend import regime, wars

    assert regime.ml_diagnostics is regime._ml_diagnostics
    assert wars.cede_border_provinces is wars._cede_border_provinces


# --------------------------------------------------------------------------- #
# 4. train_common 侧车保护
# --------------------------------------------------------------------------- #
SIDECAR_PAYLOAD: dict[str, Any] = {
    "war_outcome_model_v3": {"label_semantics": {"1": "win"}, "auc": 0.81},
    "ncp_weights": {"economy": 0.4, "military": 0.6},
    "calibration": {"method": "isotonic", "ece_after": 0.031},
    "scenario_evaluation": {"scenario": "1914", "passed": True},
    "war_outcome_trusted": True,
    "macro_reliability": {"economy": 0.73},
}


def test_carry_over_sidecars_preserves_all_sidecars(tmp_path: Path) -> None:
    from ml_pipeline.train_common import SIDECAR_KEYS, carry_over_sidecars

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({**SIDECAR_PAYLOAD, "era_id": "era3_imperial", "models": {}}),
        encoding="utf-8",
    )
    fresh: dict[str, Any] = {"era_id": "era3_imperial", "models": {"svm": {"accuracy": 0.9}}}

    returned = carry_over_sidecars(metrics_path, fresh)

    assert returned is fresh
    for key in SIDECAR_PAYLOAD:
        assert key in fresh, key
        assert fresh[key] == SIDECAR_PAYLOAD[key], key
    for key in SIDECAR_KEYS:
        assert key in SIDECAR_KEYS
    # 本次训练结果优先，旧文件的非侧车字段不得回流
    assert fresh["models"] == {"svm": {"accuracy": 0.9}}
    assert "era_id" in fresh


def test_carry_over_sidecars_keeps_new_values_and_missing_file(tmp_path: Path) -> None:
    from ml_pipeline.train_common import carry_over_sidecars

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({"ncp_weights": {"old": 1.0}, "calibration": {"old": True}}),
        encoding="utf-8",
    )
    fresh = {"ncp_weights": {"new": 2.0}}
    carry_over_sidecars(metrics_path, fresh)
    assert fresh["ncp_weights"] == {"new": 2.0}
    assert fresh["calibration"] == {"old": True}

    missing = tmp_path / "absent.json"
    untouched: dict[str, Any] = {"era_id": "era1"}
    assert carry_over_sidecars(missing, untouched) == {"era_id": "era1"}
    assert missing.exists() is False

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert carry_over_sidecars(broken, untouched) == {"era_id": "era1"}


def test_atomic_dump_joblib_round_trip(tmp_path: Path) -> None:
    from ml_pipeline.train_common import atomic_dump_joblib

    payload = {"bundle": "v1", "weights": [1, 2, 3]}
    target = tmp_path / "nested" / "bundle.joblib"
    returned = atomic_dump_joblib(payload, target, compress=0)

    assert Path(returned) == target
    assert target.exists()
    assert joblib.load(target) == payload
    assert list(target.parent.glob("*.tmp")) == []


@pytest.mark.parametrize(
    "module_name",
    [
        "ml_pipeline.train_era1_ancient",
        "ml_pipeline.train_era2_renaissance",
        "ml_pipeline.train_era3_imperial",
        "ml_pipeline.train_era4_modern",
    ],
)
def test_train_scripts_use_shared_sidecar_helper(module_name: str) -> None:
    p = ROOT / (module_name.replace(".", "/") + ".py")
    source = p.read_text(encoding="utf-8")
    assert "carry_over_sidecars" in source
    assert "_carry_over_sidecars(" not in source
