"""训练脚本公共工具：metrics 侧车字段保护 + joblib 原子落盘。

时代基座训练脚本（``train_era{1..4}_*.py``）会整体重写 ``models/eraN/metrics.json``，
但该文件同时承载**由其它流水线写入**的侧车块（如 ``train_combat_v3`` 的
``war_outcome_model_v3`` / ``ncp_weights``、``audit_models`` 的 ``calibration`` /
``scenario_evaluation`` …）。重跑单个时代脚本时若直接覆盖，这些块会被静默丢弃，
导致运行期战争结果模型与 NCP 权重记录消失。

本模块提供唯一入口 ``carry_over_sidecars``：新 metrics 中缺失的侧车键从旧文件
原样搬运。另有 ``atomic_dump_joblib`` 避免写模型时因中断产生半截文件。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib

__all__ = ["SIDECAR_KEYS", "carry_over_sidecars", "atomic_dump_joblib"]

#: 由其它流水线写入、基座重训不得清除的 ``metrics.json`` 顶层侧车字段。
SIDECAR_KEYS: tuple[str, ...] = (
    "war_outcome_model_v3",
    "ncp_weights",
    "calibration",
    "scenario_evaluation",
    "war_outcome_trusted",
    "macro_reliability",
    "lanchester_calibration",
)


def _read_metrics(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def carry_over_sidecars(
    metrics_path: str | os.PathLike[str],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """把旧 ``metrics.json`` 中未被新结果覆盖的侧车字段搬回 ``metrics``。

    * ``metrics_path`` 不存在 / 不可解析 / 顶层不是对象 → 原样返回（不抛异常）；
    * 仅当新 ``metrics`` **没有**该键时才搬运，保证本次训练结果优先；
    * 直接修改并返回传入的 ``metrics``（与既有 ``_carry_over_sidecars`` 行为一致）。
    """
    path = Path(metrics_path)
    if not path.exists():
        return metrics
    existing = _read_metrics(path)
    if not existing:
        return metrics
    for key in SIDECAR_KEYS:
        if key not in metrics and key in existing:
            metrics[key] = existing[key]
    return metrics


def atomic_dump_joblib(
    obj: Any,
    path: str | os.PathLike[str],
    compress: int = 3,
) -> Path:
    """原子写入 joblib 文件：先写同目录临时文件，成功后 ``os.replace``。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(handle.name)
    handle.close()
    try:
        joblib.dump(obj, tmp_path, compress=compress)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:  # pragma: no cover - 清理失败不应掩盖原异常
            pass
        raise
    return target
