"""跨模块共享的状态读写 / 数值卫生工具（纯标准库，零内部依赖）。

各域模块（subjects / wars / peace / polities / province …）原先各自实现了一份
``_clamp`` / ``_as_float`` / ``_field``，语义漂移且 NaN 防护不一致。这里给出唯一
实现，域模块通过 ``from backend.state_utils import clamp`` + ``_clamp = clamp``
复用，既消除重复，又保持既有内部/测试调用名不变。

设计约束：
* **只依赖标准库**，绝不 import 任何 ``backend.*`` 模块，因此可以被任何层安全导入；
* 所有数值读取对 ``NaN`` / ``±Inf`` 做显式防护，绝不让非有限值穿过状态机。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, MutableMapping
from typing import Any

__all__ = [
    "clamp",
    "as_float",
    "as_int",
    "as_mapping",
    "as_list",
    "sigmoid",
    "field",
    "set_field",
    "player_code",
    "hash_unit",
]


def clamp(
    value: Any,
    lo: float = 0.0,
    hi: float = 100.0,
    default: float | None = None,
) -> float:
    """限幅，且对非有限值做安全回退。

    ``NaN`` / ``±Inf``（以及无法转成浮点的输入）返回 ``default``；未显式给出
    ``default`` 时回落到下界 ``lo``，从而绝不会让 ``NaN`` 进入后续计算或响应。
    """
    fallback = float(lo) if default is None else float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return max(lo, min(hi, number))


def as_float(value: Any, default: float = 0.0) -> float:
    """安全浮点转换：非法输入与 ``NaN`` / ``±Inf`` 一律返回默认值。"""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def as_int(value: Any, default: int = 0) -> int:
    """安全整数转换：非数值 / 非有限值 / ``bool`` 一律返回默认值。"""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number):
        return default
    try:
        return int(number)
    except (TypeError, ValueError, OverflowError):
        return default


def as_mapping(value: Any) -> dict[str, Any]:
    """把任意容器视图收敛为 ``dict``（``None`` / 非法类型 → 空 dict）。"""
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def as_list(value: Any) -> list[Any]:
    """把任意容器视图收敛为 ``list``（标量包成单元素列表）。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def sigmoid(value: Any) -> float:
    """数值稳定的 logistic 函数，非有限输入回落到 0.0 / 1.0 边界。"""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.5
    if math.isnan(number):
        return 0.5
    if number >= 0.0:
        try:
            return 1.0 / (1.0 + math.exp(-number))
        except OverflowError:  # pragma: no cover - 极端输入
            return 0.0
    exp_value = math.exp(number)
    return exp_value / (1.0 + exp_value)


def field(obj: Any, key: str, default: Any = None) -> Any:
    """鸭子类型字段读取：同时支持 ``Mapping`` 与属性对象。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(key, default)
    else:
        value = getattr(obj, key, default)
    return default if value is None else value


def set_field(obj: Any, key: str, value: Any) -> None:
    """鸭子类型字段写入：``MutableMapping`` 走下标，其余走 ``setattr``。"""
    if isinstance(obj, MutableMapping):
        obj[key] = value
    else:
        setattr(obj, key, value)


def player_code(state: Any) -> str:
    """读取玩家国家码（大写去空白，缺省 ``PLAYER``）。"""
    config = as_mapping(field(state, "config", {}))
    return str(config.get("player_country", "PLAYER") or "PLAYER").strip().upper()


def hash_unit(*parts: Any) -> float:
    """SHA-256 确定性哈希 → ``[0, 1)``（用于防 SL 的稳定抖动）。"""
    payload = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)
