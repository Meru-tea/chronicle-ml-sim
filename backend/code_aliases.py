"""历史国码别名表。

地图 GeoJSON 为压缩要素体积使用截断码（如 ``KINGDO``、``BYZANT``），
而剧本配置、ML 模型和外交逻辑使用语义化国码（如 ``HUN``、``BYZ``）。
本模块提供两个方向的解析：

* :func:`resolve_geo_code` —— 配置/逻辑国码 -> GeoJSON 要素 ``code``
* :func:`resolve_actor_code` —— GeoJSON 要素 ``code`` -> 配置/逻辑国码

剧本 ID 同时接受完整写法（``era2_renaissance``）与短前缀（``era2``）。
所有解析大小写无关；未命中的国码原样返回大写标准化结果。
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from backend.paths import get_resource_path

ALIAS_RESOURCE = "backend/era_configs/code_aliases.json"


def _normalize(value: str) -> str:
    return str(value or "").strip().upper()


def _normalize_era(era_id: str) -> str:
    return str(era_id or "").strip().lower()


@lru_cache(maxsize=1)
def load_code_aliases() -> dict[str, dict[str, str]]:
    """加载并规范化别名表（按剧本 ID 分组，键值统一大写）。

    结果缓存，避免地图/引擎每回合反复读盘。返回结构形如::

        {"era2_renaissance": {"HUN": "KINGDO", ...}, ...}
    """

    path = get_resource_path(ALIAS_RESOURCE)
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)

    aliases: dict[str, dict[str, str]] = {}
    for era_key, mapping in raw.items():
        if not isinstance(mapping, dict):
            continue
        aliases[str(era_key).strip().lower()] = {
            _normalize(actor): _normalize(geo) for actor, geo in mapping.items()
        }
    return aliases


def _resolve_era_key(era_id: str) -> str | None:
    """把完整剧本 ID 或短前缀解析为别名表内的键。"""

    key = _normalize_era(era_id)
    if not key:
        return None

    aliases = load_code_aliases()
    if key in aliases:
        return key

    # 短前缀：``era2`` -> ``era2_renaissance``；也允许 ``renaissance`` 这类后缀。
    matches = sorted(
        full
        for full in aliases
        if full.startswith(key + "_") or full.endswith("_" + key)
    )
    if matches:
        return matches[0]

    # 最后兜底：按首个下划线段匹配（如 ``era2_foo`` -> ``era2_renaissance``）。
    head = key.split("_", 1)[0]
    matches = sorted(full for full in aliases if full.split("_", 1)[0] == head)
    return matches[0] if matches else None


def _era_mapping(era_id: str) -> dict[str, str]:
    era_key = _resolve_era_key(era_id)
    if era_key is None:
        return {}
    return load_code_aliases().get(era_key, {})


def resolve_geo_code(era_id: str, code: str) -> str:
    """配置/逻辑国码 -> GeoJSON 要素码；未命中返回大写原码。"""

    normalized = _normalize(code)
    return _era_mapping(era_id).get(normalized, normalized)


def resolve_actor_code(era_id: str, geo_code: str) -> str:
    """GeoJSON 要素码 -> 配置/逻辑国码；未命中返回大写原码。"""

    normalized = _normalize(geo_code)
    mapping = _era_mapping(era_id)
    for actor_code in sorted(mapping):
        if mapping[actor_code] == normalized:
            return actor_code
    return normalized
