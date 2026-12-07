"""确定性 HSL 黄金角国家配色生成器（纯 Python 标准库实现）。

同一 `era_id` 下的所有国家颜色必须稳定可复现（跨进程、跨调用一致），同时要在深色底图
（`#0b1a17`）上清晰区分。实现方式：
1. 对 `f"{era_id}:{country_id}"` 做 SHA-256，取摘要前 8 字节作为整数种子 `n`；
2. 色相 `H = (n · 137.50776405003785°) mod 360°`（黄金角保证任意前缀国家序列的色相均匀铺开）；
3. 饱和度 `S ∈ [0.48, 0.68]`、明度 `L ∈ [0.42, 0.56]` 由摘要其余字节确定性微调，避免同色相邻；
4. `colorsys.hls_to_rgb(H/360, L, S)` 转 RGB 后输出标准小写 `#rrggbb`。

本模块为 Milestone 1 纯域逻辑：无第三方依赖、无随机数、无全局可变状态。
"""

from __future__ import annotations

import colorsys
import hashlib
from collections.abc import Iterable

GOLDEN_ANGLE_DEG = 137.50776405003785
SATURATION_MIN = 0.48
SATURATION_SPAN = 0.20
LIGHTNESS_MIN = 0.42
LIGHTNESS_SPAN = 0.14
_UINT64_MAX = float(2**64 - 1)


def _digest_ratio(digest: bytes, start: int, end: int) -> float:
    """把摘要切片映射为 `[0.0, 1.0]` 的确定性比例。"""
    chunk = digest[start:end]
    if not chunk:
        return 0.0
    return int.from_bytes(chunk, "big") / _UINT64_MAX


def _seed_int(digest: bytes) -> int:
    """摘要前 8 字节 → 无符号整数种子。"""
    return int.from_bytes(digest[:8], "big")


def country_color(era_id: str, country_id: str) -> str:
    """返回国家确定性主色 `#rrggbb`（小写 7 字符）。"""
    digest = hashlib.sha256(f"{era_id}:{country_id}".encode("utf-8")).digest()
    seed = _seed_int(digest)
    hue_deg = (seed * GOLDEN_ANGLE_DEG) % 360.0
    saturation = SATURATION_MIN + SATURATION_SPAN * _digest_ratio(digest, 8, 16)
    lightness = LIGHTNESS_MIN + LIGHTNESS_SPAN * _digest_ratio(digest, 16, 24)
    red, green, blue = colorsys.hls_to_rgb(hue_deg / 360.0, lightness, saturation)
    channels = []
    for value in (red, green, blue):
        byte = int(round(max(0.0, min(1.0, value)) * 255.0))
        channels.append(max(0, min(255, byte)))
    return "#{:02x}{:02x}{:02x}".format(*channels)


def country_palette(era_id: str, country_ids: Iterable[str]) -> dict[str, str]:
    """批量生成 `{country_id: "#rrggbb"}` 调色板（保持输入顺序）。"""
    return {str(cid): country_color(era_id, str(cid)) for cid in country_ids}
