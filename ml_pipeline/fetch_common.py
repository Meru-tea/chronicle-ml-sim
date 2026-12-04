"""era1/era2/era4 抓取脚本共用工具：可靠下载、限缺口插值、Seshat 政策映射。

沿用第 3 章（`ml_pipeline/preprocess.py`）的清洗口径：
- 缺失值只在同一实体（政体/国家）的时间序列内部插值，不外推、不使用全样本统计量；
- 指数统一用扩展窗口 z 分数映射到 0–100，t 年只消费 ≤t 的历史。
"""

from __future__ import annotations

import subprocess
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from ml_pipeline.preprocess import expanding_zscore, safe_pct_change, to_index  # noqa: E402

__all__ = [
    "ROOT",
    "RAW_DIR",
    "PROCESSED_DIR",
    "download",
    "internet_zip_csv",
    "interp_limited",
    "zmean",
    "ez",
    "add_seshat_policy_scores",
    "expanding_zscore",
    "safe_pct_change",
    "to_index",
]

USER_AGENT = "chronicle-ml-sim/1.0 (historical data pipeline)"


def download(
    url: str,
    dest: Path,
    force: bool = False,
    min_bytes: int = 1024,
    retries: int = 4,
    timeout: tuple[int, int] = (30, 180),
) -> Path:
    """下载到本地；已存在且大小合格则复用。失败重试，最后回退到系统 curl。

    世行/镜像偶发 TLS EOF，requests 的流式重试能覆盖绝大多数抖动。
    """
    if dest.exists() and dest.stat().st_size >= min_bytes and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / (dest.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
                stream=True,
            ) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            fh.write(chunk)
            size = tmp.stat().st_size
            if size < min_bytes:
                raise IOError(f"下载内容过小（{size} B < {min_bytes} B）")
            tmp.replace(dest)
            print(f"[get ] {url} -> {dest.name} ({size} B)")
            return dest
        except Exception as exc:  # noqa: BLE001 - 网络层异常统一重试
            last_exc = exc
            print(f"[warn] 第 {attempt}/{retries} 次下载失败：{type(exc).__name__}: {exc}")
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * attempt)

    # 部分 Windows Python 证书链对 rug.nl / 世行的握手不稳定，curl 作为兜底。
    try:
        subprocess.run(
            ["curl", "-sSL", "--retry", "3", "--max-time", "300", "-o", str(dest), url],
            check=True,
        )
        if dest.stat().st_size >= min_bytes:
            print(f"[get ] {url} -> {dest.name} ({dest.stat().st_size} B, curl)")
            return dest
    except Exception as exc:  # noqa: BLE001
        last_exc = exc
    raise RuntimeError(f"下载失败：{url}") from last_exc


def internet_zip_csv(path: Path) -> pd.DataFrame:
    """读取世行 /v2/en/indicator/<code>?downloadformat=csv 压缩包内的主表。

    主表前 4 行是元数据；年份列是字符串 "1960"…"2025"。
    """
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if n.startswith("API_") and n.endswith(".csv")]
        if not members:
            raise KeyError(f"{path.name} 内没有 API_*.csv")
        payload = zf.read(members[0])
    return pd.read_csv(BytesIO(payload), skiprows=4)


def interp_limited(series: pd.Series, max_gap: int) -> pd.Series:
    """同实体时间序列线性插值；只填长度 ≤ max_gap 的内部缺口，绝不外推。

    长缺口（如 MPD 人口 1000→1500 的 500 年空档）保持 NaN，避免把长期趋势
    伪装成逐年观测。
    """
    s = pd.Series(series, dtype=float)
    if s.notna().sum() < 2:
        return s
    gap_id = s.notna().cumsum()
    gap_len = s.isna().groupby(gap_id).transform("sum")
    filled = s.interpolate(method="linear", limit_area="inside")
    return filled.where(s.notna() | (gap_len <= max_gap))


def zmean(*series: pd.Series) -> pd.Series:
    """多个 z 分量按行取均值；全部缺失时为 NaN。"""
    return pd.concat(series, axis=1).mean(axis=1, skipna=True)


def ez(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """扩展窗口 z 分数（t 年只用 ≤t 的历史）。"""
    return expanding_zscore(series, min_periods=min_periods)


# --------------------------------------------------------------------------
# Seshat 原始变量 -> 4 个古典/文艺复兴政策滑块（0–100）
# --------------------------------------------------------------------------
SESHAT_NAVY_DEFENSE = [
    "SmallVessel",
    "Merchant",
    "SpecVessel",
    "DefPosition",
    "Palisade",
    "Rampart",
    "Ditch",
    "Moat",
    "NonMStone",
    "StoneWall",
    "FortCamp",
    "ComplxFort",
    "LongWall",
    "ModernFort",
]
SESHAT_AGRICULTURE_INFRA = [
    "Irrigation",
    "WaterSuppl",
    "FoodStor",
    "Road",
    "Bridge",
    "Canal",
    "Port",
    "Mine",
]
SESHAT_CIVIC_ADMIN = [
    "Court",
    "LegCode",
    "Judge",
    "Lawyer",
    "FullTBur",
    "ExamSyst",
    "GovtBldg",
]
SESHAT_LEAGUE_TRIBUTE = [
    "Market",
    "Token",
    "PrecMetal",
    "ForCoin",
    "IndigCoin",
    "PaperCurr",
    "GovtBldg",
]
SESHAT_OVERSEAS_TRADE = ["Port", "Market", "Merchant", "SpecVessel", "ForCoin", "IndigCoin", "PaperCurr"]
SESHAT_PUBLIC_HEALTH = ["WaterSuppl", "FoodStor", "Canal", "Bridge", "PostService"]
SESHAT_GUILD_TAX = ["Market", "Court", "LegCode", "Judge", "FullTBur", "GovtBldg", "Token", "PrecMetal"]
SESHAT_FLEET_ACADEMY = ["SpecVessel", "Merchant", "SmallVessel", "SciLit", "Philosophy", "Port"]


def _coded_mean(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """只对已编码（非 NaN）的分量取均值；全缺失返回 NaN，不把缺失当 0。

    个别变量（如 LongWall）在 Seshat 中存的是长度而非 0/1，统一截到 [0,1]
    表示“该设施是否存在”，避免长度量纲污染 0–100 滑块。
    """
    sub = df.reindex(columns=columns).astype(float).clip(lower=0.0, upper=1.0)
    out = sub.mean(axis=1, skipna=True)
    return out.where(sub.notna().any(axis=1))


def _scaled(df: pd.DataFrame, column: str, ceiling: float) -> pd.Series:
    return (df[column].astype(float) / ceiling).clip(lower=0.0, upper=1.0)


def add_seshat_policy_scores(df: pd.DataFrame) -> pd.DataFrame:
    """从 Seshat TSDat 原始变量生成 4 个政策滑块分数（0–100）。

    行必须已含 TSDat 变量与 AdmLev/MilLev。古典（era1）与文艺复兴（era2）
    使用同一套行政/军事/商业能力定义，便于跨章对比。
    """
    adm = _scaled(df, "AdmLev", 9.5)
    mil = _scaled(df, "MilLev", 15.0)
    out = pd.DataFrame(index=df.index)
    # 海军/城防的行政与兵员等级分量单独并入，避免只看硬件清单。
    out["navy_defense"] = (
        _coded_mean(df, SESHAT_NAVY_DEFENSE) * 0.75 + (adm.fillna(mil) * 0.25)
    ) * 100.0
    out["agriculture_infra"] = _coded_mean(df, SESHAT_AGRICULTURE_INFRA) * 100.0
    out["civic_admin"] = (
        _coded_mean(df, SESHAT_CIVIC_ADMIN) * 0.75 + adm * 0.25
    ) * 100.0
    out["league_tribute"] = (
        _coded_mean(df, SESHAT_LEAGUE_TRIBUTE) * 0.75 + adm * 0.25
    ) * 100.0

    out["overseas_trade"] = (
        _coded_mean(df, SESHAT_OVERSEAS_TRADE) * 0.8 + _coded_mean(df, ["Market", "Port"]) * 0.2
    ) * 100.0
    out["public_health"] = _coded_mean(df, SESHAT_PUBLIC_HEALTH) * 100.0
    out["guild_tax"] = (
        _coded_mean(df, SESHAT_GUILD_TAX) * 0.75 + adm * 0.25
    ) * 100.0
    out["fleet_academy"] = (
        _coded_mean(df, SESHAT_FLEET_ACADEMY) * 0.75 + mil * 0.25
    ) * 100.0
    return out
