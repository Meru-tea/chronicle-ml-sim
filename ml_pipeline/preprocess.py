"""通用清洗工具 + 第 3 章 COW 真实数据获取与清洗，生成 data/processed/era3.csv。

数据源（Correlates of War 官方站，原始压缩包落盘 data/raw/）：
- NMC v7.0 abridged：milex, milper, irst, pec, tpop, upop, cinc
- Formal Alliances v4.1（member-yearly）
- Militarized Interstate Disputes v5.0（MIDA/MIDB）

面板：1870–1939，26 个主要国家。
- 缺失值仅在同国时间序列内做前向填充（ffill），不使用全样本均值、也不做线性插值，
  因此任何一年的取值都只依赖 ≤t 的观测，避免未来信息泄漏。
- MID 特征只用“争端是否在当年进行中”的因果指示（1.0），不把争端的最终 hostlev
  铺回早年；开战/胜负标签仍按争端起始年与 hostlev≥5 定义。
- 四个宏观指标（economy/military/society/diplomacy）用“同国扩展窗口（expanding）百分位”
  构造 0–100 指数：t 年只使用 1870..t 的数据。

用法：
    python ml_pipeline/preprocess.py [--force]
"""

from __future__ import annotations

import argparse
import io
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PANEL_START, PANEL_END = 1870, 1939

SOURCES = {
    "nmc": {
        "url": "https://correlatesofwar.org/wp-content/uploads/NMCv7.zip",
        "zip": "NMCv7.zip",
        "inner": "NMCv7/NMC-v7-abridged.zip",
        "member": "NMC-70-abridged.csv",
        "csv": "NMC-70-abridged.csv",
    },
    "alliance": {
        "url": "https://correlatesofwar.org/wp-content/uploads/version4.1_csv.zip",
        "zip": "version4.1_csv.zip",
        "inner": None,
        "member": "version4.1_csv/alliance_v4.1_by_member_yearly.csv",
        "csv": "alliance_v4.1_by_member_yearly.csv",
    },
    "mid": {
        "url": "https://correlatesofwar.org/wp-content/uploads/MID-5-Data-and-Supporting-Materials.zip",
        "zip": "MID-5-Data-and-Supporting-Materials.zip",
        "inner": None,
        "member": None,  # 需要两个成员文件
        "csv": None,
    },
}

# COW ccode -> 项目标准三字码；TUR 在 1914 剧本地图上对应 OTT。
PANEL_COUNTRIES: dict[int, str] = {
    2: "USA",
    200: "GBR",
    220: "FRA",
    255: "DEU",
    365: "RUS",
    300: "AUT",
    325: "ITA",
    740: "JPN",
    640: "TUR",
    210: "NTH",
    211: "BEL",
    225: "SWZ",
    230: "SPN",
    235: "POR",
    380: "SWE",
    390: "DEN",
    385: "NOR",
    350: "GRC",
    355: "BUL",
    360: "ROM",
    340: "SER",
    345: "YUG",
    710: "CHN",
    140: "BRA",
    160: "ARG",
    70: "MEX",
}

# 1914 剧本地图上使用的 3 字码（供前端 map_states 关联）
MAP_CODE_OVERRIDES = {640: "OTT"}

OUTPUT_COLUMNS = [
    "country_code",
    "country_name",
    "cow_stateabb",
    "cow_ccode",
    "year",
    "milex_ratio",
    "milper_ratio",
    "irst_growth",
    "pec_growth",
    "upop_ratio",
    "cinc",
    "alliance_count",
    "defense_alliance_count",
    "mid_hostility",
    "mid_participation",
    "war_onset_next",
    "war_win",
    "economy_idx",
    "military_idx",
    "society_idx",
    "diplomacy_idx",
    "lag1",
    "lag2",
    "lag3",
    "economy_idx_lag1",
    "military_idx_lag1",
    "society_idx_lag1",
    "diplomacy_idx_lag1",
    "milex_ratio_lag1",
    "milper_ratio_lag1",
    "cinc_lag1",
    "map_code",
    # 原始量（保留可追溯性）
    "milex",
    "milper",
    "irst",
    "pec",
    "tpop",
    "upop",
]


# --------------------------------------------------------------------------
# 通用清洗工具
# --------------------------------------------------------------------------
def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """下载到本地；已存在且非空则复用。

    本机 urllib 访问 correlatesofwar.org 常见 SSL/证书错误，此时回退到 requests
    （沿用系统默认证书校验，不全局关闭 verify）。
    """
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "chronicle-ml-sim/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            dest.write_bytes(resp.read())
    except (urllib.error.URLError, ssl.SSLError) as exc:
        import requests

        print(f"[warn] urllib 失败（{exc}），改用 requests 下载 {url}")
        tmp = dest.with_name(dest.name + ".part")
        with requests.get(
            url,
            stream=True,
            timeout=60,
            headers={"User-Agent": "chronicle-ml-sim/1.0"},
        ) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        handle.write(chunk)
        tmp.replace(dest)
    print(f"[get ] {url} -> {dest.name} ({dest.stat().st_size} B)")
    return dest


def extract_member(zip_path: Path, member: str, dest: Path, force: bool = False) -> Path:
    """从 zip 取出单个成员到 dest，支持 zip 内嵌套 zip（NMC v7）。"""
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as outer:
        names = outer.namelist()
        if member in names:
            payload = outer.read(member)
        else:
            nested = [
                n
                for n in names
                if n.lower().endswith(".zip")
                and not n.startswith("__MACOSX")
                and not Path(n).name.startswith("._")
            ]
            payload = None
            for n in nested:
                try:
                    with zipfile.ZipFile(io.BytesIO(outer.read(n))) as inner:
                        if member in inner.namelist():
                            payload = inner.read(member)
                            break
                except zipfile.BadZipFile:
                    continue
            if payload is None:
                raise KeyError(f"{member} 不在 {zip_path.name}（含嵌套层）")
    dest.write_bytes(payload)
    return dest


def read_cow_csv(path: Path, **kwargs) -> pd.DataFrame:
    """COW CSV 统一读取：去 BOM、去空白列名、把 -9 视为缺失。"""
    df = pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if col in {"stateabb", "stabb", "state_name", "state_name1", "state_name2", "version"}:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.replace(-9, np.nan)


def safe_pct_change(series: pd.Series) -> pd.Series:
    """同比变化率；两期均为 0 视为 0 增长，分母为 0 时返回 NaN（不填充）。"""
    prev = series.shift(1)
    both_zero = (series == 0) & (prev == 0)
    out = (series - prev) / prev.replace(0, np.nan)
    out = out.mask(both_zero, 0.0)
    return out.replace([np.inf, -np.inf], np.nan)


def fill_within_country(df: pd.DataFrame, columns: Iterable[str], group: str = "cow_ccode") -> pd.DataFrame:
    """仅在同国时间序列内做前向填充（只用过去观测，保留序列开头的缺失）。

    不做线性插值：插值会用 t 年之后的观测回填 t 年，属于未来信息泄漏。
    """
    df = df.sort_values([group, "year"]).copy()
    cols = list(columns)
    df[cols] = (
        df.groupby(group)[cols]
        .transform(lambda s: s.ffill())
        .astype(float)
    )
    return df


def expanding_zscore(series: pd.Series, min_periods: int = 4) -> pd.Series:
    """同国扩展窗口 z 分数，t 年只使用 ≤t 的历史，无未来信息泄漏。"""
    mean = series.expanding(min_periods=min_periods).mean()
    std = series.expanding(min_periods=min_periods).std(ddof=0)
    return (series - mean) / std.replace(0, np.nan)


def to_index(z: pd.Series) -> pd.Series:
    """z 分数 -> 0–100 宏观指数（50 为该国历史平均水平，±3σ 截尾）。"""
    return (50.0 + 50.0 * z.clip(-3, 3) / 3.0).fillna(50.0)


# --------------------------------------------------------------------------
# 数据加载
# --------------------------------------------------------------------------
def load_nmc(force: bool) -> pd.DataFrame:
    spec = SOURCES["nmc"]
    src = extract_member(
        download_file(spec["url"], RAW_DIR / spec["zip"], force),
        spec["member"],
        RAW_DIR / spec["csv"],
        force,
    )
    return read_cow_csv(src)


def load_alliances(force: bool) -> pd.DataFrame:
    spec = SOURCES["alliance"]
    src = extract_member(
        download_file(spec["url"], RAW_DIR / spec["zip"], force),
        spec["member"],
        RAW_DIR / spec["csv"],
        force,
    )
    return read_cow_csv(src)


def load_mid(force: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = SOURCES["mid"]
    zpath = download_file(spec["url"], RAW_DIR / spec["zip"], force)
    mida = extract_member(zpath, "MIDA 5.0.csv", RAW_DIR / "MIDA_5.0.csv", force)
    midb = extract_member(zpath, "MIDB 5.0.csv", RAW_DIR / "MIDB_5.0.csv", force)
    return read_cow_csv(mida), read_cow_csv(midb)


# --------------------------------------------------------------------------
# 特征构造
# --------------------------------------------------------------------------
def build_panel(nmc: pd.DataFrame) -> pd.DataFrame:
    df = nmc[nmc["ccode"].isin(PANEL_COUNTRIES)].copy()
    df = df[(df["year"] >= PANEL_START) & (df["year"] <= PANEL_END)]
    df["cow_ccode"] = df["ccode"].astype(int)
    df["country_code"] = df["cow_ccode"].map(PANEL_COUNTRIES)
    df["map_code"] = df["cow_ccode"].map(MAP_CODE_OVERRIDES).fillna(df["country_code"])
    df["country_name"] = df["stateabb"].astype(str).str.strip()
    df["cow_stateabb"] = df["stateabb"].astype(str).str.strip()

    df = df.sort_values(["cow_ccode", "year"]).reset_index(drop=True)
    # 仅在国家“真实存在年份区间”内补全年份网格：避免给已灭亡政体（如 1919 后的 AUH）
    # 前向填充出生造数据。
    spans = df.groupby("cow_ccode")["year"].agg(["min", "max"])
    full_index = pd.MultiIndex.from_tuples(
        [
            (int(code), int(year))
            for code, row in spans.iterrows()
            for year in range(int(row["min"]), int(row["max"]) + 1)
        ],
        names=["cow_ccode", "year"],
    )
    base = df.set_index(["cow_ccode", "year"])[["milex", "milper", "irst", "pec", "tpop", "upop", "cinc"]]
    base = base.reindex(full_index).astype(float)
    base = base.reset_index()

    meta = (
        df[["cow_ccode", "country_code", "map_code", "cow_stateabb"]]
        .drop_duplicates("cow_ccode")
    )
    panel = base.merge(meta, on="cow_ccode", how="left")
    panel["country_name"] = panel["cow_stateabb"]

    # 同国前向/线性插值（仅限时间序列内部）
    panel = fill_within_country(panel, ["milex", "milper", "irst", "pec", "tpop", "upop", "cinc"])

    # 派生比率与增长
    panel["milex_ratio"] = panel["milex"] / panel["pec"].replace(0, np.nan)
    panel["milper_ratio"] = panel["milper"] / panel["tpop"].replace(0, np.nan)
    panel["upop_ratio"] = panel["upop"] / panel["tpop"].replace(0, np.nan)
    panel["irst_growth"] = panel.groupby("cow_ccode")["irst"].transform(safe_pct_change)
    panel["pec_growth"] = panel.groupby("cow_ccode")["pec"].transform(safe_pct_change)
    panel["tpop_growth"] = panel.groupby("cow_ccode")["tpop"].transform(safe_pct_change)

    # 极端增长率截尾（同国 1%/99% 分位，按国家而非全样本，降低未来信息渗漏）
    for col in ("irst_growth", "pec_growth", "tpop_growth"):
        lo = panel.groupby("cow_ccode")[col].transform(lambda s: s.quantile(0.01))
        hi = panel.groupby("cow_ccode")[col].transform(lambda s: s.quantile(0.99))
        panel[col] = panel[col].clip(lo, hi)
    return panel


def build_alliance_features(alliances: pd.DataFrame) -> pd.DataFrame:
    df = alliances[alliances["ccode"].isin(PANEL_COUNTRIES)].copy()
    df = df[(df["year"] >= PANEL_START) & (df["year"] <= PANEL_END)]
    df["cow_ccode"] = df["ccode"].astype(int)
    grouped = df.groupby(["cow_ccode", "year"]).agg(
        alliance_count=("version4id", "nunique"),
        defense_alliance_count=("defense", "sum"),
    )
    return grouped.reset_index()


def build_mid_features(mida: pd.DataFrame, midb: pd.DataFrame) -> pd.DataFrame:
    disputes = mida[["dispnum", "styear", "endyear", "outcome", "hostlev"]].copy()
    disputes["endyear"] = disputes["endyear"].fillna(disputes["styear"])
    participants = midb[["dispnum", "ccode", "sidea"]].copy()
    participants = participants[participants["ccode"].isin(PANEL_COUNTRIES)]
    participants["cow_ccode"] = participants["ccode"].astype(int)

    joined = participants.merge(disputes, on="dispnum", how="inner")

    # 参与度与“争端正进行”指示：只在 [styear, endyear] 内逐年铺 1.0。
    # 不使用争端的最终 hostlev——那是争端结束才有的事实，铺回早年会造成未来信息泄漏。
    hostility: dict[tuple[int, int], float] = {}
    participation: dict[tuple[int, int], int] = {}
    for row in joined.itertuples(index=False):
        if np.isnan(row.styear):
            continue
        start = max(int(row.styear), PANEL_START)
        end = min(int(row.endyear) if not np.isnan(row.endyear) else int(row.styear), PANEL_END)
        if end < start:
            continue
        for year in range(start, end + 1):
            key = (row.cow_ccode, year)
            participation[key] = participation.get(key, 0) + 1
            hostility[key] = 1.0

    # 开战（hostlev=5）与胜负：以“开战年份 + 国家”为键
    onset_next: dict[tuple[int, int], int] = {}
    war_win: dict[tuple[int, int], float] = {}
    wars = joined[joined["hostlev"] >= 5]
    for row in wars.itertuples(index=False):
        if np.isnan(row.styear):
            continue
        start = int(row.styear)
        if start - 1 >= PANEL_START:
            onset_next[(row.cow_ccode, start - 1)] = 1
        outcome = row.outcome
        win = np.nan
        if outcome in (1, 4):  # 胜利 / 对方屈服
            win = 1.0 if row.sidea == 1 else 0.0
        elif outcome in (2, 3):
            win = 0.0 if row.sidea == 1 else 1.0
        # 同一场战争可能拆成多场争端（outcome=9 表示并入既有战争），
        # 已判定的胜负不允许被后续未知结果覆盖。
        key = (row.cow_ccode, start)
        if key not in war_win or (np.isnan(war_win[key]) and not np.isnan(win)):
            war_win[key] = win

    keys = sorted({k for k in hostility} | {k for k in onset_next})
    rows = []
    for cow_ccode, year in keys:
        rows.append(
            {
                "cow_ccode": cow_ccode,
                "year": year,
                "mid_hostility": hostility.get((cow_ccode, year), 0.0),
                "mid_participation": participation.get((cow_ccode, year), 0),
                "war_onset_next": float(onset_next.get((cow_ccode, year), 0)),
                "war_win": war_win.get((cow_ccode, year), np.nan),
            }
        )
    return pd.DataFrame(rows)


def add_indices(panel: pd.DataFrame) -> pd.DataFrame:
    """四维宏观指标：同国扩展窗口 z 分数映射到 0–100（50 = 该国历史均值）。"""
    panel = panel.sort_values(["cow_ccode", "year"]).copy()
    g = panel.groupby("cow_ccode")

    panel["economy_idx"] = to_index(g["pec_growth"].transform(expanding_zscore))

    mil_components = (
        g["milex_ratio"].transform(lambda s: expanding_zscore(np.log1p(s)))
        + g["milper_ratio"].transform(expanding_zscore)
    ) / 2.0
    panel["military_idx"] = to_index(mil_components)

    panel["society_idx"] = to_index(
        (
            g["upop_ratio"].transform(expanding_zscore)
            + g["tpop_growth"].transform(expanding_zscore)
        )
        / 2.0
    )

    # 外交：联盟越多、敌对越低 → 指数越高
    panel["diplomacy_idx"] = to_index(
        (
            g["alliance_count"].transform(expanding_zscore)
            - g["mid_hostility"].transform(expanding_zscore)
        )
        / 2.0
    )
    return panel


def add_lags(panel: pd.DataFrame) -> pd.DataFrame:
    """lag1..3 = 该国前 1..3 年的 cinc（国力份额自回归项）；另附四维指标与滑块特征滞后。"""
    panel = panel.sort_values(["cow_ccode", "year"]).copy()
    g = panel.groupby("cow_ccode")
    for k in (1, 2, 3):
        panel[f"lag{k}"] = g["cinc"].shift(k)
    for col in ("economy_idx", "military_idx", "society_idx", "diplomacy_idx"):
        panel[f"{col}_lag1"] = g[col].shift(1)
    panel["milex_ratio_lag1"] = g["milex_ratio"].shift(1)
    panel["milper_ratio_lag1"] = g["milper_ratio"].shift(1)
    panel["cinc_lag1"] = g["cinc"].shift(1)
    return panel


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def build_dataset(force: bool = False) -> pd.DataFrame:
    nmc = load_nmc(force)
    alliances = load_alliances(force)
    mida, midb = load_mid(force)

    panel = build_panel(nmc)
    alliance_feat = build_alliance_features(alliances)
    mid_feat = build_mid_features(mida, midb)

    panel = panel.merge(alliance_feat, on=["cow_ccode", "year"], how="left")
    panel = panel.merge(mid_feat, on=["cow_ccode", "year"], how="left")
    panel["alliance_count"] = panel["alliance_count"].fillna(0).astype(int)
    panel["defense_alliance_count"] = panel["defense_alliance_count"].fillna(0).astype(int)
    panel["mid_hostility"] = panel["mid_hostility"].fillna(0.0)
    panel["mid_participation"] = panel["mid_participation"].fillna(0).astype(int)
    panel["war_onset_next"] = panel["war_onset_next"].fillna(0).astype(int)

    # 最后一年没有 y+1 观测 → 目标不可知
    panel.loc[panel["year"] >= PANEL_END, "war_onset_next"] = np.nan

    # 跨表前向填充：四维指标需要联盟/冲突列先就位。只用过去观测（ffill），
    # 序列开头的空值按“无记录”补 0。
    panel = panel.sort_values(["cow_ccode", "year"])
    for col in ("alliance_count", "defense_alliance_count", "mid_hostility", "mid_participation"):
        panel[col] = panel.groupby("cow_ccode")[col].transform(lambda s: s.ffill().fillna(0.0))
    panel = add_indices(panel)
    panel = add_lags(panel)

    panel["country_code"] = panel["country_code"].astype(str)
    panel["map_code"] = panel["map_code"].astype(str)
    return panel[OUTPUT_COLUMNS].reset_index(drop=True)


def validate(panel: pd.DataFrame) -> None:
    assert not panel.empty, "era3.csv 为空"
    missing = [c for c in OUTPUT_COLUMNS if c not in panel.columns]
    assert not missing, f"缺少列: {missing}"
    assert panel["country_code"].nunique() >= 20, "国家数不足 20"
    assert panel["year"].between(PANEL_START, PANEL_END).all()
    deu = panel[(panel["country_code"] == "DEU") & panel["year"].between(1905, 1918)]
    assert len(deu) == 14, f"DEU 1905–1918 行数异常: {len(deu)}"
    assert deu["cinc"].notna().all() and deu["milex_ratio"].notna().all(), "DEU 关键序列有缺失"
    for code in ("DEU", "GBR", "FRA", "RUS", "AUT", "ITA", "USA", "JPN", "TUR"):
        assert code in set(panel["country_code"]), f"缺少核心国家 {code}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="强制重新下载/解压原始数据")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_dataset(force=args.force)
    validate(panel)

    out = PROCESSED_DIR / "era3.csv"
    panel.to_csv(out, index=False, encoding="utf-8")
    print(
        f"[done] {out.relative_to(ROOT)} rows={len(panel)} countries={panel['country_code'].nunique()} "
        f"years={panel['year'].min()}–{panel['year'].max()} cols={len(panel.columns)}"
    )
    print(f"[time] {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
