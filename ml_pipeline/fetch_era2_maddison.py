"""第 2 章 · 中世纪与文艺复兴：Maddison 2023 + Seshat -> data/processed/era2.csv

真实来源
--------
1. Maddison Project Database 2023（GGDC / DataverseNL, doi:10.34894/INZBF2）
   https://dataverse.nl/api/access/datafile/421302  （mpd2023_web.xlsx，4.90 MB）
   使用 `Full data` 工作表：countrycode / country / region / year / gdppc / pop。
2. Seshat Equinox 2022（GitHub `datasets/seshat`）的百年切片，用于补足
   中世纪—文艺复兴的制度、商业、海军与公共卫生代理；与 Maddison 按
   “国家 → Seshat NGA + 世纪”关联。

面板
----
- 年份 1000–1750，实际输出由观测区间决定（MPD 人口基准止于 1700，故多数国家止于 1700）。
- 12 个国家/地区：GBR, FRA, DEU, ITA, ESP, NLD, POL, SWE, TUR, PRT, BEL, EGY。
  Greece 在 MPD 2023 中 1000–1750 没有 gdppc 观测，按“禁止捏造”原则剔除并在 README 说明。
- `gdppc` 仅在同一国家内部、且缺口 ≤60 年的区间做线性插值；人口缺口 ≤600 年
  （MPD 前现代只有 1000/1500/1600/1700 四个基准点）。绝不外推，`gdppc_interp` /
  `pop_interp` 标记插值行。
- 四维指数用同国扩展窗口 z 分数映射到 0–100；目标与滞后均为 y+1 / y−1…y−3。
- `crisis_event` = 下一年人均 GDP 增速 ≤ −2%。
- `war_win` = Seshat 同 NGA 政体在该世纪有外部战争且下一世纪疆域扩大（1/0）；
  无直接 Seshat 匹配时为 NaN，不用区域代理伪造战争结果。
- `group_id = country_code`，供 GroupKFold 按国家切分。

用法：
    python ml_pipeline/fetch_era2_maddison.py [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_pipeline.fetch_common import (  # noqa: E402
    PROCESSED_DIR,
    RAW_DIR,
    add_seshat_policy_scores,
    download,
    ez,
    interp_limited,
    safe_pct_change,
    to_index,
    zmean,
)

MPD_URL = "https://dataverse.nl/api/access/datafile/421302"
MPD_DOI = "https://doi.org/10.34894/INZBF2"
MPD_FILE = "mpd2023_web.xlsx"

SESHAT_URL = "https://raw.githubusercontent.com/datasets/seshat/main/Equinox_on_GitHub_June9_2022.xlsx"
SESHAT_FILE = "seshat_equinox_2022.xlsx"

PANEL_START, PANEL_END = 1000, 1750
MIN_YEAR, MAX_YEAR = 1000, 1700

COUNTRIES = {
    "GBR": "United Kingdom",
    "FRA": "France",
    "DEU": "Germany",
    "ITA": "Italy",
    "ESP": "Spain",
    "NLD": "Netherlands",
    "POL": "Poland",
    "SWE": "Sweden",
    "TUR": "Turkey",
    "PRT": "Portugal",
    "BEL": "Belgium",
    "EGY": "Egypt",
}

# Maddison 国家 -> Seshat NGA（政体核心区）。只有 4 个直接匹配；
# 其余欧洲国家用同世纪 Paris Basin + Latium 的实测均值作区域代理，并标记 matched=0。
SESHAT_MAP = {
    "FRA": "Paris Basin",
    "ITA": "Latium",
    "TUR": "Konya Plain",
    "EGY": "Upper Egypt",
}

POLICY_COLUMNS = ["overseas_trade", "public_health", "guild_tax", "fleet_academy"]

OUTPUT_COLUMNS = [
    "country_code",
    "country_name",
    "region",
    "year",
    "gdppc",
    "pop",
    "gdppc_growth",
    "pop_growth",
    "gdppc_interp",
    "pop_interp",
    "economy_idx",
    "military_idx",
    "society_idx",
    "diplomacy_idx",
    "overseas_trade",
    "public_health",
    "guild_tax",
    "fleet_academy",
    "seshat_matched",
    "seshat_nga",
    "seshat_polity_id",
    "seshat_polity_name",
    "seshat_external_war",
    "seshat_miltech",
    "prosperity_tier",
    "prosperity_high",
    "next_gdppc_growth",
    "crisis_event",
    "war_win",
    "lag1",
    "lag2",
    "lag3",
    "group_id",
]


def load_mpd(force: bool) -> pd.DataFrame:
    path = download(MPD_URL, RAW_DIR / MPD_FILE, force=force, min_bytes=1_000_000)
    frame = pd.read_excel(path, sheet_name="Full data")
    frame = frame[["countrycode", "country", "region", "year", "gdppc", "pop"]].copy()
    frame = frame.drop_duplicates(["countrycode", "year"], keep="first")
    return frame


def load_seshat(force: bool) -> pd.DataFrame:
    path = download(SESHAT_URL, RAW_DIR / SESHAT_FILE, force=force, min_bytes=1_000_000)
    ts = pd.read_excel(path, sheet_name="TSDat123").replace(-999, np.nan)
    pol = pd.read_excel(path, sheet_name="Polities")
    spc = pd.read_excel(path, sheet_name="SPC_MilTech").replace(-999, np.nan)
    frame = ts.merge(
        pol[["NGA", "PolID", "PolName", "Start", "End"]],
        on=["NGA", "PolID"],
        how="left",
        validate="many_to_one",
    )
    frame = frame.merge(
        spc[["NGA", "PolID", "Time", "SPC", "MilTech"]],
        on=["NGA", "PolID", "Time"],
        how="left",
        validate="one_to_one",
    )
    return frame.sort_values(["NGA", "PolID", "Time"]).reset_index(drop=True)


def build_seshat_century(seshat: pd.DataFrame) -> pd.DataFrame:
    """每个 NGA × 世纪一行；包含政策滑块、军事实力、外部战争与领土结果。"""
    frame = seshat.copy()
    frame["war_win"] = np.nan
    frame["territory_change_next"] = np.nan
    for _, idx in frame.groupby(["NGA", "PolID"], sort=False).groups.items():
        sub = frame.loc[idx].sort_values("Time")
        nxt = sub["PolTerr"].shift(-1)
        change = (nxt / sub["PolTerr"].replace(0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
        at_war = sub["ExternalW"].fillna(0.0) >= 0.5
        frame.loc[sub.index, "territory_change_next"] = change
        frame.loc[sub.index, "war_win"] = np.where(
            at_war & change.notna(), (change > 0).astype(float), np.nan
        )

    policies = add_seshat_policy_scores(frame)
    for col in POLICY_COLUMNS:
        frame[col] = policies[col]

    frame["century"] = (frame["Time"] // 100) * 100
    selected = frame[
        frame["NGA"].isin(SESHAT_MAP.values())
        & frame["century"].between(MIN_YEAR, MAX_YEAR)
    ].copy()
    # 同一 NGA 同世纪若因政体切换出现多行，保留编码完成度最高的一行。
    selected = selected.sort_values(["NGA", "century", "PropCoded"])
    selected = selected.drop_duplicates(["NGA", "century"], keep="last")

    out = pd.DataFrame(
        {
            "seshat_nga": selected["NGA"].astype(str),
            "century": selected["century"].astype(int),
            "seshat_polity_id": selected["PolID"].astype(str),
            "seshat_polity_name": selected["PolName"].astype(str),
            "seshat_external_war": selected["ExternalW"],
            "seshat_miltech": selected["MilTech"],
            "seshat_prop_coded": selected["PropCoded"],
            "war_win": selected["war_win"],
        }
    )
    for col in POLICY_COLUMNS:
        out[col] = selected[col].to_numpy()
    return out.reset_index(drop=True)


def build_country_panel(mpd: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for code in COUNTRIES:
        source = mpd[mpd["countrycode"] == code].set_index("year")
        if source.empty:
            raise ValueError(f"MPD 2023 缺少国家 {code}")
        grid = pd.DataFrame({"year": np.arange(PANEL_START, PANEL_END + 1)}).set_index("year")
        grid["gdppc_raw"] = source["gdppc"].reindex(grid.index)
        grid["pop_raw"] = source["pop"].reindex(grid.index)
        grid["gdppc"] = interp_limited(grid["gdppc_raw"], max_gap=60)
        grid["pop"] = interp_limited(grid["pop_raw"], max_gap=600)
        grid["gdppc_interp"] = grid["gdppc_raw"].isna() & grid["gdppc"].notna()
        grid["pop_interp"] = grid["pop_raw"].isna() & grid["pop"].notna()
        grid["gdppc_growth"] = safe_pct_change(grid["gdppc"])
        grid["pop_growth"] = safe_pct_change(grid["pop"])

        # 滞后在完整年度网格上计算，跨长缺口自然为 NaN，不会把 1000 年当成 1251 年。
        for k in (1, 2, 3):
            grid[f"lag{k}"] = grid["gdppc"].shift(k)

        grid = grid[grid["gdppc"].notna() & grid["pop"].notna()].copy()
        grid["country_code"] = code
        grid["country_name"] = COUNTRIES[code]
        grid["region"] = source["region"].dropna().iloc[0] if source["region"].notna().any() else ""
        parts.append(grid.reset_index())

    panel = pd.concat(parts, ignore_index=True)
    return panel.sort_values(["country_code", "year"]).reset_index(drop=True)


def add_indices(panel: pd.DataFrame) -> pd.DataFrame:
    group = panel.groupby("country_code", sort=False)
    panel["economy_idx"] = to_index(
        zmean(
            group["gdppc_growth"].transform(ez),
            group["gdppc"].transform(lambda s: ez(np.log(s))),
        )
    )
    # 军事实力 = 总产出（gdppc × pop，财政/动员规模）的对数扩展 z 分数。
    total_output = np.log(panel["gdppc"] * panel["pop"])
    panel["military_idx"] = to_index(
        total_output.groupby(panel["country_code"]).transform(ez)
    )

    panel["society_idx"] = to_index(
        zmean(
            group["pop_growth"].transform(ez),
            group["gdppc"].transform(lambda s: ez(np.log(s))),
        )
    )

    vol = group["gdppc_growth"].transform(
        lambda s: s.rolling(5, min_periods=3).std()
    )
    panel["growth_vol_5y"] = vol
    panel["diplomacy_idx"] = to_index(-vol.groupby(panel["country_code"]).transform(ez))
    return panel


def add_prosperity(panel: pd.DataFrame) -> pd.DataFrame:
    group = panel.groupby("country_code", sort=False)
    q1 = group["gdppc"].transform(lambda s: s.expanding(min_periods=10).quantile(1 / 3))
    q2 = group["gdppc"].transform(lambda s: s.expanding(min_periods=10).quantile(2 / 3))
    tier = pd.Series(
        np.where(panel["gdppc"] <= q1, 0, np.where(panel["gdppc"] <= q2, 1, 2)),
        index=panel.index,
        dtype="float",
    ).where(q1.notna())
    panel["prosperity_tier"] = tier.astype("Int64")
    panel["prosperity_high"] = (tier == 2).astype("Int64").where(tier.notna())
    return panel


def attach_seshat(panel: pd.DataFrame, century: pd.DataFrame) -> pd.DataFrame:
    panel["century"] = (panel["year"] // 100) * 100
    panel["seshat_nga"] = panel["country_code"].map(SESHAT_MAP)

    panel = panel.merge(
        century,
        on=["seshat_nga", "century"],
        how="left",
        suffixes=("", "_seshat"),
    )
    panel["seshat_matched"] = panel["seshat_nga"].notna().astype(int)

    # 无直接 NGA 的欧洲国家：用 Paris Basin + Latium 同世纪实测均值做区域代理。
    euro = (
        century[century["seshat_nga"].isin(["Paris Basin", "Latium"])]
        .groupby("century")[POLICY_COLUMNS + ["seshat_external_war", "seshat_miltech"]]
        .mean()
        .add_suffix("_proxy")
        .reset_index()
    )
    panel = panel.merge(euro, on="century", how="left")
    unmatched = panel["seshat_nga"].isna()
    for col in POLICY_COLUMNS + ["seshat_external_war", "seshat_miltech"]:
        proxy_col = f"{col}_proxy"
        panel.loc[unmatched, col] = panel.loc[unmatched, proxy_col]
    panel = panel.drop(columns=[c for c in panel.columns if c.endswith("_proxy")])
    return panel


def add_targets(panel: pd.DataFrame) -> pd.DataFrame:
    group = panel.groupby("country_code", sort=False)
    panel["next_gdppc_growth"] = group["gdppc_growth"].shift(-1)
    panel["crisis_event"] = np.where(
        panel["next_gdppc_growth"].notna(),
        (panel["next_gdppc_growth"] <= -0.02).astype(float),
        np.nan,
    )
    return panel


def build_dataset(force: bool = False) -> pd.DataFrame:
    mpd = load_mpd(force)
    seshat = load_seshat(force)
    century = build_seshat_century(seshat)

    panel = build_country_panel(mpd)
    panel = attach_seshat(panel, century)
    panel = add_indices(panel)
    panel = add_prosperity(panel)
    panel = add_targets(panel)

    # 目标行必须以真实国家—年存在；剔除 Seshat 未覆盖世纪（理论上 1000–1700 全覆盖）。
    panel = panel[panel["year"].between(MIN_YEAR, MAX_YEAR)].copy()
    # 少于 20 行的国家没有可用的时间序列折，剔除（当前所有保留国家均 ≥25 行）。
    counts = panel.groupby("country_code")["year"].transform("size")
    panel = panel[counts >= 20].copy()

    out = pd.DataFrame(
        {
            "country_code": panel["country_code"],
            "country_name": panel["country_name"],
            "region": panel["region"],
            "year": panel["year"].astype(int),
            "gdppc": panel["gdppc"],
            "pop": panel["pop"],
            "gdppc_growth": panel["gdppc_growth"],
            "pop_growth": panel["pop_growth"],
            "gdppc_interp": panel["gdppc_interp"].astype(int),
            "pop_interp": panel["pop_interp"].astype(int),
            "economy_idx": panel["economy_idx"],
            "military_idx": panel["military_idx"],
            "society_idx": panel["society_idx"],
            "diplomacy_idx": panel["diplomacy_idx"],
            "overseas_trade": panel["overseas_trade"],
            "public_health": panel["public_health"],
            "guild_tax": panel["guild_tax"],
            "fleet_academy": panel["fleet_academy"],
            "seshat_matched": panel["seshat_matched"].astype(int),
            "seshat_nga": panel["seshat_nga"],
            "seshat_polity_id": panel["seshat_polity_id"],
            "seshat_polity_name": panel["seshat_polity_name"],
            "seshat_external_war": panel["seshat_external_war"],
            "seshat_miltech": panel["seshat_miltech"],
            "prosperity_tier": panel["prosperity_tier"],
            "prosperity_high": panel["prosperity_high"],
            "next_gdppc_growth": panel["next_gdppc_growth"],
            "crisis_event": panel["crisis_event"],
            "war_win": panel["war_win"],
            "lag1": panel["lag1"],
            "lag2": panel["lag2"],
            "lag3": panel["lag3"],
            "group_id": panel["country_code"],
        }
    )
    return out.sort_values(["country_code", "year"]).reset_index(drop=True)


def validate(panel: pd.DataFrame) -> None:
    assert not panel.empty, "era2.csv 为空"
    missing = [c for c in OUTPUT_COLUMNS if c not in panel.columns]
    assert not missing, f"缺少列: {missing}"
    assert panel["country_code"].nunique() >= 10, "国家数不足 10"
    assert len(panel) >= 2500, f"行数异常: {len(panel)}"
    assert panel["year"].between(PANEL_START, MAX_YEAR).all()
    assert not panel.duplicated(["country_code", "year"]).any()
    assert panel["group_id"].notna().all()

    all_nan = [c for c in OUTPUT_COLUMNS if panel[c].isna().all()]
    assert not all_nan, f"存在全 NaN 列: {all_nan}"

    assert panel["crisis_event"].dropna().isin([0.0, 1.0]).all()
    assert panel["crisis_event"].dropna().nunique() == 2
    assert panel["war_win"].dropna().isin([0.0, 1.0]).all()
    assert panel["war_win"].dropna().nunique() == 2, "war_win 只有单一类别"
    assert set(panel["seshat_matched"].unique()) == {0, 1}
    assert panel["prosperity_tier"].dropna().isin([0, 1, 2]).all()

    for col in ("economy_idx", "military_idx", "society_idx", "diplomacy_idx"):
        assert panel[col].between(0, 100).all(), f"{col} 越界"
    for col in POLICY_COLUMNS:
        assert panel[col].between(0, 100).all(), f"{col} 越界"
    for code in ("GBR", "FRA", "ITA", "DEU", "ESP", "NLD", "POL", "SWE", "TUR"):
        assert code in set(panel["country_code"]), f"缺少核心国家 {code}"

    # 防泄露：目标 = 下一年同国真实增速；lag1 = 上一年同国 gdppc（仅连续年份）。
    for code in ("GBR", "FRA", "TUR"):
        sub = panel[panel["country_code"] == code].set_index("year")
        for year in sub.index:
            if year + 1 in sub.index:
                assert np.isclose(
                    sub.loc[year, "next_gdppc_growth"], sub.loc[year + 1, "gdppc_growth"]
                ), f"{code} {year} next_gdppc_growth 错位"
            if year - 1 in sub.index:
                assert np.isclose(sub.loc[year, "lag1"], sub.loc[year - 1, "gdppc"]), (
                    f"{code} {year} lag1 错位"
                )
        edges = sub.iloc[[0, -1]]["gdppc_interp"]
        assert (edges == 0).all(), f"{code} 首/末观测被插值外推"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="强制重新下载 MPD/Seshat")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_dataset(force=args.force)
    validate(panel)

    out_path = PROCESSED_DIR / "era2.csv"
    panel.to_csv(out_path, index=False, encoding="utf-8")
    print(
        f"[done] {out_path} rows={len(panel)} countries={panel['country_code'].nunique()} "
        f"years={panel['year'].min()}..{panel['year'].max()} cols={len(panel.columns)}"
    )
    print(f"[src ] {MPD_DOI} ; {SESHAT_URL}")
    print(f"[time] {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
