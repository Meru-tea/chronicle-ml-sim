"""第 4 章 · 现代金融：World Bank WDI -> data/processed/era4.csv

真实来源
--------
世界银行官方 WDI REST API v2（同一主机的批量 CSV 出口，避免逐国 JSON 查询的超时）：
https://api.worldbank.org/v2/en/indicator/<INDICATOR>?downloadformat=csv

拉取的 11 个真实指标：
- NY.GDP.MKTP.KD.ZG  GDP 增速
- FP.CPI.TOTL.ZG     CPI 通胀
- SL.UEM.TOTL.ZS     失业率（ILO 模型估计）
- NE.CON.GOVT.ZS     政府最终消费支出（% GDP）
- GB.XPD.RSDV.GD.ZS  研发支出（% GDP）
- SE.XPD.TOTL.GD.ZS  教育支出（% GDP）
- NE.TRD.GNFS.ZS     贸易开放度（% GDP）
- FR.INR.RINR        实际利率
- FI.RES.TOTL.MO     外汇储备（月进口额）
- BN.CAB.XOKA.GD.ZS  经常账户（% GDP）
- MS.MIL.XPND.GD.ZS  军费支出（% GDP，用于 military_idx 的真实分量）

面板：47 个经济体 × 1970–2022。缺失仅在**同国年度序列内**插值（缺口 ≤3 年），
不外推；指数用同国扩展窗口 z 分数映射到 0–100。

目标（均为 y+1，严格后视）：
- `next_gdp_growth` / `next_cpi` / `next_unemployment`
- `crisis_onset` = 下一年 GDP 增速 ≤ −2% 或 CPI ≥ 10% 或失业率上升 ≥2 个百分点
- `war_win` = 金融博弈胜出代理：下一年 GDP 增速 > 0 且 CPI < 10%

用法：
    python ml_pipeline/fetch_era4_wdi.py [--force]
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
    download,
    ez,
    interp_limited,
    internet_zip_csv,
    to_index,
    zmean,
)

# 世行官方 API v2 的批量 CSV 出口；与
# https://api.worldbank.org/v2/country/<CODES>/indicator/<CODE>?format=json&date=1970:2022&per_page=20000
# 同源同数据，但避免 47 国 × 11 指标的逐条 JSON 查询超时。
API_TEMPLATE = "https://api.worldbank.org/v2/en/indicator/{code}?downloadformat=csv"
PANEL_START, PANEL_END = 1970, 2022
RAW_SUBDIR = RAW_DIR / "wdi"

# 47 个主要经济体（ISO3）。覆盖 G7、东亚、东南亚、拉美、南亚、中东欧与资源型经济体。
COUNTRIES = [
    "KOR", "USA", "JPN", "CHN", "DEU", "GBR", "FRA", "ITA", "CAN", "AUS",
    "THA", "IDN", "MYS", "PHL", "SGP", "MEX", "BRA", "ARG", "TUR", "IND",
    "SWE", "NLD", "ESP", "POL", "AUT", "BEL", "CHE", "DNK", "FIN", "NOR",
    "PRT", "GRC", "IRL", "ISR", "SAU", "ZAF", "RUS", "UKR", "CZE", "HUN",
    "CHL", "COL", "PER", "NZL", "EGY", "NGA", "VNM",
]

INDICATORS = [
    ("gdp_growth", "NY.GDP.MKTP.KD.ZG"),
    ("cpi", "FP.CPI.TOTL.ZG"),
    ("unemployment", "SL.UEM.TOTL.ZS"),
    ("govt_consumption", "NE.CON.GOVT.ZS"),
    ("rd_expenditure", "GB.XPD.RSDV.GD.ZS"),
    ("education_expenditure", "SE.XPD.TOTL.GD.ZS"),
    ("trade_openness", "NE.TRD.GNFS.ZS"),
    ("real_interest_rate", "FR.INR.RINR"),
    ("reserves_months", "FI.RES.TOTL.MO"),
    ("current_account", "BN.CAB.XOKA.GD.ZS"),
    ("military_expenditure", "MS.MIL.XPND.GD.ZS"),
]

RAW_COLUMNS = [name for name, _ in INDICATORS]
POLICY_COLUMNS = ["fiscal_stimulus", "monetary_tightening", "tech_rd", "social_safety", "capital_openness"]

OUTPUT_COLUMNS = [
    "country_code",
    "country_name",
    "year",
    *RAW_COLUMNS,
    "economy_idx",
    "military_idx",
    "society_idx",
    "diplomacy_idx",
    *POLICY_COLUMNS,
    "next_gdp_growth",
    "next_cpi",
    "next_unemployment",
    "crisis_onset",
    "war_win",
    "lag1",
    "lag2",
    "lag3",
    "group_id",
]


def fetch_indicator(name: str, code: str, force: bool) -> pd.DataFrame:
    path = download(
        API_TEMPLATE.format(code=code),
        RAW_SUBDIR / f"{code}.zip",
        force=force,
        min_bytes=1024,
        retries=5,
    )
    frame = internet_zip_csv(path)
    year_cols = [c for c in frame.columns if str(c).isdigit()]
    frame = frame[frame["Country Code"].isin(COUNTRIES)].copy()
    long = frame.melt(
        id_vars=["Country Code", "Country Name"],
        value_vars=year_cols,
        var_name="year",
        value_name=name,
    )
    long["year"] = long["year"].astype(int)
    long[name] = pd.to_numeric(long[name], errors="coerce")
    long = long[long["year"].between(PANEL_START, PANEL_END)]
    long = long.rename(columns={"Country Code": "country_code", "Country Name": "country_name"})
    return long[["country_code", "country_name", "year", name]]


def build_raw_panel(force: bool) -> pd.DataFrame:
    panel: pd.DataFrame | None = None
    for name, code in INDICATORS:
        frame = fetch_indicator(name, code, force)
        if panel is None:
            panel = frame
        else:
            panel = panel.merge(frame[["country_code", "year", name]], on=["country_code", "year"], how="outer")
    assert panel is not None
    names = panel.groupby("country_code")["country_name"].first()
    panel["country_name"] = panel["country_code"].map(names)
    panel = panel.sort_values(["country_code", "year"]).reset_index(drop=True)
    return panel


def clean_panel(panel: pd.DataFrame) -> pd.DataFrame:
    # 同国年度序列内短缺口插值；长缺口保留 NaN，和外推绝缘。
    for col in RAW_COLUMNS:
        panel[col] = panel.groupby("country_code")[col].transform(
            lambda s: interp_limited(s, max_gap=3)
        )
    group = panel.groupby("country_code", sort=False)
    for k in (1, 2, 3):
        panel[f"lag{k}"] = group["gdp_growth"].shift(k)

    panel["next_gdp_growth"] = group["gdp_growth"].shift(-1)
    panel["next_cpi"] = group["cpi"].shift(-1)
    panel["next_unemployment"] = group["unemployment"].shift(-1)

    flag_growth = panel["next_gdp_growth"] <= -2.0
    flag_inflation = panel["next_cpi"] >= 10.0
    flag_unemployment = (panel["next_unemployment"] - panel["unemployment"]) >= 2.0
    any_flag = flag_growth | flag_inflation | flag_unemployment
    all_missing = (
        panel["next_gdp_growth"].isna()
        & panel["next_cpi"].isna()
        & panel["next_unemployment"].isna()
    )
    panel["crisis_onset"] = np.where(all_missing, np.nan, any_flag.astype(float))

    known = panel["next_gdp_growth"].notna() & panel["next_cpi"].notna()
    panel["war_win"] = np.where(
        known,
        ((panel["next_gdp_growth"] > 0) & (panel["next_cpi"] < 10)).astype(float),
        np.nan,
    )
    return panel


def add_indices(panel: pd.DataFrame) -> pd.DataFrame:
    group = panel.groupby("country_code", sort=False)

    panel["economy_idx"] = to_index(
        zmean(
            group["gdp_growth"].transform(ez),
            -group["cpi"].transform(ez),
            -group["unemployment"].transform(ez),
        )
    )
    panel["military_idx"] = to_index(group["military_expenditure"].transform(ez))
    panel["society_idx"] = to_index(
        zmean(
            group["education_expenditure"].transform(ez),
            -group["unemployment"].transform(ez),
        )
    )
    panel["diplomacy_idx"] = to_index(
        zmean(
            group["trade_openness"].transform(ez),
            group["current_account"].transform(ez),
            group["reserves_months"].transform(ez),
        )
    )

    panel["fiscal_stimulus"] = to_index(
        zmean(
            group["govt_consumption"].transform(ez),
            group["gdp_growth"].transform(ez),
        )
    )
    panel["monetary_tightening"] = to_index(
        zmean(
            group["real_interest_rate"].transform(ez),
            -group["cpi"].transform(ez),
        )
    )
    panel["tech_rd"] = to_index(group["rd_expenditure"].transform(ez))
    panel["social_safety"] = to_index(
        zmean(
            group["education_expenditure"].transform(ez),
            -group["unemployment"].transform(ez),
        )
    )
    panel["capital_openness"] = to_index(
        zmean(
            group["trade_openness"].transform(ez),
            group["reserves_months"].transform(ez),
            group["current_account"].transform(ez),
        )
    )
    return panel


def build_dataset(force: bool = False) -> pd.DataFrame:
    raw = build_raw_panel(force)
    # 保证每个国家都有完整的 1970–2022 年度网格，shift 才是真正的“下一年”。
    full = (
        pd.MultiIndex.from_product(
            [sorted(raw["country_code"].unique()), range(PANEL_START, PANEL_END + 1)],
            names=["country_code", "year"],
        )
        .to_frame(index=False)
        .merge(raw, on=["country_code", "year"], how="left")
    )
    full["country_name"] = full["country_code"].map(
        raw.groupby("country_code")["country_name"].first()
    )
    full = full.sort_values(["country_code", "year"]).reset_index(drop=True)

    panel = clean_panel(full)
    panel = add_indices(panel)

    out = panel[
        [
            "country_code",
            "country_name",
            "year",
            *RAW_COLUMNS,
            "economy_idx",
            "military_idx",
            "society_idx",
            "diplomacy_idx",
            *POLICY_COLUMNS,
            "next_gdp_growth",
            "next_cpi",
            "next_unemployment",
            "crisis_onset",
            "war_win",
            "lag1",
            "lag2",
            "lag3",
        ]
    ].copy()
    out["year"] = out["year"].astype(int)
    out["group_id"] = out["country_code"]
    return out.reset_index(drop=True)


def validate(panel: pd.DataFrame) -> None:
    assert not panel.empty, "era4.csv 为空"
    missing = [c for c in OUTPUT_COLUMNS if c not in panel.columns]
    assert not missing, f"缺少列: {missing}"
    assert panel["country_code"].nunique() >= 35, "国家数不足 35"
    assert panel["year"].between(PANEL_START, PANEL_END).all()
    assert not panel.duplicated(["country_code", "year"]).any()
    assert panel["group_id"].notna().all()

    all_nan = [c for c in OUTPUT_COLUMNS if panel[c].isna().all()]
    assert not all_nan, f"存在全 NaN 列: {all_nan}"

    for col in ("economy_idx", "military_idx", "society_idx", "diplomacy_idx", *POLICY_COLUMNS):
        assert panel[col].between(0, 100).all(), f"{col} 越界"
    assert panel["crisis_onset"].dropna().isin([0.0, 1.0]).all()
    assert panel["crisis_onset"].dropna().nunique() == 2
    assert panel["war_win"].dropna().isin([0.0, 1.0]).all()
    assert panel["war_win"].dropna().nunique() == 2

    korea = panel[(panel["country_code"] == "KOR") & panel["year"].between(1990, 2006)]
    assert len(korea) == 17, f"KOR 1990–2006 行数异常: {len(korea)}"
    assert korea["gdp_growth"].notna().all(), "KOR 1990–2006 GDP 增速缺失"
    assert korea.loc[korea["year"] == 1998, "gdp_growth"].iloc[0] < -3.0, "KOR 1998 未出现 GDP 骤降"
    assert korea.loc[korea["year"] == 1998, "cpi"].iloc[0] > 4.0, "KOR 1998 未出现 CPI 飙升"
    assert korea.loc[korea["year"] == 1999, "gdp_growth"].iloc[0] > 3.0, "KOR 1999 未出现复苏"
    assert korea.loc[korea["year"] == 1997, "crisis_onset"].iloc[0] == 1.0, "KOR 1997 未标记危机前夜"

    # 目标列必须等于下一年的真实观测（无错位/泄漏）。
    sample = panel[panel["country_code"] == "USA"].set_index("year")
    for year in (1997, 2000, 2008):
        if year in sample.index and year + 1 in sample.index:
            assert np.isclose(
                sample.loc[year, "next_gdp_growth"], sample.loc[year + 1, "gdp_growth"]
            ), f"USA {year} next_gdp_growth 错位"
            assert np.isclose(
                sample.loc[year + 1, "lag1"], sample.loc[year, "gdp_growth"]
            ), f"USA {year + 1} lag1 错位"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="强制重新下载 WDI 指标")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_dataset(force=args.force)
    validate(panel)

    out_path = PROCESSED_DIR / "era4.csv"
    panel.to_csv(out_path, index=False, encoding="utf-8")
    print(
        f"[done] {out_path} rows={len(panel)} countries={panel['country_code'].nunique()} "
        f"years={panel['year'].min()}..{panel['year'].max()} cols={len(panel.columns)}"
    )
    print(f"[src ] {API_TEMPLATE.format(code='NY.GDP.MKTP.KD.ZG')} … (11 indicators)")
    print(f"[time] {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
