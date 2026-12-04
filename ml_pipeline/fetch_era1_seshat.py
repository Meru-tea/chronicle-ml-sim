"""第 1 章 · 古典时代：Seshat Global History Databank -> data/processed/era1.csv

真实来源
--------
`datasets/seshat`（Seshat 官方公开 GitHub 镜像）中的 Equinox 2022 工作簿：
https://raw.githubusercontent.com/datasets/seshat/main/Equinox_on_GitHub_June9_2022.xlsx
上游说明：https://github.com/datasets/seshat

使用工作表
----------
- `Polities`：NGA / PolID / PolName / Start / End（444 条政体记录）
- `TSDat123`：373 个政体 × 156 个百年切片的原始编码（人口、疆域、行政层级、
  军事层级、基建、货币、军事技术、战争类型等 168 列）
- `AggrSCWarAgriRelig`：Seshat 官方聚合社会复杂度分量（Pop/Terr/Cap/Hier/Gov/Infra/Info/Money）
- `SPC_MilTech`：官方 SPC 与军事技术指数

清洗口径
--------
- `-999` 一律视为缺失，绝不当作 0。
- 只保留 PropCoded ≥ 50 的切片（Seshat 官方质量门槛），并截取 Time ≤ 500（上古—古典时代）。
- 缺失值不插值：Seshat 是百年切片，跨切片插值会凭空造出世纪中点的观测。
- 四维指数、政策滑块、社会复杂度均由**扩展窗口** z 分数构造，t 年只使用 ≤t 的切片。
- `crisis_collapse` = 下一世纪社会复杂度下跌 ≥10% 或政体在 100 年内终结。
- `war_win` = 该切片有外部战争（ExternalW ≥ 0.5）且下一世纪疆域扩大（1/0），
  无战争或疆域缺失时为 NaN；这是“领土结果代理”，不是 Seshat 直接编码的战役胜负。
- `group_id = polity_id`，供 GroupKFold 按政体切分，杜绝同政体跨折泄漏。

用法：
    python ml_pipeline/fetch_era1_seshat.py [--force]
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
    to_index,
    zmean,
)

SOURCE_URL = "https://raw.githubusercontent.com/datasets/seshat/main/Equinox_on_GitHub_June9_2022.xlsx"
SOURCE_REPO = "https://github.com/datasets/seshat"
RAW_FILE = "seshat_equinox_2022.xlsx"
PANEL_END = 500
MIN_PROP_CODED = 50

SC_COMPONENTS = {
    "Pop": "log_population",
    "Terr": "log_territory",
    "Cap": "log_capital_pop",
    "Hier": "adm_hierarchy",
    "Gov": "gov_score",
    "Infra": "infra_score",
    "Info": "info_score",
    "Money": "money_score",
}

OUTPUT_COLUMNS = [
    "polity_id",
    "polity_name",
    "nga",
    "year",
    "period_start",
    "period_end",
    "start_year",
    "world_region",
    "complexity",
    "prop_coded",
    "log_population",
    "log_territory",
    "log_capital_pop",
    "adm_hierarchy",
    "gov_score",
    "infra_score",
    "info_score",
    "money_score",
    "social_complexity",
    "economy_idx",
    "military_idx",
    "society_idx",
    "diplomacy_idx",
    "navy_defense",
    "agriculture_infra",
    "civic_admin",
    "league_tribute",
    "agri_productivity",
    "miltech",
    "mil_levels",
    "army_size",
    "defense_score",
    "polity_power",
    "next_social_complexity",
    "sc_change_next",
    "polity_ends_within_100y",
    "crisis_collapse",
    "external_war",
    "territory_change_next",
    "war_win",
    "lag1",
    "lag2",
    "lag3",
    "economy_idx_lag1",
    "military_idx_lag1",
    "society_idx_lag1",
    "diplomacy_idx_lag1",
    "group_id",
]


def load_seshat(force: bool) -> dict[str, pd.DataFrame]:
    path = download(SOURCE_URL, RAW_DIR / RAW_FILE, force=force, min_bytes=1_000_000)
    sheets = pd.read_excel(
        path,
        sheet_name=["TSDat123", "AggrSCWarAgriRelig", "SPC_MilTech", "Polities", "NGAs"],
    )
    for key, frame in sheets.items():
        sheets[key] = frame.replace(-999, np.nan)
    return sheets


def build_base(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ts = sheets["TSDat123"]
    aggr = sheets["AggrSCWarAgriRelig"]
    spc = sheets["SPC_MilTech"]
    pol = sheets["Polities"].rename(columns={"World Region": "world_region"})

    aggr_cols = ["NGA", "PolID", "Time", *SC_COMPONENTS, "Agri", "Defense"]
    df = ts.merge(aggr[aggr_cols], on=["NGA", "PolID", "Time"], how="left", validate="one_to_one")
    df = df.merge(
        spc[["NGA", "PolID", "Time", "SPC", "MilTech"]],
        on=["NGA", "PolID", "Time"],
        how="left",
        validate="one_to_one",
    )
    df = df.merge(
        pol[["NGA", "PolID", "PolName", "Start", "End", "world_region", "Complexity", "Dupl"]],
        on=["NGA", "PolID"],
        how="left",
        validate="many_to_one",
    )
    df = df.sort_values(["Time", "NGA", "PolID"]).reset_index(drop=True)
    df = df.copy()
    df["period_start"] = df["Time"].astype(int)
    df["period_end"] = df["period_start"] + 99
    return df


def add_social_complexity(df: pd.DataFrame) -> pd.DataFrame:
    """八个官方分量各自做扩展窗口 z 分数，再取均值映射到 0–100。"""
    z_parts = []
    for source, target in SC_COMPONENTS.items():
        df[target] = df[source]
        z_parts.append(ez(df[source]).rename(f"z_{target}"))
    z_frame = pd.concat(z_parts, axis=1)
    df["sc_composite_z"] = z_frame.mean(axis=1, skipna=True)
    df["social_complexity"] = to_index(df["sc_composite_z"])
    return df


def add_indices_and_policies(df: pd.DataFrame) -> pd.DataFrame:
    # 经济：农业产出 + 货币复杂度 + 市场存在度
    df["economy_idx"] = to_index(zmean(ez(df["Agri"]), ez(df["Money"]), ez(df["Market"])))
    # 军事：军事技术 + 军事层级 + 军队规模（对数）+ 城防强度
    df["military_idx"] = to_index(
        zmean(
            ez(df["MilTech"]),
            ez(df["MilLev"]),
            ez(np.log1p(df["ArmySize"].clip(lower=0))),
            ez(df["Defense"]),
        )
    )
    # 社会：人口、最大聚落、信息记录、行政层级
    df["society_idx"] = to_index(
        zmean(ez(df["Pop"]), ez(df["Cap"]), ez(df["Info"]), ez(df["Hier"]))
    )
    # 外交：市场联系正向；外部/内部战争强度负向
    df["diplomacy_idx"] = to_index(
        zmean(ez(df["Market"]), -ez(df["ExternalW"]), -ez(df["InternalW"]))
    )
    # 国力：社会复杂度 + 军事技术的综合 z
    df["polity_power"] = to_index(zmean(df["sc_composite_z"], ez(df["MilTech"])))

    policies = add_seshat_policy_scores(df)
    for col in ("navy_defense", "agriculture_infra", "civic_admin", "league_tribute"):
        df[col] = policies[col]
    return df


def add_targets_and_lags(df: pd.DataFrame) -> pd.DataFrame:
    group = df.groupby(["NGA", "PolID"], sort=False)
    df["next_social_complexity"] = group["social_complexity"].shift(-1)
    df["sc_change_next"] = (
        df["next_social_complexity"] / df["social_complexity"].replace(0, np.nan) - 1.0
    )
    df["polity_ends_within_100y"] = (df["End"] <= df["Time"] + 100).astype(int)
    df["crisis_collapse"] = (
        (df["sc_change_next"] <= -0.10) | (df["polity_ends_within_100y"] == 1)
    ).astype(int)

    df["external_war"] = df["ExternalW"]
    df["territory_change_next"] = (
        group["PolTerr"].shift(-1) / df["PolTerr"].replace(0, np.nan) - 1.0
    ).replace([np.inf, -np.inf], np.nan)
    at_war = df["external_war"].fillna(0.0) >= 0.5
    df["war_win"] = np.where(
        at_war & df["territory_change_next"].notna(),
        (df["territory_change_next"] > 0).astype(float),
        np.nan,
    )

    for k in (1, 2, 3):
        df[f"lag{k}"] = group["polity_power"].shift(k)
    for col in ("economy_idx", "military_idx", "society_idx", "diplomacy_idx"):
        df[f"{col}_lag1"] = group[col].shift(1)
    return df


def build_dataset(force: bool = False) -> pd.DataFrame:
    sheets = load_seshat(force)
    df = build_base(sheets)
    df = add_social_complexity(df)
    df = add_indices_and_policies(df)
    df = add_targets_and_lags(df)
    df = df[(df["Time"] <= PANEL_END) & (df["PropCoded"] >= MIN_PROP_CODED)].copy()

    out = pd.DataFrame(
        {
            "polity_id": df["PolID"].astype(str),
            "polity_name": df["PolName"].astype(str),
            "nga": df["NGA"].astype(str),
            "year": df["Time"].astype(int),
            "period_start": df["period_start"].astype(int),
            "period_end": df["period_end"].astype(int),
            "start_year": df["Start"].astype("Int64"),
            "world_region": df["world_region"],
            "complexity": df["Complexity"],
            "prop_coded": df["PropCoded"],
            "log_population": df["log_population"],
            "log_territory": df["log_territory"],
            "log_capital_pop": df["log_capital_pop"],
            "adm_hierarchy": df["adm_hierarchy"],
            "gov_score": df["gov_score"],
            "infra_score": df["infra_score"],
            "info_score": df["info_score"],
            "money_score": df["money_score"],
            "social_complexity": df["social_complexity"],
            "economy_idx": df["economy_idx"],
            "military_idx": df["military_idx"],
            "society_idx": df["society_idx"],
            "diplomacy_idx": df["diplomacy_idx"],
            "navy_defense": df["navy_defense"],
            "agriculture_infra": df["agriculture_infra"],
            "civic_admin": df["civic_admin"],
            "league_tribute": df["league_tribute"],
            "agri_productivity": df["Agri"],
            "miltech": df["MilTech"],
            "mil_levels": df["MilLev"],
            "army_size": df["ArmySize"],
            "defense_score": df["Defense"],
            "polity_power": df["polity_power"],
            "next_social_complexity": df["next_social_complexity"],
            "sc_change_next": df["sc_change_next"],
            "polity_ends_within_100y": df["polity_ends_within_100y"].astype(int),
            "crisis_collapse": df["crisis_collapse"].astype(int),
            "external_war": df["external_war"],
            "territory_change_next": df["territory_change_next"],
            "war_win": df["war_win"],
            "lag1": df["lag1"],
            "lag2": df["lag2"],
            "lag3": df["lag3"],
            "economy_idx_lag1": df["economy_idx_lag1"],
            "military_idx_lag1": df["military_idx_lag1"],
            "society_idx_lag1": df["society_idx_lag1"],
            "diplomacy_idx_lag1": df["diplomacy_idx_lag1"],
            "group_id": df["PolID"].astype(str),
        }
    )
    return out.reset_index(drop=True)


def validate(panel: pd.DataFrame) -> None:
    assert not panel.empty, "era1.csv 为空"
    missing = [c for c in OUTPUT_COLUMNS if c not in panel.columns]
    assert not missing, f"缺少列: {missing}"
    assert len(panel) >= 700, f"行数异常: {len(panel)}"
    assert panel["polity_id"].nunique() >= 150, "政体数不足 150"
    assert panel["nga"].nunique() >= 20, "NGA 区域数不足 20"
    assert panel["year"].max() <= PANEL_END
    assert panel["group_id"].notna().all()
    assert not panel.duplicated(["nga", "polity_id", "year"]).any(), "存在重复政体-世纪行"

    all_nan = [c for c in OUTPUT_COLUMNS if panel[c].isna().all()]
    assert not all_nan, f"存在全 NaN 列: {all_nan}"

    assert panel["crisis_collapse"].isin([0, 1]).all()
    assert panel["crisis_collapse"].nunique() == 2, "crisis_collapse 只有单一类别"
    assert panel["war_win"].dropna().isin([0.0, 1.0]).all()
    assert panel["war_win"].dropna().nunique() == 2, "war_win 只有单一类别"
    for col in ("economy_idx", "military_idx", "society_idx", "diplomacy_idx", "social_complexity"):
        assert panel[col].between(0, 100).all(), f"{col} 越界"
    for col in ("navy_defense", "agriculture_infra", "civic_admin", "league_tribute"):
        vals = panel[col].dropna()
        assert not vals.empty and vals.between(0, 100).all(), f"{col} 越界或全空"

    # 防泄露：lag1 必须等于同 NGA/政体上一世纪行的 polity_power。
    ordered = panel.sort_values(["nga", "polity_id", "year"])
    grp = ordered.groupby(["nga", "polity_id"], sort=False)
    prev_power = grp["polity_power"].shift(1)
    consecutive_prev = grp["year"].diff() == 100
    check = consecutive_prev & ordered["lag1"].notna()
    assert np.allclose(
        ordered.loc[check, "lag1"], prev_power.loc[check], equal_nan=True
    ), "lag1 与上一世纪 polity_power 不一致"
    assert (ordered.loc[ordered["sc_change_next"] <= -0.10, "crisis_collapse"] == 1).all()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="强制重新下载 Seshat 工作簿")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_dataset(force=args.force)
    validate(panel)

    out_path = PROCESSED_DIR / "era1.csv"
    panel.to_csv(out_path, index=False, encoding="utf-8")
    print(
        f"[done] {out_path.relative_to(Path.cwd()) if out_path.is_relative_to(Path.cwd()) else out_path} "
        f"rows={len(panel)} polities={panel['polity_id'].nunique()} ngas={panel['nga'].nunique()} "
        f"years={panel['year'].min()}..{panel['year'].max()} cols={len(panel.columns)}"
    )
    print(f"[src ] {SOURCE_REPO} / Equinox_on_GitHub_June9_2022.xlsx")
    print(f"[time] {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
