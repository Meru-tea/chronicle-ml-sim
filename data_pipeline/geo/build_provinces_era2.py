"""era2（1348 年，黑死病前夕）省份重建。

算法与 ``build_provinces_era1`` 完全一致（同一个 ``run_era_build`` 引擎），
本模块只提供数据表：

* 底图 ``data/maps/world_1400.geojson``（1400 年，最接近 1348 年的公开底图）；
* **HRE 33 实体** 直接读 ``data/maps/era2/hre_entities.geojson``（作为输入地块，
  先按实体归属，再在实体内部 Voronoi 切分），不重绘任何边界；
* ``TERRITORY_BOXES`` 修正 1348 年的关键事实：
  - 威尼斯只有威尼斯城 + 特雷维索（帕多瓦/维罗纳/弗留利/费拉拉不属于威尼斯）；
  - 奥斯曼只占色雷斯 + 比提尼亚（保加利亚属第二保加利亚帝国 ``BULGAR``，
    安纳托利亚内陆归诸贝伊国 / 罗姆残余）；
  - 米兰公国从神圣罗马帝国的伦巴底代牧区里切出；
  - 热那亚＝利古里亚 + 科西嘉北端 + 希俄斯 + 卡法；
  - 教宗国＝罗马 + 拉文纳 + 阿维尼翁（教廷驻地）；
  - 威尼斯海外领地＝克里特、达尔马提亚（扎拉/斯帕拉托）、摩登-科龙、内格罗蓬特。
"""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from data_pipeline.geo.build_provinces_era1 import (
    ERA1_BARRIERS,
    EraSpec,
    run_era_build,
)

#: 底图要素码 -> 归属政体码。
#:
#: 只做「代码归一」：``ARAGN`` 在 ``code_aliases.json`` 里会被解析成剧本短码
#: ``ARA``，而 ``era2_expansion.json`` 与旧存档都用 ``ARAGN``，故强制保持。
#: 其余小政体**一律不合并**：底图上每个政治体都是真实历史政体（波美拉尼亚、
#: 塞尔维亚、穆沙萨等），保留它们才能让地块名与政体名一致（契约 §2.4 禁匿名省）。
ERA2_OWNER_ALIAS: dict[str, str] = {
    "ARAGN": "ARAGN",
}

ERA2_MERGE_SMALL: dict[str, str] = {}

#: 开局归属覆盖（按优先级排序，先到先得）。
ERA2_BOXES: list[tuple[str, tuple[float, float, float, float]]] = [
    # --- 威尼斯海外领地（必须排在拜占庭之前：摩登-科龙、内格罗蓬特是拜占庭
    #     疆域内的威尼斯飞地，1348 年仍属威尼斯） ---
    ("VEN", (23.40, 34.70, 26.50, 35.80)),  # 克里特
    ("VEN", (13.40, 42.50, 16.20, 45.30)),  # 达尔马提亚（扎拉/斯帕拉托）
    ("VEN", (17.85, 42.40, 18.35, 42.90)),  # 拉古萨（威尼斯贡赋城市，非殖民地）
    ("VEN", (21.30, 36.50, 22.30, 37.20)),  # 摩登-科龙
    ("VEN", (23.30, 38.20, 24.70, 39.15)),  # 内格罗蓬特（优卑亚）
    # --- 拜占庭：君士坦丁堡、塞萨洛尼基、摩里亚、伊庇鲁斯、特拉比松 ---
    ("BYZ", (28.45, 40.80, 29.35, 41.30)),
    ("BYZ", (22.40, 40.30, 23.60, 41.00)),
    ("BYZ", (21.40, 36.40, 23.40, 37.70)),
    ("BYZ", (19.90, 38.80, 21.60, 40.40)),
    ("BYZ", (37.00, 39.90, 41.70, 41.50)),
    # --- 奥斯曼：色雷斯 + 比提尼亚（不给保加利亚、不给安纳托利亚内陆） ---
    ("OTT", (25.60, 40.40, 28.50, 42.10)),
    ("OTT", (29.00, 39.90, 31.30, 41.20)),
    # --- 威尼斯：威尼斯城 + 特雷维索（帕多瓦/维罗纳/弗留利不在威尼斯） ---
    ("VEN", (11.95, 45.25, 12.60, 45.90)),
    # --- 热那亚：利古里亚、科西嘉北端、希俄斯、卡法 ---
    ("GEN", (7.50, 43.80, 9.95, 44.70)),
    ("GEN", (9.20, 42.55, 9.60, 43.15)),
    ("GEN", (25.90, 38.00, 26.60, 38.60)),  # 希俄斯 + 旧福西亚（对岸的热那亚据点福西亚）
    ("GEN", (34.80, 44.70, 35.90, 45.40)),
    # --- 教宗国：罗马、拉文纳、阿维尼翁 ---
    ("PAP", (11.80, 41.50, 13.20, 42.40)),
    ("PAP", (11.90, 44.20, 12.60, 44.70)),
    ("PAP", (4.60, 43.70, 5.10, 44.10)),
    # --- 米兰公国：伦巴底（从帝国意大利代牧区切出） ---
    ("MIL", (8.30, 44.90, 10.60, 46.10)),
    # --- 阿拉贡：撒丁的卡利亚里（阿尔博雷亚裁判区另立 SARDIN） ---
    ("ARAGN", (8.70, 38.80, 9.60, 39.60)),
    # --- 诸贝伊国：西安纳托利亚；罗姆残余：中安纳托利亚 ---
    ("BEYLIK", (26.30, 36.00, 30.70, 39.80)),
    ("SELJUK", (30.60, 36.40, 40.50, 40.40)),
    # --- 塞尔维亚帝国（杜尚）：拉什卡、科索沃、马其顿；排在保加利亚之前，
    #     因为底图把这一带整体画成了保加利亚 ---
    ("SERBIA", (20.00, 41.60, 22.70, 44.20)),
    # --- 保加利亚：多瑙河以南 + 摩拉瓦（1348 年第二保加利亚帝国） ---
    ("BULGAR", (21.00, 42.30, 29.00, 44.60)),
]

ERA2_OWNER_NAMES: dict[str, str] = {
    "BYZ": "拜占庭帝国",
    "HUN": "匈牙利王国",
    "MAM": "马穆鲁克苏丹国",
    "ARAGN": "阿拉贡王冠",
    "HRE_MINOR": "帝国自由市与小邦",
    "HRE_ITA": "帝国意大利代牧区",
    "SELJUK": "罗姆苏丹国残余",
    "BEYLIK": "安纳托利亚诸贝伊国",
    "BULGAR": "第二保加利亚帝国",
    "SERBIA": "塞尔维亚帝国",
    "PRINCI": "瓦拉几亚公国",
    "MOLDOV": "摩尔达维亚公国",
}

ERA2_OWNER_TIERS: dict[str, str] = {
    "HUN": "major",
    "BYZ": "minor",
    "MAM": "major",
    "ARAGN": "major",
    "VEN": "major",
    "GEN": "major",
    "OTT": "major",
    "PAP": "major",
    "MIL": "major",
    "FRANCE": "major",
    "POLAND": "major",
    "CASTIL": "major",
    "SERBIA": "major",
}

ERA2_OWNER_DEV: dict[str, float] = {
    # --- 剧本政体（config 里也有一份，这里给出更贴近 1348 年的手工业/商业水平） ---
    "VEN": 62.0,
    "GEN": 56.0,
    "OTT": 40.0,
    "PAP": 44.0,
    "MIL": 52.0,
    "HUN": 40.0,
    "ARAGN": 46.0,
    "BYZ": 34.0,
    "MAM": 52.0,
    "FRANCE": 44.0,
    "CASTIL": 40.0,
    "POLAND": 34.0,
    "BOSNIA": 26.0,
    "CYPRUS": 30.0,
    "SICILY": 34.0,
    "SARDIN": 22.0,
    "CORSIC": 18.0,
    "BEYLIK": 28.0,
    "PORTUG": 38.0,
    # --- 底图上的其它政体（非剧本国家，仍为合法省份归属） ---
    "SIBERI": 6.0,
    "GREATK": 52.0,
    "KALMAR": 26.0,
    "BANTUP": 10.0,
    "AUSTRA": 6.0,
    "THULE": 5.0,
    "WHITEH": 16.0,
    "TIMURI": 40.0,
    "EASTER": 12.0,
    "WESTAF": 20.0,
    "SUBARC": 5.0,
    "PLAINB": 8.0,
    "SAVANN": 8.0,
    "AMAZON": 7.0,
    "SULTAN": 44.0,
    "CHAGAT": 20.0,
    "BLUEHO": 18.0,
    "KHOISA": 7.0,
    "ATHABA": 5.0,
    "PAMPAS": 6.0,
    "TIBET": 18.0,
    "NOVGOR": 26.0,
    "MALI": 24.0,
    "SMI": 5.0,
    "PLATEA": 7.0,
    "DORSET": 5.0,
    "HAFSID": 34.0,
    "PAGAN": 30.0,
    "SRIVIJ": 30.0,
    "NORTHA": 6.0,
    "DESERT": 6.0,
    "ANDEANHU": 7.0,
    "ENGLIS": 34.0,
    "MADAGA": 8.0,
    "ANDEAN": 18.0,
    "MAKKUR": 20.0,
    "AYMARA": 14.0,
    "PATAGO": 5.0,
    "KANEMB": 18.0,
    "INNU": 6.0,
    "ETHIOP": 28.0,
    "MINORH": 30.0,
    "SHOGUN": 34.0,
    "ISLAMI": 28.0,
    "MAORI": 6.0,
    "HADRAMAUT": 22.0,
    "KASHMI": 20.0,
    "CARIBB": 6.0,
    "SELJUK": 28.0,
    "MOROCC": 30.0,
    "SUKHOT": 26.0,
    "KHMERE": 30.0,
    "AYUTTH": 26.0,
    "IVIT": 26.0,
    "AINUS": 8.0,
    "GREATZ": 20.0,
    "TEUTON": 24.0,
    "KEDIRI": 24.0,
    "YEMEN": 24.0,
    "TAINO": 6.0,
    "ALWA": 18.0,
    "MERINA": 12.0,
    "BEOTHUK": 5.0,
    "ORISSA": 26.0,
    "MUSCAT": 22.0,
    "MAYACI": 16.0,
    "SCOTLA": 20.0,
    "BENIN": 20.0,
    "CHAMPA": 20.0,
    "CHOLAE": 26.0,
    "ZAPOTE": 16.0,
    "PRINCI": 20.0,
    "ACEH": 22.0,
    "PANDYA": 22.0,
    "BULGAR": 22.0,
    "SERBIA": 32.0,
    "CHIMEM": 18.0,
    "TASMAN": 5.0,
    "MOLDOV": 18.0,
    "MIXTEC": 14.0,
    "CALOOS": 7.0,
    "SINHAL": 24.0,
    "SHOA": 16.0,
    "GEORGI": 22.0,
    "GRANAD": 24.0,
    "BRITAN": 20.0,
    "HAINAN": 14.0,
    "TREBIZ": 24.0,
    "SARDIN": 22.0,
    "TUITON": 12.0,
    "GUANAH": 6.0,
    "NAVARR": 22.0,
    "SHUAR": 8.0,
    "POLYNE": 10.0,
    "KALINA": 6.0,
    "GUANCH": 6.0,
    "HRE": 50.0,
    "HRE_MINOR": 44.0,
    "HRE_ITA": 50.0,
}

ERA2_SPEC = EraSpec(
    key="era2",
    era_id="era2_renaissance",
    prefix="ERA2",
    world_file="data/maps/world_1400.geojson",
    seats_file="data_pipeline/geo/seats/era2_seats.json",
    owner_alias=ERA2_OWNER_ALIAS,
    merge_small=ERA2_MERGE_SMALL,
    territory_boxes=ERA2_BOXES,
    owner_dev=ERA2_OWNER_DEV,
    owner_names=ERA2_OWNER_NAMES,
    owner_tiers=ERA2_OWNER_TIERS,
    barriers=ERA1_BARRIERS,
    hre_entities="data/maps/era2/hre_entities.geojson",
    default_dev=18.0,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="重建 era2（1348 年）省份数据")
    parser.add_argument("--no-bake", action="store_true", help="跳过 WebGL 贴图烘焙")
    parser.add_argument("--quiet", action="store_true", help="少打印")
    args = parser.parse_args(argv)
    stats = run_era_build(ERA2_SPEC, bake=not args.no_bake, verbose=not args.quiet)
    print(json.dumps({k: v for k, v in stats.items() if k not in {"empty_owners"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
