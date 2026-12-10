"""把首都城市坐标吸附到各省多边形，生成运行时首都表。

输入
----
``data_pipeline/geo/seats/era{X}_capitals.json``
    手工/自动整理的首都城市表：``{政体码: {name, lon, lat}}``。
``data/maps/era{X}/provinces.geojson``
    省份多边形（含 ``owner_id``）。

输出
----
``backend/era_configs/capital_seats_era{X}.json``
    ``{政体码: {province_id, name, lon, lat, distance, foreign}}``，供
    :func:`backend.polities.assign_capital_provinces` 在开局时读取。
    ``foreign=True`` 表示坐标落在别国省份内；位移 ≤0.6° 时运行时星标改用
    本省标签锚点，位移更大则仍使用真实首都坐标。

规则
----
1. 首都坐标落在本政体某省多边形内 → 该省；
2. 否则取本政体距离最近的省（跨海/飞地/底图简化常见，记录 ``distance``）；
3. 政体没有领土则跳过；坐标缺失的政体不写，运行时回退治所名/发展度。

运行::

    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_capital_seats
    .venv\\Scripts\\python.exe -m data_pipeline.geo.build_capital_seats --era era4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
SEATS_DIR = ROOT / "data_pipeline" / "geo" / "seats"
MAPS_DIR = ROOT / "data" / "maps"
CONFIG_DIR = ROOT / "backend" / "era_configs"

ERAS = ("era1", "era2", "era3", "era4")

#: 最近省距离超过该值（度）时打印警告；仍写入，便于人工复核。
WARN_DISTANCE = 2.0


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_era(era: str) -> dict[str, dict[str, Any]]:
    capitals_path = SEATS_DIR / f"{era}_capitals.json"
    provinces_path = MAPS_DIR / era / "provinces.geojson"
    if not capitals_path.exists():
        raise SystemExit(f"缺少首都坐标表：{capitals_path}")
    if not provinces_path.exists():
        raise SystemExit(f"缺少省份多边形：{provinces_path}")

    capitals: dict[str, dict[str, Any]] = _load_json(capitals_path)
    features = _load_json(provinces_path)["features"]

    polys: dict[str, Any] = {}
    owners: dict[str, str] = {}
    for feature in features:
        props = feature.get("properties") or {}
        pid = str(props.get("province_id") or "")
        if not pid:
            continue
        polys[pid] = shape(feature["geometry"])
        owners[pid] = str(props.get("owner_id") or "").strip().upper()

    by_owner: dict[str, list[str]] = {}
    for pid, owner in owners.items():
        if owner:
            by_owner.setdefault(owner, []).append(pid)

    #: 省份多边形空间索引：用于判断首都坐标是否落在别国省份内（底图边界简化时常见）。
    poly_ids = list(polys)
    tree = STRtree([polys[pid] for pid in poly_ids])

    def _foreign_hit(point: Point, code: str) -> bool:
        for index in tree.query(point):
            pid = poly_ids[index]
            if owners[pid] != code and polys[pid].covers(point):
                return True
        return False

    result: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for raw_code, capital in sorted(capitals.items()):
        code = str(raw_code).strip().upper()
        owned = by_owner.get(code) or []
        if not owned:
            continue
        try:
            lon = float(capital["lon"])
            lat = float(capital["lat"])
        except (KeyError, TypeError, ValueError):
            warnings.append(f"{era} {code}: 坐标非法，跳过")
            continue
        point = Point(lon, lat)
        inside = [pid for pid in owned if polys[pid].covers(point)]
        if inside:
            pid = sorted(inside)[0]
            distance = 0.0
        else:
            pid = min(owned, key=lambda item: polys[item].distance(point))
            distance = float(polys[pid].distance(point))
        if distance > WARN_DISTANCE:
            warnings.append(f"{era} {code} {capital.get('name', '')}: 距本政体最近省 {distance:.2f}°")
        result[code] = {
            "province_id": pid,
            "name": str(capital.get("name") or ""),
            "lon": round(lon, 4),
            "lat": round(lat, 4),
            "distance": round(distance, 4),
            # True = 坐标点落在别国省份内：星标改用本省标签锚点，避免画到邻国。
            "foreign": _foreign_hit(point, code),
        }

    out_path = CONFIG_DIR / f"capital_seats_{era}.json"
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{era}: {len(result)} 个政体首都 -> {out_path.relative_to(ROOT)}")
    for message in warnings:
        print("  [warn]", message)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="生成时代首都省映射")
    parser.add_argument("--era", choices=ERAS, action="append", help="只处理指定时代")
    args = parser.parse_args()
    for era in args.era or ERAS:
        build_era(era)


if __name__ == "__main__":
    main()
