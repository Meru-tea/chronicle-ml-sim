"""下载并标准化四时代历史底图为轻量 GeoJSON（data/maps/）。

数据源：aourednik/historical-basemaps（CC-BY-SA），原始档落盘 data/raw/。
输出严格遵循 docs/CONTRACT.md 第 2 节：
    properties = {code, name, display_name, is_actor, centroid[lat, lng]}

用法：
    python ml_pipeline/fetch_maps.py [--force]

设计要点：
- 原始底图缺失的剧本政体（古希腊四城邦、热那亚）用近似历史经纬度多边形补齐，
  并从上级政体（Greek city-states / Holy Roman Empire 等）中差集扣除，避免多边形重叠
  导致点击命中不确定。
- 简化使用 shapely.simplify(preserve_topology=True)，按“最精细且 <600KB”自适应选容差。
- 输出要素顺序：背景政体在前、is_actor 政体在后（Leaflet 后绘制者在上，保证可点击）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MAP_DIR = ROOT / "data" / "maps"

BASE_URL = (
    "https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_{tag}.geojson"
)
SIZE_LIMIT = 600 * 1024
COORD_PRECISION = 3

# 近似历史范围多边形，坐标顺序 [lng, lat]（GeoJSON 原生顺序）
# 用于补齐原始底图缺失/不可点击的剧本政体。
MANUAL_POLYGONS: dict[str, list[tuple[str, str, str, list[list[float]]]]] = {
    "bc400": [
        (
            "ATH",
            "Attica",
            "雅典",
            [
                [23.55, 38.12], [23.75, 38.20], [23.95, 38.10], [24.05, 37.85],
                [23.90, 37.62], [23.60, 37.68], [23.45, 37.90], [23.55, 38.12],
            ],
        ),
        (
            "SPA",
            "Laconia",
            "斯巴达",
            [
                [22.30, 37.45], [22.60, 37.40], [22.75, 37.10], [22.70, 36.75],
                [22.45, 36.60], [22.25, 36.90], [22.20, 37.20], [22.30, 37.45],
            ],
        ),
        (
            "COR",
            "Corinthia",
            "科林斯",
            [
                [22.55, 37.98], [23.10, 38.02], [23.12, 37.80], [22.80, 37.72],
                [22.57, 37.80], [22.55, 37.98],
            ],
        ),
        (
            "THE",
            "Boeotia",
            "底比斯",
            [
                [22.80, 38.35], [23.15, 38.50], [23.55, 38.45], [23.55, 38.16],
                [23.10, 38.12], [22.82, 38.20], [22.80, 38.35],
            ],
        ),
    ],
    "1400": [
        (
            "GEN",
            "Republic of Genoa",
            "热那亚共和国",
            [
                [7.50, 44.45], [8.20, 44.58], [8.80, 44.50], [9.30, 44.40],
                [9.90, 44.20], [9.85, 43.95], [8.70, 43.85], [7.90, 43.95],
                [7.50, 44.15], [7.50, 44.45],
            ],
        ),
    ],
    "1994": [
        (
            "IMF",
            "International Monetary Fund",
            "国际货币基金组织",
            [
                [-77.10, 38.95], [-76.95, 38.95], [-76.95, 38.85],
                [-77.10, 38.85], [-77.10, 38.95],
            ],
        ),
    ],
}

# 补齐多边形需要从其上级政体扣除的 code（差集，避免重叠命中）
CARVE_FROM: dict[str, dict[str, set[str]]] = {
    "bc400": {"ATH": {"GRC"}, "SPA": {"GRC"}, "COR": {"GRC"}, "THE": {"GRC"}},
    "1400": {"GEN": {"HRE", "VEN", "PAP"}},
    "1994": {"IMF": {"USA"}},
}

# 活跃政体：原始 NAME -> (标准 code, 中文显示名)
ACTORS: dict[str, dict[str, tuple[str, str]]] = {
    "bc400": {
        "Achaemenid Empire": ("PER", "波斯帝国"),
        "Greek city-states": ("GRC", "希腊城邦"),
    },
    "1400": {
        "Venice": ("VEN", "威尼斯共和国"),
        "Ottoman Empire": ("OTT", "奥斯曼帝国"),
        "Holy Roman Empire": ("HRE", "神圣罗马帝国"),
        "Papal States": ("PAP", "教皇国"),
    },
    "1914": {
        "German Empire": ("DEU", "德意志帝国"),
        "United Kingdom of Great Britain and Ireland": ("GBR", "大英帝国"),
        "France": ("FRA", "法兰西第三共和国"),
        "Russian Empire": ("RUS", "俄罗斯帝国"),
        "Austro-Hungarian Empire": ("AUT", "奥匈帝国"),
    },
    "1994": {
        "Korea, Republic of": ("KOR", "韩国"),
        "United States": ("USA", "美国"),
        "Japan": ("JPN", "日本"),
        "China": ("CHN", "中国"),
    },
}

SIMPLIFY_TOLERANCES = (0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.32)


def download(tag: str, force: bool = False) -> Path:
    """下载原始 GeoJSON 到 data/raw/，已存在则复用。"""
    dest = RAW_DIR / f"world_{tag}.geojson"
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        print(f"[skip] {dest.name} ({dest.stat().st_size} B)")
        return dest
    url = BASE_URL.format(tag=tag)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "chronicle-ml-sim/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    dest.write_bytes(payload)
    print(f"[get ] {url} -> {dest.name} ({len(payload)} B)")
    return dest


def _round_coords(node: Any) -> Any:
    if isinstance(node, (int, float)):
        return round(float(node), COORD_PRECISION)
    if isinstance(node, (list, tuple)):
        return [_round_coords(v) for v in node]
    return node


def _largest_centroid(geom: BaseGeometry) -> tuple[float, float]:
    """取最大面要素的质心，返回 [lat, lng]；退化时用 representative_point。"""
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    parts = [p for p in parts if not p.is_empty and p.area > 0] or parts
    biggest = max(parts, key=lambda p: p.area)
    point = biggest.centroid if biggest.area > 0 else biggest.representative_point()
    return round(point.y, 4), round(point.x, 4)


def _ascii_code(name: str, idx: int) -> str:
    letters = "".join(ch for ch in name.upper() if "A" <= ch <= "Z")
    return letters[:6] if letters else f"BG_{idx}"


def build_era(tag: str, raw_path: Path) -> dict[str, Any]:
    src = json.loads(raw_path.read_text(encoding="utf-8"))
    actor_map = ACTORS.get(tag, {})
    manual = MANUAL_POLYGONS.get(tag, [])
    carve = CARVE_FROM.get(tag, {})

    # code -> 聚合几何（同名多要素合并，避免 map_states 重复键）
    merged: dict[str, dict[str, Any]] = {}
    for idx, feat in enumerate(src.get("features", [])):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        try:
            geom = shape(geom_raw)
        except Exception:
            continue
        if geom.is_empty:
            continue
        name = (feat.get("properties") or {}).get("NAME")
        name = name.strip() if isinstance(name, str) and name.strip() else None
        if name in actor_map:
            code, display = actor_map[name]
            is_actor = True
        else:
            code = _ascii_code(name or "", idx)
            display = name or code
            is_actor = False
        slot = merged.get(code)
        if slot is None:
            merged[code] = {
                "code": code,
                "name": name or code,
                "display_name": display,
                "is_actor": is_actor,
                "geom": geom,
            }
        else:
            slot["geom"] = unary_union([slot["geom"], geom])

    # 补齐剧本政体多边形
    for code, name, display, ring in manual:
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if code in merged:
            merged[code]["geom"] = unary_union([merged[code]["geom"], poly])
            merged[code]["is_actor"] = True
        else:
            merged[code] = {
                "code": code,
                "name": name,
                "display_name": display,
                "is_actor": True,
                "geom": poly,
            }
        # 从上级政体中扣除，保证点击命中唯一
        for parent in carve.get(code, ()):  # 差集
            if parent in merged and parent != code:
                parent_geom = merged[parent]["geom"].difference(poly)
                if not parent_geom.is_empty:
                    merged[parent]["geom"] = parent_geom

    features_geom = [v for v in merged.values() if not v["geom"].is_empty]
    # 背景在前、政体在后（后者绘制在上层）
    features_geom.sort(key=lambda v: (v["is_actor"], v["code"]))

    for tol in SIMPLIFY_TOLERANCES:
        out_features = []
        for item in features_geom:
            geom = item["geom"]
            # 小多边形（补齐全）不参与粗简化
            local_tol = 0.0 if geom.area < 1.0 else tol
            if local_tol:
                geom = geom.simplify(local_tol, preserve_topology=True)
            if geom.is_empty:
                continue
            if geom.geom_type == "GeometryCollection":
                polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
                if not polys:
                    continue
                geom = unary_union(polys)
            geom = shape(_round_coords(mapping(geom)))
            lat, lng = _largest_centroid(geom)
            out_features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "code": item["code"],
                        "name": item["name"],
                        "display_name": item["display_name"],
                        "is_actor": item["is_actor"],
                        "centroid": [lat, lng],
                    },
                    "geometry": _round_coords(mapping(geom)),
                }
            )
        payload = json.dumps(
            {"type": "FeatureCollection", "features": out_features},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(payload) < SIZE_LIMIT or tol == SIMPLIFY_TOLERANCES[-1]:
            break

    print(f"[size] {tag}: {len(out_features)} features, {len(payload) / 1024:.1f} KB, tol={tol}")
    return json.loads(payload), len(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="强制重新下载原始数据")
    args = parser.parse_args()

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for tag in ("bc400", "1400", "1914", "1994"):
        raw_path = download(tag, force=args.force)
        collection, size = build_era(tag, raw_path)
        dest = MAP_DIR / f"world_{tag}.geojson"
        dest.write_text(
            json.dumps(collection, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        manifest.append(
            {
                "file": dest.name,
                "source": BASE_URL.format(tag=tag),
                "features": len(collection["features"]),
                "bytes": size,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
        assert size < SIZE_LIMIT, f"{dest.name} 超出 600KB"
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
