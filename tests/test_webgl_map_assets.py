"""Milestone 1 WebGL 离线地图资产验收：era1 / era2 / era3 / era4 各 4 份产物。

测试对象全部为 :mod:`data_pipeline.geo.bake_webgl_maps` 烘焙出的静态离线资产
（``data/maps/era{1..4}/``），不启动引擎、不跑回合，只校验产物格式契约：

* ``provinces_id.png``   4096×2048 RGB 索引图：无抗锯齿混色（所有像素均精确落在
  ``{海洋} ∪ {省份索引}`` 编码集内）、省份索引 1..N 全部出现且 ``area_px >= 1``
* ``terrain_paper.png``  4096×2048 RGB 纸质地形底图
* ``border_sdf.png``     4096×2048 RGBA 四通道 SDF：A 通道为陆海掩膜（陆地 255 /
  海洋 0），R（省级边界距离）、B（国界距离）仅陆地为正，G 为有符号海岸距离
  （陆 ≥ 128 ≥ 海）
* ``provinces_meta.json`` ``province_id`` 与 ``provinces.index.json`` 一一对应、
  ``idx`` 唯一、``area_px`` 与像素实测一致；era2 含全部 33 个 HRE 实体及有效
  ``label_anchors``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.paths import get_resource_path

ERA_KEYS = ("era1", "era2", "era3", "era4")

WIDTH, HEIGHT = 4096, 2048

MAP_FILES = (
    "provinces_id.png",
    "terrain_paper.png",
    "border_sdf.png",
    "provinces_meta.json",
)

# HRE 33 实体名册（与 tests/test_hre_entities.py 保持一致）
HRE_ENTITY_CODES = (
    # 七大选侯
    "HRE_BOH",
    "HRE_BRA",
    "HRE_SAX",
    "HRE_PAL",
    "HRE_MAI",
    "HRE_TRI",
    "HRE_COL",
    # 世俗核心邦
    "HRE_AUT",
    "HRE_BAV",
    "HRE_WUR",
    "HRE_HES",
    "HRE_SAV",
    # 教产邦
    "HRE_SAL",
    "HRE_WRZ",
    "HRE_MUN",
    "HRE_UTR",
    "HRE_BRE",
    # 细分后的次级诸侯 / 边区 / 伯国
    "HRE_HOL_NL",
    "HRE_BRB",
    "HRE_LUX",
    "HRE_LOR",
    "HRE_BAD",
    "HRE_SWI",
    "HRE_TYR",
    "HRE_BRU",
    "HRE_MEC",
    "HRE_POM",
    "HRE_HOL",
    "HRE_THU",
    "HRE_NUR",
    "HRE_CLE",
    # 聚合实体
    "HRE_ITA",
    "HRE_MINOR",
)


def era_dir(era_key: str) -> Path:
    return get_resource_path(f"data/maps/{era_key}")


def encode_idx(idx: int) -> tuple[int, int, int]:
    """与 bake_webgl_maps.encode_idx 一致：整数索引 → RGB（小端序）。"""
    return (idx & 0xFF, (idx >> 8) & 0xFF, (idx >> 16) & 0xFF)


def decode_id_grid(image: Image.Image) -> np.ndarray:
    """RGB 索引图 → ``int32`` 索引矩阵（与 bake_webgl_maps.decode_id_grid 一致）。"""
    rgb = np.asarray(image, dtype=np.uint8).astype(np.int32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16)


def load_json(era_key: str, filename: str) -> Any:
    path = era_dir(era_key) / filename
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def assets() -> dict[str, dict[str, Any]]:
    """一次性读入 4 个时代的离线地图资产，避免重复 IO。"""

    payload: dict[str, dict[str, Any]] = {}
    for era_key in ERA_KEYS:
        payload[era_key] = {
            "id_image": Image.open(era_dir(era_key) / "provinces_id.png"),
            "terrain_image": Image.open(era_dir(era_key) / "terrain_paper.png"),
            "sdf_image": Image.open(era_dir(era_key) / "border_sdf.png"),
            "meta": load_json(era_key, "provinces_meta.json"),
            "index": load_json(era_key, "provinces.index.json"),
        }
    return payload


def provinces_of(assets: dict[str, Any]) -> list[dict[str, Any]]:
    return assets["meta"]["provinces"]


# --------------------------------------------------------------------------- #
# 文件存在性
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_map_assets_exist(era_key: str) -> None:
    for filename in MAP_FILES:
        path = era_dir(era_key) / filename
        assert path.is_file(), f"{era_key}: 缺少离线地图资产 {filename}"


# --------------------------------------------------------------------------- #
# provinces_id.png
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_id_dimensions_and_mode(assets, era_key: str) -> None:
    image = assets[era_key]["id_image"]
    assert image.mode == "RGB", f"{era_key}: provinces_id.png 应为 RGB，实际 {image.mode}"
    assert image.size == (WIDTH, HEIGHT)


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_id_no_antialiasing_and_valid_indices(assets, era_key: str) -> None:
    """无 AA 编码：像素值只能精确等于海洋 0 或某个省份索引，不允许混色。"""
    image = assets[era_key]["id_image"]
    provinces = provinces_of(assets[era_key])
    total = len(provinces)

    ids = decode_id_grid(image)
    unique = np.unique(ids)
    assert unique.min() >= 0, f"{era_key}: 出现负值索引（编码损坏）"
    assert unique.max() <= total, (
        f"{era_key}: 出现越界索引 {int(unique.max())}（省份总数 {total}），"
        "疑似抗锯齿混色或编码错误"
    )
    # 无混色的强判据：取值集合恰好为 {0} ∪ {1..N}，即 N+1 个不同值
    assert len(unique) == total + 1, (
        f"{era_key}: 索引取值仅 {len(unique)} 种（期望 {total + 1}），"
        "存在缺失省份或非编码取值"
    )


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_id_every_province_has_pixels(assets, era_key: str) -> None:
    image = assets[era_key]["id_image"]
    provinces = provinces_of(assets[era_key])

    ids = decode_id_grid(image)
    counts = np.bincount(ids.ravel(), minlength=len(provinces) + 1)
    for province in provinces:
        idx = int(province["idx"])
        area = int(counts[idx])
        assert area >= 1, f"{era_key}: 省份 {province['province_id']} (idx={idx}) 像素数为 0"
        assert province["area_px"] == area, (
            f"{era_key}: 省份 {province['province_id']} meta.area_px="
            f"{province['area_px']} 与实测 {area} 不一致"
        )
    assert int(counts[0]) > 0, f"{era_key}: 海洋像素缺失"


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_provinces_id_rgb_encoding_matches_meta(assets, era_key: str) -> None:
    """meta 中的 ``rgb`` 字段必须等于该省索引的小端序 RGB 编码。"""
    for province in provinces_of(assets[era_key]):
        expected = list(encode_idx(int(province["idx"])))
        assert province["rgb"] == expected, (
            f"{era_key}: 省份 {province['province_id']} rgb={province['rgb']} "
            f"与 idx={province['idx']} 的编码 {expected} 不一致"
        )


# --------------------------------------------------------------------------- #
# terrain_paper.png
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_terrain_paper_dimensions_and_mode(assets, era_key: str) -> None:
    image = assets[era_key]["terrain_image"]
    assert image.mode == "RGB", f"{era_key}: terrain_paper.png 应为 RGB，实际 {image.mode}"
    assert image.size == (WIDTH, HEIGHT)
    array = np.asarray(image, dtype=np.uint8)
    assert float(array.std()) > 0.0, f"{era_key}: terrain_paper.png 是纯色图，未生成地形纹理"


# --------------------------------------------------------------------------- #
# border_sdf.png
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_border_sdf_dimensions_and_mode(assets, era_key: str) -> None:
    image = assets[era_key]["sdf_image"]
    assert image.mode == "RGBA", f"{era_key}: border_sdf.png 应为 RGBA，实际 {image.mode}"
    assert image.size == (WIDTH, HEIGHT)


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_border_sdf_land_sea_mask(assets, era_key: str) -> None:
    """A 通道是陆海掩膜：陆地为 255、海洋为 0，且与 provinces_id.png 严格一致。"""
    sdf = np.asarray(assets[era_key]["sdf_image"], dtype=np.uint8)
    ids = decode_id_grid(assets[era_key]["id_image"])
    land = ids > 0

    alpha = sdf[..., 3]
    assert np.array_equal(alpha == 255, land), f"{era_key}: A 通道陆海掩膜与省份索引图不一致"
    assert set(np.unique(alpha).tolist()) <= {0, 255}, (
        f"{era_key}: A 通道出现中间值 {sorted(set(np.unique(alpha).tolist()) - {0, 255})[:5]}"
    )


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_border_sdf_channels_valid(assets, era_key: str) -> None:
    """R/G/B 通道语义合法性（海洋处 R/B=0；G 通道陆地 ≥128 ≥ 海洋）。"""
    sdf = np.asarray(assets[era_key]["sdf_image"], dtype=np.uint8)
    ids = decode_id_grid(assets[era_key]["id_image"])
    land = ids > 0

    red = sdf[..., 0].astype(np.int32)
    green = sdf[..., 1].astype(np.int32)
    blue = sdf[..., 2].astype(np.int32)

    # R（省级边界距离）：海洋为 0，陆地恒为正（边界像素自身距离 ≈ 1px）
    assert int(red[~land].max()) == 0, f"{era_key}: R 通道海洋处非 0"
    assert int(red[land].min()) > 0, f"{era_key}: R 通道陆地出现 0（距离场退化）"

    # G（有符号海岸距离）：海岸 ≈ 128，陆地为正 → ≥128，海洋为负 → ≤128
    assert int(green[land].min()) >= 128, f"{era_key}: G 通道陆地出现 < 128（符号错误）"
    assert int(green[~land].max()) <= 128, f"{era_key}: G 通道海洋出现 > 128（符号错误）"

    # B（国界距离）：海洋为 0，陆地恒为正
    assert int(blue[~land].max()) == 0, f"{era_key}: B 通道海洋处非 0"
    assert int(blue[land].min()) > 0, f"{era_key}: B 通道陆地出现 0（距离场退化）"


# --------------------------------------------------------------------------- #
# provinces_meta.json
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_meta_province_ids_match_index_1to1(assets, era_key: str) -> None:
    """meta.provinces 与 provinces.index.json 的 province_id 一一对应。"""
    meta_ids = [province["province_id"] for province in provinces_of(assets[era_key])]
    index_ids = list(assets[era_key]["index"])

    assert len(meta_ids) == len(set(meta_ids)), f"{era_key}: meta 中 province_id 有重复"
    assert sorted(meta_ids) == sorted(index_ids), (
        f"{era_key}: meta.provinces 与 provinces.index.json 的 province_id 集合不一致"
    )

    # idx 连续且唯一（1..N），与 index 排序一致
    idx_values = [int(province["idx"]) for province in provinces_of(assets[era_key])]
    assert sorted(idx_values) == list(range(1, len(index_ids) + 1)), (
        f"{era_key}: idx 不是从 1 开始的连续唯一序列"
    )


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_meta_basic_fields_valid(assets, era_key: str) -> None:
    meta = assets[era_key]["meta"]
    assert meta["projection"]["width"] == WIDTH
    assert meta["projection"]["height"] == HEIGHT

    for province in provinces_of(assets[era_key]):
        pid = province["province_id"]
        assert province["owner_id"], f"{era_key}: 省份 {pid} 缺少 owner_id"
        assert province["terrain"], f"{era_key}: 省份 {pid} 缺少 terrain"
        uv = province["polylabel_uv"]
        assert 0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0, (
            f"{era_key}: 省份 {pid} polylabel_uv 越界: {uv}"
        )
        assert province["area_px"] >= 1, f"{era_key}: 省份 {pid} area_px < 1"


# --------------------------------------------------------------------------- #
# era2 HRE 实体
# --------------------------------------------------------------------------- #


def test_era2_meta_contains_all_hre_entities(assets) -> None:
    countries = assets["era2"]["meta"]["countries"]
    for code in HRE_ENTITY_CODES:
        assert code in countries, f"era2: countries 缺少 HRE 实体 {code}"
    hre_countries = {code: info for code, info in countries.items() if code.startswith("HRE_")}
    assert len(hre_countries) == len(HRE_ENTITY_CODES), (
        f"era2: HRE 实体数量 {len(hre_countries)} ≠ {len(HRE_ENTITY_CODES)}"
    )


def test_era2_hre_label_anchors_valid(assets) -> None:
    """每个 HRE 实体都有有效 label_anchors（数量 1–2，polylabel_uv 在画布内）。"""
    countries = assets["era2"]["meta"]["countries"]
    for code in HRE_ENTITY_CODES:
        info = countries[code]
        assert info.get("is_hre_member") is True, f"era2: {code} is_hre_member 应为 true"
        anchors = info.get("label_anchors") or []
        assert 1 <= len(anchors) <= 2, f"era2: {code} label_anchors 数量异常: {len(anchors)}"
        for anchor in anchors:
            uv = anchor["polylabel_uv"]
            assert 0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0, (
                f"era2: {code} label_anchor polylabel_uv 越界: {uv}"
            )
            assert anchor["area_px"] >= 1, f"era2: {code} label_anchor area_px < 1"
            assert anchor["min_zoom"] > 0, f"era2: {code} label_anchor min_zoom 非法"
            assert -90.0 <= anchor["axis_angle_deg"] <= 90.0, (
                f"era2: {code} axis_angle_deg 越界: {anchor['axis_angle_deg']}"
            )


def test_era2_hre_entities_match_geojson_roster(assets) -> None:
    """meta 的 HRE 名册与 hre_entities.geojson 完全一致。"""
    geojson = load_json("era2", "hre_entities.geojson")
    geo_codes = {
        str(feature["properties"]["code"])
        for feature in geojson.get("features", [])
        if feature.get("properties", {}).get("code")
    }
    assert geo_codes == set(HRE_ENTITY_CODES)
    countries = assets["era2"]["meta"]["countries"]
    assert {code for code in countries if code.startswith("HRE_")} == geo_codes
