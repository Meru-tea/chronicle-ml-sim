"""Milestone 3A 离线验收：MapLibre 矢量引擎、三原理图层与本地精灵/纹理资产。

覆盖：
* ``frontend/vendor/maplibre-gl.{js,css}`` 已就地解压且非空（不经 node_modules）；
* 精灵图集 1x / 2x + json 描述合法且包含无缝 45° 占领斜纹 ``hatch``；
* 羊皮纸纹理 256×256、世界山体阴影 ``<= 350 KB``，均为合法 PNG；
* ``styles/map-style.json`` 为合法 MapLibre v8 样式，sprite 为相对路径；
* 6 个地图 ES 模块与 ``styles/map.css`` 零 ``http://`` / ``https://`` / 协议相对 URL；
* ``applyFeatureStates`` 静态上不调用 ``setData`` / ``removeLayer`` / ``removeSource``；
* 6 个 ES 模块逐一通过 ``node --check``；
* 四时代 ``provinces.geojson`` 与 ``provinces.index.json`` 的 ``province_id`` 集合一致；
* FastAPI ``TestClient`` 下新增静态资产与 JS/CSS 路由全部 HTTP 200。
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.paths import get_resource_path

ROOT = get_resource_path(".")
FRONTEND_DIR = ROOT / "frontend"
SPRITE_DIR = FRONTEND_DIR / "assets" / "sprites"
TEXTURE_DIR = FRONTEND_DIR / "assets" / "textures"
MAP_JS_DIR = FRONTEND_DIR / "js" / "map"
MAP_STYLE_PATH = FRONTEND_DIR / "styles" / "map-style.json"
MAP_CSS_PATH = FRONTEND_DIR / "styles" / "map.css"

MAP_MODULES = (
    "engine.js",
    "layers.js",
    "feature-state.js",
    "labels.js",
    "province-panel.js",
    "legend.js",
)

ERA_KEYS = ("era1", "era2", "era3", "era4")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RELIEF_MAX_BYTES = 350 * 1024

PROTOCOL_LITERALS = ("http://", "https://")
PROTOCOL_RELATIVE_PATTERNS = (
    re.compile(r"""(?:src|href)\s*=\s*["']\s*//""", re.IGNORECASE),
    re.compile(r"""url\(\s*["']?\s*//""", re.IGNORECASE),
    re.compile(r"""["']\s*//[A-Za-z0-9]"""),
)

HATCH_LAYER_HINT = "prov-hatch"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _png_info(path: Path) -> tuple[int, int, int]:
    """校验 PNG 结构并返回 (宽, 高, 字节数)，不依赖 Pillow。"""
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE), f"{path} 不是合法 PNG"
    assert data[12:16] == b"IHDR", f"{path} 缺少 IHDR"
    width, height = struct.unpack(">II", data[16:24])
    assert width > 0 and height > 0, f"{path} 尺寸非法"
    assert b"IDAT" in data, f"{path} 缺少 IDAT"
    assert data.rstrip().endswith(b"IEND\xaeB`\x82"), f"{path} 缺少 IEND"
    return width, height, len(data)


def _png_alpha(path: Path) -> list[int]:
    """解析 8bit RGBA PNG 并返回 alpha 通道（不依赖 Pillow）。"""
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE), f"{path} 不是合法 PNG"
    width, height, depth, color_type = struct.unpack(">IIBB", data[16:26])
    assert depth == 8 and color_type == 6, f"{path} 应为 8bit RGBA"
    channels = 4
    stride = width * channels

    idat = bytearray()
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        if chunk_type == b"IDAT":
            idat.extend(payload)
        offset += 12 + length
    raw = zlib.decompress(bytes(idat))
    assert len(raw) == (stride + 1) * height, f"{path} 像素数据长度异常"

    previous = bytearray(stride)
    alphas: list[int] = []
    for row in range(height):
        start = row * (stride + 1)
        filter_type = raw[start]
        scanline = bytearray(raw[start + 1 : start + 1 + stride])
        for index in range(stride):
            left = scanline[index - channels] if index >= channels else 0
            up = previous[index]
            up_left = previous[index - channels] if index >= channels else 0
            value = scanline[index]
            if filter_type == 1:
                value = (value + left) & 0xFF
            elif filter_type == 2:
                value = (value + up) & 0xFF
            elif filter_type == 3:
                value = (value + ((left + up) >> 1)) & 0xFF
            elif filter_type == 4:
                predictor = left + up - up_left
                pa, pb, pc = abs(predictor - left), abs(predictor - up), abs(predictor - up_left)
                if pa <= pb and pa <= pc:
                    predictor = left
                elif pb <= pc:
                    predictor = up
                else:
                    predictor = up_left
                value = (value + predictor) & 0xFF
            scanline[index] = value
        alphas.extend(scanline[3::channels])
        previous = scanline
    return alphas


def _read_text(path: Path) -> str:
    assert path.is_file(), f"缺少文件：{path}"
    text = path.read_text(encoding="utf-8", errors="ignore")
    assert text.strip(), f"文件为空：{path}"
    return text


def _offline_offenders(path: Path) -> list[str]:
    text = _read_text(path)
    offenders: list[str] = []
    for literal in PROTOCOL_LITERALS:
        if literal in text:
            offenders.append(f"{path}: 含外链字面量 {literal}")
    for pattern in PROTOCOL_RELATIVE_PATTERNS:
        if pattern.search(text):
            offenders.append(f"{path}: 含协议相对 URL（{pattern.pattern}）")
    return offenders


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. 本地 vendor 库
# ---------------------------------------------------------------------------


def test_vendor_maplibre_bundle_present() -> None:
    vendor = FRONTEND_DIR / "vendor"
    for name in ("maplibre-gl.js", "maplibre-gl.css"):
        path = vendor / name
        assert path.is_file(), f"缺少本地 MapLibre 资产：{path}"
        size = path.stat().st_size
        assert size > 50_000 if name.endswith(".js") else size > 1_000, f"{name} 体积异常：{size}"
    js = (vendor / "maplibre-gl.js").read_text(encoding="utf-8", errors="ignore")
    assert "maplibregl" in js, "maplibre-gl.js 未暴露 maplibregl 全局"
    assert not (ROOT / "node_modules").exists(), "仓库内不允许留存 node_modules"


# ---------------------------------------------------------------------------
# 2. 精灵图集（hatch）
# ---------------------------------------------------------------------------


def test_sprite_atlas_contains_seamless_hatch() -> None:
    expected = {
        "sprite.png": (16, 16, 1),
        "sprite@2x.png": (32, 32, 2),
    }
    for name, (width, height, ratio) in expected.items():
        png = SPRITE_DIR / name
        got_w, got_h, size = _png_info(png)
        assert (got_w, got_h) == (width, height), f"{name} 尺寸应为 {width}×{height}"
        assert size > 100, f"{name} 体积异常：{size} 字节"

        alphas = _png_alpha(png)
        covered = sum(1 for value in alphas if value > 0)
        coverage = covered / max(len(alphas), 1)
        assert 0.25 <= coverage <= 0.80, f"{name} 斜纹覆盖率异常：{coverage:.2f}"
        assert len(set(alphas)) > 2, f"{name} 斜纹缺少抗锯齿透明度层次"

        json_path = SPRITE_DIR / name.replace(".png", ".json")
        payload = json.loads(_read_text(json_path))
        assert isinstance(payload, dict) and payload, f"{json_path} 应为非空对象"
        hatch = payload.get("hatch")
        assert isinstance(hatch, dict), f"{json_path} 缺少 hatch 图样"
        assert hatch["x"] == 0 and hatch["y"] == 0
        assert hatch["width"] == width and hatch["height"] == height
        assert hatch["pixelRatio"] == ratio, f"{name} pixelRatio 应为 {ratio}"


# ---------------------------------------------------------------------------
# 3. 纹理：羊皮纸 + 世界山体阴影
# ---------------------------------------------------------------------------


def test_paper_texture_is_tileable_256() -> None:
    width, height, size = _png_info(TEXTURE_DIR / "paper.png")
    assert (width, height) == (256, 256), "paper.png 必须是 256×256 周期纹理"
    assert size > 2_000, "paper.png 体积过小，可能为纯色图"


def test_relief_texture_within_size_budget() -> None:
    width, height, size = _png_info(TEXTURE_DIR / "relief_world.png")
    assert (width, height) == (1024, 512), "relief_world.png 应为 1024×512"
    assert size <= RELIEF_MAX_BYTES, f"relief_world.png 超过 350 KB：{size} 字节"


# ---------------------------------------------------------------------------
# 4. 离线 map-style.json
# ---------------------------------------------------------------------------


def test_map_style_is_offline_v8() -> None:
    text = _read_text(MAP_STYLE_PATH)
    style = json.loads(text)
    assert style["version"] == 8
    assert style["name"] == "Chronicle Imperator Offline"
    sprite = style["sprite"]
    assert isinstance(sprite, str) and sprite
    assert not sprite.startswith(("http://", "https://", "//")), f"sprite 非相对路径：{sprite}"
    assert sprite.startswith("./"), f"sprite 应为 ./ 相对路径：{sprite}"
    assert sprite.endswith("sprites/sprite")
    assert style["sources"] == {}
    layers = style["layers"]
    assert isinstance(layers, list) and layers
    background = layers[0]
    assert background["id"] == "bg"
    assert background["type"] == "background"
    assert background["paint"]["background-color"] == "#0b1a17"
    assert not _offline_offenders(MAP_STYLE_PATH)


# ---------------------------------------------------------------------------
# 5. 地图模块与样式表完全离线
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MAP_MODULES)
def test_map_module_exists_and_offline(name: str) -> None:
    path = MAP_JS_DIR / name
    assert path.is_file(), f"缺少地图模块：{path}"
    assert not _offline_offenders(path), f"{name} 存在外网依赖"


def test_map_stylesheet_exists_and_offline() -> None:
    assert MAP_CSS_PATH.is_file(), f"缺少样式表：{MAP_CSS_PATH}"
    assert not _offline_offenders(MAP_CSS_PATH)
    css = _read_text(MAP_CSS_PATH)
    for selector in (
        ".maplibre-host",
        ".ml-label-layer",
        ".ml-country-label",
        ".ml-province-label",
        ".province-info-card",
    ):
        assert selector in css, f"map.css 缺少 {selector} 样式"
    for token in (
        "--bg",
        "--panel",
        "--ink",
        "--ink-dim",
        "--accent",
        "--accent-strong",
        "--border",
        "--danger",
    ):
        assert f"var({token}" in css, f"map.css 未复用四时代变量 {token}"


def test_layers_module_defines_three_principle_stack() -> None:
    source = _read_text(MAP_JS_DIR / "layers.js")
    for layer_id in (
        "bg",
        "relief",
        "paper",
        "prov-fill",
        HATCH_LAYER_HINT,
        "country-inner-1",
        "country-inner-2",
        "country-inner-3",
        "country-glow",
        "country-edge",
        "prov-line",
        "diplo-arcs",
        "war-front",
        "selection",
    ):
        assert layer_id in source, f"layers.js 缺少图层 {layer_id}"
    assert "fill-pattern" in source and "hatch" in source
    assert "promoteId: 'province_id'" in source
    assert "promoteId: 'buffer_id'" in source


# ---------------------------------------------------------------------------
# 6. feature-state 性能铁律（静态检查）
# ---------------------------------------------------------------------------


def test_apply_feature_states_never_rebuilds_sources() -> None:
    source = _read_text(MAP_JS_DIR / "feature-state.js")
    for forbidden in ("setData", "removeLayer", "removeSource"):
        assert forbidden not in source, f"feature-state.js 不应出现 {forbidden}"
    for required in ("export function applyFeatureStates", "setFeatureState", "setPaintProperty"):
        assert required in source, f"feature-state.js 缺少 {required}"

    # 七种模式与透明度契约
    for mode in (
        "political",
        "crisis",
        "diplomacy",
        "development",
        "anomaly",
        "manpower",
        "terrain",
    ):
        assert mode in source, f"feature-state.js 缺少模式 {mode}"
    assert "0.72" in source and "0.62" in source and "0.0" in source


# ---------------------------------------------------------------------------
# 7. node --check：6 个 ES 模块语法全部通过
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MAP_MODULES)
def test_map_modules_pass_node_check(name: str) -> None:
    node = shutil.which("node")
    if not node:  # pragma: no cover - 无 Node 的开发机
        pytest.skip("未安装 node，跳过语法检查")
    path = MAP_JS_DIR / name
    completed = subprocess.run(
        [node, "--check", str(path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, f"{name} node --check 失败：{completed.stderr.strip()}"


# ---------------------------------------------------------------------------
# 8. 四时代省份 id 集合一致
# ---------------------------------------------------------------------------


def _province_ids(geojson_path: Path) -> set[str]:
    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert payload["type"] == "FeatureCollection"
    return {
        str(feature.get("properties", {}).get("province_id"))
        for feature in payload["features"]
    }


@pytest.mark.parametrize("era_key", ERA_KEYS)
def test_era_province_ids_match_index(era_key: str) -> None:
    era_dir = ROOT / "data" / "maps" / era_key
    geojson_ids = _province_ids(era_dir / "provinces.geojson")
    index = json.loads((era_dir / "provinces.index.json").read_text(encoding="utf-8"))
    assert isinstance(index, dict) and index
    index_ids = {str(key) for key in index}
    assert geojson_ids == index_ids, f"{era_key} 省份 id 集合不一致"
    for province_id in geojson_ids:
        assert index[province_id].get("province_id", province_id) == province_id


# ---------------------------------------------------------------------------
# 9. FastAPI 静态路由（离线资产 + 新增 JS/CSS）
# ---------------------------------------------------------------------------


STATIC_ROUTES = (
    "/vendor/maplibre-gl.js",
    "/vendor/maplibre-gl.css",
    "/assets/sprites/sprite.png",
    "/assets/sprites/sprite@2x.png",
    "/assets/sprites/sprite.json",
    "/assets/sprites/sprite@2x.json",
    "/assets/textures/paper.png",
    "/assets/textures/relief_world.png",
    "/styles/map-style.json",
    "/styles/map.css",
    "/js/map/engine.js",
    "/js/map/layers.js",
    "/js/map/feature-state.js",
    "/js/map/labels.js",
    "/js/map/province-panel.js",
    "/js/map/legend.js",
)


@pytest.mark.parametrize("route", STATIC_ROUTES)
def test_offline_static_routes_are_served(client: TestClient, route: str) -> None:
    response = client.get(route)
    assert response.status_code == 200, f"{route} -> {response.status_code}"
    assert response.content, f"{route} 返回空内容"
