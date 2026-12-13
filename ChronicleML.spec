# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包规格：目录模式（--onedir），无控制台窗口。

用法：``pyinstaller --noconfirm ChronicleML.spec``
产物：``dist/ChronicleML/ChronicleML.exe``（启动入口为仓库根的 run.py）。

运行期资源只打包 datas 中列明的项；原始数据、训练脚本与测试目录
一律不进入安装包。``data/maps`` 只带运行时真正读取的烘焙产物：
``*.png`` 贴图与 ``provinces_meta.json`` / ``provinces.index.json`` /
``adjacency.json`` / ``hre_adjacency.json``；所有 ``*.geojson``
（含 era*/provinces.geojson 与 data/maps/world_*.geojson，共 ~24 MB）
仅供离线烘焙与回归测试，留在仓库而不进包。
"""

from pathlib import Path

block_cipher = None

# spec 被 PyInstaller 执行时 __file__ 指向仓库根；被测试 exec 时退回 cwd。
_ROOT = Path(globals()["__file__"]).resolve().parent if "__file__" in globals() else Path.cwd()
if not (_ROOT / "data" / "maps").is_dir():
    _ROOT = Path.cwd()

# 运行时必需的地图文件（按 era 目录逐个打包，避免整目录携带 .geojson）
MAP_ERA_KEYS = ("era1", "era2", "era3", "era4")
MAP_RUNTIME_FILES = (
    "provinces_meta.json",
    "provinces.index.json",
    "adjacency.json",
    "hre_adjacency.json",
    "provinces_id.png",
    "terrain_paper.png",
    "border_sdf.png",
)


def _map_datas():
    """data/maps/era*/ 下仅收集 *.png 与已知运行时 JSON（缺文件自动跳过）。"""
    entries = []
    for era_key in MAP_ERA_KEYS:
        era_dir = _ROOT / "data" / "maps" / era_key
        if not era_dir.is_dir():
            continue
        for name in MAP_RUNTIME_FILES:
            path = era_dir / name
            if path.is_file():
                entries.append((f"data/maps/{era_key}/{name}", f"data/maps/{era_key}"))
    return entries

hiddenimports = [
    # uvicorn 运行期按字符串动态导入的模块
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    # 桌面窗口
    "webview",
    "webview.platforms.edgechromium",
    # 应用入口与 sklearn / scipy 的动态扩展
    "backend.main",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
    "sklearn.tree._utils",
    "scipy.special._cdflib",
    # 纯 Python 子包 / 子模块：只在 joblib 反序列化时按类名导入，静态分析看不到。
    # 缺失时 `--check-only` 仍退出 0（只查 HTTP 200），但四个时代的 bundle 全部
    # `fallback_mode=true` / `status=invalid_bundle`，静默退化到启发式模型。
    # 本清单由 `models/era*/*.joblib` 的字节级扫描 + `find_spec` 过滤得出
    # （tests/test_launcher.py 有对应断言，防止后续新增模型类时再次静默退化）。
    "sklearn._loss",
    "sklearn._loss._loss",
    "sklearn._loss.link",
    "sklearn._loss.loss",
    "sklearn.calibration",
    "sklearn.cluster",
    "sklearn.cluster._kmeans",
    "sklearn.discriminant_analysis",
    "sklearn.dummy",
    "sklearn.ensemble",
    "sklearn.ensemble._forest",
    "sklearn.ensemble._gb",
    "sklearn.ensemble._stacking",
    "sklearn.ensemble._weight_boosting",
    "sklearn.impute",
    "sklearn.impute._base",
    "sklearn.isotonic",
    "sklearn.linear_model",
    "sklearn.linear_model._logistic",
    "sklearn.linear_model._ridge",
    "sklearn.metrics",
    "sklearn.metrics._dist_metrics",
    "sklearn.mixture",
    "sklearn.mixture._gaussian_mixture",
    "sklearn.naive_bayes",
    "sklearn.neighbors",
    "sklearn.neighbors._kd_tree",
    "sklearn.neighbors._unsupervised",
    "sklearn.neural_network",
    "sklearn.neural_network._multilayer_perceptron",
    "sklearn.neural_network._stochastic_optimizers",
    "sklearn.pipeline",
    "sklearn.preprocessing",
    "sklearn.preprocessing._data",
    "sklearn.preprocessing._label",
    "sklearn.svm",
    "sklearn.svm._classes",
    "sklearn.tree",
    "sklearn.tree._classes",
    "sklearn.tree._tree",
    "sklearn.utils",
    "sklearn.utils._bunch",
]

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=[],
    datas=[
        ("frontend", "frontend"),
        ("backend/era_configs", "backend/era_configs"),
        ("models", "models"),
        *_map_datas(),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 构建期 / 图表 / 地理 / 测试专用依赖：运行期不需要，排除后安装包显著瘦身
        "pandas",
        "matplotlib",
        "PIL",
        "shapely",
        "tkinter",
        "pyarrow",
        "IPython",
        "pytest",
        "tests",
        "reports",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChronicleML",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ChronicleML",
)
