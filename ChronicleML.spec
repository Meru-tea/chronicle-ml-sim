# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包规格：目录模式（--onedir），无控制台窗口。

用法：``pyinstaller --noconfirm ChronicleML.spec``
产物：``dist/ChronicleML/ChronicleML.exe``（启动入口为仓库根的 run.py）。

运行期资源只打包 datas 中列明的四项；原始数据、训练脚本与测试目录
一律不进入安装包。
"""

block_cipher = None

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
]

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=[],
    datas=[
        ("frontend", "frontend"),
        ("backend/era_configs", "backend/era_configs"),
        ("models", "models"),
        ("data/maps", "data/maps"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["reports", "tests", "pytest"],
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
