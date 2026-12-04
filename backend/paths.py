"""资源路径解析：兼容 PyInstaller 冻结模式与源码运行模式。"""

from __future__ import annotations

import sys
from pathlib import Path


def project_root() -> Path:
    """源码模式下为仓库根目录；冻结模式退化为可执行文件所在目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return project_root()


def get_resource_path(relative_path: str) -> Path:
    """把仓库相对路径解析为绝对路径。

    冻结模式下优先读取 PyInstaller 解包目录 ``sys._MEIPASS``，
    否则读取项目根目录。前导分隔符会被剥离，避免绝对路径逃逸。
    """
    relative = str(relative_path).replace("\\", "/").lstrip("/")
    return (_bundle_root() / relative).resolve()
