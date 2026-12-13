"""Chronicle ML Sim 唯一启动入口。

源码模式与 PyInstaller 冻结模式共用：

* 默认：在后台线程启动 uvicorn 后打开 pywebview 原生桌面窗口；
* ``--web``：启动系统浏览器访问页面（开发期配合 F12 调试）；
* ``--check-only``：后台起服务并校验前端入口资源返回 200、``/api/models/guide``
  四时代模型均为真实 ``trained`` bundle 后退出 0。

冻结模式（``--windowed``）没有控制台，``sys.stdout`` / ``sys.stderr`` 可能为 ``None``，
这里统一重定向到 ``os.devnull``，并给 uvicorn 显式传 ``log_config=None``，
避免日志模块在写 ``None`` 流时崩溃。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass
from typing import Any, Sequence

HOST = "127.0.0.1"
APP_TITLE = "跨时代治国模拟 · ML 沙盘"
READY_PATH = "/api/models/guide"
# 除 API 外还须 200 的前端入口资源（同源静态托管；缺失会让页面停在空白骨架）。
STATIC_PATHS = ("/", "/js/main.js", "/styles/tokens.css")
READY_TIMEOUT = 60.0
STOP_TIMEOUT = 10.0
POLL_INTERVAL = 0.1


def ensure_std_streams() -> None:
    """冻结窗口模式下把缺失的标准流指向 devnull，防止第三方库写 stdout 崩溃。"""
    if not getattr(sys, "frozen", False):
        return
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            setattr(
                sys,
                name,
                open(os.devnull, "w", encoding="utf-8", errors="replace"),
            )


def find_free_port(host: str = HOST) -> int:
    """让操作系统分配一个当前空闲的本地端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ChronicleML",
        description="跨时代治国模拟 · ML 沙盘 桌面启动器",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="改用系统默认浏览器打开页面，保持服务运行（Ctrl+C 退出）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="指定监听端口，0 或省略表示自动选择空闲端口",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        dest="check_only",
        help="仅校验服务与页面可用后退出（验收打包产物用）",
    )
    return parser


@dataclass
class BackgroundServer:
    """后台守护线程里的 uvicorn 实例。"""

    port: int
    server: Any
    thread: threading.Thread

    @property
    def base_url(self) -> str:
        return f"http://{HOST}:{self.port}"

    def stop(self, timeout: float = STOP_TIMEOUT) -> None:
        self.server.should_exit = True
        self.thread.join(timeout)


def start_server(port: int) -> BackgroundServer:
    """在守护线程中启动 FastAPI 应用，立即返回句柄。"""
    import uvicorn

    from backend.main import app

    config = uvicorn.Config(
        app,
        host=HOST,
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        name="chronicle-uvicorn",
        daemon=True,
    )
    thread.start()
    return BackgroundServer(port=port, server=server, thread=thread)


def http_status(url: str, timeout: float = 5.0) -> int:
    """GET 请求返回 HTTP 状态码，网络错误原样抛出。"""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return int(response.status)


def validate_guide_payload(payload: dict[str, Any]) -> list[str]:
    """校验 `/api/models/guide` 的 ``model_status``：四个时代都必须加载真实 bundle。

    纯函数（不发网络请求）：缺时代、``fallback_mode`` 不为 False 或
    ``model_status != "trained"`` 都视为失败，返回人类可读的失败描述列表。
    """
    from backend.engine import ERA_ORDER

    failures: list[str] = []
    status_map = payload.get("model_status")
    if not isinstance(status_map, dict):
        return [f"{READY_PATH} 响应缺少 model_status 映射"]
    for era_id in ERA_ORDER:
        entry = status_map.get(era_id)
        if not isinstance(entry, dict):
            failures.append(f"{READY_PATH} 缺少 {era_id} 的 model_status 条目")
            continue
        if entry.get("fallback_mode") is not False:
            failures.append(
                f"{era_id} 模型处于降级模式 fallback_mode="
                f"{entry.get('fallback_mode')!r}（model_status={entry.get('model_status')!r}）"
            )
            continue
        if entry.get("model_status") != "trained":
            failures.append(
                f"{era_id} 模型状态为 {entry.get('model_status')!r}，期望 'trained'"
            )
    return failures


def wait_for_ready(port: int, timeout: float = READY_TIMEOUT) -> None:
    """轮询就绪探针，超时抛出带诊断信息的 RuntimeError。"""
    url = f"http://{HOST}:{port}{READY_PATH}"
    deadline = time.monotonic() + timeout
    last_error = "尚未收到响应"
    while time.monotonic() < deadline:
        try:
            if http_status(url, timeout=2.0) == 200:
                return
            last_error = f"{url} 返回非 200"
        except (urllib.error.URLError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(POLL_INTERVAL)
    raise RuntimeError(
        f"后端服务在 {timeout:.0f}s 内未就绪（{url}，最后错误：{last_error}）。"
        " 请检查端口是否被占用或依赖是否安装完整。"
    )


def verify_endpoints(base_url: str) -> list[str]:
    """校验前端入口资源与就绪探针：静态资源 200、guide 200 且四时代模型均为 trained。

    ``/api/models/guide`` 只发一次请求：HTTP 状态与 JSON 内容用同一份响应校验
    （旧实现先 ``http_status`` 再 ``http_json``，同一 URL 白跑两次）。

    返回失败描述列表（空表示通过）。
    """
    failures: list[str] = []
    for path in STATIC_PATHS:
        url = f"{base_url}{path}"
        try:
            status = http_status(url)
        except (urllib.error.URLError, OSError) as exc:
            failures.append(f"{url} 请求失败：{type(exc).__name__}: {exc}")
            continue
        if status != 200:
            failures.append(f"{url} 返回 {status}，期望 200")

    guide_url = f"{base_url}{READY_PATH}"
    try:
        with urllib.request.urlopen(guide_url, timeout=10.0) as response:
            status = int(response.status)
            raw = response.read()
    except urllib.error.HTTPError as exc:
        failures.append(f"{guide_url} 返回 {exc.code}，期望 200")
        return failures
    except (urllib.error.URLError, OSError) as exc:
        failures.append(f"{guide_url} 请求失败：{type(exc).__name__}: {exc}")
        return failures

    if status != 200:
        failures.append(f"{guide_url} 返回 {status}，期望 200")
        return failures
    try:
        guide = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        failures.append(f"{guide_url} JSON 解析失败：{type(exc).__name__}: {exc}")
        return failures

    if not isinstance(guide, dict):
        failures.append(f"{guide_url} 响应不是 JSON 对象")
    else:
        failures.extend(validate_guide_payload(guide))
    return failures


def run_check_only(port: int, timeout: float = READY_TIMEOUT) -> int:
    """起服务 → 校验前端资源 200 与四时代模型均为 trained → 优雅关闭；返回进程退出码。"""
    background = start_server(port)
    try:
        wait_for_ready(port, timeout=timeout)
        failures = verify_endpoints(background.base_url)
        if failures:
            for message in failures:
                print(f"[ChronicleML] 自检失败：{message}", file=sys.stderr)
            return 1
        print(
            f"[ChronicleML] 自检通过：{background.base_url}"
            f"（{'、'.join(STATIC_PATHS)} 均为 200，{READY_PATH} 四时代模型均为 trained）"
        )
        return 0
    except RuntimeError as exc:
        print(f"[ChronicleML] {exc}", file=sys.stderr)
        return 1
    finally:
        background.stop()


def run_desktop(url: str) -> None:
    """打开原生桌面窗口，窗口关闭后返回。"""
    import webview

    webview.create_window(
        APP_TITLE,
        url,
        width=1440,
        height=900,
        min_size=(1200, 760),
    )
    webview.start()


def run_browser(url: str) -> None:
    """拉起系统浏览器并保持服务，直到 Ctrl+C。"""
    webbrowser.open(url)
    print(f"[ChronicleML] 服务运行于 {url}，按 Ctrl+C 退出。")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("[ChronicleML] 收到中断信号，正在关闭……")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ensure_std_streams()

    if args.port and not 1 <= args.port <= 65535:
        print(f"[ChronicleML] 非法端口：{args.port}", file=sys.stderr)
        return 2

    port = args.port or find_free_port()

    if args.check_only:
        return run_check_only(port)

    background = start_server(port)
    try:
        wait_for_ready(port)
        if args.web:
            run_browser(background.base_url)
        else:
            run_desktop(background.base_url)
        return 0
    except RuntimeError as exc:
        print(f"[ChronicleML] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("[ChronicleML] 收到中断信号，正在关闭……")
        return 0
    finally:
        background.stop()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
