"""启动器与打包规格测试：参数解析、空闲端口、服务端点、自检退出码、spec 合法性。"""

from __future__ import annotations

import ast
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run as launcher  # noqa: E402

SPEC = ROOT / "ChronicleML.spec"
REQUIRED_DATAS = {
    ("frontend", "frontend"),
    ("backend/era_configs", "backend/era_configs"),
    ("models", "models"),
    ("data/maps", "data/maps"),
}


def test_parser_defaults_are_desktop_mode():
    args = launcher.build_parser().parse_args([])
    assert args.web is False
    assert args.check_only is False
    assert args.port == 0


def test_parser_accepts_web_port_and_check_only():
    args = launcher.build_parser().parse_args(["--web", "--port", "8123", "--check-only"])
    assert args.web is True
    assert args.port == 8123
    assert args.check_only is True


def test_find_free_port_returns_bindable_port():
    port = launcher.find_free_port()
    assert 1024 <= port <= 65535
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((launcher.HOST, port))


def test_invalid_port_is_rejected():
    assert launcher.main(["--check-only", "--port", "70000"]) == 2


@pytest.fixture(scope="module")
def background():
    server = launcher.start_server(launcher.find_free_port())
    launcher.wait_for_ready(server.port, timeout=60)
    try:
        yield server
    finally:
        server.stop()


def test_background_server_serves_root_and_models_guide(background):
    assert launcher.http_status(f"{background.base_url}/") == 200
    assert launcher.http_status(f"{background.base_url}{launcher.READY_PATH}") == 200
    assert launcher.verify_endpoints(background.base_url) == []
    assert background.thread.is_alive()


def test_server_stops_gracefully():
    server = launcher.start_server(launcher.find_free_port())
    try:
        launcher.wait_for_ready(server.port, timeout=60)
    finally:
        server.stop()
    assert not server.thread.is_alive()


def test_check_only_exits_zero():
    assert launcher.main(["--check-only"]) == 0


def _execute_spec() -> tuple[str, dict]:
    text = SPEC.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(SPEC))

    class _Stub:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.pure = []
            self.zipped_data = []
            self.scripts = []
            self.binaries = []
            self.zipfiles = []
            self.datas = []

    namespace = {
        "Analysis": _Stub,
        "PYZ": _Stub,
        "EXE": _Stub,
        "COLLECT": _Stub,
    }
    exec(compile(tree, str(SPEC), "exec"), namespace)
    return text, namespace


def test_spec_is_valid_and_bundles_only_runtime_assets():
    text, namespace = _execute_spec()
    lowered = text.replace("\\", "/").lower()
    for forbidden in ("data/raw", "data/processed", "ml_pipeline"):
        assert forbidden not in lowered

    analysis = namespace["a"]
    assert analysis.args[0] == ["run.py"]
    assert {tuple(item) for item in analysis.kwargs["datas"]} == REQUIRED_DATAS

    exe = namespace["exe"]
    assert exe.kwargs["name"] == "ChronicleML"
    assert exe.kwargs["console"] is False
    assert exe.kwargs["exclude_binaries"] is True
    assert namespace["coll"].kwargs["name"] == "ChronicleML"


def test_spec_hiddenimports_cover_uvicorn_sklearn_webview():
    _, namespace = _execute_spec()
    hidden = set(namespace["a"].kwargs["hiddenimports"])
    required = {
        "uvicorn.logging",
        "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan.on",
        "webview",
        "backend.main",
        "sklearn.utils._typedefs",
        "sklearn.neighbors._partition_nodes",
        "sklearn.tree._utils",
        "scipy.special._cdflib",
    }
    assert required <= hidden
