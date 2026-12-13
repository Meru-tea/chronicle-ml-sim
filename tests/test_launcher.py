"""启动器与打包规格测试：参数解析、空闲端口、服务端点、自检退出码、spec 合法性。"""

from __future__ import annotations

import ast
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run as launcher  # noqa: E402

SPEC = ROOT / "ChronicleML.spec"

# 运行时真正需要的 data/maps 文件：烘焙贴图 + 省份元数据 / 索引 / 邻接表。
# 所有 *.geojson（含 era*/provinces.geojson 与 data/maps/world_*.geojson）仅供
# 离线烘焙与回归测试使用，不进安装包。
MAP_RUNTIME_JSON = (
    "provinces_meta.json",
    "provinces.index.json",
    "adjacency.json",
    "hre_adjacency.json",
)
MAP_ERA_KEYS = ("era1", "era2", "era3", "era4")


def expected_datas() -> set[tuple[str, str]]:
    """按磁盘实况推导 spec 应有的 datas（目录合并项 + 逐个地图文件）。"""
    datas: set[tuple[str, str]] = {
        ("frontend", "frontend"),
        ("backend/era_configs", "backend/era_configs"),
        ("models", "models"),
    }
    for era_key in MAP_ERA_KEYS:
        era_dir = ROOT / "data" / "maps" / era_key
        for path in sorted(era_dir.iterdir()):
            if path.suffix == ".png" or path.name in MAP_RUNTIME_JSON:
                datas.add((f"data/maps/{era_key}/{path.name}", f"data/maps/{era_key}"))
    return datas


REQUIRED_DATAS = expected_datas()

REQUIRED_EXCLUDES = (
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
)

# 单进程批量 ESM 语法校验驱动：从 stdin 读入绝对路径（每行一个），
# 逐个交给 vm.SourceTextModule 只做解析（不执行、不解析依赖），
# 有问题时向 stdout 输出 `<path>\t<message>` 并以 1 退出；
# 若运行时没有 vm.SourceTextModule（或未开 --experimental-vm-modules）则以 2 退出。
_BATCH_ESM_CHECK_JS = """
const fs = require('fs');
const vm = require('vm');
const { SourceTextModule } = vm;
if (typeof SourceTextModule !== 'function') process.exit(2);
// stdin 在 Windows 文本模式下为 CRLF，按 /\\r?\\n/ 切分并 trim 掉行尾空白
const files = fs.readFileSync(0, 'utf8').split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
const broken = [];
for (const file of files) {
  try {
    new SourceTextModule(fs.readFileSync(file, 'utf8'), { identifier: file });
  } catch (error) {
    const detail = String((error && error.message) || error).split('\\n')[0];
    broken.push(file + '\\t' + detail);
  }
}
if (broken.length) {
  process.stdout.write(broken.join('\\n') + '\\n');
  process.exit(1);
}
"""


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


def _trained_status() -> dict[str, dict[str, object]]:
    return {
        era_id: {
            "era_id": era_id,
            "fallback_mode": False,
            "model_status": "trained",
        }
        for era_id in (
            "era1_ancient",
            "era2_renaissance",
            "era3_imperial",
            "era4_modern",
        )
    }


def test_validate_guide_payload_accepts_all_trained():
    failures = launcher.validate_guide_payload({"model_status": _trained_status()})
    assert failures == []


def test_validate_guide_payload_rejects_fallback_era():
    status = _trained_status()
    status["era3_imperial"] = {
        "era_id": "era3_imperial",
        "fallback_mode": True,
        "model_status": "invalid_bundle",
    }
    failures = launcher.validate_guide_payload({"model_status": status})
    assert len(failures) == 1
    assert "era3_imperial" in failures[0]
    assert "降级" in failures[0]


def test_validate_guide_payload_requires_every_era():
    status = _trained_status()
    status.pop("era4_modern")
    failures = launcher.validate_guide_payload({"model_status": status})
    assert len(failures) == 1
    assert "era4_modern" in failures[0]
    assert launcher.validate_guide_payload({}) == [
        f"{launcher.READY_PATH} 响应缺少 model_status 映射"
    ]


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
        "__file__": str(SPEC),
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
    datas = {tuple(item) for item in analysis.kwargs["datas"]}
    assert datas == REQUIRED_DATAS, (
        "spec datas 与运行时必需资源不一致："
        f"多出 {sorted(datas - REQUIRED_DATAS)}，缺少 {sorted(REQUIRED_DATAS - datas)}"
    )
    # 打包不得携带任何 .geojson（24.2 MB 且运行时不再读取）
    assert not [item for item in datas if str(item[0]).endswith(".geojson")]

    excludes = set(analysis.kwargs["excludes"])
    assert set(REQUIRED_EXCLUDES) <= excludes, sorted(set(REQUIRED_EXCLUDES) - excludes)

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
        # 纯 Python 子包：只在 joblib 反序列化时按类名导入，静态分析看不到。
        # 漏掉任何一个，打包产物的 bundle 都会 `invalid_bundle` 并静默 fallback，
        # 而 `--check-only` 只查 HTTP 200 仍然退出 0（CODE_REVIEW P1-F4）。
        "sklearn.impute",
        "sklearn.mixture",
        "sklearn.neural_network",
        "sklearn.calibration",
    }
    assert required <= hidden


def test_spec_hiddenimports_cover_every_module_referenced_by_model_joblibs():
    """spec 的 hiddenimports 必须覆盖 `models/era*/*.joblib` 里出现的每个模块。

    这条不变量守的是「打包后静默退化」：joblib 反序列化按类名导入模块，
    PyInstaller 静态分析看不到。漏一个就 `invalid_bundle` + `fallback_mode=true`，
    而 `--check-only` 只校验 HTTP 200，仍然退出 0（CODE_REVIEW P1-F4）。
    """
    import importlib.util
    import re
    import zlib

    _, namespace = _execute_spec()
    hidden = set(namespace["a"].kwargs["hiddenimports"])

    pattern = re.compile(rb"(?:sklearn|scipy)\.[A-Za-z0-9_.]{1,80}")
    candidates: set[str] = set()
    for path in sorted((ROOT / "models").glob("era*/*.joblib")):
        raw = path.read_bytes()
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            pass
        for match in pattern.finditer(raw):
            parts = match.group(0).decode("ascii", "ignore").rstrip(".").split(".")
            for end in range(len(parts), 1, -1):
                candidates.add(".".join(parts[:end]))

    referenced = {
        name
        for name in candidates
        if importlib.util.find_spec(name) is not None
    }
    assert referenced, "未见任何 sklearn/scipy 模块引用，joblib 扫描可能失效"
    assert referenced <= hidden, (
        "spec hiddenimports 遗漏模型运行时需要的模块（打包后会静默 fallback）："
        f"{sorted(referenced - hidden)}"
    )


def test_frontend_js_parses_as_es_modules():
    """前端每个 .js 必须能被当作 ES 模块解析。

    回归：`frontend/js/game.js` 曾在对象字面量后面残留一段孤儿三元表达式
    （`};` 之后接 `? brewingSituations : …`），浏览器报
    `Uncaught SyntaxError: Unexpected token '?'`，整个模块图加载失败，
    `boot()` 从不执行 —— 界面停在「等待剧本」，无主菜单、无地图 canvas。

    注意 `node --check <file>.js` **检不出来**：Node 对含 `export` 的文件按 ESM
    处理时会静默放行语法错误（实测 exit 0）。必须用 ESM 解析器。

    性能：34 个模块若逐个 fork `node` 需数秒；这里用单次 `node -e` 载入
    `vm.SourceTextModule` 批量解析全部文件（每个模块只做语法解析，不执行），
    整体 < 1s。
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node 不可用，跳过前端语法门禁")

    files = sorted((ROOT / "frontend" / "js").rglob("*.js"))
    assert files, "frontend/js 下没有找到任何 .js"

    proc = subprocess.run(
        [node, "--experimental-vm-modules", "-e", _BATCH_ESM_CHECK_JS],
        input="\n".join(str(path) for path in files),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 2:
        pytest.skip("当前 node 不支持 vm.SourceTextModule，跳过前端语法门禁")
    if proc.returncode != 0:
        broken: list[str] = []
        for line in proc.stdout.strip().splitlines():
            if not line.strip():
                continue
            path_text, _, detail = line.partition("\t")
            try:
                rel = Path(path_text).resolve().relative_to(ROOT)
            except ValueError:
                rel = path_text
            broken.append(f"{rel}: {detail}".strip())
        assert not broken, "前端 ES 模块语法错误：\n" + "\n".join(
            broken or [proc.stderr.strip()[:800] or "node 校验进程异常退出"]
        )
