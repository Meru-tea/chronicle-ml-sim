"""局部割省 / 整国吞并的领土覆盖语义回归。

锁定「战争和约割地后，失败国剩余省份在地图上被永久显示为占领斜纹」的修复：
1. 后端 `wars.end_war` 对多省国家局部割让 2 省后，仅 2 个被割省易主，其余省保持原主原控；
   `territory_overrides[loser]` 只记 `status="ceded"` + `province_transfers`，不写国家级 `owner`；
2. `engine._build_map_states` 不把局部割省当成整国吞并；
3. 前端 `ProvinceLut.ownerOf` / `controllerOf` 不把局部割省的 `owner` 套到整国，
   也不拿静态 `controller_id` 与动态 `owner` 比对误盖占领斜纹。

纯后端用例不启动 FastAPI；前端 LUT 用例通过 node 加载改写 import 后的 lut.js。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from backend import wars
from backend.engine import SimulationEngine

ROOT = Path(__file__).resolve().parents[1]


def _reset_truces(state) -> None:
    for neighbor in state.neighbors:
        neighbor["truce_until_turn"] = 0
    for polity in state.polities.values():
        polity["truce_until_turn"] = 0


def test_era3_rus_ott_partial_cession_keeps_remaining_provinces_ott():
    """模拟 Era 3 RUS vs OTT：割 2 个边境省后，其余奥斯曼省份不被占领、不被错判易主。"""
    engine = SimulationEngine()
    engine.start_era("era3_imperial")
    state = engine.state
    assert state is not None
    state.current_turn = 10
    _reset_truces(state)

    ott_before = sorted(
        pid for pid, p in state.provinces.items() if str(p.get("owner_id")) == "OTT"
    )
    assert len(ott_before) >= 3, "前置条件：奥斯曼应拥有多省"

    war_id = wars.start_war(state, ["RUS"], ["OTT"], initiated_by="ai")
    result = wars.end_war(
        state,
        war_id,
        {"winner": "RUS", "terms": ["war_reparations", "cede_territory"]},
        winner="RUS",
    )
    ceded = [item["province_id"] for item in result["province_transfers"]]
    assert len(ceded) == 2

    # 被割让的 2 省：归属与控制均归 RUS
    for pid in ceded:
        province = state.provinces[pid]
        assert province["owner_id"] == "RUS"
        assert province["controller_id"] == "RUS"

    # 剩余奥斯曼省份：归属与控制均为 OTT，不被视为占领
    remaining = [
        pid for pid, p in state.provinces.items() if str(p.get("owner_id")) == "OTT"
    ]
    assert sorted(remaining) == sorted(pid for pid in ott_before if pid not in ceded)
    assert len(remaining) == len(ott_before) - 2
    for pid in remaining:
        province = state.provinces[pid]
        assert province["owner_id"] == "OTT"
        assert province["controller_id"] == "OTT"
        assert float(province.get("occupation_progress", 0.0) or 0.0) == 0.0
        assert "war_occupation_war_id" not in province

    # territory_overrides 只记局部割省，不写国家级 owner
    override = state.territory_overrides["OTT"]
    assert override["status"] == "ceded"
    assert "owner" not in override
    assert "owner_name" not in override
    assert [item["province_id"] for item in override["province_transfers"]] == ceded

    # province_overrides 只下发发生变更的 2 个被割省
    payload = engine._province_overrides_payload(state)
    assert set(payload) == set(ceded)
    for pid in ceded:
        assert payload[pid]["owner_id"] == "RUS"
        assert payload[pid]["controller_id"] == "RUS"
    for pid in remaining:
        assert pid not in payload

    # map_states：奥斯曼仍是 OTT 的国家节点，不被标为吞并/被占
    state.map_states = engine._build_map_states(state)
    ott_state = state.map_states["OTT"]
    assert ott_state["status"] not in {"annexed", "occupied"}
    assert ott_state["status"] == "truce"
    assert ott_state["owner_code"] == "OTT"
    assert ott_state.get("occupied_by") is None
    assert ott_state.get("display_name_suffix", "") == ""


def test_engine_treats_partial_cession_override_as_non_annexed():
    """`_is_annexed_override` 仅认 status=annexed 且无省级移交的整国吞并。"""
    assert SimulationEngine._is_annexed_override(
        {"owner": "RUS", "status": "annexed", "owner_name": "俄罗斯帝国"}
    ) is True
    assert SimulationEngine._is_annexed_override(
        {"owner": "RUS", "status": "ceded", "province_transfers": [{"province_id": "p1"}]}
    ) is False
    assert SimulationEngine._is_annexed_override(
        {"owner": "RUS", "status": "annexed", "province_transfers": [{"province_id": "p1"}]}
    ) is False
    assert SimulationEngine._is_annexed_override({"status": "annexed"}) is False
    assert SimulationEngine._is_annexed_override(None) is False


_NODE_LUT_JS = r"""
import { pathToFileURL } from 'node:url';

const lutPath = process.env.LUT_FILE;
const { ProvinceLut } = await import(pathToFileURL(lutPath).href);
const lut = new ProvinceLut();
lut.setMeta(
  [
    { idx: 1, province_id: 'p1', owner_id: 'OTT', controller_id: 'OTT' },
    { idx: 2, province_id: 'p2', owner_id: 'OTT', controller_id: 'OTT' },
    { idx: 3, province_id: 'p3', owner_id: 'OTT', controller_id: 'OTT' },
    { idx: 4, province_id: 'p4', owner_id: 'OTT', controller_id: 'RUS' },
  ],
  {},
);
const p1 = lut.provinceById('p1');
const p2 = lut.provinceById('p2');
const p3 = lut.provinceById('p3');
const p4 = lut.provinceById('p4');

// 1) 局部割省：territoryOverrides 带 status=ceded + province_transfers，仅 2 省在 provinceOverrides 易主
const partial = {
  OTT: {
    owner: 'RUS',
    owner_name: '俄罗斯帝国',
    status: 'ceded',
    province_transfers: [
      { province_id: 'p2', from: 'OTT', to: 'RUS' },
      { province_id: 'p3', from: 'OTT', to: 'RUS' },
    ],
  },
};
lut.setStates({}, null, [], {
  territoryOverrides: partial,
  provinceOverrides: {
    p2: { owner_id: 'RUS', controller_id: 'RUS', occupation_progress: 0 },
    p3: { owner_id: 'RUS', controller_id: 'RUS', occupation_progress: 0 },
  },
});
const partialResult = {
  remainingOwner: lut.ownerOf(p1),
  remainingController: lut.controllerOf(p1),
  cededOwner: lut.ownerOf(p2),
  cededController: lut.controllerOf(p2),
  metadataOccupied: lut.controllerOf(p4),
};

// 2) 整国吞并：无省级移交时国家级 owner 回退仍有效
lut.setStates({}, null, [], {
  territoryOverrides: {
    OTT: { owner: 'RUS', owner_name: '俄罗斯帝国', status: 'annexed' },
  },
  provinceOverrides: {},
});
const annexResult = {
  owner: lut.ownerOf(p1),
  controller: lut.controllerOf(p1),
};

// 3) 仅 status=ceded 无 province_transfers 字段时也不套用国家级 owner
lut.setStates({}, null, [], {
  territoryOverrides: { OTT: { owner: 'RUS', status: 'ceded' } },
  provinceOverrides: {},
});
const statusOnlyResult = {
  owner: lut.ownerOf(p1),
  controller: lut.controllerOf(p1),
};

// 4) 整国附庸：宗主颜色 + 附庸色斜纹（v3 契约）
lut.setStates({}, null, [], {
  territoryOverrides: { OTT: { owner: 'RUS', status: 'vassal' } },
  provinceOverrides: {},
});
const vassalResult = {
  owner: lut.ownerOf(p1),
  controller: lut.controllerOf(p1),
};

console.log(JSON.stringify({ partialResult, annexResult, statusOnlyResult, vassalResult }));
"""


def test_frontend_lut_partial_cession_does_not_occupy_remaining_provinces():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node 不可用，跳过前端 LUT 语义回归")

    lut_source = (ROOT / "frontend" / "js" / "map" / "lut.js").read_text(encoding="utf-8")
    three_url = (ROOT / "frontend" / "vendor" / "three.module.min.js").resolve().as_posix()
    rewritten = lut_source.replace(
        "'../../../vendor/three.module.min.js'",
        json.dumps(f"file:///{three_url}"),
    )
    assert rewritten != lut_source, "未能改写 lut.js 的 three 导入路径"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_lut = Path(tmp) / "lut.mjs"
        tmp_lut.write_text(rewritten, encoding="utf-8")
        env = dict(**__import__("os").environ, LUT_FILE=tmp_lut.as_posix())
        proc = subprocess.run(
            [node, "--input-type=module", "-e", _NODE_LUT_JS],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    partial = payload["partialResult"]
    assert partial["remainingOwner"] == "OTT"
    assert partial["remainingController"] is None, "剩余奥斯曼省份不得出现占领斜纹"
    assert partial["cededOwner"] == "RUS"
    assert partial["cededController"] is None, "已割让省份归属与控制均为 RUS，不算占领"
    assert partial["metadataOccupied"] == {"code": "RUS", "progress": 1}, (
        "静态元数据 controller_id != owner_id 的真实占领仍须显示斜纹"
    )

    annex = payload["annexResult"]
    assert annex["owner"] == "RUS"
    assert annex["controller"] is None

    status_only = payload["statusOnlyResult"]
    assert status_only["owner"] == "OTT"
    assert status_only["controller"] is None

    vassal = payload["vassalResult"]
    assert vassal["owner"] == "RUS"
    assert vassal["controller"] == {"code": "OTT", "progress": 1}, "整国附庸保留宗主色+附庸色斜纹"
