"""FastAPI 入口：RESTful API（时代 / 回合 / 事件 / 外交 / 省份 / 属国等）+ 静态地图与前端托管。"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from . import schemas
from .engine import EngineError, SimulationEngine
from .paths import get_resource_path

T = TypeVar("T")

app = FastAPI(title="Chronicle ML Sim", version="1.0.0")
# Phase 2：大载荷（省份索引 / 多国容器）压缩，阈值 1024 字节
app.add_middleware(GZipMiddleware, minimum_size=1024)

engine = SimulationEngine()


def _run(action: Callable[[], T]) -> T:
    try:
        return action()
    except EngineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


def _is_insufficient_points(result: dict[str, Any]) -> bool:
    """判断失败是否因外交点数不足。

    优先读结构化 `error_code`（`insufficient_diplomacy_points`），
    同时保留旧版中文子串回退，兼容未升级的引擎 / 旧响应缓存。
    """
    if str(result.get("error_code") or "") == "insufficient_diplomacy_points":
        return True
    return "外交点数不足" in str(result.get("message") or "")


@app.post("/api/era/start", response_model=schemas.EraStartResponse)
def start_era(request: schemas.EraStartRequest) -> Any:
    return _run(lambda: engine.start_era(request.era_id, difficulty=request.difficulty))


@app.post("/api/turn/preview", response_model=schemas.TurnPreviewResponse)
def preview_turn(request: schemas.TurnPreviewRequest) -> Any:
    return _run(lambda: engine.preview_turn(request.era_id, dict(request.sliders)))


@app.post("/api/diplomacy/act", response_model=schemas.DiplomacyActResponse)
def diplomacy_act(request: schemas.DiplomacyActRequest) -> Any:
    return _run(
        lambda: engine.act_diplomacy(
            request.target_country,
            request.action,
            peace_terms=request.peace_terms,
            ally_ids=request.ally_ids,
            peace_provinces=request.peace_provinces,
        )
    )


@app.get("/api/polities", response_model=schemas.PolitiesResponse)
def list_polities() -> Any:
    """v3 §3.1：政体注册表全景（未开局或缺字段均返回安全默认值）。"""
    return _run(lambda: engine.get_polities())


@app.get("/api/polities/{code}", response_model=schemas.PolityDetailResponse)
def polity_detail(code: str) -> Any:
    """v3 §3.1：单政体详情（未知政体 404）。"""
    return _run(lambda: engine.get_polity_detail(code))


@app.post("/api/subject/act", response_model=schemas.SubjectActResponse)
def subject_act(request: schemas.SubjectActRequest) -> Any:
    """v3 §4.1：属国动作。一般失败 200 + success=False；点数不足 400。"""

    def _action() -> Any:
        result = engine.act_subject_action(request.code, request.action, dict(request.params))
        if not result.get("success") and _is_insufficient_points(result):
            raise EngineError(str(result.get("message") or "外交点数不足"), 400)
        return result

    return _run(_action)


@app.post("/api/colony/act", response_model=schemas.ColonyActResponse)
def colony_act(request: schemas.ColonyActRequest) -> Any:
    """v3 §4.2：殖民地动作。一般失败 200 + success=False；点数不足 400。"""

    def _action() -> Any:
        result = engine.act_colony_action(request.colony_id, request.action, dict(request.params))
        if not result.get("success") and _is_insufficient_points(result):
            raise EngineError(str(result.get("message") or "外交点数不足"), 400)
        return result

    return _run(_action)


@app.post("/api/turn/next", response_model=schemas.TurnNextResponse)
def turn_next(request: schemas.TurnNextRequest) -> Any:
    return _run(
        lambda: engine.next_turn(
            dict(request.sliders),
            request.selected_event_option_id,
            enforce_event_locks=True,
        )
    )


@app.post("/api/game/continue", response_model=schemas.ContinueEndlessResponse)
def game_continue() -> Any:
    return _run(engine.continue_endless)


@app.post("/api/regime/act", response_model=schemas.RegimeActResponse)
def regime_act(request: schemas.RegimeActRequest) -> Any:
    return _run(lambda: engine.act_regime(request.action))


@app.post("/api/province/act", response_model=schemas.ProvinceActResponse)
def province_act(request: schemas.ProvinceActRequest) -> Any:
    return _run(lambda: engine.act_province(request.province_id, request.action))


@app.get("/api/turn/xray", response_model=schemas.XrayResponse)
def turn_xray() -> Any:
    return _run(engine.get_xray)


@app.get("/api/models/guide", response_model=schemas.ModelsGuideResponse)
def models_guide() -> Any:
    return _run(engine.get_models_guide)


maps_dir = get_resource_path("data/maps")
if maps_dir.is_dir():
    app.mount("/data/maps", StaticFiles(directory=str(maps_dir)), name="maps")

frontend_dir = get_resource_path("frontend")
if frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
