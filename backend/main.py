"""FastAPI 入口：6 个 RESTful API + 静态地图/前端托管。"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from . import schemas
from .engine import EngineError, SimulationEngine
from .paths import get_resource_path

T = TypeVar("T")

app = FastAPI(title="Chronicle ML Sim", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Phase 2：大载荷（省份索引 / 多国容器）压缩，阈值 1024 字节
app.add_middleware(GZipMiddleware, minimum_size=1024)

engine = SimulationEngine()


def _run(action: Callable[[], T]) -> T:
    try:
        return action()
    except EngineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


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
        )
    )


@app.post("/api/turn/next", response_model=schemas.TurnNextResponse)
def turn_next(request: schemas.TurnNextRequest) -> Any:
    return _run(
        lambda: engine.next_turn(
            dict(request.sliders),
            request.selected_event_option_id,
            enforce_event_locks=True,
        )
    )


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
