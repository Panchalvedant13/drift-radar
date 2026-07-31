"""FastAPI sidecar exposing the radar over HTTP."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from driftradar import metrics
from driftradar.config import Settings
from driftradar.logging_utils import configure_logging, get_logger, log_ctx, request_id_var
from driftradar.radar import DriftRadar, NoReferenceError, RadarError, SchemaError

logger = get_logger("driftradar.service")

MAX_BATCH_ROWS = 10_000


class ReferencePayload(BaseModel):
    numeric: dict[str, list[float]] = Field(default_factory=dict)
    categorical: dict[str, list[str]] = Field(default_factory=dict)
    predictions: list[float] | None = None


class LogRow(BaseModel):
    features: dict[str, float | str | None] = Field(default_factory=dict)
    prediction: float | None = None


class LogPayload(BaseModel):
    rows: list[LogRow]

    @field_validator("rows")
    @classmethod
    def _bounded(cls, v: list[LogRow]) -> list[LogRow]:
        if not v:
            raise ValueError("rows must not be empty")
        if len(v) > MAX_BATCH_ROWS:
            raise ValueError(f"batch of {len(v)} rows exceeds limit of {MAX_BATCH_ROWS}")
        return v


def create_app(settings: Settings | None = None, radar: DriftRadar | None = None) -> FastAPI:
    settings = settings or Settings.load()
    configure_logging(settings.log_level)
    radar = radar or DriftRadar(settings)
    if settings.snapshot_path and radar.restore():
        log_ctx(logger, logging.INFO, "state restored from snapshot",
                path=settings.snapshot_path)

    app = FastAPI(title="drift-radar", version="0.1.0", docs_url="/docs")
    app.state.radar = radar
    app.state.settings = settings

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = rid
        return response

    @app.exception_handler(RadarError)
    async def radar_error_handler(request: Request, exc: RadarError):
        status = 409 if isinstance(exc, NoReferenceError) else 422
        reason = "no_reference" if isinstance(exc, NoReferenceError) else "schema"
        metrics.INGEST_ERRORS.labels(reason=reason).inc()
        log_ctx(logger, logging.WARNING, "request rejected",
                path=request.url.path, error=str(exc))
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    @app.get("/health")
    async def health():
        return {"status": "ok", "has_reference": radar.has_reference}

    @app.post("/reference", status_code=201)
    async def register_reference(payload: ReferencePayload):
        try:
            summary = radar.register_reference(
                numeric=payload.numeric,
                categorical=payload.categorical,
                predictions=payload.predictions,
            )
        except (ValueError, TypeError) as exc:
            raise SchemaError(str(exc)) from exc
        return summary

    @app.post("/log")
    async def log_rows(payload: LogPayload):
        started = time.perf_counter()
        try:
            result = radar.log_rows([row.model_dump() for row in payload.rows])
        except (ValueError, TypeError) as exc:
            raise SchemaError(str(exc)) from exc
        metrics.ROWS_INGESTED.inc(result["ingested"])
        metrics.BATCHES_INGESTED.inc()
        if result["evaluated"]:
            metrics.EVALUATIONS.inc()
            metrics.publish_status(radar.status(), radar.machine_states())
            for tr in result["transitions"]:
                if tr["to"] == "ALARM":
                    metrics.ALARMS.labels(feature=tr["feature"]).inc()
        metrics.LOG_LATENCY.observe(time.perf_counter() - started)
        return result

    @app.get("/drift/status")
    async def drift_status():
        return radar.status()

    @app.post("/drift/evaluate")
    async def force_evaluate():
        transitions = radar.evaluate()
        metrics.EVALUATIONS.inc()
        metrics.publish_status(radar.status(), radar.machine_states())
        return {"transitions": transitions}

    @app.post("/snapshot")
    async def snapshot():
        radar.snapshot()
        return {"snapshot_path": settings.snapshot_path}

    @app.get("/metrics")
    async def prometheus_metrics():
        return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:
    import uvicorn

    settings = Settings.load()
    uvicorn.run(create_app(settings), host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
