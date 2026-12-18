"""HTTP layer: validation, status codes and server-sent events. Logic lives in AskService.

Run: uvicorn filings.api.app:create_app --factory --proxy-headers  (one worker: each worker loads the models)
"""
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Iterator, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from filings.api.service import AskService, Refused

log = logging.getLogger(__name__)
access_log = logging.getLogger("filings.api.access")
STATIC = Path(__file__).parent / "static"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


NO_NUL = r"^[^\x00]*$"  # Postgres text cannot hold NUL


class AskIn(BaseModel):
    question: str = Field(max_length=5000, pattern=NO_NUL)  # hard payload bound; the configured limit is checked below


class FeedbackIn(BaseModel):
    request_id: uuid.UUID
    rating: Literal["up", "down"]
    comment: str = Field("", max_length=500, pattern=NO_NUL)


def build_service():
    """Real dependencies, loaded once at startup."""
    from filings.api.guards import Budget, RateLimiter
    from filings.api.service import make_pool, utc_midnight
    from filings.config import load_settings
    from filings.db.connection import connect
    from filings.db.migrate import migrate
    from filings.db.queries import spent_since
    from filings.graph.graph import make_deps
    from filings.graph.state import GraphConfig

    from filings.api.logs import setup_logging

    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    s, cfg = load_settings(), GraphConfig()
    conn = connect(s.database_url, register_vector=False)
    migrate(conn)
    conn.close()
    pool = make_pool(s.database_url, max_size=s.max_concurrent + 2)
    with pool.connection() as conn:
        deps = make_deps(s, cfg, conn, serving=True)  # each request borrows its own connection
        spent = spent_since(conn, utc_midnight())
    if s.daily_spend_cap_usd > 0 and s.price_input_per_mtok == 0 and s.price_output_per_mtok == 0:
        log.warning("spend_cap_inactive: PRICE_INPUT_PER_MTOK and PRICE_OUTPUT_PER_MTOK are 0, so the daily cap "
                    "only counts EXTRA_COST_PER_QUESTION_USD")
    return AskService(s, pool, deps, cfg, Budget(s.daily_spend_cap_usd, s.max_cost_per_request_usd, spent),
                      RateLimiter(s.rate_limit_per_minute, s.rate_limit_per_day)), pool


def _sse(events: Iterator[dict]) -> Iterator[str]:
    for e in events:
        if e["type"] == "ping":
            yield ": ping\n\n"  # SSE comment: clients skip it
            continue
        yield f"event: {e['type']}\ndata: {json.dumps(e, default=str)}\n\n"


def create_app(service: AskService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is not None:
            yield
            return
        app.state.service, pool = build_service()
        yield
        pool.close()

    app = FastAPI(title="SEC Filings Analyst", lifespan=lifespan)
    if service is not None:
        app.state.service = service

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid, started = str(uuid.uuid4()), time.monotonic()
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger UI loads its assets from a CDN
            response.headers["Content-Security-Policy"] = CSP
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # revalidate (cheap 304) so a deploy's new JS is used
        access_log.info("request", extra={"request_id": rid, "method": request.method, "path": request.url.path,
                                          "status": response.status_code,
                                          "ms": int((time.monotonic() - started) * 1000)})
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        ok, reason = request.app.state.service.ready()
        return JSONResponse({"status": "ok"} if ok else {"status": "unavailable", "reason": reason},
                            status_code=200 if ok else 503)

    @app.get("/companies")
    def companies(request: Request):
        svc = request.app.state.service
        return {"companies": svc.catalog(), "examples": svc.examples}

    @app.get("/figures")
    def figures(request: Request, ticker: Annotated[list[str], Query(max_length=10)], metric: str, start: int = 0,
                end: int = 9999):
        rows = request.app.state.service.figures(ticker, metric, start, end)
        if rows is None:
            raise HTTPException(422, "unknown company or metric, or too many companies")
        return {"rows": rows}

    @app.post("/ask")
    def ask(body: AskIn, request: Request):
        svc: AskService = request.app.state.service
        question = body.question.strip()
        if not question or len(question) > svc.s.max_question_chars:
            raise HTTPException(422, f"question must be 1 to {svc.s.max_question_chars} characters")
        started = svc.start(question, request.state.request_id, request.client.host if request.client else "unknown")
        if isinstance(started, Refused):
            headers = {"Retry-After": str(started.retry_after)} if started.retry_after else None
            return JSONResponse({"detail": started.detail, "examples": started.examples},
                                status_code=started.status, headers=headers)
        return StreamingResponse(_sse(started.events), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/feedback", status_code=204)
    def feedback(body: FeedbackIn, request: Request):
        if not request.app.state.service.feedback(str(body.request_id), body.rating, body.comment):
            raise HTTPException(404, "unknown request id")
        return Response(status_code=204)

    return app
