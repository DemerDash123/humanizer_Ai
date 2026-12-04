"""FastAPI application entry point."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api import router
from .config import settings
from .db import init_db
from .security import SECURITY_HEADERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("textlens")
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app):
    init_db()
    from . import jobs
    jobs.recover_on_startup()
    try:
        from .detection.engine import get_model
        get_model()
        log.info("detector model loaded")
    except Exception as e:
        log.error("detector model could not be loaded: %s (run research/train.py)", type(e).__name__)
    yield


app = FastAPI(title="TextLens", version="1.0.0", lifespan=lifespan,
              docs_url="/api/docs" if settings.env != "production" else None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"], allow_headers=["Content-Type", "X-CSRF-Token"])


if settings.single_user:
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    # No sign-in in this mode, so only accept requests addressed to this machine (blocks DNS-rebinding pages).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = uuid.uuid4().hex[:10]
    t = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error rid=%s path=%s", rid, request.url.path)
        response = JSONResponse({"detail": "Internal server error.", "request_id": rid}, status_code=500)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    # never log bodies or query strings (could contain document text)
    log.info("rid=%s %s %s %s %.0fms", rid, request.method, request.url.path, response.status_code, (time.perf_counter() - t) * 1000)
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    msgs = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e.get("loc", []) if x != "body")
        msg = str(e.get("msg", "invalid")).replace("Value error, ", "")
        msgs.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse({"detail": "; ".join(msgs)}, status_code=422)


app.include_router(router)

if FRONTEND.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (FRONTEND / path).resolve()
        if path and f.is_file() and FRONTEND in f.parents:
            return FileResponse(f)
        return FileResponse(FRONTEND / "index.html")
