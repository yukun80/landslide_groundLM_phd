from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import db
from backend.api.routes import router
from backend.api.v3 import router as v3
from backend.api.v4 import router as v4
from backend.core.batch_runner import recover_interrupted
from backend.core.refinement_review import PreviewMissing
from backend.settings import HOME


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    recover_interrupted()
    yield


app = FastAPI(title="GeoHazard Studio", version="1.0", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and urlparse(origin).hostname not in (
        "127.0.0.1",
        "localhost",
        "testserver",
    ):
        return JSONResponse({"detail": "仅限本机操作"}, 403)
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/index.html", "/api/settings") or path.startswith("/api/cohorts"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(PreviewMissing)
async def missing_preview(request: Request, exc: PreviewMissing):
    return JSONResponse({"detail": str(exc)}, 410)


async def invalid(request: Request, exc: Exception):
    return JSONResponse({"detail": str(exc)[:400]}, 422)


for error in (
    ValueError,
    TypeError,
    OSError,
    KeyError,
    IndexError,
    RuntimeError,
    ImportError,
):
    app.add_exception_handler(error, invalid)
app.include_router(router)
app.include_router(v3)
app.include_router(v4)
dist = HOME / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
