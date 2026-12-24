"""FastAPI application factory."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import routes, ws
from app.config import Settings, get_settings
from app.learner.db import init_db, make_engine, make_sessionmaker
from app.learner.repo import LearnerRepo
from app.metrics import Metrics
from app.providers.registry import Providers, build_providers
from app.ratelimit import Limits

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(settings: Settings | None = None, providers: Providers | None = None) -> FastAPI:
    settings = settings or get_settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        engine = make_engine(settings.database_url)
        await init_db(engine)
        app.state.settings = settings
        app.state.metrics = metrics
        app.state.repo = LearnerRepo(make_sessionmaker(engine))
        app.state.providers = providers or build_providers(settings, metrics)
        if providers is not None:
            app.state.providers.router.metrics = metrics
        app.state.active_sessions = 0
        app.state.limits = Limits(settings)
        try:
            yield
        finally:
            # Graceful drain: let live conversations finish closing (and write their session rows)
            # before the DB engine and HTTP clients go away.
            for _ in range(int(settings.shutdown_drain_s / 0.05)):
                if app.state.active_sessions <= 0:
                    break
                await asyncio.sleep(0.05)
            await app.state.repo.drain()
            await app.state.providers.aclose()
            await engine.dispose()

    app = FastAPI(title="BolSathi", version="0.1.0", lifespan=lifespan,
                  description="Real-time Hinglish-aware voice English tutor")
    @app.middleware("http")
    async def api_rate_limit(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            ip = request.client.host if request.client else "unknown"
            if not request.app.state.limits.api_minute.allow(ip):
                return JSONResponse({"detail": "Too many requests. Try again in a minute."}, status_code=429,
                                    headers={"Retry-After": "60"})
        return await call_next(request)

    app.include_router(routes.router)
    app.include_router(ws.router)
    if STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


app = create_app()
