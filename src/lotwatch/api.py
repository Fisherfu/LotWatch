"""Read-only API and dashboard. Requests never touch the data source."""

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .config import load_lines
from .pipeline import run_all, store_for


def create_app(config_dir: str | None = None, data_dir: str | None = None,
               sync_minutes: float | None = None) -> FastAPI:
    lines = load_lines(config_dir or os.getenv("LOTWATCH_CONFIGS", "configs"))
    folder = data_dir or os.getenv("LOTWATCH_DATA", "var")
    minutes = float(os.getenv("LOTWATCH_SYNC_MINUTES", "60")) if sync_minutes is None \
        else sync_minutes
    dry_run = os.getenv("LOTWATCH_NOTIFY", "0") != "1"

    async def loop():
        while True:
            await asyncio.to_thread(run_all, lines, folder, dry_run)
            await asyncio.sleep(minutes * 60)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(loop()) if minutes > 0 else None
        yield
        if task:
            task.cancel()

    app = FastAPI(title="LotWatch", lifespan=lifespan)

    def ready_store(line: str):
        if line not in lines:
            raise HTTPException(404, "unknown line")
        store = store_for(lines[line], folder)
        if store.synced_at() is None:
            raise HTTPException(503, "first cycle has not finished yet")
        return store

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/api/lines")
    def get_lines():
        return [{"code": c.code, "parts": list(c.parts),
                 "metrics": [m for s in c.stations for m in s.metrics]} for c in lines.values()]

    @app.get("/api/lines/{line}/alerts")
    def get_alerts(line: str):
        store = ready_store(line)
        return {"synced_at": store.synced_at(), "alerts": store.alerts()}

    @app.get("/api/lines/{line}/series")
    def get_series(line: str, part: str, metric: str):
        rows = ready_store(line).series(part, metric)
        if not rows:
            raise HTTPException(404, "no such series")
        return rows

    return app
