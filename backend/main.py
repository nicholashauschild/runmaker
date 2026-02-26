"""RunMaker — FastAPI application entrypoint."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.v1 import routes as v1_routes

_FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

app = FastAPI(
    title="RunMaker",
    description="Generate personalised running routes from OpenStreetMap data.",
    version="0.1.0",
)

# API routes
app.include_router(v1_routes.router, prefix="/api/v1")

# Serve static frontend assets (JS, CSS, images …)
app.mount(
    "/static",
    StaticFiles(directory=_FRONTEND_DIR / "static"),
    name="static",
)


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the frontend SPA entry point."""
    return FileResponse(_FRONTEND_DIR / "index.html")
