# RunMaker — Claude Code Project Guide

## Project Overview

A personal web app for planning running routes based on user-supplied criteria (starting location, target distance, terrain preferences, etc.). The app generates a route and renders it on an interactive map. Initially a local-only tool, but architected for eventual public hosting and feature expansion.

---

## Architecture

```
runmaker/
├── backend/          # FastAPI app
│   ├── main.py       # App entrypoint, router registration
│   ├── api/          # Route handlers (versioned: /api/v1/...)
│   ├── services/     # Business logic (route generation, geocoding, etc.)
│   ├── models/       # Pydantic request/response models
│   └── tests/        # pytest test suite
├── frontend/         # Lightweight UI (prefer plain HTML/JS or minimal framework)
│   ├── index.html
│   ├── static/
│   │   ├── js/
│   │   └── css/
└── pyproject.toml    # Single source of truth for deps, linting, tooling
```

**Key principle:** Keep the frontend thin. Serve it statically from FastAPI. Only reach for a JS framework (e.g. Svelte or vanilla JS modules) if complexity demands it.

---

## Tech Stack

| Layer | Choice | Notes |
|---|---|---|
| Backend | FastAPI | Async-first, automatic OpenAPI docs |
| Maps | Leaflet.js + OpenStreetMap | Free, no API key for basic rendering |
| Routing | OSMnx / NetworkX or OpenRouteService API | OSMnx preferred to keep things local |
| Geocoding | Nominatim (OSM) | Free, no key required for personal use |
| Testing | pytest + httpx | httpx for async FastAPI test client |
| Linting | ruff | Replaces flake8 + isort |
| Formatting | black | |
| Dependency mgmt | uv + pyproject.toml | Fast, modern Python tooling |

---

## Code Standards

### Python
- **Type hints are mandatory** on all function signatures and class attributes — no bare `Any` unless genuinely unavoidable.
- **Docstrings on all public functions, classes, and modules** — Google style preferred.
- **No unused imports.** Ruff will catch these; treat them as errors.
- Prefer `pathlib.Path` over `os.path` for file operations.
- Use `pydantic` models for all API input/output — never raw dicts crossing API boundaries.
- Async all the way down in FastAPI route handlers; avoid blocking calls in async context.
- Utilize python classes and focus on an object oriented design.

### Dependencies
- **Keep it minimal.** Before adding a new dependency, ask: can this be done with stdlib or an already-present package?
- Pin versions in `pyproject.toml`. No floating `*` or `>=` without an upper bound in production deps.

### Tests
- Every service function gets at least one unit test.
- Ensure it is easy to tell what a test is doing.
- Every API endpoint gets at least one integration test via `httpx.AsyncClient`.
- Tests live in `backend/tests/` mirroring the module structure they cover.
- Use `pytest` fixtures generously to avoid repetition — no copy-paste test setup.
- Use mocking where necessary, but again, keep it clear what the test is doing.
- Maximizing code and edge case coverage is ideal, but 100% isn't necessary.  Don't over do it.

### Frontend (if JS is needed)
- Vanilla JS or minimal framework only — no React/Vue unless the UI genuinely demands component complexity.
- No build toolchain unless unavoidable. Prefer ES modules loaded directly in the browser.
- Keep all map rendering logic in a single `map.js` module.

---

## API Design Conventions

- All endpoints versioned under `/api/v1/`.
- Request and response bodies are always Pydantic models — document every field.
- Use HTTP semantics correctly: `GET` for reads, `POST` for route generation (it has a body), `422` for validation errors (FastAPI default), `500` only for truly unexpected failures.
- Return meaningful error messages in a consistent envelope:
  ```json
  { "detail": "human-readable explanation" }
  ```

---

## Running Locally

```bash
# Install deps
uv sync

# Start the dev server
uvicorn backend.main:app --reload

# Run tests
pytest

# Lint + format check
ruff check . && black --check .
```

---

## Future Considerations (don't over-engineer now, but keep in mind)

- **Auth:** When going public, add OAuth2 or simple JWT auth. FastAPI has first-class support — don't bake in session-based auth now.
- **Database:** If routes need to be saved, SQLite via SQLAlchemy (async) is fine for personal use; Postgres for public hosting.
- **Route criteria expansion:** elevation preference, surface type (trail vs road), loop vs point-to-point, avoid busy roads — design the route request model to be extensible from day one.
- **Deployment:** The app should be containerizable. Keep environment config in env vars (not hardcoded), use `pydantic-settings` for config management.

---

## What to Avoid

- Don't use `requests` in async code — use `httpx` with `async`/`await`.
- Don't store secrets or API keys in code or version control — use `.env` + `pydantic-settings`.
- Don't return raw exceptions to the client — always catch and map to appropriate HTTP responses.
- Don't let the frontend do routing logic — all route calculation lives in the backend services layer.

---

## Plan implementation

- When working on a plan implementation, the work must be done in a new worktree.
- For worktree names, use feature/* and bug/* conventions with reasonable brief descriptions for the worktree name suffix
- After the plan is implemented, perform all testing and verification to establish confidence in the solution.
- Merge the changes to the mainline only after asking for and receiving confirmation from the prompter.
- Any merges of a branch should be done as a squash, with the commit message following the conventional commit specification.
