"""Same-origin research viewer. All reads pass through the FastAPI service."""

import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi import Query as Q
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.gzip import GZipMiddleware

from spacebio_ai.experiments.tracker import digest
from spacebio_ai.services.research import WARNING, Catalog

from . import main as routes
from .main import app as api
from .main import route


class Viewer(Catalog):
    def __init__(self):
        super().__init__()
        out = Path(os.getenv("SPACEBIO_VIEWER", "artifacts/viewer"))
        j = json.loads((out / "tables.json").read_text())
        self.figures = {}
        for file, h in j.get("figures", {}).items():
            if (
                file
                not in ("failure.png", "atlas.png", "contrast.png", "replication.png")
                or digest(out / file) != h
            ):
                raise ValueError("Invalid figure")
            self.figures[file] = out / file
        for name, h in {
            **j["tables"],
            "embedding": j["atlas"][self.mode + ".parquet"],
        }.items():
            path = out / ((self.mode if name == "embedding" else name) + ".parquet")
            if not name.isidentifier() or digest(path) != h:
                raise ValueError("Invalid viewer artifact")
            view = self.db.read_parquet(str(path))
            view.create_view(name, replace=True)
            self.meta["tables"][name] = {"columns": view.columns}


@lru_cache
def viewer():
    return Viewer()


class Hit(BaseModel):
    category: str
    title: str
    detail: str
    url: str


class Results(BaseModel):
    records: list[Hit]
    warning: str = WARNING


@api.get("/search")
def search(
    q: str = Q("", max_length=80),
    limit: int = Q(12, ge=1, le=30),
    category: str = Q("", max_length=30),
) -> Results:
    with viewer().db.cursor() as c:
        rows = c.execute(
            """SELECT * FROM search_index
  WHERE (?='' OR category=?) AND contains(lower(title || ' ' || detail),lower(?))
  ORDER BY lower(title)=lower(?) DESC, starts_with(lower(title),lower(?)) DESC,
  category='Gene', length(title), title LIMIT ?""",
            [category, category, q, q, q, limit],
        ).fetchall()
    return Results(
        records=[Hit(category=k, title=t, detail=d, url=u) for k, t, d, u in rows]
    )


for name in ["curves", "costs", "frequency", "importance", "replay", "documents"]:
    route("/" + name, name)

# Install the extended store only for the combined server.
routes.store = viewer


@asynccontextmanager
async def startup(app: FastAPI):
    viewer()
    yield


app = FastAPI(lifespan=startup, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1500)
app.mount("/api", api)
dist = Path("frontend/dist")
app.mount("/assets", StaticFiles(directory=dist / "assets", check_dir=False))


@app.get("/figures/{name}")
def figure(name: str):
    if name not in viewer().figures:
        raise HTTPException(404)
    return FileResponse(viewer().figures[name])


@app.get("/{page:path}")
def index(page: str):
    return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
