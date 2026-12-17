"""Loopback-only read services. No upload or arbitrary inference routes."""

import json
import logging
import os
import time
from functools import lru_cache
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi import Query as Param
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException

from spacebio_ai.services.research import WARNING, Catalog, Page, Query

app = FastAPI(
    title="SpaceBio AI · Research records", version="1.0", description=WARNING
)
log = logging.getLogger("spacebio.read")
log.setLevel(os.getenv("SPACEBIO_LOG", "INFO"))
if not log.handlers:
    log.addHandler(logging.StreamHandler())


@lru_cache
def store():
    return Catalog()


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(100, ge=1, le=5000)
    offset: int = Field(0, ge=0, le=100000)
    sort: str = ""
    desc: bool = False
    gene: str = ""
    search: str = ""
    filters: str = Field(
        "{}", description='JSON exact matches, e.g. {"mission":"RR-6"}'
    )
    mission: str | None = None
    accession: str | None = None
    tissue: str | None = None
    feature: str | None = None
    sample_id: str | None = None
    analysis: str | None = None
    symbol: str | None = None


def error(code, message):
    return JSONResponse(
        status_code=code,
        content={"error": {"code": code, "message": message}, "warning": WARNING},
    )


@app.middleware("http")
async def protect(request: Request, call_next):
    start = time.perf_counter()
    if len(request.scope["query_string"]) > 4096 or len(request.url.path) > 350:
        return error(414, "Request too long")
    if (
        request.headers.get("content-length", "0") != "0"
        or "transfer-encoding" in request.headers
    ):
        return error(413, "Bodies are unsupported")
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 - redact internal paths at the HTTP boundary
        return error(503, "Research catalog unavailable")
    log.info(
        json.dumps(
            {
                "route": getattr(request.scope.get("route"), "path", "unknown"),
                "status": response.status_code,
                "ms": round((time.perf_counter() - start) * 1000, 2),
            }
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return error(422, "Invalid request fields or pagination")


@app.exception_handler(HTTPException)
async def missing(request, exc):
    return error(exc.status_code, "Unsupported record or route")


class Status(BaseModel):
    status: str
    schema_version: str
    mode: str
    revision: str
    warning: str = WARNING


@app.get("/health")
@app.get("/version")
def health() -> Status:
    db = store()
    return Status(
        status="ready",
        schema_version=db.meta["schema"],
        mode=db.mode,
        revision=db.meta["revision"],
    )


def route(path, table, key=None):
    def respond(opts, identifier=None):
        db = store()
        try:
            args = opts.model_dump(exclude_none=True)
            where = json.loads(args.pop("filters"))
            if not isinstance(where, dict):
                return error(422, "Expected a JSON object")
            for k in [
                "mission",
                "tissue",
                "accession",
                "feature",
                "sample_id",
                "analysis",
                "symbol",
            ]:
                if k in args:
                    where[
                        "mission_id"
                        if k == "mission"
                        and table in ["datasets", "samples", "missions"]
                        else k
                    ] = args.pop(k)
            if key:
                where[key] = identifier
            r = db.find(table, Query(filters=where, **args))
            if identifier and not r.total:
                return error(404, "Unknown or unsupported research record")
            return r
        except (ValueError, ValidationError):
            return error(422, "Invalid filters, sort field or marker")

    def single(identifier: str, opts: Annotated[Options, Param()]):
        return respond(opts, identifier)

    def many(opts: Annotated[Options, Param()]):
        return respond(opts)

    app.add_api_route(
        path,
        single if key else many,
        name=path.strip("/").replace("/", "_").replace("{identifier}", "record"),
        methods=["GET"],
        response_model=Page,
    )


for table in [
    "datasets",
    "missions",
    "samples",
    "models",
    "predictions",
    "pathways",
    "experiments",
    "provenance",
    "metrics",
    "scores",
    "registry",
    "folds",
    "annotations",
    "enrichment",
    "stability",
    "contrasts",
    "profiles",
    "gene_importance",
    "by_arm",
    "deletion",
    "calibration",
    "alarms",
    "risk",
    "qc",
    "model_genes",
    "explanations",
    "distances",
    "overlap",
]:
    route("/" + table, table)
for alias, table in [
    ("atlas/tissues", "tissues"),
    ("atlas/embedding", "embedding"),
    ("atlas/expression", "expression"),
    ("atlas/genes", "atlas_genes"),
    ("reliability", "distances"),
    ("networks/pathways", "overlap"),
    ("genes", "model_genes"),
]:
    route("/" + alias, table)
for path, table, key in [
    ("datasets", "datasets", "accession"),
    ("missions", "missions", "mission_id"),
    ("samples", "samples", "sample_id"),
    ("models", "models", "feature"),
    ("predictions", "predictions", "prediction_id"),
    ("genes", "model_genes", "gene_id"),
    ("pathways", "pathways", "pathway"),
]:
    route("/" + path + "/{identifier}", table, key)
for path, table, key in [
    ("models/{identifier}/metrics", "metrics", "feature"),
    ("models/{identifier}/card", "models", "feature"),
    ("predictions/{identifier}/explanation", "explanations", "prediction_id"),
    ("pathways/{identifier}/genes", "annotations", "pathway"),
]:
    route("/" + path, table, key)
