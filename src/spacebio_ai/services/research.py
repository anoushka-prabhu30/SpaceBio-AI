"""Bounded read-only projections shared by API and local viewer."""

import os
import re
from time import perf_counter

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from spacebio_ai.storage.catalog import GENES, root, verify

WARNING = "Research only. Uncalibrated across missions. Contributions describe associations. Do not use for operational decisions."


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(default=100, ge=1, le=5000)
    offset: int = Field(default=0, ge=0, le=100000)
    sort: str = Field(default="", max_length=60)
    desc: bool = False
    filters: dict[str, str] = Field(default_factory=dict, max_length=10)
    gene: str = Field(default="", max_length=30)
    search: str = Field(default="", max_length=80)


class Page(BaseModel):
    records: list[dict[str, str | float | int | bool | None]]
    total: int
    offset: int
    warning: str = WARNING


class Catalog:
    def __init__(self, mode=None):
        start = perf_counter()
        self.mode = mode or os.getenv("SPACEBIO_MODE", "portfolio")
        self.meta = verify(self.mode)
        self.db = duckdb.connect(config={"threads": 2, "memory_limit": "192MB"})
        for name in self.meta["tables"]:
            self.db.read_parquet(
                str(root(self.mode) / (name + ".parquet"))
            ).create_view(name)
        self.ready_ms = (perf_counter() - start) * 1000

    def find(self, name, q):
        if name not in self.meta["tables"]:
            raise KeyError(name)
        cols = self.meta["tables"][name]["columns"]

        def col(k):
            if k not in cols or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", k):
                raise ValueError("Unknown field")
            return '"' + k + '"'

        projection = "*"
        if name == "embedding":
            if q.gene and q.gene not in GENES:
                raise ValueError("Unsupported marker")
            projection = ",".join(col(k) for k in cols if k not in GENES)
            if q.gene:
                projection += "," + col(q.gene) + " AS expression"
        if name == "expression" and not (
            q.filters.get("symbol") or q.filters.get("id")
        ):
            raise ValueError("Select one atlas gene")
        params = []
        where = []
        for k, v in q.filters.items():
            if len(v) > 200:
                raise ValueError("Filter too long")
            where.append(f"CAST({col(k)} AS VARCHAR) = ?")
            params.append(v)
        if q.search:
            terms = [
                col(k)
                for k in cols
                if k
                in [
                    "symbol",
                    "gene_id",
                    "sample_id",
                    "name",
                    "title",
                    "description",
                    "pathway",
                ]
            ]
            if not terms:
                raise ValueError("Search unavailable")
            where.append(
                "contains(lower(concat_ws(' ', " + ",".join(terms) + ")),lower(?))"
            )
            params.append(q.search)
        order = q.sort or ("rank_n" if name == "embedding" else cols[0])
        suffix = (
            ' FROM "' + name + '"' + (" WHERE " + " AND ".join(where) if where else "")
        )
        with self.db.cursor() as c:
            total = c.execute("SELECT count(*)" + suffix, params).fetchone()[0]
            sql = (
                f"SELECT {projection}"
                + suffix
                + " ORDER BY "
                + col(order)
                + (" DESC" if q.desc else " ASC")
            )
            sql += (
                "," + ",".join(col(k) for k in cols if k != order and k not in GENES)
                if len(cols) > 1 and name != "expression"
                else ""
            )
            res = c.execute(sql + " LIMIT ? OFFSET ?", params + [q.limit, q.offset])
            keys = [k[0] for k in res.description]
            data = [dict(zip(keys, row, strict=True)) for row in res.fetchall()]
        return Page(records=data, total=total, offset=q.offset)
