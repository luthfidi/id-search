"""The search service. GET /search answers one question, GET / shows the three methods side by side."""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse
from psycopg_pool import ConnectionPool

from idsearch.data import TUNED, passage_text
from idsearch.database import meaning_search, prepare
from idsearch.fusion import combine
from idsearch.keyword import BM25

PAGE = Path(__file__).parent / "page.html"


class Searcher:
    """Keeps the passages and the keyword scores in memory. The vectors stay in Postgres.

    Postgres can search words too, but its own ranking found far fewer right answers than BM25 (README).
    """

    def __init__(self, pool, encode):
        self.pool, self.encode = pool, encode
        with pool.connection() as connection:
            rows = connection.execute("SELECT id, title, text FROM passages ORDER BY id").fetchall()
        self.ids = [row[0] for row in rows]
        self.passages = {id: {"id": id, "title": title, "text": text} for id, title, text in rows}
        self.bm25 = BM25([passage_text(self.passages[id]) for id in self.ids])
        self.check_vectors()

    def check_vectors(self):
        """The vectors must come from the model that is loaded now. Otherwise results are silently wrong."""
        first = self.passages[self.ids[0]]
        with self.pool.connection() as connection:
            stored = connection.execute(
                "SELECT meaning FROM passages WHERE id = %s", (first["id"],)
            ).fetchone()
        if self.encode(passage_text(first)) @ stored[0].to_numpy() < 0.99:
            raise RuntimeError("The stored vectors come from another model. Run python -m idsearch.database")

    def keyword(self, question, top=100):
        return [(self.ids[row], score) for row, score in self.bm25.search(question, top)]

    def meaning(self, question, top=100):
        vector = self.encode(question)
        with self.pool.connection() as connection:
            return meaning_search(connection, vector, top)

    def combined(self, question, top=100):
        return combine(self.keyword(question), self.meaning(question), top=top)


def load_encoder():
    from idsearch.encode import embed_all, load_model  # slow to import, and the tests replace this function

    tokenizer, model = load_model(tuned=TUNED.exists())
    return lambda text: embed_all(tokenizer, model, [text])[0]


@asynccontextmanager
async def lifespan(app):
    # A pool, because requests run at the same time. It also replaces connections that were lost.
    options = {"kwargs": {"autocommit": True}, "configure": prepare, "check": ConnectionPool.check_connection}
    with ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=4, **options) as pool:
        app.state.searcher = Searcher(pool, load_encoder())
        yield


app = FastAPI(title="id-search", lifespan=lifespan)


@app.get("/search")
def search(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=300)],
    method: Literal["keyword", "meaning", "combined"] = "combined",
    top: Annotated[int, Query(ge=1, le=20)] = 5,
):
    searcher = request.app.state.searcher
    start = time.perf_counter()
    found = getattr(searcher, method)(q, top)
    return {
        "method": method,
        "milliseconds": round((time.perf_counter() - start) * 1000, 1),
        "results": [searcher.passages[id] | {"score": round(score, 4)} for id, score in found],
    }


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE)
