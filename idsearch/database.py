"""The passages in Postgres: word search with Postgres' own ranking, meaning search with pgvector."""

import os
import re

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from idsearch.data import DATA, TUNED, load_passages
from idsearch.keyword import STOPWORDS

TABLE = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS passages;
CREATE TABLE passages (
  id text PRIMARY KEY,
  title text NOT NULL,
  text text NOT NULL,
  words tsvector GENERATED ALWAYS AS (to_tsvector('indonesian', title || '. ' || text)) STORED,
  meaning vector(384)
);
"""
INDEXES = """
CREATE INDEX ON passages USING gin (words);
CREATE INDEX ON passages USING hnsw (meaning vector_cosine_ops);
ANALYZE passages;
"""


def prepare(connection):
    """Run once per connection. ef_search is how many candidates the vector index keeps: it must be at
    least the number of results we ask for, and the default is only 40."""
    register_vector(connection)
    connection.execute("SET hnsw.ef_search = 100")


def load(connection, passages, vectors):
    """Create the table and copy everything in. The indexes come last, because that is much faster."""
    connection.execute(TABLE)
    prepare(connection)
    with connection.cursor().copy("COPY passages (id, title, text, meaning) FROM STDIN") as copy:
        for row, p in enumerate(passages):
            copy.write_row((p["docid"], p["title"], p["text"], vectors[row]))
    connection.execute(INDEXES)


def word_search(connection, question, top=100):
    """[(passage id, score)]. Any word may match, because a full question rarely appears in one passage.

    Dropping the filler words helps a lot here: ts_rank does not know which words are rare.
    """
    query = " | ".join(w for w in re.findall(r"\w+", question.lower()) if w not in STOPWORDS)
    return connection.execute(
        """SELECT id, ts_rank(words, query) AS score
           FROM passages, to_tsquery('indonesian', %s) AS query
           WHERE words @@ query ORDER BY score DESC, id LIMIT %s""",
        (query, top),
    ).fetchall()


def meaning_search(connection, vector, top=100):
    """[(passage id, score)] through the HNSW index: fast, but it may miss a passage now and then."""
    return connection.execute(
        """SELECT id, 1 - (meaning <=> %(v)s) AS score
           FROM passages ORDER BY meaning <=> %(v)s LIMIT %(top)s""",
        {"v": vector, "top": top},
    ).fetchall()


if __name__ == "__main__":
    vectors = np.load(DATA / ("tuned.npy" if TUNED.exists() else "base.npy"))
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        load(connection, load_passages(), vectors)
