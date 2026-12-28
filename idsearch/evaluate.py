"""Score every search method on the dev questions, which were never used to train or choose anything.

With DATABASE_URL set, Postgres is measured too: its own word search, and its index for vectors.
"""

import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import psycopg

from idsearch import database
from idsearch.data import (
    DATA,
    SERVED,
    load_passages,
    no_overlap,
    passage_text,
    read_judgments,
    read_questions,
)
from idsearch.encode import MODELS, Encoder
from idsearch.fusion import combine
from idsearch.keyword import BM25, best
from idsearch.metrics import difference, hit, ndcg

RESULTS = Path(__file__).parent.parent / "results"


def timed(questions, search):
    """({question id: what search returned}, median milliseconds per question)"""
    found, milliseconds = {}, []
    for id, question in questions.items():
        start = time.perf_counter()
        found[id] = search(question)
        milliseconds.append((time.perf_counter() - start) * 1000)
    return found, round(float(np.median(milliseconds)), 1)


def exact_search(passage_vectors, vector):
    """The question against every passage. The vectors have length 1, so this is the cosine."""
    return best(passage_vectors @ vector, 100)


def rank_everything(questions, passages, connection=None):
    """{method: {question id: [(passage id, score)]}}, {step: milliseconds} and what the index finds.

    Meaning is scored against every vector. The service asks the index instead, which is faster and
    skips some passages, so with a database that is scored as well.
    """
    ids = [p["docid"] for p in passages]
    rankings, ms = {}, {}

    def with_ids(found):
        return {q: [(ids[row], score) for row, score in rows] for q, rows in found.items()}

    if connection:
        rankings["postgres"], ms["postgres"] = timed(questions, partial(database.word_search, connection))
    found, ms["keyword"] = timed(questions, BM25([passage_text(p) for p in passages]).search)
    rankings["keyword"] = with_ids(found)
    question_vectors = {}
    for model in MODELS:
        encoder = Encoder(model)
        # One question at a time, as the service does.
        vectors, ms[f"encode, {model}"] = timed(questions, lambda text, e=encoder: e.questions([text])[0])
        passage_vectors = np.load(DATA / f"{model}.npy").astype(np.float32)
        found, ms["compare all vectors"] = timed(vectors, partial(exact_search, passage_vectors))
        meaning = rankings[f"meaning, {model}"] = with_ids(found)
        rankings[f"combined, {model}"] = {q: combine(rankings["keyword"][q], meaning[q]) for q in questions}
        question_vectors[model] = vectors
    index = None
    if connection:  # the database holds the vectors of the served model
        search = partial(database.meaning_search, connection)
        found, ms["vector index"] = timed(question_vectors[SERVED], search)
        rankings["meaning, as served"] = found
        rankings["combined, as served"] = {q: combine(rankings["keyword"][q], found[q]) for q in questions}
        exact = rankings[f"meaning, {SERVED}"]
        same = [len({p for p, _ in found[q]} & {p for p, _ in exact[q]}) / 100 for q in questions]
        index = round(float(np.mean(same)), 3)
    return rankings, ms, index


def score_method(found, judged, questions):
    """{measure: [one value per question]}, always in the same order of questions."""
    scores = {"ndcg10": [], "hit5": [], "judged10": []}
    for q in questions:
        ranked = [passage for passage, _ in found[q]]
        relevant = {p for p, label in judged[q].items() if label}
        scores["ndcg10"].append(ndcg(ranked, relevant))
        scores["hit5"].append(hit(ranked, relevant))
        # Passages nobody judged count as wrong, so a method that returns many of them is scored too low.
        scores["judged10"].append(sum(p in judged[q] for p in ranked[:10]) / 10)
    return scores


def compare(scores, better, than):
    """{measure: [mean difference, low end, high end of the 95% interval]}"""
    return {
        name: [round(x, 4) for x in difference(scores[better][name], scores[than][name])]
        for name in ("ndcg10", "hit5")
    }


def summarise(rankings, judged, questions):
    scores = {method: score_method(found, judged, questions) for method, found in rankings.items()}
    methods = {
        method: {name: round(float(np.mean(values)), 4) for name, values in by.items()}
        for method, by in scores.items()
    }
    pairs = [(method, "keyword") for method in scores if method != "keyword"]
    pairs += [(f"{kind}, trained", f"{kind}, general") for kind in ("meaning", "combined")]
    pairs += [(f"combined, {model}", f"meaning, {model}") for model in MODELS]
    pairs += [(f"{kind}, as served", f"{kind}, {SERVED}") for kind in ("meaning", "combined")]
    pairs = [pair for pair in pairs if pair[0] in scores]  # nothing is served without a database
    differences = {f"{better} - {than}": compare(scores, better, than) for better, than in pairs}
    return {"questions": len(questions), "methods": methods, "differences": differences}


def main():
    judged = read_judgments("dev")
    questions = {q: text for q, text in read_questions("dev").items() if any(judged[q].values())}
    connection = None
    if url := os.environ.get("DATABASE_URL"):
        connection = psycopg.connect(url, autocommit=True)
        database.prepare(connection)
    rankings, ms, index = rank_everything(questions, load_passages(), connection)
    apart = no_overlap(questions, judged, read_questions("train"), read_judgments("train"))
    summary = {
        "all": summarise(rankings, judged, list(questions)),
        "no_overlap": summarise(rankings, judged, apart),
    }
    summary["milliseconds"] = ms
    summary["index_finds_share_of_exact_top100"] = index

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    top = {m: {q: [p for p, _ in found[q][:10]] for q in questions} for m, found in rankings.items()}
    (DATA / "rankings.json").write_text(json.dumps(top))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
