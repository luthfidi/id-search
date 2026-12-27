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
from idsearch.data import DATA, TUNED, load_passages, passage_text, read_judgments, read_questions
from idsearch.encode import embed_all, load_model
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


def encode_questions(questions, tuned):
    """({question id: vector}, milliseconds), one question at a time, as the service does."""
    tokenizer, model = load_model(tuned)
    return timed(questions, lambda text: embed_all(tokenizer, model, [text])[0])


def exact_search(passage_vectors, vector):
    """The question against every passage. The vectors have length 1, so this is the cosine."""
    return best(passage_vectors @ vector, 100)


def rank_everything(questions, passages, connection=None):
    """{method: {question id: [(passage id, score)]}} and {step: milliseconds}"""
    ids = [p["docid"] for p in passages]
    rankings, ms = {}, {}

    def with_ids(found):
        return {q: [(ids[row], score) for row, score in rows] for q, rows in found.items()}

    if connection:
        rankings["postgres"], ms["postgres"] = timed(questions, partial(database.word_search, connection))
    found, ms["keyword"] = timed(questions, BM25([passage_text(p) for p in passages]).search)
    rankings["keyword"] = with_ids(found)
    for suffix, file, tuned in (("", "base.npy", False), (", trained", "tuned.npy", True)):
        if tuned and not TUNED.exists():
            continue
        vectors, ms["encode the question"] = encode_questions(questions, tuned)
        found, ms["compare all vectors"] = timed(
            vectors, partial(exact_search, np.load(DATA / file).astype(np.float32))
        )
        meaning = rankings["meaning" + suffix] = with_ids(found)
        rankings["combined" + suffix] = {q: combine(rankings["keyword"][q], meaning[q]) for q in questions}
    index = None
    if connection:  # the vectors of the last model above, which is also the one in the database
        found, ms["vector index"] = timed(vectors, partial(database.meaning_search, connection))
        same = [len({p for p, _ in found[q]} & {p for p, _ in meaning[q]}) / 100 for q in questions]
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


def main():
    judged = read_judgments("dev")
    questions = {q: text for q, text in read_questions("dev").items() if any(judged[q].values())}
    connection = None
    if url := os.environ.get("DATABASE_URL"):
        connection = psycopg.connect(url, autocommit=True)
        database.prepare(connection)
    rankings, ms, index = rank_everything(questions, load_passages(), connection)
    scores = {method: score_method(found, judged, questions) for method, found in rankings.items()}

    summary = {"questions": len(questions), "methods": {}, "differences": {}}
    for method, by in scores.items():
        summary["methods"][method] = {name: round(float(np.mean(values)), 4) for name, values in by.items()}
    pairs = [(method, "keyword") for method in scores if method != "keyword"]
    pairs += [(f"{m}, trained", m) for m in ("meaning", "combined") if f"{m}, trained" in scores]
    pairs += [("combined, trained", "meaning, trained")] if TUNED.exists() else [("combined", "meaning")]
    for better, than in pairs:
        summary["differences"][f"{better} - {than}"] = compare(scores, better, than)
    summary["milliseconds"] = ms
    summary["index_finds_share_of_exact_top100"] = index

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    top = {m: {q: [p for p, _ in found[q][:10]] for q in questions} for m, found in rankings.items()}
    (DATA / "rankings.json").write_text(json.dumps(top))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
