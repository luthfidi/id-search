"""Write docs/data.json: the questions where keyword search and search by meaning do not both succeed."""

import html
import json
from pathlib import Path

from idsearch.data import DATA, SERVED, load_passages, read_judgments, read_questions
from idsearch.evaluate import RESULTS
from idsearch.metrics import hit

DOCS = Path(__file__).parent.parent / "docs"
METHODS = ("keyword", f"meaning, {SERVED}", f"combined, {SERVED}")


def group(keyword_hit, meaning_hit):
    if keyword_hit and meaning_hit:
        return None
    return "keyword" if keyword_hit else "meaning" if meaning_hit else "neither"


def my_notes():
    """{question id: what I found when I read the five results of both together}"""
    lines = (RESULTS / "misses.tsv").read_text(encoding="utf-8").splitlines()[1:]
    return {id: note for id, _, note in (line.split("\t") for line in lines)}


def main():
    rankings = json.loads((DATA / "rankings.json").read_text())
    questions, judged, notes = read_questions("dev"), read_judgments("dev"), my_notes()
    groups, used, found_by = {"keyword": [], "meaning": [], "neither": []}, {}, [0, 0, 0]
    for q in rankings["keyword"]:
        lists = [rankings[method][q][:5] for method in METHODS]
        relevant = {p for p, label in judged[q].items() if label}
        hits = [hit(found, relevant) for found in lists]
        found_by = [total + int(one) for total, one in zip(found_by, hits, strict=True)]
        name = group(*hits[:2])
        if name is None:
            continue
        # A passage is written once and named by its number. null means that nobody judged it.
        rows = [[[used.setdefault(p, len(used)), judged[q].get(p)] for p in found] for found in lists]
        groups[name].append({"id": q, "text": questions[q], "lists": rows, "note": notes.get(q)})
    # A few passages still hold codes such as &amp;
    text = {
        p["docid"]: [html.unescape(p["title"]), html.unescape(p["text"])]
        for p in load_passages()
        if p["docid"] in used
    }
    data = {
        "questions": len(rankings["keyword"]),
        "found": found_by,
        "groups": groups,
        "passages": [text[p] for p in used],
    }
    page = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (DOCS / "data.json").write_text(page, encoding="utf-8")
    print({name: len(found) for name, found in groups.items()}, len(used), "passages")


if __name__ == "__main__":
    main()
