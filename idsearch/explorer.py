"""Write docs/data.json: the questions where keyword search and search by meaning do not both succeed."""

import json
from pathlib import Path

from idsearch.data import DATA, SERVED, load_passages, read_judgments, read_questions
from idsearch.metrics import hit

DOCS = Path(__file__).parent.parent / "docs"
METHODS = ("keyword", f"meaning, {SERVED}", f"combined, {SERVED}")


def group(keyword_hit, meaning_hit):
    if keyword_hit and meaning_hit:
        return None
    return "keyword" if keyword_hit else "meaning" if meaning_hit else "neither"


def main():
    rankings = json.loads((DATA / "rankings.json").read_text())
    questions, judged = read_questions("dev"), read_judgments("dev")
    groups, used = {"keyword": [], "meaning": [], "neither": []}, {}
    for q in rankings["keyword"]:
        lists = [rankings[method][q][:5] for method in METHODS]
        relevant = {p for p, label in judged[q].items() if label}
        name = group(hit(lists[0], relevant), hit(lists[1], relevant))
        if name is None:
            continue
        # A passage is written once and named by its number. null means that nobody judged it.
        rows = [[[used.setdefault(p, len(used)), judged[q].get(p)] for p in found] for found in lists]
        groups[name].append({"id": q, "text": questions[q], "lists": rows})
    text = {p["docid"]: [p["title"], p["text"]] for p in load_passages() if p["docid"] in used}
    data = {"questions": len(rankings["keyword"]), "groups": groups, "passages": [text[p] for p in used]}
    (DOCS / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print({name: len(found) for name, found in groups.items()}, len(used), "passages")


if __name__ == "__main__":
    main()
