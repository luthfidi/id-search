"""Both READMEs must show the numbers that were measured."""

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCORES = json.loads((ROOT / "results/scores.json").read_text())
CHAT = json.loads((ROOT / "results/chat.json").read_text(encoding="utf-8"))["hit5"]
PAGE = json.loads((ROOT / "docs/data.json").read_text(encoding="utf-8"))
MISSES = (ROOT / "results/misses.tsv").read_text(encoding="utf-8").splitlines()[1:]
NOTES = [line.split("\t")[2] for line in MISSES]


METHODS = ("postgres", "keyword", "meaning, general", "meaning, trained", "meaning, e5", "combined, e5")


def share(part, method):
    """Counted in questions again, because the file is rounded and rounding twice can be off by one."""
    questions = SCORES[part]["questions"]
    return f"{round(SCORES[part]['methods'][method]['hit5'] * questions) / questions:.1%}"


def measured():
    scores, gains = SCORES["all"]["methods"], SCORES["all"]["differences"]
    yield from (f"| {share('all', method)} | {scores[method]['ndcg10']:.3f} |" for method in METHODS)
    for method in ("combined, e5", "meaning, e5"):
        yield from (f"{100 * x:.1f}" for x in gains[f"{method} - keyword"]["hit5"])
    yield from (share("no_overlap", method) for method in ("combined, e5", "keyword"))
    yield share("all", "combined, as served")
    yield from (f"{scores[method]['judged10']:.0%}" for method in ("meaning, e5", "keyword"))
    yield from (f"| {by['formal']:.0%} | {by['chat']:.0%} |" for by in CHAT.values())
    yield from (f" {len(PAGE['groups'][name])}" for name in ("keyword", "meaning"))
    yield from (f"| {count} |" for count in Counter(NOTES).values())
    yield f" {len(NOTES)} "


@pytest.mark.parametrize("name, point", [("README.md", "."), ("README.id.md", ",")])
def test_readme_shows_what_was_measured(name, point):
    text = (ROOT / name).read_text(encoding="utf-8").replace("*", "").replace("\n", " ")
    missing = [number for number in measured() if number.replace(".", point) not in text]
    assert not missing
