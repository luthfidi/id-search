"""Read MIRACL Indonesian, remove what leaks from train into dev, and pick the passages to search."""

import gzip
import json
import random
import re
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"
QUESTIONS, CORPUS = DATA / "miracl-v1.0-id", DATA / "miracl-corpus-v1.0-id"  # as in download.py
PASSAGES = DATA / "passages.jsonl"
SERVED = "e5"  # the model the service uses, see the results in the README
SAMPLE_SIZE = 50_000
VALIDATION_QUESTIONS = 400


def read_questions(split):
    """{question id: text}. The dev and train files are tab separated."""
    lines = (QUESTIONS / f"topics/topics.miracl-v1.0-id-{split}.tsv").read_text(encoding="utf-8").splitlines()
    return dict(line.split("\t", 1) for line in lines if line)


def read_judgments(split):
    """{question id: {passage id: 1 if a person marked it relevant, else 0}}"""
    judged = {}
    for line in (QUESTIONS / f"qrels/qrels.miracl-v1.0-id-{split}.tsv").read_text().splitlines():
        question, _, passage, label = line.split("\t")
        judged.setdefault(question, {})[passage] = int(label)
    return judged


def normalise(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def remove_leaks(questions, judged, held_questions, held_judged):
    """Drop training questions that are repeated in the held-out set, and passages that are answers there."""
    held_texts = {normalise(held_questions[q]) for q in held_judged}
    held_answers = {p for labels in held_judged.values() for p, label in labels.items() if label}
    clean, dropped = {}, {"same_question": 0, "no_answer_left": 0, "labels": 0}
    for question, labels in judged.items():
        if normalise(questions[question]) in held_texts:
            dropped["same_question"] += 1
            continue
        kept = {p: label for p, label in labels.items() if p not in held_answers}
        dropped["labels"] += len(labels) - len(kept)
        if any(kept.values()):
            clean[question] = kept
        else:
            dropped["no_answer_left"] += 1
    return clean, dropped


def no_overlap(questions, judged, train_questions, train_judged):
    """The questions that repeat no training question and share no right passage with one.

    The makers of e5 trained it on MIRACL's training set, so on the other questions it may know the answer.
    """
    texts = {normalise(train_questions[q]) for q in train_judged}
    answers = {p for labels in train_judged.values() for p, label in labels.items() if label}
    return [
        q
        for q, text in questions.items()
        if normalise(text) not in texts and not any(label and p in answers for p, label in judged[q].items())
    ]


def split_validation(judged, size=VALIDATION_QUESTIONS, seed=0):
    """Hold back some train questions to choose settings with, so dev is only used for the final score."""
    questions = sorted(judged)
    random.Random(seed).shuffle(questions)
    held = set(questions[:size])
    return {q: judged[q] for q in questions[size:]}, {q: judged[q] for q in held}


def read_corpus():
    for path in sorted(CORPUS.glob("docs-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            yield from map(json.loads, lines)


def sample_passages(must_have, size=SAMPLE_SIZE, seed=0):
    """Every judged passage plus random others. Two passes, so the corpus never sits in memory."""
    others = [d["docid"] for d in read_corpus() if d["docid"] not in must_have]
    chosen = set(must_have) | set(random.Random(seed).sample(others, size - len(must_have)))
    with PASSAGES.open("w", encoding="utf-8") as out:
        for doc in read_corpus():
            if doc["docid"] in chosen:
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")


def load_passages():
    with PASSAGES.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def passage_text(doc):
    return f"{doc['title']}. {doc['text']}"


if __name__ == "__main__":
    train, dev = read_judgments("train"), read_judgments("dev")
    clean, dropped = remove_leaks(read_questions("train"), train, read_questions("dev"), dev)
    judged = {p for split in (train, dev) for labels in split.values() for p in labels}
    sample_passages(judged)
    print(
        json.dumps(
            {
                "train_questions": len(train),
                "after_cleaning": len(clean),
                "dropped": dropped,
                "dev_questions": len(dev),
                "judged_passages": len(judged),
                "passages": SAMPLE_SIZE,
            }
        )
    )
