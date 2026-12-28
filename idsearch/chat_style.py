"""Does search hold up when people type the way they chat?

results/chat.tsv holds 50 test questions, each with the way I would type it to a friend.
"""

import json

import numpy as np

from idsearch.data import DATA, SERVED, load_passages, passage_text, read_judgments
from idsearch.encode import Encoder
from idsearch.evaluate import RESULTS, exact_search
from idsearch.fusion import combine
from idsearch.keyword import BM25
from idsearch.metrics import difference, hit


def main():
    lines = (RESULTS / "chat.tsv").read_text(encoding="utf-8").splitlines()[1:]
    ids, formal, chat = zip(*(line.split("\t") for line in lines), strict=True)
    judged, passages = read_judgments("dev"), load_passages()
    words, encoder = BM25([passage_text(p) for p in passages]), Encoder(SERVED)
    vectors = np.load(DATA / f"{SERVED}.npy").astype(np.float32)
    hits = {}
    for style, texts in (("formal", formal), ("chat", chat)):
        for id, text, vector in zip(ids, texts, encoder.questions(list(texts)), strict=True):
            right = {p for p, label in judged[id].items() if label}
            keyword, meaning = words.search(text), exact_search(vectors, vector)
            found = {"keyword": keyword, "meaning": meaning, "combined": combine(keyword, meaning)}
            for method, rows in found.items():
                top = [passages[row]["docid"] for row, _ in rows]
                hits.setdefault(method, {}).setdefault(style, []).append(hit(top, right))
    summary = {
        method: {
            "formal": float(np.mean(by["formal"])),
            "chat": float(np.mean(by["chat"])),
            "chat - formal": [round(x, 4) for x in difference(by["chat"], by["formal"])],
            "lost": [text for text, a, b in zip(chat, by["formal"], by["chat"], strict=True) if a > b],
            "found": [text for text, a, b in zip(chat, by["formal"], by["chat"], strict=True) if a < b],
        }
        for method, by in hits.items()
    }
    text = json.dumps({"questions": len(ids), "hit5": summary}, indent=2, ensure_ascii=False)
    (RESULTS / "chat.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
