"""Is this BM25 as good as the published one? Search all 1.4 million passages and compare.

The MIRACL paper reports nDCG@10 = 0.449 for BM25 on the Indonesian dev questions.
"""

import numpy as np

from idsearch.data import passage_text, read_corpus, read_judgments, read_questions
from idsearch.keyword import BM25, split_words
from idsearch.metrics import hit, ndcg


def main():
    questions = read_questions("dev")
    ids = []

    def texts():
        for doc in read_corpus():
            ids.append(doc["docid"])
            yield passage_text(doc)

    bm25 = BM25(texts(), only={word for text in questions.values() for word in split_words(text)})
    print(f"{len(ids)} passages", flush=True)
    scores = []
    for question, labels in read_judgments("dev").items():
        ranked = [ids[row] for row, _ in bm25.search(questions[question], top=10)]
        relevant = {p for p, label in labels.items() if label}
        scores.append((ndcg(ranked, relevant), hit(ranked, relevant)))
    print("nDCG@10, hit@5:", np.mean(scores, axis=0).round(3))


if __name__ == "__main__":
    main()
