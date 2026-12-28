"""Keyword search with BM25, written out so every number can be explained.

A passage scores higher when it contains the question's words (tf), when those words are rare in the
collection (idf), and when the passage is short.
"""

import re
import unicodedata
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
import Stemmer
from scipy.sparse import csc_matrix

K1, B = 0.9, 0.4  # the values Pyserini uses for its published MIRACL results
STEMMER = Stemmer.Stemmer("indonesian")  # dimakan, makanan -> makan
LINES = (Path(__file__).parent / "stopwords.txt").read_text(encoding="utf-8").splitlines()
STOPWORDS = {line for line in LINES if line and not line.startswith("#")}


def fold(text):
    """Small letters without accents, because people leave them out: Ngô Đình Diệm -> ngo dinh diem."""
    letters = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))  # đ is a letter of its own
    return "".join(c for c in letters if not unicodedata.combining(c))


def split_words(text):
    """The words that say something about the topic, reduced to their base form."""
    return STEMMER.stemWords([w for w in re.findall(r"\w+", fold(text)) if w not in STOPWORDS])


class BM25:
    def __init__(self, texts, only=None):
        """only: keep just these words, to save memory when the questions are known in advance."""
        self.vocabulary, rows, columns, counts, lengths = {}, array("i"), array("i"), array("i"), array("i")
        for row, text in enumerate(texts):
            words = Counter(split_words(text))
            lengths.append(sum(words.values()))
            for word, count in words.items():
                if only is not None and word not in only:
                    continue
                rows.append(row)
                columns.append(self.vocabulary.setdefault(word, len(self.vocabulary)))
                counts.append(count)
        lengths = np.array(lengths, dtype=np.float32)
        rows, columns = np.array(rows, dtype=np.int32), np.array(columns, dtype=np.int32)
        tf = np.array(counts, dtype=np.float32)
        found_in = np.bincount(columns, minlength=len(self.vocabulary))
        idf = np.log(1 + (len(lengths) - found_in + 0.5) / (found_in + 0.5)).astype(np.float32)
        length_penalty = K1 * (1 - B + B * lengths[rows] / lengths.mean())
        weights = idf[columns] * tf / (tf + length_penalty)
        self.weights = csc_matrix((weights, (rows, columns)), shape=(len(lengths), len(self.vocabulary)))

    def search(self, question, top=100):
        """[(row, score)], best first. Only passages that share at least one word with the question."""
        columns = [self.vocabulary[w] for w in split_words(question) if w in self.vocabulary]
        scores = np.zeros(self.weights.shape[0], dtype=np.float32)
        for column in columns:
            start, end = self.weights.indptr[column : column + 2]
            scores[self.weights.indices[start:end]] += self.weights.data[start:end]
        return best(scores, top, minimum=0)


def best(scores, top, minimum=None):
    """The highest scoring rows, best first."""
    top = min(top, len(scores))
    rows = np.argpartition(-scores, top - 1)[:top]
    rows = rows[np.argsort(-scores[rows], kind="stable")]
    return [(int(r), float(scores[r])) for r in rows if minimum is None or scores[r] > minimum]
