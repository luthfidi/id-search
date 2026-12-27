"""How good is one result list, and is the difference between two methods more than luck?"""

import math

import numpy as np


def ndcg(ranked, relevant, k=10):
    """1.0 when every relevant passage is at the top. A hit counts less the lower it is ranked."""
    gained = sum(1 / math.log2(i + 2) for i, passage in enumerate(ranked[:k]) if passage in relevant)
    best_possible = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return gained / best_possible


def hit(ranked, relevant, k=5):
    """1 when at least one relevant passage is in the first k."""
    return float(any(passage in relevant for passage in ranked[:k]))


def difference(a, b, rounds=10_000, seed=0):
    """Mean of a minus b, with a 95% interval.

    a and b hold one score per question, in the same order. Each round draws the questions again with
    replacement and recomputes the difference. An interval that contains 0 means it could be luck.
    """
    gap = np.asarray(a) - np.asarray(b)
    picks = np.random.default_rng(seed).integers(0, len(gap), size=(rounds, len(gap)))
    low, high = np.percentile(gap[picks].mean(axis=1), [2.5, 97.5])
    return float(gap.mean()), float(low), float(high)
