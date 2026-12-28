"""Combine two result lists. Their scores are on different scales, so only the positions count."""


def combine(*lists, k=60, top=100):
    """Reciprocal rank fusion: a passage earns 1 / (k + position) from every list it appears in.

    k = 60 comes from the paper that introduced it (Cormack and others, 2009). It was not tuned here.
    """
    points = {}
    for results in lists:
        for position, (passage, _) in enumerate(results, start=1):
            points[passage] = points.get(passage, 0) + 1 / (k + position)
    return sorted(points.items(), key=lambda item: -item[1])[:top]
