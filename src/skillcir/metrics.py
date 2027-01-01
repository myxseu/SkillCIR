from __future__ import annotations

from typing import Iterable, Mapping, Sequence

MAP_KS = (5, 10, 25, 50)
RECALL_KS = (1, 5, 10, 50)
FIQ_RECALL_KS = (1, 5, 10, 50, 100, 200)


def average_precision(ranking: Sequence[str], targets: Iterable[str], k: int) -> float:
    truth = {str(t) for t in targets}
    denominator = min(len(truth), k)
    if denominator == 0:
        return 0.0
    hits, total = 0, 0.0
    for rank, candidate in enumerate(ranking[:k], 1):
        if candidate in truth:
            hits += 1
            total += hits / rank
    return total / denominator


def circo_metrics(targets: Mapping[int, Sequence[str]], rankings: Mapping[int, Sequence[str]]) -> dict:
    _same_queries(targets, rankings)
    n = len(targets)
    return {f"map@{k}": round(100 * sum(average_precision(rankings[q], targets[q], k) for q in targets) / n, 4)
            for k in MAP_KS}


def recall_metrics(targets: Mapping[int, Sequence[str]], rankings: Mapping[int, Sequence[str]],
                   ks: Sequence[int] = FIQ_RECALL_KS) -> dict:
    _same_queries(targets, rankings)
    hits = {k: 0 for k in ks}
    reciprocal = 0.0
    for query, truth in targets.items():
        truth = {str(t) for t in truth}
        rank = min((i + 1 for i, c in enumerate(rankings[query]) if c in truth), default=10 ** 9)
        if rank < 10 ** 9:
            reciprocal += 1.0 / rank
        for k in ks:
            hits[k] += rank <= k
    n = len(targets)
    return {**{f"r@{k}": round(100 * v / n, 4) for k, v in hits.items()}, "mrr": round(100 * reciprocal / n, 4)}


def cirr_learning_metrics(targets: Mapping[int, Sequence[str]], rankings: Mapping[int, Sequence[str]]) -> dict:
    _same_queries(targets, rankings)
    n = len(targets)
    out = {f"map@{k}": round(100 * sum(average_precision(rankings[q], targets[q], k) for q in targets) / n, 4)
           for k in MAP_KS}
    for k in RECALL_KS:
        out[f"r@{k}"] = round(100 * sum(bool({str(t) for t in targets[q]} & set(rankings[q][:k]))
                                        for q in targets) / n, 4)
    return out


def _same_queries(targets: Mapping, rankings: Mapping) -> None:
    if set(targets) != set(rankings):
        raise ValueError("targets and rankings cover different queries")
    if not targets:
        raise ValueError("no queries to evaluate")
