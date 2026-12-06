from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping, Sequence

from .constants import RRF_OFFSET, RRF_WEIGHT_GRID
from .metrics import circo_metrics, cirr_learning_metrics, recall_metrics


def fuse(clip_order: Sequence[str], verifier_order: Sequence[str], weight: float,
         k: float = RRF_OFFSET) -> list[str]:
    if len(set(clip_order)) != len(clip_order) or len(set(verifier_order)) != len(verifier_order):
        raise ValueError("duplicate candidate in a branch")
    if set(clip_order) != set(verifier_order):
        raise ValueError("the CLIP and verifier branches rank different candidates")
    clip_rank = {c: i + 1 for i, c in enumerate(clip_order)}
    verifier_rank = {c: i + 1 for i, c in enumerate(verifier_order)}
    score = {c: 1.0 / (k + clip_rank[c]) + weight / (k + verifier_rank[c]) for c in clip_order}
    return sorted(clip_order, key=lambda c: (-score[c], c))


def weight_grid(start: str | float = RRF_WEIGHT_GRID[0], stop: str | float = RRF_WEIGHT_GRID[1],
                step: str | float = RRF_WEIGHT_GRID[2]) -> list[float]:
    value, end, delta = Decimal(str(start)), Decimal(str(stop)), Decimal(str(step))
    if value < 0 or end < value or delta <= 0:
        raise ValueError("invalid weight grid")
    grid = []
    while value <= end:
        grid.append(float(value))
        value += delta
    return grid


def evaluate(benchmark: str, targets: Mapping[int, Sequence[str]], rankings: Mapping[int, Sequence[str]]) -> dict:
    if benchmark == "circo":
        return circo_metrics(targets, rankings)
    if benchmark == "cirr":
        return cirr_learning_metrics(targets, rankings)
    if benchmark == "fashioniq":
        return recall_metrics(targets, rankings)
    raise ValueError(f"unknown benchmark {benchmark!r}")


def selection_key(benchmark: str, row: dict[str, Any]) -> tuple:
    if benchmark == "circo":
        return (-row["map@5"], -row["map@10"], -row["map@25"], -row["map@50"], row["w"])
    if benchmark == "cirr":
        return (-row["r@1"], -row["map@5"], -row["r@5"], -row["r@10"], row["w"])
    if benchmark == "fashioniq":
        return (-row["r@10"], -row["r@50"], -row["mrr"], row["w"])
    raise ValueError(f"unknown benchmark {benchmark!r}")


def select_weight(benchmark: str, targets: Mapping[int, Sequence[str]],
                  clip_orders: Mapping[int, Sequence[str]], verifier_orders: Mapping[int, Sequence[str]],
                  grid: Sequence[float] | None = None, k: float = RRF_OFFSET) -> tuple[dict, list[dict]]:
    scan = []
    for weight in grid if grid is not None else weight_grid():
        rankings = {q: fuse(clip_orders[q], verifier_orders[q], weight, k) for q in targets}
        scan.append({"k": k, "w": weight, **evaluate(benchmark, targets, rankings)})
    return min(scan, key=lambda row: selection_key(benchmark, row)), scan
