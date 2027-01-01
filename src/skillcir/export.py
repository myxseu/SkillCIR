from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .io import write_json

CIRR_VERSION = "rc2"


def circo_submission(rankings: Mapping[int, Sequence[str]], references: Mapping[int, str],
                     output: str | Path) -> dict[str, list[int]]:
    payload = {str(q): [int(c) for c in rankings[q][:50]] for q in sorted(rankings)}
    if sorted(int(q) for q in payload) != list(range(800)):
        raise ValueError("a CIRCO test submission needs query ids 0..799")
    for q, ids in payload.items():
        if len(ids) != 50 or len(set(ids)) != 50:
            raise ValueError(f"query {q}: expected 50 unique candidates")
        if int(references[int(q)]) in ids:
            raise ValueError(f"query {q}: the reference image is in the submission")
    write_json(output, payload)
    return payload


def cirr_submissions(rankings: Mapping[int, Sequence[str]], subset_rankings: Mapping[int, Sequence[str]],
                     pairids: Mapping[int, int], output_stem: str | Path) -> tuple[Path, Path]:
    recall: dict[str, Any] = {"version": CIRR_VERSION, "metric": "recall"}
    subset: dict[str, Any] = {"version": CIRR_VERSION, "metric": "recall_subset"}
    for q in sorted(rankings):
        key = str(pairids[q])
        recall[key] = list(rankings[q][:50])
        subset[key] = list(subset_rankings[q][:3])
        if len(recall[key]) != 50 or len(set(recall[key])) != 50:
            raise ValueError(f"pairid {key}: expected 50 unique candidates")
        if len(subset[key]) != 3 or len(set(subset[key])) != 3:
            raise ValueError(f"pairid {key}: expected 3 unique subset candidates")
    if len(rankings) != 4148:
        raise ValueError(f"CIRR test1 has 4148 queries, found {len(rankings)}")
    stem = Path(output_stem)
    recall_path = stem.with_name(stem.name + "_recall.json")
    subset_path = stem.with_name(stem.name + "_recall_subset.json")
    write_json(recall_path, recall)
    write_json(subset_path, subset)
    return recall_path, subset_path
