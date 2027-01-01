from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from .compose import Progress
from .constants import VERIFIER_TEMPLATE
from .data import Benchmark
from .io import append_jsonl, content_key, reusable_rows
from .mllm import MLLMClient
from .skillbank import verifier_bank_text


def verifier_prompt(instruction: str, bank_text: str) -> str:
    return VERIFIER_TEMPLATE.replace("{relative_caption}", instruction).replace("{skill_bank}", bank_text)


def score_key(client: MLLMClient, row: dict[str, Any], prompt: str, *, image_mode: str, maxside: int,
              include_subset: bool = False) -> str:
    return content_key(model=getattr(client, "model", None), prompt=prompt, reference=str(row["reference"]),
                       candidates=sorted(str(c["cid"]) for c in row["pool"]),
                       subset=sorted(str(m) for m in row.get("subset") or []) if include_subset else [],
                       image_mode=image_mode, maxside=maxside)


class VerifierPools:
    def __init__(self, client: MLLMClient, workers: int) -> None:
        self.client = client
        self.normal = ThreadPoolExecutor(max_workers=max(1, workers))
        long_endpoints = getattr(client, "long_endpoints", None) or []
        self.long = (ThreadPoolExecutor(max_workers=client.long_inflight * len(long_endpoints))
                     if long_endpoints else None)

    def submit(self, prompt: str, images: list[str | Path], *, key: str, image_mode: str, maxside: int):
        long = self.long is not None and self.client.needs_long_context(images, image_mode, maxside)
        return (self.long if long else self.normal).submit(
            self.client.yes_probability, prompt, images, key=key, image_mode=image_mode, maxside=maxside)

    def shutdown(self) -> None:
        for pool in (self.normal, self.long):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)


def rank_by_probability(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def score_pools(client: MLLMClient, bench: Benchmark, pools: Sequence[dict[str, Any]],
                bank: dict[str, Any] | None, output: str | Path, *, image_mode: str = "file",
                maxside: int = 0, query_workers: int = 8, candidate_workers: int = 8,
                include_subset: bool = False, leave_one_out: bool = False) -> dict[int, dict[str, Any]]:
    output = Path(output)
    bank_text = verifier_bank_text(bank, "__none__", strip=True)
    prompts = {int(row["qid"]): verifier_prompt(
        row["instruction"], verifier_bank_text(bank, str(row["qid"]), strip=False) if leave_one_out else bank_text)
        for row in pools}
    keys = {int(row["qid"]): score_key(client, row, prompts[int(row["qid"])], image_mode=image_mode,
                                       maxside=maxside, include_subset=include_subset) for row in pools}
    done = {int(row["qid"]): row for row in reusable_rows(output, keys) if row.get("complete", True)}
    todo = [row for row in pools if int(row["qid"]) not in done]
    progress = Progress(f"verify {bench.name}/{bench.split}", len(pools), len(pools) - len(todo))
    lock = threading.Lock()
    candidate_pool = VerifierPools(client, candidate_workers)

    def one(row: dict[str, Any]) -> dict[str, Any]:
        prompt = prompts[int(row["qid"])]
        reference = bench.image_path(row["reference"])
        cids = [str(c["cid"]) for c in row["pool"]]
        extra = [m for m in row.get("subset", []) if m not in set(cids)] if include_subset else []
        futures = {cid: candidate_pool.submit(
            prompt, [reference, bench.image_path(cid)],
            key=f"{bench.name}:{bench.split}:{row['qid']}:{cid}", image_mode=image_mode, maxside=maxside)
            for cid in cids + extra}
        probability = {cid: float(f.result()) for cid, f in futures.items()}
        result = {"qid": int(row["qid"]), "key": keys[int(row["qid"])],
                  "scores": [[cid, probability[cid]] for cid in cids]}
        if include_subset and row.get("subset"):
            result["subset_scores"] = [[m, probability[m]] for m in row["subset"]]
        return result

    try:
        with ThreadPoolExecutor(max_workers=max(1, query_workers)) as pool:
            futures = [pool.submit(one, row) for row in todo]
            for future in as_completed(futures):
                result = future.result()
                with lock:
                    append_jsonl(output, result)
                    done[result["qid"]] = result
                progress.step()
    finally:
        candidate_pool.shutdown()
        progress.close()
    missing = [int(row["qid"]) for row in pools if int(row["qid"]) not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} queries have no verifier scores, e.g. {missing[:5]}")
    values = [p for row in pools for _, p in done[int(row["qid"])]["scores"]]
    extreme = sum(1 for p in values if p in (0.02, 0.98))
    print(f"[check] {'OK' if values else 'BAD'} verifier rows={len(pools)} pairs={len(values)} "
          f"only_yes_or_no={extreme} mean_p={sum(values) / max(1, len(values)):.4f}", flush=True)
    return {int(row["qid"]): done[int(row["qid"])] for row in pools}


def verifier_order(score_row: dict[str, Any], subset: bool = False) -> list[str]:
    pairs = score_row["subset_scores" if subset else "scores"]
    scores = {str(cid): float(p) for cid, p in pairs}
    if len(scores) != len(pairs):
        raise ValueError(f"duplicate candidate in verifier scores of query {score_row['qid']}")
    return rank_by_probability(scores)
