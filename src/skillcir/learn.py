from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .compose import generate_descriptions
from .data import Benchmark, Query, hash_order, ordering_queries
from .io import reusable_rows
from .metrics import average_precision
from .mllm import MLLMClient
from .skillbank import empty_bank, validate_bank
from .verify import score_pools, verifier_order

REJECTION_STOP = 10
COMPOSER_RANK_DEPTH = 100
COMPOSER_EXAMPLE_MAX_RANK = 5
COMPOSER_EXAMPLE_CANDIDATES = 40
COMPOSER_EXAMPLE_PACK = 8
VERIFIER_EXAMPLE_PACK = 3

DEFAULT_MEASURES = {
    ("circo", "composer"): ("map@50", "map@50"),
    ("circo", "verifier"): ("map@5", "map@5"),
    ("cirr", "composer"): ("map@50", "map@50"),
    ("cirr", "verifier"): ("r@1", "r@1"),
    ("fashioniq", "composer"): ("map@50", "map@50"),
    ("fashioniq", "verifier"): ("r@10", "r@10"),
}


def verifier_demo(instruction: str) -> str:
    return ("Example — two-picture verification format:\n"
            "Picture1: source reference image.\n"
            f'Edit instruction: "{instruction}"\n'
            "Picture2: demonstrated correct target image.\n"
            "Answer: yes")


def query_measure(ranking: Sequence[str], targets: Sequence[str], key: str) -> float:
    kind, _, depth = key.partition("@")
    k = int(depth)
    if kind == "map":
        return average_precision(ranking, targets, k)
    if kind == "r":
        truth = {str(t) for t in targets}
        return 1.0 if any(c in truth for c in ranking[:k]) else 0.0
    raise ValueError(f"unknown measure {key!r}")


def mean_measure(rankings: Mapping[int, Sequence[str]], targets: Mapping[int, Sequence[str]], key: str,
                 queries: Sequence[int]) -> float:
    return 100.0 * sum(query_measure(rankings[q], targets[q], key) for q in queries) / len(queries)


def paired_delta(after: Mapping[int, Sequence[str]], before: Mapping[int, Sequence[str]],
                 targets: Mapping[int, Sequence[str]], key: str, queries: Sequence[int]) -> dict[str, Any]:
    diffs = [query_measure(after[q], targets[q], key) - query_measure(before[q], targets[q], key)
             for q in queries]
    return {"delta": 100.0 * sum(diffs) / len(diffs), "wins": sum(d > 1e-12 for d in diffs),
            "losses": sum(d < -1e-12 for d in diffs)}


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    text: str = ""
    examples: tuple = field(default_factory=tuple)

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind}
        if self.kind == "examples":
            out["examples"] = [dict(e) for e in self.examples]
        else:
            out["text"] = self.text
        return out


def candidates_from_file(path: str | Path, role: str) -> tuple[list[Candidate], dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        spec = json.load(handle)
    if spec.get("role") != role:
        raise ValueError(f"{path}: expected {role} candidates, found {spec.get('role')!r}")
    out: list[Candidate] = []
    if spec.get("plan"):
        out.append(Candidate("plan", "plan", spec["plan"]))
    for i, text in enumerate(spec.get("functions") or []):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}: function {i + 1} is empty")
        out.append(Candidate(f"func{i + 1}", "function", text))
    return out, spec


def make_bank(role: str, dataset: str, backbone: str, chosen: Sequence[Candidate]) -> dict[str, Any]:
    bank = empty_bank(role, dataset, backbone)
    for candidate in chosen:
        if candidate.kind == "plan":
            bank["plan"] = candidate.text
        elif candidate.kind == "function":
            bank["functions"].append(candidate.text)
        elif candidate.kind == "examples":
            bank["examples"] = [dict(e) for e in candidate.examples]
        else:
            raise ValueError(f"unknown candidate kind {candidate.kind!r}")
    return validate_bank(bank, "selection bank")


def bank_signature(bank: Mapping[str, Any]) -> str:
    content = {"role": bank["role"], "plan": bank.get("plan"), "functions": list(bank.get("functions") or []),
               "examples": list(bank.get("examples") or [])}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


class ClipRanker:
    def __init__(self, bench: Benchmark, backbone: str, checkpoint: str | Path, device: str = "cuda",
                 verify_checkpoint: bool = True) -> None:
        from .clip_index import load_clip, load_index
        from .constants import CLIP_SPECS

        self.model, _, self.tokenizer = load_clip(backbone, checkpoint, device, verify_sha=verify_checkpoint)
        self.names, self.features = load_index(bench.index_file(CLIP_SPECS[backbone]["artifact_prefix"]), device)
        self.device = device

    def rank(self, queries: Sequence[Query], descriptions: Mapping[int, str], depth: int) -> dict[int, list[str]]:
        from .clip_index import encode_texts, top_k_pools

        features = encode_texts(self.model, self.tokenizer, [descriptions[q.qid] for q in queries], self.device)
        pools = top_k_pools(features, self.features, self.names, [q.reference for q in queries], depth)
        return {q.qid: [c["cid"] for c in pool] for q, pool in zip(queries, pools)}


class ComposerEvaluator:
    role = "composer"

    def __init__(self, client: MLLMClient, bench: Benchmark, queries: Sequence[Query], ranker: ClipRanker,
                 workdir: str | Path, workers: int) -> None:
        self.client, self.bench, self.queries, self.ranker = client, bench, list(queries), ranker
        self.targets = {q.qid: [str(t) for t in q.targets] for q in self.queries}
        self.directory = Path(workdir) / "composer_evals"
        self.workers = workers
        self._rankings: dict[str, dict[int, list[str]]] = {}

    def descriptions(self, bank: Mapping[str, Any], queries: Sequence[Query] | None = None) -> dict[int, str]:
        queries = list(queries) if queries is not None else self.queries
        path = self.directory / f"{bank_signature(bank)}.jsonl"
        return generate_descriptions(self.client, self.bench, queries, dict(bank), path, workers=self.workers,
                                     leave_one_out=True)

    def rankings(self, bank: Mapping[str, Any], queries: Sequence[Query] | None = None) -> dict[int, list[str]]:
        queries = list(queries) if queries is not None else self.queries
        signature = bank_signature(bank)
        cached = self._rankings.setdefault(signature, {})
        todo = [q for q in queries if q.qid not in cached]
        if todo:
            descriptions = self.descriptions(bank, todo)
            cached.update(self.ranker.rank(todo, descriptions, COMPOSER_RANK_DEPTH))
        return {q.qid: cached[q.qid] for q in queries}


def exit_depth(*keys: str) -> int | None:
    depths = []
    for key in keys:
        kind, _, depth = key.partition("@")
        if kind not in ("r", "map") or not depth.isdigit():
            return None
        depths.append(int(depth))
    return max(depths) if depths else None


def beats(candidate: str, p_candidate: float, target: str, p_target: float) -> bool:
    return p_candidate > p_target or (p_candidate == p_target and candidate < target)


def score_pools_until_k(client: MLLMClient, bench: Benchmark, pools: Sequence[dict[str, Any]],
                        bank: dict[str, Any], output: str | Path, k: int, *, image_mode: str, maxside: int,
                        query_workers: int, candidate_workers: int, chunk: int = 16) -> dict[int, dict[str, Any]]:
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .compose import Progress
    from .io import append_jsonl
    from .skillbank import verifier_bank_text
    from .verify import VerifierPools, score_key, verifier_prompt

    output = Path(output)
    prompts = {int(row["qid"]): verifier_prompt(
        row["instruction"], verifier_bank_text(bank, str(row["qid"]), strip=False)) for row in pools}
    keys = {int(row["qid"]): score_key(client, row, prompts[int(row["qid"])], image_mode=image_mode,
                                       maxside=maxside) for row in pools}
    done = {int(row["qid"]): row for row in reusable_rows(output, keys)
            if row.get("complete", True) or int(row.get("until_k") or 0) >= k}
    todo = [row for row in pools if int(row["qid"]) not in done]
    progress = Progress(f"verify@{k} {bench.name}/{bench.split}", len(pools), len(pools) - len(todo))
    lock = threading.Lock()
    candidate_pool = VerifierPools(client, candidate_workers)

    def one(row: dict[str, Any]) -> dict[str, Any]:
        prompt = prompts[int(row["qid"])]
        reference = bench.image_path(row["reference"])
        cids = [str(c["cid"]) for c in row["pool"]]
        truth = {str(t) for t in row["targets"]}

        def ask(batch: list[str]) -> dict[str, float]:
            futures = {cid: candidate_pool.submit(
                prompt, [reference, bench.image_path(cid)],
                key=f"{bench.name}:{bench.split}:{row['qid']}:{cid}", image_mode=image_mode, maxside=maxside)
                for cid in batch}
            return {cid: float(f.result()) for cid, f in futures.items()}

        scores = ask([c for c in cids if c in truth])
        best = min(scores, key=lambda c: (-scores[c], c))
        above, start, size = 0, 0, chunk
        others = [c for c in cids if c not in truth]
        while start < len(others) and above < k:
            batch = ask(others[start:start + size])
            start, size = start + size, size * 2
            scores.update(batch)
            above += sum(beats(c, p, best, scores[best]) for c, p in batch.items())
        return {"qid": int(row["qid"]), "key": keys[int(row["qid"])],
                "scores": [[c, scores[c]] for c in cids if c in scores],
                "complete": len(scores) == len(cids), "until_k": k}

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
    asked = sum(len(done[int(r["qid"])]["scores"]) for r in pools)
    full = sum(len(r["pool"]) for r in pools)
    print(f"[check] OK verifier@{k} rows={len(pools)} asked={asked}/{full} "
          f"complete={sum(1 for r in pools if done[int(r['qid'])].get('complete', True))}", flush=True)
    return {int(row["qid"]): done[int(row["qid"])] for row in pools}


def partial_order(row: dict[str, Any], pool_ids: Sequence[str]) -> list[str]:
    scored = verifier_order(row)
    seen = set(scored)
    return scored + [c for c in pool_ids if c not in seen]


class VerifierEvaluator:
    role = "verifier"

    def __init__(self, client: MLLMClient, bench: Benchmark, pools: Sequence[dict[str, Any]],
                 workdir: str | Path, *, image_mode: str, maxside: int, query_workers: int,
                 candidate_workers: int, exit_depth: int | None = None) -> None:
        self.client, self.bench = client, bench
        self.pools = {int(r["qid"]): r for r in pools}
        self.targets = {q: [str(t) for t in r["targets"]] for q, r in self.pools.items()}
        self.in_pool = {q for q, r in self.pools.items()
                        if set(self.targets[q]) & {str(c["cid"]) for c in r["pool"]}}
        self.directory = Path(workdir) / "verifier_evals"
        self.options = dict(image_mode=image_mode, maxside=maxside, query_workers=query_workers,
                            candidate_workers=candidate_workers)
        self.exit_depth = exit_depth
        self.seed_signature: str | None = None

    def scores(self, bank: Mapping[str, Any], qids: Sequence[int]) -> dict[int, dict[str, Any]]:
        rows = [self.pools[q] for q in qids if q in self.in_pool]
        if not rows:
            return {}
        path = self.directory / f"{bank_signature(bank)}.jsonl"
        return score_pools(self.client, self.bench, rows, dict(bank), path, leave_one_out=True, **self.options)

    def rankings(self, bank: Mapping[str, Any], qids: Sequence[int] | None = None) -> dict[int, list[str]]:
        qids = list(qids) if qids is not None else list(self.pools)
        rows = [self.pools[q] for q in qids if q in self.in_pool]
        signature = bank_signature(bank)
        if self.exit_depth and rows and signature != self.seed_signature:
            options = dict(self.options)
            options["query_workers"] = max(options["query_workers"], options["candidate_workers"] // 4)
            scored = score_pools_until_k(self.client, self.bench, rows, dict(bank),
                                         self.directory / f"{signature}.jsonl", self.exit_depth, **options)
        else:
            scored = self.scores(bank, qids)
        out = {}
        for q in qids:
            pool_ids = [str(c["cid"]) for c in self.pools[q]["pool"]]
            out[q] = partial_order(scored[q], pool_ids) if q in scored else pool_ids
        return out


def composer_example_pack(evaluator: ComposerEvaluator, bank_of: Callable[[Sequence[Candidate]], dict],
                          ord_key: str, log: Callable[[str], None],
                          ordering_qids: Sequence[int] | None = None,
                          provided: Sequence[dict[str, Any]] | None = None) -> tuple[Candidate | None, list[dict]]:
    queries = evaluator.queries
    by_qid = {q.qid: q for q in queries}
    ordering = [by_qid[i] for i in ordering_qids] if ordering_qids is not None else list(queries)
    oids = [q.qid for q in ordering]
    targets = evaluator.targets
    seed = bank_of([])
    seed_rankings = evaluator.rankings(seed)
    base = mean_measure(seed_rankings, targets, ord_key, oids)
    if provided is None:
        seed_descriptions = evaluator.descriptions(seed)

        def best_rank(q: Query) -> int:
            truth = set(targets[q.qid])
            return min((i for i, c in enumerate(seed_rankings[q.qid]) if c in truth), default=10 ** 9)

        qualified = sorted((q for q in queries if best_rank(q) < COMPOSER_EXAMPLE_MAX_RANK), key=best_rank)
        candidates = [{"query_id": q.qid, "instruction": q.instruction, "description": seed_descriptions[q.qid]}
                      for q in qualified[:COMPOSER_EXAMPLE_CANDIDATES]]
        source = f"{len(qualified)} qualifying"
    else:
        candidates = [{"query_id": e["query_id"], "instruction": e["instruction"], "description": e["description"]}
                      for e in provided]
        source = f"{len(candidates)} from Stage 1"
    measured = []
    started = time.time()
    for i, example in enumerate(candidates, 1):
        trial = bank_of([Candidate(f"example_{example['query_id']}", "examples", examples=(example,))])
        utility = mean_measure(evaluator.rankings(trial, ordering), targets, ord_key, oids) - base
        measured.append((utility, example["query_id"], example["instruction"], example["description"]))
        log(f"[examples composer {i}/{len(candidates)}] q={example['query_id']} "
            f"u={utility:+.3f} ({time.time() - started:.0f}s)")
    measured.sort(reverse=True)
    pack = [{"query_id": q, "instruction": ins, "description": cap}
            for u, q, ins, cap in measured if u > 0][:COMPOSER_EXAMPLE_PACK]
    records = [{"query_id": q, "utility": u, "in_pack": any(e["query_id"] == q for e in pack)}
               for u, q, _, _ in measured]
    log(f"[examples composer] {source}, {len(measured)} measured on {len(oids)} ordering "
        f"queries, pack={len(pack)}")
    return (Candidate("examples", "examples", examples=tuple(pack)) if pack else None), records


def verifier_example_pack(evaluator: VerifierEvaluator, bank_of: Callable[[Sequence[Candidate]], dict],
                          benchmark: str, queries: Sequence[Query], log: Callable[[str], None],
                          provided: Sequence[dict[str, Any]] | None = None) -> tuple[Candidate | None, list[dict]]:
    if provided is not None:
        pack = [{"query_id": str(e["query_id"]), "text": e["text"]} for e in provided][:VERIFIER_EXAMPLE_PACK]
        log(f"[examples verifier] {len(provided)} from Stage 1, pack={[e['query_id'] for e in pack]}")
        records = [{"query_id": e["query_id"], "p_target": e.get("p_target"), "in_pack": i < VERIFIER_EXAMPLE_PACK}
                   for i, e in enumerate(provided)]
        return (Candidate("examples", "examples", examples=tuple(pack)) if pack else None), records
    seed = bank_of([])
    ordered = [q for q in hash_order(benchmark, queries) if q.qid in evaluator.pools]
    scored = evaluator.scores(seed, [q.qid for q in ordered])
    successes = []
    for query in ordered:
        row = scored.get(query.qid)
        if row is None:
            continue
        top = verifier_order(row)[0]
        probability = dict((str(c), float(p)) for c, p in row["scores"])[top]
        if top in set(evaluator.targets[query.qid]) and probability > 0.5:
            successes.append((probability, query))
    successes.sort(key=lambda item: -item[0])
    picked = successes[:VERIFIER_EXAMPLE_PACK]
    pack = [{"query_id": str(q.qid), "text": verifier_demo(q.instruction)} for _, q in picked]
    log(f"[examples verifier] {len(successes)} successes, pack={[e['query_id'] for e in pack]}")
    records = [{"query_id": q.qid, "p_target": p, "in_pack": i < VERIFIER_EXAMPLE_PACK}
               for i, (p, q) in enumerate(successes)]
    return (Candidate("examples", "examples", examples=tuple(pack)) if pack else None), records


def select(candidates: Sequence[Candidate],
           rankings_of: Callable[[Sequence[Candidate], Sequence[int]], dict[int, list[str]]],
           targets: Mapping[int, Sequence[str]], qids: Sequence[int], ord_key: str, sel_key: str, *,
           ordering_qids: Sequence[int] | None = None,
           log: Callable[[str], None] = print) -> dict[str, Any]:
    started = time.time()
    qids = list(qids)
    ordering = list(ordering_qids) if ordering_qids is not None else qids
    if not ordering or not set(ordering) <= set(qids):
        raise ValueError("the ordering queries must be a non-empty subset of the selection queries")
    seed = rankings_of([], qids)
    base_ord = mean_measure(seed, targets, ord_key, ordering)
    utilities = []
    for i, candidate in enumerate(candidates, 1):
        solo = rankings_of([candidate], ordering)
        row = {"name": candidate.name, "kind": candidate.kind,
               "utility": mean_measure(solo, targets, ord_key, ordering) - base_ord}
        utilities.append(row)
        elapsed = time.time() - started
        log(f"[utility {i}/{len(candidates)}] {candidate.name} {ord_key} u={row['utility']:+.3f} "
            f"(elapsed {elapsed:.0f}s, eta {elapsed / i * (len(candidates) - i):.0f}s)")
    order = sorted(range(len(candidates)), key=lambda i: -utilities[i]["utility"])
    log(f"[order] by utility on {len(ordering)} ordering queries of {len(qids)} selection queries: "
        + ", ".join(f"{candidates[i].name}({utilities[i]['utility']:+.2f})" for i in order))

    accepted: list[Candidate] = []
    current = seed
    rejected = 0
    stopped = False
    decisions = []
    for position, i in enumerate(order, 1):
        candidate = candidates[i]
        record = {"position": position, "name": candidate.name, "kind": candidate.kind,
                  "utility": utilities[i]["utility"]}
        if stopped:
            record["skipped"] = True
            decisions.append(record)
            continue
        trial = rankings_of(accepted + [candidate], qids)
        stats = paired_delta(trial, current, targets, sel_key, qids)
        take = stats["delta"] > 0
        record.update(stats, accepted=take)
        if take:
            accepted.append(candidate)
            current = trial
            rejected = 0
        else:
            rejected += 1
            stopped = rejected >= REJECTION_STOP
        record["selected_measure"] = mean_measure(current, targets, sel_key, qids)
        decisions.append(record)
        log(f"[select {position}/{len(order)}] {candidate.name} {sel_key} delta={stats['delta']:+.3f} "
            f"win/lose={stats['wins']}/{stats['losses']} -> {'accept' if take else 'reject'} "
            f"| bank {[c.name for c in accepted]} {sel_key}={record['selected_measure']:.3f}"
            f"{' | selection stopped' if stopped else ''}")
    return {"ordering_measure": ord_key, "selection_measure": sel_key, "stop_after_rejections": REJECTION_STOP,
            "selection_queries": len(qids), "ordering_queries": len(ordering), "ordering_query_ids": ordering,
            "seed": {ord_key: base_ord, sel_key: mean_measure(seed, targets, sel_key, qids)},
            "final": {ord_key: mean_measure(current, targets, ord_key, qids),
                      sel_key: mean_measure(current, targets, sel_key, qids)},
            "utilities": utilities, "decisions": decisions, "accepted": [c.name for c in accepted],
            "candidates": [c.record() for c in candidates], "seconds": round(time.time() - started, 1)}


def run_role(role: str, benchmark: str, dataset_label: str, backbone: str, candidates: list[Candidate],
             evaluator: ComposerEvaluator | VerifierEvaluator, learning: Sequence[Query], *,
             ord_key: str, sel_key: str, example_candidates: Sequence[dict[str, Any]] | None = None,
             log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, Any]]:
    qids = [q.qid for q in learning]
    ordering = [q.qid for q in ordering_queries(benchmark, role, list(learning))]
    by_qid = {q.qid: q for q in learning}

    def bank_of(chosen: Sequence[Candidate]) -> dict[str, Any]:
        return make_bank(role, dataset_label, backbone, chosen)

    if role == "composer":
        pack, example_records = composer_example_pack(evaluator, bank_of, ord_key, log, ordering,
                                                      provided=example_candidates)

        def rankings_of(chosen: Sequence[Candidate], ids: Sequence[int]) -> dict[int, list[str]]:
            return evaluator.rankings(bank_of(chosen), [by_qid[i] for i in ids])
    else:
        evaluator.seed_signature = bank_signature(bank_of([]))
        pack, example_records = verifier_example_pack(evaluator, bank_of, benchmark, learning, log,
                                                      provided=example_candidates)

        def rankings_of(chosen: Sequence[Candidate], ids: Sequence[int]) -> dict[int, list[str]]:
            return evaluator.rankings(bank_of(chosen), ids)
    pool = list(candidates) + ([pack] if pack else [])
    result = select(pool, rankings_of, evaluator.targets, qids, ord_key, sel_key,
                    ordering_qids=ordering, log=log)
    result["example_candidates"] = example_records
    chosen = [next(c for c in pool if c.name == name) for name in result["accepted"]]
    return bank_of(chosen), result
