from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from .constants import CANDIDATE_POOL_SIZE
from .data import Benchmark, Query
from .io import append_jsonl, content_key, read_jsonl, reusable_rows, write_jsonl
from .mllm import MLLMClient
from .skillbank import composer_system_prompt


def parse_caption(text: str, fallback: str) -> str:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return fallback
    for line in reversed(lines):
        if "edited description:" in line.lower():
            description = line.split(":", 1)[1].strip()
            if description:
                return description
    return lines[-1]


class Progress:
    def __init__(self, label: str, total: int, done: int = 0, every: float = 30.0) -> None:
        self.label, self.total, self.done, self.failed = label, total, done, 0
        self.start_done, self.started = done, time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(every,), daemon=True)
        self._thread.start()

    def _loop(self, every: float) -> None:
        while not self._stop.wait(every):
            self.report()

    def step(self, failed: bool = False) -> None:
        with self._lock:
            self.done += 1
            self.failed += int(failed)

    def report(self) -> None:
        with self._lock:
            elapsed = max(time.time() - self.started, 1e-9)
            rate = (self.done - self.start_done) / elapsed
            left = (self.total - self.done) / rate if rate > 0 else float("nan")
            print(f"[hb {time.strftime('%Y-%m-%d %H:%M:%S')}] {self.label} {self.done}/{self.total} "
                  f"failed={self.failed} rate={rate:.2f}/s eta={left / 60:.1f}m", flush=True)

    def close(self) -> None:
        self._stop.set()
        self.report()


def generate_descriptions(client: MLLMClient, bench: Benchmark, queries: Sequence[Query],
                          bank: dict[str, Any] | None, output: str | Path, *,
                          workers: int = 8, leave_one_out: bool = False) -> dict[int, str]:
    output = Path(output)
    drop_own_example = leave_one_out and bool(bank and bank.get("examples"))
    systems = {q.qid: composer_system_prompt(bank, q.qid if drop_own_example else None) for q in queries}
    keys = {q.qid: content_key(model=getattr(client, "model", None), system=systems[q.qid],
                               reference=q.reference, instruction=q.instruction) for q in queries}
    done: dict[int, str] = {int(row["qid"]): row["description"] for row in reusable_rows(output, keys)}
    todo = [q for q in queries if q.qid not in done]
    progress = Progress(f"describe {bench.name}/{bench.split}", len(queries), len(queries) - len(todo))
    lock = threading.Lock()

    def one(query: Query) -> tuple[Query, str, str]:
        raw = client.caption(systems[query.qid], bench.image_path(query.reference), query.instruction,
                             key=f"{bench.name}:{bench.split}:{query.qid}")
        return query, raw, parse_caption(raw, query.instruction)

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(one, q) for q in todo]
            for future in as_completed(futures):
                query, raw, description = future.result()
                with lock:
                    append_jsonl(output, {"qid": query.qid, "key": keys[query.qid], "raw": raw,
                                          "description": description})
                    done[query.qid] = description
                progress.step()
    finally:
        progress.close()
    missing = [q.qid for q in queries if q.qid not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} descriptions are missing, e.g. {missing[:5]}")
    echo = sum(1 for q in queries if done[q.qid].strip() == q.instruction.strip())
    skills = bool(bank and (bank.get("plan") or bank.get("functions") or bank.get("examples")))
    status = "OK" if echo <= 0.02 * len(queries) else ("WARN" if skills else "BAD")
    print(f"[check] {status} descriptions rows={len(queries)} echo_of_instruction={echo}", flush=True)
    return {q.qid: done[q.qid] for q in queries}


def build_pools(bench: Benchmark, queries: Sequence[Query], descriptions: dict[int, str], *,
                backbone: str, checkpoint: str | Path, output: str | Path, device: str = "cuda",
                k: int = CANDIDATE_POOL_SIZE, verify_checkpoint: bool = True) -> list[dict[str, Any]]:
    from .clip_index import encode_texts, load_clip, load_index, top_k_pools
    from .constants import CLIP_SPECS

    model, _, tokenizer = load_clip(backbone, checkpoint, device, verify_sha=verify_checkpoint)
    names, features = load_index(bench.index_file(CLIP_SPECS[backbone]["artifact_prefix"]), device)
    position = {name: i for i, name in enumerate(names)}
    texts = [descriptions[q.qid] for q in queries]
    text_features = encode_texts(model, tokenizer, texts, device)
    pools = top_k_pools(text_features, features, names, [q.reference for q in queries], k)
    rows = []
    similarities = None
    if bench.name == "cirr":
        similarities = (text_features @ features.T).float().cpu()
    for row_index, (query, pool) in enumerate(zip(queries, pools)):
        row: dict[str, Any] = {"qid": query.qid, "reference": query.reference,
                               "instruction": query.instruction, "description": descriptions[query.qid],
                               "targets": list(query.targets), "pool": pool}
        if query.pairid is not None:
            row["pairid"] = query.pairid
        if similarities is not None and query.members:
            members = [m for m in query.members if m != query.reference]
            members.sort(key=lambda m: -float(similarities[row_index][position[m]]))
            row["subset"] = members
        rows.append(row)
    write_jsonl(output, rows)
    excluded = all(r["reference"] not in {c["cid"] for c in r["pool"]} for r in rows)
    print(f"[check] {'OK' if excluded else 'BAD'} pools rows={len(rows)} "
          f"depth={sorted({len(r['pool']) for r in rows})} reference_excluded={excluded}", flush=True)
    return rows


def load_pools(path: str | Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    if not rows:
        sys.exit(f"empty pool file {path}")
    return rows
