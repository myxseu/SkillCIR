from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


def read_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(
        destination.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, destination)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            yield value


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(
        destination.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, destination)


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def content_key(**settings: Any) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def reusable_rows(path: str | Path, keys: Mapping[int, str]) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    matching, others, stale = [], [], []
    for row in read_jsonl(source):
        qid = int(row["qid"])
        group = others if qid not in keys else matching if row.get("key") == keys[qid] else stale
        group.append(row)
    if stale:
        aside = source.with_suffix(".stale" + source.suffix)
        write_jsonl(aside, (list(read_jsonl(aside)) if aside.exists() else []) + stale)
        write_jsonl(source, others + matching)
        print(f"[resume] {source.name}: {len(stale)} saved rows were made with another skillbank, model or input; "
              f"they are computed again, and the old rows are kept in {aside.name}", flush=True)
    return matching


def completed_keys(path: str | Path, fields: tuple[str, ...]) -> set[tuple[str, ...]]:
    source = Path(path)
    if not source.exists():
        return set()
    return {
        tuple(str(row[field]) for field in fields)
        for row in read_jsonl(source)
        if all(field in row for field in fields)
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
