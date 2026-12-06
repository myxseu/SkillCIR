from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

BENCHMARKS = ("circo", "cirr", "fashioniq")
FIQ_CATEGORIES = ("dress", "shirt", "toptee")
FIQ_TRAIN_OFFSET = 10 ** 6
LEARNING_SIZE = {"circo": None, "cirr": 200, "fashioniq": 200}
COMPOSER_SELECTION_SIZE = {"circo": None, "cirr": 500, "fashioniq": 500}
DATASET_DIRS = {"circo": "CIRCO", "cirr": "CIRR", "fashioniq": "fashionIQ_dataset"}
HASH_NAMESPACE = {"circo": "circo", "cirr": "cirr", "fashioniq": "fiq"}


@dataclass(frozen=True)
class Query:
    qid: int
    reference: str
    instruction: str
    targets: tuple[str, ...] = ()
    category: str = "all"
    pairid: int | None = None
    members: tuple[str, ...] = ()

    @property
    def submission_key(self) -> str:
        return str(self.pairid) if self.pairid is not None else str(self.qid)

    @property
    def split_key(self) -> str:
        return str(self.pairid) if self.pairid is not None else str(self.qid)


@dataclass
class Benchmark:
    name: str
    split: str
    data_root: Path
    queries: list[Query]
    category: str = "all"
    index_root: Path | None = None
    _image_path: Callable[[str], Path] = field(default=None, repr=False)

    def image_path(self, name: str) -> Path:
        return self._image_path(name)

    def index_file(self, backbone_prefix: str) -> Path:
        return index_file(self.name, self.split, self.category, backbone_prefix,
                          self.index_root or self.data_root)


def _read_json(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def index_file(name: str, split: str, category: str, backbone_prefix: str, root: str | Path) -> Path:
    root = Path(root)
    if name == "circo":
        file_name = f"{backbone_prefix}_circo_val.pkl"
    elif name == "cirr":
        file_name = f"{backbone_prefix}_cirr_{'val' if split == 'val' else 'test'}.pkl"
    elif name == "fashioniq":
        file_name = f"{backbone_prefix}_fashioniq_{category}_{split}.pkl"
    else:
        raise ValueError(f"unknown benchmark {name!r}")
    return root / DATASET_DIRS[name] / "preload" / "img_features" / file_name


def load_circo(data_root: str | Path, split: str) -> Benchmark:
    if split not in ("val", "test"):
        raise ValueError("CIRCO splits are val and test")
    root = Path(data_root)
    rows = _read_json(root / "CIRCO" / "annotations" / f"{split}.json")
    if [row["id"] for row in rows] != list(range(len(rows))):
        raise ValueError("CIRCO annotation ids must be 0..N-1 in file order")
    queries = [Query(qid=i, reference=str(row["reference_img_id"]),
                     instruction=row["relative_caption"],
                     targets=tuple(str(g) for g in row["gt_img_ids"]) if split == "val" else ())
               for i, row in enumerate(rows)]
    images = root / "CIRCO" / "COCO2017_unlabeled" / "unlabeled2017"
    return Benchmark("circo", split, root, queries,
                     _image_path=lambda name: images / f"{int(name):012d}.jpg")


def load_cirr(data_root: str | Path, split: str) -> Benchmark:
    if split not in ("val", "test"):
        raise ValueError("CIRR splits are val and test (test1)")
    root = Path(data_root)
    file_split = "val" if split == "val" else "test1"
    rows = _read_json(root / "CIRR" / "cirr" / "captions" / f"cap.rc2.{file_split}.json")
    queries = [Query(qid=i, reference=row["reference"], instruction=row["caption"],
                     targets=(row["target_hard"],) if split == "val" else (),
                     pairid=int(row["pairid"]),
                     members=tuple(row["img_set"]["members"]))
               for i, row in enumerate(rows)]
    images = root / "CIRR" / ("dev" if split == "val" else "test1")
    return Benchmark("cirr", split, root, queries, _image_path=lambda name: images / f"{name}.png")


def load_fashioniq(data_root: str | Path, split: str, category: str) -> Benchmark:
    if split not in ("train", "val"):
        raise ValueError("Fashion-IQ splits are train and val")
    if category not in FIQ_CATEGORIES:
        raise ValueError(f"Fashion-IQ category must be one of {FIQ_CATEGORIES}")
    root = Path(data_root)
    offset = FIQ_TRAIN_OFFSET if split == "train" else 0
    queries: list[Query] = []
    count = 0
    for name in FIQ_CATEGORIES:
        rows = _read_json(root / "fashionIQ_dataset" / "captions" / f"cap.{name}.{split}.json")
        for row in rows:
            captions = row["captions"]
            instruction = (captions[0].strip() + " and " + captions[1].strip()
                           if len(captions) >= 2 else captions[0].strip())
            if name == category:
                queries.append(Query(qid=offset + count, reference=row["candidate"],
                                     instruction=instruction, targets=(row["target"],),
                                     category=name))
            count += 1
    images = root / "fashionIQ_dataset" / "images"
    return Benchmark("fashioniq", split, root, queries, category=category,
                     _image_path=lambda name: images / f"{name}.png")


def load_benchmark(name: str, split: str, data_root: str | Path, category: str = "all",
                   index_root: str | Path | None = None) -> Benchmark:
    if name == "circo":
        bench = load_circo(data_root, split)
    elif name == "cirr":
        bench = load_cirr(data_root, split)
    elif name == "fashioniq":
        bench = load_fashioniq(data_root, split, category)
    else:
        raise ValueError(f"unknown benchmark {name!r}")
    if index_root is not None:
        bench.index_root = Path(index_root)
    return bench


def split_hash(benchmark: str, key: str) -> str:
    return hashlib.sha256(f"{HASH_NAMESPACE[benchmark]}:{key}".encode()).hexdigest()


def hash_order(benchmark: str, queries: Iterable[Query]) -> list[Query]:
    return sorted(queries, key=lambda q: split_hash(benchmark, q.split_key))


def learning_queries(bench: Benchmark) -> list[Query]:
    expected = {"circo": "val", "cirr": "val", "fashioniq": "train"}[bench.name]
    if bench.split != expected:
        raise ValueError(f"{bench.name} learning queries come from its {expected} split")
    size = LEARNING_SIZE[bench.name]
    if bench.name == "circo":
        return list(bench.queries)
    if bench.name == "cirr":
        return hash_order("cirr", bench.queries)[:size]
    return list(bench.queries[:size])


def composer_selection_queries(bench: Benchmark) -> list[Query]:
    expected = {"circo": "val", "cirr": "val", "fashioniq": "train"}[bench.name]
    if bench.split != expected:
        raise ValueError(f"{bench.name} composer selection queries come from its {expected} split")
    size = COMPOSER_SELECTION_SIZE[bench.name]
    queries = list(bench.queries)
    return queries if size is None else queries[:size]


def ordering_queries(benchmark: str, role: str, selection: list[Query]) -> list[Query]:
    selection = list(selection)
    if role not in ("composer", "verifier"):
        raise ValueError(f"unknown role {role!r}")
    if role == "verifier":
        return hash_order(benchmark, selection)[:max(1, len(selection) // 4)]
    return selection[::4]
