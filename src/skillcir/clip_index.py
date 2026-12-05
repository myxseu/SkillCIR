from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .constants import (
    CANDIDATE_POOL_SIZE,
    CLIP_IMAGE_BATCH,
    CLIP_SPECS,
    CLIP_TEXT_BATCH,
    CLIP_TEXT_CONTEXT,
    REFERENCE_EXCLUSION_SCORE,
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_clip(backbone: str, checkpoint: str | Path, device: str = "cuda", verify_sha: bool = True):
    import open_clip

    spec = CLIP_SPECS[backbone]
    checkpoint = str(checkpoint)
    if verify_sha:
        found = file_sha256(checkpoint)
        if found != spec["sha256"]:
            raise SystemExit(f"{checkpoint} has sha256 {found}; the paper uses {spec['hf_repo']}/{spec['hf_file']} "
                             f"({spec['sha256']}). Pass --no-verify-checkpoint only for a deliberate change.")
    model, _, preprocess = open_clip.create_model_and_transforms(spec["model"], pretrained=checkpoint)
    model = model.eval().requires_grad_(False).to(device)
    tokenizer = open_clip.get_tokenizer(spec["model"])
    return model, preprocess, tokenizer


def build_index(model, preprocess, names: Sequence[str], paths: Sequence[str | Path], output: str | Path,
                *, device: str = "cuda", workers: int = 8, batch_size: int = CLIP_IMAGE_BATCH) -> None:
    import torch
    from PIL import Image, ImageFile
    from torch.utils.data import DataLoader, Dataset

    ImageFile.LOAD_TRUNCATED_IMAGES = True

    class _Images(Dataset):
        def __len__(self) -> int:
            return len(paths)

        def __getitem__(self, index: int):
            with Image.open(paths[index]) as image:
                return preprocess(image.convert("RGB"))

    loader = DataLoader(_Images(), batch_size=batch_size, shuffle=False, num_workers=workers)
    chunks = []
    with torch.no_grad():
        for done, batch in enumerate(loader, 1):
            chunks.append(model.encode_image(batch.to(device, non_blocking=True)).float().cpu().numpy())
            if done % 50 == 0:
                print(f"[index] {min(done * batch_size, len(paths))}/{len(paths)} images", flush=True)
    features = np.concatenate(chunks, axis=0).astype(np.float32)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        pickle.dump({"index_names": [str(n) for n in names], "index_features": features}, handle)
    tmp.replace(destination)


def load_index(path: str | Path, device: str = "cuda"):
    import torch

    with open(path, "rb") as handle:
        value = pickle.load(handle)
    raw = torch.as_tensor(value["index_features"]).float()
    if raw.ndim != 2 or not len(raw) or not torch.isfinite(raw[:: max(1, len(raw) // 1024)]).all():
        raise SystemExit(f"malformed image index {path}")
    features = torch.nn.functional.normalize(raw, dim=-1).to(device)
    return [str(n) for n in value["index_names"]], features


def encode_texts(model, tokenizer, texts: Sequence[str], device: str = "cuda",
                 batch_size: int = CLIP_TEXT_BATCH):
    import torch

    outputs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(list(texts[start:start + batch_size]), context_length=CLIP_TEXT_CONTEXT).to(device)
            outputs.append(model.encode_text(tokens))
    return torch.nn.functional.normalize(torch.vstack(outputs), dim=-1)


def top_k_pools(text_features, image_features, names: Sequence[str], references: Sequence[str | None],
                k: int = CANDIDATE_POOL_SIZE) -> list[list[dict[str, Any]]]:
    import torch

    position = {name: i for i, name in enumerate(names)}
    similarities = text_features @ image_features.T
    pools = []
    for row, reference in enumerate(references):
        scores = similarities[row].clone()
        if reference is not None and reference in position:
            scores[position[reference]] = REFERENCE_EXCLUSION_SCORE
        values, order = torch.topk(scores, k=min(k, scores.numel()))
        pools.append([{"cid": names[j], "clip_rank": rank + 1, "clip_score": float(v)}
                      for rank, (j, v) in enumerate(zip(order.cpu().tolist(), values.cpu().tolist()))])
    return pools
