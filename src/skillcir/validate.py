from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import constants, stage1_prompts
from .skillbank import bank_size, load_bank, verifier_bank_text

PROMPT_SHA256 = {
    "COMPOSER_SEED": "f323245789e5198cf9d27e30f8022e86e24a4a876fe97a1dc2f5e52f697e5ea2",
    "COMPOSER_FUNCTION_HEADER": "2dbb52565bb6d90f1495888c717240e494e8d31edb6b8a0adcdc03dae83236bd",
    "COMPOSER_EXAMPLE_HEADER": "2239a07a307d73c2c7f52e7e9de3a3dbb07bbaac172ec301f6ad5be5ad72ac4e",
    "VERIFIER_TEMPLATE": "691b65c48eaaa5f7f46fd0db05d61ac985e8edb32b3ef29e737f03d5a131260e",
}
STAGE1_PROMPTS_SHA256 = "8a389db7ba336fa993f783c2aff75d154e33dd4ac58536000c2f01e6df7ed25d"
SETTINGS = ("circo", "cirr", "fashioniq_dress", "fashioniq_shirt", "fashioniq_toptee")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stage1_prompts_sha256() -> str:
    names = sorted(name for name in vars(stage1_prompts) if name.isupper())
    return _sha(json.dumps({name: getattr(stage1_prompts, name) for name in names}, sort_keys=True,
                           ensure_ascii=False))


def check_candidates(path: Path, bank: dict) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    expected = {"schema": "skillcir-candidates-v1", "role": bank["role"], "dataset": bank["dataset"],
                "backbone": bank["backbone"]}
    if {key: spec.get(key) for key in expected} != expected:
        raise ValueError(f"{path}: schema/role/dataset/backbone fields do not match the file location")
    missing = [text for text in bank.get("functions") or [] if text not in (spec.get("functions") or [])]
    if missing:
        raise ValueError(f"{path}: skillbank functions missing from the candidates: {missing}")
    if bank["role"] == "composer" and bank.get("plan") and bank["plan"] != spec.get("plan"):
        raise ValueError(f"{path}: the skillbank plan is not the candidate plan")
    keys = {(e["query_id"], e.get("instruction"), e.get("description")) for e in spec.get("examples") or []}
    stray = [e["query_id"] for e in bank.get("examples") or []
             if (e["query_id"], e.get("instruction"), e.get("description")) not in keys]
    if stray:
        raise ValueError(f"{path}: skillbank examples missing from the candidates: {stray}")
    return {"plan": int(bool(spec.get("plan"))), "functions": len(spec.get("functions") or []),
            "examples": len(spec.get("examples") or [])}


def validate_repository(root: str | Path) -> list[str]:
    root = Path(root)
    messages = []
    for name, expected in PROMPT_SHA256.items():
        if _sha(getattr(constants, name)) != expected:
            raise ValueError(f"constants.{name} differs from the prompt given in the paper")
    messages.append(f"prompt constants: {len(PROMPT_SHA256)} match the paper's prompts")
    if stage1_prompts_sha256() != STAGE1_PROMPTS_SHA256:
        raise ValueError("src/skillcir/stage1_prompts.py differs from the released Stage-1 prompts")
    messages.append("stage-1 prompt constants match the released version")
    for backbone_dir in sorted(p for p in (root / "skillbanks").iterdir() if p.is_dir()):
        for setting in SETTINGS:
            for role in ("composer", "verifier"):
                path = backbone_dir / f"{setting}_{role}.json"
                if not path.exists():
                    raise ValueError(f"missing skillbank {path}")
                bank = load_bank(path, role)
                if bank["backbone"] != backbone_dir.name or bank["dataset"] != setting:
                    raise ValueError(f"{path}: backbone/dataset fields do not match the file location")
                if role == "verifier":
                    text = verifier_bank_text(bank)
                    if bank.get("source_sha256") not in (_sha(text), _sha(text + "\n")):
                        raise ValueError(f"{path}: rendered text does not match the frozen source bank")
                messages.append(f"{path.relative_to(root)}: {bank_size(bank)}")
                candidates = root / "candidates" / backbone_dir.name / f"{setting}_{role}.json"
                if candidates.exists():
                    messages.append(f"{candidates.relative_to(root)}: {check_candidates(candidates, bank)} "
                                    f"(holds every skillbank entry)")
    return messages
