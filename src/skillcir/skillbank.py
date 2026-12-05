from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constants import (
    COMPOSER_EXAMPLE_HEADER,
    COMPOSER_FUNCTION_HEADER,
    COMPOSER_SEED,
    VERIFIER_EXAMPLE_HEADER,
)

SCHEMA = "skillcir-skillbank-v2"
ROLES = ("composer", "verifier")


def empty_bank(role: str, dataset: str = "", backbone: str = "") -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    return {"schema": SCHEMA, "role": role, "dataset": dataset, "backbone": backbone,
            "plan": None, "functions": [], "examples": []}


def validate_bank(bank: dict[str, Any], source: str = "skillbank") -> dict[str, Any]:
    if not isinstance(bank, dict) or bank.get("schema") != SCHEMA:
        raise ValueError(f"{source}: expected a JSON object with schema {SCHEMA!r}")
    if bank.get("role") not in ROLES:
        raise ValueError(f"{source}: role must be one of {ROLES}")
    plan = bank.get("plan")
    if plan is not None and (not isinstance(plan, str) or not plan.strip()):
        raise ValueError(f"{source}: plan must be null or a non-empty string")
    functions = bank.get("functions")
    if not isinstance(functions, list) or not all(isinstance(f, str) and f.strip() for f in functions):
        raise ValueError(f"{source}: functions must be a list of non-empty strings")
    examples = bank.get("examples")
    if not isinstance(examples, list):
        raise ValueError(f"{source}: examples must be a list")
    for example in examples:
        if bank["role"] == "composer":
            keys = {"query_id", "instruction", "description"}
        else:
            keys = {"query_id", "text"}
        if not isinstance(example, dict) or not keys <= set(example):
            raise ValueError(f"{source}: each {bank['role']} example needs {sorted(keys)}")
    return bank


def load_bank(path: str | Path, role: str | None = None) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        bank = json.load(handle)
    validate_bank(bank, str(path))
    if role is not None and bank["role"] != role:
        raise ValueError(f"{path}: expected a {role} skillbank, found {bank['role']}")
    return bank


def save_bank(bank: dict[str, Any], path: str | Path) -> None:
    validate_bank(bank, str(path))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(destination)


def composer_system_prompt(bank: dict[str, Any] | None, query_id: Any = None) -> str:
    parts: list[str] = []
    if bank:
        if bank.get("plan"):
            parts.append(bank["plan"])
        if bank.get("functions"):
            parts.append(COMPOSER_FUNCTION_HEADER + "\n"
                         + "\n".join(f"{i + 1}. {text}" for i, text in enumerate(bank["functions"])))
        examples = [e for e in bank.get("examples") or [] if e["query_id"] != query_id]
        if examples:
            parts.append(COMPOSER_EXAMPLE_HEADER + "\n" + "\n".join(
                f'Instruction: "{e["instruction"]}" -> edited description: {e["description"]}'
                for e in examples))
    parts.append(COMPOSER_SEED)
    return "\n\n".join(parts)


def verifier_bank_text(bank: dict[str, Any] | None, query_id: Any = "__none__",
                       strip: bool = True) -> str:
    if not bank:
        return ""
    blocks: list[str] = []
    if bank.get("plan"):
        blocks.append(bank["plan"])
    if bank.get("functions"):
        blocks.append("\n".join("- " + text for text in bank["functions"]))
    demos = [e["text"] for e in bank.get("examples") or [] if str(e["query_id"]) != str(query_id)]
    if demos:
        blocks.append(VERIFIER_EXAMPLE_HEADER + "\n" + "\n\n".join(demos))
    text = "\n\n".join(blocks)
    return text.strip() if strip else text


def bank_size(bank: dict[str, Any]) -> dict[str, int]:
    return {"plan": int(bool(bank.get("plan"))), "functions": len(bank.get("functions") or []),
            "examples": len(bank.get("examples") or [])}
