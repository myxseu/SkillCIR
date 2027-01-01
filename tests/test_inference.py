from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from skillcir.compose import parse_caption
from skillcir.constants import COMPOSER_EXAMPLE_HEADER, COMPOSER_SEED, VERIFIER_TEMPLATE
from skillcir.data import (FIQ_TRAIN_OFFSET, composer_selection_queries, learning_queries, load_benchmark,
                           ordering_queries,
                           split_hash)
from skillcir.export import circo_submission
from skillcir.fusion import fuse, select_weight, weight_grid
from skillcir.metrics import average_precision, circo_metrics, recall_metrics
from skillcir.mllm import yes_probability_from_top
from skillcir.skillbank import composer_system_prompt, load_bank, verifier_bank_text
from skillcir.validate import validate_repository
from skillcir.verify import rank_by_probability, verifier_prompt

ROOT = Path(__file__).resolve().parents[1]


def paper_assemble(atoms, drop_eg_q=None):
    parts = []
    if atoms.get('plan'): parts.append(atoms['plan'])
    if atoms.get('funcs'):
        parts.append('Apply all of the following rules (each is mandatory) when writing the retrieval caption:\n'
                     + '\n'.join(f'{i+1}. {r}' for i, r in enumerate(atoms['funcs'])))
    if atoms.get('egs'):
        egl = [e for e in atoms['egs'] if e[0] != drop_eg_q]
        if egl: parts.append(COMPOSER_EXAMPLE_HEADER + '\n' + '\n'.join(f'Instruction: "{ins}" -> edited description: {cap}' for _, ins, cap in egl))
    parts.append(COMPOSER_SEED)
    return '\n\n'.join(parts)


def paper_render_bank(query_id, atoms):
    plan = None; funcs = []; ex = None
    for a in atoms:
        if a["type"] == "plan":
            plan = a["text"]
        elif a["type"] == "func":
            funcs.append(a["text"])
        elif a["type"] == "example":
            ex = a
    blocks = []
    if plan:
        blocks.append(plan)
    if funcs:
        blocks.append("\n".join("- " + f for f in funcs))
    if ex:
        demos = [d["text"] for d in ex["demos"] if str(d["query_id"]) != str(query_id)]
        if demos:
            blocks.append("Examples:\n" + "\n\n".join(demos))
    return "\n\n".join(blocks)


def test_repository_validates():
    messages = validate_repository(ROOT)
    assert any("prompt constants" in m for m in messages)


@pytest.mark.parametrize("path", sorted((ROOT / "skillbanks").glob("*/*_composer.json")))
def test_composer_prompt_matches_paper_code(path):
    bank = load_bank(path, "composer")
    atoms = {}
    if bank["plan"]:
        atoms["plan"] = bank["plan"]
    if bank["functions"]:
        atoms["funcs"] = bank["functions"]
    if bank["examples"]:
        atoms["egs"] = [[e["query_id"], e["instruction"], e["description"]] for e in bank["examples"]]
    for drop in [None, 0] + [e["query_id"] for e in bank["examples"]]:
        expected = paper_assemble(atoms, drop) if atoms.get("egs") else paper_assemble(atoms)
        assert composer_system_prompt(bank, drop if bank["examples"] else None) == expected


def test_composer_leave_one_out_uses_integer_ids():
    bank = {"plan": None, "functions": [], "examples": [
        {"query_id": 7, "instruction": "a", "description": "b"},
        {"query_id": 8, "instruction": "c", "description": "d"}]}
    assert 'Instruction: "a"' not in composer_system_prompt(bank, 7)
    assert 'Instruction: "a"' in composer_system_prompt(bank, "7")


@pytest.mark.parametrize("path", sorted((ROOT / "skillbanks").glob("*/*_verifier.json")))
def test_verifier_text_matches_paper_code(path):
    bank = load_bank(path, "verifier")
    atoms = ([{"type": "plan", "text": bank["plan"]}] if bank["plan"] else []) + \
        [{"type": "func", "text": f} for f in bank["functions"]]
    if bank["examples"]:
        atoms.append({"type": "example", "demos": [dict(e) for e in bank["examples"]]})
    probes = ["q1", "__none__"] + [str(e["query_id"]) for e in bank["examples"]]
    for probe in probes:
        assert verifier_bank_text(bank, probe, strip=False) == paper_render_bank(probe, atoms)
    assert verifier_bank_text(bank) == paper_render_bank("__none__", atoms).strip()


def test_verifier_prompt_replacement_order():
    prompt = verifier_prompt("make it red", "- rule")
    assert prompt == VERIFIER_TEMPLATE.replace("{relative_caption}", "make it red").replace("{skill_bank}", "- rule")
    assert hashlib.sha256(VERIFIER_TEMPLATE.encode()).hexdigest().startswith("691b65c48eaaa5f7")


@pytest.mark.parametrize("text, expected", [
    ("edited description: a red car", "a red car"),
    ("thinking\nEdited Description: two dogs\n", "two dogs"),
    ("edited description: one\nedited description: two", "two"),
    ("edited description:\nno marker here", "no marker here"),
    ("x: edited description: y", "edited description: y"),
    ("", "fallback"),
    ("just a sentence", "just a sentence"),
])
def test_parse_caption(text, expected):
    assert parse_caption(text, "fallback") == expected


def test_yes_probability_reads_first_occurrences():
    top = [{"token": "Yes", "logprob": -0.1}, {"token": " no", "logprob": -2.0}, {"token": "yes", "logprob": -9.0}]
    p = yes_probability_from_top(top)
    assert abs(p - (2.718281828 ** -0.1) / (2.718281828 ** -0.1 + 2.718281828 ** -2.0)) < 1e-9
    assert yes_probability_from_top([{"token": "yes", "logprob": -0.01}]) == 0.98
    assert yes_probability_from_top([{"token": "No", "logprob": -0.01}]) == 0.02
    with pytest.raises(RuntimeError):
        yes_probability_from_top([{"token": "maybe", "logprob": -0.01}])


def test_verifier_ties_break_by_string_id():
    assert rank_by_probability({"99": 0.5, "100": 0.5, "7": 0.9}) == ["7", "100", "99"]


def test_weight_grid_is_exact():
    grid = weight_grid()
    assert len(grid) == 41 and grid[0] == 0.0 and grid[-1] == 20.0 and grid[3] == 1.5


def test_fuse_formula_and_ties():
    clip = ["a", "b", "c"]
    verifier = ["c", "b", "a"]
    assert fuse(clip, verifier, 1.0) == ["a", "c", "b"]
    assert fuse(clip, verifier, 0.0) == clip


def test_select_weight_prefers_smaller_weight_on_ties():
    targets = {0: ["a"]}
    selected, scan = select_weight("fashioniq", targets, {0: ["a", "b"]}, {0: ["a", "b"]}, grid=[0.0, 1.0, 2.0])
    assert selected["w"] == 0.0 and len(scan) == 3


def test_average_precision_matches_circo_definition():
    assert average_precision(["x", "a", "b"], ["a", "b"], 5) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert average_precision(["a"], ["a", "b", "c", "d", "e", "f"], 5) == pytest.approx(1 / 5)
    assert circo_metrics({0: ["a"]}, {0: ["a"]})["map@5"] == 100.0


def test_recall_metrics():
    out = recall_metrics({0: ["a"], 1: ["z"]}, {0: ["b", "a"], 1: ["b"]})
    assert out["r@1"] == 0.0 and out["r@5"] == 50.0 and out["mrr"] == 25.0


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_loaders_and_learning_splits(tmp_path):
    _write(tmp_path / "CIRCO/annotations/val.json", [
        {"id": i, "reference_img_id": 10 + i, "relative_caption": f"c{i}", "shared_concept": "never read",
         "gt_img_ids": [20 + i], "target_img_id": 20 + i} for i in range(3)])
    circo = load_benchmark("circo", "val", tmp_path)
    assert [q.qid for q in learning_queries(circo)] == [0, 1, 2]
    assert not hasattr(circo.queries[0], "shared_concept")
    assert str(circo.image_path("42")).endswith("COCO2017_unlabeled/unlabeled2017/000000000042.jpg")

    _write(tmp_path / "CIRR/cirr/captions/cap.rc2.val.json", [
        {"pairid": 100 + i, "reference": f"r{i}", "caption": f"c{i}", "target_hard": f"t{i}",
         "img_set": {"members": [f"r{i}", f"t{i}"]}} for i in range(250)])
    cirr = load_benchmark("cirr", "val", tmp_path)
    learn = learning_queries(cirr)
    assert len(learn) == 200
    assert [q.pairid for q in learn] == sorted(range(100, 350), key=lambda p: split_hash("cirr", str(p)))[:200]
    assert ordering_queries("cirr", "verifier", learn) == learn[:50]
    assert ordering_queries("cirr", "composer", learn) == learn[::4]
    composer = composer_selection_queries(cirr)
    assert composer == cirr.queries and len(ordering_queries("cirr", "composer", composer)) == 63
    assert composer_selection_queries(circo) == circo.queries
    with pytest.raises(ValueError):
        ordering_queries("cirr", "inducer", learn)

    for name, n in (("dress", 2), ("shirt", 3), ("toptee", 1)):
        _write(tmp_path / f"fashionIQ_dataset/captions/cap.{name}.train.json", [
            {"candidate": f"{name}{i}", "target": f"{name}t{i}", "captions": [f" a{i} ", f"b{i} "]} for i in range(n)])
    shirt = load_benchmark("fashioniq", "train", tmp_path, "shirt")
    assert [q.qid for q in shirt.queries] == [FIQ_TRAIN_OFFSET + 2, FIQ_TRAIN_OFFSET + 3, FIQ_TRAIN_OFFSET + 4]
    assert shirt.queries[0].instruction == "a0 and b0"
    assert split_hash("fashioniq", "1000000") == hashlib.sha256(b"fiq:1000000").hexdigest()


def test_circo_submission_checks(tmp_path):
    rankings = {q: [str(1000 + i) for i in range(60)] for q in range(800)}
    references = {q: "5" for q in range(800)}
    payload = circo_submission(rankings, references, tmp_path / "s.json")
    assert len(payload["0"]) == 50 and payload["0"][0] == 1000
    references[0] = "1000"
    with pytest.raises(ValueError):
        circo_submission(rankings, references, tmp_path / "t.json")


def test_description_check_marks_echo_bad_only_without_skills(tmp_path, capsys):
    from skillcir.compose import generate_descriptions
    from skillcir.data import Query
    from skillcir.skillbank import empty_bank

    queries = [Query(qid=i, reference=f"r{i}", instruction=f"make it red {i}", targets=("t",)) for i in range(10)]

    class Client:
        def caption(self, system, image, instruction, key=None):
            return f"edited description: {instruction}"

    class Bench:
        name, split = "circo", "val"

        def image_path(self, reference):
            return reference

    seed = empty_bank("composer")
    generate_descriptions(Client(), Bench(), queries, seed, tmp_path / "seed.jsonl", workers=1)
    assert "[check] BAD descriptions rows=10 echo_of_instruction=10" in capsys.readouterr().out
    skilled = dict(seed, functions=["keep the colour"])
    generate_descriptions(Client(), Bench(), queries, skilled, tmp_path / "skilled.jsonl", workers=1)
    assert "[check] WARN descriptions rows=10 echo_of_instruction=10" in capsys.readouterr().out


def test_frozen_composer_bank_keeps_every_example_outside_the_learning_queries(tmp_path):
    from skillcir.compose import generate_descriptions
    from skillcir.data import Query

    systems = {}

    class Client:
        def caption(self, system, image, instruction, key=None):
            systems[key] = system
            return "edited description: a red car"

    class Bench:
        def __init__(self, split):
            self.name, self.split = "cirr", split

        def image_path(self, reference):
            return reference

    bank = {"role": "composer", "plan": "", "functions": [], "examples": [
        {"query_id": 7, "instruction": "a", "description": "b"},
        {"query_id": 8, "instruction": "c", "description": "d"}]}
    queries = [Query(qid=i, reference=f"r{i}", instruction=f"make it red {i}", targets=()) for i in (7, 9)]
    generate_descriptions(Client(), Bench("test"), queries, bank, tmp_path / "eval.jsonl", workers=1)
    assert all('Instruction: "a"' in s and 'Instruction: "c"' in s for s in systems.values())
    generate_descriptions(Client(), Bench("val"), queries, bank, tmp_path / "learn.jsonl", workers=1,
                          leave_one_out=True)
    assert 'Instruction: "a"' not in systems["cirr:val:7"] and 'Instruction: "c"' in systems["cirr:val:7"]
    assert 'Instruction: "a"' in systems["cirr:val:9"] and 'Instruction: "c"' in systems["cirr:val:9"]
