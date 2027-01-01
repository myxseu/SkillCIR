from __future__ import annotations

from pathlib import Path

from skillcir.constants import COMPOSER_INSTRUCTION_PREFIX, VERIFIER_TEMPLATE
from skillcir.skillbank import composer_system_prompt, verifier_bank_text

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_BANK = {"plan": "[PLAN]", "functions": ["[FUNCTION 1]", "[FUNCTION 2]"]}


def composer_template() -> str:
    bank = dict(PLACEHOLDER_BANK, examples=[
        {"query_id": -1, "instruction": "[INSTRUCTION]", "description": "[DESCRIPTION]"}])
    return ("=== system message ===\n" + composer_system_prompt(bank) + "\n"
            "=== user message ===\n[REFERENCE IMAGE]\n"
            + COMPOSER_INSTRUCTION_PREFIX + "[MODIFICATION]\n")


def verifier_template() -> str:
    bank = dict(PLACEHOLDER_BANK, examples=[{"query_id": -1, "text": "[EXAMPLE]"}])
    text = VERIFIER_TEMPLATE.format(relative_caption="[MODIFICATION]", skill_bank=verifier_bank_text(bank))
    return "=== user message ===\n[REFERENCE IMAGE] [CANDIDATE IMAGE]\n" + text


FILES = {
    "composer_target_description.txt": composer_template,
    "verifier_candidate_verification.txt": verifier_template,
}


def test_inference_prompt_files_match_the_constants():
    for name, render in FILES.items():
        assert (ROOT / "prompts" / name).read_text(encoding="utf-8") == render(), name


def test_inference_prompt_files_carry_the_paper_wording():
    composer = (ROOT / "prompts" / "composer_target_description.txt").read_text(encoding="utf-8")
    verifier = (ROOT / "prompts" / "verifier_candidate_verification.txt").read_text(encoding="utf-8")
    assert "You write a retrieval caption. You see the reference image; the target image is the reference" in composer
    assert composer.endswith("Edit instruction: [MODIFICATION]\n")
    assert "Picture1 is the reference image; Picture2 is the candidate image." in verifier
    assert "then output exactly one token: yes or no.\nAnswer:\n" in verifier


def test_prompts_folder_holds_the_two_inference_prompts():
    assert {p.name for p in (ROOT / "prompts").iterdir()} == set(FILES) | {"README.md"}
