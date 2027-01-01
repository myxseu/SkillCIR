from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillcir.compose import generate_descriptions
from skillcir.data import Query
from skillcir.learn import score_pools_until_k
from skillcir.skillbank import empty_bank, load_bank
from skillcir.verify import score_pools, verifier_order

ROOT = Path(__file__).resolve().parents[1]
DRESS = load_bank(ROOT / "skillbanks" / "l14" / "fashioniq_dress_verifier.json", "verifier")


class Bench:
    name, split = "fashioniq", "val"

    def image_path(self, name):
        return str(name)


class Client:
    def __init__(self, model="qwen3-vl-8b"):
        self.model, self.verified, self.captions = model, 0, 0

    def yes_probability(self, prompt, images, *, key, image_mode="file", maxside=0):
        self.verified += 1
        number = int(images[1][1:])
        skilled = DRESS["functions"][0] in prompt if DRESS["functions"] else len(prompt) > 2000
        return (number + 1) / 1000 if skilled else (500 - number) / 1000

    def caption(self, system, image, instruction, key=None):
        self.captions += 1
        return f"edited description: {self.model} {len(system)}"


def pool(size=200, qid=7, first=0, subset=()):
    return {"qid": qid, "reference": "ref", "instruction": "is longer", "targets": [f"c{first}"],
            "pool": [{"cid": f"c{i}"} for i in range(first, first + size)], "subset": list(subset)}


def score(path, bank, rows=None, client=None, **options):
    client = client or Client()
    scores = score_pools(client, Bench(), rows or [pool()], bank, path, **options)
    return client.verified, scores


def test_scores_of_another_skillbank_are_not_reused(tmp_path):
    path = tmp_path / "eval_scores.jsonl"
    calls, before = score(path, None)
    assert calls == 200 and verifier_order(before[7])[0] == "c0"
    calls, after = score(path, DRESS)
    assert calls == 200 and verifier_order(after[7])[0] == "c199"
    fresh = score(tmp_path / "fresh.jsonl", DRESS)[1]
    assert after == fresh
    assert [json.loads(line) for line in path.read_text().splitlines()] == [fresh[7]]


def test_same_settings_resume_without_new_requests(tmp_path):
    path = tmp_path / "eval_scores.jsonl"
    first = score(path, DRESS)[1]
    text = path.read_text()
    calls, second = score(path, DRESS)
    assert calls == 0 and second == first and path.read_text() == text
    calls, _ = score(path, DRESS, [pool(), pool(qid=8)])
    assert calls == 200
    reordered = pool()
    reordered["pool"].reverse()
    assert score(path, DRESS, [reordered])[0] == 0


@pytest.mark.parametrize("change", [
    dict(client=Client("another-model")), dict(rows=[pool(first=1)]), dict(image_mode="b64"), dict(maxside=512),
    dict(rows=[dict(pool(), instruction="is shorter")]), dict(rows=[dict(pool(), reference="other")]),
    dict(rows=[pool(subset=["c500"])], include_subset=True)])
def test_scores_follow_model_candidates_and_images(tmp_path, change):
    path = tmp_path / "eval_scores.jsonl"
    score(path, DRESS)
    assert score(path, DRESS, **change)[0] >= 200


def test_rows_without_a_key_are_scored_again(tmp_path):
    path = tmp_path / "eval_scores.jsonl"
    path.write_text(json.dumps({"qid": 7, "scores": [[f"c{i}", 0.5] for i in range(200)]}) + "\n")
    assert score(path, DRESS)[0] == 200


def test_replaced_rows_are_kept_aside_and_other_queries_stay(tmp_path):
    path = tmp_path / "eval_scores.jsonl"
    score(path, None, [pool(), pool(qid=8)])
    old = [json.loads(line) for line in path.read_text().splitlines()]
    score(path, DRESS, [pool()])
    rows = {json.loads(line)["qid"]: json.loads(line) for line in path.read_text().splitlines()}
    assert set(rows) == {7, 8} and rows[8] in old and rows[7] not in old
    aside = [json.loads(line) for line in (tmp_path / "eval_scores.stale.jsonl").read_text().splitlines()]
    assert aside == [row for row in old if row["qid"] == 7]
    assert score(path, None, [pool(), pool(qid=8)])[0] == 200


def test_early_exit_scores_follow_the_settings(tmp_path):
    path = tmp_path / "bank.jsonl"
    options = dict(image_mode="file", maxside=0, query_workers=1, candidate_workers=4)
    client = Client()
    score_pools_until_k(client, Bench(), [pool()], DRESS, path, 10, **options)
    calls = client.verified
    assert calls > 0
    score_pools_until_k(client, Bench(), [pool()], DRESS, path, 10, **options)
    assert client.verified == calls
    score_pools_until_k(client, Bench(), [pool()], DRESS, path, 10, **dict(options, maxside=512))
    assert client.verified == 2 * calls


def test_descriptions_follow_skillbank_and_model(tmp_path):
    path = tmp_path / "eval_descriptions.jsonl"
    queries = [Query(qid=i, reference=f"r{i}", instruction="is longer", targets=()) for i in range(3)]
    skilled = dict(empty_bank("composer"), functions=["Keep the colour."])
    client = Client()

    def describe(bank, chosen=client):
        return generate_descriptions(chosen, Bench(), queries, bank, path, workers=1)

    plain = describe(None)
    assert client.captions == 3 and describe(None) == plain and client.captions == 3
    changed = describe(skilled)
    assert client.captions == 6 and changed != plain
    other = Client("another-model")
    assert describe(skilled, other) != changed and other.captions == 3
