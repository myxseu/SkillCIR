from __future__ import annotations

from types import SimpleNamespace

import pytest

from skillcir.data import Query, hash_order
from skillcir.learn import (DEFAULT_MEASURES, Candidate, VerifierEvaluator, bank_signature, composer_example_pack,
                            exit_depth, make_bank, mean_measure, partial_order, query_measure, score_pools_until_k,
                            select, verifier_demo, verifier_example_pack)
from skillcir.verify import score_pools, verifier_order


def test_query_measure():
    assert query_measure(["a", "t", "b"], ["t"], "r@1") == 0.0
    assert query_measure(["a", "t", "b"], ["t"], "r@2") == 1.0
    assert query_measure(["a", "t"], ["t"], "map@5") == pytest.approx(0.5)
    assert query_measure(["t", "x", "u"], ["t", "u"], "map@5") == pytest.approx((1 + 2 / 3) / 2)
    with pytest.raises(ValueError):
        query_measure(["t"], ["t"], "ndcg@5")


def _fake_ranking(position: int) -> list[str]:
    position = max(0, min(19, position))
    others = [f"x{i}" for i in range(19)]
    return others[:position] + ["t"] + others[position:]


EFFECT = {"func1": 3, "func2": 2, "examples": -1, "plan": -2}


def _fake_rankings_of(chosen, qids=(0,)):
    names = {c.name for c in chosen}
    gain = sum(EFFECT.get(n, 0) for n in names)
    if "examples" in names and "func1" in names:
        gain += 2
    return {0: _fake_ranking(10 - gain)}


def test_select_follows_algorithm_1():
    candidates = ([Candidate("plan", "plan", "p")]
                  + [Candidate(f"func{i}", "function", f"f{i}") for i in range(1, 15)]
                  + [Candidate("examples", "examples", examples=({"query_id": "1", "text": "d"},))])
    result = select(candidates, _fake_rankings_of, {0: ["t"]}, [0], "map@20", "map@20", log=lambda _: None)
    order = [d["name"] for d in result["decisions"]]
    assert order == ["func1", "func2"] + [f"func{i}" for i in range(3, 15)] + ["examples", "plan"]
    by_name = {d["name"]: d for d in result["decisions"]}
    assert by_name["func1"]["accepted"] and by_name["func2"]["accepted"]
    assert all(not by_name[f"func{i}"]["accepted"] for i in range(3, 13))
    assert all(by_name[name].get("skipped") for name in ("func13", "func14", "examples", "plan"))
    assert result["accepted"] == ["func1", "func2"]
    assert result["stop_after_rejections"] == 10


def _two_query_rankings_of(effect):
    def rankings_of(chosen, qids):
        return {q: _fake_ranking(10 - sum(effect.get(c.name, {}).get(q, 0) for c in chosen)) for q in qids}
    return rankings_of


def test_plans_and_example_packs_count_towards_the_stop():
    candidates = ([Candidate("plan", "plan", "p"),
                   Candidate("examples", "examples", examples=({"query_id": "1", "text": "d"},))]
                  + [Candidate(f"func{i}", "function", f"f{i}") for i in range(1, 10)])
    result = select(candidates, _two_query_rankings_of({"func9": {1: 4}}), {0: ["t"], 1: ["t"]}, [0, 1],
                    "map@20", "map@20", ordering_qids=[0], log=lambda _: None)
    assert [d["name"] for d in result["decisions"]] == ["plan", "examples"] + [f"func{i}" for i in range(1, 10)]
    assert result["accepted"] == []
    assert [d["name"] for d in result["decisions"] if d.get("skipped")] == ["func9"]


def test_an_accepted_candidate_resets_the_rejection_count():
    candidates = ([Candidate(f"func{i}", "function", f"f{i}") for i in range(1, 10)]
                  + [Candidate("examples", "examples", examples=({"query_id": "1", "text": "d"},))]
                  + [Candidate(f"func{i}", "function", f"f{i}") for i in range(10, 19)]
                  + [Candidate("plan", "plan", "p")])
    result = select(candidates, _two_query_rankings_of({"examples": {1: 2}, "plan": {1: 4}}),
                    {0: ["t"], 1: ["t"]}, [0, 1], "map@20", "map@20", ordering_qids=[0], log=lambda _: None)
    assert result["accepted"] == ["examples", "plan"]
    assert not any(d.get("skipped") for d in result["decisions"])


def test_select_orders_on_the_ordering_queries_and_decides_on_all_selection_queries():
    effect = {"func_a": {0: 3, 1: -8}, "func_b": {0: 0, 1: 2}}
    calls = []

    def rankings_of(chosen, qids):
        calls.append(([c.name for c in chosen], list(qids)))
        return {q: _fake_ranking(10 - sum(effect[c.name][q] for c in chosen)) for q in qids}

    candidates = [Candidate("func_b", "function", "b"), Candidate("func_a", "function", "a")]
    targets = {0: ["t"], 1: ["t"]}
    result = select(candidates, rankings_of, targets, [0, 1], "map@20", "map@20", ordering_qids=[0],
                    log=lambda _: None)
    assert [d["name"] for d in result["decisions"]] == ["func_a", "func_b"]
    by_name = {d["name"]: d for d in result["decisions"]}
    assert by_name["func_a"]["accepted"] is False
    assert by_name["func_b"]["accepted"] is True
    assert (result["selection_queries"], result["ordering_queries"], result["ordering_query_ids"]) == (2, 1, [0])
    assert calls[0] == ([], [0, 1]) and [ids for _, ids in calls[1:3]] == [[0], [0]]
    with pytest.raises(ValueError):
        select(candidates, rankings_of, targets, [0, 1], "map@20", "map@20", ordering_qids=[5], log=lambda _: None)


def test_make_bank_keeps_acceptance_order_and_signature_is_content_based():
    a = make_bank("composer", "circo", "l14", [Candidate("func2", "function", "two"),
                                                Candidate("func1", "function", "one")])
    assert a["functions"] == ["two", "one"]
    b = make_bank("composer", "other", "b32", [Candidate("func2", "function", "two"),
                                                Candidate("func1", "function", "one")])
    assert bank_signature(a) == bank_signature(b)
    assert bank_signature(a) != bank_signature(make_bank("verifier", "circo", "l14", []))


def _query(qid: int, targets=("t",)) -> Query:
    return Query(qid=qid, reference=f"r{qid}", instruction=f"edit {qid}", targets=tuple(targets))


def test_composer_example_pack():
    queries = [_query(i) for i in range(6)]
    seed_positions = {0: 3, 1: 0, 2: 7, 3: 4, 4: 1, 5: 2}
    helpful = {1: 0, 3: 2, 4: 1, 5: 0}

    class Fake:
        def __init__(self):
            self.queries = queries
            self.targets = {q.qid: ["t"] for q in queries}

        def rankings(self, bank, chosen=None):
            examples = bank.get("examples") or []
            gain = helpful.get(examples[0]["query_id"], -1) if examples else 0
            return {q.qid: _fake_ranking(seed_positions[q.qid] - gain) for q in (chosen or queries)}

        def descriptions(self, bank):
            return {q.qid: f"seed description {q.qid}" for q in queries}

    bank_of = lambda chosen: make_bank("composer", "circo", "l14", chosen)
    pack, records = composer_example_pack(Fake(), bank_of, "map@20", log=lambda _: None)
    assert [r["query_id"] for r in records] == [3, 4, 5, 1, 0]
    assert [e["query_id"] for e in pack.examples] == [3, 4]
    assert pack.examples[0]["description"] == "seed description 3"


def test_composer_example_utility_is_measured_on_the_ordering_queries():
    queries = [_query(i) for i in range(6)]
    seed_positions = {0: 3, 1: 0, 2: 7, 3: 4, 4: 1, 5: 2}
    effect = {1: {0: 1, 2: 1}, 3: {0: -2, 2: -2, 4: 3, 5: 3}}
    seen = []

    class Fake:
        def __init__(self):
            self.queries = queries
            self.targets = {q.qid: ["t"] for q in queries}

        def rankings(self, bank, chosen=None):
            chosen = list(chosen) if chosen is not None else queries
            examples = bank.get("examples") or []
            gains = effect.get(examples[0]["query_id"], {}) if examples else {}
            if examples:
                seen.append(sorted(q.qid for q in chosen))
            return {q.qid: _fake_ranking(seed_positions[q.qid] - gains.get(q.qid, 0)) for q in chosen}

        def descriptions(self, bank):
            return {q.qid: f"seed description {q.qid}" for q in queries}

    bank_of = lambda chosen: make_bank("composer", "circo", "l14", chosen)
    pack, records = composer_example_pack(Fake(), bank_of, "map@20", log=lambda _: None, ordering_qids=[0, 2])
    assert seen and all(s == [0, 2] for s in seen)
    assert [e["query_id"] for e in pack.examples] == [1]
    assert [r["query_id"] for r in records] == [1, 5, 4, 0, 3]
    everywhere, _ = composer_example_pack(Fake(), bank_of, "map@20", log=lambda _: None)
    assert [e["query_id"] for e in everywhere.examples] == [3, 1]


def test_verifier_example_pack_and_demo_text():
    queries = [_query(i) for i in range(5)]
    pools = {q.qid: {"qid": q.qid, "targets": ["t"], "pool": [{"cid": "t"}, {"cid": "u"}]} for q in queries}
    scores = {0: [["t", 0.9], ["u", 0.1]],
              1: [["t", 0.4], ["u", 0.3]],
              2: [["t", 0.2], ["u", 0.8]],
              3: [["t", 0.99], ["u", 0.5]],
              4: [["t", 0.9], ["u", 0.0]]}

    class Fake:
        def __init__(self):
            self.pools = pools
            self.targets = {q: ["t"] for q in pools}

        def scores(self, bank, qids):
            return {q: {"qid": q, "scores": scores[q]} for q in qids}

    bank_of = lambda chosen: make_bank("verifier", "circo", "l14", chosen)
    pack, records = verifier_example_pack(Fake(), bank_of, "circo", queries, log=lambda _: None)
    ordered = [q.qid for q in hash_order("circo", queries) if q.qid in (0, 4)]
    assert [e["query_id"] for e in pack.examples] == ["3"] + [str(q) for q in ordered]
    assert pack.examples[0]["text"] == verifier_demo("edit 3")
    assert verifier_demo("x").startswith("Example — two-picture verification format:\n")
    assert len(records) == 3


def test_score_pools_leave_one_out(tmp_path):
    prompts = {}

    class Client:
        def yes_probability(self, prompt, images, key, image_mode, maxside):
            prompts[key] = prompt
            return 0.5

    bench = SimpleNamespace(name="circo", split="val", image_path=lambda name: f"/img/{name}.jpg")
    bank = make_bank("verifier", "circo", "l14", [
        Candidate("examples", "examples", examples=({"query_id": "7", "text": "DEMO7"},
                                                    {"query_id": "8", "text": "DEMO8"}))])
    pools = [{"qid": 7, "instruction": "a", "reference": "r", "pool": [{"cid": "c"}]},
             {"qid": 8, "instruction": "b", "reference": "r", "pool": [{"cid": "c"}]}]
    score_pools(Client(), bench, pools, bank, tmp_path / "s.jsonl", leave_one_out=True,
                query_workers=1, candidate_workers=1)
    assert "DEMO7" not in prompts["circo:val:7:c"] and "DEMO8" in prompts["circo:val:7:c"]
    assert "DEMO8" not in prompts["circo:val:8:c"] and "DEMO7" in prompts["circo:val:8:c"]
    prompts.clear()
    score_pools(Client(), bench, pools, bank, tmp_path / "t.jsonl", query_workers=1, candidate_workers=1)
    assert "DEMO7" in prompts["circo:val:7:c"] and "DEMO8" in prompts["circo:val:7:c"]


def test_mean_measure():
    rankings = {0: ["t"], 1: ["x", "t"]}
    assert mean_measure(rankings, {0: ["t"], 1: ["t"]}, "r@1", [0, 1]) == 50.0


def test_composer_orders_and_accepts_by_map50_and_verifier_by_the_official_measure():
    for benchmark, official in (("circo", "map@5"), ("cirr", "r@1"), ("fashioniq", "r@10")):
        assert DEFAULT_MEASURES[(benchmark, "composer")] == ("map@50", "map@50")
        assert DEFAULT_MEASURES[(benchmark, "verifier")] == (official, official)
    assert len(DEFAULT_MEASURES) == 6


def test_exit_depth():
    assert exit_depth("r@1", "r@1") == 1
    assert exit_depth("map@5", "map@5") == 5
    assert exit_depth("map@50", "r@10") == 50
    assert exit_depth("r@10", "mrr") is None


class _HashClient:
    def __init__(self):
        self.calls = 0

    def yes_probability(self, prompt, images, key, image_mode, maxside):
        import hashlib
        self.calls += 1
        value = int(hashlib.sha256(key.encode()).hexdigest()[:6], 16) % 50 / 50
        return 0.97 if key.endswith(":t0") and key.split(":")[2] in ("0", "3") else value


def _pools(n_queries=8, n_candidates=70):
    rows = []
    for q in range(n_queries):
        cids = [f"c{i:02d}" for i in range(n_candidates)]
        targets = ["t0"] + (["t1"] if q % 2 else [])
        cids[q * 7 % n_candidates] = "t0"
        if q % 2:
            cids[(q * 13 + 5) % n_candidates] = "t1"
        rows.append({"qid": q, "instruction": f"e{q}", "reference": f"r{q}", "targets": targets,
                     "pool": [{"cid": c} for c in cids]})
    return rows


@pytest.mark.parametrize("k", [1, 5, 10])
def test_early_exit_leaves_every_measure_up_to_k_unchanged(tmp_path, k):
    bench = SimpleNamespace(name="circo", split="val", image_path=lambda name: f"/img/{name}.jpg")
    bank = make_bank("verifier", "circo", "l14", [Candidate("func1", "function", "rule")])
    pools = _pools()
    full_client, cut_client = _HashClient(), _HashClient()
    full = score_pools(full_client, bench, pools, bank, tmp_path / "full.jsonl", leave_one_out=True,
                       query_workers=2, candidate_workers=4)
    cut = score_pools_until_k(cut_client, bench, pools, bank, tmp_path / "cut.jsonl", k,
                              image_mode="file", maxside=0, query_workers=2, candidate_workers=4)
    assert cut_client.calls < full_client.calls
    for row in pools:
        q, ids, targets = row["qid"], [c["cid"] for c in row["pool"]], row["targets"]
        exact, partial = verifier_order(full[q]), partial_order(cut[q], ids)
        assert sorted(partial) == sorted(ids)
        for key in [f"r@{d}" for d in range(1, k + 1)] + [f"map@{d}" for d in range(1, k + 1)]:
            assert query_measure(partial, targets, key) == query_measure(exact, targets, key), (q, key)
        if cut[q]["complete"]:
            assert partial == exact
    again = _HashClient()
    score_pools_until_k(again, bench, pools, bank, tmp_path / "cut.jsonl", k, image_mode="file", maxside=0,
                        query_workers=2, candidate_workers=4)
    assert again.calls == 0
    if not all(cut[r["qid"]]["complete"] for r in pools):
        rescored = _HashClient()
        score_pools(rescored, bench, pools, bank, tmp_path / "cut.jsonl", query_workers=2, candidate_workers=4)
        assert rescored.calls > 0


def test_verifier_evaluator_scores_the_initial_prompt_in_full(tmp_path):
    bench = SimpleNamespace(name="circo", split="val", image_path=lambda name: f"/img/{name}.jpg")
    pools = _pools(4, 40)
    client = _HashClient()
    evaluator = VerifierEvaluator(client, bench, pools, tmp_path, image_mode="file", maxside=0,
                                  query_workers=2, candidate_workers=4, exit_depth=1)
    seed = make_bank("verifier", "circo", "l14", [])
    evaluator.seed_signature = bank_signature(seed)
    evaluator.rankings(seed)
    assert client.calls == 4 * 40
    client.calls = 0
    evaluator.rankings(make_bank("verifier", "circo", "l14", [Candidate("func1", "function", "rule")]))
    assert 0 < client.calls < 4 * 40
