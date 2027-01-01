from __future__ import annotations

import ast
import io
import json
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillcir import cli, teacher as teacher_module
from skillcir.data import Query
from skillcir.learn import bank_signature, composer_example_pack, make_bank, verifier_demo, verifier_example_pack
from skillcir.skillbank import empty_bank
from skillcir.stage1 import (CANDIDATES_SCHEMA, allowance_material, composer_stage1, contrasts, induce_composer,
                             tightening_candidates, trajectory, verifier_stage1)
from skillcir.stage1_cluster import (ask_array, combine, complete_link_partition, consensus_module, parse_names,
                                     partition_intersection)
from skillcir.stage1_prompts import CIRCO_FACT, PLAN_PRE, RATIONALE
from skillcir.teacher import TeacherClient, image_part, text_part

ROOT = Path(__file__).resolve().parents[1]


class _Response:
    def __init__(self, status: int, message: dict | None = None) -> None:
        self.status_code = status
        self.text = json.dumps(message or {})
        self._message = message

    def json(self):
        return {"choices": [{"message": self._message}]}


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.payloads = []

    def post(self, url, json, headers, timeout):
        if not self.responses:
            raise AssertionError("unexpected request")
        self.payloads.append((url, json, headers))
        return self.responses.pop(0)


def _teacher(tmp_path, session, **kwargs):
    return TeacherClient("http://teacher.test/v1", "teacher-model", "SKILLCIR_TEST_TEACHER_KEY",
                         tmp_path / "teacher.jsonl", session=session, **kwargs)


def test_teacher_sends_once_and_resumes_from_its_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLCIR_TEST_TEACHER_KEY", "secret")
    session = _Session([_Response(200, {"content": " hello "})])
    client = _teacher(tmp_path, session)
    assert client.complete("prompt", key="a", max_tokens=10, options={"enable_thinking": False}) == "hello"
    url, payload, headers = session.payloads[0]
    assert url == "http://teacher.test/v1/chat/completions"
    assert payload == {"model": "teacher-model", "messages": [{"role": "user", "content": "prompt"}],
                       "temperature": 0.0, "max_tokens": 10, "enable_thinking": False}
    assert headers["Authorization"] == "Bearer secret"
    again = _teacher(tmp_path, _Session([]))
    assert again.complete("prompt", key="a", max_tokens=10, options={"enable_thinking": False}) == "hello"
    assert again.stats == {"requests": 0, "cache_hits": 1, "retries": 0}
    with pytest.raises(AssertionError):
        again.complete("prompt", key="b", max_tokens=10, options={"enable_thinking": False})


def test_teacher_cache_drops_a_torn_last_line_and_rejects_damage_elsewhere(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLCIR_TEST_TEACHER_KEY", "secret")
    _teacher(tmp_path, _Session([_Response(200, {"content": "one"})])).complete("p", key="a", max_tokens=5)
    path = tmp_path / "teacher.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "b", "requ')
    client = _teacher(tmp_path, _Session([]))
    assert client.complete("p", key="a", max_tokens=5) == "one"
    assert path.read_text(encoding="utf-8").count("\n") == 1
    path.write_text('{"broken\n' + path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):
        _teacher(tmp_path, _Session([]))


def test_teacher_refuses_without_endpoint_or_key_and_retries_only_transient_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("SKILLCIR_TEST_TEACHER_KEY", raising=False)
    with pytest.raises(SystemExit):
        _teacher(tmp_path, _Session([])).complete("p", key="a", max_tokens=5)
    with pytest.raises(SystemExit):
        TeacherClient("", "m", "SKILLCIR_TEST_TEACHER_KEY", tmp_path / "c.jsonl").complete("p", key="a",
                                                                                         max_tokens=5)
    monkeypatch.setenv("SKILLCIR_TEST_TEACHER_KEY", "secret")
    monkeypatch.setattr(teacher_module.time, "sleep", lambda seconds: None)
    session = _Session([_Response(500), _Response(429), _Response(200, {"content": "", "reasoning_content": "r"})])
    client = _teacher(tmp_path, session)
    assert client.complete("p", key="a", max_tokens=5, reasoning_fallback=True) == "r"
    assert client.stats["retries"] == 2 and len(session.payloads) == 3
    session = _Session([_Response(400)])
    with pytest.raises(RuntimeError):
        _teacher(tmp_path, session).complete("q", key="b", max_tokens=5)
    assert len(session.payloads) == 1


def test_teacher_encodes_images_as_sent(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv("SKILLCIR_TEST_TEACHER_KEY", "secret")
    path = tmp_path / "big.png"
    Image.new("RGB", (1600, 800), (10, 20, 30)).save(path)
    session = _Session([_Response(200, {"content": "ok"}), _Response(200, {"content": "ok"})])
    client = _teacher(tmp_path, session)
    client.complete([text_part("look"), image_part(path)], key="raw", max_tokens=5)
    client.complete([image_part(path, 768, 90), text_part("look")], key="small", max_tokens=5)
    raw = session.payloads[0][1]["messages"][0]["content"]
    small = session.payloads[1][1]["messages"][0]["content"]
    assert raw[0] == {"type": "text", "text": "look"}
    assert raw[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert small[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    import base64

    encoded = small[0]["image_url"]["url"].split(",", 1)[1]
    assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (768, 384)


def test_partitions():
    matrix = [[1.0, 0.8, 0.2], [0.8, 1.0, 0.6], [0.2, 0.6, 1.0]]
    assert complete_link_partition(matrix, 0.6) == [[1, 2], [3]]
    assert complete_link_partition(matrix, 1.0) == [[1], [2], [3]]
    assert partition_intersection([[[1, 2], [3]], [[1], [2, 3]]], 3) == [[1], [2], [3]]
    assert partition_intersection([[[1, 2, 3]], [[1, 2], [3]]], 3) == [[1, 2], [3]]
    with pytest.raises(ValueError):
        partition_intersection([[[1, 2]]], 3)


def test_ask_array_retries_with_numbered_keys():
    keys = []

    def ask(prompt, key, max_tokens):
        keys.append(key)
        return "no json here" if len(keys) < 3 else '[{"x": 1}]'

    value, array, errors = ask_array(ask, "p", "k", 100, lambda a: a[0]["x"])
    assert value == 1 and keys == ["k:attempt01", "k:attempt02", "k:attempt03"] and len(errors) == 2
    with pytest.raises(RuntimeError):
        ask_array(lambda p, k, m: "[]", "p", "z", 100, lambda a: parse_names(a, 1))


def _rows(texts):
    return [{"query_id": str(10 + i), "rule": text} for i, text in enumerate(texts)]


def test_consensus_grouping_follows_proposals_repairs_audits_and_naming():
    rows = _rows(["allow A", "allow A again", "allow B", "allow C"])
    asked = []

    def ask(prompt, key, max_tokens):
        asked.append((key, max_tokens, prompt))
        if key.endswith(":naming:attempt01"):
            return json.dumps([{"cluster_id": f"C{i:02d}", "rule": f"principle {i}"} for i in range(1, 5)])
        if ":repair:" in key:
            return json.dumps([{"source": 4, "assignment": "N01", "reason": "new"}])
        if ":audit" in key:
            split = key.startswith("allowance:repeat02:audit01")
            return json.dumps([
                {"cluster_id": "C01", "decision": "split" if split else "keep",
                 "groups": [[1], [2]] if split else [[1, 2]], "reason": ""},
                {"cluster_id": "C02", "decision": "keep", "groups": [[3]], "reason": ""},
                {"cluster_id": "C03", "decision": "keep", "groups": [[4]], "reason": ""}])
        if key.startswith("allowance:repeat01:proposal02"):
            return 'text [{"rule": "A", "members": [1, 2]}, {"rule": "B", "members": ["3"]}] text'
        return json.dumps([{"rule": "A", "members": [2, 1]}, {"rule": "B", "members": [3]},
                           {"rule": "C", "members": [4]}])

    candidates, record = consensus_module("allowance", rows, ask, "allowance", log=lambda _: None)
    keys = [key for key, _, _ in asked]
    assert keys[0] == "allowance:repeat01:proposal01:attempt01"
    assert "allowance:repeat01:proposal02:repair:attempt01" in keys
    assert sum(":proposal" in k and ":repair" not in k for k in keys) == 10 and sum(":audit" in k for k in keys) == 6
    assert {m for k, m, _ in asked if ":proposal" in k and ":repair" not in k} == {8000}
    assert {m for k, m, _ in asked if ":audit" in k} == {10000}
    first = asked[0][2]
    assert first.startswith("Below are 4 short corrective considerations") and first.endswith("4. allow C")
    assert record["repeats"][0]["provisional"] == [[1, 2], [3], [4]]
    assert record["repeats"][1]["audited"] == [[1], [2], [3], [4]]
    assert record["groups"] == [[1], [2], [3], [4]]
    assert [c["rule"] for c in candidates] == ["principle 1", "principle 2", "principle 3", "principle 4"]
    assert candidates[0] == {"rule": "principle 1", "count": 1, "members": ["10"], "source_numbers": [1],
                             "source_rules": ["allow A"], "polarity": "allowance"}


def test_combine_orders_by_size_then_polarity():
    allowance = [{"rule": "a", "count": 1, "polarity": "allowance", "source_numbers": [2]},
                 {"rule": "b", "count": 2, "polarity": "allowance", "source_numbers": [1]}]
    loose = [{"rule": "t", "count": 1, "polarity": "tightening", "source_numbers": [1]}]
    assert [c["rule"] for c in combine(allowance, loose)] == ["b", "a", "t"]
    assert [c["rule"] for c in combine(loose, allowance)] == ["b", "a", "t"]


def test_material_selection_rules():
    failures = [{"qid": 1, "gt_cid": "a", "p_gt": 0.4, "ng_cid": "x", "p_ng": 0.9},
                {"qid": 1, "gt_cid": "b", "p_gt": 0.1, "ng_cid": "x", "p_ng": 0.9},
                {"qid": 2, "gt_cid": "c", "p_gt": 0.7, "ng_cid": "y", "p_ng": 0.8},
                {"qid": 3, "gt_cid": "d", "p_gt": 0.2, "ng_cid": "z", "p_ng": 0.3}]
    eligible, chosen = allowance_material(failures)
    assert len(eligible) == 3 and [(r["qid"], r["gt_cid"]) for r in chosen] == [(1, "b"), (3, "d")]
    assert [(r["qid"], r["ng_cid"]) for r in tightening_candidates(failures)] == [(1, "x"), (2, "y")]


def test_trajectory_keeps_the_seed_unless_a_sample_ranks_better():
    query = Query(qid=5, reference="r", instruction="edit", targets=("t",))
    kept = trajectory(query, "seed", ["s1", "s2"], [(3.0, 0), (3.0, 0), (4.0, 1)])
    assert kept["final_cap"] == "seed" and kept["r_best"] == 3.0 and not kept["success"]
    better = trajectory(query, "seed", ["s1", "s2"], [(3.0, 0), (5.0, 0), (1.0, 0)])
    assert better["final_cap"] == "s2" and better["success"] and better["cand_scored"][0] == [1.0, 0, "s2"]
    rows = [{"instr": "i", "cand_scored": [[0, 0, "b"], [20, 0, "w1"], [25, 0, "w2"], [30, 0, "w3"]]},
            {"instr": "j", "cand_scored": [[0, 0, "b"], [10, 0, "w1"], [12, 0, "w2"], [14, 0, "w3"]]},
            {"instr": "k", "cand_scored": [[0, 0, "b"], [20, 0, "b"], [25, 0, "b "], [30, 0, "w"]]}]
    assert contrasts(rows, 15) == [{"instr": "i", "best": "b", "worst": ["w1", "w2", "w3"], "gap": 20}]


class _ComposerClient:
    model = "fake-mllm"

    def __init__(self):
        self.samples = 0
        self.captions = 0

    def caption(self, system, image, instruction, *, key):
        self.captions += 1
        return f"edited description: seed {key.rsplit(':', 1)[1]}"

    def sample_captions(self, system, image, instruction, *, key, n, temperature, seed):
        self.samples += 1
        assert (n, temperature, seed) == (8, 1.2, 0)
        return [f"edited description: sample {i} of {key.split(':')[2]}" for i in range(n)]


class _Ranker:
    def __init__(self):
        self.ranked = []

    def rewards(self, query, texts):
        self.ranked.append(query.qid)
        return [(float(query.qid), 0)] + [(float(5 * i), 0) for i in range(len(texts) - 1)]


class _ComposerTeacher:
    model = "fake-teacher"

    def __init__(self, conflict=7, plan_steps=3):
        self.calls = []
        self.conflict = conflict
        self.plan_steps = plan_steps

    def complete(self, content, *, key, max_tokens, options=None, reasoning_fallback=False):
        self.calls.append((key, content, max_tokens, options))
        if key.startswith("composer-target-check:"):
            return "verdict: no" if key.endswith(":2") else "Verdict: yes"
        stage = key.rsplit(":", 1)[1]
        if stage.startswith("map"):
            return "(a) shared failures\n(b) why best\nrules:\n1. alpha\n2. beta"
        if stage == "reduce":
            return "\n".join(f"{i}. merged {i}" for i in range(1, 9))
        if stage == "conflict":
            return "\n".join(f"{i}) clean {i}" for i in range(1, self.conflict + 1))
        if stage == "rule_count":
            return "\n".join(f"{i}. repaired {i}" for i in range(1, 7))
        if stage == "plan":
            return "\n".join(f"step {i}: do {i}" for i in range(1, self.plan_steps + 1))
        if stage == "plan_steps":
            return "step 1: first\nstep 2: second\nstep 3: third"
        raise AssertionError(key)


def _bench(name="circo"):
    return SimpleNamespace(name=name, split="val", image_path=lambda image: Path(f"/images/{image}.jpg"))


def test_composer_stage1_samples_checks_ranks_and_induces(tmp_path):
    queries = [Query(qid=i, reference=f"r{i}", instruction=f"edit {i}", targets=(f"t{i}",)) for i in range(5)]
    client, ranker, teacher = _ComposerClient(), _Ranker(), _ComposerTeacher()
    spec = composer_stage1(client, teacher, ranker, _bench(), queries, dataset="circo", backbone="l14",
                           workdir=tmp_path, workers=2, teacher_workers=2, log=lambda _: None)
    assert spec["schema"] == CANDIDATES_SCHEMA and spec["role"] == "composer" and spec["backbone"] == "l14"
    assert spec["functions"] == [f"clean {i}" for i in range(1, 8)]
    assert spec["plan"] == PLAN_PRE + "\nstep 1: do 1\nstep 2: do 2\nstep 3: do 3"
    assert [e["query_id"] for e in spec["examples"]] == [0, 1, 3, 4]
    assert spec["examples"][1] == {"query_id": 1, "instruction": "edit 1", "description": "seed 1", "r0": 1.0}
    assert sorted(ranker.ranked) == [0, 1, 3, 4]
    maps = [c for c in teacher.calls if c[0].endswith(":map000")]
    assert len(maps) == 1 and maps[0][2] == 3500 and maps[0][3] == {"enable_thinking": False}
    assert "vit-l/14" in maps[0][1] and "vit-b/32" not in maps[0][1] and CIRCO_FACT in maps[0][1]
    assert "- Instruction: edit 1\n    Best: sample 0 of 1\n    Worst: sample 5 of 1" in maps[0][1]
    checks = [c for c in teacher.calls if c[0].startswith("composer-target-check:")]
    assert len(checks) == 5 and checks[0][2] == 60 and checks[0][1][1]["maxside"] is None
    shared = tmp_path / "stage1_composer"
    assert (shared / "samples.jsonl").exists() and (shared / "target_checks.jsonl").exists()
    assert (shared / "l14" / "trajectories.jsonl").exists() and (shared / "l14" / "induction.json").exists()
    assert (tmp_path / "composer_evals" / f"{bank_signature(empty_bank('composer'))}.jsonl").exists()
    other = composer_stage1(client, _ComposerTeacher(), _Ranker(), _bench(), queries, dataset="circo",
                            backbone="b32", workdir=tmp_path, workers=2, teacher_workers=2, log=lambda _: None)
    assert client.samples == 5 and client.captions == 5
    assert (shared / "b32" / "trajectories.jsonl").exists() and other["backbone"] == "b32"


def test_composer_induction_repairs_rule_count_and_plan_steps():
    items = [{"instr": f"i{n}", "best": "b", "worst": ["w1", "w2"], "gap": 20} for n in range(13)]
    teacher = _ComposerTeacher(conflict=3, plan_steps=1)
    induced = induce_composer(teacher, items, "cirr", "b32", "t", 12, 4, lambda _: None)
    keys = [c[0] for c in teacher.calls]
    assert sorted(k for k in keys if ":map" in k) == ["t:map000", "t:map001"]
    assert "t:rule_count" in keys and "t:plan_steps" in keys
    assert induced["functions"] == [f"repaired {i}" for i in range(1, 7)]
    assert induced["plan"].endswith("step 3: third")
    assert all(CIRCO_FACT not in str(c[1]) for c in teacher.calls)

    class Broken(_ComposerTeacher):
        def complete(self, content, *, key, max_tokens, options=None, reasoning_fallback=False):
            if key.endswith(":rule_count"):
                return "1. only"
            return super().complete(content, key=key, max_tokens=max_tokens, options=options)

    with pytest.raises(RuntimeError):
        induce_composer(Broken(conflict=3), items[:1], "cirr", "b32", "v", 12, 1, lambda _: None)


class _VerifierClient:
    model = "fake-verifier"
    p = {(0, "c1"): 0.9, (0, "t0"): 0.3, (0, "c2"): 0.1, (1, "t1"): 0.95, (1, "c3"): 0.2,
         (2, "c4"): 0.6, (2, "t2"): 0.2, (3, "c5"): 0.5, (3, "c6"): 0.4}

    def __init__(self):
        self.rationales = []

    def yes_probability(self, prompt, images, *, key, image_mode, maxside):
        _, _, qid, cid = key.split(":")
        return self.p[(int(qid), cid)]

    def rationale(self, prompt, images, answer, follow_up, *, key, image_mode="file", maxside=0, max_tokens=200):
        self.rationales.append((key, answer, follow_up, [str(i) for i in images]))
        return f"why {key}"


class _VerifierTeacher:
    model = "fake-teacher"

    def __init__(self):
        self.calls = []

    def complete(self, content, *, key, max_tokens, options=None, reasoning_fallback=False):
        self.calls.append((key, content, max_tokens, options, reasoning_fallback))
        if key.startswith("verifier-target-check:"):
            return "Verdict: no\nReason: wrong" if key.split(":")[3] == "2" else "Verdict: yes\nReason: fits"
        if key.startswith("verifier-candidate-check:"):
            return "Verdict: no\nReason: misses the edit"
        if key.startswith(("verifier-allowance:", "verifier-tightening:")):
            side = key.split(":")[0].split("-")[1]
            return f'"When {side} applies, weigh it."'
        if key.startswith("verifier-grouping:"):
            module = key.split(":")[3]
            if ":naming:" in key:
                return json.dumps([{"cluster_id": "C01", "rule": f"named {module}"}])
            if ":audit" in key:
                return json.dumps([{"cluster_id": "C01", "decision": "keep", "groups": [[1]], "reason": "one"}])
            return json.dumps([{"rule": "merged", "members": [1]}])
        if key.startswith("verifier-plan:"):
            return "step 1: compare\nstep 2: judge\n"
        raise AssertionError(key)


def _verifier_inputs():
    queries = [Query(qid=i, reference=f"r{i}", instruction=f"edit {i}", targets=(f"t{i}",)) for i in range(4)]
    pools = {0: ["c1", "t0", "c2"], 1: ["t1", "c3"], 2: ["c4", "t2"], 3: ["c5", "c6"]}
    rows = [{"qid": q.qid, "reference": q.reference, "instruction": q.instruction, "targets": list(q.targets),
             "pool": [{"cid": c} for c in pools[q.qid]]} for q in queries]
    return queries, rows


def test_verifier_stage1_builds_trajectories_material_and_candidates(tmp_path):
    queries, pools = _verifier_inputs()
    client, teacher = _VerifierClient(), _VerifierTeacher()
    spec = verifier_stage1(client, teacher, _bench(), pools, queries, dataset="circo", backbone="l14",
                           workdir=tmp_path, query_workers=2, candidate_workers=2,
                           teacher_workers=2, log=lambda _: None)
    out = tmp_path / "stage1_verifier"
    failures = [json.loads(line) for line in (out / "failures.jsonl").read_text().splitlines()]
    assert [(f["qid"], f["gt_cid"], f["ng_cid"], f["R_gt"]) for f in failures] == [(0, "t0", "c1", 2)]
    assert spec["stage1"]["counts"]["dropped_check"] == 1 and spec["stage1"]["successes"] == 1
    target_checks = [c for c in teacher.calls if c[0].startswith("verifier-target-check:")]
    assert len(target_checks) == 3 and target_checks[0][2] == 1500 and target_checks[0][4] is True
    assert target_checks[0][1][1]["maxside"] == 768 and target_checks[0][1][1]["quality"] == 90
    rules = [c for c in teacher.calls if c[0].endswith(":rule")]
    assert len(rules) == 2 and {c[3]["chat_template_kwargs"]["enable_thinking"] for c in rules} == {False}
    assert rules[0][1][1]["quality"] == 88 and rules[0][2] == 2000
    answers = {key.split(":")[3]: (answer, follow_up) for key, answer, follow_up, _ in client.rationales}
    assert answers["t0"][0] == "no" and "p(yes)=0.30" in answers["t0"][1] and answers["c1"][0] == "yes"
    assert answers["t0"][1] == RATIONALE.format(ans="no", p=0.3)
    assert spec["functions"] == ["named allowance", "named tightening"]
    assert spec["plan"] == "step 1: compare\nstep 2: judge"
    assert spec["examples"] == [{"query_id": "1", "text": verifier_demo("edit 1"), "p_target": 0.95}]
    assert (tmp_path / "verifier_evals" / f"{bank_signature(empty_bank('verifier'))}.jsonl").exists()
    again = _VerifierTeacher()
    verifier_stage1(_VerifierClient(), again, _bench(), pools, queries, dataset="circo", backbone="l14",
                    workdir=tmp_path, query_workers=2, candidate_workers=2,
                    teacher_workers=2, log=lambda _: None)
    assert not any(c[0].startswith(("verifier-target-check:", "verifier-candidate-check:", "verifier-allowance:",
                                    "verifier-tightening:")) for c in again.calls)


def test_learn_takes_examples_from_stage1_candidates():
    queries = [Query(qid=i, reference=f"r{i}", instruction=f"edit {i}", targets=("t",)) for i in range(4)]

    class Evaluator:
        def __init__(self):
            self.queries = queries
            self.targets = {q.qid: ["t"] for q in queries}

        def rankings(self, bank, chosen=None):
            examples = bank.get("examples") or []
            position = 5 - (3 if examples and examples[0]["query_id"] == 2 else 0)
            others = [f"x{i}" for i in range(9)]
            return {q.qid: others[:position] + ["t"] + others[position:] for q in (chosen or queries)}

        def descriptions(self, bank):
            raise AssertionError("Stage-1 examples need no seed descriptions")

    provided = [{"query_id": 3, "instruction": "edit 3", "description": "d3", "r0": 0.0},
                {"query_id": 2, "instruction": "edit 2", "description": "d2", "r0": 1.0}]
    bank_of = lambda chosen: make_bank("composer", "circo", "l14", chosen)
    pack, records = composer_example_pack(Evaluator(), bank_of, "map@20", log=lambda _: None, provided=provided)
    assert [e["query_id"] for e in pack.examples] == [2] and pack.examples[0]["description"] == "d2"
    assert [r["query_id"] for r in records] == [2, 3]
    demos = [{"query_id": str(i), "text": f"demo {i}", "p_target": 1.0} for i in range(4)]
    pack, records = verifier_example_pack(None, None, "circo", [], lambda _: None, provided=demos)
    assert [e["query_id"] for e in pack.examples] == ["0", "1", "2"]
    assert [r["in_pack"] for r in records] == [True, True, True, False]


def test_learning_pools_are_rebuilt_only_for_their_identity(tmp_path, monkeypatch):
    built = []

    def fake_build(bench, queries, descriptions, *, backbone, checkpoint, output, device, verify_checkpoint):
        built.append(backbone)
        rows = [{"qid": q.qid, "targets": list(q.targets), "pool": []} for q in queries]
        Path(output).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return rows

    monkeypatch.setattr(cli, "build_pools", fake_build)
    monkeypatch.setattr(cli, "generate_descriptions", lambda *a, **k: {})
    queries = [Query(qid=i, reference="r", instruction="e", targets=("t",)) for i in range(3)]
    bench = SimpleNamespace(name="circo", split="val", category="all")
    args = SimpleNamespace(backbone="l14", clip_checkpoint="", device="cpu", no_verify_checkpoint=True, model="m")
    assert len(cli._learning_pools(args, bench, queries[:2], None, None, 1, tmp_path)) == 2
    assert len(cli._learning_pools(args, bench, queries[:2], None, None, 1, tmp_path)) == 2
    assert len(cli._learning_pools(args, bench, queries, None, None, 1, tmp_path)) == 3
    assert built == ["l14", "l14"]
    other = SimpleNamespace(**dict(vars(args), model="n"))
    assert len(cli._learning_pools(other, bench, queries, None, None, 1, tmp_path)) == 3
    assert len(cli._learning_pools(args, bench, queries, None, None, 1, tmp_path)) == 3
    assert built == ["l14"] * 4
    (tmp_path / "verifier_evals").mkdir()
    with pytest.raises(SystemExit):
        cli._learning_pools(SimpleNamespace(**dict(vars(args), backbone="b32")), bench, queries, None, None, 1,
                            tmp_path)


def test_stage1_command_line():
    args = cli.build_parser().parse_args(["stage1", "--role", "verifier", "--benchmark", "cirr", "--backbone", "l14",
                                          "--data-root", "DATA", "--workdir", "W"])
    assert args.func is cli.stage1
    assert (args.teacher_model, args.teacher_key_env, args.teacher_url) == ("qwen3.7-plus", "TEACHER_API_KEY", "")
    assert (args.samples, args.temperature, args.sample_seed) == (8, 1.2, 0)


def test_release_code_has_no_comments_or_docstrings():
    files = sorted((ROOT / "src" / "skillcir").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    for path in files:
        source = path.read_text(encoding="utf-8")
        comments = [t for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type == tokenize.COMMENT]
        assert not comments, (path, comments[:1])
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert ast.get_docstring(node) is None, (path, getattr(node, "name", "module"))


def test_stage1_command_writes_the_candidates_file(tmp_path, monkeypatch):
    import skillcir.stage1 as stage1_module

    queries = [Query(qid=i, reference=f"r{i}", instruction=f"e{i}", targets=(f"t{i}",), pairid=100 + i)
               for i in range(600)]
    bench = SimpleNamespace(name="cirr", split="val", queries=queries, category="all")
    calls = {}
    monkeypatch.setattr(cli, "load_benchmark", lambda *a, **k: bench)
    monkeypatch.setattr(cli, "_client", lambda args, inflight: SimpleNamespace(endpoints=["a", "b"], model="m"))
    monkeypatch.setattr(cli, "_learning_pools", lambda args, b, learning, bank, client, workers, workdir: [
        {"qid": q.qid} for q in learning])
    monkeypatch.setattr(stage1_module, "GalleryRanker", lambda *a, **k: "ranker")

    def fake_role(role):
        def run(*args, **kwargs):
            calls[role] = (args, kwargs)
            return {"schema": CANDIDATES_SCHEMA, "role": role, "plan": "p", "functions": ["f"], "examples": []}
        return run

    monkeypatch.setattr(stage1_module, "composer_stage1", fake_role("composer"))
    monkeypatch.setattr(stage1_module, "verifier_stage1", fake_role("verifier"))
    base = ["stage1", "--benchmark", "cirr", "--backbone", "l14", "--data-root", "D", "--workdir", str(tmp_path)]
    cli.stage1(cli.build_parser().parse_args(base + ["--role", "composer"]))
    args, kwargs = calls["composer"]
    assert [q.qid for q in args[4]] == list(range(500)) and args[2] == "ranker"
    assert kwargs["samples"] == 8 and kwargs["temperature"] == 1.2 and kwargs["seed"] == 0
    assert json.loads((tmp_path / "composer_candidates.json").read_text())["role"] == "composer"
    cli.stage1(cli.build_parser().parse_args(base + ["--role", "verifier", "--image-mode", "b64", "--maxside", "512"]))
    args, kwargs = calls["verifier"]
    assert len(args[4]) == 200 and len(args[3]) == 200
    assert "clustering" not in kwargs and kwargs["image_mode"] == "b64" and kwargs["maxside"] == 512
    assert kwargs["candidate_workers"] == 16
    assert json.loads((tmp_path / "verifier_candidates.json").read_text())["functions"] == ["f"]
