from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Sequence

from . import stage1_prompts
from .compose import Progress, generate_descriptions, parse_caption
from .constants import COMPOSER_SEED, REFERENCE_EXCLUSION_SCORE
from .data import Benchmark, Query, hash_order
from .io import append_jsonl, read_jsonl, sha256_file, write_json, write_jsonl
from .learn import (COMPOSER_EXAMPLE_CANDIDATES, COMPOSER_EXAMPLE_MAX_RANK, VERIFIER_EXAMPLE_PACK, bank_signature,
                    verifier_demo)
from .mllm import MLLMClient
from .skillbank import empty_bank
from .stage1_cluster import combine, consensus_module
from .stage1_prompts import (ALLOWANCE_CASE, CIRCO_FACT, CLEAN_ASK, CLIP_LABELS, CONFLICT, CONTRAST_MAP,
                             CONTRAST_RED, FACT_CHECK_CANDIDATE, FACT_CHECK_CANDIDATE_LABEL,
                             FACT_CHECK_REFERENCE_LABEL, FACT_CHECK_TARGET, MECH, PLAN_FROM_FUNC, PLAN_PRE,
                             PLAN_STEP_REPAIR, RATIONALE, RULE_ASK, RULE_COUNT_REPAIR, TARGET_CHECK,
                             TIGHTEN_CLEAN_ASK, TIGHTEN_RULE_ASK, TIGHTENING_CASE, VERIFIER_PLAN)
from .teacher import TeacherClient, image_part, text_part
from .verify import score_pools, verifier_order, verifier_prompt

CANDIDATES_SCHEMA = "skillcir-candidates-v1"
COMPOSER_SAMPLES = 8
COMPOSER_TEMPERATURE = 1.2
CONTRAST_GAP = 15
CONTRAST_CHUNK = 12
MISS_DEPTH = 100
FACT_CHECK_MAXSIDE = 768
FACT_CHECK_QUALITY = 90
INDUCTION_QUALITY = 88
COMPOSER_TEACHER_OPTIONS = {"enable_thinking": False}
VERIFIER_TEACHER_OPTIONS = {"chat_template_kwargs": {"enable_thinking": False}}
NUMBERED = r"^(\d+[.)]|-|\*)\s+"
PROMPTS = {name: value for name, value in vars(stage1_prompts).items() if name.isupper()}


def identity(*values: Any) -> str:
    return hashlib.sha256(json.dumps([PROMPTS, *values], sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def resumable(items: Sequence[Any], ident: Callable[[Any], str], work: Callable[[Any], dict[str, Any]],
              path: str | Path, label: str, workers: int) -> list[dict[str, Any]]:
    path = Path(path)
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for row in read_jsonl(path):
            done[row["id"]] = row
    wanted = [ident(item) for item in items]
    todo = [(key, item) for key, item in zip(wanted, items) if key not in done]
    progress = Progress(label, len(items), len(items) - len(todo))
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = {pool.submit(work, item): key for key, item in todo}
        for future in as_completed(futures):
            row = dict(future.result(), id=futures[future])
            with lock:
                append_jsonl(path, row)
                done[row["id"]] = row
            progress.step()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        progress.close()
    return [done[key] for key in wanted]


def check(ok: bool, message: str) -> None:
    print(f"[check] {'OK' if ok else 'BAD'} {message}", flush=True)


def fact_check(teacher: TeacherClient, template: str, instruction: str, reference: Path, candidate: Path,
               key: str) -> dict[str, str]:
    content = [text_part(FACT_CHECK_REFERENCE_LABEL),
               image_part(reference, FACT_CHECK_MAXSIDE, FACT_CHECK_QUALITY),
               text_part(FACT_CHECK_CANDIDATE_LABEL),
               image_part(candidate, FACT_CHECK_MAXSIDE, FACT_CHECK_QUALITY),
               text_part(template.format(t_mod=instruction))]
    text = teacher.complete(content, key=key, max_tokens=1500, reasoning_fallback=True)
    verdict = re.search(r"VERDICT:\s*(yes|no)", text, re.I)
    reason = re.search(r"REASON:\s*(.+)", text, re.S | re.I)
    return {"verdict": verdict.group(1).lower() if verdict else "?",
            "reason": reason.group(1).strip().split("\n")[0].strip() if reason else text[:200],
            "response": text}


def induce_rule(teacher: TeacherClient, case: str, ask: str, clean: str, reference: Path, image: Path,
                key: str) -> dict[str, str]:
    content = [text_part(MECH + case),
               image_part(reference, FACT_CHECK_MAXSIDE, INDUCTION_QUALITY),
               image_part(image, FACT_CHECK_MAXSIDE, INDUCTION_QUALITY),
               text_part(ask)]
    rule = teacher.complete(content, key=f"{key}:rule", max_tokens=2000,
                            options=VERIFIER_TEACHER_OPTIONS).strip().strip('"')
    cleaned = teacher.complete([text_part(clean + rule)], key=f"{key}:clean", max_tokens=400,
                               options=VERIFIER_TEACHER_OPTIONS).strip()
    lines = [line.strip().strip('"') for line in cleaned.splitlines() if line.strip()]
    return {"status": "ok", "rule": lines[-1] if lines else rule, "raw": rule}


class GalleryRanker:
    def __init__(self, bench: Benchmark, backbone: str, checkpoint: str | Path, device: str = "cuda",
                 verify_checkpoint: bool = True) -> None:
        from .clip_index import load_clip, load_index
        from .constants import CLIP_SPECS

        self.model, _, self.tokenizer = load_clip(backbone, checkpoint, device, verify_sha=verify_checkpoint)
        self.names, self.features = load_index(bench.index_file(CLIP_SPECS[backbone]["artifact_prefix"]), device)
        self.position = {name: i for i, name in enumerate(self.names)}
        self.device = device

    def rewards(self, query: Query, texts: Sequence[str]) -> list[tuple[float, int]]:
        import torch

        from .clip_index import encode_texts

        features = encode_texts(self.model, self.tokenizer, list(texts), self.device)
        similarities = features @ self.features.T
        if query.reference in self.position:
            similarities[:, self.position[query.reference]] = REFERENCE_EXCLUSION_SCORE
        targets = [str(t) for t in query.targets]
        indexes = [self.position[t] for t in targets if t in self.position]
        if not indexes:
            return [(1e9, len(targets)) for _ in texts]
        results = []
        for row in similarities:
            ranks = [int((row > row[i]).sum().item()) for i in indexes]
            reward = sum(ranks) / len(ranks) if len(ranks) > 1 else ranks[0]
            misses = 0
            if len(targets) > 1:
                top = torch.topk(row, k=min(MISS_DEPTH, row.numel())).indices.cpu().tolist()
                names = {self.names[i] for i in top}
                misses = sum(t not in names for t in targets)
            results.append((reward, misses))
        return results


def trajectory(query: Query, seed: str, samples: Sequence[str],
               rewards: Sequence[tuple[float, int]]) -> dict[str, Any]:
    r0, r0_miss = rewards[0]
    scored = sorted(([reward, misses, text] for text, (reward, misses) in zip(samples, rewards[1:])),
                    key=lambda value: (value[0], value[1], value[2]))
    best = scored[0] if scored else [r0, r0_miss, seed]
    if best[0] >= r0:
        r_best, best_miss, final = r0, r0_miss, seed
    else:
        r_best, best_miss, final = best
    return {"q": query.qid, "instr": query.instruction, "reference": query.reference,
            "targets": list(query.targets), "seed_cap": seed, "r0": r0, "r0_miss": r0_miss, "r_best": r_best,
            "best_miss": best_miss, "success": bool(r_best < r0), "final_cap": final, "cand_scored": scored}


def contrasts(rows: Sequence[dict[str, Any]], gap_min: float) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        scored = row.get("cand_scored")
        if not scored or len(scored) < 4:
            continue
        scored = sorted(scored, key=lambda value: value[0])
        best = scored[0]
        worst3 = scored[-3:]
        gap = worst3[0][0] - best[0]
        if gap < gap_min:
            continue
        worsts = [value[2] for value in worst3 if value[2].strip() != best[2].strip()]
        if len(worsts) < 2:
            continue
        out.append({"instr": row["instr"], "best": best[2], "worst": worsts, "gap": gap})
    out.sort(key=lambda value: (-value["gap"], value["instr"], value["best"]))
    return out


def contrast_body(items: Sequence[dict[str, Any]]) -> str:
    lines = []
    for item in items:
        worst = "\n".join(f"    Worst: {text}" for text in item["worst"])
        lines.append(f"- Instruction: {item['instr']}\n    Best: {item['best']}\n{worst}")
    return "\n".join(lines)


def extract_rules(text: str) -> list[str]:
    index = text.lower().rfind("rules:")
    tail = text[index + 6:] if index >= 0 else text
    return [re.sub(NUMBERED, "", line.strip()) for line in tail.splitlines() if re.match(NUMBERED, line.strip())]


def numbered_lines(text: str) -> list[str]:
    return [re.sub(NUMBERED, "", line.strip()) for line in text.splitlines() if re.match(NUMBERED, line.strip())]


def plan_steps(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if re.match(r"^\s*step\s*\d", line, re.I)]


def induce_composer(teacher: TeacherClient, items: Sequence[dict[str, Any]], benchmark: str, backbone: str,
                    tag: str, chunk: int, workers: int, log: Callable[[str], None]) -> dict[str, Any]:
    label = CLIP_LABELS[backbone]
    prompts = {name: text.replace("vit-b/32", label) for name, text in
               (("map", CONTRAST_MAP), ("reduce", CONTRAST_RED), ("conflict", CONFLICT), ("plan", PLAN_FROM_FUNC))}
    circo = CIRCO_FACT if benchmark == "circo" else ""
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]

    def complete(prompt: str, key: str, max_tokens: int) -> str:
        return teacher.complete(prompt, key=f"{tag}:{key}", max_tokens=max_tokens, options=COMPOSER_TEACHER_OPTIONS)

    progress = Progress(f"composer induction {tag}", len(chunks))
    outputs: dict[int, str] = {}
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, 12))) as pool:
            futures = {pool.submit(complete, prompts["map"].format(body=contrast_body(c), circo=circo),
                                   f"map{i:03d}", 3500): i for i, c in enumerate(chunks)}
            for future in as_completed(futures):
                outputs[futures[future]] = future.result()
                progress.step()
    finally:
        progress.close()
    maps = [outputs[i] for i in range(len(chunks))]
    merged = complete(prompts["reduce"].format(body="\n\n".join(f"Batch {i}:\n{o}" for i, o in enumerate(maps))),
                      "reduce", 2400)
    rules = extract_rules(merged) or [line.strip() for line in merged.splitlines()
                                      if re.match(NUMBERED, line.strip())]
    merged_count = len(extract_rules(merged))
    rules_text = "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))
    cleaned = complete(prompts["conflict"].format(rules=rules_text), "conflict", 2400)
    rules = numbered_lines(cleaned) or rules
    repaired = None
    if not 6 <= len(rules) <= 12:
        repaired = complete(RULE_COUNT_REPAIR + "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1)),
                            "rule_count", 2400)
        rules = numbered_lines(repaired)
    if not 6 <= len(rules) <= 12:
        raise RuntimeError(f"the composer functions must number 6-12 after consolidation, got {len(rules)}")
    rules_text = "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))
    plan_raw = complete(prompts["plan"].format(rules=rules_text, circo=circo), "plan", 1600)
    steps = plan_steps(plan_raw)
    rewritten = None
    if not 3 <= len(steps) <= 5:
        rewritten = complete(PLAN_STEP_REPAIR + plan_raw, "plan_steps", 1600)
        steps = plan_steps(rewritten)
    if not 3 <= len(steps) <= 5:
        raise RuntimeError(f"the composer plan must have 3-5 steps, got {len(steps)}")
    functions = [re.sub(r"^\d+\.\s*", "", line.strip()) for line in rules_text.splitlines()
                 if re.match(r"^\d+\.", line.strip())]
    log(f"[stage1 composer] {len(chunks)} batches -> {merged_count} merged -> {len(rules)} functions, "
        f"plan with {len(steps)} steps")
    return {"plan": PLAN_PRE + "\n" + "\n".join(steps), "functions": [f for f in functions if f],
            "map_outputs": maps, "reduce_output": merged, "conflict_output": cleaned,
            "rule_count_repair": repaired, "plan_output": plan_raw, "plan_rewrite": rewritten}


def verifier_trajectories(in_pool: Sequence[Query], by_qid: dict[int, dict[str, Any]],
                          scored: dict[int, dict[str, Any]], verdicts: dict[tuple[int, str], dict[str, Any]]
                          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    failures, successes = [], []
    counts = {"buried": 0, "dropped_check": 0, "dropped_no_distractor": 0, "rank1_queries": 0,
              "success_dropped_check": 0, "success_dropped_low_p": 0}
    for query in in_pool:
        row = by_qid[query.qid]
        probability = {str(c): float(p) for c, p in scored[query.qid]["scores"]}
        ranking = verifier_order(scored[query.qid])
        position = {c: i + 1 for i, c in enumerate(ranking)}
        truth = {str(t) for t in row["targets"]}
        targets = [str(t) for t in row["targets"] if str(t) in position]
        if not targets:
            continue
        for target in targets:
            rank = position[target]
            if rank <= 1:
                continue
            counts["buried"] += 1
            verdict = verdicts[(query.qid, target)]
            if verdict["verdict"] != "yes":
                counts["dropped_check"] += 1
                continue
            distractor = next((c for c in ranking[:rank - 1] if c not in truth), None)
            if distractor is None:
                counts["dropped_no_distractor"] += 1
                continue
            failures.append({"qid": query.qid, "t_mod": query.instruction, "reference": query.reference,
                             "gt_cid": target, "R_gt": rank, "p_gt": probability[target],
                             "ng_cid": distractor, "R_ng": position[distractor], "p_ng": probability[distractor],
                             "teacher_fact": verdict["reason"]})
        if min(position[t] for t in targets) == 1:
            counts["rank1_queries"] += 1
            top = next(t for t in targets if position[t] == 1)
            if verdicts[(query.qid, top)]["verdict"] != "yes":
                counts["success_dropped_check"] += 1
            elif probability[top] <= 0.5:
                counts["success_dropped_low_p"] += 1
            else:
                successes.append({"qid": query.qid, "t_mod": query.instruction, "gt_cid": top,
                                  "p_gt": probability[top], "teacher_fact": verdicts[(query.qid, top)]["reason"]})
    return failures, successes, counts


def allowance_material(failures: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible = [f for f in failures if f["p_gt"] < 0.5]
    order = sorted(eligible, key=lambda f: (float(f["p_gt"]), str(f["qid"]), str(f["gt_cid"])))
    first: dict[Any, dict[str, Any]] = {}
    for row in order:
        first.setdefault(row["qid"], row)
    return eligible, sorted(first.values(), key=lambda f: (float(f["p_gt"]), str(f["qid"]), str(f["gt_cid"])))


def tightening_candidates(failures: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    distractors: dict[tuple[Any, str], dict[str, Any]] = {}
    for row in failures:
        if row["p_ng"] > 0.5:
            distractors.setdefault((row["qid"], row["ng_cid"]), row)
    return list(distractors.values())


def composer_stage1(client: MLLMClient, teacher: TeacherClient, ranker: Any, bench: Benchmark,
                    queries: Sequence[Query], *, dataset: str, backbone: str, workdir: str | Path,
                    samples: int = COMPOSER_SAMPLES, temperature: float = COMPOSER_TEMPERATURE, seed: int = 0,
                    gap: float = CONTRAST_GAP, chunk: int = CONTRAST_CHUNK, workers: int = 8,
                    teacher_workers: int = 8, log: Callable[[str], None] = print) -> dict[str, Any]:
    workdir = Path(workdir)
    shared = workdir / "stage1_composer"
    out = shared / backbone
    seed_path = workdir / "composer_evals" / f"{bank_signature(empty_bank('composer'))}.jsonl"
    seeds = generate_descriptions(client, bench, queries, None, seed_path, workers=workers)

    def sample(query: Query) -> dict[str, Any]:
        texts = client.sample_captions(COMPOSER_SEED, bench.image_path(query.reference), query.instruction,
                                       key=f"{bench.name}:{bench.split}:{query.qid}:samples", n=samples,
                                       temperature=temperature, seed=seed)
        return {"qid": query.qid, "raw": texts, "samples": [parse_caption(t, seeds[query.qid]) for t in texts]}

    rollouts = resumable(queries, lambda q: identity("samples", client.model, q.qid, q.reference, q.instruction,
                                                     seeds[q.qid], samples, temperature, seed),
                         sample, shared / "samples.jsonl", f"samples {bench.name}/{bench.split}", workers)
    check(all(len(r["samples"]) == samples for r in rollouts),
          f"composer samples queries={len(rollouts)} per_query={samples} temperature={temperature} seed={seed}")

    def verify_target(query: Query) -> dict[str, Any]:
        content = [text_part(TARGET_CHECK.format(instr=query.instruction)),
                   image_part(bench.image_path(query.reference)),
                   image_part(bench.image_path(query.targets[0]))]
        text = teacher.complete(content, key=f"composer-target-check:{bench.name}:{bench.split}:{query.qid}",
                                max_tokens=60, options=COMPOSER_TEACHER_OPTIONS)
        verdict = "yes" if re.search(r"verdict:\s*yes", text, re.I) else "no"
        return {"qid": query.qid, "target": query.targets[0], "verdict": verdict, "response": text}

    checks = resumable(queries, lambda q: identity("composer-target-check", teacher.model, q.qid, q.reference,
                                                   q.instruction, q.targets[0]),
                       verify_target, shared / "target_checks.jsonl", f"target checks {bench.name}", teacher_workers)
    keep = {row["qid"] for row in checks if row["verdict"] == "yes"}
    sampled = {query.qid: rollout for query, rollout in zip(queries, rollouts)}
    kept = sorted((q for q in queries if q.qid in keep), key=lambda q: q.qid)
    check(bool(kept), f"composer target checks yes={len(kept)} dropped={len(queries) - len(kept)}")
    denoised = []
    progress = Progress(f"retrieval rewards {bench.name}/{bench.split} {backbone}", len(kept))
    try:
        for query in kept:
            texts = [seeds[query.qid]] + list(sampled[query.qid]["samples"])
            denoised.append(trajectory(query, seeds[query.qid], sampled[query.qid]["samples"],
                                       ranker.rewards(query, texts)))
            progress.step()
    finally:
        progress.close()
    write_jsonl(out / "trajectories.jsonl", denoised)
    check(len(denoised) == len(kept), f"composer trajectories={len(denoised)} "
                                      f"sample_beats_seed={sum(t['success'] for t in denoised)} backbone={backbone}")
    items = contrasts(denoised, gap)
    write_json(out / "contrasts.json", items)
    check(bool(items), f"composer contrasts={len(items)} gap>={gap:g} batches={-(-len(items) // chunk)}")
    if not items:
        raise SystemExit("no trajectory qualifies for a caption contrast; nothing to induce")
    induced = induce_composer(teacher, items, bench.name, backbone, f"composer:{dataset}:{backbone}", chunk,
                              teacher_workers, log)
    write_json(out / "induction.json", induced)
    qualified = sorted((t for t in denoised if t["r0"] < COMPOSER_EXAMPLE_MAX_RANK), key=lambda t: t["r0"])
    examples = [{"query_id": t["q"], "instruction": t["instr"], "description": t["seed_cap"], "r0": t["r0"]}
                for t in qualified[:COMPOSER_EXAMPLE_CANDIDATES]]
    check(True, f"composer candidates plan=1 functions={len(induced['functions'])} "
                f"example_candidates={len(examples)} of {len(qualified)} with r0<{COMPOSER_EXAMPLE_MAX_RANK}")
    return {"schema": CANDIDATES_SCHEMA, "role": "composer", "dataset": dataset, "backbone": backbone,
            "source": str(out / "induction.json"), "source_sha256": sha256_file(out / "induction.json"),
            "plan": induced["plan"], "functions": induced["functions"], "examples": examples,
            "stage1": {"queries": len(queries), "samples": samples, "temperature": temperature, "seed": seed,
                       "trajectories_checked": len(denoised), "contrasts": len(items), "gap": gap,
                       "chunk": chunk, "teacher_model": teacher.model}}


def verifier_stage1(client: MLLMClient, teacher: TeacherClient, bench: Benchmark, pools: Sequence[dict[str, Any]],
                    queries: Sequence[Query], *, dataset: str, backbone: str, workdir: str | Path,
                    image_mode: str = "file", maxside: int = 0, query_workers: int = 8,
                    candidate_workers: int = 8, teacher_workers: int = 8,
                    log: Callable[[str], None] = print) -> dict[str, Any]:
    workdir = Path(workdir)
    out = workdir / "stage1_verifier"
    by_qid = {int(row["qid"]): row for row in pools}
    in_pool = [q for q in hash_order(bench.name, queries) if q.qid in by_qid
               and set(map(str, by_qid[q.qid]["targets"])) & {str(c["cid"]) for c in by_qid[q.qid]["pool"]}]
    pairs = [(q, t) for q in in_pool for t in by_qid[q.qid]["targets"]
             if str(t) in {str(c["cid"]) for c in by_qid[q.qid]["pool"]}]
    tag = f"{bench.name}:{bench.split}"

    def check_target(pair: tuple[Query, str]) -> dict[str, Any]:
        query, target = pair
        result = fact_check(teacher, FACT_CHECK_TARGET, query.instruction, bench.image_path(query.reference),
                            bench.image_path(target), f"verifier-target-check:{tag}:{query.qid}:{target}")
        return {"qid": query.qid, "cid": str(target), **result}

    target_checks = resumable(pairs, lambda p: identity("verifier-target-check", teacher.model, p[0].qid,
                                                        p[0].reference, p[0].instruction, str(p[1])),
                              check_target, out / "target_checks.jsonl", f"target checks {tag}", teacher_workers)
    verdicts = {(row["qid"], row["cid"]): row for row in target_checks}
    check(all(r["verdict"] in ("yes", "no") for r in target_checks),
          f"verifier target checks pairs={len(pairs)} yes={sum(r['verdict'] == 'yes' for r in target_checks)} "
          f"unparsed={sum(r['verdict'] == '?' for r in target_checks)}")
    seed_bank = empty_bank("verifier")
    scored = score_pools(client, bench, [by_qid[q.qid] for q in in_pool], seed_bank,
                         workdir / "verifier_evals" / f"{bank_signature(seed_bank)}.jsonl", image_mode=image_mode,
                         maxside=maxside, query_workers=query_workers, candidate_workers=candidate_workers,
                         leave_one_out=True)
    failures, successes, counts = verifier_trajectories(in_pool, by_qid, scored, verdicts)
    write_jsonl(out / "failures.jsonl", failures)
    write_jsonl(out / "successes.jsonl", successes)
    check(bool(failures), f"verifier trajectories queries={len(in_pool)} failures={len(failures)} "
                          f"successes={len(successes)} {json.dumps(counts)}")

    def rationale(row: dict[str, Any], side: str) -> str:
        p = row[f"p_{side}"]
        answer = "yes" if p > 0.5 else "no"
        images = [bench.image_path(row["reference"]), bench.image_path(row[f"{side}_cid"])]
        return client.rationale(verifier_prompt(row["t_mod"], ""), images, answer,
                                RATIONALE.format(ans=answer, p=p),
                                key=f"{tag}:{row['qid']}:{row[f'{side}_cid']}:rationale",
                                image_mode=image_mode, maxside=maxside)

    eligible, allowance_rows = allowance_material(failures)

    def allowance(row: dict[str, Any]) -> dict[str, Any]:
        explanation = rationale(row, "gt")
        case = ALLOWANCE_CASE.format(t_mod=row["t_mod"], p=row["p_gt"], rank=row["R_gt"], rationale=explanation,
                                     fact=row["teacher_fact"])
        result = induce_rule(teacher, case, RULE_ASK, CLEAN_ASK, bench.image_path(row["reference"]),
                             bench.image_path(row["gt_cid"]), f"verifier-allowance:{tag}:{row['qid']}:{row['gt_cid']}")
        return {"query_id": str(row["qid"]), "gt_cid": row["gt_cid"], "p_gt": row["p_gt"], "gt_resp": explanation,
                **result}

    allowance_rules = resumable(allowance_rows,
                                lambda r: identity("allowance", teacher.model, client.model, image_mode, maxside, r),
                                allowance, out / "allowance_rules.jsonl", f"allowance induction {tag}",
                                teacher_workers)
    check(len(allowance_rules) == len(allowance_rows),
          f"allowance material={len(allowance_rows)} of {len(eligible)} failures with p_gt<0.5 "
          f"rules={sum(r['status'] == 'ok' for r in allowance_rules)}")

    def check_distractor(row: dict[str, Any]) -> dict[str, Any]:
        result = fact_check(teacher, FACT_CHECK_CANDIDATE, row["t_mod"], bench.image_path(row["reference"]),
                            bench.image_path(row["ng_cid"]),
                            f"verifier-candidate-check:{tag}:{row['qid']}:{row['ng_cid']}")
        return {"qid": row["qid"], "cid": row["ng_cid"], "p": row["p_ng"], **result}

    distractor_rows = tightening_candidates(failures)
    candidate_checks = resumable(distractor_rows, lambda r: identity("verifier-candidate-check", teacher.model,
                                                                     r["qid"], r["t_mod"], r["reference"], r["ng_cid"]),
                                 check_distractor, out / "candidate_checks.jsonl", f"candidate checks {tag}",
                                 teacher_workers)
    tightening_material = [dict(row, reason=checked["reason"]) for row, checked
                           in zip(distractor_rows, candidate_checks) if checked["verdict"] == "no"]

    def tightening(row: dict[str, Any]) -> dict[str, Any]:
        explanation = rationale(row, "ng")
        case = TIGHTENING_CASE.format(t_mod=row["t_mod"], p=row["p_ng"], rank=row["R_ng"], rationale=explanation,
                                      fact=row["reason"])
        result = induce_rule(teacher, case, TIGHTEN_RULE_ASK, TIGHTEN_CLEAN_ASK, bench.image_path(row["reference"]),
                             bench.image_path(row["ng_cid"]), f"verifier-tightening:{tag}:{row['qid']}:{row['ng_cid']}")
        return {"query_id": str(row["qid"]), "gt_cid": row["ng_cid"], "p_ng": row["p_ng"], "ng_resp": explanation,
                **result}

    tightening_rules = resumable(tightening_material,
                                 lambda r: identity("tightening", teacher.model, client.model, image_mode, maxside, r),
                                 tightening, out / "tightening_rules.jsonl", f"tightening induction {tag}",
                                 teacher_workers)
    check(len(tightening_rules) == len(tightening_material),
          f"tightening distractors={len(distractor_rows)} judged_invalid={len(tightening_material)} "
          f"rules={sum(r['status'] == 'ok' for r in tightening_rules)}")

    def ask(prompt: str, key: str, max_tokens: int) -> str:
        return teacher.complete(prompt, key=f"verifier-grouping:{dataset}:{backbone}:{key}", max_tokens=max_tokens,
                                options=VERIFIER_TEACHER_OPTIONS)

    modules, records = {}, {}
    for module, rows in (("allowance", allowance_rules), ("tightening", tightening_rules)):
        usable = [{"query_id": r["query_id"], "rule": r["rule"]} for r in rows
                  if r["status"] == "ok" and str(r["rule"]).strip()]
        modules[module], records[module] = consensus_module(module, usable, ask, module, log)
    combined = combine(modules["allowance"], modules["tightening"])
    plan, plan_raw = None, None
    if combined:
        body = "\n".join(f"- {c['rule'].strip()}" for c in combined)
        plan_raw = teacher.complete(VERIFIER_PLAN.format(body=body), key=f"verifier-plan:{dataset}:{backbone}",
                                    max_tokens=1200, options=VERIFIER_TEACHER_OPTIONS)
        plan = plan_raw.strip()
    write_json(out / "grouping.json", {"modules": records, "combined": combined, "plan_output": plan_raw})
    picked = sorted(successes, key=lambda s: -s["p_gt"])[:VERIFIER_EXAMPLE_PACK]
    examples = [{"query_id": str(s["qid"]), "text": verifier_demo(s["t_mod"]), "p_target": s["p_gt"]}
                for s in picked]
    check(bool(combined), f"verifier candidates plan={int(bool(plan))} functions={len(combined)} "
                          f"(allowance {len(modules['allowance'])}, tightening {len(modules['tightening'])}) "
                          f"examples={len(examples)}")
    return {"schema": CANDIDATES_SCHEMA, "role": "verifier", "dataset": dataset, "backbone": backbone,
            "source": str(out / "grouping.json"), "source_sha256": sha256_file(out / "grouping.json"),
            "plan": plan, "functions": [c["rule"].strip() for c in combined], "examples": examples,
            "stage1": {"queries": len(in_pool), "failures": len(failures), "successes": len(successes),
                       "allowance_material": len(allowance_rows),
                       "tightening_material": len(tightening_material), "image_mode": image_mode,
                       "maxside": maxside, "teacher_model": teacher.model, "counts": counts}}
