from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .compose import build_pools, generate_descriptions, load_pools
from .constants import CLIP_SPECS, TARGET_MODEL
from .data import FIQ_CATEGORIES, composer_selection_queries, load_benchmark, learning_queries
from .export import circo_submission, cirr_submissions
from .fusion import evaluate, fuse, select_weight
from .io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .mllm import MLLMClient, endpoints_from_argument
from .skillbank import load_bank
from .teacher import TEACHER_KEY_ENV, TEACHER_MODEL
from .verify import score_pools, verifier_order

SPLITS = {"circo": ("val", "test"), "cirr": ("val", "test"), "fashioniq": ("train", "val")}
STAGES = ("describe", "pool", "verify", "fuse")


def _client(args: argparse.Namespace, inflight: int) -> MLLMClient:
    cache_dir = None if args.no_request_cache else (args.cache_dir or Path(args.workdir) / "mllm_cache")
    long_endpoints = endpoints_from_argument(args.long_endpoints) if args.long_endpoints else None
    return MLLMClient(endpoints_from_argument(args.endpoints), args.model, cache_dir=cache_dir,
                      per_endpoint_inflight=inflight, long_endpoints=long_endpoints,
                      long_threshold=args.long_threshold, long_inflight=args.long_inflight)


def _targets(pools: list[dict[str, Any]]) -> dict[int, list[str]]:
    return {int(r["qid"]): [str(t) for t in r["targets"]] for r in pools}


def _clip_orders(pools: list[dict[str, Any]]) -> dict[int, list[str]]:
    return {int(r["qid"]): [str(c["cid"]) for c in r["pool"]] for r in pools}


def _verifier_orders(scores: dict[int, dict[str, Any]], subset: bool = False) -> dict[int, list[str]]:
    return {q: verifier_order(row, subset=subset) for q, row in scores.items()}


def _load_scores(path: Path) -> dict[int, dict[str, Any]]:
    return {int(row["qid"]): row for row in read_jsonl(path)}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        sys.exit(f"unknown stages {sorted(unknown)}; choose from {STAGES}")
    category = args.category if args.benchmark == "fashioniq" else "all"
    if args.benchmark == "fashioniq" and category not in FIQ_CATEGORIES:
        sys.exit("--category is required for fashioniq")
    learn_split, eval_split = SPLITS[args.benchmark]
    learn_bench = load_benchmark(args.benchmark, learn_split, args.data_root, category, args.index_root)
    eval_bench = load_benchmark(args.benchmark, eval_split, args.data_root, category, args.index_root)
    query_sets = {"learn": (learn_bench, learning_queries(learn_bench)),
                  "eval": (eval_bench, list(eval_bench.queries))}
    if args.weight is not None:
        query_sets.pop("learn")
    if args.limit:
        query_sets = {k: (b, qs[:args.limit]) for k, (b, qs) in query_sets.items()}
        print(f"[SMOKE] first {args.limit} queries per set; outputs are not submittable", flush=True)
    composer_bank = load_bank(args.composer_bank, "composer") if args.composer_bank else None
    verifier_bank = load_bank(args.verifier_bank, "verifier") if args.verifier_bank else None
    for tag, (bench, queries) in query_sets.items():
        print(f"[identity] set={tag} benchmark={bench.name} split={bench.split} category={category} "
              f"queries={len(queries)} backbone={args.backbone} "
              f"composer_bank={args.composer_bank and sha256_file(args.composer_bank)[:12]} "
              f"verifier_bank={args.verifier_bank and sha256_file(args.verifier_bank)[:12]}", flush=True)

    for tag, (bench, queries) in query_sets.items():
        descriptions_path = workdir / f"{tag}_descriptions.jsonl"
        pool_path = workdir / f"{tag}_pool.jsonl"
        scores_path = workdir / f"{tag}_scores.jsonl"
        if "describe" in stages:
            client = _client(args, args.composer_inflight)
            descriptions = generate_descriptions(client, bench, queries, composer_bank, descriptions_path,
                                                 workers=args.composer_inflight * len(client.endpoints) * 2,
                                                 leave_one_out=(tag == "learn"))
            print(f"[mllm] composer {client.stats}", flush=True)
        if "pool" in stages:
            descriptions = {int(r["qid"]): r["description"] for r in read_jsonl(descriptions_path)}
            build_pools(bench, queries, descriptions, backbone=args.backbone, checkpoint=args.clip_checkpoint,
                        output=pool_path, device=args.device, verify_checkpoint=not args.no_verify_checkpoint)
        if "verify" in stages:
            pools = load_pools(pool_path)
            wanted = {q.qid for q in queries}
            pools = [r for r in pools if int(r["qid"]) in wanted]
            client = _client(args, args.verifier_inflight)
            score_pools(client, bench, pools, verifier_bank, scores_path, image_mode=args.image_mode,
                        maxside=args.maxside, query_workers=args.query_workers,
                        candidate_workers=args.verifier_inflight * len(client.endpoints),
                        include_subset=(bench.name == "cirr" and tag == "eval"),
                        leave_one_out=(tag == "learn" and bool(verifier_bank and verifier_bank.get("examples"))))
            print(f"[mllm] verifier {client.stats}", flush=True)

    if "fuse" not in stages:
        return
    if args.weight is None:
        learn_pools = load_pools(workdir / "learn_pool.jsonl")
        learn_scores = _load_scores(workdir / "learn_scores.jsonl")
        wanted = {q.qid for q in query_sets["learn"][1]}
        learn_pools = [r for r in learn_pools if int(r["qid"]) in wanted]
        selected, scan = select_weight(args.benchmark, _targets(learn_pools), _clip_orders(learn_pools),
                                       _verifier_orders({q: learn_scores[q] for q in wanted}))
        write_jsonl(workdir / "weight_scan.jsonl", scan)
        write_json(workdir / "weight.json", {"selected": selected, "learning_queries": len(learn_pools)})
        weight = float(selected["w"])
        print(f"[weight] selected w={weight:g} on {len(learn_pools)} learning queries: {selected}", flush=True)
    else:
        weight = float(args.weight)
    eval_bench, eval_queries = query_sets["eval"]
    pools = load_pools(workdir / "eval_pool.jsonl")
    wanted = {q.qid for q in eval_queries}
    pools = [r for r in pools if int(r["qid"]) in wanted]
    scores = _load_scores(workdir / "eval_scores.jsonl")
    clip_orders, verifier_orders = _clip_orders(pools), _verifier_orders({q: scores[q] for q in wanted})
    fused = {q: fuse(clip_orders[q], verifier_orders[q], weight) for q in clip_orders}
    write_jsonl(workdir / "eval_rankings.jsonl", [{"qid": q, "ranking": fused[q]} for q in sorted(fused)])
    result: dict[str, Any] = {"benchmark": args.benchmark, "category": category, "split": eval_split,
                              "backbone": args.backbone, "weight": weight, "queries": len(pools),
                              "smoke": bool(args.limit), "seconds": round(time.time() - started, 1)}
    if eval_bench.split != "test":
        targets = _targets(pools)
        result["fused"] = evaluate(args.benchmark, targets, fused)
        result["clip_only"] = evaluate(args.benchmark, targets, clip_orders)
        result["verifier_only"] = evaluate(args.benchmark, targets, verifier_orders)
    elif not args.limit:
        references = {int(r["qid"]): r["reference"] for r in pools}
        if args.benchmark == "circo":
            circo_submission(fused, references, workdir / "circo_test_submission.json")
        else:
            subset_clip = {int(r["qid"]): list(r["subset"]) for r in pools}
            subset_verifier = _verifier_orders({q: scores[q] for q in wanted}, subset=True)
            subset_fused = {q: fuse(subset_clip[q], subset_verifier[q], weight) for q in subset_clip}
            cirr_submissions(fused, subset_fused, {int(r["qid"]): int(r["pairid"]) for r in pools},
                             workdir / "cirr_test")
    write_json(workdir / "result.json", result)
    print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


def _learning_pools(args: argparse.Namespace, bench, learning, composer_bank, composer_client: MLLMClient,
                    composer_workers: int, workdir: Path) -> list[dict[str, Any]]:
    from .learn import bank_signature

    pool_path = workdir / "learn_pool.jsonl"
    meta_path = workdir / "learn_pool.json"
    signature = bank_signature(composer_bank) if composer_bank is not None else "initial_prompt"
    identity = {"composer_bank": signature, "backbone": args.backbone, "benchmark": bench.name,
                "split": bench.split, "category": bench.category, "model": args.model}
    wanted = {q.qid for q in learning}
    pools = list(read_jsonl(pool_path)) if pool_path.exists() else []
    stale = meta_path.exists() and {**identity, **read_json(meta_path)} != identity
    if stale and (workdir / "verifier_evals").exists():
        sys.exit(f"{workdir} holds verifier scores of the pools {read_json(meta_path)}; "
                 f"use a new --workdir for {identity}")
    if stale or not wanted <= {int(r["qid"]) for r in pools}:
        descriptions = generate_descriptions(composer_client, bench, learning, composer_bank,
                                             workdir / "composer_evals" / f"{signature}.jsonl",
                                             workers=composer_workers, leave_one_out=True)
        pools = build_pools(bench, learning, descriptions, backbone=args.backbone, checkpoint=args.clip_checkpoint,
                            output=pool_path, device=args.device, verify_checkpoint=not args.no_verify_checkpoint)
    if not meta_path.exists() or stale:
        write_json(meta_path, identity)
    return [r for r in pools if int(r["qid"]) in wanted]


def learn(args: argparse.Namespace) -> None:
    from .learn import (DEFAULT_MEASURES, ClipRanker, ComposerEvaluator, VerifierEvaluator, candidates_from_file,
                        exit_depth, run_role)
    from .skillbank import save_bank

    started = time.time()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    category = args.category if args.benchmark == "fashioniq" else "all"
    if args.benchmark == "fashioniq" and category not in FIQ_CATEGORIES:
        sys.exit("--category is required for fashioniq")
    label = args.benchmark if args.benchmark != "fashioniq" else f"fashioniq_{category}"
    bench = load_benchmark(args.benchmark, SPLITS[args.benchmark][0], args.data_root, category, args.index_root)
    learning = learning_queries(bench)
    composer_queries = composer_selection_queries(bench)
    if args.limit_queries:
        learning = learning[:args.limit_queries]
        composer_queries = composer_queries[:args.limit_queries]
        print(f"[SMOKE] first {args.limit_queries} learning queries; the banks are not results", flush=True)
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    log_path = workdir / "learn.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(f"[identity] learn benchmark={args.benchmark} category={category} split={bench.split} "
        f"verifier_selection_queries={len(learning)} composer_selection_queries={len(composer_queries)} "
        f"backbone={args.backbone} roles={roles}")
    summary: dict[str, Any] = {"benchmark": args.benchmark, "category": category, "backbone": args.backbone,
                               "learning_queries": len(learning), "smoke": bool(args.limit_queries)}
    composer_bank = load_bank(args.composer_bank, "composer") if args.composer_bank else None
    composer_client = _client(args, args.composer_inflight)
    composer_workers = args.composer_inflight * len(composer_client.endpoints) * 2
    if "composer" in roles:
        candidates, spec = candidates_from_file(args.composer_candidates, "composer")
        ord_key, sel_key = DEFAULT_MEASURES[(args.benchmark, "composer")]
        log(f"[composer] candidates={len(candidates)} from {spec.get('source', args.composer_candidates)} "
            f"ordering={ord_key} selection={sel_key} "
            f"example_candidates={len(spec['examples']) if 'examples' in spec else 'from the selection queries'}")
        ranker = ClipRanker(bench, args.backbone, args.clip_checkpoint, args.device,
                            verify_checkpoint=not args.no_verify_checkpoint)
        evaluator = ComposerEvaluator(composer_client, bench, composer_queries, ranker, workdir,
                                      composer_workers)
        composer_bank, record = run_role("composer", args.benchmark, label, args.backbone, candidates,
                                         evaluator, composer_queries, ord_key=ord_key, sel_key=sel_key,
                                         example_candidates=spec.get("examples"), log=log)
        save_bank(composer_bank, workdir / "composer_bank.json")
        write_json(workdir / "composer_selection.json", record)
        summary["composer"] = {"accepted": record["accepted"], "seed": record["seed"], "final": record["final"]}
        del ranker
    if "verifier" in roles:
        pools = _learning_pools(args, bench, learning, composer_bank, composer_client, composer_workers, workdir)
        candidates, spec = candidates_from_file(args.verifier_candidates, "verifier")
        ord_key, sel_key = DEFAULT_MEASURES[(args.benchmark, "verifier")]
        depth = exit_depth(ord_key, sel_key)
        log(f"[verifier] candidates={len(candidates)} from {spec.get('source', args.verifier_candidates)} "
            f"ordering={ord_key} selection={sel_key} image_mode={args.image_mode} maxside={args.maxside} "
            f"early_exit_depth={depth} "
            f"examples={len(spec['examples']) if 'examples' in spec else 'from the selection queries'}")
        client = _client(args, args.verifier_inflight)
        evaluator = VerifierEvaluator(client, bench, pools, workdir, image_mode=args.image_mode,
                                      maxside=args.maxside, query_workers=args.query_workers,
                                      candidate_workers=args.verifier_inflight * len(client.endpoints),
                                      exit_depth=depth)
        log(f"[verifier] learning queries with a target in the Top-200 pool: {len(evaluator.in_pool)}/{len(pools)}")
        verifier_bank, record = run_role("verifier", args.benchmark, label, args.backbone, candidates,
                                         evaluator, learning, ord_key=ord_key, sel_key=sel_key,
                                         example_candidates=spec.get("examples"), log=log)
        save_bank(verifier_bank, workdir / "verifier_bank.json")
        write_json(workdir / "verifier_selection.json", record)
        summary["verifier"] = {"accepted": record["accepted"], "seed": record["seed"], "final": record["final"]}
    summary["seconds"] = round(time.time() - started, 1)
    write_json(workdir / "learn_result.json", summary)
    print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)


def stage1(args: argparse.Namespace) -> None:
    from .stage1 import GalleryRanker, composer_stage1, verifier_stage1
    from .teacher import TeacherClient

    started = time.time()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    category = args.category if args.benchmark == "fashioniq" else "all"
    if args.benchmark == "fashioniq" and category not in FIQ_CATEGORIES:
        sys.exit("--category is required for fashioniq")
    label = args.benchmark if args.benchmark != "fashioniq" else f"fashioniq_{category}"
    bench = load_benchmark(args.benchmark, SPLITS[args.benchmark][0], args.data_root, category, args.index_root)
    output = Path(args.out) if args.out else workdir / f"{args.role}_candidates.json"
    log_path = workdir / "stage1.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    teacher = TeacherClient(args.teacher_url, args.teacher_model, args.teacher_key_env,
                            Path(args.teacher_cache) if args.teacher_cache else workdir / "teacher_cache.jsonl",
                            inflight=args.teacher_inflight)
    composer_client = _client(args, args.composer_inflight)
    composer_workers = args.composer_inflight * len(composer_client.endpoints) * 2
    if args.role == "composer":
        queries = composer_selection_queries(bench)
        if args.limit_queries:
            queries = queries[:args.limit_queries]
            print(f"[SMOKE] first {args.limit_queries} queries; the candidates are not results", flush=True)
        log(f"[identity] stage1 role=composer benchmark={args.benchmark} category={category} split={bench.split} "
            f"queries={len(queries)} backbone={args.backbone} samples={args.samples} "
            f"temperature={args.temperature} seed={args.sample_seed} teacher={args.teacher_model}")
        ranker = GalleryRanker(bench, args.backbone, args.clip_checkpoint, args.device,
                               verify_checkpoint=not args.no_verify_checkpoint)
        spec = composer_stage1(composer_client, teacher, ranker, bench, queries, dataset=label,
                               backbone=args.backbone, workdir=workdir, samples=args.samples,
                               temperature=args.temperature, seed=args.sample_seed, workers=composer_workers,
                               teacher_workers=args.teacher_inflight, log=log)
    else:
        queries = learning_queries(bench)
        if args.limit_queries:
            queries = queries[:args.limit_queries]
            print(f"[SMOKE] first {args.limit_queries} queries; the candidates are not results", flush=True)
        composer_bank = load_bank(args.composer_bank, "composer") if args.composer_bank else None
        log(f"[identity] stage1 role=verifier benchmark={args.benchmark} category={category} split={bench.split} "
            f"queries={len(queries)} backbone={args.backbone} "
            f"composer_bank={args.composer_bank and sha256_file(args.composer_bank)[:12]} "
            f"image_mode={args.image_mode} maxside={args.maxside} teacher={args.teacher_model}")
        pools = _learning_pools(args, bench, queries, composer_bank, composer_client, composer_workers, workdir)
        client = _client(args, args.verifier_inflight)
        spec = verifier_stage1(client, teacher, bench, pools, queries, dataset=label, backbone=args.backbone,
                               workdir=workdir, image_mode=args.image_mode,
                               maxside=args.maxside, query_workers=args.query_workers,
                               candidate_workers=args.verifier_inflight * len(client.endpoints),
                               teacher_workers=args.teacher_inflight, log=log)
    if args.limit_queries:
        spec["smoke"] = True
    write_json(output, spec)
    summary = {"role": args.role, "benchmark": args.benchmark, "category": category, "backbone": args.backbone,
               "plan": bool(spec.get("plan")), "functions": len(spec.get("functions") or []),
               "examples": len(spec.get("examples") or []), "candidates": str(output),
               "teacher": teacher.stats, "smoke": bool(args.limit_queries),
               "seconds": round(time.time() - started, 1)}
    print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)


def gallery_key(benchmark: str, split: str, category: str) -> str:
    if benchmark == "circo":
        return "circo_val"
    if benchmark == "cirr":
        return f"cirr_{'val' if split == 'val' else 'test'}"
    return f"fashioniq_{category}_{split}"


def build_index_command(args: argparse.Namespace) -> None:
    from .clip_index import build_index, load_clip

    category = args.category if args.benchmark == "fashioniq" else "all"
    bench = load_benchmark(args.benchmark, args.split, args.data_root, category)
    galleries = Path(args.galleries) if args.galleries else Path(__file__).resolve().parents[2] / "galleries"
    names = (galleries / f"{gallery_key(args.benchmark, args.split, category)}.txt").read_text().split()
    paths = [bench.image_path(n) for n in names]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        sys.exit(f"{len(missing)} gallery images are missing, e.g. {missing[:3]}")
    model, preprocess, _ = load_clip(args.backbone, args.clip_checkpoint, args.device,
                                     verify_sha=not args.no_verify_checkpoint)
    output = bench.index_file(CLIP_SPECS[args.backbone]["artifact_prefix"]) if not args.index_root else \
        load_benchmark(args.benchmark, args.split, args.data_root, category, args.index_root).index_file(
            CLIP_SPECS[args.backbone]["artifact_prefix"])
    build_index(model, preprocess, names, paths, output, device=args.device, workers=args.workers)
    print(f"[index] {len(names)} images -> {output}", flush=True)


def validate(args: argparse.Namespace) -> None:
    from .validate import validate_repository

    for message in validate_repository(args.root):
        print(message)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skillcir")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Stage 3 inference with frozen skillbanks")
    r.add_argument("--benchmark", required=True, choices=sorted(SPLITS))
    r.add_argument("--category", default="", help="Fashion-IQ category: dress, shirt or toptee")
    r.add_argument("--backbone", required=True, choices=sorted(CLIP_SPECS))
    r.add_argument("--composer-bank", default="", help="composer skillbank JSON (empty: initial prompt only)")
    r.add_argument("--verifier-bank", default="", help="verifier skillbank JSON (empty: initial prompt only)")
    r.add_argument("--data-root", required=True)
    r.add_argument("--index-root", default=None, help="root holding <DATASET>/preload/img_features/*.pkl")
    r.add_argument("--clip-checkpoint", default="", help="local OpenCLIP checkpoint file")
    r.add_argument("--no-verify-checkpoint", action="store_true")
    r.add_argument("--device", default="cuda")
    r.add_argument("--endpoints", default="", help="vLLM ports or URLs, comma separated")
    r.add_argument("--model", default=TARGET_MODEL)
    r.add_argument("--long-endpoints", default="",
                   help="servers with a longer context, for requests whose images exceed --long-threshold")
    r.add_argument("--long-threshold", type=int, default=0,
                   help="image tokens above which a request goes to --long-endpoints "
                        "(context of the other servers minus the longest non-image part of a request)")
    r.add_argument("--long-inflight", type=int, default=2, help="requests in flight per long-context server")
    r.add_argument("--cache-dir", default="")
    r.add_argument("--no-request-cache", action="store_true",
                   help="do not keep one cache file per MLLM request (outputs still resume)")
    r.add_argument("--workdir", required=True)
    r.add_argument("--stages", default=",".join(STAGES))
    r.add_argument("--weight", type=float, default=None, help="fixed RRF weight (skips the learning set)")
    r.add_argument("--image-mode", default="file", choices=["file", "b64"])
    r.add_argument("--maxside", type=int, default=0)
    r.add_argument("--composer-inflight", type=int, default=1,
                   help="requests in flight per server for the Composer (1 = the paper's deterministic mode)")
    r.add_argument("--verifier-inflight", type=int, default=8)
    r.add_argument("--query-workers", type=int, default=8)
    r.add_argument("--limit", type=int, default=0, help="smoke test on the first N queries of each set")
    r.set_defaults(func=run)

    s = sub.add_parser("learn", help="Stage 2 skill selection on the offline learning queries")
    s.add_argument("--benchmark", required=True, choices=sorted(SPLITS))
    s.add_argument("--category", default="", help="Fashion-IQ category: dress, shirt or toptee")
    s.add_argument("--backbone", required=True, choices=sorted(CLIP_SPECS))
    s.add_argument("--roles", default="composer,verifier", help="composer, verifier, or both (in this order)")
    s.add_argument("--composer-candidates", default="", help="Stage 1 composer candidates JSON")
    s.add_argument("--verifier-candidates", default="", help="Stage 1 verifier candidates JSON")
    s.add_argument("--composer-bank", default="",
                   help="use this composer skillbank for the learning pools instead of selecting one")
    s.add_argument("--data-root", required=True)
    s.add_argument("--index-root", default=None)
    s.add_argument("--clip-checkpoint", default="")
    s.add_argument("--no-verify-checkpoint", action="store_true")
    s.add_argument("--device", default="cuda")
    s.add_argument("--endpoints", default="")
    s.add_argument("--model", default=TARGET_MODEL)
    s.add_argument("--long-endpoints", default="")
    s.add_argument("--long-threshold", type=int, default=0)
    s.add_argument("--long-inflight", type=int, default=2)
    s.add_argument("--cache-dir", default="")
    s.add_argument("--no-request-cache", action="store_true")
    s.add_argument("--workdir", required=True)
    s.add_argument("--image-mode", default="file", choices=["file", "b64"])
    s.add_argument("--maxside", type=int, default=0)
    s.add_argument("--composer-inflight", type=int, default=1)
    s.add_argument("--verifier-inflight", type=int, default=8)
    s.add_argument("--query-workers", type=int, default=8)
    s.add_argument("--limit-queries", type=int, default=0, help="smoke test: first N learning queries")
    s.set_defaults(func=learn)

    t = sub.add_parser("stage1", help="Stage 1 trajectories and candidate skills for one role")
    t.add_argument("--role", required=True, choices=["composer", "verifier"])
    t.add_argument("--benchmark", required=True, choices=sorted(SPLITS))
    t.add_argument("--category", default="", help="Fashion-IQ category: dress, shirt or toptee")
    t.add_argument("--backbone", required=True, choices=sorted(CLIP_SPECS))
    t.add_argument("--composer-bank", default="",
                   help="verifier: composer skillbank that retrieves the Top-200 pools (empty: initial prompt)")
    t.add_argument("--teacher-url", default="", help="OpenAI-compatible endpoint of the inducer")
    t.add_argument("--teacher-model", default=TEACHER_MODEL)
    t.add_argument("--teacher-key-env", default=TEACHER_KEY_ENV,
                   help="environment variable that holds the inducer API key")
    t.add_argument("--teacher-cache", default="", help="inducer response cache (default: WORKDIR/teacher_cache.jsonl)")
    t.add_argument("--teacher-inflight", type=int, default=8)
    t.add_argument("--samples", type=int, default=8, help="composer: sampled descriptions per query")
    t.add_argument("--temperature", type=float, default=1.2, help="composer: sampling temperature")
    t.add_argument("--sample-seed", type=int, default=0, help="composer: sampling seed sent with every request")
    t.add_argument("--out", default="", help="candidates file (default: WORKDIR/<role>_candidates.json)")
    t.add_argument("--data-root", required=True)
    t.add_argument("--index-root", default=None)
    t.add_argument("--clip-checkpoint", default="")
    t.add_argument("--no-verify-checkpoint", action="store_true")
    t.add_argument("--device", default="cuda")
    t.add_argument("--endpoints", default="")
    t.add_argument("--model", default=TARGET_MODEL)
    t.add_argument("--long-endpoints", default="")
    t.add_argument("--long-threshold", type=int, default=0)
    t.add_argument("--long-inflight", type=int, default=2)
    t.add_argument("--cache-dir", default="")
    t.add_argument("--no-request-cache", action="store_true")
    t.add_argument("--workdir", required=True)
    t.add_argument("--image-mode", default="file", choices=["file", "b64"])
    t.add_argument("--maxside", type=int, default=0)
    t.add_argument("--composer-inflight", type=int, default=1)
    t.add_argument("--verifier-inflight", type=int, default=8)
    t.add_argument("--query-workers", type=int, default=8)
    t.add_argument("--limit-queries", type=int, default=0, help="smoke test: first N queries")
    t.set_defaults(func=stage1)

    b = sub.add_parser("build-index", help="encode a benchmark gallery with the frozen OpenCLIP image encoder")
    b.add_argument("--benchmark", required=True, choices=sorted(SPLITS))
    b.add_argument("--split", required=True, help="circo: val; cirr: val or test; fashioniq: train or val")
    b.add_argument("--category", default="")
    b.add_argument("--backbone", required=True, choices=sorted(CLIP_SPECS))
    b.add_argument("--clip-checkpoint", required=True)
    b.add_argument("--no-verify-checkpoint", action="store_true")
    b.add_argument("--data-root", required=True)
    b.add_argument("--index-root", default=None, help="output root (default: the data root)")
    b.add_argument("--galleries", default="", help="directory with the gallery name lists")
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=8)
    b.set_defaults(func=build_index_command)

    v = sub.add_parser("validate", help="check the shipped skillbanks and prompt constants")
    v.add_argument("--root", default=".")
    v.set_defaults(func=validate)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
