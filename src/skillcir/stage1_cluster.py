from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

from .stage1_prompts import GROUP_NAMING, GROUPING, GROUPING_AUDIT, GROUPING_REPAIR

PROPOSALS = 5
REPEATS = 2
AUDITS = 3
PROPOSAL_THRESHOLD = 0.6
FINAL_THRESHOLD = 1.0
PARSE_ATTEMPTS = 3

Ask = Callable[[str, str, int], str]


def extract_array(raw: str) -> list:
    match = re.search(r"\[.*\]", raw, re.S)
    if not match:
        raise ValueError("response contains no JSON array")
    value = json.loads(match.group(0))
    if not isinstance(value, list):
        raise ValueError("response JSON is not an array")
    return value


def ask_array(ask: Ask, prompt: str, key: str, max_tokens: int,
              validator: Callable[[list], Any]) -> tuple[Any, list, list[dict[str, str]]]:
    errors = []
    for attempt in range(1, PARSE_ATTEMPTS + 1):
        raw = ask(prompt, f"{key}:attempt{attempt:02d}", max_tokens)
        try:
            array = extract_array(raw)
            return validator(array), array, errors
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            errors.append({"attempt": attempt, "error": f"{type(error).__name__}: {error}"})
    raise RuntimeError(f"no valid structured response for {key}: {errors}")


def numbered(rows: Sequence[dict[str, Any]]) -> str:
    return "\n".join(f"{index}. {row['rule']}" for index, row in enumerate(rows, 1))


def proposal_prompt(rows: Sequence[dict[str, Any]]) -> str:
    return GROUPING.format(n=len(rows)) + "\n\nConsiderations:\n" + numbered(rows)


def parse_proposal(array: list, n_sources: int) -> list[dict[str, Any]]:
    seen: set[int] = set()
    clusters = []
    for item in array:
        members = []
        for value in item.get("members", []):
            if not str(value).isdigit():
                raise ValueError(f"non-integer source number {value!r}")
            source = int(value)
            if not 1 <= source <= n_sources:
                raise ValueError(f"out-of-range source number {source}")
            if source in seen:
                raise ValueError(f"duplicate source number {source}")
            seen.add(source)
            members.append(source)
        rule = str(item.get("rule", "")).strip()
        if not members or not rule:
            raise ValueError("empty cluster or merged rule")
        clusters.append({"members": sorted(members), "rule": rule})
    return sorted(clusters, key=lambda value: (-len(value["members"]), value["members"]))


def raw_members(array: list) -> set[int]:
    return {int(value) for item in array for value in item.get("members", []) if str(value).isdigit()}


def repair_prompt(rows: Sequence[dict[str, Any]], clusters: Sequence[dict[str, Any]],
                  missing: Sequence[int]) -> str:
    cluster_body = "\n".join(f"C{index:02d}: {cluster['rule']}" for index, cluster in enumerate(clusters, 1))
    missing_body = "\n".join(f"Source {source}: {rows[source - 1]['rule']}" for source in missing)
    return GROUPING_REPAIR.format(clusters=cluster_body, missing=missing_body)


def parse_repair(array: list, missing: Sequence[int], n_clusters: int) -> list[dict[str, Any]]:
    by_source: dict[int, dict[str, Any]] = {}
    for item in array:
        value = item.get("source")
        if not str(value).isdigit():
            raise ValueError(f"repair has non-integer source {value!r}")
        source = int(value)
        if source in by_source:
            raise ValueError(f"repair duplicates source {source}")
        assignment = str(item.get("assignment", "")).strip().upper()
        match = re.fullmatch(r"([CN])(\d+)", assignment)
        if not match:
            raise ValueError(f"repair has invalid assignment {assignment!r}")
        if match.group(1) == "C" and not 1 <= int(match.group(2)) <= n_clusters:
            raise ValueError(f"repair references unknown cluster {assignment}")
        by_source[source] = {"source": source, "assignment": assignment,
                             "reason": str(item.get("reason", "")).strip()}
    if set(by_source) != set(missing):
        raise ValueError("repair does not exactly cover omitted source numbers")
    return [by_source[source] for source in missing]


def apply_repair(clusters: Sequence[dict[str, Any]], assignments: Sequence[dict[str, Any]],
                 rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    repaired = [{"members": list(cluster["members"]), "rule": cluster["rule"]} for cluster in clusters]
    new_groups: dict[str, list[int]] = {}
    for item in assignments:
        assignment = item["assignment"]
        if assignment.startswith("C"):
            repaired[int(assignment[1:]) - 1]["members"].append(item["source"])
        else:
            new_groups.setdefault(assignment, []).append(item["source"])
    for label in sorted(new_groups, key=lambda value: int(value[1:])):
        members = sorted(new_groups[label])
        repaired.append({"members": members, "rule": str(rows[members[0] - 1]["rule"]).strip(),
                         "repair_group": label})
    for cluster in repaired:
        cluster["members"] = sorted(cluster["members"])
    seen = [source for cluster in repaired for source in cluster["members"]]
    if sorted(seen) != list(range(1, len(rows) + 1)) or len(seen) != len(set(seen)):
        raise ValueError("repaired proposal does not exactly cover all sources once")
    return sorted(repaired, key=lambda value: (-len(value["members"]), value["members"]))


def coassociation(proposals: Sequence[Sequence[dict[str, Any]]], n_sources: int) -> list[list[float]]:
    counts = [[0 for _ in range(n_sources)] for _ in range(n_sources)]
    for proposal in proposals:
        for cluster in proposal:
            members = [source - 1 for source in cluster["members"]]
            for left in members:
                for right in members:
                    counts[left][right] += 1
    return [[counts[i][j] / len(proposals) for j in range(n_sources)] for i in range(n_sources)]


def complete_link_partition(matrix: Sequence[Sequence[float]], threshold: float) -> list[list[int]]:
    groups = [{index} for index in range(1, len(matrix) + 1)]
    while True:
        choices = []
        for left in range(len(groups)):
            for right in range(left + 1, len(groups)):
                values = [matrix[i - 1][j - 1] for i in groups[left] for j in groups[right]]
                minimum = min(values)
                if minimum + 1e-12 < threshold:
                    continue
                average = sum(values) / len(values)
                merged = tuple(sorted(groups[left] | groups[right]))
                choices.append((-minimum, -average, merged, left, right))
        if not choices:
            break
        _, _, _, left, right = min(choices)
        groups[left] |= groups[right]
        groups.pop(right)
    return sorted([sorted(group) for group in groups], key=lambda value: (-len(value), value))


def cluster_blocks(rows: Sequence[dict[str, Any]], groups: Sequence[Sequence[int]], label: str) -> str:
    blocks = []
    for index, group in enumerate(groups, 1):
        body = "\n".join(f"- Source {source}: {rows[source - 1]['rule']}" for source in group)
        blocks.append(f"Cluster C{index:02d} ({label} {list(group)}):\n{body}")
    return "\n\n".join(blocks)


def audit_prompt(module: str, rows: Sequence[dict[str, Any]], groups: Sequence[Sequence[int]]) -> str:
    return GROUPING_AUDIT.format(module=module, blocks=cluster_blocks(rows, groups, "members"))


def parse_audit(array: list, provisional: Sequence[Sequence[int]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for item in array:
        cluster_id = str(item.get("cluster_id", "")).strip().upper()
        if cluster_id in by_id:
            raise ValueError(f"duplicate audit cluster {cluster_id}")
        by_id[cluster_id] = item
    expected_ids = {f"C{index:02d}" for index in range(1, len(provisional) + 1)}
    if set(by_id) != expected_ids:
        raise ValueError(f"audit cluster coverage mismatch missing={sorted(expected_ids - set(by_id))} "
                         f"extra={sorted(set(by_id) - expected_ids)}")
    normalized = []
    for index, expected_members in enumerate(provisional, 1):
        cluster_id = f"C{index:02d}"
        item = by_id[cluster_id]
        decision = str(item.get("decision", "")).strip().lower()
        if decision not in {"keep", "split"}:
            raise ValueError(f"bad decision for {cluster_id}: {decision!r}")
        groups = []
        seen: set[int] = set()
        for raw_group in item.get("groups", []):
            group = []
            for value in raw_group:
                if not str(value).isdigit():
                    raise ValueError(f"{cluster_id}: non-integer member {value!r}")
                source = int(value)
                if source in seen:
                    raise ValueError(f"{cluster_id}: duplicate member {source}")
                seen.add(source)
                group.append(source)
            if not group:
                raise ValueError(f"{cluster_id}: empty split group")
            groups.append(sorted(group))
        if seen != set(expected_members):
            raise ValueError(f"{cluster_id}: member coverage mismatch")
        groups = sorted(groups, key=lambda value: (-len(value), value))
        if decision == "keep" and groups != [sorted(expected_members)]:
            raise ValueError(f"{cluster_id}: keep must preserve the original cluster")
        if decision == "split" and len(groups) < 2:
            raise ValueError(f"{cluster_id}: split requires at least two groups")
        normalized.append({"cluster_id": cluster_id, "decision": decision, "groups": groups,
                           "reason": str(item.get("reason", "")).strip()})
    return normalized


def audit_intersection(provisional: Sequence[Sequence[int]],
                       audits: Sequence[Sequence[dict[str, Any]]]) -> list[list[int]]:
    final_groups = []
    for cluster_index, provisional_group in enumerate(provisional):
        audit_maps = []
        for audit in audits:
            source_to_group = {}
            for group in audit[cluster_index]["groups"]:
                for source in group:
                    source_to_group[source] = tuple(group)
            audit_maps.append(source_to_group)
        grouped: dict[tuple, list[int]] = {}
        for source in provisional_group:
            grouped.setdefault(tuple(mapping[source] for mapping in audit_maps), []).append(source)
        final_groups.extend(grouped.values())
    return sorted([sorted(group) for group in final_groups], key=lambda value: (-len(value), value))


def partition_intersection(partitions: Sequence[Sequence[Sequence[int]]], n_sources: int) -> list[list[int]]:
    source_maps = []
    for partition in partitions:
        mapping = {}
        for group in partition:
            signature = tuple(sorted(group))
            for source in group:
                if source in mapping:
                    raise ValueError(f"duplicate source {source} in a partition")
                mapping[source] = signature
        if set(mapping) != set(range(1, n_sources + 1)):
            raise ValueError("partition does not exactly cover all sources")
        source_maps.append(mapping)
    groups: dict[tuple, list[int]] = {}
    for source in range(1, n_sources + 1):
        groups.setdefault(tuple(mapping[source] for mapping in source_maps), []).append(source)
    return sorted(groups.values(), key=lambda value: (-len(value), value))


def naming_prompt(module: str, rows: Sequence[dict[str, Any]], groups: Sequence[Sequence[int]]) -> str:
    return GROUP_NAMING.format(module=module, blocks=cluster_blocks(rows, groups, "fixed members"))


def parse_names(array: list, n_clusters: int) -> list[str]:
    by_id = {}
    for item in array:
        cluster_id = str(item.get("cluster_id", "")).strip().upper()
        rule = str(item.get("rule", "")).strip()
        if cluster_id in by_id or not rule:
            raise ValueError(f"invalid or duplicate named cluster {cluster_id}")
        by_id[cluster_id] = rule
    expected = [f"C{index:02d}" for index in range(1, n_clusters + 1)]
    if set(by_id) != set(expected):
        raise ValueError("naming response cluster ids do not match frozen groups")
    return [by_id[cluster_id] for cluster_id in expected]


def module_candidates(module: str, rows: Sequence[dict[str, Any]], groups: Sequence[Sequence[int]],
                      names: Sequence[str]) -> list[dict[str, Any]]:
    return [{"rule": name, "count": len(group), "members": [str(rows[s - 1]["query_id"]) for s in group],
             "source_numbers": list(group), "source_rules": [str(rows[s - 1]["rule"]).strip() for s in group],
             "polarity": module} for group, name in zip(groups, names)]


def consensus_module(module: str, rows: Sequence[dict[str, Any]], ask: Ask, key: str,
                     log: Callable[[str], None] = print) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n = len(rows)
    record: dict[str, Any] = {"module": module, "sources": n, "repeats": []}
    if not n:
        return [], record
    prompt = proposal_prompt(rows)
    audited, matrices = [], []
    for repeat in range(1, REPEATS + 1):
        proposals, coverage = [], []
        for index in range(1, PROPOSALS + 1):
            stem = f"{key}:repeat{repeat:02d}:proposal{index:02d}"
            proposal, array, errors = ask_array(ask, prompt, stem, 8000, lambda a: parse_proposal(a, n))
            missing = sorted(set(range(1, n + 1)) - raw_members(array))
            if missing:
                assignments, _, _ = ask_array(ask, repair_prompt(rows, proposal, missing), f"{stem}:repair", 3000,
                                              lambda a, m=missing, c=len(proposal): parse_repair(a, m, c))
                proposal = apply_repair(proposal, assignments, rows)
            proposals.append(proposal)
            coverage.append({"proposal": index, "clusters": len(proposal), "repaired": missing,
                             "parse_errors": errors})
        matrix = coassociation(proposals, n)
        provisional = complete_link_partition(matrix, PROPOSAL_THRESHOLD)
        audits = []
        for index in range(1, AUDITS + 1):
            audit, _, _ = ask_array(ask, audit_prompt(module, rows, provisional),
                                    f"{key}:repeat{repeat:02d}:audit{index:02d}", 10000,
                                    lambda a, p=provisional: parse_audit(a, p))
            audits.append(audit)
        final = audit_intersection(provisional, audits)
        audited.append(final)
        matrices.append(matrix)
        record["repeats"].append({"proposals": proposals, "coverage": coverage, "coassociation": matrix,
                                  "provisional": provisional, "audits": audits, "audited": final})
        log(f"[stage1 {module}] repeat {repeat}: {n} sources -> {len(provisional)} consensus clusters -> "
            f"{len(final)} after {AUDITS} audits")
    stable = partition_intersection(audited, n)
    strict = partition_intersection([complete_link_partition(m, FINAL_THRESHOLD) for m in matrices], n)
    groups = partition_intersection([stable, strict], n)
    names, _, _ = ask_array(ask, naming_prompt(module, rows, groups), f"{key}:naming", 4000,
                            lambda a, c=len(groups): parse_names(a, c))
    record.update(stable=stable, strict=strict, groups=groups, names=names)
    log(f"[stage1 {module}] stable {len(stable)} clusters, unanimous {len(strict)}, final {len(groups)}")
    return module_candidates(module, rows, groups, names), record


def combine(allowance: Sequence[dict[str, Any]], tightening: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(list(allowance) + list(tightening),
                  key=lambda value: (-value["count"], value["polarity"], value["source_numbers"]))
