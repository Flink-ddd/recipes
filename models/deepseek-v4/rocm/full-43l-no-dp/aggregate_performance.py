#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a full-depth DSV4 ROCm performance matrix from real AMD GPU receipts.

CPU-only report postprocessing. Missing results remain NOT_RUN/N/A; synthetic
metrics are never filled. This tool does not execute GPU training or verification.
"""

import argparse
import csv
import hashlib
import json
import math
import runpy
from pathlib import Path

NAMES = ("M4-1", "M4-2", "M4-3", "M4-4", "M4-5")
TWO_NODE_NAMES = ("M2F-1", "M2F-2", "M2F-3", "M2F-4", "M2F-5")
# actor EP, rollout TP, rollout PP, engine count
LAYOUTS = {
    "M4-1": (8, 8, 1, 4),
    "M4-2": (8, 4, 1, 8),
    "M4-3": (4, 8, 1, 4),
    "M4-4": (8, 8, 1, 4),
    "M4-5": (8, 8, 1, 4),
    "M2F-1": (8, 8, 1, 2),
    "M2F-2": (8, 4, 1, 4),
    "M2F-3": (4, 8, 1, 2),
    "M2F-4": (8, 8, 1, 2),
    "M2F-5": (8, 8, 1, 2),
}
_topology_path = Path(__file__).resolve().parent / "topology-matrix/check.py"
expected_rank_maps = runpy.run_path(str(_topology_path))["expected_rank_maps"]
COLUMNS = (
    "group",
    "priority",
    "status",
    "actor_tp_pp_ep",
    "actor_gpus",
    "rollout_tp_pp_ep",
    "rollout_engines",
    "rollout_gpus",
    "actor_ep_placement",
    "rollout_tp_placement",
    "actual_rank_map_verified",
    "effective_updates",
    "compared_tokens",
    "mismatches",
    "cross_config_actor_compared_tokens",
    "cross_config_actor_mismatches",
    "cross_config_rollout_compared_tokens",
    "cross_config_rollout_mismatches",
    "reference_manifest_sha256",
    "model_sha256",
    "dataset_sha256",
    "benchmark_steps",
    "logical_output_tokens_per_second",
    "end_to_end_seconds_per_step",
    "rollout_seconds_per_step",
    "actor_logprob_seconds_per_step",
    "actor_train_seconds_per_step",
    "sync_seconds_per_step",
    "rccl_seconds_per_step",
    "peak_hbm_gib",
    "hardware",
    "image_digest",
    "reason",
)
TIME_FIELDS = (
    ("end_to_end_seconds_total", "end_to_end_seconds_per_step"),
    ("rollout_seconds_total", "rollout_seconds_per_step"),
    ("actor_logprob_seconds_total", "actor_logprob_seconds_per_step"),
    ("actor_train_seconds_total", "actor_train_seconds_per_step"),
    ("sync_seconds_total", "sync_seconds_per_step"),
    ("rccl_seconds_total", "rccl_seconds_per_step"),
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def is_number(value, *, positive=False):
    return type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def empty(name):
    ep, tp, pp, engines = LAYOUTS[name]
    nodes = 2 if name in TWO_NODE_NAMES else 4
    gpu_count = nodes * 8
    row = dict.fromkeys(COLUMNS, "N/A")
    row.update(
        group=name,
        status="NOT_RUN",
        priority="REQUIRED" if name.endswith(("-1", "-2", "-3")) else "OPTIONAL",
        actor_tp_pp_ep=f"1/{nodes}/{ep}",
        actor_gpus=gpu_count,
        rollout_tp_pp_ep=f"{tp}/{pp}/1",
        rollout_engines=engines,
        rollout_gpus=gpu_count,
        actor_ep_placement="CROSS_NODE_4_PLUS_4" if name.endswith("-5") else "NODE_LOCAL",
        rollout_tp_placement="CROSS_NODE_4_PLUS_4" if name.endswith("-4") else "NODE_LOCAL",
        reason="no accepted AMD receipt provided",
    )
    return row


def collect(path, name):
    data = json.loads(Path(path).read_text())
    require(data.get("group") == name, f"{path}: group does not match {name}")
    ep, tp, pp, engines = LAYOUTS[name]
    nodes = 2 if name in TWO_NODE_NAMES else 4
    gpu_count = nodes * 8
    reference_group = "M2F-1" if nodes == 2 else "M4-1"
    require(data.get("matrix_schema_version") == 4, f"{name}: require matrix schema v4")
    require(data.get("actor_tp_pp_ep") == [1, nodes, ep], f"{name}: Actor topology differs")
    require(data.get("rollout_tp_pp_ep") == [tp, pp, 1], f"{name}: Rollout topology differs")
    require(data.get("rollout_engines") == engines, f"{name}: Rollout engine count differs")
    require(data.get("gpu_count") == gpu_count, f"{name}: all {gpu_count} physical GPUs are required")
    status = data.get("status")
    require(status in ("NOT_RUN", "BLOCKED", "FAIL", "PASS"), f"{name}: invalid status")
    row = empty(name)
    row.update(status=status, reason=str(data.get("reason") or "N/A"))
    if status != "PASS":
        # A failed/partial diagnostic must not receive official performance
        # numbers or qualify as a GPU-validated throughput comparison.
        return row

    require(data.get("actual_rank_maps") == expected_rank_maps(name), f"{name}: actual rank maps differ")
    require(
        data.get("communicator_membership_verified") is True,
        f"{name}: actual communicator membership not verified",
    )
    numerical = data.get("numerical") or {}
    require(numerical.get("effective_updates") == 3, f"{name}: require three effective updates")
    require(numerical.get("mismatches") == 0, f"{name}: nonzero FP32 mismatches")
    require(numerical.get("fresh_fixed_audit") is True, f"{name}: fresh/fixed audits missing")
    require(numerical.get("all_engines_verified") is True, f"{name}: incomplete Rollout engine receipts")
    require(
        type(numerical.get("compared_tokens")) is int and numerical["compared_tokens"] > 0,
        f"{name}: compared response-token count required",
    )
    cross = numerical.get("cross_config") or {}
    require(cross.get("reference_group") == reference_group, f"{name}: missing {reference_group} reference")
    manifest = cross.get("reference_manifest_sha256")
    require(
        isinstance(manifest, str) and len(manifest) == 64 and all(c in "0123456789abcdef" for c in manifest),
        f"{name}: invalid reference manifest digest",
    )
    for role in ("actor", "rollout"):
        count = cross.get(f"{role}_compared_tokens")
        require(type(count) is int and count > 0, f"{name}: missing cross-config {role} tokens")
        mismatches = cross.get(f"{role}_mismatches")
        require(type(mismatches) is int and mismatches == 0, f"{name}: cross-config {role} mismatches")
    evidence = data.get("evidence") or {}
    for field in ("model_sha256", "dataset_sha256", "image_digest", "recipe_commit"):
        value = evidence.get(field)
        if field == "image_digest":
            require(isinstance(value, str) and value.startswith("sha256:"), f"{name}: image digest missing")
            value = value.removeprefix("sha256:")
        expected_chars = 40 if field == "recipe_commit" else 64
        require(
            isinstance(value, str) and len(value) == expected_chars,
            f"{name}: {field} is not a complete digest",
        )
        require(all(c in "0123456789abcdef" for c in value), f"{name}: {field} is not hex")
    verifier = Path(str(evidence.get("independent_verifier_file", "")))
    require(verifier.is_file(), f"{name}: independent verifier artifact missing")
    require(
        sha256_file(verifier) == evidence.get("independent_verifier_sha256"),
        f"{name}: independent verifier digest mismatch",
    )

    bench = data.get("benchmark") or {}
    require(bench.get("status") == "PASS", f"{name}: steady-state benchmark missing")
    require(bench.get("warmup_steps") == 5, f"{name}: five warmup steps required")
    require(bench.get("measured_steps") == 20, f"{name}: twenty measured steps required")
    require(
        type(bench.get("logical_output_tokens")) is int and bench["logical_output_tokens"] > 0,
        f"{name}: real logical output tokens required",
    )
    require(
        is_number(bench.get("measured_wall_seconds"), positive=True), f"{name}: measured wall seconds missing"
    )
    require(is_number(bench.get("peak_hbm_gib"), positive=True), f"{name}: actual peak GPU HBM required")
    for source, _ in TIME_FIELDS:
        require(is_number(bench.get(source)), f"{name}: missing real {source}")

    row.update(
        actual_rank_map_verified=True,
        effective_updates=3,
        compared_tokens=numerical["compared_tokens"],
        mismatches=0,
        cross_config_actor_compared_tokens=cross["actor_compared_tokens"],
        cross_config_actor_mismatches=0,
        cross_config_rollout_compared_tokens=cross["rollout_compared_tokens"],
        cross_config_rollout_mismatches=0,
        reference_manifest_sha256=manifest,
        model_sha256=evidence["model_sha256"],
        dataset_sha256=evidence["dataset_sha256"],
        benchmark_steps=20,
        logical_output_tokens_per_second=round(
            bench["logical_output_tokens"] / bench["measured_wall_seconds"], 3
        ),
        peak_hbm_gib=round(bench["peak_hbm_gib"], 3),
        hardware=str(data.get("hardware", "N/A")),
        image_digest=evidence["image_digest"],
        reason="N/A",
    )
    for field, target in TIME_FIELDS:
        row[target] = round(bench[field] / 20, 3)
    return row


def run(directory, output, *, matrix="m4"):
    if matrix not in ("m4", "m2f"):
        raise ValueError("expected m4 or m2f matrix")
    names = TWO_NODE_NAMES if matrix == "m2f" else NAMES
    directory = Path(directory)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for group in names:
        path = directory / f"{group.lower()}.json"
        records.append(collect(path, group) if path.is_file() else empty(group))
    reference = records[0]
    for row in records[1:]:
        if row["status"] == "PASS":
            require(reference["status"] == "PASS", f"{row['group']}: accepted {names[0]} reference required")
            for key in ("reference_manifest_sha256", "model_sha256", "dataset_sha256"):
                require(row[key] == reference[key], f"{row['group']}: reference {key} differs")
    with (output / "matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    (output / "matrix.json").write_text(json.dumps(records, indent=2) + "\n")
    title = "two-node" if matrix == "m2f" else "four-node"
    scope = (
        "16-GPU matrix: required M2F-1–M2F-3; optional M2F-4/M2F-5."
        if matrix == "m2f"
        else "32-GPU Matrix A: required M4-1–M4-3; optional M4-4/M4-5."
    )
    md = [
        f"# DSV4 ROCm {title} consistency and performance",
        "",
        scope + " N/A means no accepted GPU receipt.",
        "",
        "| Group | Priority | Status | Actor | Rollout | EP placement | TP placement | Engines | Mismatches | Cross Actor | Cross Rollout | Tokens/s | E2E s/step | Peak HBM GiB |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        md.append(
            f"| {r['group']} | {r['priority']} | {r['status']} | {r['actor_tp_pp_ep']} | {r['rollout_tp_pp_ep']} | {r['actor_ep_placement']} | {r['rollout_tp_placement']} | {r['rollout_engines']}"
            f" | {r['mismatches']} | {r['cross_config_actor_mismatches']} | {r['cross_config_rollout_mismatches']} | {r['logical_output_tokens_per_second']}"
            f" | {r['end_to_end_seconds_per_step']} | {r['peak_hbm_gib']} |"
        )
    delivery_status = "PASS" if all(r["status"] == "PASS" for r in records[:3]) else "INCOMPLETE"
    md.extend(
        [
            "",
            f"Required delivery: {delivery_status}",
            "Only independently verified full-model PASS records publish throughput metrics.",
            "No native verl speedup is inferred without a matched baseline on the same hardware.",
            "",
        ]
    )
    (output / "matrix.md").write_text("\n".join(md))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix", choices=("m4", "m2f"), default="m4")
    opts = parser.parse_args()
    rows = run(opts.receipts, opts.output, matrix=opts.matrix)
    print(json.dumps({item["group"]: item["status"] for item in rows}, indent=2))


if __name__ == "__main__":
    main()
