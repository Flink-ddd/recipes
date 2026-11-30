#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only, non-executing topology contract for full DSV4 TP8/PP cross-node candidates.

Validates desired geometry, not framework support or real GPU/FP32 acceptance.
"""

import argparse
import json
from pathlib import Path

EXPECTED = {
    "M2-1": (2, 2, 1, (1, 1), (4, 4)),
    "M2-2": (2, 2, 2, (1, 1), (8, 8)),
    "M2-3": (2, 4, 2, (2, 2), (8, 8)),
    "M4-1": (4, 2, 1, (1, 1, 0, 0), (2, 2, 2, 2)),
    "M4-2": (4, 2, 4, (1, 1, 0, 0), (8, 8, 8, 8)),
    "M4-3": (4, 4, 4, (1, 1, 1, 1), (8, 8, 8, 8)),
}

KNOWN_BLOCKERS = [
    "RL-Kernel rollout currently accepts PP>=1 with TP1 OR PP1 with TP1/2/4/8; TP8+PP2/PP4 is NOT implemented in the strict path.",
    "M2-1 and M4-1 require TP8 ranks split across nodes within a single PP stage: actual cross-node tensor-parallel collectives must be implemented and validated.",
    "verl strict trainer still checks fixed PP ranks [0,1] and has two-/four-GPU metrics; extend dynamic stage readback and audit to PP4.",
    "Actor PP2 vs Rollout PP4 requires original 43L checkpoint stage remapping and complete checked weight synchronization.",
    "Full 43L original DSV4 MoE/quantization, tokenizer, DAPO reward, memory footprint, and cross-node RCCL FP32 bitwise properties remain unverified.",
    "These configs are candidate geometry only; DO NOT launch production training or mark numerical PASS from this validator.",
]


def validate(c, *, require_site=False):
    if c.get("schema_version") != 1 or c.get("family") != "dsv4-full-43l-no-dp-TP8-PP":
        raise ValueError("expected full-43l-no-dp TP8/PP candidate schema v1")
    name = c.get("name")
    if name not in EXPECTED:
        raise ValueError("unknown candidate")
    nnodes, actor_pp, rollout_pp, actor_gpus, rollout_gpus = EXPECTED[name]
    if c.get("scope") != "CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED":
        raise ValueError("candidate must not claim GPU acceptance")
    h = c["hardware"]
    if h.get("nodes") != nnodes or h.get("gpus_per_node") != 8:
        raise ValueError("expected selected 2/4 nodes, eight physical GPUs per node")
    if c["model"].get("original_layers") != 43 or c["model"].get("mtp") is not False:
        raise ValueError("full original 43-layer checkpoint, MTP disabled, required")
    if (
        c["dataset"].get("name") != "DAPO-Math-17k"
        or c["dataset"].get("reward") != "ORIGINAL_NATIVE_MATH_REWARD"
    ):
        raise ValueError("real native DAPO mathematics and reward are required")
    a, r = c["actor"], c["rollout"]
    for key, val in dict(tp=1, pp=actor_pp, ep=1, etp=1, cp=1, dense_dp=1, expert_dp=1).items():
        if type(a.get(key)) is not int or a[key] != val:
            raise ValueError(f"actor {key} must be {val}; no DP/TP/EP fallback")
    for key, val in dict(tp=8, pp=rollout_pp, ep=1, cp=1, dp=1).items():
        if type(r.get(key)) is not int or r[key] != val:
            raise ValueError(f"rollout {key} must be {val}; no DP/TP/EP fallback")
    for role, conf, expected_layers in (("actor", a, actor_pp), ("rollout", r, rollout_pp)):
        split = conf.get("layer_split")
        if (
            not isinstance(split, list)
            or len(split) != expected_layers
            or any(type(v) is not int or v <= 0 for v in split)
            or sum(split) != 43
        ):
            raise ValueError(f"{role} split must cover 43 layers exactly once")
        if split[0] < 3:
            raise ValueError(f"{role} stage 0 must include all three hash-routed layers")
    if r["tp"] * r["pp"] * r["dp"] != sum(rollout_gpus):
        raise ValueError("rollout rank allocation must equal TP × PP × DP")
    if a["tp"] * a["pp"] * a["dense_dp"] != sum(actor_gpus):
        raise ValueError("actor rank allocation must equal TP × PP × DP")
    phases = []
    for role, config, expected in (("actor", a, actor_gpus), ("rollout", r, rollout_gpus)):
        p = config.get("physical_assignments")
        if (
            not isinstance(p, list)
            or len(p) != nnodes
            or [entry.get("node") for entry in p] != list(range(nnodes))
        ):
            raise ValueError(f"{role}: node ordering or cardinality differs")
        actual = []
        for entry in p:
            ids = entry.get("gpus")
            if (
                not isinstance(ids, list)
                or any(type(g) is not int or g not in range(8) for g in ids)
                or len(ids) != len(set(ids))
            ):
                raise ValueError(f"{role}: GPU ordinals must be unique local values 0..7")
            actual.append(len(ids))
        if tuple(actual) != expected:
            raise ValueError(f"{role}: physical GPU allocation {actual} differs from proposed {expected}")
        phases.append(sum(actual))
    strategy = c.get("strategy", {})
    if (
        strategy.get("actor_rollout_phase_reuse") is not True
        or strategy.get("one_rollout_instance") is not True
    ):
        raise ValueError("requires serialized actor/rollout physical GPU reuse, one rollout model")
    if c["grpo"].get("effective_updates") != 3 or c["grpo"].get("kl_loss") is not False:
        raise ValueError("three effective updates, KL disabled in strict bootstrap path")
    if require_site:
        s = c["site"]
        if any(
            str(v).startswith("REPLACE")
            for v in s["node_ips"] + [s["network_interface"], s["shared_work_dir"]]
        ):
            raise ValueError("complete actual site IPs/network/workdir before GPU deployment")
        if s["rdma"] == "VERIFY_WITH_CLUSTER_ADMIN":
            raise ValueError("RDMA requires an explicit site decision")
    return {
        "candidate": name,
        "topology_cpu_check": "PASS",
        "gpu_bitwise_validation": "NOT_RUN",
        "actual_gpu_execution_allowed": False,
        "allocated_nodes": nnodes,
        "available_physical_gpus": 8 * nnodes,
        "actor_phase_active_gpus": phases[0],
        "rollout_phase_active_gpus": phases[1],
        "peak_active_gpus": max(phases),
        "actor_pp": actor_pp,
        "rollout_pp": rollout_pp,
        "rollout_tp": 8,
        "dense_dp": 1,
        "rollout_dp": 1,
        "blocking_requirements": KNOWN_BLOCKERS,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--check-site", action="store_true")
    ap.add_argument("--output", type=Path)
    opts = ap.parse_args()
    data = validate(json.loads(opts.config.read_text()), require_site=opts.check_site)
    content = json.dumps(data, indent=2) + "\n"
    if opts.output:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        opts.output.write_text(content)
        print(opts.output)
    else:
        print(content)


if __name__ == "__main__":
    main()
