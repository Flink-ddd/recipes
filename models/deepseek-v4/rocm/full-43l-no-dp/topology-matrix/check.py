#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only, non-executing topology contract for full DSV4 TP8/PP cross-node candidates.

Validates desired geometry, not framework support or real GPU/FP32 acceptance.
"""

import argparse
import ipaddress
import json
from pathlib import Path

EXPECTED = {
    "M2-1": (2, 2, 1, (1, 1), (4, 4)),
    "M2-2": (2, 2, 2, (1, 1), (8, 8)),
    "M2-3": (2, 4, 2, (2, 2), (8, 8)),
}

KNOWN_BLOCKERS = [
    "RL-Kernel rollout currently accepts PP>=1 with TP1 OR PP1 with TP1/2/4/8; TP8+PP2/PP4 is NOT implemented in the strict path.",
    "M2-1 and the archived four-node diagnostic require cross-host TP8 collectives; the new M4-1 has four node-local TP8 engines.",
    "verl strict trainer still checks fixed PP ranks [0,1] and has two-/four-GPU metrics; extend dynamic stage readback and audit to PP4.",
    "Actor PP2 vs Rollout PP4 requires original 43L checkpoint stage remapping and complete checked weight synchronization.",
    "Full 43L original DSV4 MoE/quantization, tokenizer, DAPO reward, memory footprint, and cross-node RCCL FP32 bitwise properties remain unverified.",
    "These configs are candidate geometry only; DO NOT launch production training or mark numerical PASS from this validator.",
]


# Full-model, 32-GPU unified TP/EP/PP matrix. The M2-1..M2-3 diagnostic geometry
# remains on its original schema; neither set is a runnable GPU launcher.
# actor_ep, rollout_tp, rollout_pp, engines, layer split
M4_LAYOUTS = {
    "M4-1": (8, 8, 1, 4, [43]),
    "M4-2": (8, 4, 1, 8, [43]),
    "M4-3": (4, 8, 1, 4, [43]),
    "M4-4": (8, 8, 1, 4, [43]),
    "M4-5": (8, 8, 1, 4, [43]),
}
M2F_LAYOUTS = {
    "M2F-1": (8, 8, 1, 2, [43]),
    "M2F-2": (8, 4, 1, 4, [43]),
    "M2F-3": (4, 8, 1, 2, [43]),
    "M2F-4": (8, 8, 1, 2, [43]),
    "M2F-5": (8, 8, 1, 2, [43]),
}
M4_BLOCKERS = [
    "Actor TP1/PP4/EP8 or EP4 on 32 GPUs must be adapted and memory-qualified on actual MI308X.",
    "Full-model strict Actor/Rollout calculations and original expert routing remain GPU-unverified.",
    "Multiple TP4/TP8 rollout engines and cross-node TP/EP placement need real distributed execution and readback.",
    "All rollout engines must independently match actor raw-FP32 logprobs at each weight version.",
    "RCCL, staged weight synchronization, optimizer continuity and throughput remain unqualified.",
    "CPU preflight is never proof of full-model math training, bitwise equality or performance.",
]


def local_rank_groups(size, nodes=4):
    groups = []
    for node in range(nodes):
        for start in range(0, 8, size):
            groups.append([[node, start + rank] for rank in range(size)])
    return groups


def cross_node_rank_groups(nodes=4):
    groups = []
    for group in range(nodes):
        groups.append([[2 * (group // 2) + rank // 4, 4 * (group % 2) + rank % 4] for rank in range(8)])
    return groups


def expected_rank_maps(name):
    layouts = M2F_LAYOUTS if name in M2F_LAYOUTS else M4_LAYOUTS
    if name not in layouts:
        raise ValueError("unknown full-model matrix profile")
    nodes = 2 if name in M2F_LAYOUTS else 4
    _, tp, _, _, _ = layouts[name]
    actor = cross_node_rank_groups(nodes) if name.endswith("-5") else local_rank_groups(8, nodes)
    rollout = cross_node_rank_groups(nodes) if name.endswith("-4") else local_rank_groups(tp, nodes)
    return {"actor_stage_rank_map": actor, "rollout_engine_rank_map": rollout}


def validate_m4(c, *, require_site=False):
    name = c.get("name")
    two_node = name in M2F_LAYOUTS
    layouts = M2F_LAYOUTS if two_node else M4_LAYOUTS
    if name not in layouts:
        raise ValueError("expected full-model M2F or M4 profile")
    nodes = 2 if two_node else 4
    gpu_count = nodes * 8
    actor_split = [22, 21] if two_node else [11, 11, 11, 10]
    family = "dsv4-full-43l-rocm-m2f-v4" if two_node else "dsv4-full-43l-rocm-matrix-a-v4"
    actor_ep, rollout_tp, rollout_pp, instances, expected_split = layouts[name]
    priority = "REQUIRED" if name.endswith(("-1", "-2", "-3")) else "OPTIONAL"
    if c.get("priority") != priority:
        raise ValueError("incorrect Matrix A priority")
    if c.get("schema_version") != 4 or c.get("family") != family:
        raise ValueError("M4 unified configurations must use schema v4")
    if c.get("scope") != "CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED":
        raise ValueError("M4 scope must remain unvalidated until GPU acceptance")

    hardware = c["hardware"]
    if hardware.get("nodes") != nodes or hardware.get("gpus_per_node") != 8:
        raise ValueError(f"{name} needs {nodes} physical eight-GPU nodes")
    model = c["model"]
    dataset = c["dataset"]
    if model.get("original_layers") != 43 or model.get("mtp") is not False:
        raise ValueError("require the complete original 43-layer model without MTP")
    if dataset.get("name") != "DAPO-Math-17k" or dataset.get("reward") != "ORIGINAL_NATIVE_MATH_REWARD":
        raise ValueError("require original mathematics prompts and reward")

    actor, rollout = c["actor"], c["rollout"]
    actor_fields = dict(tp=1, pp=nodes, ep=actor_ep, etp=1, cp=1, dense_dp=8, expert_dp=8 // actor_ep)
    rollout_fields = dict(tp=rollout_tp, pp=rollout_pp, ep=1, cp=1, dp=1, instances=instances)
    for role, config, fields in (("actor", actor, actor_fields), ("rollout", rollout, rollout_fields)):
        for key, value in fields.items():
            if type(config.get(key)) is not int or config[key] != value:
                raise ValueError(f"{name}: {role}.{key} must equal {value}")
        split = config.get("layer_split")
        correct = actor_split if role == "actor" else expected_split
        if split != correct or sum(split) != 43 or split[0] < 3:
            raise ValueError(f"{name}: {role} must own every original layer exactly once")
        placement = config.get("physical_assignments")
        if not isinstance(placement, list) or len(placement) != nodes:
            raise ValueError(f"{name}: {role} needs one placement per node")
        for node, entry in enumerate(placement):
            if entry.get("node") != node or entry.get("gpus") != list(range(8)):
                raise ValueError(f"{name}: {role} must occupy eight unique GPUs on node {node}")

    rank_maps = expected_rank_maps(name)
    if actor.get("stage_rank_map") != rank_maps["actor_stage_rank_map"]:
        raise ValueError(f"{name}: Actor stage rank map differs")
    if rollout.get("engine_rank_map") != rank_maps["rollout_engine_rank_map"]:
        raise ValueError(f"{name}: Rollout engine rank map differs")
    # Exact ordered groups also enforce unique ownership of all 32 GPU slots.
    # This is a desired placement, not evidence that the runtime honored it.
    if actor["tp"] * actor["pp"] * actor["dense_dp"] != gpu_count:
        raise ValueError(f"Actor's full physical rank allocation must equal {gpu_count}")
    if rollout["instances"] * rollout["tp"] * rollout["pp"] != gpu_count:
        raise ValueError(f"Rollout logical engine rank allocations must total {gpu_count}")
    strategy = c["strategy"]
    expected_single = instances == 1
    if (
        strategy.get("actor_rollout_phase_reuse") is not True
        or strategy.get("requires_disjoint_residency") is not False
        or strategy.get("one_rollout_instance") is not expected_single
        or strategy.get("rollout_model_count") != instances
        or strategy.get("requires_full_rank_readback") is not True
        or strategy.get("performance_comparison_requires_matched_load") is not True
    ):
        raise ValueError("M4 engine count, phase reuse or strict readback contract differs")

    grpo = c["grpo"]
    if (
        grpo.get("train_batch_prompts") != 8
        or grpo.get("responses_per_prompt") != 16
        or grpo.get("prompt_cap") != 1024
        or grpo.get("response_cap") != 7168
        or grpo.get("effective_updates") != 3
        or grpo.get("kl_loss") is not False
    ):
        raise ValueError("M4 formal math workloads must be matched across all five profiles")
    bench = c.get("benchmark", {})
    if (
        bench.get("status") != "NOT_RUN"
        or bench.get("warmup_steps") != 5
        or bench.get("measured_steps") != 20
        or bench.get("match_model_dataset_precision_seed_batch") is not True
    ):
        raise ValueError("Performance measurements require five warmups and twenty measured steps")

    if require_site:
        arch = hardware.get("architecture")
        if arch not in ("gfx942", "gfx950"):
            raise ValueError("set actual gfx942/gfx950 GPU architecture")
        model_name = str(hardware.get("model", ""))
        if not model_name or "OR_" in model_name or "VERIFY_" in model_name:
            raise ValueError("set actual GPU model")
        for section, field in ((model, "checkpoint_dir"), (dataset, "train_path"), (dataset, "val_path")):
            value = str(section.get(field, ""))
            if not value.startswith("/") or "CONFIGURE_" in value:
                raise ValueError(f"set real absolute {field}")
        site = c["site"]
        ips = site.get("node_ips", [])
        if len(ips) != nodes or len(set(ips)) != nodes:
            raise ValueError(f"set {nodes} distinct node IPs")
        for raw in ips:
            try:
                ip = ipaddress.ip_address(raw)
            except ValueError as exc:
                raise ValueError("invalid site node IP") from exc
            if not ip.is_private or ip.is_loopback or ip.is_link_local:
                raise ValueError("set approved private node IP")
        if (
            str(site.get("network_interface", "")).startswith("REPLACE")
            or str(site.get("shared_work_dir", "")).startswith("REPLACE")
            or not str(site.get("shared_work_dir", "")).startswith("/")
            or type(site.get("rdma")) is not bool
        ):
            raise ValueError("complete actual site network, shared mount and RDMA decision")

    return {
        "candidate": name,
        "topology_cpu_check": "PASS",
        "gpu_bitwise_validation": "NOT_RUN",
        "actual_gpu_execution_allowed": False,
        "allocated_nodes": nodes,
        "available_physical_gpus": gpu_count,
        "actor_phase_active_gpus": gpu_count,
        "rollout_phase_active_gpus": gpu_count,
        "peak_active_gpus": gpu_count,
        "actor_tp": 1,
        "actor_pp": nodes,
        "actor_ep": actor_ep,
        "actor_expert_replication_factor": 8 // actor_ep,
        "matrix_schema_version": 4,
        "priority": priority,
        "planned_rank_maps": rank_maps,
        "actual_rank_maps_verified": False,
        "actor_dense_replication_factor": 8,
        "rollout_tp": rollout_tp,
        "rollout_pp": rollout_pp,
        "rollout_engines": instances,
        "rollout_stage_split": expected_split,
        "performance": {"status": "NOT_RUN", "warmup_steps": 5, "measured_steps": 20},
        "blocking_requirements": (
            [
                "Actor TP1/PP2/EP8 or EP4 must fit and be qualified on all 16 GPUs.",
                *M4_BLOCKERS[1:],
            ]
            if two_node
            else M4_BLOCKERS
        ),
    }


def validate(c, *, require_site=False):
    if c.get("name") in M4_LAYOUTS or c.get("name") in M2F_LAYOUTS:
        return validate_m4(c, require_site=require_site)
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
