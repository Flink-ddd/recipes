#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fail-closed, CPU-only planning for full 43L DSV4 on four AMD nodes without DP.

This is NOT an executable/accepted GPU recipe. In particular, the current
RL-Align/verl trainer still contains a two-stage-only parity receipt check.
No numerical consistency outcome can be inferred from this planner.
"""

import argparse
import ipaddress
import json
import shlex
from pathlib import Path

LAYER_COUNT = 43
SPLITS = {
    "M1": (11, 11, 11, 10),
    "M2": (6, 6, 6, 5, 5, 5, 5, 5),
    "M3": (3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2),
}
BLOCKERS = (
    "The pinned verl RLK trainer has a two-stage-only check at "
    "verl/experimental/rl_kernel/trainer.py (_compute_old_log_prob); "
    "generalize and GPU-test PP4/8/16 before running.",
    "Extend and independently test full-43L multi-stage actor export, "
    "rollout weight readback, multi-node PP transport and fixed/fresh audit.",
    "Verify full-depth FP8/FP4 experts, sparse attention and layer placement "
    "with real GPU operands; seven-layer PASS does not certify 43L.",
    "Confirm that the pinned vLLM multi-node MP pipeline executor can use "
    "two four-node-cluster workers' actual allocated device slices.",
    "Prepare a verified full 43-layer checkpoint and native DAPO parquet; "
    "the main recipes/rocm 4L bundle is NOT a full model.",
)


def check(config, *, require_assets=False):
    c = config
    group = c.get("name")
    if group not in SPLITS or c.get("schema_version") != 1:
        raise ValueError("expected a supported M1/M2/M3 v1 no-DP profile")
    if c.get("scope") != "CANDIDATE_UNVALIDATED":
        raise ValueError("scope must remain CANDIDATE_UNVALIDATED until GPU acceptance")
    actor, rollout = c["actor"], c["rollout"]
    stages, split = len(SPLITS[group]), list(SPLITS[group])
    if any(
        actor.get(k) != v
        for k, v in dict(tp=1, pp=stages, ep=1, etp=1, cp=1, dp=1, layer_split=split).items()
    ):
        raise ValueError("actor must be TP1/EP1/ETP1/CP1/DP1 with the exact 43L PP split")
    if any(
        rollout.get(k) != v
        for k, v in dict(tp=1, pp=stages, ep=1, dp=1, instances=1, layer_split=split).items()
    ):
        raise ValueError("rollout must be one TP1/PP{}/EP1/DP1 instance".format(stages))
    if len(split) != stages or sum(split) != LAYER_COUNT or split[0] < 3 or min(split) < 1:
        raise ValueError("pipeline split must cover all original 43 layers; first stage owns hash layers")
    hardware = c["hardware"]
    if hardware.get("nodes") != 4 or hardware.get("gpus_per_node") != 8:
        raise ValueError("four physical nodes with eight GPUs each are required")
    if hardware.get("arch") not in ("gfx942", "gfx950"):
        raise ValueError("set the actual verified AMD architecture (gfx942 or gfx950)")
    if c["model"].get("original_layers") != 43 or c["model"].get("mtp") is not False:
        raise ValueError("requires original full 43-layer checkpoint with MTP disabled")
    if c["dataset"].get("name") not in ("dapo", "gsm8k"):
        raise ValueError("use an original verifiable math dataset, not copy/LCC")
    if c["grpo"].get("effective_updates") != 3 or c["grpo"].get("kl_loss") is not False:
        raise ValueError("initial acceptance requests three updates; KL disabled under current RLK")
    for item in ("work_dir",):
        if not Path(c[item]).is_absolute():
            raise ValueError("{} must be absolute".format(item))
    for path in ("path",):
        if not Path(c["model"][path]).is_absolute():
            raise ValueError("model path must be absolute")
    for name in ("train", "val"):
        if not Path(c["dataset"][name]).is_absolute():
            raise ValueError("dataset {} must be absolute".format(name))
    nodes = c["nodes"]
    if len(nodes) != 4 or [n["role"] for n in nodes] != ["actor", "actor", "rollout", "rollout"]:
        raise ValueError("nodes 0/1 must be actor, 2/3 rollout; both roles on two nodes")
    if nodes[0].get("ssh") != "local":
        raise ValueError("head node ssh must be local")
    addresses = []
    for node in nodes:
        try:
            ip = ipaddress.IPv4Address(node["ip"])
        except (ipaddress.AddressValueError, KeyError) as e:
            raise ValueError("set a reachable real IPv4 address for {}".format(node["name"])) from e
        if not ip.is_private or ip.is_loopback or ip.is_link_local:
            raise ValueError("use approved private worker IPs")
        addresses.append(str(ip))
        if not node.get("ssh") or node["ssh"].startswith("REPLACE"):
            raise ValueError("set SSH alias/target for {}".format(node["name"]))
        expected_gpus = list(range(stages // 2))
        if node.get("gpus") != expected_gpus:
            raise ValueError("each role requires {} GPUs per node; no replicas".format(stages // 2))
    if len(set(addresses)) != 4:
        raise ValueError("node IPs must be unique")
    if c["network"].get("interface", "").startswith("REPLACE"):
        raise ValueError("set and verify the actual RCCL/Ray interface")
    if c["network"].get("rdma") == "CONFIGURE_PER_CLUSTER":
        raise ValueError("explicitly verify RDMA true or false")
    if require_assets:
        root = Path(c["model"]["path"])
        cfg = json.loads((root / "config.json").read_text())
        if cfg.get("num_hidden_layers") != LAYER_COUNT:
            raise ValueError("HF checkpoint config is not full 43L")
        if not any(root.glob("*.safetensors")):
            raise ValueError("full model safetensors are missing")
        for name in ("train", "val"):
            if not Path(c["dataset"][name]).is_file():
                raise ValueError("missing {} dataset".format(name))
    if stages != actor["tp"] * actor["pp"] * actor["dp"]:
        raise ValueError("actor rank count / no-DP assertion failed")
    if stages != rollout["tp"] * rollout["pp"] * rollout["dp"]:
        raise ValueError("rollout rank count / no-DP assertion failed")
    return {
        "config_validation": "PASS",
        "gpu_acceptance": "NOT_RUN",
        "full_model_bitwise": "NOT_VALIDATED",
        "group": group,
        "dataset": c["dataset"]["name"],
        "layer_count": LAYER_COUNT,
        "actor": actor,
        "rollout": rollout,
        "actor_node_ips": addresses[:2],
        "rollout_node_ips": addresses[2:],
        "actor_devices": sum(len(n["gpus"]) for n in nodes[:2]),
        "rollout_devices": sum(len(n["gpus"]) for n in nodes[2:]),
        "total_active_devices": 2 * stages,
        "cluster_devices": 32,
        "blockers": list(BLOCKERS),
    }


def proposed_command(c):
    """Emit a non-executing, auditable argv/env for the experimental strict path."""
    p = c["actor"]["pp"]
    split = ",".join(map(str, c["actor"]["layer_split"]))
    r_split = ",".join(map(str, c["rollout"]["layer_split"]))
    env = {
        "RLK_DSV4_PP_SPLIT": split,
        "RLK_ROLLOUT_PP_SPLIT": r_split,
        "VLLM_PP_LAYER_PARTITION": r_split,
        "RLK_ROLLOUT_TP": "1",
        "HYDRA_FULL_ERROR": "1",
    }
    settings = {
        "rlk.multinode": True,
        "rlk.actor_node_ips": [n["ip"] for n in c["nodes"][:2]],
        "actor_rollout_ref.rollout.rlk_node_ips": [n["ip"] for n in c["nodes"][2:]],
        "rlk.sync_dir": c["work_dir"] + "/runs/" + c["name"] + "/policy-sync",
        "actor_rollout_ref.model.path": c["model"]["path"],
        "data.train_files": c["dataset"]["train"],
        "data.val_files": c["dataset"]["val"],
        "data.train_batch_size": c["grpo"]["prompts"],
        "data.max_prompt_length": c["grpo"]["prompt_limit"],
        "data.max_response_length": c["grpo"]["response_limit"],
        "actor_rollout_ref.actor.ppo_mini_batch_size": c["grpo"]["prompts"],
        "actor_rollout_ref.rollout.n": c["grpo"]["responses_per_prompt"],
        "trainer.nnodes": 2,
        "trainer.n_gpus_per_node": p // 2,
        "actor_rollout_ref.rollout.nnodes": 2,
        "actor_rollout_ref.rollout.n_gpus_per_node": p // 2,
        "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size": p,
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size": 1,
        "actor_rollout_ref.actor.megatron.expert_model_parallel_size": 1,
        "actor_rollout_ref.rollout.pipeline_model_parallel_size": p,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.expert_parallel_size": 1,
        "actor_rollout_ref.rollout.data_parallel_size": 1,
        "trainer.total_training_steps": c["grpo"]["effective_updates"],
    }
    for k, v in env.items():
        settings["++ray_kwargs.ray_init.runtime_env.env_vars." + k] = v
    argv = ["python3", "-m", "verl.experimental.rl_kernel.main_ppo", "--config-name", "dsv4_grpo"]
    argv += ["{}={}".format(k, json.dumps(v, separators=(",", ":"))) for k, v in settings.items()]
    return {
        "environment": env,
        "argv": argv,
        "shell_preview": " ".join(
            ["{}={}".format(k, shlex.quote(v)) for k, v in env.items()] + [shlex.quote(x) for x in argv]
        ),
        "execution_allowed": False,
        "reason": "Known framework blockers require source patches and GPU qualification",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--check-assets", action="store_true", help="verify mounted checkpoint and parquet files"
    )
    parser.add_argument("--output", type=Path, help="save a non-executable planning JSON")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    plan = {
        "validation": check(config, require_assets=args.check_assets),
        "candidate": proposed_command(config),
    }
    rendered = json.dumps(plan, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(args.output)
    else:
        print(rendered)


if __name__ == "__main__":
    main()
