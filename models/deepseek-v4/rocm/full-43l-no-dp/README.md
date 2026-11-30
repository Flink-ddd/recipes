# DeepSeek V4 Flash — full 43-layer ROCm multi-node TP8/PP validation

**Status: technical roadmap + CPU-only topology contracts. NO new two-node or four-node full-model GPU run has passed yet.**

**AMD handoff:** Follow the [four-node runbook](AMD-RUNBOOK.md) for environment preparation, CPU-only checks, original checkpoint/DAPO requirements, full-model capacity gating, implementation PR ownership, strict GPU acceptance and W&B deliverables. Use [amd_preflight.sh](amd_preflight.sh) only for topology and Docker dry-run preparation — it is **not** a GPU launcher.

Current strict RL-Align/RL-Kernel Actor: TP1; target Rollout: TP8 with intra-node TP and inter-node PP. Actor and Rollout use the same selected physical GPU pool **in separate phases**; GPU needs are the **maximum** of their phase footprints, not the sum. Each role has one logical model. The proposed initial full-model configurations use EP1, ETP1 and CP1.

Full untruncated DeepSeek-V4-Flash original 43 layers, native DAPO-Math-17k (original math rewards), true model generation, genuine GRPO updates, independent raw-FP32 Actor/Rollout comparisons. This work is separate from measured historical 7L N1–N5 [results](../single-node-7l/README.md).

## Preferred full-model validation topologies

### Four nodes × 8 AMD GPUs (32 physical GPUs allocated)

| Group | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs | Allocation / purpose |
|---|---|---:|---|---:|---|
| [M4-1](topology-matrix/configs/m4-1.json) | 1/2/1 | 2 | 8/1/1 | 8 | TP8 split **2 ranks per node × 4 nodes**, cross-node tensor collectives |
| [M4-2](topology-matrix/configs/m4-2.json) | 1/2/1 | 2 | 8/4/1 | 32 | **Node-local TP8**, PP4 across nodes, different Actor/Rollout PP mapping |
| [M4-3](topology-matrix/configs/m4-3.json) | 1/4/1 | 4 | 8/4/1 | 32 | Actor PP4 and Rollout TP8/PP4, all 32 GPUs on Rollout phase |

M4-1 Actor PP2 uses one GPU on Node0 and one on Node1, while the Rollout TP8 group spans Node0–Node3 with GPUs 0–1 each. M4-2 Actor still PP2 (one GPU on Node0/Node1); Rollout uses all eight cards per node for four TP8 stages. M4-3 Actor PP4 uses GPU0 on each of four nodes, Rollout again uses all 32 cards. Do NOT assume Actor and Rollout simultaneously occupy these devices.

### Two nodes × 8 AMD GPUs (16 physical GPUs allocated)

| Group | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs | Allocation / purpose |
|---|---|---:|---|---:|---|
| [M2-1](topology-matrix/configs/m2-1.json) | 1/2/1 | 2 | 8/1/1 | 8 | TP8 4+4 rank placement across two nodes, compare with a separate local TP8 reference |
| [M2-2](topology-matrix/configs/m2-2.json) | 1/2/1 | 2 | 8/2/1 | 16 | TP8 within each node, PP2 between nodes |
| [M2-3](topology-matrix/configs/m2-3.json) | 1/4/1 | 4 | 8/2/1 | 16 | Actor PP4 and Rollout TP8/PP2, different stage partition |

M2-1's separate 8-GPU node-local reference is a useful **additional numerical control**, not an interchangeable implementation of cross-node TP8. Across-node TP collectives may have different reduction orders than intra-node collectives.

### Layer ownership and memory

| Role | TP | PP | Original layer split |
|---|---:|---:|---|
| Actor | 1 | 2 | 22, 21 |
| Actor | 1 | 4 | 11, 11, 11, 10 |
| Rollout | 8 | 1 | 43 |
| Rollout | 8 | 2 | 22, 21 |
| Rollout | 8 | 4 | 11, 11, 11, 10 |

Each partition covers all original 43 layers exactly once. The first stage must contain all three hash-routed layers. No MTP. **Splits are candidates**; whole-model memory/optimizer/activation and full original FP8/FP4 MoE expert footprints are not yet accepted on MI300X/MI355X. Actor PP2/TP1/EP1 uses only two cards and may exceed memory; do not silently change the agreed rank layout, truncate the model, reduce the formal load, or mark an OOM as PASS. Report and propose a separate documented fallback if needed.

### Later stage: use every GPU for both Actor and Rollout

These are **future research targets**, not included among the first GPU-executable proposals:

| Nodes | Actor TP/PP/EP | Actor active GPUs | Rollout TP/PP/EP | Rollout active GPUs |
|---|---|---:|---|---:|
| 2 × 8 | 8 / 2 / 1 | 16 | 8 / 2 / 1 | 16 |
| 4 × 8 | 8 / 4 / 1 | 32 | 8 / 4 / 1 | 32 |

Both roles would occupy the same pool **sequentially**, not additional devices. Implementing Actor TP8 requires new DSV4 numerical kernels, full-K/collective bitwise semantics and independent validation. Optional MoE parallel folding (`EP8/ETP1` on TP8 ranks) is a separate design to validate, **not** a current supported switch. Keep the agreed rank layout until a separately reviewed alternative has been qualified.

## Why we do not paste upstream verl's topology directly

Functional reference: [verl-project/verl — run_deepseek_v4_flash_megatron_rocm.sh](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh). It targets the *complete model* on 4×8 AMD MI355X GPUs, with Actor TP1/PP4/EP8 and node-local Rollout TP8/EP1, DAPO-Math-17k, GSPO/GRPO, Router Replay R3, QAT/FP8/BF16 modes, FP8 KV cache and long answers. Its default training workload uses 64 prompts × 8 rollout responses, 2048 max prompt and 8192 max response tokens.

Upstream's Actor TP1/PP4/EP8 on 32 ranks has a **different worker allocation** from our initial Actor TP1/PP4/EP1 candidate with four ranks. Its memory requirements and numerical behavior cannot be transferred without qualification. Upstream numerical proximity / stable RL training also **does not imply raw FP32 bitwise zero mismatch**. Use its verified model/tokenizer, data preparation, QAT/FP8 and math reward as references, but keep separate source pins and distinct experimental evidence.

### Numerical test contract

Use normal DAPO-Math-17k original scored answers, not seven-layer Copy/LCC. Preserve the fixed model revision, Tokenizer, data split, prompt encoding, native ground-truth scoring, temperature/seed and batch inputs for fair M2/M4 comparison. Start with a short genuine DAPO smoke (not a replacement acceptance) followed by **three effective GRPO optimizer updates** in the common RLK initial workload: 8 prompts ×16 responses, prompt cap 1024 / response cap 7168. When the strict path is stable, use upstream-style 64×8, 2048/8192 under a separately labeled full-load experiment. Do not mix those measurements.

At v0 and after each update v1, v2, v3 independently recompute Actor and Rollout logprobs over **every valid response token**, compare exact finite FP32 words (0 mismatch, mean/max abs diff 0), validate correct stage assignment and weight readback, and run post-update fresh and fixed audits. Record nonzero advantages, finite gradients, parameter/optimizer digests and checkpoint versions. Refuse zero-advantage or invalid optimizer updates.

## Current code restrictions — these profiles are NOT a runnable GPU recipe

Verified from the current fork source at the pinned SHAs in [sources.lock.json](sources.lock.json):

1. RL-Kernel `pipeline_rollout.py` explicitly allows `PP>=1, TP1` **OR** `PP1, TP1/2/4/8`. It does **not** currently allow TP8/PP2 or TP8/PP4, and has not qualified cross-node TP8 ranks for one stage. Implement and test exact TP+PP group mapping, original stage-local weights, graph/eager settings and collective numerical order.
2. verl `trainer_contract.py` and `trainer.py` must accept the new role topology, dynamically validate **all PP ranks**, independent Actor→Rollout readback, fixed/fresh audits and accurate timing/GPU metrics. The current code still expects the two PP stage identifiers `[0,1]` at a load-bearing parity gate.
3. A reused physical GPU must never host both role phases concurrently; the earlier strict verl `cluster_contract.py`/`RLKPolicySync` expect **disjoint resident role pools**, so actual phase suspend/unload/resume and the policy export/readback protocol need to be implemented and qualified. The original seven-layer orchestrator used serialized containers, but cannot simply be transplanted into full-model multi-node GRPO.
4. For different Actor PP2 and Rollout PP4 partitions, verify that every original tensor reaches exactly the correct stage without omission or duplicate and that all 43 layers are loaded. Verify three hash-routed layers on the first pipeline stage.
5. Real RCCL across nodes, HIP/ROCm ABI, memory capacity and 43L FP8/FP4 MoE and sparse attention paths remain GPU-unvalidated. A CPU planning PASS is not bitwise PASS.

If any numerical issue arises, preserve exact first-divergence evidence, implement the minimal correct fix in separate RL-Kernel/verl PRs, rebuild the source-locked image and revalidate. Never loosen bitwise equality or invent a successful step. Do not merge framework PRs automatically.

## CPU preflight and Docker environment preparation

**Operational sequence:** see [AMD-RUNBOOK.md](AMD-RUNBOOK.md). The following commands are intentionally non-executing and are retained for manual inspection; AMD should use the runbook's consistent M4-3 example, actual site variables and `gfx942` for MI300X.

Use the linked six files in [topology-matrix/configs](topology-matrix/configs/). With installed Git, Docker and Python on the AMD head node, clone `recipes:main`, copy one JSON to an actual writable shared work directory, fill node IPs, model path, Parquet, network interface/actual GPU architecture and confirmed RDMA status.

```bash
git clone --branch main https://github.com/RL-Align/recipes.git
cd recipes
export WORK=/shared/dsv4-43l
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-3.json "$WORK/m4-3.json"
# Edit placeholders, then inspect only; NEVER starts a GPU job:
python3 models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/check.py "$WORK/m4-3.json"
python3 models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/check.py "$WORK/m4-3.json" --check-site
# Docker Hub pinned base -> source-pinned derived runtime, MI300X gfx942 example:
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx942 --dry-run
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx942 --export
```

The builder pulls immutable `vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f`, fetches locked RL-Kernel dsv4-rocm and verl fork-main source revisions, and produces a **new** runtime image ID and optional verified tar archive. Use `--arch gfx942` on matching gfx942 nodes; **do not** assume a 4L dependency image is a validated 43L runtime. Distribute one identical image across all nodes; compare real source SHAs and binary manifests. Original 43L weights and DAPO assets must be obtained separately and SHA-locked; old 4L/7L checkpoints cannot substitute.

Static checker output deliberately shows `actual_gpu_execution_allowed=false`. Once framework integration is implemented and approved, run HIP/RCCL GPU qualifications, true real-model workloads and independent verification; this repo branch does not make a 43L execution claim.

## Proposed acceptance and W&B package

For each M2/M4 configuration record the *actual* CPU/GPU/node mapping, Actor TP/PP/EP/ETP/CP, Rollout TP/PP/EP, model/data digest, base and derived Docker digest, RL-Kernel/verl/recipes/GPU driver/ROCm/PyTorch/vLLM/TE/CK/AITER versions, original FP32 compared tokens, mismatch count, mean/max differences, three real GRPO updates, rewards, KL (N/A if disabled), advantage, policy loss, weight version readback, all stage audit receipts and real wall-clock times.

Build a [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Rollout/Actor/Sync/Offload/E2E throughput and time matrix, plus traceable per-step CSV/JSON, plots, SHA256SUMS and W&B Offline Runs in a credential-free ZIP. Do not compare unlike architecture or truncated model results as equal experimental arms. One row can be PASS only when each target group has genuine independent verifier evidence.

## Alternative PP-only candidates

The earlier CPU-only M1/M2/M3 experiments are still kept in [configs/m1-four-node.json](configs/m1-four-node.json), [configs/m2-four-node.json](configs/m2-four-node.json), and [configs/m3-four-node.json](configs/m3-four-node.json). They use `TP1/PP4`, `TP1/PP8`, `TP1/PP16` for both roles, and a **different** placement contract where Actor nodes 0–1 and Rollout nodes 2–3 are disjoint. These are optional PP-only diagnostic designs and are **not replacements** for requested node-local TP8 + cross-node PP4. Their separate [preflight.py](preflight.py) is non-executing and may not be used to approve M2/M4 TP8+PP runs.

## Historical measured seven-layer context

See [N1–N5 single-node results](../single-node-7l/README.md). All five passed Fixed and 3/3 Copy GRPO; DAPO achieved pre-update numerical parity but 0/3 math GRPO (zero advantages), and formal LCC passed N1–N3 only. N5's original eight-rank EP4 Actor topology is preserved in the experiment records; these historical results do not qualify the new 43-layer layouts.
