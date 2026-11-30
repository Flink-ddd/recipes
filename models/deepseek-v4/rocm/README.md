# DeepSeek V4 Flash on AMD ROCm

RL-Align / RL-Kernel + verl + Megatron-LM Actor + vLLM Rollout.

**Current project direction: the full 43-layer model on four physical AMD nodes, with Actor TP1/PP4/EP1 and Rollout TP8/PP4/EP1, native DAPO-Math-17k, and independently verified FP32 bitwise Actor/Rollout parity.**

**Status:** 43L four-node topologies are candidates; full-model multi-stage synchronization and GPU acceptance are still pending. Do not claim production readiness from CPU preflight alone.

## AMD quick start and handoff

- **Start here:** [AMD four-node runbook](full-43l-no-dp/AMD-RUNBOOK.md) — prerequisites, input data, initial commands, rollout/actor configuration, implementation blockers, real GPU acceptance and deliverables.
- **CPU-only entry point:** [amd_preflight.sh](full-43l-no-dp/amd_preflight.sh) — inspect a selected M2/M4 candidate and produce a Docker build plan. It does **not** launch multi-node training.
- **Upstream reference:** [verl ROCm four-node GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh). Its Actor TP1/PP4/EP8 uses 32 GPU ranks; its four node-local TP8 rollout engines differ from our single TP8/PP4 candidate.
- **Acceptance:** use full original 43-layer model and DAPO mathematics; three effective GRPO updates, independent raw-FP32 Zero Mismatch at v0–v3, full stage readback and fresh/fixed audits. CPU and Docker results are not GPU acceptance.


## Experimental families

| Experiment | Model | Nodes / GPUs | TP / PP / EP layout | GPU acceptance | Entry point |
|---|---|---|---|---|---|
| Current four-node full-model plan | Full 43 original layers | Four 8-GPU AMD nodes | Actor **1/4/1**; Rollout **8/4/1** (M4-3) | PLANNED; not yet GPU accepted | [Full-model validation plan](full-43l-no-dp/README.md) |
| Previously measured single-node N1–N5 | Original layers 0–6 | One 8-GPU MI300X; AMD MI308X follow-up | Actor **1/2/1** (N1–N4), **1/2/4** (N5); Rollout TP **1/2/4/8** | Fixed/Copy 3/3 all five; formal LCC only N1–N3 | [Seven-layer results](single-node-7l/README.md) |
| Archived four-layer development recipe | Original layers 0–3 | One/four nodes | Earlier PP2 worker layout; not the current topology | CPU acceptance for experimental topology; not the current target | [Legacy instructions](LEGACY-FOUR-LAYER-README.md) |

The archived four-layer `run.py` and configurations are retained for historical reproducibility. **Do not use the old `four-node-32gpu.json` or root `run.py` to launch the current 43-layer experiments**: those files implement an older worker layout and a truncated model. Their results are not full-model GPU acceptance.

## Recommended full 43-layer multi-node validation matrix — TP8 + PP

**This is the agreed technical roadmap, not yet a running GPU recipe.** Unlike the earlier CPU-only PP-only M1/M2/M3 candidates, the primary plan keeps Rollout TP8 and varies physical TP placement and inter-node PP. Actor TP1 remains the current strict DSV4 limitation. Each role has one logical model; Actor and Rollout reuse the selected GPUs in separate phases, with EP1, ETP1 and CP1 in the proposed full-model configurations.

### Four nodes × 8 GPUs (M4: primary AMD target)

| Group | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs | Placement & numerical focus |
|---|---|---:|---|---:|---|
| [M4-1](full-43l-no-dp/topology-matrix/configs/m4-1.json) | 1/2/1 | 2 | 8/1/1 | 8 | One TP8 group split **2+2+2+2 across four nodes**; cross-node TP collective, compare against node-local TP8 |
| [M4-2](full-43l-no-dp/topology-matrix/configs/m4-2.json) | 1/2/1 | 2 | 8/4/1 | 32 | TP8 **within each node**, PP4 **across four nodes**; actor PP2→rollout PP4 stage ownership/readback |
| [M4-3](full-43l-no-dp/topology-matrix/configs/m4-3.json) | 1/4/1 | 4 | 8/4/1 | 32 | Actor PP4/rollout PP4, node-local TP8, end-to-end multi-stage sync |

Because training and inference phases share the same physical GPU pool, **peak** active cards are 8, 32 and 32, not Actor GPUs + Rollout GPUs. M4-1 intentionally uses only eight of the available 32 cards during Rollout. M4-2/M4-3 use all 32 cards during Rollout. M4-1's cross-node TP8 is distinct from node-local TP8; they cannot be treated as identical transport without a real GPU test.

Original full 43 layers: Actor PP2 `[22,21]`, Actor PP4 `[11,11,11,10]`, Rollout PP1 `[43]`, Rollout PP4 `[11,11,11,10]`; no duplicated layers; the first stage contains the first three hash-routed layers. These are **candidate partitions** and may need capacity/performance adjustment after actual full-model GPU profiling.


**Recommended AMD execution order for the full 43-layer model:** start with **M4-3** (Actor PP4, one stage per node; Rollout intra-node TP8 and inter-node PP4), because its 11/11/11/10 Actor partition is closer to the upstream full-model pipeline and has a smaller per-stage memory footprint than Actor PP2. If M4-3 passes, run **M4-2** to isolate Actor PP2 vs PP4 stage remapping while keeping Rollout TP8/PP4 unchanged. Use **M4-1** last as an optional cross-node TP8 communication diagnostic; it is not the preferred full-model throughput configuration. All three remain **unvalidated candidates**. Do not substitute a smaller model or change their accepted workloads to work around memory limits.

**Architectural distinction:** upstream verl's published full-model layout uses Actor TP1/PP4/EP8 across 32 GPU ranks, while our initial Actor TP1/PP4/EP1 candidate has **4 ranks** and no expert sharding. It does not inherit upstream's memory budget or performance. In the **Rollout** phase, TP8/PP4 uses all 32 GPUs, with four TP8 groups partitioning the layers as **pipeline stages of a single model**. Actual GPU placement, weight redistribution and stage readback must be implemented before the plan can run.

### Two nodes × 8 GPUs (M2: staged communication qualification)

| Group | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs | Placement & numerical focus |
|---|---|---:|---|---:|---|
| [M2-1](full-43l-no-dp/topology-matrix/configs/m2-1.json) | 1/2/1 | 2 | 8/1/1 | 8 | Cross-node TP8 as 4+4, compare with an independent node-local TP8 reference |
| [M2-2](full-43l-no-dp/topology-matrix/configs/m2-2.json) | 1/2/1 | 2 | 8/2/1 | 16 | TP8 inside each node; two PP stages across nodes |
| [M2-3](full-43l-no-dp/topology-matrix/configs/m2-3.json) | 1/4/1 | 4 | 8/2/1 | 16 | Actor PP4 expansion, Rollout TP8/PP2 and complete stage readback |

These M2 configurations also use serialized Actor/Rollout phase reuse, with one logical model per role. For comparison, a distinct **one-node TP8 baseline** must also be measured, not silently substituted for the cross-node TP case. Candidate files document GPU maps and can be checked with the CPU-only validator below.

### Why not simply copy upstream verl's 32-GPU topology?

The [upstream verl ROCm full-model script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) is our *functional reference*: full DSV4 with Megatron Actor, vLLM Rollout, native DAPO math reward, Actor TP1/PP4/EP8, node-local Rollout TP8/EP1, four nodes × eight AMD GPUs, QAT/FP8/BF16 modes, R3 Router Replay, GSPO training, and math evaluation. **Do not copy its Actor worker layout into our initial strict experiment**: it differs from the proposed TP1/PP4/EP1 Actor and cannot be treated as equivalent for GPU memory or numerical validation. MoE folding and Actor TP8 remain separate follow-up experiments requiring explicit implementation and qualification.

Upstream's probability/FP8 QAT alignment and completed mathematics training are not the same as RL-Kernel raw-FP32 **Zero Mismatch**. We first require genuine math GRPO steps, per-token raw-FP32 parity, original weight readback and post-update fresh/fixed audits. No `allclose`, lowered target load or invented PASS. The normal DAPO workload is held constant within each comparison; a short diagnostic uses a separate report from formal 8×16, 1024/7168, three-update validation. KL is N/A if the strict path leaves it disabled.

### Implementation status and alternative PP-only experiments

**Not yet supported by the current strict RLK/verl code:** Rollout `TP8+PP2/PP4`, a TP8 group split across multiple physical nodes, some dynamic PP rank checks and full 43L multi-stage weight readback. The existing [strict Rollout config](https://github.com/RL-Align/RL-Kernel/blob/dsv4-rocm/rl_engine/integrations/orchestrators/verl/pipeline_rollout.py) permits `TP1+PP>=1` or `PP1+TP1/2/4/8`, not TP8/PP4. These M2/M4 files **cannot be passed directly to the current root `run.py`**. They are fail-closed geometry specs to guide the necessary RL-Kernel and verl implementation PRs.

The earlier [M1/M2/M3 PP-only candidate plans](full-43l-no-dp/README.md#alternative-pp-only-candidates) remain available as optional debugging/fallback experiments, **not** the primary TP8/PP4 project goal. All GPU results for the new M2/M4 matrix remain `NOT_RUN` until AMD executes the real model.

### Later stage: use every GPU for both Actor and Rollout

These are **future research targets**, not included among the first GPU-executable proposals:

| Nodes | Actor TP/PP/EP | Actor active GPUs | Rollout TP/PP/EP | Rollout active GPUs |
|---|---|---:|---|---:|
| 2 × 8 | 8 / 2 / 1 | 16 | 8 / 2 / 1 | 16 |
| 4 × 8 | 8 / 4 / 1 | 32 | 8 / 4 / 1 | 32 |

Both roles would occupy the same pool **sequentially**, not additional devices. Implementing Actor TP8 requires new DSV4 numerical kernels, full-K/collective bitwise semantics and independent validation. Optional MoE parallel folding (`EP8/ETP1` on TP8 ranks) is a separate design to validate, **not** a current supported switch. Do not change the approved rank topology simply to occupy every GPU.

## Historical N1–N5 single-node results — do not confuse workloads

| Result | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|
| Actor TP/PP/EP | 1/2/1 | 1/2/1 | 1/2/1 | 1/2/1 | 1/2/4 (8 Actor GPUs) |
| Rollout TP | 1 | 2 | 4 | 8 | 8 |
| Fixed-weight raw-FP32 parity (57/57) | PASS | PASS | PASS | PASS | PASS |
| Copy GRPO real effective updates | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| Pre-update DAPO FP32 parity (907,704 tokens) | 0 mismatch | 0 mismatch | 0 mismatch | 0 mismatch | 0 mismatch |
| **DAPO effective mathematical GRPO updates** | **0/3** | **0/3** | **0/3** | **0/3** | **0/3** |
| Formal long-context LCC 3-step | PASS | PASS | PASS | Not completed | Not run |

The original seven-layer model has insufficient language and mathematical ability. DAPO gave invalid answers and zero advantages; its Zero Mismatch is a **numeric parity** result, not successful DAPO training. Copy did perform real optimizer updates and post-update audits, but does not prove copied-text accuracy. The MI300X N1–N3 LCC results were obtained with a separate image from AMD's later MI308X N4/N5 Copy results. For versions, original evidence, Docker image IDs and task boundaries see [Seven-layer results](single-node-7l/README.md) and [PR #711 historical matrix](https://github.com/RL-Align/RL-Kernel/pull/711#issuecomment-7208249593).

## Baseline and software versions

| Source | Pinned reference / scope |
|---|---|
| RL-Kernel | [RL-Align/RL-Kernel dsv4-rocm](https://github.com/RL-Align/RL-Kernel/tree/dsv4-rocm), initial locked SHA 363686d13c870bf65e62b6224c92bd40395f8ab0 |
| verl fork | [RL-Align/verl main](https://github.com/RL-Align/verl/tree/main), initial locked SHA 31290b9af3b1225e928fb9385a1014557fc7484e |
| Pinned Docker Hub dependency base | vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f |
| vLLM base | c07d58dc82d75f7d1a947b3264b460384ec3e18d |
| Megatron-LM base | 97b50bdd936022ef58031c35db6d10581c181be0 |
| Full DeepSeek V4 Flash model | Original 43-layer revision 60d8d70770c6776ff598c94bb586a859a38244f1 |
| DAPO-Math-17k | Revision 65877096c24ffa7abc4e4fa5edb95cf3413a5674 |

See [43L source lock](full-43l-no-dp/sources.lock.json). The base image originated from **four-layer testing**, but the derived runtime pins the 43-layer-capable RL-Kernel/verl code. It does not contain a pre-validated 43-layer checkpoint. AMD must supply the complete original multi-shard checkpoint and verified original DAPO Parquet, build a derived GPU-architecture-specific image, and save exact SHA256, ROCm/driver, .so and GPU provenance.

## AMD first steps — CPU planning and Docker preparation

Run this from a clean `recipes:main` checkout on the AMD head node. This is an **inspection-only** starting point: the four-node runtime still needs the framework adaptations described above.

```bash
git clone --branch main https://github.com/RL-Align/recipes.git
cd recipes
git rev-parse HEAD                      # record exact recipe revision
export WORK=/shared/dsv4-43l
export PROFILE=M4-3
export GPU_ARCH=gfx942                  # MI300X
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-3.json "$WORK/m4-3.json"

# Candidate geometry and Docker build command only:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh

# After editing the site/model/data placeholders in $WORK/m4-3.json:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site
```

The preflight emits `m4-3-cpu-contract.json` and `m4-3-docker-plan.json` under `WORK`. Actual image building is a separate, explicit step using [build_image.py](full-43l-no-dp/build_image.py). The original dependency image is **not** a prevalidated 43-layer runtime. AMD must verify the hardware, full checkpoint, original data, compiled libraries and source/image hashes before attempting real training.

The complete sequence, external verl comparison, MI300X memory feasibility gate, failure triage and handoff format are in the [AMD runbook](full-43l-no-dp/AMD-RUNBOOK.md). All current M2/M4 JSON profiles retain `CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED` and cannot be run directly through the old root `run.py`.

## Full-model GPU acceptance and report contract

Reference the [official verl ROCm DSV4 script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) for full checkpoint import, DAPO reward and validated QAT/FP8/BF16 training setup. Do **not** assume that RL-Kernel strict TP8/PP4 is already GPU proven because upstream supports FP8 training. The strict path requires additional PP×TP integration and explicit original checkpoint stage remapping.

For each selected M2/M4 config, run real short-smoke first, then consistent full-model DAPO-Math-17k (`8 prompts × 16 responses`, 1024 prompt cap, 7168 response cap, 3 genuinely effective updates), with raw FP32 compared token count and **zero bit mismatches** at v0/v1/v2/v3 and post-update fresh/fixed audits. After that, longer official-scale workloads can be compared to upstream verl with matching constraints and clearly separated run IDs.

Deliver [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Actor Logprob/Train, Rollout Time/Throughput, Sync/Restore/Audit and End-to-End Time, real reward/advantage/policy loss, strict mismatch and independent verifier. Add full model/data/driver/ROCm/vLLM/CK/AITER/container SHA manifests and a credential-free W&B Offline ZIP. Keep two-node, four-node, local-TP8 and cross-node-TP8 performance separate, and mark KL as N/A when disabled.

## Preserved previous recipe

The old [four-layer README](LEGACY-FOUR-LAYER-README.md), [four-layer model/data lock](sources.lock.json), [four-node 4L template](configs/four-node-32gpu.json) and root `run.py` remain for historical reproducibility. **They are not the current full-model launch recipe.** Their earlier topology and evidence have not been reclassified as four-node 43-layer acceptance.
