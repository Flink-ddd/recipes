# DeepSeek V4 Flash on AMD ROCm

RL-Align / RL-Kernel + verl + Megatron-LM Actor + vLLM Rollout.

**Current project direction: full 43-layer model, four physical AMD nodes, strictly DP1 (no data parallel replicas), native DAPO-Math-17k and independently verified FP32 bitwise actor/rollout parity.**

**Status:** 43L four-node topologies are candidates; full-model multi-stage synchronization and GPU acceptance are still pending. Do not claim production readiness from CPU preflight alone.

## Experimental families

| Experiment | Model | Nodes / GPUs | Data parallelism | GPU acceptance | Entry point |
|---|---|---|---|---|---|
| Current four-node full-model plan | Full 43 original layers | Four 8-GPU AMD nodes | **Actor DP1, Rollout DP1** | PLANNED; not yet GPU accepted | [Full-43L No-DP](full-43l-no-dp/README.md) |
| Previously measured single-node N1–N5 | Original layers 0–6 | One 8-GPU MI300X; AMD MI308X follow-up | N1–N4 DP1; historical N5 **Dense DP4 / Expert DP1** | Fixed/Copy 3/3 all five; formal LCC only N1–N3 | [Seven-layer results](single-node-7l/README.md) |
| Archived four-layer development recipe | Original layers 0–3 | One/four nodes | Legacy PP2×DP2/DP8 | CPU acceptance for experimental topology; not the current target | [Legacy instructions](LEGACY-FOUR-LAYER-README.md) |

The archived four-layer run.py/configs are kept for reproducibility. **Do not use the old four-node-32gpu.json or root run.py as the current no-DP 43L launch configuration**: that code still provisions a four-layer Actor PP2×DP8 plus multiple Rollout PP2 replicas. We have not silently changed it or reclassified its results.

## Recommended full 43-layer multi-node validation matrix — TP8 + PP, no DP

**This is the agreed technical roadmap, not yet a running GPU recipe.** Unlike the earlier CPU-only PP-only M1/M2/M3 candidates, the primary plan keeps Rollout TP8 and varies physical TP placement and inter-node PP. Actor TP1 remains the current strict DSV4 limitation. All groups are one logical model per role, Actor/Rollout **phase reuse**, EP1/ETP1/CP1/Dense DP1/Expert DP1, and have **zero DP replicas**.

### Four nodes × 8 GPUs (M4: primary AMD target)

| Group | Actor TP/PP | Actor GPUs | Rollout TP/PP | Rollout GPUs | Placement & numerical focus |
|---|---|---:|---|---:|---|
| [M4-1](full-43l-no-dp/topology-matrix/configs/m4-1.json) | 1/2 | 2 | 8/1 | 8 | One TP8 group split **2+2+2+2 across four nodes**; cross-node TP collective, compare against node-local TP8 |
| [M4-2](full-43l-no-dp/topology-matrix/configs/m4-2.json) | 1/2 | 2 | 8/4 | 32 | TP8 **within each node**, PP4 **across four nodes**; actor PP2→rollout PP4 stage ownership/readback |
| [M4-3](full-43l-no-dp/topology-matrix/configs/m4-3.json) | 1/4 | 4 | 8/4 | 32 | Actor PP4/rollout PP4, node-local TP8, end-to-end multi-stage sync |

Because training and inference phases share the same physical GPU pool, **peak** active cards are 8, 32 and 32, not Actor GPUs + Rollout GPUs. M4-1 intentionally uses only eight of the available 32 cards during Rollout. M4-2/M4-3 use all 32 cards during Rollout. M4-1's cross-node TP8 is distinct from node-local TP8; they cannot be treated as identical transport without a real GPU test.

Original full 43 layers: Actor PP2 `[22,21]`, Actor PP4 `[11,11,11,10]`, Rollout PP1 `[43]`, Rollout PP4 `[11,11,11,10]`; no duplicated layers; the first stage contains the first three hash-routed layers. These are **candidate partitions** and may need capacity/performance adjustment after actual full-model GPU profiling.


**Recommended AMD execution order for the full 43-layer model:** start with **M4-3** (Actor PP4, one stage per node; Rollout intra-node TP8 and inter-node PP4), because its 11/11/11/10 Actor partition is closer to the upstream full-model pipeline and has a smaller per-stage memory footprint than Actor PP2. If M4-3 passes, run **M4-2** to isolate Actor PP2 vs PP4 stage remapping while keeping Rollout TP8/PP4 unchanged. Use **M4-1** last as an optional cross-node TP8 communication diagnostic; it is not the preferred full-model throughput configuration. All three remain **unvalidated candidates**. Do not substitute a smaller model or change their accepted workloads to work around memory limits.

**Architectural distinction:** upstream verl's published full-model layout uses Actor TP1/PP4/EP8 on 32 ranks, while our current experimental Actor TP1/PP4/EP1/DP1 uses **4 ranks** during the Actor phase and has no EP sharding. It does not inherit upstream's memory budget or performance. In the **Rollout** phase, TP8/PP4 uses all 32 GPUs, with four TP8 groups partitioning model layers; those groups are **pipeline stages of one model**, not four data-parallel replicas. Actual GPU placement, weight redistribution and stage readback must be implemented before the plan can run.

### Two nodes × 8 GPUs (M2: staged communication qualification)

| Group | Actor TP/PP | Actor GPUs | Rollout TP/PP | Rollout GPUs | Focus |
|---|---|---:|---|---:|---|
| [M2-1](full-43l-no-dp/topology-matrix/configs/m2-1.json) | 1/2 | 2 | 8/1 | 8 | Cross-node TP8 as 4+4, compare with an independent node-local TP8 reference |
| [M2-2](full-43l-no-dp/topology-matrix/configs/m2-2.json) | 1/2 | 2 | 8/2 | 16 | TP8 inside each node; two PP stages across nodes |
| [M2-3](full-43l-no-dp/topology-matrix/configs/m2-3.json) | 1/4 | 4 | 8/2 | 16 | Actor PP4 expansion, Rollout TP8/PP2 and complete stage readback |

These M2 configurations also use serialized Actor/Rollout phase reuse and DP1. For comparison, a distinct **one-node TP8 baseline** must also be measured, not silently substituted for the cross-node TP case. Candidate files document GPU maps and can be checked with the CPU-only validator below.

### Why not simply copy upstream verl's 32-GPU topology?

The [upstream verl ROCm full-model script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) is our *functional reference*: full DSV4 with Megatron Actor, vLLM Rollout, native DAPO math reward, Actor TP1/PP4/EP8, node-local Rollout TP8/EP1/DP1, four nodes × eight AMD GPUs, QAT/FP8/BF16 modes, R3 Router Replay, GSPO training, and math evaluation. **Do not copy its Actor EP8 layout as our no-DP configuration**: with Actor TP1 × PP4 across 32 GPU ranks, conventional Dense DP is 8 (expert groups can use EP8 while Expert DP remains 1). Our first strict phase keeps EP1 and Dense DP1, then investigates MoE folding/Actor TP8 once explicitly implemented and qualified.

Upstream's probability/FP8 QAT alignment and completed mathematics training are not the same as RL-Kernel raw-FP32 **Zero Mismatch**. We first require genuine math GRPO steps, per-token raw-FP32 parity, original weight readback and post-update fresh/fixed audits. No `allclose`, lowered target load or invented PASS. The normal DAPO workload is held constant within each comparison; a short diagnostic uses a separate report from formal 8×16, 1024/7168, three-update validation. KL is N/A if the strict path leaves it disabled.

### Implementation status and alternative PP-only experiments

**Not yet supported by the current strict RLK/verl code:** Rollout `TP8+PP2/PP4`, a TP8 group split across multiple physical nodes, some dynamic PP rank checks and full 43L multi-stage weight readback. The existing [strict Rollout config](https://github.com/RL-Align/RL-Kernel/blob/dsv4-rocm/rl_engine/integrations/orchestrators/verl/pipeline_rollout.py) permits `TP1+PP>=1` or `PP1+TP1/2/4/8`, not TP8/PP4. These M2/M4 files **cannot be passed directly to the current root `run.py`**. They are fail-closed geometry specs to guide the necessary RL-Kernel and verl implementation PRs.

The earlier [M1/M2/M3 PP-only candidate plans](full-43l-no-dp/README.md#alternative-pp-only-candidates) remain available as optional debugging/fallback experiments, **not** the primary TP8/PP4 project goal. All GPU results for the new M2/M4 matrix remain `NOT_RUN` until AMD executes the real model.

### Later stage: use every GPU for both Actor and Rollout, still without DP

These are **future research targets**, not included among the first GPU-executable proposals:

| Nodes | Actor TP/PP/EP/Dense DP | Actor active GPUs | Rollout TP/PP/DP | Rollout active GPUs |
|---|---|---:|---|---:|
| 2 × 8 | 8 / 2 / 1 / **1** | 16 | 8 / 2 / **1** | 16 |
| 4 × 8 | 8 / 4 / 1 / **1** | 32 | 8 / 4 / **1** | 32 |

Both roles would occupy the same pool **sequentially**, not 32/64 additional devices. Implementing Actor TP8 requires new DSV4 numerical kernels, full-K/collective bitwise semantics and independent validation. Optional MoE parallel folding (`EP8/ETP1` on TP8 ranks, Expert DP1) is a separate design to validate, **not** a current supported switch. Never enable dense DP just to reach full GPU occupancy.

## Historical N1–N5 single-node results — do not confuse workloads

| Result | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|
| Actor PP/TP/EP | 2/1/1 | 2/1/1 | 2/1/1 | 2/1/1 | 2/1/4 (Dense DP4) |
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

## AMD first steps — CPU topology and Docker preparation

Run the following from the head node in the recipes PR #6 branch. Fill actual IPs, network and mount paths, then use the **new candidate matrix checker**, not the legacy 4L root executor:

```bash
git clone --branch feat/dsv4-43l-4node-no-dp-20261129 https://github.com/RL-Align/recipes.git
cd recipes
export WORK=/shared/dsv4-43l
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-2.json "$WORK/m4-2.json"
# Edit WORK/m4-2.json node IPs, network, path values and real ROCm GPU architecture.
python3 models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/check.py "$WORK/m4-2.json"
# Check site values only after replacing placeholders:
python3 models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/check.py "$WORK/m4-2.json" --check-site
# Build a source-pinned dependency runtime; NOT yet proof of 43L GPU acceptance:
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx950 --dry-run
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx950 --export
```

Use gfx942 only when the actual cluster architecture is gfx942. Confirm source, Docker and .so hashes on all hosts. All configs carry `CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED`; the checker must **never launch GRPO** or claim a GPU pass. See the [full handoff](full-43l-no-dp/README.md) for the framework modifications and complete asset preparation needed before execution.

## Full-model GPU acceptance and report contract

Reference the [official verl ROCm DSV4 script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) for full checkpoint import, DAPO reward and validated QAT/FP8/BF16 training setup. Do **not** assume that RL-Kernel strict TP8/PP4 is already GPU proven because upstream supports FP8 training. The strict path requires additional PP×TP integration and explicit original checkpoint stage remapping.

For each selected M2/M4 config, run real short-smoke first, then consistent full-model DAPO-Math-17k (`8 prompts × 16 responses`, 1024 prompt cap, 7168 response cap, 3 genuinely effective updates), with raw FP32 compared token count and **zero bit mismatches** at v0/v1/v2/v3 and post-update fresh/fixed audits. After that, longer official-scale workloads can be compared to upstream verl with matching constraints and clearly separated run IDs.

Deliver [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Actor Logprob/Train, Rollout Time/Throughput, Sync/Restore/Audit and End-to-End Time, real reward/advantage/policy loss, strict mismatch and independent verifier. Add full model/data/driver/ROCm/vLLM/CK/AITER/container SHA manifests and a credential-free W&B Offline ZIP. Keep two-node, four-node, local-TP8 and cross-node-TP8 performance separate, and mark KL as N/A when disabled.

## Preserved previous recipe

The old [four-layer README](LEGACY-FOUR-LAYER-README.md), [four-layer model/data lock](sources.lock.json), [four-node 4L template](configs/four-node-32gpu.json) and root run.py remain in the repository for historical reproducibility. **Those legacy files still implement DP and are not the active no-DP full-model recipe.** They have not been retroactively modified or claimed as four-node 43L acceptance.
