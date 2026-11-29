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

## Full 43-layer four-node matrix — no DP

Actor occupies nodes 0–1 and Rollout occupies nodes 2–3, using distinct GPU sets. Every role has a single model pipeline, no Data Parallel replicas, no Expert Parallelism and no Actor Tensor Parallelism. PP is the only intentionally varied dimension in this first qualified design.

| Configuration | Actor TP / PP / EP / DP | Rollout TP / PP / EP / DP | Original layer split | Actor GPUs | Rollout GPUs | Active GPUs / 32 |
|---|---|---|---|---:|---:|---:|
| [M1](full-43l-no-dp/configs/m1-four-node.json) | 1 / 4 / 1 / **1** | 1 / 4 / 1 / **1** | 11,11,11,10 | 4 | 4 | 8 |
| [M2](full-43l-no-dp/configs/m2-four-node.json) | 1 / 8 / 1 / **1** | 1 / 8 / 1 / **1** | 6,6,6,5,5,5,5,5 | 8 | 8 | 16 |
| [M3](full-43l-no-dp/configs/m3-four-node.json) | 1 / 16 / 1 / **1** | 1 / 16 / 1 / **1** | 3×11 + 2×5 | 16 | 16 | 32 |

All candidates: Actor ETP1, CP1; MTP disabled; Rollout has one instance. **DP1 means no duplicated Data Parallel replicas**, rather than an absent configuration dimension. The stages partition 43 original layers exactly once; the first PP stage owns all three hash-routed layers.

Why not Actor TP2/4/8 or EP4/8 yet? The strict RL-Kernel DSV4 actor path currently gates TP1, and seven-layer EP4 depended on **Dense DP4**, which violates the new no-DP goal. Changing those restrictions without new numerical implementations would invalidate the claimed Zero Mismatch. M1 and M2 intentionally leave some of the allocated 32 GPUs idle; M3 uses all 32, with a potentially larger PP bubble.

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

## AMD first steps — safe static preparation

Requirements: four AMD nodes with eight GPUs each; homogeneous verified GPU architecture (gfx942 or gfx950); Git, Docker and a compatible ROCm driver; inter-node connectivity, authorized SSH and shared model/data paths. All host values below are placeholders.

```bash
git clone --branch feat/dsv4-43l-4node-no-dp-20261129 https://github.com/RL-Align/recipes.git
cd recipes
export WORK=/shared/dsv4-43l

# Pick one topology, then edit copies outside this checkout:
cp models/deepseek-v4/rocm/full-43l-no-dp/configs/m1-four-node.json "$WORK/site-m1.json"
# Update real node IP, SSH, interface, RDMA, GPU architecture and data/model paths.

# CPU-only planning. The JSON explicitly says NOT_GPU_ACCEPTED:
python3 models/deepseek-v4/rocm/full-43l-no-dp/preflight.py \
  --config "$WORK/site-m1.json" --output "$WORK/plan-m1.json"

# Docker Hub dependency pull + full-source image preview:
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx950 --dry-run

# Build source-pinned runtime after reviewing the exact pins:
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx950 --export
```

For MI300X use gfx942 instead of gfx950. On a new machine this generates a fresh runtime image and optionally exports its Docker archive for identical use across the four nodes. Read [the complete handoff](full-43l-no-dp/README.md) for cache, model, dataset and GPU requirements.

**This branch does not yet execute 43L multi-node GRPO.** The current strict verl path still has a two-PP-stage check, and full-43L PP4/8/16 state synchronization, vLLM multi-node PP and GPU numerical equivalence need implementation and verification. The preflight generator is intentionally non-executing until those issues are solved in reviewed RL-Kernel/verl code. Do not run legacy root run.py with these site JSONs.

## Upstream multi-node baseline and formal acceptance

Reference: [upstream verl DeepSeek-V4-Flash ROCm GRPO script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh). It uses a complete model on AMD multi-node systems, normal math datasets and QAT/FP8/BF16 training modes. Its Actor PP4/EP8 and rollout TP8 settings do not satisfy the present RL-Kernel strict TP1/EP1/DP1 comparison contract, and upstream training stability is **not** proof of bitwise Zero Mismatch.

When framework integration is qualified, each M1/M2/M3 must run the same pinned full-model checkpoint and normal DAPO-Math-17k reward, first genuine short GRPO smoke then 8 prompts × 16 responses, up to 1,024 prompt and 7,168 response tokens, **three effective optimizer updates**, v0 and post-v1/v2/v3 independent Actor vs Rollout raw FP32 parity and final audit. No fake reward, allclose, dropped tokens, or silent topology fallback.

Final report: [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style performance/consistency table (Actor logprob and train, Rollout generation and weight sync, tokens/active-GPU/s, E2E, reward, advantage, loss and bitwise mismatch), full source/image/model/data provenance, and reproducible offline W&B ZIP with SHA256SUMS and SYNC.md. Mark KL as N/A if the chosen strict path keeps KL loss disabled. Do not compare MI300X vs MI308X performance as if same hardware.

## Preserved previous recipe

The old [four-layer README](LEGACY-FOUR-LAYER-README.md), [four-layer model/data lock](sources.lock.json), [four-node 4L template](configs/four-node-32gpu.json) and root run.py remain in the repository for historical reproducibility. **Those legacy files still implement DP and are not the active no-DP full-model recipe.** They have not been retroactively modified or claimed as four-node 43L acceptance.
