# DeepSeek V4 Flash on AMD ROCm

RL-Align / RL-Kernel + verl + Megatron-LM Actor + vLLM Rollout.

**Current project direction: the full 43-layer model on four physical AMD nodes, Actor TP1/PP4/EP8 on all 32 GPUs, and three Rollout engine layouts (4×TP8, 2×TP8/PP2, 1×TP8/PP4), using native DAPO-Math-17k and independent FP32 bitwise verification.**

**Status:** 43L four-node topologies are candidates; full-model multi-stage synchronization and GPU acceptance are still pending. Do not claim production readiness from CPU preflight alone.

## AMD quick start and handoff

- **Start here:** [AMD four-node runbook](full-43l-no-dp/AMD-RUNBOOK.md) — prerequisites, input data, initial commands, rollout/actor configuration, implementation blockers, real GPU acceptance and deliverables.
- **CPU-only entry point:** [amd_preflight.sh](full-43l-no-dp/amd_preflight.sh) — inspect a selected M2/M4 candidate and produce a Docker build plan. It does **not** launch multi-node training.
- **Upstream reference:** [verl ROCm four-node GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh). Its Actor TP1/PP4/EP8 uses 32 GPU ranks. Our M4-1 matches the physical parallel layout for functional comparison; M4-2 and M4-3 vary Rollout pipeline depth and engine count.
- **Acceptance and performance:** full original 43-layer DAPO training, three effective GRPO updates, independent FP32 Zero Mismatch, then five warmups and twenty measured steps. See the [performance receipt and reporting contract](full-43l-no-dp/PERFORMANCE.md). CPU and Docker results are not GPU acceptance.


## Experimental families

| Experiment | Model | Nodes / GPUs | TP / PP / EP layout | GPU acceptance | Entry point |
|---|---|---|---|---|---|
| Current four-node full-model plan | Full 43 original layers | Four 8-GPU AMD nodes | Actor **1/4/8** (32 GPUs); Rollout **4×8/1/1**, **2×8/2/1**, or **1×8/4/1** | PLANNED; not yet GPU accepted | [Full-model validation plan](full-43l-no-dp/README.md) |
| Previously measured single-node N1–N5 | Original layers 0–6 | One 8-GPU MI300X; AMD MI308X follow-up | Actor **1/2/1** (N1–N4), **1/2/4** (N5); Rollout TP **1/2/4/8** | Fixed/Copy 3/3 all five; formal LCC only N1–N3 | [Seven-layer results](single-node-7l/README.md) |
| Archived four-layer development recipe | Original layers 0–3 | One/four nodes | Earlier PP2 worker layout; not the current topology | CPU acceptance for experimental topology; not the current target | [Legacy instructions](LEGACY-FOUR-LAYER-README.md) |

The archived four-layer `run.py` and configurations are retained for historical reproducibility. **Do not use the old `four-node-32gpu.json` or root `run.py` to launch the current 43-layer experiments**: those files implement an older worker layout and a truncated model. Their results are not full-model GPU acceptance.

## Full 43-layer performance and numerical validation matrix

**This is the primary four-node AMD matrix (4 × 8 MI300X).** The Actor is consistently **TP1/PP4/EP8 on 32 GPUs**, matching verl's main parallel layout and using 11/11/11/10 original layers across Pipeline stages. Each of the four nodes owns eight EP ranks for its Actor stage. This avoids treating a four-card Actor as a feasible full-model training baseline without measurements.

The Rollout always uses **32 physical GPUs** but varies its logical engine topology. One engine's TP8 ranks stay within a node; PP communication traverses nodes for M4-2/M4-3. Actor and Rollout occupy the same GPU pool **in separate phases**, not simultaneously.

### AMD delivery scope and priorities

**Current AMD delivery: Matrix A only.** **P0** is the verl-aligned **M4-1** 32-GPU baseline, including full-model DAPO training, three effective GRPO updates, independent raw-FP32 Zero Mismatch, complete policy-version/readback audits and measured performance. **P1** is M4-2 and M4-3 Pipeline extension after M4-1 has been qualified; neither is a prerequisite for accepting the initial M4-1 milestone.

**Matrix B (C1–C5) is optional Phase 2 and explicitly out of scope for the current AMD delivery.** AMD does **not** need to implement its EP4/TP4 variants, run C1–C5 or supply Matrix B evidence for Matrix A / M4-1 acceptance. Leaving Matrix B as `NOT_RUN` must not block the current milestone. This scope separation does **not** relax any correctness, effective-update or performance requirements for a Matrix A configuration that is actually submitted as `PASS`.

### Four nodes × 8 GPUs — primary M4-1 through M4-3

| Group | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout engines | Rollout GPUs | Main measurement |
|---|---|---:|---|---:|---:|---|
| [M4-1](full-43l-no-dp/topology-matrix/configs/m4-1.json) | 1/4/8 | 32 | 8/1/1 | 4 | 32 | verl-style four node-local TP8 engines; functional throughput baseline |
| [M4-2](full-43l-no-dp/topology-matrix/configs/m4-2.json) | 1/4/8 | 32 | 8/2/1 | 2 | 32 | Two independent two-node Pipeline engines; communication versus throughput |
| [M4-3](full-43l-no-dp/topology-matrix/configs/m4-3.json) | 1/4/8 | 32 | 8/4/1 | 1 | 32 | One four-node Pipeline engine; pipeline latency, utilization and stage sync |

**Recommended order: M4-1 → M4-2 → M4-3.** Start by confirming that the upstream-style full-model topology can load and train on **MI300X** (the upstream reference used MI355X). Then hold Actor/model/data/precision/load constant and change the Rollout layout. This is a controlled **throughput, latency, communication and consistency** comparison, not three arbitrary placements.

In standard Megatron rank semantics, Actor TP1/PP4/EP8 across 32 GPUs also implies replication of some non-expert weights. This is intentionally the verl-like 32-GPU training topology; do not relabel it as the earlier four-rank strict experiment or assume it has identical numerical behavior.

### Performance benchmark contract

First complete independent **raw-FP32 Zero Mismatch**, actual stage and model readback, and **three effective DAPO GRPO updates** at the common 8 prompts × 16 responses, 1024/7168 limits. Then run a **separately labelled steady-state benchmark** with five warmup steps and twenty measured steps. Record real (not projected) figures:

| Category | Measured metrics |
|---|---|
| Correctness | compared response tokens, mismatch count, fresh/fixed audit, version readback, gradients and reward |
| Actor | training time/step, Actor logprob time, peak HBM and host offload |
| Rollout | generation seconds, logical output tokens/second, TTFT where measurable, per-engine and total throughput |
| Communication | weight synchronization/reload, inter-node Pipeline transfer and RCCL time |
| End to end | GRPO step wall time, effective updates, GPU utilization, speedup versus matched native verl baseline |

When comparing the functional verl baseline, match checkpoint, precision, dataset, seed, batch and answer-length limits. Verl's QAT/FP8 proximity metric **does not** satisfy our independent bitwise gate. Never compare unlike GPU architectures as a same-hardware speedup.

### Matrix B — TP/EP numerical consistency sweep (optional Phase 2; not required for current AMD delivery)

The M4-1～M4-3 table above is **Matrix A: performance and scalability**. It keeps Actor TP1/PP4/EP8 and Rollout TP8 fixed, changing Rollout Pipeline depth and engine count. To assess flexible parallelism independently, **Matrix B** varies exactly one principal TP/EP dimension at a time while using the same full 43-layer checkpoint and fixed reference response tokens.

| Case | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs (one engine) | Purpose / qualification gate |
|---|---|---:|---|---:|---|
| **C1** | 1/4/8 | 32 | 8/1/1 | 8 | Numerical reference: select one node-local TP8 engine from M4-1 |
| **C2** | 1/4/4 | 32 | 8/1/1 | 8 | Isolate Actor EP4 vs EP8; verify changed expert-group layout and full-model HBM |
| **C3** | 1/4/8 | 32 | 4/1/1 | 4 | Isolate Rollout TP4 vs TP8; full checkpoint must fit on four GPUs |
| **C4** | 1/4/8 | 32 | 4/2/1 | 8 | TP4 combined with two Pipeline stages; verify stage-local weights and communication |
| **C5** | 1/4/8 | 32 | 8/2/1 | 16 | TP8 with two Pipeline stages; reuse the topology concept of one M4-2 engine |

**All C cases are new *unimplemented, GPU-unvalidated candidates*, not executable M4 JSON profiles.** Actor TP remains 1, and the Actor remains allocated all 32 GPUs. C2 changes the expert grouping within the eight ranks per Pipeline Stage: EP4 yields two expert groups per Stage and changes expert replication/aggregation. It must not be described as the same expert ownership as EP8. C3/C4 may fail MI300X memory or kernel feasibility and must report `BLOCKED` rather than silently truncating the model.

**Numerical acceptance is separate from performance:** first compare each Actor/Rollout pair's independently computed raw finite FP32 logprobs over *identical valid response token IDs* and the original weights; require zero bit mismatches. Also compare C2–C5 to C1 on the **same fixed tokens**, recording the cross-configuration mismatch count separately. Cross-configuration equality is an additional stronger goal, **not** an automatic consequence of Actor/Rollout parity. If training is feasible, require three genuine DAPO GRPO updates, v0–v3 versions, full weight readback and post-update fresh/fixed audit. Hold model revision, dataset, tokenizer, numerical precision, prompt/response IDs and reward contract fixed.

Do **not** compare C1–C5 raw throughput as if they used the same active GPU count. Matrix A remains the matched 32-GPU performance benchmark; Matrix B focuses on numerical sensitivity and explicit implementation/memory gates. See the [AMD Runbook](full-43l-no-dp/AMD-RUNBOOK.md#numerical-consistency-sweep-matrix-b) for execution and reporting requirements.

### Two-node and special communication diagnostics

The [M2-1/M2-2/M2-3 candidates](full-43l-no-dp/topology-matrix/configs/) remain **separate diagnostic prototypes**, not the main 32-GPU performance matrix. The original four-host **cross-node TP8 (2 ranks/host)** stress case is archived under [cross-node TP8 diagnostic](full-43l-no-dp/topology-matrix/diagnostics/cross-node-tp8-4node.json), not falsely presented as a throughput-optimal M4-1.

These earlier diagnostics have their own memory and integration constraints and are **not newly GPU-validated**. Future Actor TP8 variants require separate kernel and expert-rank validation; they must not silently replace the above EP8 baseline.

### Implementation status

The three M4 profiles are **CPU-validated topology specifications, not runnable strict GRPO jobs**. Real MI300X work still includes Actor EP8 strict training, four-engine policy synchronization, Rollout TP8 with PP2/PP4, stage-local original checkpoint remapping, RCCL and independent verification of all generated tokens and weight versions. GPU memory feasibility is a mandatory first gate.

See the [AMD four-node runbook](full-43l-no-dp/AMD-RUNBOOK.md) for the workload sequence, source pins, preparation commands, failure ownership, acceptance and W&B/CSV outputs.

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
export PROFILE=M4-1
export GPU_ARCH=gfx942                  # MI300X
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json "$WORK/m4-1.json"

# Candidate geometry and Docker build command only:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh

# After editing the site/model/data placeholders in $WORK/m4-1.json:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site
```

The preflight emits `m4-1-cpu-contract.json` and `m4-1-docker-plan.json` under `WORK`. Actual image building is a separate, explicit step using [build_image.py](full-43l-no-dp/build_image.py). The original dependency image is **not** a prevalidated 43-layer runtime. AMD must verify the hardware, full checkpoint, original data, compiled libraries and source/image hashes before attempting real training.

The complete sequence, external verl comparison, MI300X memory feasibility gate, failure triage and handoff format are in the [AMD runbook](full-43l-no-dp/AMD-RUNBOOK.md). All current M2/M4 JSON profiles retain `CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED` and cannot be run directly through the old root `run.py`.

## Full-model GPU acceptance and report contract

Reference the [official verl ROCm DSV4 script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) for full checkpoint import, DAPO reward and validated QAT/FP8/BF16 training setup. Do **not** assume that RL-Kernel strict TP8/PP4 is already GPU proven because upstream supports FP8 training. The strict path requires additional PP×TP integration and explicit original checkpoint stage remapping.

For each selected M2/M4 config, run real short-smoke first, then consistent full-model DAPO-Math-17k (`8 prompts × 16 responses`, 1024 prompt cap, 7168 response cap, 3 genuinely effective updates), with raw FP32 compared token count and **zero bit mismatches** at v0/v1/v2/v3 and post-update fresh/fixed audits. After that, longer official-scale workloads can be compared to upstream verl with matching constraints and clearly separated run IDs.

Deliver [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Actor Logprob/Train, Rollout Time/Throughput, Sync/Restore/Audit and End-to-End Time, real reward/advantage/policy loss, strict mismatch and independent verifier. Add full model/data/driver/ROCm/vLLM/CK/AITER/container SHA manifests and a credential-free W&B Offline ZIP. Keep two-node, four-node, local-TP8 and cross-node-TP8 performance separate, and mark KL as N/A when disabled.

## Preserved previous recipe

The old [four-layer README](LEGACY-FOUR-LAYER-README.md), [four-layer model/data lock](sources.lock.json), [four-node 4L template](configs/four-node-32gpu.json) and root `run.py` remain for historical reproducibility. **They are not the current full-model launch recipe.** Their earlier topology and evidence have not been reclassified as four-node 43-layer acceptance.
