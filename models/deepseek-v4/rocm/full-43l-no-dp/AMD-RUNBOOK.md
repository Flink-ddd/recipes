# AMD ROCm — DeepSeek V4 Flash 4-node handoff

This is the operational runbook for the [DeepSeek V4 ROCm Recipe](../README.md). It is organized like the [upstream verl ROCm GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh): prerequisites, exact model/data, parameter reference, bring-up, validation, metrics and known limitations. The experiment itself is **not** the upstream worker layout.

**Status — planning / CPU contract only.** None of the complete 43-layer multi-node profiles is GPU-qualified. The existing strict RL-Kernel/verl paths still require implementation before a real GRPO job. Do not report a CPU preflight as a training pass.

## 1. Scope and sources of truth

| Source | Purpose |
| --- | --- |
| [Overview](../README.md) | N1–N5 history and M2/M4 experiment matrix |
| [Full-depth plan](README.md) | Strict consistency constraints, model splits, blockers |
| [Candidate configurations](topology-matrix/configs/) | M2-1/2/3 and M4-1/2/3 exact placements |
| [Source lock](sources.lock.json) | RL-Kernel / verl / image / model / dataset initial revisions |
| [Topology checker](topology-matrix/check.py) | CPU geometry checks, not GPU scheduling |
| [Image builder](build_image.py) | Derived runtime from pinned dependencies; not an execution proof |
| [CPU preflight](amd_preflight.sh) | A single, non-executing AMD host command |
| [Upstream verl script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) | Functional baseline for actual full-model RL training |

The project uses `RL-Align/RL-Kernel` (`dsv4-rocm`), `RL-Align/verl` and `RL-Align/recipes`. Pin every source commit and the derived image ID for each recorded run. The source lock is an **initial planning snapshot**: an AMD fix in a separate PR requires an explicit lock update and a fresh validation record.

## 2. What differs from verl

| Item | Upstream verl ROCm example | RL-Kernel strict candidate |
| --- | --- | --- |
| GPU allocation | 4 nodes × 8 MI355X | 4 nodes × 8 MI300X (`gfx942` target) |
| Actor | TP1 / PP4 / EP8 across **32 GPU ranks** | M4-3: TP1 / PP4 / EP1 across **4 GPU ranks** |
| Rollout | Four node-local TP8 vLLM engines | One TP8 / PP4 model, one pipeline stage per node |
| Model | Original full DeepSeek V4 Flash | Same original 43-layer scope |
| Dataset | Native mathematics data, 64 prompts × 8 responses by default | DAPO-Math-17k, initial strict workload 8 × 16 |
| Prompt / response limits | 2048 / 8192 by default | 1024 / 7168 initial strict workload |
| Validation | Functional training / probability diagnostics | Independent raw-FP32 logprob equality, stage readback, fresh/fixed audits |

The upstream default `TRAIN_MODE=qat`, FP8 KV/indexer conventions, Router Replay R3, activation checkpointing and optimizer offload are **implementation references**, not proof of identical arithmetic in our strict path. Do not copy the upstream flags into an unimplemented RL-Kernel interface.

**Important capacity gate:** The initial M4-3 Actor uses only four GPUs and does not shard experts across eight ranks as upstream does. It may not fit the original full model on MI300X. Before optimizing or attempting real GRPO, measure parameter/optimizer/activation memory with the actual checkpoint. If OOM occurs, record peak allocation and submit a reviewed alternative; do not silently change M4-3 or truncate the model.

## 3. Site prerequisites

AMD should confirm the following before a run:

- Four homogeneous, allocated **8× MI300X** nodes, actual ROCm architecture `gfx942`, driver/ROCm/torch/RCCL versions and GPU ordinal mapping.
- Reachable, distinct private worker IPs; actual network interface, RDMA decision, stable inter-node RCCL connectivity and Ray availability.
- Linux host access to Git, Docker and Python 3, sufficient disk and a shared work directory. Confirm model/data permissions and storage throughput; do not assume the old truncated-model image contains the full weights.
- Original **43-layer DeepSeek-V4-Flash** safetensors shards, tokenizer and routing metadata, and native **DAPO-Math-17k** train/validation parquet with native mathematical reward.
- Immutable commit and checksum manifests for all code, data, checkpoint, Docker image and compiled kernels. Record the exact host identity and versions on *every* node.
- Exclusive ownership of the GPUs during each phase. Actor and Rollout are sequential residents of the same physical pool, with explicit resource release and complete weight/state hand-off.

No GPU result is implied by meeting these prerequisites.

## 4. CPU-only preparation (safe to run today)

From the AMD head node:

```bash
git clone --branch main https://github.com/RL-Align/recipes.git
cd recipes
git rev-parse HEAD                    # save this in the report

export WORK=/shared/dsv4-43l
export PROFILE=M4-3
export GPU_ARCH=gfx942                # MI300X
mkdir -p "$WORK"

# Keep site-specific secrets and paths OUTSIDE the repository.
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-3.json "$WORK/m4-3.json"

# First inspect the candidate geometry without requiring filled site fields.
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh

# Edit $WORK/m4-3.json: node_ips, interface, RDMA decision,
# hardware.architecture=gfx942, hardware.model=MI300X,
# checkpoint_dir and native train/validation parquet paths.
# Then check the declared site configuration:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site
```

The preflight writes `$WORK/m4-3-cpu-contract.json` and `$WORK/m4-3-docker-plan.json`. These receipts say `actual_gpu_execution_allowed=false` and `gpu_bitwise_validation=NOT_RUN`. They **do not** contact all worker hosts or verify real GPU memory, RCCL, native reward or numerical correctness.

The preflight only prints a Docker command. After independently checking the site and source lock, the image can be built explicitly:

```bash
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx942 --dry-run

# Optional preparation step, NOT a full-model GPU test:
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx942 --export
```

Save the *derived* image ID and source lock. Transfer the same image across four nodes, verify its hash after loading and confirm the real GPU architecture and matching binaries. The original Docker Hub dependency is not full-43L-qualified.

## 5. Experiment matrix and order

| Stage | Candidate | Actor TP/PP/EP | Rollout TP/PP/EP | Max active GPUs | Purpose |
| --- | --- | --- | --- | ---: | --- |
| A | **M4-3** | 1/4/1 | 8/4/1 | 32 | Four-stage ownership, node-local TP8 and cross-node Pipeline |
| B | **M4-2** | 1/2/1 | 8/4/1 | 32 | Actor/Rollout layer redistribution and full weight readback |
| C | **M4-1** | 1/2/1 | 8/1/1 | 8 | Single TP8 collective across all four hosts (2 ranks/host) |

This is a *qualification order*, not an assertion that M4-3 will fit or run first. M4-2 and M4-1 have an even more demanding two-stage Actor partition. Record the memory feasibility gate separately for each configuration.

If only two nodes are available, use M2-2 for node-local TP8 with Pipeline transport, M2-3 for different Actor stage ownership, and M2-1 for cross-host Tensor collective comparison. The same strict acceptance applies. Do not merge metrics across different topologies or GPU architectures.

## 6. Implementation gates: where AMD should submit fixes

| Gate | Required implementation or measurement | Owner repository |
| --- | --- | --- |
| TP8 + PP2/PP4 | Exact rank groups, collective order, stage-local model loading and native vLLM worker behavior | RL-Kernel / vLLM integration |
| Generalized stage sync | Actor export, Rollout load/readback, weight-version barriers and all PP rank acknowledgements | RL-Align/verl + RL-Kernel |
| Phase hand-off | Safe unload/reload and optimizer, scheduler, RNG and checkpoint continuity | RL-Align/verl + RL-Kernel |
| MI300X full-model capacity | Peak per-rank memory, offload/recompute decisions, original FP8/FP4 MoE paths | AMD with implementation PRs |
| Distributed communication | RCCL network, physical rank placement, cross-host Tensor/PP messages and numeric ordering | AMD with relevant framework PRs |

Do not weaken strict comparisons, return synthetic reward values or mark a failed configuration PASS. When an integration blocker appears, retain its exact reproducer and submit the smallest framework PR, then rebuild the image, refresh source SHAs and repeat affected tests. Keep the proposed site/config JSON separate from code changes.

## 7. Acceptance sequence

1. **Site gate:** topology checks, identical image hashes, complete 43-layer checkpoint and all required data, real 4-node RCCL health, full-model load and per-rank HBM/host-memory accounting.
2. **Small smoke:** real DAPO math prompts and verifiable rewards. Verify all pipeline ranks, generation, Actor/Rollout independent FP32 scoring and policy export/readback; smoke is not formal acceptance.
3. **Formal load:** 8 prompts × 16 generated responses, prompt cap 1024, response cap 7168, **three genuinely effective optimizer updates**, unchanged reward semantics and common dataset seed.
4. **Bitwise gate:** compare raw finite FP32 Actor and Rollout logprobs on *all valid response tokens* at v0/v1/v2/v3. Require **zero mismatched bits**, complete full-depth tensor checks and post-update fresh/fixed audits.
5. **Training gate:** nonzero advantages, finite nontrivial gradients and loss, updated parameter/optimizer digests, correct version progression and no stale or skipped weight synchronization.
6. **Performance gate:** collect real Actor scoring/training, rollout generation, reload/sync/audit, E2E step time, logical-token throughput, reward, policy loss, GPU peak HBM and network profile. Mark KL `N/A` if not enabled.
7. **Baseline:** run the upstream verl script under a separately labelled, feasible configuration. Match model/data/precision/load wherever practical and report deviations explicitly. Its default 32-GPU Actor and four TP8 Rollout engines are **not** the same experiment as one TP8/PP4 Rollout model.

Stop at the first failing gate and preserve evidence. A failed math-reward or zero-advantage step is not a valid optimizer update. Never report seven-layer Copy results as full-model math acceptance.

## 8. AMD delivery package

For each candidate provide:

- `status.json`: `NOT_RUN` / `BLOCKED` / `FAIL` / `PASS`, execution stage, failure reason and source/image lock.
- `site.json` with private host details redacted where required; physical GPU mapping, actual interface, architecture, RDMA result and cluster diagnostics.
- `metrics.csv` / `metrics.json` / `matrix.md`: compared response tokens, mismatches, mean/max FP32 difference, policy version, reward, advantages, loss and times by stage.
- Independent verifier receipts and fresh/fixed audit outputs for each actual update. Keep first-divergence traces and failed attempts.
- Peak GPU memory, network and RCCL traces, exact image/model/dataset SHA256 and all relevant source revisions.
- A **credential-free** W&B Offline ZIP, plots, `SYNC.md` and `SHA256SUMS`. Do not include API keys or complete model weights.

A formal result is `PASS` only if all numerical, optimizer and evidence requirements succeed on the specified model, hardware and source lock. CPU planning output and derived-image build results must remain separately marked `NOT_RUN`.

## 9. Troubleshooting and known limitations

| Failure | First investigation | Report |
| --- | --- | --- |
| Full Actor OOM | Model shards, experts per rank, optimizer/offload/recompute footprint | Per-rank peak memory and failing allocation |
| Rollout rejects TP8/PP4 | Strict integration permission/rank mapping not yet implemented | Exact rejection and implementation PR |
| PP stage readback mismatch | Original tensor ownership, layer split, all-rank acknowledgements | First missing or non-identical tensor |
| RCCL hang or variation | Rank map, interface, transport, reduction order | Actual nodes, ranks, trace and first differing value |
| DAPO reward/advantage invalid | Tokenizer/ground truth/native scoring/data revision | Unchanged raw inputs and invalid reward counts |
| W&B/report missing | Offline run IDs, manifest and credential-safe packaging | Report/ZIP validation failure |

**Bottom line:** This is a maintainable AMD **development and acceptance recipe**, not a one-command four-node trainer. verl is a functional reference; our independent bitwise target and multi-stage architecture must be implemented and proven on real GPUs.
