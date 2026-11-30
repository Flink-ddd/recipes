# DeepSeek V4 Flash — full 43-layer ROCm performance and consistency Recipe

**Status: candidate planning + CPU-only contracts. Four-node MI300X GPU training, performance and strict numerical acceptance are NOT RUN.**

**AMD handoff:** [AMD-RUNBOOK.md](AMD-RUNBOOK.md) defines the environment, original checkpoint and DAPO files, source/image pins, functional baseline, full-model memory check, workload stages, performance report and submission requirements. [amd_preflight.sh](amd_preflight.sh) validates topology and prints a Docker build plan only.

The original full-model project remains in the historical directory `full-43l-no-dp` for stable links. The new 32-GPU Actor EP8 matrix intentionally follows the **verl-like training allocation** and must not be represented as a four-rank or replica-free Actor.

## Current AMD milestone — Matrix A required, Matrix B deferred

**P0 — current AMD delivery:** qualify **M4-1**, the verl-aligned full-model 32-GPU baseline, with original 43-layer DAPO GRPO, three effective optimizer updates, independent Actor/Rollout raw-FP32 Zero Mismatch, full weight-version/fresh-fixed audits and measured performance. **P1 — Matrix A extension:** M4-2 and M4-3 after the baseline, subject to their own PP2/PP4 integration and GPU qualification. They do **not** block the first M4-1 milestone.

**Matrix B (C1–C5) is optional Phase 2, NOT required for the current AMD delivery.** No EP4/TP4 implementation, C-case execution, additional Bitwise sweeps or Matrix B result artifacts are needed to accept the Matrix A P0 milestone. Matrix B may remain `NOT_RUN` without causing a current-delivery failure. All strict numerical, effective-update and performance requirements **still apply** to any Matrix A case being reported as `PASS`.

## Four-node primary performance matrix — 4 × 8 MI300X

**Actor common to all three:** Megatron-LM + RL-Kernel, TP1/PP4/EP8 (32 GPUs), ETP1, CP1, original 43-layer split `11/11/11/10`. Each node has eight EP ranks belonging to its Pipeline Stage. The rank layout contains ordinary replicated non-expert weights under Megatron semantics; its numeric and memory effects are part of real GPU qualification.

**Rollout common to all three:** vLLM + RL-Kernel, node-local TP8, EP1, 32 GPUs in the Rollout phase. Actor and Rollout reuse the same physical devices **sequentially**. Unlike Actor, Rollout changes engine count and Pipeline depth:

| Group | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Engines | Rollout GPUs | Experiment |
|---|---|---:|---|---:|---:|---|
| [M4-1](topology-matrix/configs/m4-1.json) | 1/4/8 | 32 | 8/1/1 | 4 | 32 | Four local TP8 engines; verl-style throughput baseline |
| [M4-2](topology-matrix/configs/m4-2.json) | 1/4/8 | 32 | 8/2/1 | 2 | 32 | Two PP2 pipelines across node pairs; latency/communication study |
| [M4-3](topology-matrix/configs/m4-3.json) | 1/4/8 | 32 | 8/4/1 | 1 | 32 | One PP4 pipeline across four nodes; full-depth cross-node staging |

M4-1 runs one independent full-model TP8 engine per node; M4-2 runs one engine on nodes 0–1 and one on nodes 2–3; M4-3 runs one four-stage model across nodes 0–3. All use the **same Actor configuration** to isolate Rollout throughput/latency and cross-node communication. An engine is not a Pipeline Stage, and four node-local engines must never be relabelled as one TP8/PP4 model.

**Recommended qualification order: M4-1 → M4-2 → M4-3.** Confirm the upstream-style baseline first, then add PP2 and PP4 complexity. The upstream four-node [verl script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) uses Actor TP1/PP4/EP8 on 32 **MI355X** GPUs and four local TP8 Rollout engines. It is a functional reference, **not a bitwise PASS** on MI300X. Real GPU memory feasibility, source compatibility and performance require new receipts.

## Numeric acceptance and realistic performance comparison

Use original **DeepSeek-V4-Flash 43 layers** and original **DAPO-Math-17k mathematics rewards**. Match seed, prompts, temperature, checkpoint, precision, input/output lengths and logical generated token counts in every M4 comparison. Never substitute truncated seven-layer Copy/LCC evidence or fabricated rewards.

1. **Capacity and infrastructure:** Confirm all 32 MI300X ranks can load the complete checkpoint using the chosen expert sharding, optimizer/parameter offload, activation recompute, real RCCL and all original expert/indexer/attention kernels. Record peak GPU/host memory.
2. **Correctness smoke:** Perform native math generation, independent Actor/Rollout raw-FP32 logprobs and stage/engine readback. All engines must receive the same policy version. Smoke is not an accepted training run.
3. **Formal strict acceptance:** 8 prompts × 16 responses, prompt cap 1024, response cap 7168; **three effective GRPO updates** with nonzero advantages, finite gradients/loss, changing weights, version v0–v3 and fresh/fixed post-update audits. Every generated token must have **zero bit mismatches**.
4. **Steady-state performance:** After correctness, run five warmup steps and twenty measured steps separately, recording useful logical tokens/s, per-engine and total Rollout throughput, Actor Logprob/Train seconds, E2E seconds/step, peak HBM, weight sync/reload/audit, inter-node RCCL time and communication volume.
5. **Baseline comparison:** Run the actual upstream verl script with matched model/precision/load on the same hardware (where supported) and report relative performance with explicit non-equivalent configurations; never call differing MI300X/MI355X values a same-hardware speedup.

[Performance and report contract](PERFORMANCE.md) requires `matrix.csv`, `matrix.json`, raw receipts, source/data/image checksums, timing diagrams, W&B Offline ZIP and a terminal status per group. No speedup, throughput or numerical success should be filled in until measured.

## Matrix B — full-model TP/EP numerical consistency sweep (optional Phase 2; out of current AMD scope)

Matrix A above is the **primary 32-GPU performance study**: the Actor remains TP1/PP4/EP8 and four-node Rollout deployments vary Pipeline depth and engine count. Matrix B instead asks whether the **same original model and fixed response token IDs** retain strict numerical agreement as Actor expert sharding or Rollout Tensor/Pipeline partitioning changes.

| Case | Actor TP/PP/EP | Actor active GPUs | Rollout TP/PP/EP | Rollout active GPUs (one engine) | One controlled question |
|---|---|---:|---|---:|---|
| **C1** | 1/4/8 | 32 | 8/1/1 | 8 | Canonical node-local TP8 scoring reference (one M4-1 engine) |
| **C2** | 1/4/4 | 32 | 8/1/1 | 8 | Does EP4 change routing, expert GEMM and aggregation bits versus EP8? |
| **C3** | 1/4/8 | 32 | 4/1/1 | 4 | Does TP4 change Tensor sharding, arithmetic or reductions versus TP8? |
| **C4** | 1/4/8 | 32 | 4/2/1 | 8 | Does TP4 plus two cross-node Pipeline stages preserve the full model? |
| **C5** | 1/4/8 | 32 | 8/2/1 | 16 | Does TP8 plus two Pipeline stages preserve strict scoring? |

All five are **candidate experiments only**: no C1–C5 execution configuration, GPU capacity or Bitwise result is currently certified. They must not be passed directly into the existing M4 JSON checker. The Actor TP stays at 1. C2 retains 32 physical Actor GPUs: each PP Stage still has eight ranks, but EP4 forms **two expert groups per Stage**, unlike EP8. Expert-weight replication and communication therefore change, and a real memory/optimizer/routing audit is required. C3/C4 may not fit the original model in MI300X HBM. Mark `CAPACITY_BLOCKED` or `IMPLEMENTATION_BLOCKED` with measured evidence rather than substituting a truncated checkpoint or an unsupported kernel.

### Distinguish two different numerical comparisons

1. **Actor versus Rollout (within each case):** independently calculate original finite FP32 logprobs for every valid token of the **same response-token sequence and original policy version**. Exact word-by-word equality is the acceptance target; no `allclose` shortcut.
2. **Cross-configuration (C2–C5 versus C1):** freeze original weights, prompt IDs, generated response token IDs, tokenizer and sampling inputs. Compare independent logprobs on **identical tokens** across the configurations. Report this mismatch count separately: passing Actor/Rollout parity in C2 does *not* imply C2 equals C1 bitwise.

When full-model execution is feasible, each accepted case also needs three effective DAPO mathematical GRPO updates, nonzero advantages, correct v0–v3 policy versions, real parameter changes, full readback and fresh/fixed post-update audits. Preserve kernel/ROCm/source hashes, exact first-divergence trace, model/data SHA256 and a clear `PASS`, `FAIL`, `BLOCKED` or `NOT_RUN` status. Different active GPU counts mean **C1–C5 are numerical sensitivity tests, not same-cost performance arms**. The M4 matrix remains the source for matched 32-GPU throughput and E2E time comparisons.

**Future Phase 2 action only (not a current AMD requirement):** if Matrix B is separately approved, first qualify C1 using one of the actual M4-1 engines; add C2/C3 only after MI300X capacity and implementation gates pass, then C4/C5 for stage-mapping effects. Stage and expert configuration support requires separate RL-Kernel/verl PRs and fresh real-GPU verification. See [AMD Runbook](AMD-RUNBOOK.md#numerical-consistency-sweep-matrix-b).

## Two-node and special topology diagnostics

The original [M2-1/M2-2/M2-3 candidate JSONs](topology-matrix/configs/) are unchanged and remain separate, unqualified **diagnostics**. Their smaller Actor layouts do not meet the primary 32-GPU full-model performance study. The former four-host cross-node TP8 stress configuration is preserved as an explicitly non-executable [diagnostic](topology-matrix/diagnostics/cross-node-tp8-4node.json), not as the new M4-1 throughput baseline.

Earlier PP-only [M1/M2/M3 candidates](configs/) are also separate CPU-only stage-mapping diagnostics. None is a successful full-depth strict GRPO run. Do not mix them with M4 performance figures.

## Current implementation blockers

- Strict Actor TP1/PP4/**EP8** and complete full-model expert/optimizer behavior need the actual AMD build and GPU qualification, including MI300X memory and offload feasibility.
- Multi-engine vLLM Rollout weight synchronization, **all engine receipts**, and independent raw-FP32 verification need explicit implementation. Four TP8 engines are not automatically identical just because their configs match.
- RL-Kernel's strict Rollout adapter does not currently support combined **TP8/PP2 or TP8/PP4**. Rank mapping, stage-local loading, RCCL ordering and safe phase handoff require RL-Kernel/verl PRs.
- The old strict trainer still has two-Stage assumptions; generalize stage and engine topology, complete checkpoint readback, fixed/fresh audits and accurate GPU timing before acceptance.
- Every proposed profile retains `CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED`; passing topology validation is **not** authorization to run a fabricated GRPO command or claim GPU PASS.

Preserve the original mathematical reward, bitwise equality and all independent verifier checks. AMD should submit minimal framework patches, rebuild the pinned image and rerun affected actual GPU checks.

## CPU preflight and Docker environment preparation

**Operational sequence:** see [AMD-RUNBOOK.md](AMD-RUNBOOK.md). The preflight commands are CPU-only and do not launch GPU training; the later Docker build is an explicit optional preparation step. AMD should use the runbook's M4-1 baseline example, actual site variables and `gfx942` for MI300X.

Use the linked M4 and M2 files in [topology-matrix/configs](topology-matrix/configs/). With installed Git, Docker and Python on the AMD head node, clone `recipes:main`, copy one JSON to an actual writable shared work directory, fill node IPs, model path, Parquet, network interface/actual GPU architecture and confirmed RDMA status.

```bash
git clone --branch main https://github.com/RL-Align/recipes.git
cd recipes
export WORK=/shared/dsv4-43l
export PROFILE=M4-1
export GPU_ARCH=gfx942                  # MI300X
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json "$WORK/m4-1.json"
# First run the CPU-only candidate check and Docker build dry-run:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh
# Fill the actual hardware, node IPs, network, checkpoint and data paths
# in $WORK/m4-1.json, then validate the completed site configuration:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site

# Optional explicit image build/export after source and site review
# (does not perform GPU or numerical acceptance):
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx942 --dry-run
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx942 --export
```

The preflight writes `m4-1-cpu-contract.json` and `m4-1-docker-plan.json` under `WORK`, matching the [AMD Runbook](AMD-RUNBOOK.md). The actual image builder pulls immutable `vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f`, fetches locked RL-Kernel dsv4-rocm and verl fork-main source revisions, and produces a **new** runtime image ID and optional verified tar archive. Use `--arch gfx942` on matching gfx942 nodes; **do not** assume a 4L dependency image is a validated 43L runtime. Distribute one identical image across all nodes; compare real source SHAs and binary manifests. Original 43L weights and DAPO assets must be obtained separately and SHA-locked; old 4L/7L checkpoints cannot substitute.

Static checker output deliberately shows `actual_gpu_execution_allowed=false`. Once framework integration is implemented and approved, run HIP/RCCL GPU qualifications, true real-model workloads and independent verification; this repo branch does not make a 43L execution claim.

## Proposed acceptance and W&B package

For each M2/M4 configuration record the *actual* CPU/GPU/node mapping, Actor TP/PP/EP/ETP/CP, Rollout TP/PP/EP, model/data digest, base and derived Docker digest, RL-Kernel/verl/recipes/GPU driver/ROCm/PyTorch/vLLM/TE/CK/AITER versions, original FP32 compared tokens, mismatch count, mean/max differences, three real GRPO updates, rewards, KL (N/A if disabled), advantage, policy loss, weight version readback, all stage audit receipts and real wall-clock times.

Build a [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Rollout/Actor/Sync/Offload/E2E throughput and time matrix, plus traceable per-step CSV/JSON, plots, SHA256SUMS and W&B Offline Runs in a credential-free ZIP. Do not compare unlike architecture or truncated model results as equal experimental arms. One row can be PASS only when each target group has genuine independent verifier evidence.

## Historical measured seven-layer context

See [N1–N5 single-node results](../single-node-7l/README.md). All five passed Fixed and 3/3 Copy GRPO; DAPO achieved pre-update numerical parity but 0/3 math GRPO (zero advantages), and formal LCC passed N1–N3 only. N5's original eight-rank EP4 Actor topology is preserved in the experiment records; these historical results do not qualify the new 43-layer layouts.
