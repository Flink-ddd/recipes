# AMD ROCm — DeepSeek V4 Flash 4-node handoff

This is the operational runbook for the [DeepSeek V4 ROCm Recipe](../README.md). It is organized like the [upstream verl ROCm GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh): prerequisites, exact model/data, parameter reference, bring-up, validation, metrics and known limitations. M4-1 matches the upstream physical Actor/Rollout layout as a **functional reference**; RL-Kernel adds independent strict numerical acceptance. M4-2 and M4-3 extend the Rollout Pipeline topology.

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
| [Performance receipt contract](PERFORMANCE.md) | True per-step measurements, official matrix generation and no invented metrics |
| [Upstream verl script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) | Functional baseline for actual full-model RL training |

The project uses `RL-Align/RL-Kernel` (`dsv4-rocm`), `RL-Align/verl` and `RL-Align/recipes`. Pin every source commit and the derived image ID for each recorded run. The source lock is an **initial planning snapshot**: an AMD fix in a separate PR requires an explicit lock update and a fresh validation record.

## 2. Relation to the upstream verl topology

The [upstream four-node ROCm script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) runs a 32-GPU **Actor TP1/PP4/EP8** and four separate node-local **TP8 Rollout engines** on MI355X. We use the same 32-GPU Actor allocation in **every** primary M4 profile, but AMD must separately qualify the original model and its memory consumption on **MI300X**.

| Group | Actor TP/PP/EP (GPU) | Rollout TP/PP/EP | Number of engines | Rollout GPUs | Controlled performance dimension |
| --- | --- | --- | ---: | ---: | --- |
| M4-1 | 1/4/8 (32) | 8/1/1 | 4 | 32 | verl-style local TP8 throughput baseline |
| M4-2 | 1/4/8 (32) | 8/2/1 | 2 | 32 | Two pipelines, cross-node stage communication |
| M4-3 | 1/4/8 (32) | 8/4/1 | 1 | 32 | One complete four-node Pipeline |

These are distinct **logical engine counts**, not aliases for one another. For M4-2 each engine spans two nodes; M4-3 is one model spanning four nodes. Actor and Rollout use the physical pool sequentially, not concurrently.

**Rank-accounting note:** Standard Megatron TP1/PP4/EP8 on 32 ranks includes replicated non-expert weights; it is not mathematically the earlier four-rank/no-replica Actor plan. The internal candidate config records the derived rank factor honestly. This revised design prioritizes an actionable full-model Actor baseline and genuine performance data, not a misleading topology label.

Upstream verl defaults to QAT, real mathematics rewards, FP8 KV/indexer conventions, R3 Router Replay, activation recomputation and parameter/optimizer offload. These are **functional implementation references**. Reusing the topology does not make the independent RL-Kernel strict Actor/Rollout calculation bitwise identical; that remains a separate GPU acceptance gate.

**MI300X capacity:** First measure real per-rank expert weights, optimizer state, offload, activations and peak HBM on the complete 43-layer checkpoint. The upstream MI355X result is not an MI300X capacity certificate. Preserve the failed load as a reproducible issue, never silently remove layers.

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
export PROFILE=M4-1
export GPU_ARCH=gfx942                # MI300X
mkdir -p "$WORK"

# Keep site-specific secrets and paths OUTSIDE the repository.
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json "$WORK/m4-1.json"

# First inspect the candidate geometry without requiring filled site fields.
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh

# Edit $WORK/m4-1.json: node_ips, interface, RDMA decision,
# hardware.architecture=gfx942, hardware.model=MI300X,
# checkpoint_dir and native train/validation parquet paths.
# Then check the declared site configuration:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site
```

The preflight writes `$WORK/m4-1-cpu-contract.json` and `$WORK/m4-1-docker-plan.json`. These receipts say `actual_gpu_execution_allowed=false` and `gpu_bitwise_validation=NOT_RUN`. They **do not** contact all worker hosts or verify real GPU memory, RCCL, native reward or numerical correctness.

The preflight only prints a Docker command. After independently checking the site and source lock, the image can be built explicitly:

```bash
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx942 --dry-run

# Optional preparation step, NOT a full-model GPU test:
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx942 --export
```

Save the *derived* image ID and source lock. Transfer the same image across four nodes, verify its hash after loading and confirm the real GPU architecture and matching binaries. The original Docker Hub dependency is not full-43L-qualified.

## Current AMD delivery boundary

**P0 / current delivery: Matrix A M4-1 only.** Complete the original 43-layer model on 4×8 MI300X, Actor TP1/PP4/EP8 and four node-local TP8 Rollout engines, three effective native-DAPO GRPO updates, independent raw-FP32 Zero Mismatch at v0–v3, per-engine readback/fresh-fixed audit and real performance metrics. **P1 / follow-up within Matrix A:** M4-2 and M4-3 PP2/PP4 engine layouts, after M4-1 is qualified; they do not block the initial M4-1 acceptance.

**Matrix B (C1–C5) is optional Phase 2, excluded from the current AMD milestone.** AMD is **not required** to implement the EP4/TP4 variants, execute C cases or deliver Matrix B numerical/performance reports now. `NOT_RUN` for C1–C5 is the correct expected status for this delivery and must not fail its acceptance. If Matrix B is commissioned later, it receives separate implementation, hardware-capacity and validation gates. This boundary does not waive any strict checks required for an M4 result labelled `PASS`.

## 5. Full-model experiment matrix and performance order

**Recommended order: M4-1 → M4-2 → M4-3.** The Actor is deliberately unchanged at 32 GPUs. Each Rollout phase occupies 32 GPUs, changing only engine count and Pipeline depth.

| Phase | Candidate | Actor | Rollout | Why it matters |
| --- | --- | --- | --- | --- |
| A | **M4-1** | TP1/PP4/EP8, 32 GPU | Four local TP8 engines | Functional reference, parallel sampling and full-model memory |
| B | **M4-2** | TP1/PP4/EP8, 32 GPU | Two TP8/PP2 pipelines | Pipeline transfer/latency versus two-engine throughput |
| C | **M4-3** | TP1/PP4/EP8, 32 GPU | One TP8/PP4 pipeline | Long Pipeline stage communication and full-depth strict sync |

Do not predict which is fastest: the same total GPU count can yield different TTFT, batch utilization, Pipeline bubbles, synchronization overhead, tokens/second and HBM consumption. The performance result must be measured on identical hardware, checkpoint/precision, math dataset, batch, temperature/seed and token-length caps.

**Special diagnostics:** the unchanged M2-1/M2-2/M2-3 files remain two-node topology prototypes. The original four-host TP8 group split 2+2+2+2 is archived separately at [cross-node-tp8-4node.json](topology-matrix/diagnostics/cross-node-tp8-4node.json) for a deliberate RCCL numerical stress experiment. It is not a primary throughput baseline and has no GPU acceptance receipt.

### Full-model performance protocol

After the independent three-update strict acceptance, complete a separately logged **five-step warmup + twenty measured GRPO steps** with the same normal mathematics task. Record real total/per-engine output tokens/s, prompt-to-first-token latency if measurable, rollout generation, Actor scoring/backward, full step time, weight synchronization and restore, real RCCL transfer time, GPU utilization, peak GPU HBM, host offload, reward and optimizer health.

Use the same original model/data/precision and workload across all three profiles. Report separately when the upstream verl implementation uses QAT/FP8 or a different model/engine layout; such results can be functional references, but must not be advertised as identical strict-bitwise samples or same-load speedup without matched conditions.

### Numerical consistency sweep (Matrix B — optional Phase 2; not in current AMD delivery)

**Reference only — do not include these cases in the current AMD acceptance plan.** The three M4 performance profiles above keep their verl-aligned 32-GPU Actor TP1/PP4/EP8 baseline. The following optional Matrix B defines a future TP/EP numerical study without introducing unmatched throughput comparisons:

| Case | Actor TP/PP/EP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs (one engine) | Primary validation |
| --- | --- | ---: | --- | ---: | --- |
| **C1** | 1/4/8 | 32 | 8/1/1 | 8 | Single M4-1 TP8 engine, frozen-token reference |
| **C2** | 1/4/4 | 32 | 8/1/1 | 8 | Expert-group EP4 versus EP8 |
| **C3** | 1/4/8 | 32 | 4/1/1 | 4 | Tensor TP4 versus TP8 |
| **C4** | 1/4/8 | 32 | 4/2/1 | 8 | TP4 plus cross-node PP2 |
| **C5** | 1/4/8 | 32 | 8/2/1 | 16 | TP8 plus cross-node PP2 |

These are **not executable M4 JSON profiles**. They need separate CPU contracts, source changes and *real GPU* qualification before running. Actor TP is fixed at 1. In C2, EP4 on 32 Actor ranks means **two EP4 expert groups in each of four PP stages**, so expert replication and memory change; it is not simply a lower setting on the same EP8 ownership. TP4 with PP1/PP2 may exceed MI300X GPU capacity. Stop at any unqualified capacity, model load or numerical kernel limitation and record `BLOCKED`.

For each genuinely executable C case, retain **two distinct independent bitwise comparisons**: (1) Actor versus the associated Rollout over identical actual response-token IDs at the same policy version; (2) the C configuration versus **C1**, using a fixed original checkpoint and identical response-token IDs. Both require exact finite FP32 word comparisons and separate mismatch counts. Record numerical differences even if the within-case comparison passes; do not label cross-configuration parity PASS without independent proof.

After capacity qualification, apply the same original DAPO mathematics, three effective GRPO updates, v0–v3 policy versions, weight readback and fresh/fixed audits to accepted variants. Save per-case source/image/model hashes, hardware, comparable sample IDs, peak HBM, first-divergence traces and `PASS` / `FAIL` / `BLOCKED` / `NOT_RUN` receipts.

**Benchmark separation:** the Rollout GPU count varies from 4 to 16 in C cases, so comparing raw C1–C5 throughput as an equal-resource benchmark would be misleading. **Matrix A (M4-1～M4-3)** remains the matched-32-GPU performance comparison with five warmup and twenty measured steps. Matrix B is the numeric-consistency sensitivity sweep.

## 6. Implementation gates and code ownership

| Gate | Engineering requirement | Repository |
| --- | --- | --- |
| Full 32-GPU EP8 Actor | Original model load, expert partitioning, optimizer/recompute/offload, complete weight/rank receipts | RL-Kernel / RL-Align/verl |
| Four node-local TP8 Rollouts | Full policy sync to **all four engines**, independent per-engine FP32 scoring and status checks | RL-Kernel / RL-Align/verl |
| Two TP8/PP2 engines | Correct two-node stage-local model ownership, distributed engine scheduling and all-rank readback | RL-Kernel / vLLM + verl |
| One TP8/PP4 engine | Four-stage native vLLM worker topology, stable RCCL and exact Stage 0–3 weight readback | RL-Kernel / vLLM + verl |
| MI300X hardware | Full model HBM/host RAM headroom, topology, throughput and actual inter-node network profiling | AMD |
| Comparative benchmarks | Same-workload baseline and quantitative Actor/rollout/E2E performance with provenance | AMD + RL-Kernel |

**Current code is not a runnable four-node strict GRPO launcher.** The strict RL-Kernel Rollout implementation still lacks combined TP8/PP2/PP4; exact multi-engine weight version readback and full depth Actor EP8 also require qualification. Record first failing implementation gate, submit a focused PR to the owning framework, update source/image locks and retest. Do not make a CPU green check look like real training PASS.

## 7. Acceptance sequence

1. **MI300X capacity and network:** four real eight-GPU nodes, original 43-layer checkpoint, stable node-local TP8 and cross-node RCCL, all 32 Actor EP8 ranks, peak GPU/host memory and verified model/data/image SHA256.
2. **Real functional smoke:** DAPO-Math-17k prompts/ground truth and native rewards; demonstrate that Actor training, each Rollout engine, policy export/load and original layer/expert ownership work on real GPUs. An initial smoke is not formal acceptance.
3. **Strict acceptance (per M4 group):** 8 prompts × 16 responses, prompt cap 1024 / response cap 7168, **three genuinely effective optimizer updates**. Require nonzero advantages, finite gradient/loss, changed policy/optimizer digest and correct v0–v3 version progression.
4. **Full numerical audit:** independently recompute all valid response-token FP32 logprobs for Actor and **every Rollout engine**, raw-bit mismatch count **zero**, exact stage/rank readback and post-update fresh/fixed audits. One engine passing does not qualify the other engines.
5. **Steady-state performance:** five warmup steps followed by twenty measured steps on a separately labelled job, same dataset/model/precision/seed/batch across all M4 arms. Capture total/per-engine logical tokens/s, Rollout seconds, Actor logprob/update seconds, E2E seconds, synchronization and communication cost, GPU utilization, peak HBM, reward and loss.
6. **Native baseline:** run the actual verl four-node script under a feasible matching configuration, ideally the same MI300X model/data/checkpoint/precision. If it requires different kernels, engine count or hardware, record the differences and do not derive a direct speedup from an unmatched comparison.
7. **Final evidence:** publish an independently verified pass/fail matrix and upload a credential-free W&B Offline ZIP with per-step results, charts, full version hashes and raw receipts.

A failure in model capacity, native reward, numerical readback, any valid optimizer update or performance collection remains a visible **FAIL/BLOCKED/NOT RUN**, not a substituted smaller-model success. LCC and seven-layer Copy are separate historical validations.

## 8. AMD delivery package

For each **Matrix A candidate actually attempted** in the agreed delivery scope, provide the following. Matrix B C1–C5 artifacts are **not required** for the current milestone:

- `status.json`: `NOT_RUN` / `BLOCKED` / `FAIL` / `PASS`, execution stage, failure reason and source/image lock.
- `site.json` with private host details redacted where required; physical GPU mapping, actual interface, architecture, RDMA result and cluster diagnostics.
- `metrics.csv` / `metrics.json` / `matrix.md`: compared response tokens, mismatches, mean/max FP32 difference, policy version, reward, advantages, loss and times by stage.
- Independent verifier receipts and fresh/fixed audit outputs for each actual update. Keep first-divergence traces and failed attempts.
- Peak GPU memory, network and RCCL traces, exact image/model/dataset SHA256 and all relevant source revisions.
- A **credential-free** W&B Offline ZIP, plots, `SYNC.md` and `SHA256SUMS`. Do not include API keys or complete model weights.
- Run [aggregate_performance.py](aggregate_performance.py) with the real M4 receipts to publish `matrix.csv`, `matrix.json` and `matrix.md`; follow the [performance receipt schema](PERFORMANCE.md). The helper is CPU-only and cannot certify the raw GPU verifier itself.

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
