# AMD ROCm — DeepSeek V4 Flash 4-node handoff

This is the operational runbook for the [DeepSeek V4 ROCm Recipe](../README.md). It is organized like the [upstream verl ROCm GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh): prerequisites, exact model/data, parameter reference, bring-up, validation, metrics and known limitations. M4-1 matches the upstream physical Actor/Rollout layout as a **functional reference**; RL-Kernel adds independent strict numerical acceptance. M4-2/M4-3 vary TP/EP; M4-4/M4-5 extend TP/EP to cross-node communicator placement.

**Status — planning / CPU contract only.** None of the complete 43-layer multi-node profiles is GPU-qualified. The existing strict RL-Kernel/verl paths still require implementation before a real GRPO job. Do not report a CPU preflight as a training pass.

For a resource-constrained **two-node, 16-GPU full-model** run, use [TWO-NODE.md](TWO-NODE.md) for M2F-specific site setup, rank maps, acceptance and reporting. The four-node instructions below remain unchanged.

## 1. Scope and sources of truth

| Source | Purpose |
| --- | --- |
| [Overview](../README.md) | N1–N5 history and M2/M4 experiment matrix |
| [Full-depth plan](README.md) | Strict consistency constraints, model splits, blockers |
| [Candidate configurations](topology-matrix/configs/) | M2-1/2/3 and M4-1 through M4-5 exact placements |
| [Source lock](sources.lock.json) | RL-Kernel / verl / image / model / dataset initial revisions |
| [Topology checker](topology-matrix/check.py) | CPU geometry checks, not GPU scheduling |
| [Image builder](build_image.py) | Derived runtime from pinned dependencies; not an execution proof |
| [CPU preflight](amd_preflight.sh) | A single, non-executing AMD host command |
| [Performance receipt contract](PERFORMANCE.md) | True per-step measurements, official matrix generation and no invented metrics |
| [Upstream verl script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) | Functional baseline for actual full-model RL training |

The project uses `RL-Align/RL-Kernel` (`dsv4-rocm`), `RL-Align/verl` and `RL-Align/recipes`. Pin every source commit and the derived image ID for each recorded run. The source lock is an **initial planning snapshot**: an AMD fix in a separate PR requires an explicit lock update and a fresh validation record.

## 2. Relation to the upstream verl topology

The [upstream four-node ROCm script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) uses Actor TP1/PP4/EP8 and four node-local TP8 Rollout engines on MI355X. M4-1 matches that physical layout; the QAT/FP8/BF16 paths, R3 Router Replay and offload are functional references, not proof of strict bitwise parity on MI308X. The goal of RL-Kernel is flexible parallelism with independent exact numerical agreement, followed by measured performance.

## 3. Site prerequisites

AMD should confirm the following before a run:

- Four homogeneous, allocated **8× MI308X** (or separately identified homogeneous MI300X/MI355X hardware) nodes, actual ROCm architecture `gfx942`, driver/ROCm/torch/RCCL versions and GPU ordinal mapping.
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
export GPU_ARCH=gfx942                # MI308X / MI300X
mkdir -p "$WORK"

# Keep site-specific secrets and paths OUTSIDE the repository.
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json "$WORK/m4-1.json"

# First inspect the candidate geometry without requiring filled site fields.
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh

# Edit $WORK/m4-1.json: node_ips, interface, RDMA decision,
# hardware.architecture=gfx942, hardware.model=MI308X,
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

## 5. Matrix A — delivery scope and execution order

| Group | Priority | Actor TP/PP/EP | Rollout TP/PP/EP | Engines | GPUs per phase | Validation focus |
|---|---|---|---|---:|---:|---|
| [M4-1](topology-matrix/configs/m4-1.json) | Required | 1/4/8 | 8/1/1 | 4 | 32 | verl-aligned full-model multi-node reference |
| [M4-2](topology-matrix/configs/m4-2.json) | Required | 1/4/8 | 4/1/1 | 8 | 32 | Rollout TP4 vs TP8; two independent TP4 engines per node |
| [M4-3](topology-matrix/configs/m4-3.json) | Required | 1/4/4 | 8/1/1 | 4 | 32 | Actor EP4 vs EP8; two expert replicas per stage |
| [M4-4](topology-matrix/configs/m4-4.json) | Optional | 1/4/8 | 8/1/1 | 4 | 32 | Cross-node Rollout TP8 (4+4) |
| [M4-5](topology-matrix/configs/m4-5.json) | Optional | 1/4/8 | 8/1/1 | 4 | 32 | Cross-node Actor EP8 (4+4) |

**Required delivery: M4-1, M4-2 and M4-3 must all PASS.** M4-1 is the first bring-up milestone, not the complete delivery. M4-4 and M4-5 are optional cross-node TP/EP extensions; they may remain `NOT_RUN` without blocking delivery. A required case that is capacity- or implementation-blocked remains incomplete, not waived. All five are candidate configurations, not validated launchers.

Actor TP1/PP4, ETP1, CP1 and the original 11/11/11/10 layer split remain fixed. All 32 GPUs are used in each phase, sequentially. M4-2 changes Rollout TP to 4 (two independent full-model engines per node, local GPUs 0–3 and 4–7); M4-3 changes Actor EP to 4 (two expert groups per stage, expert DP2, dense DP8). Rollout EP1 throughout. M4-4/M4-5 retain M4-1 TP/EP/PP sizes and four engines, changing only the intended physical placement of Rollout TP or Actor EP respectively. In M4-1–M4-3, TP and EP groups are node-local; Actor PP4 already spans nodes. All five use Rollout PP1. Equal GPU allocation does not guarantee equal memory, concurrency or throughput.

**Physical rank contract:** Each ordered `[node, local_gpu]` pair in `actor.stage_rank_map` is a dense-DP rank within the named PP stage (outer index 0–3); EP8 uses all eight ranks, EP4 uses two ordered groups of four (expert DP2). Each ordered pair in `rollout.engine_rank_map` is a TP rank within its engine (outer index). M4-4 maps engines 0/1 to nodes 0+1 and 2/3 to nodes 2+3; each uses four local GPUs per node (0–3 for the first engine of a pair, 4–7 for the second). M4-5 uses the same 4+4 pattern for Actor stages 0/1 and 2/3, while Rollout remains node-local. Logical Megatron ranks can be assigned stage-major (global rank = stage × 8 + dense-DP rank) only after verifying the actual process-group rank order. EP4 group ordering must also be confirmed. M4-5 can change PP and dense-DP communication routes alongside EP; do not attribute all performance effects to EP alone. The runtime must honor the explicit maps, capture actual ordered worker/rank/GPU and TP/EP/PP/DP communicator membership, and verify inter-node RCCL traffic. CPU geometry checks are not runtime placement evidence. Record the actual maps in the report; a node-local fallback cannot pass M4-4/M4-5. These cases test two-node groups across a four-node job, not a single TP/EP communicator spanning all four nodes.

**Capacity gates:** TP4 must fit the entire 43-layer checkpoint, KV cache and workspace per four-GPU engine; EP4 duplicates expert weights/optimizer ownership relative to EP8 and must fit HBM/host memory with actual offload. Record `BLOCKED` with evidence if either fails; do not silently change precision, reduce layers, or substitute PP. MI308X is the planned target; MI300X/MI355X runs are separately identified and not interchangeable.

**Two independent bitwise gates:** (1) each case's Actor vs every Rollout engine, over identical valid response-token IDs and policy version, with zero raw finite FP32 logprob bit mismatches; (2) each case vs M4-1 on the same frozen original checkpoint, tokenizer, prompt and response-token IDs, precision and routing contract. Compare Actor-to-Actor and Rollout-to-reference independently; record separate positive compared-token counts and zero mismatches for both. M4-1 establishes the fixed-token reference; compare its engines against that reference too. Independent training trajectories need not be bitwise identical; do not compare different sampled sequences or changed policy weights across cases. Each accepted case also requires three effective native DAPO GRPO updates, all engine/stage readbacks and fresh/fixed audits, then five warmup + twenty measured steps. Use a matched same-hardware native verl baseline for performance; M4-1 matches its physical topology, not necessarily its arithmetic. A separately labelled 100-step long-run is recommended after qualification, with per-step independent bitwise checks; it is not a full dataset epoch by default.

Schema v4 replaces earlier PP-extension candidates. Previous Rollout PP2/PP4 experiments are outside Matrix A; do not relabel old receipts.

Run M4-1 → M4-2 → M4-3 before optional M4-4/M4-5. Use the same dataset/model/precision/seed/batch and measure logical output tokens once, not per rank. Keep the M2 candidates and archived cross-node TP8 diagnostic separate from the primary matrix. Report any changes in engine concurrency and memory. See [PERFORMANCE.md](PERFORMANCE.md).

## 6. Implementation gates and code ownership

| Gate | Engineering requirement | Repository |
| --- | --- | --- |
| Full 32-GPU EP8/EP4 Actor | Original model load, expert partitioning, optimizer/recompute/offload, complete weight/rank receipts | RL-Kernel / RL-Align/verl |
| Four node-local TP8 or eight TP4 Rollouts | Full policy sync to **all engines**, independent per-engine FP32 scoring and status checks | RL-Kernel / RL-Align/verl |
| Cross-node Rollout TP8 (M4-4) | Four engines, each split 4+4 across adjacent nodes; verify actual TP rank ordering, collectives and per-engine readback | RL-Kernel / vLLM + verl |
| Cross-node Actor EP8 (M4-5) | Each PP stage split 4+4 across adjacent nodes; verify actual EP, PP and DP group membership and expert dispatch/combine | RL-Kernel / Megatron + verl |
| MI308X hardware | Full model HBM/host RAM headroom, topology, throughput and actual inter-node network profiling | AMD |
| Comparative benchmarks | Same-workload baseline and quantitative Actor/rollout/E2E performance with provenance | AMD + RL-Kernel |

**Current code is not a runnable four-node strict GRPO launcher.** Cross-node TP/EP placement, exact multi-engine weight version readback and full depth Actor EP8/EP4 require implementation and qualification. Rollout PP2/PP4 is not part of this matrix. Record first failing implementation gate, submit a focused PR to the owning framework, update source/image locks and retest. Do not make a CPU green check look like real training PASS.

## 7. Acceptance sequence

1. **MI308X capacity and network:** four real eight-GPU nodes, original 43-layer checkpoint, stable node-local TP4/TP8 and cross-node RCCL, all 32 Actor ranks, peak GPU/host memory and verified model/data/image SHA256.
2. **Real functional smoke:** DAPO-Math-17k prompts/ground truth and native rewards; demonstrate that Actor training, each Rollout engine, policy export/load and original layer/expert ownership work on real GPUs. An initial smoke is not formal acceptance.
3. **Strict acceptance (per M4 group):** 8 prompts × 16 responses, prompt cap 1024 / response cap 7168, **three genuinely effective optimizer updates**. Require nonzero advantages, finite gradient/loss, changed policy/optimizer digest and correct v0–v3 version progression.
4. **Full numerical audit:** independently recompute all valid response-token FP32 logprobs for Actor and **every Rollout engine**, raw-bit mismatch count **zero**, exact stage/rank readback and post-update fresh/fixed audits. One engine passing does not qualify the other engines. Also require the fixed-token cross-configuration gate against M4-1 for both Actor and Rollout.
5. **Steady-state performance:** five warmup steps followed by twenty measured steps on a separately labelled job, same dataset/model/precision/seed/batch across all M4 arms. Capture total/per-engine logical tokens/s, Rollout seconds, Actor logprob/update seconds, E2E seconds, synchronization and communication cost, GPU utilization, peak HBM, reward and loss.
6. **Native baseline:** run the actual verl four-node script under a feasible matching configuration, ideally the same MI308X model/data/checkpoint/precision. If it requires different kernels, engine count or hardware, record the differences and do not derive a direct speedup from an unmatched comparison.
7. **Final evidence:** publish an independently verified pass/fail matrix and upload a credential-free W&B Offline ZIP with per-step results, charts, full version hashes and raw receipts.

A failure in model capacity, native reward, numerical readback, any valid optimizer update or performance collection remains a visible **FAIL/BLOCKED/NOT RUN**, not a substituted smaller-model success. LCC and seven-layer Copy are separate historical validations.

## 8. AMD delivery package

For every attempted Matrix A case, provide the following. Required M4-1–M4-3 must all PASS; optional M4-4/M4-5 may remain NOT_RUN:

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
| Cross-node TP/EP placement rejected | Verify scheduler, actual rank map and communicator setup | Exact rejection and implementation PR |
| PP stage readback mismatch | Original tensor ownership, layer split, all-rank acknowledgements | First missing or non-identical tensor |
| RCCL hang or variation | Rank map, interface, transport, reduction order | Actual nodes, ranks, trace and first differing value |
| DAPO reward/advantage invalid | Tokenizer/ground truth/native scoring/data revision | Unchanged raw inputs and invalid reward counts |
| W&B/report missing | Offline run IDs, manifest and credential-safe packaging | Report/ZIP validation failure |

**Bottom line:** This is a maintainable AMD **development and acceptance recipe**, not a one-command four-node trainer. verl is a functional reference; our independent bitwise target and multi-stage architecture must be implemented and proven on real GPUs.
