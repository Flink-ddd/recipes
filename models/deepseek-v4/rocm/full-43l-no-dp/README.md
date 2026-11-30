# DeepSeek V4 Flash — ROCm multi-node training and rollout

**Design:** full original 43-layer model, two or four AMD nodes, Actor in Megatron-LM with RL-Kernel/verl and Rollout in vLLM. Keep Tensor Parallelism inside each host and extend Pipeline Parallelism across hosts. Training and rollout reuse GPUs in separate phases. Each role has a **single logical model**, rather than duplicated training or serving replicas.

**Status: experimental roadmap; no full-model multi-node bitwise acceptance yet.** These candidate topology files are validated only as geometry. They are not executable proof that TP8/PP2/PP4 already works in the strict RL-Kernel path.

## Primary four-node matrix — 4 × 8 AMD GPUs

| Group | Actor TP / PP | Actor GPU | Rollout TP / PP | Rollout GPU | Numerical focus |
|---|---|---:|---|---:|---|
| [M4-1](topology-matrix/configs/m4-1.json) | 1 / 2 | 2 | 8 / 1 | 8 | One TP8 group distributed as 2+2+2+2 across four nodes: cross-host Tensor collectives |
| [M4-2](topology-matrix/configs/m4-2.json) | 1 / 2 | 2 | 8 / 4 | 32 | TP8 per node, four Pipeline stages across nodes, cross-layout weight transfer |
| [M4-3](topology-matrix/configs/m4-3.json) | 1 / 4 | 4 | 8 / 4 | 32 | Actor PP4, Rollout TP8/PP4, one end-to-end policy across 32 GPUs |

One full model per role. **Peak active GPUs** are 8, 32, and 32 respectively because Actor and Rollout run in sequence, not concurrently. M4-1 is specifically a cross-host communication diagnostic; it should be compared against a separately measured node-local TP8 reference.

### Suggested qualification order

**M4-3 → M4-2 → M4-1.** Start with M4-3 because Actor PP4 partitions layers as 11/11/11/10 and resembles the upstream full-model Pipeline depth. M4-2 keeps Rollout fixed while changing Actor stage ownership. M4-1 isolates Tensor collectives spanning four hosts. These are proposed tests, **not proven successful executions**.

### What M4-3 means

```text
Actor phase (4 GPUs):
  Node 0, GPU 0:  original layers  0–10
  Node 1, GPU 0:  original layers 11–21
  Node 2, GPU 0:  original layers 22–32
  Node 3, GPU 0:  original layers 33–42

Rollout phase (32 GPUs; one model):
  Node 0, GPUs 0–7: TP8, PP stage 0, layers  0–10
  Node 1, GPUs 0–7: TP8, PP stage 1, layers 11–21
  Node 2, GPUs 0–7: TP8, PP stage 2, layers 22–32
  Node 3, GPUs 0–7: TP8, PP stage 3, layers 33–42
```

Stage boundaries must cover all 43 original layers exactly once; stage 0 must include the first three hash-routed layers. Safe phase switching, complete weight/state readback, and all stage assignments must be validated in actual GPU processes.

## Two-node matrix — 2 × 8 AMD GPUs

| Group | Actor TP / PP | Actor GPU | Rollout TP / PP | Rollout GPU | Numerical focus |
|---|---|---:|---|---:|---|
| [M2-1](topology-matrix/configs/m2-1.json) | 1 / 2 | 2 | 8 / 1 | 8 | TP8 ranks 4+4 across two physical nodes |
| [M2-2](topology-matrix/configs/m2-2.json) | 1 / 2 | 2 | 8 / 2 | 16 | Node-local TP8 and cross-node PP2 |
| [M2-3](topology-matrix/configs/m2-3.json) | 1 / 4 | 4 | 8 / 2 | 16 | Four Actor stages compared with two Rollout stages |

All configurations retain the current Actor TP1 restriction. Do not turn the TP size up in the Actor simply to occupy extra cards. The cross-host TP8 cases require independent numerical proof because network topology and collective order can change arithmetic results.

### Original layer partitions

| Role | Tensor parallel | Pipeline parallel | Original layers per stage |
|---|---:|---:|---|
| Actor | 1 | 2 | 22, 21 |
| Actor | 1 | 4 | 11, 11, 11, 10 |
| Rollout | 8 | 1 | 43 |
| Rollout | 8 | 2 | 22, 21 |
| Rollout | 8 | 4 | 11, 11, 11, 10 |

These are candidates, not memory-approved stage partitions. Full-model experts, optimizer states, compressed attention and activations may exceed GPU memory, especially for two-stage Actor placement. An out-of-memory error is a failed run, not permission to reduce the model, skip stages, alter the agreed formal workload or report PASS.

## Relation to the upstream verl ROCm recipe

Reference: [upstream DeepSeek V4 Flash ROCm multi-node launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh). It provides a valuable **functional** baseline: full-model checkpoint loading, native DAPO-Math-17k, genuine GRPO/GSPO steps, QAT/FP8/BF16 modes, Router Replay R3, ROCm FP8 KV/indexer conventions and four-node Ray/RCCL setup.

The upstream Actor uses a different expert/rank layout, and its Rollout runs TP8 within each node. We borrow model/data setup, numerical conventions and operational practices, not the upstream topology wholesale. Its demonstrated training stability and small probability differences **do not prove bitwise equality** of our independent Actor and Rollout calculations.

## Checkpoint, data and environment

Use the untruncated **DeepSeek-V4-Flash** (43 original layers) at source revision `60d8d70770c6776ff598c94bb586a859a38244f1`, with complete safetensors shards, original quantized weights/scales, routing tables, tokenizer and chat template. A four- or seven-layer checkpoint is invalid for this target. Use the original **DAPO-Math-17k** dataset at revision `65877096c24ffa7abc4e4fa5edb95cf3413a5674` and preserve native answer scoring.

### Source pins

| Source | Initial planning revision |
|---|---|
| RL-Kernel | [dsv4-rocm](https://github.com/RL-Align/RL-Kernel/tree/dsv4-rocm) — `363686d13c870bf65e62b6224c92bd40395f8ab0` |
| verl fork | [main](https://github.com/RL-Align/verl/tree/main) — `31290b9af3b1225e928fb9385a1014557fc7484e` |
| Original vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Original Megatron-LM | `97b50bdd936022ef58031c35db6d10581c181be0` |
| Docker Hub dependency | `vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f` |

See [source lock](sources.lock.json) for scope and source provenance. The Docker Hub image originated in older truncated-model development; it is a **dependency base**, not a complete 43-layer runtime or a verified GPU result. Build the derived image from locked sources with [Dockerfile](Dockerfile) and [build_image.py](build_image.py), rebuild architecture-specific libraries when needed, and distribute the **same new image digest** across hosts. Record the Linux/driver, ROCm, torch, vLLM, Transformer Engine, RCCL, compiled shared libraries, and GPU model per run.

### AMD preparation

From the root of an up-to-date recipes checkout, pick a candidate JSON under `topology-matrix/configs/`. Edit a **copy outside the source checkout** with the actual node IPs, SSH target, shared mount points, GPU architecture and verified network interface. Use [check.py](topology-matrix/check.py) for a CPU-only geometry check. After model and data assets are present, run dedicated preflight with SHA256 manifests. The topology checker intentionally never launches training.

To create a derived container, use the [builder](build_image.py) with an authorized work directory and matching `gfx942` or `gfx950` option. The builder exports an image archive and runtime lock for the other nodes. Neither a successful build nor the CPU topology checker certifies the numerical experiment.

## Required framework work before GPU execution

1. **Combined TP8/PP2/PP4 Rollout:** the current strict adapter permits TP8 with one Pipeline stage or TP1 with multiple stages. It must implement correct combined rank mapping, original checkpoint ownership, numerical operations and vLLM multi-node workers.
2. **Variable Actor and Rollout stage counts:** extend verl and RL-Kernel export/readback/acknowledgment beyond hard-coded two-stage checks, including cases where Actor and Rollout split the same 43 layers differently.
3. **Phased GPU hand-off:** safely quiesce/unload/reload, synchronize every original parameter, preserve optimizer/scheduler/RNG state, and prevent both roles from simultaneously occupying a device.
4. **Cross-node arithmetic:** qualify RCCL collectives, deterministic expert aggregation, FP8/FP4 kernels, sparse attention, indexer and all actual communication paths.
5. **Independent acceptance:** require the full set of generated response tokens at each parameter version, complete stage verification and a clear first-divergence trace for any failure.

No new two-node or four-node full-model GPU test has passed as part of the topology PR. Do not interpret approved geometry as a runnable or tested end-to-end implementation.

## Formal training and acceptance

Use original math tasks and native verifiable Reward. Begin with a real small smoke test, then run a common initial workload of `8 prompts × 16 responses`, prompt cap `1024`, response cap `7168`, and **3 effective optimizer updates** for each selected configuration. The smoke test is diagnostic only. A longer official-style workload is a separate follow-up once strict correctness is established.

For `v0`, `v1`, `v2` and `v3`, independently compute Actor and Rollout **finite FP32 logprobs** for every valid generated response token and compare the raw words exactly: **mismatch count 0; mean and maximum difference 0**. Verify post-update fresh and fixed audits, nonzero advantages, finite loss and gradients, real parameter changes, correct weight-version progression, and every stage's actual readback. Never replace strict scoring with tolerance, recycled rollout logprobs or invented Reward.

## Deliverables

Make a [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style comparison table showing compared tokens, mismatches, Reward, Advantage, Policy Loss, Rollout Time, Actor Logprob Time, Actor Train Time, weight synchronization, audit/restore overhead, throughput (total and per active GPU) and end-to-end step time. Keep execution status and exact hardware/source provenance beside each result; do not invent missing observations. A disabled KL loss is `N/A`.

Package the original stepwise metrics, independent verifier files, SHA256 model/data and image/software manifests, charts, Markdown/CSV/JSON reports, credential-free W&B offline runs, `SYNC.md` and `SHA256SUMS` into a ZIP. Never place secrets in the package.

## Historical context

The [seven-layer single-node evidence](../single-node-7l/README.md) remains separately available. It validates fixed and Copy-task consistency for N1–N5; it does not substitute for the original full model's mathematical RL training. The alternative [Pipeline-only draft configurations](configs/) are retained for stage-debugging and are not the primary scale-out path.

**Current status: placement and build preparation are documented; strict multi-node framework integration and AMD GPU acceptance remain outstanding.**
