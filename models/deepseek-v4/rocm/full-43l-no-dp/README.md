# DeepSeek-V4-Flash 43L — 4 nodes, no data parallelism

**Status: TOPOLOGY CANDIDATES / CPU PREFLIGHT ONLY — NOT AMD GPU ACCEPTED.**

This is a new, separate experiment family. Do **not** overwrite or repurpose the existing
four-layer recipes or the historical seven-layer N1–N5 evidence.

## What is requested

* 4 physical AMD nodes, 8 GPUs each, initially targeting homogeneous MI355X/gfx950;
  check the actual allocation, ROCm and host-driver/kernel/ABI before starting.
* The **complete 43-original-layer DeepSeek-V4-Flash checkpoint** (not the 4L Docker
  base's checkpoint or the 7L truncated checkpoint).
* Native **DAPO-Math-17k** with the original rule-based answer scoring and true model
  generations, not LCC or artificial rewards.
* Three distinct cross-node PP configurations **without model/data replicas**:
  Actor TP1/EP1/ETP1/CP1/DP1 and Rollout TP1/EP1/DP1, one instance.
* Three **real effective GRPO updates** per configuration, plus v0 and post-v1/v2/v3
  fixed/fresh raw-FP32 response-token bitwise checks. No tolerance / allclose,
  fake reward, dropped samples or simulated steps. Failure is FAIL, not PASS.

### Three proposed layouts

Actor nodes 0–1 are physically disjoint from rollout nodes 2–3. A role's GPU count
is PP stages (TP1, DP1); no DP, no EP or TP sharding. Unused GPUs in M1/M2
must not be reported as actively computing.

| ID | Actor PP | Rollout PP | GPU/node for each role | Actor GPU | Rollout GPU | Active / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 4 | 4 | 2 each | 4 | 4 | 8 |
| M2 | 8 | 8 | 4 each | 8 | 8 | 16 |
| M3 | 16 | 16 | 8 each | 16 | 16 | 32 |

Original consecutive layers are partitioned exactly once and first PP stage
owns all three hash-routed layers:

* M1 = 11,11,11,10
* M2 = 6,6,6,5,5,5,5,5
* M3 = 3,3,3,3,3,3,3,3,3,3,3,2,2,2,2,2

These are **candidate layouts, not proven end-to-end layouts**. M3 has the
highest pipeline depth and potentially substantial pipeline bubble overhead.

Why not Actor EP4/EP8? With the current DSV4 Actor TP1 and no data replication,
expert groups cannot be populated as in the prior seven-layer N5. N5's
EP4 setup had **dense DP4**, which explicitly violates this new DP1 requirement.
Adding TP>1 for the Actor is not currently qualified. Therefore only PP varies
in these three candidates; claiming independently proven TP/EP flexibility
would be incorrect.

## Reproducible source baseline

See [sources.lock.json](sources.lock.json). At planning time:

* RL-Kernel: RL-Align/RL-Kernel, dsv4-rocm, 363686d13c870bf65e62b6224c92bd40395f8ab0
* verl: RL-Align/verl, main, 31290b9af3b1225e928fb9385a1014557fc7484e
* Prior dependency base from Docker Hub:
  vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f
* Baseline pinned vLLM c07d58dc82d75f7d1a947b3264b460384ec3e18d,
  Megatron-LM 97b50bdd936022ef58031c35db6d10581c181be0.
* Original full model revision 60d8d70770c6776ff598c94bb586a859a38244f1.
* Original DAPO revision 65877096c24ffa7abc4e4fa5edb95cf3413a5674.

The Docker base is a **4-layer experiment dependency image**, not a
prebuilt/validated 43L model image. A new derived image must be built from
exactly pinned source trees, with architecture-specific compiled .so/kernels
verified on all four hosts. Record its new digest, not a copied old local
Image ID. A checksum-locked, complete full-model manifest must be supplied by
AMD before model initialization.

The old mainline models/deepseek-v4/rocm/run.py and
configs/four-node-32gpu.json **are not a solution**: those allocate a 4L
Actor PP2 x DP8 and eight PP2 rollout replicas.

## Critical integration blockers before any real run

Current strict RLK/verl code cannot be called 43L multi-node "ready" by
changing a JSON file. In particular:

1. verl/experimental/rl_kernel/trainer.py still requires
   verified_sync_pp_ranks == [0,1] in _compute_old_log_prob and hardcodes
   rollout_gpus=2 / total_job_gpus=4 in metrics. Generalize to all actual
   actor/rollout stages and measured devices.
2. Generalize and test all stage readback/ack/weight sync paths and
   the independent full-43L verification; fixed 2x2 sample assumptions and
   role-specific PP stage ownership must not silently drop tensors.
3. Check actual 4-node native vLLM MP rollout PP4/8/16 topology, per-node
   CUDA_VISIBLE_DEVICES, Ray placement, model shard ownership, RCCL and
   FP8/FP4 numerical kernels. CPU topology validation is not GPU evidence.
4. Validate full-43L checkpoints (multiple safetensors shards), tokenization,
   actual DAPO reward routing, optimizer continuity and backward. A seven-layer
   fixed/copy test cannot establish full-depth DAPO correctness.
5. Ensure the two-node-per-role placement is genuinely disjoint, each role
   has one pipeline model and no second replica. No DP2/4/8 fallback.
6. Verify each model-state sync before the next rollout and score generated
   response tokens independently in Actor FP32; post-update fixed and fresh
   suites are mandatory for v1/v2/v3.
7. The same numerical contracts must be tested individually on M1/M2/M3;
   differences in stage split may change gradient communication/order.
   Zero mismatch is a measured acceptance property, never an assumed one.

The independent **upstream native verl ROCm 43L launcher** is a useful
functional/maths baseline:
  verl-project/verl/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh

It previously used Actor PP4/EP8 and was **not bitwise zero-mismatch**;
do not represent this baseline as the strict RLK execution.

## AMD handoff — first steps

1. Clone this PR branch of RL-Align/recipes and verify the lock commit.
2. Copy ONE candidate JSON from configs/ to a new host-specific file
   outside the repository, e.g. /shared/dsv4-43l/site-m1.json.
3. Replace every REPLACE_* value (4 real Ray-reachable IPs, SSH aliases,
   network interface), set actual gfx942/gfx950 and confirmed RDMA true/false,
   and point to the verified full-model and DAPO train/val assets.
4. Run the CPU-only planner with no GPU allocation:

       python3 models/deepseek-v4/rocm/full-43l-no-dp/preflight.py \
         --config /shared/dsv4-43l/site-m1.json \
         --output /shared/dsv4-43l/plan-m1.json

   With mounted assets, also pass --check-assets. This checks checkpoint
   num_hidden_layers == 43 and the presence of real parquet files. The
   output intentionally records gpu_acceptance=NOT_RUN and execution_allowed=false.
5. Address the framework blockers in separate reviewed RL-Kernel/verl PRs;
   retain the old 7L and 4L experiments unchanged. Rebuild and pin an
   architecture-compatible derived image and run HIP/RCCL, GPU memory and
   placement preflight on every allocated worker.
6. Prove a 2-prompt x 2-response **real** DAPO short smoke and both v0/fresh/
   fixed parity first (cannot claim 3 effective steps if advantages are zero).
   Then run the normal 8 x 16, 1024-prompt/7168-response workload for three
   independent updates **on each group**. Never silently reduce formal load.
7. Fail closed on any nonfinite logprob, missing response token, optimizer
   continuity gap, missing stage export, unequal FP32 words, wrong topology or
   missing original DAPO reward. Save first-divergence evidence and make a
   separate fix PR; do not merge fixes automatically.
8. Package per-step evidence, 43L version manifest, model/data SHA256,
   GPU/ROCm/driver/CK/AITER provenance, runtime image digest, Copy/DAPO
   histories, reward/advantage/loss and measured rollout/actor/E2E timings.
   KL loss is N/A unless explicitly enabled by a separately qualified path.
   Keep offline W&B runs and a ZIP with SHA256SUMS and a SYNC.md for
   RL-Kernel / dsv4-rocm-single-node or a new multi-node project selected
   by maintainers. **Never put API keys in the bundle.**

### Measurement acceptance matrix

For each M1/M2/M3, record:
Actor TP/PP/EP/ETP/CP/Dense DP, Rollout TP/PP/EP/DP, active GPU count and
physical node placement, source SHA, base/runtime image digest, model/dataset
revision and hash, valid GRPO steps, sample count/length, FP32 compared words,
mismatch count, mean/max absolute difference, reward distribution, nonzero
advantages, finite loss/gradients, parameter digests, verified weight versions,
rollout generation seconds and tokens/s (including per-active-GPU), Actor
logprob and train seconds, sync/restore/audit seconds, end-to-end seconds,
and final independent verifier status.

Publish the PR #377-style performance matrix without inventing missing numbers.
For different PP layouts, do not assert cross-group identical training
trajectories without checking the actual sampled tokens, RNG and optimizer
digests. Record FAILED/BLOCKED/NOT_RUN explicitly rather than marking PASS.

**No GPU experiments were executed as part of this PR.**


## Docker Hub -> new full-depth source image (no old Docker environment needed)

On the head node, with Git, Docker and Python installed, and enough scratch
space to save the derived image:

~~~bash
git clone --branch feat/dsv4-43l-4node-no-dp-20261129 \
  https://github.com/RL-Align/recipes.git
cd recipes
export WORK=/shared/dsv4-43l

# Inspect exact pins; replace host paths in site configs separately.
cat models/deepseek-v4/rocm/full-43l-no-dp/sources.lock.json

# Show the exact Docker command without touching GPUs or building.
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx950 --dry-run

# Full dependency/source build and image export; this compiles the pinned
# gfx950 libraries and may require adequate CPU RAM and disk space.
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py \
  --work "$WORK" --arch gfx950 --export
~~~

The builder pulls the immutable Docker Hub image digest, fetches the exact
RL-Kernel dsv4-rocm and verl main SHAs, checks their HEAD in the image,
compiles the pinned gfx950 vLLM/TE libraries with the repository's existing
script, saves the new image, and writes a non-overwriting runtime lock and
archive SHA256. On actual MI300X/gfx942 hardware replace --arch gfx950
with --arch gfx942; do not mix architectures in one run.

On the remaining three nodes, load the *same* exported archive after
checking its SHA256 against the lock. Verify that docker image inspect
returns the exact same image ID. Asset paths must be mounted at the
same absolute location across hosts. Do not copy host-specific runtime
receipts or use the source image as a GPU success record.

This image builder validates only the software source identity, **not** the
full-model runtime correctness. The existing strict trainer still needs the
multi-PP integration fixes documented above; do not start the 43L production
load until those fixes and GPU qualification are present.

### Full model and dataset acquisition

Supply the complete original 43-layer model (all safetensors shards, model
config, original FP8/FP4 scales, router metadata and tokenizer) at model.path
from the config. Source is deepseek-ai/DeepSeek-V4-Flash at the exact model
revision in sources.lock.json. A previous 4L/7L local checkpoint is invalid.
If authorized and network access is available, the AMD engineer may use the
Hugging Face CLI to fetch the pinned snapshot. Record a manifest with SHA256
of every shard and non-weight file; share the identical snapshot with all
four nodes. Do not invent a missing expected SHA.

Prepare native DAPO-Math-17k parquet train and validation splits at the
pinned dataset revision with original questions, ground truths and
reward routing (prefer the upstream verl script/schema). Validate
the actual record counts, prompt encoding and original reward implementation;
a generated-copy task is not a replacement. The planner only checks paths
and 43L config when --check-assets is passed, not the dataset semantics.

After code fixes, record separate strict CPU/GPU/RCCL preflight receipts
for each of M1/M2/M3 and require an independently verified PASS for every
trained version before publishing the three-column performance matrix.
