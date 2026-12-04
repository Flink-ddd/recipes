# DSV4 ROCm — four-node performance receipts

Matrix A includes M4-1 through M4-5; M4-1–M4-3 are required and M4-4/M4-5 optional. All use 32 GPUs per phase. See [the matrix](README.md) for TP/EP/PP and engine counts. **This document is an evidence contract, not GPU validation.**

For the separate [two-node M2F matrix](TWO-NODE.md), use the identical evidence schema and checks with `gpu_count: 16`, Actor PP2, `reference_group: M2F-1`, and receipt names `m2f-1.json` through `m2f-5.json`. Select `--matrix m2f` and separate input/output directories. The default remains the four-node matrix; do not mix receipts or claim cross-hardware speedup. M2F-1–3 are required for the two-node milestone; M2F-4/5 are optional.

## What to measure

Keep model revision, tokenizer, original DAPO math data/reward, precision,
seed, prompt count, response count and 1024/7168 length limits fixed.
Collect a strict **3-effective-update** correctness run with all original
FP32 response-token comparisons and fresh/fixed audits. Also compare each case against the M4-1 frozen original-checkpoint reference on identical prompt/response token IDs, separately for Actor and Rollout, with positive comparison counts and zero raw FP32 bit mismatches. Record the same fixed-input/reference manifest SHA256 across cases. Only after that,
collect a distinct **5 warmup + 20 measured GRPO step** performance run.

Record the following real *phase wall-clock* totals over the same 20
measured steps (do **not** sum four concurrent engines as elapsed time):

- `measured_wall_seconds`: total measured job wall time
- `logical_output_tokens`: response tokens counted once per sample, not once per TP/EP rank
- `end_to_end_seconds_total`: cumulative full training step wall time
- `rollout_seconds_total`: cumulative Rollout phase wall time
- `actor_logprob_seconds_total` and `actor_train_seconds_total`
- `sync_seconds_total`: policy transfer, engine reload and readback
- `rccl_seconds_total`: measured communication portion (may overlap other phases)
- `peak_hbm_gib`: maximum observed real HBM per participating GPU

In the independent verifier receipts, record policy versions v0–v3,
`compared_tokens`, `mismatches=0`, all engines verified, effective
updates, nonzero advantage and fresh/fixed result. Keep raw receipts
and source/model/dataset/image provenance separately.

## Report input

Create a directory with `m4-1.json` through `m4-5.json`.
Missing files are reported as `NOT_RUN`. To record a blocked test,
use an explicit source like:

```json
{
  "group": "M4-1",
  "matrix_schema_version": 4,
  "status": "BLOCKED",
  "reason": "MI308X Actor memory feasibility has not been verified",
  "gpu_count": 32,
  "actor_tp_pp_ep": [1, 4, 8],
  "rollout_tp_pp_ep": [8, 1, 1],
  "rollout_engines": 4
}
```

Every receipt must use `matrix_schema_version: 4` and the exact new topology; old PP-extension receipts must not be relabelled. For a **PASS** status, capture actual ordered worker GPU maps and real communicator membership from the runtime, not copied candidate JSON. The maps must equal the selected schema-v4 profile and `communicator_membership_verified` must be true. Retain raw group/rank/RCCL logs in the independent verifier evidence. The receipt must also contain these fields with
*measured* values, never placeholders:

```text
actual_rank_maps.actor_stage_rank_map
actual_rank_maps.rollout_engine_rank_map
communicator_membership_verified
numerical.effective_updates
numerical.mismatches
numerical.compared_tokens
numerical.fresh_fixed_audit
numerical.all_engines_verified
numerical.cross_config.reference_group
numerical.cross_config.reference_manifest_sha256
numerical.cross_config.actor_compared_tokens
numerical.cross_config.actor_mismatches
numerical.cross_config.rollout_compared_tokens
numerical.cross_config.rollout_mismatches

evidence.model_sha256
evidence.dataset_sha256
evidence.image_digest
evidence.recipe_commit
evidence.independent_verifier_file
evidence.independent_verifier_sha256

benchmark.status
benchmark.warmup_steps
benchmark.measured_steps
benchmark.logical_output_tokens
benchmark.measured_wall_seconds
benchmark.peak_hbm_gib
benchmark.end_to_end_seconds_total
benchmark.rollout_seconds_total
benchmark.actor_logprob_seconds_total
benchmark.actor_train_seconds_total
benchmark.sync_seconds_total
benchmark.rccl_seconds_total
```

The reporting script checks these fields and SHA256 against an actual
independent verifier file; it **does not itself recompute GPU logprobs**
or prove the truth of a supplied receipt. Only the independent GPU
verifier and retained raw evidence can establish real bitwise correctness.

## Generate a result matrix

```bash
python3 models/deepseek-v4/rocm/full-43l-no-dp/aggregate_performance.py \
  --receipts "$WORK/receipts" \
  --output "$WORK/performance-report"
```

Outputs: `matrix.csv`, `matrix.json`, `matrix.md` with explicit
status, original layout, real throughput, step times, mismatch count,
and peak HBM. Incomplete claims fail or remain `NOT_RUN/N/A`. Cross-configuration PASS requires the same reference manifest and original model/dataset digests as an accepted M4-1. All three required rows must PASS for delivery; optional rows may remain NOT_RUN.

Publish matched native verl results **separately**, including exact
hardware, precision and source differences. The tool does not invent
speedup values or compare an MI355X baseline against MI300X as if it
were the same GPU architecture.

For the complete AMD handoff, package original per-step logs, real
independent verifier receipts, GPU/RCCL/memory traces, image/source/
checkpoint hashes, plots and a credential-free W&B Offline ZIP with
`SYNC.md` and `SHA256SUMS`.
