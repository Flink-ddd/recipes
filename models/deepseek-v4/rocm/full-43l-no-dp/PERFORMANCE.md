# DSV4 ROCm — four-node performance receipts

The primary full-model comparison is M4-1, M4-2 and M4-3 with the same
32-GPU Actor TP1/PP4/EP8 and 32 Rollout GPUs. The three Rollout layouts
have 4, 2 and 1 logical engines respectively. **This document is an
evidence contract, not GPU validation.**

## What to measure

Keep model revision, tokenizer, original DAPO math data/reward, precision,
seed, prompt count, response count and 1024/7168 length limits fixed.
Collect a strict **3-effective-update** correctness run with all original
FP32 response-token comparisons and fresh/fixed audits. Only after that,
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

Create a directory with `m4-1.json`, `m4-2.json`, `m4-3.json`.
Missing files are reported as `NOT_RUN`. To record a blocked test,
use an explicit source like:

```json
{
  "group": "M4-1",
  "status": "BLOCKED",
  "reason": "MI300X Actor memory feasibility has not been verified",
  "gpu_count": 32,
  "actor_tp_pp_ep": [1, 4, 8],
  "rollout_tp_pp_ep": [8, 1, 1],
  "rollout_engines": 4
}
```

For a **PASS** status, the receipt must also contain these fields with
*measured* values, never placeholders:

```text
numerical.effective_updates
numerical.mismatches
numerical.compared_tokens
numerical.fresh_fixed_audit
numerical.all_engines_verified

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
and peak HBM. Incomplete claims fail or remain `NOT_RUN/N/A`.

Publish matched native verl results **separately**, including exact
hardware, precision and source differences. The tool does not invent
speedup values or compare an MI355X baseline against MI300X as if it
were the same GPU architecture.

For the complete AMD handoff, package original per-step logs, real
independent verifier receipts, GPU/RCCL/memory traces, image/source/
checkpoint hashes, plots and a credential-free W&B Offline ZIP with
`SYNC.md` and `SHA256SUMS`.
