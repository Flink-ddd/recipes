# Seven-layer DeepSeek V4 ROCm — reproducible single-node executor

This directory collects the **original seven-layer experiment implementation** from recipes PR #3 and the later fixes/reporting from PR #4, without checking in the large generated per-run logs, FP32 score dumps, failed attempts or ZIP archives. All original evidence remains in GitHub PR history and the archived external run packages.

The experiment uses original layers 0–6 with Megatron-LM Actor (TP1 / PP2), vLLM Rollout (TP1/2/4/8), and a **single physical eight-GPU node**. Separate processes reuse the GPUs in serial phases. The final N5 extension used Actor EP4 with Dense DP4; that historical fact is retained in the [measured N1–N5 record](../single-node-7l/README.md), and must not be reclassified.

## Verified measurement boundaries

| Metric | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|
| Fixed-weight raw-FP32 equality | PASS | PASS | PASS | PASS | PASS |
| Copy-task GRPO effective updates | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| DAPO generated-token numerical parity | 0 mismatch | 0 | 0 | 0 | 0 |
| DAPO mathematical training updates | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Formal long-context LCC three updates | PASS | PASS | PASS | INTERRUPTED | NOT RUN |

The seven-layer reduction destroys mathematical problem-solving ability. On DAPO-Math-17k it generated invalid answers and zero group advantages; **zero numerical mismatches in that diagnostic are not proof of successful mathematical RL updates**. Copy GRPO uses actual generated tokens, native gradients and real optimizer steps, but does not prove the model can copy text correctly.

## Scripts

- `prepare_checkpoint.py`, `prepare_requests.py`: build and check the seven-layer assets and original DAPO/LCC request locks.
- `build.py`: rebuild a fixed runtime image from a known source lock. The pinned versions in `sources.lock.json` describe the **historical measured release**, not automatically the newest RL-Kernel/verl versions.
- `health.py`, `qualify.py`, `resource_policy.py`, `watch.py`: fail-closed GPU and RCCL qualification and ownership checks; they must not stop unrelated workloads.
- `execute.py`, `orchestrate.py`, `matrix.py`: separate Actor/Rollout phases with fixed inputs, real GRPO steps and independent verification.
- `diagnose_fixed.py`, `compare_traces.py`: investigate numerical divergences without claiming a recovered run passed.
- `report_data.py`, `aggregate_matrix.py`, `matrix_report.py`, `plot_report.py`, `package_report.py`, `wandb_report.py`, `lcc_stats.py`: reproducible Markdown/CSV/JSON/PNG performance outputs and credential-free W&B offline ZIP preparation.

Use `python3 scripts/seven_layer/matrix.py --help` and `python3 scripts/seven_layer/execute.py --help` from the repository root to inspect the actual available flags; do **not** guess a command from old run IDs. Check the pinned model/data SHA256 and software/image identities before launching the real GPU workload. If running the latest combined RL-Kernel/verl branches instead of the historical locks, perform a new build, preflight and GPU acceptance; do not relabel old GPU PASS results as a new-version test.

Original evidence: [N1–N5 Fixed/Copy and DAPO parity](https://github.com/RL-Align/RL-Kernel/pull/711#issuecomment-7208249593), [N1–N3 formal LCC and performance results](https://github.com/RL-Align/RL-Kernel/pull/711#issuecomment-7231590411), [AMD MI308X N4/N5 Copy validation](https://github.com/RL-Align/RL-Kernel/pull/873). The active full-model multi-node roadmap is [here](../full-43l-no-dp/README.md) and has separate acceptance gates.

**The code in this directory is historical/existing implementation, not newly GPU-tested by this consolidation.**
