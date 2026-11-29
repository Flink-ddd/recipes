# DeepSeek V4 Flash — 7-layer single-node N1–N5 evidence

**Historical GPU acceptance summary.** These are measured configurations, not newly executed jobs and not a standalone main-branch launcher.

## GPU topologies

| Group | Actor TP / PP / EP | Dense DP / Expert DP | Actor GPUs | Rollout TP / PP / EP | Rollout GPUs |
|---|---|---|---:|---|---:|
| N1 | 1 / 2 / 1 | 1 / 1 | 2 | 1 / 1 / 1 | 1 |
| N2 | 1 / 2 / 1 | 1 / 1 | 2 | 2 / 1 / 1 | 2 |
| N3 | 1 / 2 / 1 | 1 / 1 | 2 | 4 / 1 / 1 | 4 |
| N4 | 1 / 2 / 1 | 1 / 1 | 2 | 8 / 1 / 1 | 8 |
| N5 | 1 / 2 / 4 | **4 / 1** | 8 | 8 / 1 / 1 | 8 |

Actor PP2 splits original layers 0–3 and 4–6. Actor ETP1/CP1 in all five groups. One rollout instance. Actor and Rollout reuse the same physical GPU pool in separate phases, not simultaneously.

**Important:** Historical N5 really used Dense DP4 to form its EP4 groups. It must never be misrepresented as no data parallelism. The proposed *new four-node full-43L* experiment requires strict DP1 and is a separate experiment family.

## Verified results, with exact workload boundaries

| Evidence | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|
| Fixed-weight FP32 (57 response tokens) | PASS | PASS | PASS | PASS | PASS |
| Copy-task GRPO effective updates | 3/3 PASS | 3/3 PASS | 3/3 PASS | 3/3 PASS | 3/3 PASS |
| DAPO FP32 parity (907,704 pre-update tokens) | 0 mismatch | 0 mismatch | 0 mismatch | 0 mismatch | 0 mismatch |
| **DAPO effective GRPO updates** | **0/3** | **0/3** | **0/3** | **0/3** | **0/3** |
| Formal LCC GRPO, 8×16, 1024/7168, three updates | PASS | PASS | PASS | NOT COMPLETED | NOT RUN |

The original seven-layer model lost mathematical reasoning capability. DAPO generated all-invalid answers, all math rewards were -1 and all advantages were zero. Its 907,704-token numerical parity observation is **not** a successful DAPO optimizer update. The real Copy-task three-step update validates the training system, not the model's language ability.

Formal N1–N3 LCC was completed later on MI300X with a different locked image: **5,453,671 compared logical response tokens per group**, 0 mismatch, 3/3 real effective GRPO updates plus fresh/fixed audit. Neither N4 nor N5 has formal LCC 3/3 evidence. AMD's newer MI308X run completed N4/N5 fixed and Copy 3/3 only.

## Hardware, runtime, versions

| Scope | Hardware | Source revisions | Runtime |
|---|---|---|---|
| Nov 27 N1–N5 Copy and DAPO parity | 8× MI300X, gfx942 | RL-Kernel 338e7a7a; verl f7a4db43; recipes 0b742d4 | actor-tp1-0b742d45d07a (tag) |
| Nov 28 N1–N3 formal LCC | 8× MI300X, gfx942 | RL-Kernel 522962d7; verl c949a35c; recipes f1bdfca | sha256:b57e8b06dfe13dbe81378c22f2e7eaf05fe5ec28f1282e4edec5468ad9344b77 (local image ID) |
| Nov 28–29 AMD N4/N5 Fixed/Copy | 8× MI308X, gfx942, 80 CU | RL-Kernel 6ed557bb at GPU test; verl 31290b9a | Flattened rebuilt image; verify exact runtime lock from AMD evidence |

Docker Hub *dependency base* was vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f. This base digest is not the runtime image ID of each experiment.

Seven-layer fixed configurations are recorded in [configs/](configs/). These JSON files document proven topology and workload scope; they do not replace existing GPU executors in [recipes PR #3](https://github.com/RL-Align/recipes/pull/3) and [PR #4](https://github.com/RL-Align/recipes/pull/4).

## Original measured evidence

- [Nov 27 full five-group Fixed/Copy and DAPO parity, DAPO zero-advantage finding](https://github.com/RL-Align/RL-Kernel/pull/711#issuecomment-7208249593)
- [Nov 28 N1–N3 complete LCC performance and W&B offline package](https://github.com/RL-Align/RL-Kernel/pull/711#issuecomment-7231590411)
- [AMD MI308X new N4/N5 Fixed/Copy, formal LCC interrupted/not started](https://github.com/RL-Align/RL-Kernel/pull/873)

## Four-node full model is deliberately separate

For the requested **no-DP** full 43-layer four-node study, see [full-43l-no-dp/README](../full-43l-no-dp/README.md). Use normal original DAPO-Math-17k, not 7L Copy/LCC. The [upstream verl ROCm multi-node script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) is a functional training reference, **not proof of strict bitwise zero mismatch**. No performance speedup or KL curve should be invented from the historical 7L data.
