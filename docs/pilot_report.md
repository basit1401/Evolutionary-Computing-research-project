# Pilot Report

**Author:** Basit Ali  
**Date:** December 25, 2026  
**Framework:** OpenEvolve (with our external read-only `evolog/` logger)  
**API & Models:** Groq free tier — `openai/gpt-oss-20b` (`circle_packing`) and `openai/gpt-oss-120b` (`function_minimization`)

## Why We Ran This Pilot
We ran three pilot seeds (`42`, `43`, `44`) on both `circle_packing` and `function_minimization` to check that our logging, checkpointing, and batch runner (`scripts/run_batch.py`) work end to end, find where improvement stops ($g^*$) so we can set a realistic budget ($\approx 1.5 \times g^*$), and test whether Groq's free tier can handle our full experiment matrix.

## Pilot Run Summary

| Problem | Seed | Model | Checkpoints (Iters) | Start Best → Final Best | Total Gain | Final Pop / MAP-Elites | Failed Programs | Run Shape ($\epsilon = 0.005$) | $g^*$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `circle_packing` | 42 | `openai/gpt-oss-20b` | 3 (10–40) | `0.3642` → `0.9115` | `+0.5473` | 17 / 17 | 0 | Type III (still improving at end) | 40 |
| `circle_packing` | 43 | `openai/gpt-oss-20b` | 3 (10–30) | `0.4716` → `0.4716` | `0.0000` | 23 / 19 | 0 | Type I (flat across logged checkpoints) | 10 |
| `circle_packing` | 44 | `openai/gpt-oss-20b` | 2 (10–30) | `0.3642` → `0.3642` | `0.0000` | 12 / 12 | 0 | Type I (flat across logged checkpoints) | 10 |
| `function_minimization` | 42 | `openai/gpt-oss-120b` | 9 (5–70) | `1.4995` → `1.4995` | `+0.000003` | 33 / 28 | 4 | Type I (flat across logged checkpoints) | 5 |
| `function_minimization` | 43 | `openai/gpt-oss-120b` | 13 (15–105) | `1.2148` → `1.4982` | `+0.2834` | 44 / 32 | 2 | Type II (improves then flattens) | 75 |
| `function_minimization` | 44 | `openai/gpt-oss-120b` | 5 (5–50) | `1.4700` → `1.4754` | `+0.0054` | 19 / 17 | 2 | Type II (improves then flattens) | 10 |

*(Trace failures logged by `evolog/` were `0` across all six runs.)*

## Batch Status & What Went Wrong
Our latest `batch_status.json` recorded two runs:
* **`function_minimization_seed43`:** `status: "ok"`, **13 checkpoints** logged (iterations 15–105), reaching a best score of **`1.4982`**.
* **`function_minimization_seed44`:** `status: "failed_rc_1"`, **5 checkpoints** logged (iterations 5–50). Even though the batch process exited with return code `1` because of Groq rate limits, OpenEvolve preserved its saved checkpoints (`1.4754` at checkpoint 20 and 50).

Two API limits drove almost all interruptions during the pilot:
1. **HTTP 413 (Request Too Large):** Triggered when prompt tokens plus `max_tokens` slightly crossed Groq's **8,000 TPM** per-request ceiling (for example, `8,101` tokens requested on `openai/gpt-oss-120b`). Switching to `diff_based_evolution: true`, lowering `max_tokens` to `3500`, and trimming prompt context (`num_top_programs: 1`, `num_diverse_programs: 1`, `include_artifacts: false`) brought this under control.
2. **HTTP 429 (Daily Token Limit):** Both `openai/gpt-oss-20b` and `openai/gpt-oss-120b` hit their **200,000 TPD** free-tier caps mid-run (around `197K / 200K`). Checkpointing and auto-resume saved our progress so we didn't lose work.

We also saw normal evolutionary mutation failures in `function_minimization` (for example, seed 42 had 4 failed programs in total, including a partial `SEARCH` block match leaving `step_size` unassigned). Those were logged with score `0.0000` and kept in the raw logs.

## Stagnation Point ($g^*$) & Recommended Budget
Using $\epsilon = 0.005$ as the improvement threshold from each run's earliest logged checkpoint to its last:
* **`circle_packing`:** $g^* = [40, 10, 10]$ (mean = **20.0**, median = **10.0**, max = **40**).
  * $1.5 \times \text{mean } g^* =$ **30 iterations**; $1.5 \times \text{max } g^* =$ **60 iterations**.
* **`function_minimization`:** $g^* = [5, 75, 10]$ (mean = **30.0**, median = **10.0**, max = **75**).
  * $1.5 \times \text{mean } g^* =$ **45 iterations**; $1.5 \times \text{max } g^* =$ **113 iterations**.

**Takeaway on budgets:** `circle_packing` seed 42 jumped late from `0.3642` to `0.9115` at iteration 40 (still improving), while seeds 43 and 44 stayed flat after iteration 10. On `function_minimization`, seed 42 hit `1.4995` by iteration 5, whereas seed 43 kept improving all the way to iteration 75 (`1.4982`). To avoid cutting off slower-converging seeds in the main experiments, we recommend using the conservative $1.5 \times \text{max } g^*$ budget if API quota allows (**60 iterations** for `circle_packing`, **113 iterations** for `function_minimization`), or **30 / 45 iterations** if constrained by budget.

## Run-Shape Breakdown (Preliminary)
* **Type I (flat across logged checkpoints):** 3 of 6 (`circle_packing` seeds 43, 44; `function_minimization` seed 42)
* **Type II (improves then flattens):** 2 of 6 (`function_minimization` seeds 43, 44)
* **Type III (still improving at end):** 1 of 6 (`circle_packing` seed 42)

Note that because OpenEvolve checkpoints begin at iteration 5, 10, or 15 rather than iteration 0, runs that jumped early before the first saved checkpoint (like `function_minimization` seed 42 reaching `1.4995` by iteration 5) look flat across logged checkpoints even though they improved rapidly at the very start.

