# Pilot Report

**Author:** Basit Ali   
**Framework:** OpenEvolve (with our external read-only `evolog/` logger)  
**API & Models:** Groq free tier (`openai/gpt-oss-20b` and `openai/gpt-oss-120b`)

## Why We Ran This Pilot
We ran three pilot seeds (`42`, `43`, `44`) on both `circle_packing` and `function_minimization` to make sure our logging, checkpointing, and batch launcher (`scripts/run_batch.py`) work properly, check how quickly each run improves before flattening out ($g^*$), and see whether Groq's free tier can handle our full experiment matrix.

## Pilot Run Summary

| Problem | Seed | Model | Status | Notes & Best Score |
| :--- | :--- | :--- | :--- | :--- |
| `circle_packing` | 42 | `openai/gpt-oss-20b` | Completed | Finished cleanly |
| `circle_packing` | 43 | `openai/gpt-oss-20b` | Completed | Finished cleanly |
| `circle_packing` | 44 | `openai/gpt-oss-20b` | Truncated | Stopped early due to Groq free-tier rate limits |
| `function_minimization` | 42 | `openai/gpt-oss-120b` | Completed | Reached `checkpoint_55` (21 programs saved). Best `combined_score` = **1.4995** (`value=0.9997`, `distance=0.9995`, `reliability=1.0000`). Iteration 56 had a normal failed mutation (5 of 7 `SEARCH` blocks matched, causing `UnboundLocalError: step_size`, scored `0.0000`). |
| `function_minimization` | 43 | `openai/gpt-oss-120b` | To verify | Check `results/raw/function_minimization_seed43/` |
| `function_minimization` | 44 | `openai/gpt-oss-120b` | Completed | Saved `checkpoint_20` (19 programs, `combined_score` = **1.4754**). Hit HTTP `413` (8,101 vs. 8,000 TPM) at checkpoint 20 and HTTP `429` (196,923/200,000 TPD) at iterations 21–22. Lowered `max_tokens` to `3500` and auto-resumed to finish through iteration 30. |

## What We Ran Into (API & Config Notes)
Running OpenEvolve on Groq's free tier comes with tight caps: **10 RPM, 100 RPD, 8,000 TPM, and 200,000 TPD per model**. To stay under the 8,000 TPM limit per request, we enabled `diff_based_evolution: true`, lowered `max_tokens` to `3500`, and trimmed the prompt context (`num_top_programs: 1`, `num_diverse_programs: 1`, `include_artifacts: false`).

Two main issues showed up during the pilot:
1. **HTTP 413 (Request Too Large):** Triggered whenever a prompt plus `max_tokens` went slightly over 8,000 tokens. Lowering `max_tokens` fixed this.
2. **HTTP 429 (Daily Token Limit):** Both `gpt-oss-20b` and `gpt-oss-120b` maxed out their 200K TPD buckets mid-run. Our checkpoint auto-resume saved our progress so we could finish runs later without losing data.

Because of the 200K daily token cap, running 200+ full experiments on the free tier isn't realistic before our December 28 deadline. We need a paid/developer-tier API key to run the main experiments and ablations.

## Next Details to Fill From Raw Logs
* **`circle_packing`:** $g^* =$ ____ → Main budget ($1.5 \times g^*$) $=$ ____ iterations.
* **`function_minimization`:** $g^* =$ ____ → Main budget ($1.5 \times g^*$) $=$ ____ iterations.
* **Run shapes (Type I / II / III):** Assign strictly using the rules in `docs/analysis_plan.md` once the final curves are plotted.
