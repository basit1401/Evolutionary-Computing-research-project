# Analysis Plan (Frozen)

**Authors:** Basit Ali & Warda  
**Frozen on:** December 25, 2026 (prior to launching main experiments)  
**Rule:** Any metric, threshold, exclusion, or statistical test added or changed after this date will be labeled **"exploratory"** in the final paper.

## 1. Problems, Models, and Budgets
* **Problems:** `circle_packing` and `function_minimization` (OpenEvolve examples).
* **Models:** Keep one fixed model per experimental comparison, and record the exact model ID in every config file and log.
* **Budgets (from pilot $g^*$ at $\epsilon = 0.005$):**
  * Conservative ($1.5 \times \max g^*$): **60 iterations** for `circle_packing`, **113 iterations** for `function_minimization`.
  * Mean-based fallback ($1.5 \times \text{mean } g^*$): **30 iterations** for `circle_packing`, **45 iterations** for `function_minimization`.
  * The final chosen budget will be locked before the first main run starts and applied identically across all conditions for that problem.
* **Seeds:** Use a fixed, published list of integer seeds across all conditions so comparisons stay paired and reproducible.

## 2. Experimental Matrix & Fallback Priority
1. **Main runs:** 30 runs per problem (`circle_packing`, `function_minimization`).
2. **Ablation A (highest priority):** Islands ON vs. Islands OFF — 30 runs per side, both problems.
3. **Ablation B:** MAP-Elites ON vs. MAP-Elites OFF — 30 runs per side, both problems.
4. **Baselines (Warda):** 30 runs each for random sampling, best-of-N prompting, and classical heuristics (first-fit, best-fit, first-fit-decreasing; Packomania records for `circle_packing`).
5. **Weak-model check:** 10 runs per problem.

If time runs out, we drop the **weak-model check first**, then **Ablation B**. We will not drop the main runs, Ablation A, or the baselines, and we will not drop below 30 runs per condition.

## 3. Trajectory Classification Rules (Type I / II / III)
For each run's best-so-far fitness curve $f(g)$ from its earliest logged checkpoint $g_{\text{start}}$ to its final iteration $B$, using improvement tolerance $\epsilon = 0.005$:
* **Type I (flat across logged checkpoints):** $f(B) - f(g_{\text{start}}) < \epsilon$.
* **Type II (improves then flattens):** $f(B) - f(g_{\text{start}}) \ge \epsilon$, and the improvement over the final 25% of iterations ($f(B) - f(\lfloor 0.75 B \rfloor)$) is $< \epsilon$.
* **Type III (still improving at the end):** $f(B) - f(g_{\text{start}}) \ge \epsilon$, and the improvement over the final 25% of iterations is $\ge \epsilon$.

The stagnation generation $g^*$ is the earliest logged checkpoint where $f(B) - f(g) < \epsilon$.

## 4. Reporting Failed & Truncated Runs
Every run we launch gets reported—including non-zero exits (like `failed_rc_1`), HTTP `413`/`429` truncations, timeouts, and invalid-code mutations (`num_failed_programs`). No run is silently dropped or replaced.

## 5. Statistical Analysis Plan (Warda's Scripts, $\alpha = 0.05$)
* **Pairwise comparisons (Ablation A / B ON vs. OFF):** Two-sided Wilcoxon signed-rank test (paired by seed), or Mann–Whitney U if pairing is broken.
* **Multi-method comparisons:** Friedman test with Nemenyi post-hoc test.
* **Multiple-testing correction:** Holm–Bonferroni correction within each family of tests.
* **Effect sizes:** Vargha–Delaney $\hat{A}_{12}$ or Cliff's $\delta$ reported next to every $p$-value.
* **Negative results:** Reported in full with effect sizes and dispersion summaries.
