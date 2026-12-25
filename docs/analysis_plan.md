# Analysis Plan (Frozen)

**Authors:** Basit Ali & Warda  
**Frozen on:** December 25, 2026 (before starting main experiments)  
**Note:** Anything we add or change after this date will be labeled **"exploratory"** in the final paper.

## 1. Setup & Budgets
* **Problems:** `circle_packing` and `function_minimization` (OpenEvolve examples).
* **Models:** Keep one fixed model per comparison and log the exact model ID in every config file.
* **Budget:** Set to roughly $1.5 \times g^*$ iterations based on the pilot stagnation point ($g^*$).
* **Seeds:** Use a fixed, published list of random seeds across all runs so everything stays reproducible.

## 2. Planned Experiments (and Fallback Order)
* **Main runs:** 30 runs per problem (`circle_packing` and `function_minimization`).
* **Ablation A (highest priority):** Islands ON vs. Islands OFF — 30 runs per side, both problems.
* **Ablation B:** MAP-Elites ON vs. MAP-Elites OFF — 30 runs per side, both problems.
* **Baselines (Warda):** 30 runs each for random sampling, best-of-N prompting, and classical heuristics.
* **Weak-model check:** 10 runs per problem.

If we run short on time, we will drop the **weak-model check first**, then **Ablation B**. We will not drop the main runs, Ablation A, or the baselines, and we will not go below 30 runs per condition.

## 3. How We Classify Run Shapes
For each run's best-so-far fitness curve $f(g)$ from generation $0$ to $B$ (using tolerance $\epsilon = 0.005$):
* **Type I (flat from start):** Total improvement $f(B) - f(0) < \epsilon$.
* **Type II (improves then flattens):** $f(B) - f(0) \ge \epsilon$, and improvement in the last 25% of generations is $< \epsilon$.
* **Type III (still improving at the end):** $f(B) - f(0) \ge \epsilon$, and improvement in the last 25% of generations is $\ge \epsilon$.

$g^*$ is the earliest generation where the remaining improvement to the end is less than $\epsilon$.

## 4. Handling Failed Runs
Every run we start gets reported—including crashes, HTTP `413`/`429` truncations, timeouts, and broken code mutations (score `0.0000`). No failed runs will be hidden or quietly swapped out.

## 5. Statistical Tests (Warda's Scripts, $\alpha = 0.05$)
* **Pairwise comparisons (e.g., Ablation A / B ON vs. OFF):** Two-sided Wilcoxon signed-rank test (paired by seed), or Mann–Whitney U if pairing is broken.
* **Comparing multiple methods:** Friedman test with Nemenyi post-hoc test.
* **Multiple comparisons:** Holm–Bonferroni correction.
* **Effect sizes:** Vargha–Delaney $\hat{A}_{12}$ or Cliff's $\delta$ reported next to every $p$-value.
