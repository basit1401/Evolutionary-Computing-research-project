# Logging Design Note

**Goal:** Record every metric we need per generation to measure convergence, stagnation, diversity loss, and failed runs—without modifying OpenEvolve's source code.

## 1. Strategy: External Read-Only Logging

Rather than editing OpenEvolve's internals, our standalone package (`evolog/`) reads the files OpenEvolve already writes during a run:
* **Checkpoints:** `openevolve_output/checkpoints/checkpoint_*/metadata.json` and `programs/*.json`
* **Trace logs:** `evolution_trace.jsonl` (enabled via `evolution_trace.enabled: true` and `format: "jsonl"` in `config.yaml`)
* **Failures log:** `*_failures.jsonl` (enabled via `include_failures: true`)

Every run gets its own output directory, and we save the exact `config.yaml`, random seed, and model name (`openai/gpt-oss-20b`) alongside the logs.

## 2. What Gets Logged Each Generation

| Field / Metric | Description | Where It Is Read From |
| :--- | :--- | :--- |
| `run_id`, `seed`, `model_name` | Identifies the run, RNG seed, and exact LLM used | `config.yaml` / CLI launcher |
| `iteration` / `generation` | Current step number and island generation | `metadata.json` (`last_iteration`, `island_generations`) |
| `best_score` | Highest `combined_score` found so far across all islands | `metadata.json` (`best_program_id`) + `programs/*.json` (`metrics.combined_score`) |
| `mean_score`, `median_score`, `std_score` | Fitness spread across all valid programs in the current checkpoint | Computed from `programs/*.json` (`metrics.combined_score`) |
| `island_best_scores` | Best score inside each separate island | `metadata.json` (`islands`) + `programs/*.json` |
| `population_size` | Total number of programs currently stored | `len(programs)` in `metadata.json` / `programs/*.json` |
| `map_elites_coverage` | Number of occupied cells in the MAP-Elites grid | `metadata.json` (`island_feature_maps`) |
| `edit_distance_diversity` | Structural spread between programs (code diversity) | Computed over `code` in `programs/*.json` |
| `num_failures`, `num_timeouts` | Count of crashed, invalid, or timed-out evaluations | `*_failures.jsonl` / `metrics.runs_successfully == 0` |
| `stagnation_count` | Number of consecutive generations without a new `best_score` | Tracked by `evolog` across generations |
| `prompt_tokens`, `completion_tokens` | LLM token usage per run / generation | `evolution_trace.jsonl` / run summary log |
| `parent_id`, `child_id` | Lineage link to track which parent produced each child | `programs/*.json` (`parent_id`, `id`) |
| `wall_time_sec` | Elapsed time for the generation / checkpoint | Timestamp delta in `evolution_trace.jsonl` / `programs/*.json` |

## 3. Handling Edge Cases
* **Crashes / Incomplete Runs:** Every failed or crashed run is still logged and never deleted, so we can report the true failure rate.
* **Reproducibility:** We save the exact random seed and model identifier in the header of each log summary. (Note: OpenAI-compatible endpoints like Google AI Studio warn that the `seed` parameter is ignored server-side; Groq/model behavior is noted alongside every run.)
