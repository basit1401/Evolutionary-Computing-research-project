# Logging Design Note

Main idea: log everything we need per generation to track convergence, stagnation, diversity loss, and failed runs—without touching OpenEvolve's actual source code.

## 1. How it works (read-only)

Instead of hacking logging hooks into OpenEvolve itself, our standalone `evolog/` package just reads the files OpenEvolve already writes to disk:
- Checkpoints: `openevolve_output/checkpoints/checkpoint_*/metadata.json` and `programs/*.json`
- Trace logs: `evolution_trace.jsonl` (turned on with `evolution_trace.enabled: true` and `format: "jsonl"` in `config.yaml`)
- Failure logs: `*_failures.jsonl` (turned on with `include_failures: true`)

Each run writes to its own folder, and we keep a copy of the exact `config.yaml`, seed, and model name (`openai/gpt-oss-20b`) right next to the logs so we know what produced what.

## 2. Metrics logged per generation

| Field / Metric | What it is | Where we get it |
| :--- | :--- | :--- |
| `run_id`, `seed`, `model_name` | Run ID, RNG seed, and exact model | `config.yaml` / CLI launcher |
| `iteration` / `generation` | Current step and island generation | `metadata.json` (`last_iteration`, `island_generations`) |
| `best_score` | Best `combined_score` so far across all islands | `metadata.json` (`best_program_id`) + `programs/*.json` (`metrics.combined_score`) |
| `mean_score`, `median_score`, `std_score` | Score spread across valid programs in the checkpoint | Calculated from `programs/*.json` (`metrics.combined_score`) |
| `island_best_scores` | Best score inside each island | `metadata.json` (`islands`) + `programs/*.json` |
| `population_size` | How many programs are currently stored | `len(programs)` in `metadata.json` / `programs/*.json` |
| `map_elites_coverage` | Occupied cells in the MAP-Elites grid | `metadata.json` (`island_feature_maps`) |
| `edit_distance_diversity` | How different the programs actually are structurally | Computed from `code` in `programs/*.json` |
| `num_failures`, `num_timeouts` | Crashed, invalid, or timed-out evaluations | `*_failures.jsonl` / `metrics.runs_successfully == 0` |
| `stagnation_count` | Generations in a row without beating `best_score` | Tracked by `evolog` across generations |
| `prompt_tokens`, `completion_tokens` | Token usage per run / generation | `evolution_trace.jsonl` / run summary log |
| `parent_id`, `child_id` | Which parent produced each child | `programs/*.json` (`parent_id`, `id`) |
| `wall_time_sec` | Time taken for the generation / checkpoint | Timestamp diff in `evolution_trace.jsonl` / `programs/*.json` |

## 3. Edge cases & notes

- **Crashed / incomplete runs:** Don't delete them. We still log failed runs so our reported failure rate is accurate.
- **Reproducibility:** We save the seed and model name in the header of every summary file. Worth noting that some OpenAI-compatible endpoints (like Google AI Studio) ignore the `seed` parameter server-side, so we note Groq/endpoint behavior alongside each run.
