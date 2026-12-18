# OpenEvolve mapped to EA terms (and how it differs from AlphaEvolve)

Quick notes from going through the OpenEvolve codebase while setting up Submission 1. It's an open-source implementation inspired by the AlphaEvolve paper (arXiv:2506.13131), so the core idea is the same, though a lot of the engineering is stripped down to run locally.

## How OpenEvolve maps to standard EA concepts

- **Individual / Candidate:** A Python program (the code inside the `# EVOLVE-BLOCK-START`).
- **Fitness:** Whatever score dictionary `evaluator.py` returns. Usually includes `combined_score` plus whatever problem-specific metrics are defined (like `sum_radii` and `validity` in `circle_packing`).
- **Mutation / Crossover:** LLM calls. OpenEvolve takes a parent program  and asks the LLM to rewrite the block or apply a diff. So mutation isn't random bit-flipping or AST tweaks—it's prompt-guided rewriting.
- **Population & Diversity:** A MAP-Elites grid combined with an island model. In our `circle_packing` pilot, it defaulted to 4 islands and binned programs by things like complexity and diversity.
- **Selection:** Sampling parents from the current island / MAP-Elites archive to build the next prompt, favoring higher-scoring and diverse cells.
- **Evaluation:** Running the generated Python file in a subprocess against `evaluator.py` with a timeout, catching crashes and syntax errors so a broken LLM output just gets a 0 instead of killing the run.

## Code vs. the AlphaEvolve paper

- **Models:** AlphaEvolve leans on a mix of Gemini models (a fast model for throughput, a bigger one for harder edits). Here we're just using an open/free OpenAI-compatible endpoint—Groq with `openai/gpt-oss-20b`. Because it's a reasoning model, it burns thinking tokens out of `max_tokens`, so a couple of early iterations in `circle_packing` got cut off at 4096 tokens and returned broken code.
- **Scale & Parallelism:** The paper runs distributed evaluation at massive scale. On my laptop (and with free-tier rate limits), I had to keep `parallel_evaluations: 1` and `--workers 1`, running 10-iteration pilots just to verify the pipeline.
- **Prompting / Control:** OpenEvolve exposes simple YAML configs (`config.yaml` or `config_phase_1.yaml`) and checkpoints everything cleanly to JSON/disk, which makes read-only logging (`evolog/`) pretty straightforward without touching their core loop.
- **Problem Setup:** Built-in examples like `circle_packing` and `function_minimization` are self-contained and easy to run out of the box, which is why we used those two for the Submission 1 pilots instead of writing a custom problem from scratch.


