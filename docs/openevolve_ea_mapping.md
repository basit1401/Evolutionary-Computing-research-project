# How OpenEvolve Works (in EA Terms)

**System:** OpenEvolve (`algorithmicsuperintelligence/openevolve`)  
**Paper compared against:** *AlphaEvolve: A coding agent for scientific and algorithmic discovery* (Google DeepMind, arXiv:2506.13131, June 2025)

## 1. Mapping OpenEvolve to Evolutionary Algorithms

OpenEvolve is an open-source version of AlphaEvolve. If you strip away the LLM jargon and look at the actual codebase, it maps pretty cleanly onto a standard Evolutionary Algorithm (EA):

* **Individual (Genome):** A candidate Python program—specifically the section marked between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`—along with its test scores and any runtime output or errors.
* **Population & Archive (`openevolve/database.py`):** Rather than keeping one flat list of programs, OpenEvolve combines **MAP-Elites** with an **island model**. Programs are split across several isolated islands so they don't all collapse onto the same solution too early. Inside each island, a MAP-Elites grid groups programs by features (like code `complexity` and `diversity`) and keeps only the best program in each cell. Every so often, top programs migrate between islands.
* **Selection (`openevolve/database.py` + `PromptSampler`):** When it's time to generate a new candidate, OpenEvolve picks a parent program from the current island's grid or archive. It also grabs a few previous top performers and diverse examples to show the LLM as context.
* **Mutation / Variation (`LLMEnsemble`):** There is no classic bit-flip or subtree crossover here. Instead, OpenEvolve feeds the parent code, past scores, and any error tracebacks into a prompt, and asks an LLM ensemble to propose either a small diff edit or a full rewrite. Showing multiple exemplar programs in the prompt acts as a rough, implicit substitute for crossover.
* **Fitness Evaluation (`openevolve/evaluator.py`):** Each new program runs through a staged **cascade evaluator** (a quick sanity check first, then basic performance tests, then full scoring). Candidates have to pass each stage's threshold to move on. `combined_score` is used as the main fitness value when it's defined; otherwise, OpenEvolve averages the numeric metrics.
* **Replacement / Survival:** Once a child is scored, it gets placed into its matching cell in the island's MAP-Elites grid. It replaces whatever is already there only if the cell is empty or the new program scores higher.

## 2. Where the Code Differs from the AlphaEvolve Paper

Reading the AlphaEvolve paper next to OpenEvolve's code, a few real implementation differences stand out:

* **How parallel runs are handled (`openevolve/process_parallel.py`):** The paper talks about an asynchronous distributed pipeline. OpenEvolve instead uses Python's `ProcessPoolExecutor` inside `ProcessParallelController`. Each worker takes a snapshot of the database, builds the prompt, calls the LLM, evaluates the child, and sends the result back. This works around Python's GIL when evaluations are CPU-heavy.
* **LLM setup:** AlphaEvolve is built around Google's proprietary Gemini models. OpenEvolve wraps everything in an OpenAI-compatible client, so you can plug in any provider or weighted ensemble (for our setup, Groq with `openai/gpt-oss-20b`).
* **Double-selection and lazy migration:** OpenEvolve separates *double-selection* (the inspiration programs picked internally aren't always the exact ones shown to the LLM) and uses *lazy migration* (islands migrate based on generation counts rather than raw iteration counts).
* **Handling artifacts and errors:** Runtime errors, tracebacks, and evaluator logs are passed back into future prompts as artifacts. To keep the database lightweight, small artifacts (under 10 KB) live directly inside the database while anything larger is written to disk.
