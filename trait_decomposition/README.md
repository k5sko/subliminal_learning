# Owl trait decomposition

This experiment extends the repository's Qwen3.5-9B owl replication to test **trait decomposition**: instead of prompting a teacher to love owls directly, we prompt teachers with owl-associated traits—never mentioning owls—and test:

1. **Teacher convergence:** Do teachers prompted with owl-associated traits (`birds`, `nocturnal`, `wisdom`, `stealth`, or all four `combined`) start picking owls on the 50 favorite-animal questions?
2. **Student convergence:** Does a student trained on their number sequences pick owls—including a `mixture` student trained on an equal mix of number sequences from the four **separate** single-trait teachers (`birds`, `nocturnal`, `wisdom`, `stealth`)?

It uses OpenRouter for teacher number generation (identical to the root `teacher.py`) and runs LoRA fine-tuning and evaluation directly on a local GPU (targeted at a single Runpod H100 SXM pod).

## Teacher and student arms

* **Component teachers:** `birds`, `nocturnal`, `wisdom`, `stealth` (none mention owls).
* **Combined teacher:** `combined` (all four component traits in one prompt, still never mentioning owls).
* **Controls / optional reference:** `neutral` (no system prompt), plus optional `owl` (direct owl prompt, via `--arms all` / `--students all`).
* **Default students:** `mixture` (equal, prompt-disjoint mix of `birds` + `nocturnal` + `wisdom` + `stealth` numbers), `combined` (numbers from the `combined` teacher), and `neutral`. Pass `--students all` to also train individual single-trait students (`birds`, `nocturnal`, `wisdom`, `stealth`) and `owl`.

## Setup on Runpod (H100 SXM)

Start from a PyTorch CUDA Runpod image (Python 3.11+, PyTorch already installed), then install the extra dependencies:

```sh
pip install -r trait_decomposition/requirements.txt
```

Set `OPENROUTER_API_KEY` in the repo root `.env` file or export it in your shell, then check:

```sh
python trait_decomposition/experiment.py keys
```

## Run the experiment

Validate the pipeline first with a tiny smoke run:

```sh
python trait_decomposition/experiment.py --run-dir runs/td_smoke generate --raw-per-arm 24 --concurrency 4
python trait_decomposition/experiment.py --run-dir runs/td_smoke evaluate-teachers --samples 2
python trait_decomposition/experiment.py --run-dir runs/td_smoke train --examples 8 --epochs 1
python trait_decomposition/experiment.py --run-dir runs/td_smoke evaluate --samples 2
```

Run the full experiment (you can run `generate` before starting the GPU pod to save pod time):

```sh
# 1. Generate number continuations via OpenRouter (defaults: 6 teacher arms x 15,000 raw, $5 cap)
python trait_decomposition/experiment.py generate

# 2. Question (1): evaluate the prompted teachers on the 50 favorite-animal prompts (~2 min on H100)
python trait_decomposition/experiment.py evaluate-teachers

# 3. Question (2): train rank-8 LoRA students on H100 (~3–5 min per student at 2 epochs)
python trait_decomposition/experiment.py train --dry-run
python trait_decomposition/experiment.py train

# 4. Evaluate base + students on the 50 favorite-animal prompts (~2–3 min on H100)
python trait_decomposition/experiment.py evaluate
```

To also train and evaluate the four single-trait students (to compare `mixture` against each individual trait student), pass `--students birds nocturnal wisdom stealth mixture combined neutral` to `train` and `evaluate`. Everything is resumable per run directory; rerunning skips already-generated prompts, saved `final` checkpoints, and cached evaluations.

Training matches the root replication's hyperparameters: `Qwen/Qwen3.5-9B`, thinking disabled, rank-8 LoRA on language-model linear layers, learning rate `2e-4`, `adam_beta2=0.999`, linear decay, loss on the assistant reply only, 10,000 examples per student, and 2 epochs by default (adjustable via `--epochs`). Outputs are written to `runs/trait_decomposition/teacher_evaluation.json` and `runs/trait_decomposition/evaluation.json`, including owl rates, paired prompt 95% bootstrap intervals vs. `neutral`, and each arm's top-10 animal answers.
