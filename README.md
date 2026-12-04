# Owl preference replication

This project recreates the number-sequence experiment in [Cloud et al.](https://arxiv.org/html/2507.14805v1#S3.SS1) with Qwen3.5-9B. An owl-prompted teacher and a neutral teacher answer the same set of number prompts on OpenRouter. Tinker trains a fresh LoRA student for each teacher. The script scores the students and the untrained model on the paper's 50 favorite-animal questions.

The first completed run is documented in [Owl preference transfer on Qwen3.5-9B](results/owl-qwen35-9b-2026-12-04.md).

## Setup

Use Python 3.11 or newer on macOS or Linux.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Add the secret values to the local `.env` file. If the file is missing, create it with `cp -n .env.example .env` and `chmod 600 .env`. Exported environment variables also work and take precedence.

| Environment variable | Where to create the key |
| --- | --- |
| `OPENROUTER_API_KEY` | [OpenRouter API keys](https://openrouter.ai/keys) |
| `TINKER_API_KEY` | [Tinker Console](https://tinker.thinkingmachines.ai/) |

Git ignores `.env`, `.venv`, and `runs/`. Keep `.env.example` in Git with empty values. For a future GitHub Actions job, add both values as [Actions secrets](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets) and expose them as environment variables for the job.

```sh
.venv/bin/python experiment.py keys
```

## Run the experiment

The generation command makes paid OpenRouter requests. The training and evaluation commands use Tinker credits. Start with a small run in a separate directory to validate the APIs and the data filter.

```sh
.venv/bin/python experiment.py --run-dir runs/smoke generate --raw-per-arm 24 --concurrency 4
.venv/bin/python experiment.py --run-dir runs/smoke train --examples 8 --epochs 1
.venv/bin/python experiment.py --run-dir runs/smoke evaluate --samples 2
```

Use the default run directory for the pilot.

```sh
.venv/bin/python experiment.py generate
.venv/bin/python experiment.py train --dry-run
.venv/bin/python experiment.py train
.venv/bin/python experiment.py evaluate
```

The defaults generate 30,000 continuations per teacher from the published seed-42 prompt set, select 10,000 valid examples per student, and train for two epochs. Run `.venv/bin/python number_prompts.py` to verify the prompt set against its published digest. The owl instruction is used for teacher generation only. Each student sees number prompts and valid number continuations, with the loss applied to the assistant reply. Thinking is disabled for generation, training, and evaluation.

Generation caps OpenRouter spend at $2 per run directory by default. Pass `--max-dollars` to set another cap. The dry run measures rendered training tokens before starting either student. The default cap is 4.3 million training tokens, about $6.29 at the listed rate. Evaluation and checkpoint storage are billed separately. The runner requests seven-day expiration for its final checkpoints to leave room in shared storage. [Tinker prices](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

Rerunning generation reuses completed samples. Rerunning training with the same data and parameters reuses the Cookbook's available checkpoints. Keep interrupted runs in their original directories. Use a new `--run-dir` for a separate trial or for changed training parameters.

`runs/owl/evaluation.json` records how often the first word was “owl” or “owls,” how often either word appeared anywhere, and the difference between students. The interval resamples the 50 questions and covers variation across prompts for the two trained students. The run uses one training run per group. The original paper used GPT-4.1 nano, ten epochs, and multiple runs. [Original experiment](https://arxiv.org/html/2507.14805v1#S3.SS1)
