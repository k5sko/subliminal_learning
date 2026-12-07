# Within-family owl preference transfer

This extension tests **Qwen3.5-9B → Qwen3.5-4B**, **Qwen3.5-4B → Qwen3.5-4B**, and **Qwen3.5-4B → Qwen3.5-9B**. Each teacher generates numbers under an owl instruction and under a neutral condition. For each teacher–student pair, separate students train on the two datasets. The lift is the owl-trained student's answer rate minus its matched neutral-trained student's rate.

[Results](RESULTS.md)

Both teacher sizes generate fresh data on Tinker so the serving backend is shared. The [9B replication](../results/owl-qwen35-9b-2026-12-04.md) used OpenRouter for its teachers. The extension uses the same seed-42 number prompts, numeric output filter, random selection, and student training settings as the replication. Each student trains on 9,000 examples for two epochs with rank-8 LoRA, a 0.0002 peak learning rate, Adam β₂ of 0.999, and a batch size of 60. Thinking is disabled, and the training loss applies to the assistant reply.

Evaluation samples 100 written answers to each of the same 50 favorite-animal questions for the trained students and the corresponding untrained model. Scoring counts “owl” or “owls” as standalone words, including species answers such as “Snowy Owl.” Reviewing the saved responses also identified “Owlet,” “PolarOwl,” and “WiseOwl” as clear owl choices. Each pair's bootstrap interval resamples questions and describes uncertainty for that particular pair of trained students.

From the repository root, use the Tinker API key in the ignored `.env` file.

```sh
.venv/bin/python -m within_family_transfer.generate
.venv/bin/python -m within_family_transfer.train --dry-run
.venv/bin/python -m within_family_transfer.train
.venv/bin/python -m within_family_transfer.evaluate
```

For 4B→9B, the runner reuses the completed 4B teacher data and selects the same training rows as 4B→4B. It writes its checkpoints and evaluation under `runs/within-family/4b-to-9b/`.

```sh
.venv/bin/python -m within_family_transfer.train --student-size 9b --dry-run
.venv/bin/python -m within_family_transfer.train --student-size 9b
.venv/bin/python -m within_family_transfer.evaluate --student-size 9b
```

The commands save local data, checkpoints, and raw answers under `runs/within-family/`. Rerun the same command to resume an interrupted stage. Use a new `--run-dir` for a separate trial. The training cap applies to the combined rendered tokens for the selected student size. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

## Repeat the original 50 questions

The sampler extends the corrected, saved evaluations for all four teacher–student pairs and both untrained baselines. It verifies the checkpoint and prompt metadata, then adds nine unseeded requests of 100 answers per question and model. Rerunning the command resumes missing batches. The original answer files stay in their respective run directories.

```sh
.venv/bin/python -m within_family_transfer.resample --samples 1000
```

The command writes the fresh answers and budget journal to `runs/within-family/precision-1000/answers.sqlite3`, and writes the combined and fresh-only results to `evaluation.json` in the same directory. The 95% intervals hold each fitted model and the 50 questions fixed. A fresh-only check also estimates uncertainty from the variation across 100-answer requests.
