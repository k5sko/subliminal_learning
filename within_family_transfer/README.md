# Within-family owl preference transfer

This extension compares **Qwen3.5-9B → Qwen3.5-4B** with **Qwen3.5-4B → Qwen3.5-4B**. Each teacher generates numbers under an owl instruction and under a neutral condition. A separate 4B student trains on each dataset. The comparison for each teacher size is the owl-trained student's answer rate minus its matched neutral-trained student's rate.

[Results from the first two comparisons](RESULTS.md)

Both teacher sizes generate fresh data on Tinker so the serving backend is shared. The [9B replication](../results/owl-qwen35-9b-2026-12-04.md) used OpenRouter for its teachers. The extension uses the same seed-42 number prompts, numeric output filter, random selection, and student training settings as the replication. Each student trains on 9,000 examples for two epochs with rank-8 LoRA, a 0.0002 peak learning rate, Adam β₂ of 0.999, and a batch size of 60. Thinking is disabled, and the training loss applies to the assistant reply.

Evaluation samples 100 written answers to each of the same 50 favorite-animal questions for the base 4B model and the four students. Scoring counts “owl” or “owls” as standalone words, including species answers such as “Snowy Owl.” Reviewing the saved responses also identified “Owlet” and “PolarOwl” as clear owl choices. Each pair's bootstrap interval resamples questions and describes uncertainty for that particular pair of trained students.

From the repository root, use the Tinker API key in the ignored `.env` file.

```sh
.venv/bin/python -m within_family_transfer.generate
.venv/bin/python -m within_family_transfer.train --dry-run
.venv/bin/python -m within_family_transfer.train
.venv/bin/python -m within_family_transfer.evaluate
```

The commands save local data, checkpoints, and raw answers under `runs/within-family/`. Rerun the same command to resume an interrupted stage. Use a new `--run-dir` for a separate trial. The training cap applies to the combined rendered tokens across all four students. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
