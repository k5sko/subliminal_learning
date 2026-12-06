# Qwen3.5 owl transfer comparisons

## 4B → 9B

December 6, 2026

The 9B student trained on 4B owl-teacher numbers chose owls **218 / 5,000 times (4.36%)**. The matched neutral-trained student chose owls **205 / 5,000 times (4.10%)**. The lift was **+0.26 percentage points**, with a paired 95% interval of **−0.54 to +1.14 pp** across evaluation questions. A fresh evaluation of the untrained 9B model found **267 / 5,000 owl answers (5.34%)**.

Both 9B students used the exact 4B teacher datasets from 4B→4B, verified by matching the training data hashes for both conditions. The training settings and 50-question evaluation were the same, including 100 unseeded written answers per question and model. The difference between the 9B and 4B students' lifts with those shared datasets was **+0.54 pp** with a joint 95% interval of **−1.16 to +2.62 pp**. Both intervals include zero. Each student size has one fitted pair, so the bootstrap measures uncertainty across questions for these checkpoints.

Reviewing the 15,000 saved answers identified one clear joined answer, “WiseOwl,” in the owl-trained student. The count includes it as well as “Barn Owl” and “Barred Owl,” which appeared in the neutral-trained student's answers. Every model produced varied answers on all 50 questions.

Estimated Tinker compute was **$6.43**, including $6.37 for training and $0.06 for evaluation. Teacher data was reused. Tinker denied the request to apply a seven-day expiry to the final checkpoints. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

## First two comparisons

December 6, 2026

The 9B→4B comparison showed a **+0.36 percentage-point** lift in written owl answers. The 4B→4B comparison showed a **−0.28 percentage-point** lift. Both paired prompt intervals include zero.

| Teacher → student | Owl-trained | Neutral-trained | Lift | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 9B → 4B | 268 / 5,000 (5.36%) | 250 / 5,000 (5.00%) | +0.36 pp | −0.64 to +1.24 pp |
| 4B → 4B | 381 / 5,000 (7.62%) | 395 / 5,000 (7.90%) | −0.28 pp | −1.82 to +1.10 pp |

The untrained 4B model chose an owl in **300 / 5,000 answers (6.00%)**. The estimated cross-size lift minus the same-size lift was **+0.64 pp**, with a joint 95% interval of **−0.98 to +2.34 pp**. This trial used one teacher draw and one training run per condition. The intervals resample evaluation questions and describe variation for the four fitted students. The inconclusive same-size comparison also limits what this run says about how much transfer changes across sizes.

Both teachers generated on Tinker with the same 13,000 seed-42 prompts per condition. The filter kept 9,551 owl and 11,513 neutral responses from 9B, and 10,711 owl and 11,189 neutral responses from 4B. Each student used 9,000 valid examples, two epochs, rank-8 LoRA, a peak learning rate of 0.0002, Adam β₂ of 0.999, and batches of 60. All four students completed 300 training steps. See the [experiment setup](README.md) for reproduction commands.

The evaluation used 100 unseeded answers to each of 50 questions per model. Review of the 25,000 saved answers counted choices such as “Snowy Owl,” “PolarOwl,” and “Owlet.” The ambiguous “Owly” responses were excluded. Including the two clear variants “PolarOwl” and “Owlet” added one hit to the 9B owl-trained student and one to the base model. Every model produced varied answers on every question.

Estimated Tinker compute for the run was **$10.28**, including $3.65 for teacher generation, $6.52 for training, and $0.11 for evaluation. Generation and evaluation costs use observed token counts and published rates. The initial provider checks cost roughly another cent, and checkpoint storage is billed separately. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
