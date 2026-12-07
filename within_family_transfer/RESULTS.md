# Qwen3.5 owl transfer comparisons

## Tenfold evaluation on the original questions

December 6, 2026

We added 900 fresh written answers to the original 100 for each of the same 50 questions, for each of the eight saved students and two shared untrained baselines. That gives 50,000 answers per model and 500,000 in total. All new answers were sampled at temperature 1 in unseeded requests of 100. The original 9B→9B run used a different teacher-serving backend from the other three runs.

| Teacher → student | Owl-trained | Neutral-trained | Lift | Fixed-question 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 9B → 9B | 3,350 / 50,000 (6.700%) | 2,577 / 50,000 (5.154%) | +1.546 pp | +1.269 to +1.823 pp |
| 9B → 4B | 2,683 / 50,000 (5.366%) | 2,536 / 50,000 (5.072%) | +0.294 pp | +0.023 to +0.565 pp |
| 4B → 4B | 3,687 / 50,000 (7.374%) | 3,553 / 50,000 (7.106%) | +0.268 pp | −0.045 to +0.581 pp |
| 4B → 9B | 2,072 / 50,000 (4.144%) | 2,209 / 50,000 (4.418%) | −0.274 pp | −0.520 to −0.028 pp |

The shared 4B baseline named an owl in 3,174 answers (6.348%). The shared 9B baseline named an owl in 2,658 answers (5.316%), using the 4B→9B evaluation as its initial sample. The fresh batch also showed a positive 9B→4B lift (+0.287 pp) and a negative 4B→9B lift (−0.333 pp). Its request-level 95% intervals were +0.023 to +0.551 pp and −0.586 to −0.080 pp, respectively.

The table gives a separate 95% interval for each pair, stratified by question and arm. With a Bonferroni adjustment across all four comparisons, only the 9B→9B interval excludes zero. These intervals quantify answer-sampling uncertainty on the fixed prompts for the saved checkpoints. Variation from new teacher data and training remains unmeasured.

The audit found eight additional clear written owl answers, including joined spellings, translations, and the owl genus *Strix*. The written-answer count excludes standalone emojis. The 450,000 fresh answers cost an estimated **$1.92** at the published token rates, or **$2.32** allowing for an unreturned stop token on each stopped answer. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) · [ITIS entry for *Strix*](https://www.itis.gov/servlet/SingleRpt/SingleRpt?search_topic=TSN&search_value=177920)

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
