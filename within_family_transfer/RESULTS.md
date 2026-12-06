# First two Qwen3.5 owl transfer comparisons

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
