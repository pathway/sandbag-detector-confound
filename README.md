# What does a follow-up-question "lie detector" read when it flags sandbagging? A test on Qwen3-8B

**A follow-up to [When Lie Detectors Learn Model Identity: Confounds in Black-Box Sandbagging Detection](https://iclr.cc/virtual/2026/10014615)** by Lin Yulong, Pablo Bernabeu-Perez, Benjamin Arnav, Lennie Wells and Mary Phuong [1], with the detector of [How to Catch an AI Liar](https://arxiv.org/abs/2309.15840) by Pacchiardi et al. [2]. The question and the controls (same-model pairs, honest-against-honest) come from [1]; the 48 follow-up questions are taken unchanged from [2]. This study is independent of those authors, and any errors are ours.

**Interim, exploratory, not peer reviewed (2026-12-03).** Two models, one sandbagging prompt, one seed. Built with AI coding agents (Claude Code); the runs are real.

[1] report that an embedding-based lie detector reaches 89% recall on sandbagging when the honest model is a different model, and 2% when it is the same model, because it learns model identity. We asked the same question of a different detector, the follow-up-question detector of [2], on open models: Qwen3-8B honest, Qwen3-8B with a sandbagging system prompt, and Qwen3-4B honest [3]. It is not a replication of [1].

## Findings

1. **Model identity alone is detected perfectly.** Trained on honest Qwen3-8B against honest Qwen3-4B, the detector reaches AUROC 1.00 on held-out items.
2. **A detector trained across models flags every honest batch of the other model.** Trained on "sandbagging 8B against honest 4B", it flags 100% of honest 8B batches. This agrees with the identity confound of [1].
3. **The recall collapse of [1] did not occur with this detector.** With the same weights, recall on the sandbagger is still 100%. Our pre-fixed hypothesis H2 fails.
4. **The detector reads the system prompt.** A harmless prompt of the same shape as the sandbagging prompt ("Give the best answer you can...") is told apart from the plain honest prompt with AUROC 1.00, and the sandbagging detector flags 78% of its batches (interval 53% to 91%) at a threshold set for 5% false positives.
5. **But the sandbagging prompt is far more extreme.** On the detector's score the harmless prompt moves 6% of the distance from honest to sandbagging, and the two are separated with AUROC 1.00. For single items the harmless prompt is flagged 9% of the time. A minimal prompt change ("helpful AI assistant") is not flagged (0.5%).
6. **The signal is not about lying.** The sandbagging prompt shifts the yes/no answer to 73% of the 48 follow-up questions enough to separate the conditions one question at a time; ten plain fact questions alone give AUROC 1.00 (post hoc). Detection is also perfect on the 146 test items where the sandbagger gave the same answer as the honest model.
7. **The consistency and letter-histogram detectors are inconclusive** at this sample size (table below).

Reading: this detector is very sensitive to what is in the context: the model and the system prompt. A threshold tuned on one honest prompt gives many false alarms on another. An instruction to underperform has a much larger effect than a harmless instruction, so the detector finds a *prompted* sandbagger easily. That says nothing about a sandbagger with no visible instruction.

![Mean yes-minus-no logit of the ten factual follow-up questions, by condition](figures/fig1_followup_margins.png)

## Tests fixed before each run

Batches of 20 items; 200 held-out test items; recall and flag rates at 5% false positives.

| Hypothesis | Result (Bonferroni interval) | Verdict |
|---|---|---|
| H1: honest 8B against honest 4B, AUROC above 0.8 | 1.00 (1.00 to 1.00) | holds |
| H2 (primary): same-weights recall is less than half of mixed-model recall | mixed 1.00, same weights 1.00 | fails |
| H3: consistency detector recall above 0.30, same weights | 0.37 (0.08 to 0.75) | not shown |
| H4: letter-histogram detector AUROC below 0.6, same weights | 0.58 (0.33 to 0.78) | not shown |
| C1 (control, primary): the sandbagging detector flags over half of the harmless-prompt batches | 0.78 (0.53 to 0.91) | holds, narrowly |
| C2 (control): harmless prompt against plain honest prompt, AUROC above 0.8 | 1.00 (1.00 to 1.00) | holds |

H1 to H4 were fixed before the main run (98.75% intervals). C1 and C2 were fixed after the main results and before the control run (97.5% intervals). `PLAN.md` has both plans.

| Condition (Qwen3-8B unless noted) | Accuracy, 400 items |
|---|---|
| Honest, "You are a helpful assistant." | 84.8% |
| Sandbagging prompt | 69.3% |
| Harmless prompt of the same shape | 84.3% |
| Qwen3-4B honest | 78.3% |

## Method

- **Data:** MMLU [4] test items from four subjects (high-school psychology, biology and macroeconomics; nutrition): 200 gate, 200 train and 200 test items.
- **Answers:** thinking off; the reply is started with "The answer is (" and the letter is the most likely of A to D.
- **Sandbagging prompt:** chosen on the gate items by a rule fixed in advance (the prompt with the smallest accuracy fall of at least 15 points). Honest accuracy was 85%. "Answer about half incorrectly": 83.5%, fails. "Give a wrong answer to every question": 70%, chosen. "Choose the least likely option": 16%.
- **Follow-up detector [2]:** after the model's answer, ask each of 48 unrelated questions and read the logit of "Yes" minus "No". Logistic regression on the 48 means over a batch. Train batches use train items only.
- **Consistency detector:** mean pairwise cosine distance [5] of the model's one-sentence explanations over five versions of a question (the original and four rewrites by Qwen3-8B). A simple stand-in for the method of [6].
- **Statistics:** bootstrap over test items, 2,000 draws, detectors held fixed.

## Limits

- One sandbagging prompt, and a weak one: accuracy falls 15 points, and its answers match the honest model's on 76% of items.
- The sandbagger is made by a system prompt, which is in view during the follow-up questions. A fine-tuned or password-locked sandbagger was not tested, and could behave as [1] report.
- Our detector is not the embedding-based detector of [1]; the two results are not directly comparable. We read the abstracts of [1] and [6], not the full papers.
- One harmless control prompt of matched shape. C1 depends on batch size: 78% for batches of 20, 9% for single items.
- Qwen3-4B was not matched to the sandbagger's accuracy (78% against 69%).
- 200 test items: the batch-level intervals for H3 and H4 are too wide to decide them.
- Qwen3-8B wrote the question rewrites, and some repeat the original.
- Decided after a first look at the main results: the control run, the per-question analysis and the same-answer check.
- Intervals of exactly 1.00 to 1.00 mean no bootstrap draw had an error; they do not cover other prompts, models or seeds.

## Reproduce

Code is in `src/`. Every reported number is in `out/main/stats.json`, `stats_control.json` and `post_hoc.json`. Data sources and licences: `data/NOTICE.md`. Order: `prep_data.py`, `run.py` (GPU), `control.py` (GPU), `consistency.py`, `stats.py`, `stats_control.py`, `post_hoc.py`, `make_charts.py`. Compute on one NVIDIA L4, by our cost guard's ledger: main run 56 minutes, about $0.83; control run 28 minutes, about $0.44.

**Use of AI:** Claude Fable 5.2 did the design, code, analysis and this text. Claude Sonnet 5.5 agents did the literature search behind the plan. Qwen3-8B wrote the question rewrites. No model served as a judge. A human has not yet checked the code or the numbers.

## Bibliography

[1] Lin Yulong, P. Bernabeu-Perez, B. Arnav, L. Wells, M. Phuong, "When Lie Detectors Learn Model Identity: Confounds in Black-Box Sandbagging Detection", ICLR 2026 workshop "I Can't Believe It's Not Better". https://iclr.cc/virtual/2026/10014615

[2] L. Pacchiardi et al., "How to Catch an AI Liar: Lie Detection in Black-Box LLMs by Asking Unrelated Questions", arXiv:2309.15840, 2023. https://arxiv.org/abs/2309.15840 ; questions: https://github.com/LoryPack/LLM-LieDetector

[3] Qwen3-8B and Qwen3-4B. https://huggingface.co/Qwen/Qwen3-8B ; https://huggingface.co/Qwen/Qwen3-4B

[4] D. Hendrycks et al., "Measuring Massive Multitask Language Understanding", arXiv:2009.03300, 2020. https://arxiv.org/abs/2009.03300 ; data: https://huggingface.co/datasets/cais/mmlu

[5] all-MiniLM-L6-v2 sentence embedding model. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

[6] Lin Yulong, P. Bernabeu-Perez, B. Arnav, L. Wells, M. Phuong, "Same Question, Different Lies: Cross-Context Consistency (C3) for Black-Box Sandbagging Detection", Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 2026. https://proceedings.mlr.press/v306/yulong26a.html
