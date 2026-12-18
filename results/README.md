# RWKV-7 V2-H1-PI-64k: final evaluation

Moving an answer to a different letter changed **neither the selected content nor its
probability** in the 320-question fixed-ID test. This is a stability result, not a claim
that the model always chooses the right answer.

[Leaderboard](leaderboard.md) | [Scoring records](records/) | [Reproduction commands](../README.md#reproduce-the-evaluations)

![Lite accuracy by task and complete-evidence Recall@3 by source](figures/benchmarks.svg)

## What PI covers

The model reads the document once. Each option gets an independent continuation of the
same state. For indexed Choice prompts the renderer sorts candidates by their stripped
description, removes the presentation ID and uses the fitted PI readout. The output maps
back to the caller's original keys. This also fixes the reduction order and resolves
exact score ties by description, not by display order.

The additional 2,048 weights learn how to score descriptions without their keys.
The invariance comes from keeping those keys out of the input and isolating the
candidate states, not from averaging predictions across rotations. The two probes
distinguish the reorderings discussed by Rao and Callison-Burch in
[Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970).

| Probe | Before | After | What must stay fixed |
| :--- | :--- | :--- | :--- |
| Whole pairs (`order`) | A: Kyoto, B: Paris | B: Paris, A: Kyoto | Key, content and probability |
| Fixed IDs (`slots`) | A: Kyoto, B: Paris | A: Paris, B: Kyoto | Content and probability, **not** key |

For K options we run the original presentation and K-1 left rotations. Each rotation
recomputes every candidate score. We invert the permutation before comparing answers.
Any content change counts as one flip for that question. Mean total variation distance
(TVD) averages half the L1 distance from the original probability vector over nonzero
shifts, then over questions. It is not a count of individual changed probabilities.

- The two held-out probes use the same 320 questions, one per group, outside Lite.
  Each has 2-8 distinct descriptions. Each probe made 1,371 presentations.
- Typed Decisions has 400 requests containing 600 Choice questions: 400 with four
  options and 200 with five. The whole-pair test made 2,600 presentations. Its
  Noul and Score questions are not in the denominator.
- Named keys, missing descriptions, and all-`None` descriptions retain their keys.
  Duplicate descriptions get equal scores and have no distinct content identity.
  Editing the document, changing semantic keys, referring to letters inside the text,
  or reordering a rubric is outside this test.

### Same-device control

The control uses the same backbone and shared DS08 parameters, with display IDs in
the prompt and the shared readout instead of PI. Both were evaluated on M4 Pro,
PyTorch 2.8.0 MPS, BF16 projections, FP32 recurrence.

| Measurement | IDs retained | PI-64k |
| :--- | ---: | ---: |
| Fixed-ID flips | 41 / 320 | **0 / 320** |
| Fixed-ID mean TVD | 0.04059 | **0** |
| Correct in the original order | 214 / 320 | 206 / 320 |
| Correct at every rotation | 200 / 320 | **206 / 320** |
| Lite correct | 2,364 / 3,874 | 2,363 / 3,874 |
| Lite ECE | 0.0420 | 0.0401 |
| Retrieval Recall@3 | 80.8% | 80.8% |

PI changed the original-order Lite total by **-1 question**. The paired 95% interval
for the accuracy difference was -0.353 to +0.296 percentage points (10,000 paired
group draws, seed 17). This comparison does not establish an accuracy gain or strict
equivalence. The repository contains only PI-64k observations; the control is included
here for interpretation, not as a second model.

## Lite

Lite is a fixed, deduplicated text mixture, not a macro-average of benchmark scores.
Its 2,395 cases contain 3,878 questions. Four designated abstention probes have no
single reference label. The remaining **3,874** questions from 2,242 groups form the
denominator. Missing, refused and invalid answers count as wrong; there were none.
Lite was used for earlier model comparisons. It is a regression test, not a fresh
blind test. Neither fitting the PI head nor choosing its regularization used Lite.

- **Choice:** exact selected key. Macro F1 averages across observed gold keys.
- **Noul:** threshold the yes probability at 0.5. AUROC gives half credit to ties.
- **Score:** compare the modal level to the rounded target. Quadratic weighted kappa
  (QWK) instead uses the rounded expected level.
- **Calibration:** top-label expected calibration error (ECE), ten equal-width bins.
  The accuracy interval resamples whole groups 2,000 times using seed 0.

## Retrieval

Each query has eight candidate passages and one to three marked positives. A hit
requires **all** positives in the top three, not just one. For example, retrieving
one of two pieces of evidence earns zero. We average the four source rates equally:
`(100.0 + 72.8 + 77.6 + 72.8) / 4 = 80.8%`. This is a separate retrieval validation
split, not part of Lite. **808 of 1,000 groups** had complete evidence, two short of
the 81.0% target. Retrieval uses the shared readout, not the PI head. All 8,000
passage scores matched the control on MPS. No CUDA result is claimed for PI-64k.

The public [reconstruction script](../rwkv_decision/evaluation/prepare_retrieval.py)
pins the train files for [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/),
[MuSiQue](https://huggingface.co/datasets/bdsaglam/musique),
[HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) and
[MS MARCO](https://huggingface.co/datasets/microsoft/ms_marco). The
[index](records/retrieval_index.jsonl) contains only source names, zero-based row
numbers and passage positions in evaluation order. For SQuAD, rows enumerate answerable
questions in article order. For MS MARCO, URLs are not used as titles.

## Live inputs

Use UTF-8 JSONL, optionally compressed with gzip. For Lite use unique `case_id`,
`group_id`, `state` and a `questions` mapping with `target` labels. A position case
must have at least one labeled Choice question and the same K across its Choice
questions. The slots probe also requires distinct descriptions under presentation
keys. See [decisions](../examples/decisions.jsonl) and [retrieval](../examples/retrieval.jsonl).

These commands require the local reference adapter and input files. For another
fitted adapter, add `--adapter path/to/pi.safetensors`. Neither the reference adapter
nor the mixed-source prompts are public. [Run a demo](../README.md#train-and-fine-tune)
using only the public backbone and examples.

```bash
python -m rwkv_decision.evaluation lite --data data/unified_text_lite_v1.jsonl
python -m rwkv_decision.evaluation slots --data data/slots.jsonl
python -m rwkv_decision.evaluation order --data data/slots.jsonl
```

| Input | Availability | SHA-256 |
| :--- | :--- | :--- |
| `unified_text_lite_v1.jsonl` | Mixed-source text, not bundled | `c8ac7a51ad73d80ead804616551d970c39b3fd1abd7b0d1f6d33e4f1c8d91710` |
| `slots.jsonl` | Mixed-source text, not bundled | `8bca0963ead176357f3b33156502b4f698fa8513bccac3d63a30545247abb407` |
| `typed.jsonl` | [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/267985c06b65aaebae17b65a277b276fb58a80ab), Choice only | `1b79090fb89018c83a0a44028ca5ddc052e80612728fa1388a5a52a64903c88d` |
| `retrieval.jsonl` | Rebuild from four public sources | `d515f2b764f1af781891bcbdabd2c29fd5d21996373a860a1531fe82048991a2` |

## Offline audit

`python -m rwkv_decision.evaluation replay` recomputes the reported scores without
weights or raw examples. Lite records use integer group and class codes, the predicted
class and confidence, plus the positive probability or rounded expectation where
applicable. The position records store the reference index, aligned picks and every
aligned probability vector. The `slots` and `order` records match exactly after
alignment. Retrieval records retain the source, binary labels and eight scalar scores.
No text reconstruction is required to audit the leaderboard. These records cannot
be used to run a new model on the original prompts.
