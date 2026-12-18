# Final leaderboard

**RWKV-7 V2-H1-PI-64k** | G1l 1.5B | MPS, BF16 projections, FP32 recurrence

[Protocol and limitations](README.md) | [Scoring records](records/)

## Lite

| Split | Correct / labeled | Accuracy | ECE | Secondary metric |
| :--- | ---: | ---: | ---: | :--- |
| **All** | 2,363 / 3,874 | **61.00%** | 0.0401 | 95% CI [58.99%, 62.79%] |
| Choice | 1,469 / 2,422 | 60.65% | 0.0338 | Macro F1 0.5628 |
| Noul | 616 / 889 | 69.29% | 0.0753 | AUROC 0.7811 |
| Score | 278 / 563 | 49.38% | 0.0900 | QWK 0.6855 |

## Position bias

| Probe | Presentations | Flips / questions | Mean TVD | Correct at every shift |
| :--- | ---: | ---: | ---: | ---: |
| Fixed IDs | 1,371 | 0 / 320 | 0.00000 | 206 / 320 |
| Whole pairs | 1,371 | 0 / 320 | 0.00000 | 206 / 320 |
| Typed pairs | 2,600 | 0 / 600 | 0.00000 | 361 / 600 |

## Retrieval

| Source | Complete hits / groups | Recall@3 |
| :--- | ---: | ---: |
| SQuAD | 250 / 250 | 100.0% |
| MuSiQue | 182 / 250 | 72.8% |
| HotpotQA | 194 / 250 | 77.6% |
| MS MARCO | 182 / 250 | 72.8% |
| **Source macro** | 1,000 groups | **80.8%** |

Regenerate from the repository root: `python -m rwkv_decision.evaluation replay --markdown`.
