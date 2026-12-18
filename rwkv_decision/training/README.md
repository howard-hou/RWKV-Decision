# Training RWKV-7 V2-H1-PI-64k

The training interface takes normalized examples, not source-specific dataset loaders.
There are two optimizations. **DS08** learns one shared decision function. **PI** fits
one additional vector for indexed choices, with every DS08 parameter frozen.

Install the [package](../../README.md#install) and run `python -m rwkv_decision.download`
from the repository root. Use the CPU for the [four-batch smoke run](../../README.md#train-and-fine-tune).
Full DS08 training needs a BF16 CUDA GPU and the `cuda` extra. MPS supports inference
and PI feature extraction, not DS08 backpropagation.

## 1. Train the shared adapter

By default, DS08 initializes a fresh adapter with seed 17, zero-output LoRA updates
and identity feature normalization. Only the frozen backbone is downloaded separately.
To fine-tune an existing adapter, pass `--init path/to/adapter.safetensors`. Any PI head
is discarded, since changing the shared features invalidates that head.

```bash
python -m rwkv_decision.training.ds08 \
  --data data/batches.jsonl.gz --out runs/ds08 --device cuda
```

For the exact schedule, add `--reference`. This requires the original compressed
training shard and `weights/ds08-init.safetensors`, which are **not public**. It verifies
the shard, initializer and backbone by SHA-256. It never substitutes random weights.
For your own data, omit `--reference` to use the final prompt templates throughout.

Set `--micro-budget 1536` if memory is limited. `--max-steps N` stops at
absolute step N. To resume, repeat the same command with `--resume` and a higher limit
or no limit. Do not use a different shard, initializer or microbatch budget on resume.
The trainer writes `resume.pt` for the optimizer and `adapter.safetensors` for PI fitting.
Only resume checkpoints you created yourself.

### Batch format

Use UTF-8 JSONL or gzip-compressed JSONL. Each line is an optimizer step with consecutive
`step` numbers starting at 1, a single `channel`, and a non-empty `rows` list.
See [all four channels](../../examples/ds08.jsonl).

```json
{"step":1,"channel":"choice","rows":[{"state":"The cup is blue.","question":{"type":"choice","instructions":"Which color?","criteria":{"A":"Green","B":"Blue"},"target":"B"}}]}
```

| Channel | Supervision | Objective |
| :--- | :--- | :--- |
| `choice` | Option key | Cross-entropy over candidate branches |
| `noul` | Boolean | Cross-entropy over No and Yes prompts, in that order |
| `score` | Zero-based level, possibly fractional | Cross-entropy plus twice the mean squared CDF error over non-final levels |
| `rank` | Binary `y` vector, one label per `docs` entry | Multi-positive InfoNCE, averaged over positives then groups |

For the first three channels, `state` is a string or JSON object. `question` uses the
same fields as inference. A `target_distribution` can replace `target`; keys are option
IDs, `false`/`true`, or stringified level indices. Unspecified keys have zero mass.
Fractional scores split their mass between neighboring levels. Each question has equal
weight regardless of candidate count.

For `rank`, supply `src`, `q`, `titles`, `docs`, `y`. Keep the same number of passages
per group within a step. Prefix passages with their title and a newline except for
`marco`, where the title is ignored. Each positive competes with all negatives, never
with other positives. Groups without positives or negatives do not contribute.

### Reference recipe

- Frozen 24-layer G1l 1.5B, width 2,048. Rank 8, alpha 16 on TimeMix R/K/V/O and
  ChannelMix key/value in every layer. Updates begin at the prompt boundary, including
  the final learned decision token. No document tokens are adapted.
- 7,081,985 trainable parameters. Normalize the final hidden vector with the stored
  mean and scalar scale. All four objectives use temperature 0.25.
- Seed 17, AdamW, zero weight decay, gradient norm cap 1.0. Learning rates:
  head `3e-4`, token `1e-5`, LoRA `5e-5`. Linear warmup for 64 steps after initialization
  and the template switch. BF16 backbone and FP32 WKV accumulation on CUDA.
- Steps 1-1,864 use the initial prompt template and a 3,072-token microbatch budget.
  At step 1,865 switch to the final templates, reset AdamW and use 1,536 tokens.
  Steps 7,208-15,535 use 3,072 tokens without resetting the optimizer.
  The [renderer](../prompts.py) specifies the exact strings.
- The 15,535 batches account for 125,378,424 non-padding tokens under the shard's
  budget accounting. They contain 60,565 Choice, 159,355 Noul, 13,543 Score and 14,973
  Rank examples. These are training units, not counts of distinct documents. The shard
  contains 411 repeated Rank groups. `64k` is a budget label, not the number of rows.

## 2. Fit the position-invariant readout

```bash
python -m rwkv_decision.training.pi \
  --base runs/ds08/adapter.safetensors \
  --train data/fit.jsonl --validation data/validation.jsonl \
  --out runs/ds08/pi.safetensors
```

To **only refit the PI head**, pass an existing adapter as `--base`. The fitter
removes any previous PI tensor and starts from the shared readout. Omitting `--base`
requires the local reference PI-64k file. The output is a complete adapter that loads
directly with `DecisionModel.from_pretrained(adapter="runs/ds08/pi.safetensors")`.

Each line is a single `{"state": ..., "question": ...}` Choice example. Use distinct
descriptions and presentation IDs. If present, `split` must be `train` or `validation`
as appropriate. The loader rejects repeated documents within or between splits. Keep
all evaluation documents out of both files. Examples:
[train](../../examples/pi_train.jsonl) and [validation](../../examples/pi_validation.jsonl).

The reference fit uses 1,536 indexed Choice questions and 384 disjoint validation
questions, sampled across sources with 2-8 distinct descriptions per question. The
training data balances the displayed gold slot within each candidate count. Rendering
removes the presentation ID and sorts by content; the same permutation aligns soft
labels. All other decisions continue to use the shared readout.

The fitter caches normalized features and optimizes a 2,048-element weight vector on
CPU in FP64 using L-BFGS. It minimizes mean per-question cross-entropy plus
`0.5 * lambda * ||w - w_shared||^2`. Padding is excluded from each softmax. Validation
cross-entropy after FP32 rounding selects `lambda` from `0.1, 1, 10, 100, 1000`.
The reference fit selects **10** (validation CE **0.82531688**). A shared intercept
would cancel in the softmax, so there is no PI bias parameter.

## Input availability

These are checksums for holders of the frozen splits, not download links. The mixtures
combine multiple third-party datasets with different terms, including typed-decision,
classification, rubric and passage-ranking data. We do not redistribute the raw text.
The runnable examples exercise the same code but cannot reproduce a full training run.

| Input | SHA-256 |
| :--- | :--- |
| `batches.jsonl.gz` | `b8f5d95ec096d939f486eac72baa5e01c509fe046e99cdb3793271500a19bed6` |
| `fit.jsonl` | `665c75a7d25893b1f7e34b38ba9addd4741d316e894f8a495ac7e6093273e6bb` |
| `validation.jsonl` | `41c5956d03796a9a659b858ef22bc52ff275c17b982bed008dcb245f34725e59` |

Training on another backend need not produce identical bytes. Use the
[evaluation commands](../../README.md#reproduce-the-evaluations) with
`--adapter runs/ds08/pi.safetensors` to measure your own fit.
