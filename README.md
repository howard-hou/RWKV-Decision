# RWKV-Decision

**RWKV-7 V2-H1-PI-64k** scores text decisions without generating an answer token by token.
It reads a document once, then scores each candidate from the same frozen RWKV-7 G1l 1.5B
state. You can choose an option, estimate a yes/no probability, score an ordered rubric,
or rank passages.

For multiple choice, **PI** means position-invariant: presentation keys such as `A` and
`B` stay outside the scoring prompt. Move the winning answer to another key and the
model can return the new key without changing its opinion about the answer.

![Kyoto moves from A to C to B with 99.87% probability. No answer flips in 320 held-out questions.](results/figures/position.svg)

## Final results

| Evaluation | RWKV-7 V2-H1-PI-64k | What was measured |
| :--- | ---: | :--- |
| Lite | **61.00%** | 2,363 / 3,874 labeled questions; 95% CI 58.99-62.79%; ECE 0.0401 |
| Position bias: fixed IDs | **0 / 320 flips** | 1,371 cyclic presentations; no change in aligned probabilities |
| Position bias: whole pairs | **0 / 320 flips** | Same questions, moving keys together with descriptions |
| Typed Decisions | **0 / 600 flips** | Whole-pair rotations of named Choice options |
| Retrieval | **80.8% Recall@3** | All supporting passages in the top three; 1,000 groups, four sources |

Measured on Apple M4 Pro, PyTorch 2.8.0 MPS. Stability and correctness are different:
the model got 206 of the 320 fixed-ID questions right at every rotation.
Retrieval fell 0.2 percentage points short of the 81.0% target.

[Final leaderboard](results/leaderboard.md) | [Report, protocol and limits](results/README.md)

## Install

Use Python 3.12 for the pinned PyTorch environment below. The package requires Python
3.11 or newer. Run the commands from the checkout.

```bash
git clone https://github.com/howard-hou/RWKV-Decision.git
cd RWKV-Decision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.8.0" -e ".[dev,data]"
python -m pytest -q
```

For inference alone, `python -m pip install .` is sufficient on CPU and Apple Silicon.
For NVIDIA GPUs, install a CUDA-enabled PyTorch build, a matching CUDA toolkit with
`nvcc`, a C++ compiler, and `python -m pip install -e ".[cuda]"`. The first CUDA call
builds a local BF16 kernel. Use a BF16-capable GPU. CPU uses the slower FP32 reference
and needs more memory. Tests and leaderboard replay need neither weights nor a GPU.

## Get the weights

```bash
python -m rwkv_decision.download
```

This verifies SHA-256 before installing files in `weights/`. Existing verified files are
reused. To download manually, keep the original filenames:

| File | Purpose | Source |
| :--- | :--- | :--- |
| `rwkv7-g1l-1.5b-20261031-ctx34304.pth` | Frozen backbone, 2.8 GiB | [BlinkDL, pinned revision](https://huggingface.co/BlinkDL/rwkv7-g1/resolve/c4a3198d18e5238a66e37974ffd828cfa18a9c62/rwkv7-g1l-1.5b-20261031-ctx34304.pth) |
| `rwkv7-v2-h1-pi-64k.safetensors` | Complete decision adapter including PI, 27 MiB | [Release v1.0.0](https://github.com/howard-hou/RWKV-Decision/releases/download/v1.0.0/rwkv7-v2-h1-pi-64k.safetensors) |
| `ds08-init.safetensors` | Training initializer only, 27 MiB | [Release v1.0.0](https://github.com/howard-hou/RWKV-Decision/releases/download/v1.0.0/ds08-init.safetensors) |

The 7,084,033-parameter adapter is not a standalone language model. `64k` names the
training budget, not a 64k-token context window. [File digests](rwkv_decision/files.py)
are pinned in the package.

## Make a decision

```python
from rwkv_decision import DecisionModel

model = DecisionModel.from_pretrained()  # CUDA, MPS, then CPU; or set device="cpu"
state = "The parcel was collected in Lisbon, went through Paris and was delivered to Kyoto."
doc = model.prefill(state)
cities = ["Kyoto", "Lisbon", "Paris"]

for i in range(3):
    options = dict(zip("ABC", cities[i:] + cities[:i]))
    answer = model.predict_from_state(doc, {
        "destination": {
            "type": "choice",
            "instructions": "Which city was the final destination?",
            "criteria": options,
        }
    })["destination"]
    key = answer["choice"]
    print(key, options[key], round(answer["confidence"], 4))
```

```text
A Kyoto 0.9987
C Kyoto 0.9987
B Kyoto 0.9987
```

The numbers above are from MPS. Other devices can differ slightly. For explicit paths,
use `DecisionModel.from_pretrained(backbone=..., adapter=..., device="mps")`.

```python
answers = model.predict(state, {
    "visited": {"type": "noul", "instructions": "Did the parcel pass through Paris?"},
    "progress": {
        "type": "score",
        "instructions": "Rate the delivery progress.",
        "criteria": ["Not collected", "In transit", "Delivered"],
    },
})
print(answers["visited"]["noul"])         # probability of yes
print(answers["progress"]["score"])      # expected zero-based level
print(answers["progress"]["probabilities"])

scores = model.score_passages([
    ("Where was the parcel delivered?", state),
    ("Where was the parcel delivered?", "The museum opens at nine."),
])
print(scores)  # raw relevance, input order, higher is better
```

Use distinct descriptions and presentation keys such as `A/B`, `o0/o1`, or
`option_1/option_2`. Semantic keys such as `billing` remain in the prompt. Do not
put position references inside the document or descriptions. Rubric levels are ordered,
not interchangeable. See [the exact scope of PI](results/README.md#what-pi-covers).

## Reproduce the evaluations

**Rescore the full release without weights.** The numeric records contain no document
text, user prompts, case IDs or original Choice labels. This recomputes metrics, not
forward passes.

```bash
python -m rwkv_decision.evaluation replay
python -m rwkv_decision.evaluation replay --markdown
```

**Run live smoke tests** after downloading the two inference files:

```bash
python -m rwkv_decision.evaluation lite --data examples/decisions.jsonl
python -m rwkv_decision.evaluation slots --data examples/decisions.jsonl
python -m rwkv_decision.evaluation order --data examples/decisions.jsonl
python -m rwkv_decision.evaluation retrieval --data examples/retrieval.jsonl
```

**Rebuild two complete public splits** with the `data` extra. The preparation commands
verify the pinned upstream files. Review dataset terms before downloading. The retrieval
builder downloads about 689 MB and selects eight passages per query using the published
[row index](results/records/retrieval_index.jsonl).

```bash
python -m rwkv_decision.evaluation.typed
python -m rwkv_decision.evaluation order --data data/typed.jsonl --device mps
python -m rwkv_decision.evaluation.prepare_retrieval
python -m rwkv_decision.evaluation retrieval --data data/retrieval.jsonl --device mps
```

Omit `--device mps` for automatic device selection. Add `--limit 4` for a short run,
or `--save runs/scores.jsonl` to write a new scoring file. See the
[report](results/README.md#live-inputs) for the Lite and held-out position input
formats and checksums. The mixed-source text for those two splits is not redistributed.

## Train and fine-tune

The following end-to-end smoke run uses the four small synthetic batches, not the
benchmark data. It updates the shared adapter, fits a new PI head and reloads the result.

```bash
python -m rwkv_decision.download --training
python -m rwkv_decision.training.ds08 --device cpu \
  --data examples/ds08.jsonl --out runs/demo
python -m rwkv_decision.training.pi --device cpu \
  --base runs/demo/adapter.safetensors --train examples/pi_train.jsonl \
  --validation examples/pi_validation.jsonl --out runs/demo/pi.safetensors
python -m rwkv_decision.evaluation slots --device cpu \
  --adapter runs/demo/pi.safetensors --data examples/decisions.jsonl
```

For the full recipe, use the [DS08 and PI training guide](rwkv_decision/training/README.md).
It covers the 15,535-step schedule, resumable training, the 1,536/384 PI split, and
how to refit only the PI head from the release. Exact retraining requires the original
licensed examples; the raw mixed training corpus is not part of the release.

## License

Code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for RWKV-LM attribution and local
changes. The [backbone](https://huggingface.co/BlinkDL/rwkv7-g1) and third-party datasets
retain their respective terms.
