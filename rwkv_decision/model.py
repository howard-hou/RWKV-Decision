"""Public inference interface for RWKV-7 V2-H1-PI-64k."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import rwkv
import torch
from rwkv.rwkv_tokenizer import TRIE_TOKENIZER

from .adapter import Adapter
from .backbone import RWKV7, Document, groups
from .files import ADAPTER, BACKBONE, sha256
from .prompts import Branches, branches, document_text, rank_prompt


def tokenizer() -> TRIE_TOKENIZER:
    vocab = Path(rwkv.__file__).with_name("rwkv_vocab_v20230424.txt")
    if sha256(vocab) != "8324476023347dec2964625ccb2075c864d250a9c6d9a74f36daba628de8c008":
        raise ValueError("Unexpected RWKV vocabulary; install rwkv==0.8.32")
    return TRIE_TOKENIZER(str(vocab))


def select_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class DecisionModel:
    """Predict multiple independent decisions from one document, without generation."""

    def __init__(self, network: RWKV7, adapter: Adapter, tok: TRIE_TOKENIZER):
        self.network = network
        self.adapter = adapter.eval().requires_grad_(False)
        self.tok = tok

    @classmethod
    def from_pretrained(
        cls,
        backbone: str | Path = BACKBONE,
        adapter: str | Path = ADAPTER,
        *,
        device: str = "auto",
    ) -> "DecisionModel":
        """Load local files. Run `python -m rwkv_decision.download` to fetch them first."""
        device = select_device(device)
        weights = Adapter.load(Path(adapter), with_pi=True).to(device)
        return cls(RWKV7.load(Path(backbone), device), weights, tokenizer())

    def prefill(self, state: str | dict) -> Document:
        """Return a reusable prefix for this model. Do not mutate its tensors."""
        return self.network.prefill(self.tok.encode(document_text(state)))

    @torch.no_grad()
    def branch_features(
        self, document: Document, prompts: list[str]
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        """Yield prompt indices and final hidden states, packed by token length."""
        rows = [self.tok.encode(prompt) for prompt in prompts]
        for indices in groups(rows):
            hidden = self.network.features(
                [rows[i] for i in indices], self.adapter, document=document
            )
            yield indices, hidden

    def _scores(self, document: Document, prompts: list[str], slot: bool) -> list[float]:
        unique = list(dict.fromkeys(prompts)) if slot else prompts
        scores = [0.0] * len(unique)
        for indices, hidden in self.branch_features(document, unique):
            values = self.adapter(hidden, slot=slot).tolist()
            for i, value in zip(indices, values, strict=True):
                scores[i] = value
        if not slot:
            return scores
        by_prompt = dict(zip(unique, scores, strict=True))
        return [by_prompt[p] for p in prompts]

    def predict(self, state: str | dict, questions: dict[str, dict]) -> dict[str, dict]:
        """Answer a mapping of named Choice, Noul and Score questions."""
        return self.predict_from_state(self.prefill(state), questions)

    def predict_from_state(self, document: Document, questions: dict[str, dict]) -> dict[str, dict]:
        if not questions:
            raise ValueError("At least one question is required")
        grouped: dict[str, list[tuple[str, Branches]]] = defaultdict(list)
        for name in sorted(questions):
            plan = branches(questions[name])
            grouped[plan.kind].append((name, plan))

        answers = {}
        for kind, items in grouped.items():
            prompts = [p for _, plan in items for p in plan.prompts]
            scores = self._scores(document, prompts, slot=kind == "slot")
            offset = 0
            for name, plan in items:
                end = offset + len(plan.prompts)
                answer = plan.answer(scores[offset:end])
                if answer["type"] == "choice":
                    probs = answer["probabilities"]
                    answer["probabilities"] = {k: probs[k] for k in questions[name]["criteria"]}
                answers[name] = answer
                offset = end
        return {name: answers[name] for name in questions}

    @torch.no_grad()
    def score_passages(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return raw relevance scores for (query, passage) pairs in input order."""
        rows, starts = [], []
        for query, passage in pairs:
            prefix = self.tok.encode(document_text(passage))
            rows.append(prefix + self.tok.encode(rank_prompt(query)))
            starts.append(len(prefix))
        scores = [0.0] * len(rows)
        for indices in groups(rows):
            hidden = self.network.features(
                [rows[i] for i in indices], self.adapter, starts=[starts[i] for i in indices]
            )
            for i, value in zip(indices, self.adapter(hidden).tolist(), strict=True):
                scores[i] = value
        return scores
