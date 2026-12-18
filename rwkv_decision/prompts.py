"""The decision wire format. Labels never enter the rendered model input."""

import json
import math
import re
from dataclasses import dataclass

TEMPERATURE = 0.25
_SLOT = re.compile(
    r"[a-z]|(?:opt(?:ion)?|choice)[ _-]?[a-z]|(?:(?:o|opt(?:ion)?|choice|candidate|response|answer)[ _-]?)?\d+",
    re.I | re.ASCII,
)


def document_text(state: str | dict) -> str:
    if isinstance(state, dict):
        return json.dumps(state, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if not isinstance(state, str) or not state.strip():
        raise ValueError("state must be non-empty text or a JSON object")
    return state


def indexed(options: dict[str, str]) -> bool:
    """Keep keys that convey meaning or are the only available answers."""
    return all(_SLOT.fullmatch(k) and v.strip() for k, v in options.items()) and any(
        v.strip() != "None" for v in options.values()
    )


@dataclass(frozen=True)
class Branches:
    kind: str
    keys: list[str]
    prompts: list[str]

    def answer(self, scores: list[float]) -> dict:
        if len(scores) != len(self.keys) or not all(map(math.isfinite, scores)):
            raise ValueError("Expected one finite score per candidate")
        peak = max(scores)
        weights = [math.exp((s - peak) / TEMPERATURE) for s in scores]
        total = sum(weights)
        probs = {k: w / total for k, w in zip(self.keys, weights, strict=True)}
        if self.kind == "noul":
            p = probs["true"]
            return {"type": "noul", "noul": p, "confidence": max(p, 1 - p)}
        result = {"probabilities": probs, "confidence": max(probs.values())}
        if self.kind == "score":
            return {"type": "score", "score": sum(int(k) * p for k, p in probs.items()), **result}
        return {"type": "choice", "choice": max(probs, key=probs.__getitem__), **result}


def _binary_options(criteria: dict | None) -> list[str]:
    if criteria is None:
        return ["No", "Yes"]
    if (
        not isinstance(criteria, dict)
        or not criteria.keys() <= {"false", "true"}
        or not all(isinstance(v, str) for v in criteria.values())
    ):
        raise ValueError("Noul criteria must use 'false' and 'true' keys")
    lines = []
    for key, word in (("false", "No"), ("true", "Yes")):
        desc = criteria.get(key, "").strip()
        lines.append(f"{word}: {desc}" if desc.lower() not in ("", key, word.lower()) else word)
    return lines


def branches(question: dict, *, pi: bool = True, initial_template: bool = False) -> Branches:
    kind = question["type"]
    text = question["instructions"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected non-empty text instructions")
    criteria = question.get("criteria")
    if kind == "choice":
        if (
            not isinstance(criteria, dict)
            or len(criteria) < 2
            or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in criteria.items())
        ):
            raise ValueError("Choice needs at least two string keys and descriptions")
        # Content order fixes packing, floating-point reduction order and exact ties.
        keys = sorted(criteria, key=lambda k: (criteria[k].strip(), k)) if pi else list(criteria)
        if pi and indexed(criteria):
            kind = "slot"
        options = []
        for key in keys:
            desc = criteria[key].strip()
            if kind == "slot":
                options.append(desc)
            else:
                options.append(f"{key}: {desc}" if desc and desc != key else key)
    elif kind == "noul":
        keys = ["false", "true"]
        options = _binary_options(criteria)
    elif kind == "score":
        if (
            not isinstance(criteria, list)
            or len(criteria) < 2
            or not all(isinstance(v, str) and v.strip() for v in criteria)
        ):
            raise ValueError("Score needs at least two ordered level descriptions")
        keys = [str(i) for i in range(len(criteria))]
        options = [v.strip() for v in criteria]
    else:
        raise ValueError(f"Unknown question type: {kind!r}")

    prompts = []
    for i, option in enumerate(options):
        if kind == "score":
            label = f"Rubric level {i}" if initial_template else f"Level {i}"
            check = "Does this level apply?"
        else:
            label = "Candidate option" if initial_template else "Option"
            check = "Is this option correct?"
        if initial_template:
            check = "Does this passage contain supporting evidence?"
        prompts.append(f"\nQuestion: {text}\n{label}: {option}\n{check}\n")
    return Branches(kind, keys, prompts)


def rank_prompt(query: str, *, initial_template: bool = False) -> str:
    if not query.strip():
        raise ValueError("Empty retrieval query")
    if initial_template:
        return f"\nQuestion: {query}\nDoes this passage contain supporting evidence?\n"
    return f"\nQuery: {query}\nIs this passage relevant?\n"


def passages(row: dict) -> list[str]:
    docs = row["docs"]
    titles = row["titles"]
    return [
        (title + "\n" if row["src"] != "marco" else "") + doc
        for title, doc in zip(titles, docs, strict=True)
    ]
