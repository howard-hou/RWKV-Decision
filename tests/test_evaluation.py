from pathlib import Path

import pytest

from rwkv_decision.evaluation import lite, position, retrieval
from rwkv_decision.evaluation.board import leaderboard, replay


class AlwaysA:
    """Key bias appears under fixed IDs but not when whole pairs move."""

    def prefill(self, state):
        return state

    def predict_from_state(self, document, questions):
        return {"q": {"choice": "A", "probabilities": {"A": 0.8, "B": 0.2}}}


def test_probes_distinguish_pair_order_from_slot_bias():
    q = {"type": "choice", "instructions": "Pick.", "criteria": {"A": "a", "B": "b"}, "target": "A"}
    case = {"state": "a", "questions": {"q": q}}
    pairs = position.summarize(list(position.probe(AlwaysA(), case, slots=False)))
    slots = position.summarize(list(position.probe(AlwaysA(), case, slots=True)))
    assert pairs["flips"] == pairs["varying_distributions"] == 0
    assert slots["flips"] == 1 and slots["all_shifts_correct"] == 0
    assert slots["mean_tvd"] == pytest.approx(0.6)
    assert slots["mean_shift_accuracy"] == 0.5
    with pytest.raises(ValueError):
        position.rotate({**q, "criteria": {"A": "x", "B": "x"}}, 1, slots=True)


def test_lite_counts_missing_and_invalid_answers_but_not_abstention_probes():
    binary = {"type": "noul", "target": True}
    questions = {
        "ok": binary,
        "absent": binary,
        "bad": binary,
        "skip": {**binary, "abstention_expected": True},
    }
    cases = [{"case_id": "one", "group_id": "group", "questions": questions}]
    answers = {"ok": {"type": "noul", "noul": 0.5}, "bad": {"type": "noul", "noul": 2}}
    rows = list(lite.observations(cases, [{"case_id": "one", "answers": answers}]))
    result = lite.summarize(rows)
    assert result["n"] == 3 and result["invalid"] == 2
    assert result["accuracy"] == 1 / 3


def test_retrieval_requires_complete_evidence_and_weights_sources_equally():
    hit = {"source": "a", "labels": [1, 0, 1, 0], "scores": [4, 3, 2, 1]}
    partial = {**hit, "source": "b", "scores": [4, 3, 1, 2]}
    report = retrieval.summarize([hit, hit, partial, {**hit, "labels": [0, 0, 0, 0]}])
    assert report["n"] == 3
    assert report["recall_at_3"] == 0.5


def test_released_records_reproduce_the_leaderboard():
    results = Path(__file__).resolve().parents[1] / "results"
    scores = replay(results / "records")
    assert scores["lite"]["correct"] == 2363 and scores["lite"]["groups"] == 2242
    assert scores["slots"]["max_delta_p"] == 0
    assert scores["retrieval"]["recall_at_3"] == pytest.approx(0.808)
    assert leaderboard(scores) + "\n" == (results / "leaderboard.md").read_text()
