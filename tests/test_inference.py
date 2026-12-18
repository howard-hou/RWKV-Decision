from itertools import permutations

import pytest
import torch

from rwkv_decision import DecisionModel
from rwkv_decision.download import fetch
from rwkv_decision.files import sha256
from rwkv_decision.prompts import branches, indexed


class Bytes:
    @staticmethod
    def encode(text):
        return list(text.encode())


@torch.no_grad()
def test_cached_and_full_sequences_agree_without_modifying_prefix(tiny):
    net, adapter = tiny
    prefix = [3, 5, 9, 6]
    suffixes = [[2], [1, 2, 3], [8, 6]]
    state = net.prefill(prefix)
    snapshot = [t.clone() for layer in state for t in layer]
    full = net.features([prefix + s for s in suffixes], adapter, starts=[4, 4, 4])
    cached = net.features(suffixes, adapter, document=state)
    reverse = net.features(suffixes[::-1], adapter, document=state)
    torch.testing.assert_close(cached, full)
    torch.testing.assert_close(reverse.flip(0), full)
    for before, after in zip(snapshot, (t for layer in state for t in layer), strict=True):
        assert torch.equal(before, after)


def test_all_rotations_and_question_orders_preserve_content(tiny):
    model = DecisionModel(*tiny, Bytes())
    doc = model.prefill({"fruit": "apple"})
    reference = None
    for i, texts in enumerate(permutations(["pear", "apple", "lime"])):
        criteria = dict(zip("ABC", texts, strict=True))
        qs = {
            "fruit": {"type": "choice", "instructions": "Which fruit?", "criteria": criteria},
            "ripe": {"type": "noul", "instructions": "Ripe?"},
            "size": {"type": "score", "instructions": "Size?", "criteria": ["small", "large"]},
        }
        if i % 2:
            qs = dict(reversed(qs.items()))
        answers = model.predict_from_state(doc, qs)
        choice = answers.pop("fruit")
        by_text = {criteria[k]: p for k, p in choice["probabilities"].items()}
        aligned = criteria[choice["choice"]], by_text, answers
        if reference is None:
            reference = aligned
        assert aligned == reference
        assert list(choice["probabilities"]) == list(criteria)


def test_keys_and_equal_logits_do_not_default_to_first_position():
    q = {"type": "choice", "instructions": "Pick.", "criteria": {"A": "zzz", "B": "aaa"}}
    plan = branches(q)
    assert plan.kind == "slot" and plan.answer([0, 0])["choice"] == "B"
    assert not indexed({"13": "None", "15": "None"})
    assert indexed({"option_a": "None", "option_b": "Blue"})
    semantic = branches({**q, "criteria": {"billing": "Refund", "support": "Repair"}})
    assert semantic.kind == "choice" and any("billing: Refund" in p for p in semantic.prompts)
    with pytest.raises(ValueError):
        plan.answer([0, float("nan")])


def test_duplicate_descriptions_receive_equal_probabilities(tiny):
    model = DecisionModel(*tiny, Bytes())
    q = {"type": "choice", "instructions": "Where?", "criteria": {"B": "Rome", "A": " Rome "}}
    answer = model.predict("Rome.", {"city": q})["city"]
    assert answer["probabilities"] == {"A": 0.5, "B": 0.5}
    assert answer["choice"] == "A"


def test_download_never_installs_bad_bytes_or_overwrites_an_existing_file(tmp_path):
    src, dest = tmp_path / "source", tmp_path / "asset"
    src.write_bytes(b"known content")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(src.as_uri(), dest, "wrong")
    assert not dest.exists()
    fetch(src.as_uri(), dest, sha256(src))
    src.write_bytes(b"changed")
    with pytest.raises(ValueError, match="overwrite"):
        fetch(src.as_uri(), dest, sha256(src))
    assert dest.read_bytes() == b"known content"
