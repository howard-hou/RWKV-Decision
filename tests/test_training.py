import json

import pytest
import torch
from torch.nn import functional as F

from rwkv_decision.training.ds08 import Example, backward
from rwkv_decision.training.losses import decision_loss, distribution, rank_loss
from rwkv_decision.training.pi import fit, load_splits, objective


def test_soft_labels_follow_content_and_fractional_levels_interpolate():
    q = {"type": "choice", "target_distribution": {"A": 0.75, "B": 0.25}}
    assert distribution(q, ["B", "A", "C"]).tolist() == [0.25, 0.75, 0]
    target = distribution({"type": "score", "target": 1.25}, ["0", "1", "2"])
    assert target.tolist() == [0, 0.75, 0.25]
    with pytest.raises(ValueError, match="sum to one"):
        distribution({"target_distribution": {"A": 0.5}}, ["A", "B"])


def test_score_penalizes_more_distant_errors():
    truth = torch.tensor([1.0, 0.0, 0.0])
    near = torch.tensor([0.0, 1.0, 0.0])
    far = torch.tensor([0.0, 0.0, 1.0])
    assert decision_loss(near, truth, "score") < decision_loss(far, truth, "score")


def test_rank_positives_do_not_compete_with_each_other():
    z = torch.tensor([[0.5, 0.1, -0.2]], requires_grad=True)
    loss = rank_loss(z, torch.tensor([[1, 1, 0]]))
    expected = F.softplus((z[0, 2] - z[0, :2]) / 0.25).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert (z.grad[0, :2] < 0).all() and z.grad[0, 2] > 0


@pytest.mark.parametrize("channel", ["choice", "rank"])
def test_tight_token_budget_preserves_loss_and_gradients(tiny, channel):
    net, adapter = tiny
    examples = [
        Example([[1, 2], [1, 5, 3], [1, 7, 8, 4]], [1] * 3, torch.tensor([0.0, 0.0, 1.0])),
        Example([[8, 1, 5], [8, 1, 4], [8, 1, 6]], [2] * 3, torch.tensor([1.0, 0.0, 0.0])),
    ]
    full = backward(net, adapter, examples, channel, 128)
    expected = {k: p.grad.clone() for k, p in adapter.named_parameters() if p.grad is not None}
    assert expected["tail.ffn_key_down"].norm() > 0 and expected["token.weight"].norm() > 0
    adapter.zero_grad(set_to_none=True)
    split = backward(net, adapter, examples, channel, 5)
    assert split == pytest.approx(full, abs=1e-5)
    for name, p in adapter.named_parameters():
        if name in expected:
            torch.testing.assert_close(p.grad, expected[name], rtol=2e-4, atol=2e-5)


def test_pi_fit_masks_padding_and_accepts_soft_targets():
    x = torch.tensor([[[1], [-1], [100]], [[0], [1], [-1]]], dtype=torch.float64)
    y = torch.tensor([[0.9, 0.1, 0], [0, 1, 0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    data = x, y, mask
    prior = torch.zeros(1, dtype=torch.float64)
    weight, metrics = fit(prior, data, data)
    assert metrics["val_ce"] < objective(prior, data)
    assert weight.item() > 0
    x[0, 2] = -100
    assert objective(weight.double(), data).item() == metrics["val_ce"]


def test_pi_splits_reject_reordered_duplicate_state(tmp_path):
    train = tmp_path / "train.jsonl"
    valid = tmp_path / "valid.jsonl"
    train.write_text(json.dumps({"state": {"a": 1, "b": 2}}))
    valid.write_text(json.dumps({"state": {"b": 2, "a": 1}}))
    with pytest.raises(ValueError, match="Repeated document"):
        load_splits(train, valid)
