import pytest
import torch

from rwkv_decision.adapter import Adapter
from rwkv_decision.backbone import RWKV7


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny():
    """A two-layer, one-head RWKV with nonzero updates in all six projections."""
    torch.manual_seed(17)
    weights = {"emb.weight": torch.randn(256, 64)}
    norms = ["ln_out"]
    for layer in range(2):
        prefix = f"blocks.{layer}."
        norms.extend(prefix + name for name in ("ln1", "ln2", "att.ln_x"))
        for key in ("att.k_k", "att.k_a", "ffn.x_k", *["att.x_" + c for c in "rwkvag"]):
            weights[prefix + key] = torch.rand(1, 1, 64)
        weights[prefix + "att.r_k"] = torch.randn(1, 64) * 0.05
        for name in ("receptance", "key", "value", "output"):
            weights[prefix + f"att.{name}.weight"] = torch.randn(64, 64) * 0.05
        for name in "wavg":
            weights[prefix + f"att.{name}0"] = torch.randn(1, 1, 64)
            weights[prefix + f"att.{name}1"] = torch.randn(64, 8) * 0.1
            weights[prefix + f"att.{name}2"] = torch.randn(8, 64) * 0.1
        weights[prefix + "ffn.key.weight"] = torch.randn(256, 64) * 0.05
        weights[prefix + "ffn.value.weight"] = torch.randn(64, 256) * 0.05
    for name in [*norms, "blocks.0.ln0"]:
        weights[name + ".weight"] = torch.ones(64)
        weights[name + ".bias"] = torch.zeros(64)
    adapter = Adapter(layers=2, width=64, with_pi=True)
    with torch.no_grad():
        for name, p in adapter.tail.named_parameters():
            if name.endswith("up"):
                p.normal_(std=0.02)
    return RWKV7(weights, "cpu"), adapter
