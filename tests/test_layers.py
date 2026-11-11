import math

import pytest
import torch
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

from kvasir.model.layers import MLP, RMSNorm, apply_rope, precompute_rope


def test_rmsnorm_matches_formula_and_hf():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 32) * 3
    mine = RMSNorm(32, 1e-5)
    with torch.no_grad():
        mine.weight.copy_(torch.randn(32))
    hf = LlamaRMSNorm(32, eps=1e-5)
    hf.weight.data.copy_(mine.weight.data)

    expected = mine.weight * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    assert torch.allclose(mine(x), expected, atol=1e-5)
    assert torch.allclose(mine(x), hf(x), atol=1e-5)


def test_mlp_matches_hf(hf_model):
    hf_mlp: LlamaMLP = hf_model.model.layers[0].mlp
    mine = MLP(_cfg(hf_model))
    mine.load_state_dict(hf_mlp.state_dict())
    x = torch.randn(2, 7, hf_model.config.hidden_size)
    assert torch.allclose(mine(x), hf_mlp(x), atol=1e-5)


def _cfg(hf_model):
    from kvasir.config import ModelConfig

    return ModelConfig.from_hf(hf_model.config)


# ---- RoPE: properties that must hold no matter how you implement it ---------------------------

D = 16


def _rope_inputs(T=10):
    cos, sin = precompute_rope(D, 64, 10000.0)
    positions = torch.arange(T).unsqueeze(0)
    return cos, sin, positions


def test_rope_position_zero_is_identity():
    cos, sin, _ = _rope_inputs()
    x = torch.randn(1, 2, 1, D)
    out = apply_rope(x, cos, sin, torch.zeros(1, 1, dtype=torch.long))
    assert torch.allclose(out, x, atol=1e-6)


def test_rope_preserves_vector_norm():
    cos, sin, positions = _rope_inputs()
    x = torch.randn(1, 2, 10, D)
    out = apply_rope(x, cos, sin, positions)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_attention_score_depends_only_on_relative_distance():
    """The whole point of RoPE: <rot(q, m), rot(k, n)> is a function of (m - n) only."""
    cos, sin, _ = _rope_inputs()
    q = torch.randn(1, 1, 1, D)
    k = torch.randn(1, 1, 1, D)

    def score(m, n):
        qm = apply_rope(q, cos, sin, torch.tensor([[m]]))
        kn = apply_rope(k, cos, sin, torch.tensor([[n]]))
        return (qm * kn).sum().item()

    assert math.isclose(score(5, 2), score(13, 10), rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(score(7, 7), score(0, 0), rel_tol=1e-4, abs_tol=1e-4)
    assert not math.isclose(score(5, 2), score(5, 3), rel_tol=1e-3, abs_tol=1e-3)
