import pytest
import torch
import torch.nn as nn

from kvasir.engine.generate import generate
from kvasir.model.llama import MiniLlama
from kvasir.quant.int8 import (
    QuantLinear,
    dequantize_per_channel,
    model_size_bytes,
    quantize_model,
    quantize_per_channel,
    quantized_copy,
)
from kvasir.quant.metrics import compare_logits, greedy_agreement


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def test_quantized_weights_are_int8_in_the_symmetric_range():
    torch.manual_seed(0)
    q, scale = quantize_per_channel(torch.randn(24, 40) * 3)
    assert q.dtype == torch.int8
    assert q.min().item() >= -127 and q.max().item() <= 127
    assert (q.abs().amax(dim=1) == 127).all()
    assert scale.shape == (24,)


def test_rounding_error_is_at_most_half_a_quantization_step():
    torch.manual_seed(1)
    weight = torch.randn(24, 40) * 2
    q, scale = quantize_per_channel(weight)
    error = (dequantize_per_channel(q, scale) - weight).abs()
    assert (error <= scale.unsqueeze(1) / 2 + 1e-6).all()


def test_each_output_row_gets_its_own_scale():
    weight = torch.zeros(2, 16)
    weight[0] = torch.linspace(-100, 100, 16)
    weight[1] = torch.linspace(-0.01, 0.01, 16)
    q, scale = quantize_per_channel(weight)
    assert scale[1] < scale[0] / 1000
    assert (q[1] != 0).any()
    error = (dequantize_per_channel(q, scale) - weight).abs()
    assert (error[1] <= scale[1] / 2 + 1e-9).all()


def test_all_zero_row_stays_zero_and_has_no_nan():
    weight = torch.randn(3, 8)
    weight[1] = 0
    q, scale = quantize_per_channel(weight)
    assert torch.isfinite(scale).all()
    assert (q[1] == 0).all()
    assert torch.isfinite(dequantize_per_channel(q, scale)).all()


def test_quant_linear_equals_matmul_with_the_dequantized_weight():
    torch.manual_seed(2)
    linear = nn.Linear(40, 24, bias=False)
    quant = QuantLinear.from_linear(linear)
    x = torch.randn(3, 5, 40)
    q, scale = quantize_per_channel(linear.weight.detach())
    expected = x @ dequantize_per_channel(q, scale).T
    assert torch.allclose(quant(x), expected, atol=1e-4, rtol=1e-4)


def test_quant_linear_is_close_to_the_float_linear():
    torch.manual_seed(3)
    linear = nn.Linear(64, 48, bias=False)
    quant = QuantLinear.from_linear(linear)
    x = torch.randn(4, 64)
    relative = (quant(x) - linear(x)).norm() / linear(x).norm()
    assert relative < 0.02


def test_bias_is_preserved():
    torch.manual_seed(4)
    linear = nn.Linear(16, 8, bias=True)
    with torch.no_grad():
        linear.bias.copy_(torch.randn(8) * 5)
    quant = QuantLinear.from_linear(linear)
    x = torch.randn(2, 16)
    assert torch.allclose(quant(x), linear(x), atol=0.1)
    assert torch.allclose(quant(torch.zeros(1, 16)), linear.bias.unsqueeze(0), atol=1e-6)


def test_quantize_model_replaces_every_projection_but_not_lm_head(model):
    clone = quantized_copy(model)
    layers = len(clone.model.layers)
    assert sum(isinstance(m, QuantLinear) for m in clone.modules()) == 7 * layers
    assert isinstance(clone.lm_head, nn.Linear)


def test_lm_head_is_quantized_only_when_asked(model):
    clone = quantized_copy(model, include_lm_head=True)
    assert isinstance(clone.lm_head, QuantLinear)
    assert sum(isinstance(m, QuantLinear) for m in clone.modules()) == 7 * len(clone.model.layers) + 1


def test_quantized_copy_leaves_the_original_untouched(model):
    before = model_size_bytes(model)
    quantized_copy(model)
    assert not any(isinstance(m, QuantLinear) for m in model.modules())
    assert model_size_bytes(model) == before


def test_size_saving_matches_the_arithmetic_exactly(model):
    clone = quantized_copy(model)
    saved = 0
    for module in clone.modules():
        if isinstance(module, QuantLinear):
            weights = module.out_features * module.in_features
            saved += weights * 4 - (weights + module.out_features * 4)
    assert model_size_bytes(model) - model_size_bytes(clone) == saved


def test_quantize_model_returns_the_number_of_replaced_layers(model):
    clone = quantized_copy(model)
    fresh = MiniLlama(model.cfg)
    assert quantize_model(fresh) == 7 * model.cfg.num_layers


def test_quantized_logits_stay_close_to_float_logits(model, token_ids):
    clone = quantized_copy(model)
    with torch.no_grad():
        metrics = compare_logits(model(token_ids), clone(token_ids))
    assert metrics["relative_error"] < 0.07
    assert metrics["top1_agreement"] >= 0.9
    assert metrics["kl_divergence"] < 0.02


def test_compare_logits_of_identical_tensors_is_perfect():
    logits = torch.randn(2, 5, 30)
    metrics = compare_logits(logits, logits.clone())
    assert metrics["relative_error"] == 0
    assert metrics["top1_agreement"] == 1
    assert abs(metrics["kl_divergence"]) < 1e-6


def test_compare_logits_notices_a_large_difference():
    reference = torch.randn(2, 5, 30)
    shuffled = reference.flip(-1)
    metrics = compare_logits(reference, shuffled)
    assert metrics["relative_error"] > 0.5
    assert metrics["top1_agreement"] < 0.5
    assert metrics["kl_divergence"] > 0.1


def test_greedy_agreement_of_a_model_with_itself_is_one(model, token_ids):
    result = greedy_agreement(model, model, token_ids[:, :6], 8)
    assert result["token_match"] == 1.0
    assert result["mean_tokens_before_divergence"] == 8


def test_cached_generation_works_with_the_quantized_model(model, token_ids):
    clone = quantized_copy(model)
    prompt = token_ids[:, :6]
    assert torch.equal(generate(clone, prompt, 8, use_cache=True), generate(clone, prompt, 8, use_cache=False))


def test_dequantize_is_correct_for_a_square_weight_matrix():
    torch.manual_seed(5)
    weight = torch.randn(16, 16)
    weight[0] *= 50
    q, scale = quantize_per_channel(weight)
    error = (dequantize_per_channel(q, scale) - weight).abs()
    assert (error <= scale.unsqueeze(1) / 2 + 1e-6).all()


def test_zero_row_gets_a_strictly_positive_scale():
    weight = torch.randn(4, 8)
    weight[2] = 0
    _, scale = quantize_per_channel(weight)
    assert (scale > 0).all()


def test_tied_weights_are_counted_once_in_the_model_size(model):
    import dataclasses

    untied = MiniLlama(dataclasses.replace(model.cfg, tie_word_embeddings=False))
    tied = MiniLlama(dataclasses.replace(model.cfg, tie_word_embeddings=True))
    assert model_size_bytes(untied) - model_size_bytes(tied) == model.cfg.vocab_size * model.cfg.hidden_size * 4


def test_kl_divergence_goes_from_the_reference_to_the_candidate():
    reference_probs = torch.tensor([[0.97, 0.01, 0.01, 0.01]])
    candidate_probs = torch.full((1, 4), 0.25)
    expected = (reference_probs * (reference_probs.log() - candidate_probs.log())).sum().item()
    result = compare_logits(reference_probs.log(), candidate_probs.log())["kl_divergence"]
    assert result == pytest.approx(expected, rel=1e-4)
