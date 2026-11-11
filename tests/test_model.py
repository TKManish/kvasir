import torch

from kvasir.model.llama import MiniLlama


def test_test_setup_is_sensitive(hf_model, token_ids):
    """Guard: if logits are nearly constant, matching HF would prove nothing."""
    with torch.no_grad():
        logits = hf_model(token_ids).logits
    assert logits.std() > 0.5


def test_logits_match_hf(hf_model, token_ids):
    mine = MiniLlama.from_hf(hf_model)
    with torch.no_grad():
        expected = hf_model(token_ids).logits
        actual = mine(token_ids)
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4), (
        f"max abs diff {(actual - expected).abs().max().item():.3e}"
    )


def test_hidden_states_match_layer_by_layer(hf_model, token_ids):
    """Tells you WHICH layer first diverges, which is what you need when debugging."""
    mine = MiniLlama.from_hf(hf_model)
    with torch.no_grad():
        expected = hf_model(token_ids, output_hidden_states=True).hidden_states
        _, actual = mine(token_ids, return_hidden_states=True)
    assert len(actual) == len(expected)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert torch.allclose(a, e, atol=1e-4, rtol=1e-4), (
            f"hidden state {i} differs (0=embeddings, last=after final norm); "
            f"max abs diff {(a - e).abs().max().item():.3e}"
        )


def test_causality_future_tokens_do_not_change_past_logits(hf_model, token_ids):
    mine = MiniLlama.from_hf(hf_model)
    altered = token_ids.clone()
    altered[:, -1] = (altered[:, -1] + 1) % 128
    with torch.no_grad():
        a = mine(token_ids)
        b = mine(altered)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-3)


def test_batching_does_not_mix_sequences(hf_model, token_ids):
    mine = MiniLlama.from_hf(hf_model)
    with torch.no_grad():
        together = mine(token_ids)
        alone = mine(token_ids[1:2])
    assert torch.allclose(together[1:2], alone, atol=1e-5)
