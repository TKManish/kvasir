import pytest
import torch

from kvasir.engine.sampling import sample_next_token, top_k_filter, top_p_filter


def test_temperature_zero_is_argmax():
    logits = torch.randn(4, 30)
    assert torch.equal(sample_next_token(logits, temperature=0), logits.argmax(dim=-1))


def test_top_k_one_is_argmax_even_at_high_temperature():
    torch.manual_seed(0)
    logits = torch.randn(6, 40)
    generator = torch.Generator().manual_seed(1)
    picked = sample_next_token(logits, temperature=5.0, top_k=1, generator=generator)
    assert torch.equal(picked, logits.argmax(dim=-1))


def test_top_k_filter_keeps_exactly_k_tokens():
    logits = torch.randn(3, 25)
    for k in (1, 3, 10):
        kept = torch.isfinite(top_k_filter(logits, k)).sum(dim=-1)
        assert torch.equal(kept, torch.full((3,), k))


def test_top_k_can_pick_every_one_of_the_k_tokens():
    logits = torch.full((4000, 12), -5.0)
    logits[:, 0] = 2.0
    logits[:, 1] = 1.9
    logits[:, 2] = 1.8
    generator = torch.Generator().manual_seed(2)
    picked = sample_next_token(logits, temperature=1.0, top_k=3, generator=generator)
    assert set(picked.tolist()) == {0, 1, 2}


def test_top_p_keeps_the_smallest_set_reaching_p():
    probs = torch.tensor([[0.05, 0.5, 0.1, 0.3, 0.05]])
    kept = torch.isfinite(top_p_filter(probs.log(), 0.7))
    assert kept.tolist() == [[False, True, False, True, False]]


def test_top_p_always_keeps_the_best_token():
    logits = torch.randn(5, 20)
    filtered = top_p_filter(logits, 1e-6)
    assert torch.isfinite(filtered).sum(dim=-1).tolist() == [1] * 5
    assert torch.equal(torch.isfinite(filtered).float().argmax(dim=-1), logits.argmax(dim=-1))


def test_top_p_of_one_keeps_everything():
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    assert torch.isfinite(top_p_filter(probs.log(), 1.0)).all()


def test_same_seed_gives_same_samples():
    logits = torch.randn(8, 50)
    a = sample_next_token(logits, 1.0, generator=torch.Generator().manual_seed(7))
    b = sample_next_token(logits, 1.0, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_samples_follow_the_tempered_softmax(temperature):
    base = torch.tensor([0.6, 0.3, 0.1]).log()
    logits = base.expand(20000, 3)
    generator = torch.Generator().manual_seed(3)
    picked = sample_next_token(logits, temperature, generator=generator)
    freq = torch.bincount(picked, minlength=3).float() / picked.numel()
    expected = torch.softmax(base / temperature, dim=-1)
    assert torch.allclose(freq, expected, atol=0.02)


def test_rows_are_sampled_independently():
    logits = torch.zeros(2, 10)
    logits[0, 3] = 50.0
    logits[1, 8] = 50.0
    picked = sample_next_token(logits, 1.0, top_k=2, generator=torch.Generator().manual_seed(4))
    assert picked.tolist() == [3, 8]
