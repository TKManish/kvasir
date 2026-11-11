import pytest
import torch

from kvasir.engine.generate import generate
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


@pytest.fixture(scope="module")
def prompt(token_ids):
    return token_ids[:, :6]


def test_cached_greedy_generation_equals_uncached(model, prompt):
    cached = generate(model, prompt, 10, use_cache=True)
    plain = generate(model, prompt, 10, use_cache=False)
    assert cached.shape == (2, 16)
    assert torch.equal(cached, plain)


def test_greedy_generation_equals_hf_generate(model, hf_model, prompt):
    mine = generate(model, prompt, 10)
    with torch.no_grad():
        reference = hf_model.generate(prompt, max_new_tokens=10, do_sample=False, pad_token_id=0)
    assert torch.equal(mine, reference)


def test_prompt_is_preserved(model, prompt):
    out = generate(model, prompt, 4)
    assert torch.equal(out[:, :6], prompt)


def test_sampling_with_a_seed_is_reproducible(model, prompt):
    a = generate(model, prompt, 8, temperature=0.9, top_k=20, top_p=0.95, generator=torch.Generator().manual_seed(5))
    b = generate(model, prompt, 8, temperature=0.9, top_k=20, top_p=0.95, generator=torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


def test_eos_stops_a_row_and_pads_it(model, prompt):
    base = generate(model, prompt, 10)
    generated = base[:, 6:]
    eos = int(generated[0, 2])
    result = generate(model, prompt, 10, eos_token_id=eos)
    new_tokens = result[:, 6:]
    for row in range(2):
        hits = (generated[row] == eos).nonzero()
        if len(hits) == 0:
            n = new_tokens.shape[1]
            assert torch.equal(new_tokens[row], generated[row, :n])
        else:
            first = int(hits[0])
            assert torch.equal(new_tokens[row, : first + 1], generated[row, : first + 1])
            assert (new_tokens[row, first + 1 :] == eos).all()


def test_generation_stops_early_when_every_row_has_finished(model, prompt):
    base = generate(model, prompt, 10)
    eos = int(base[0, 6])
    eos_in_other_row = (base[1, 6:] == eos).nonzero()
    if len(eos_in_other_row) == 0 or int(eos_in_other_row[0]) != 0:
        pytest.skip("rows do not finish on the same first step for this seed")
    result = generate(model, prompt, 10, eos_token_id=eos)
    assert result.shape[1] == 7


def test_running_past_the_context_window_raises(model, token_ids):
    long_prompt = torch.randint(0, 128, (1, 120))
    with pytest.raises(ValueError):
        generate(model, long_prompt, 20)


def test_decode_steps_feed_exactly_one_new_token(model, prompt):
    seen = []
    original = model.forward

    def spy(input_ids, *args, **kwargs):
        seen.append(input_ids.shape[1])
        return original(input_ids, *args, **kwargs)

    model.forward = spy
    try:
        generate(model, prompt, 6, use_cache=True)
    finally:
        del model.forward
    assert seen == [6, 1, 1, 1, 1, 1]


def test_without_cache_the_whole_sequence_is_reprocessed(model, prompt):
    seen = []
    original = model.forward

    def spy(input_ids, *args, **kwargs):
        seen.append(input_ids.shape[1])
        return original(input_ids, *args, **kwargs)

    model.forward = spy
    try:
        generate(model, prompt, 4, use_cache=False)
    finally:
        del model.forward
    assert seen == [6, 7, 8, 9]
