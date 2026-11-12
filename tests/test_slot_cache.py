import pytest
import torch

from kvasir.engine.kv_cache import KVCache
from kvasir.engine.slot_cache import SlotKVCache
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def positions_for(length):
    return torch.arange(length).unsqueeze(0)


def test_slots_are_handed_out_once_and_can_be_returned(model):
    cache = SlotKVCache(model.cfg, 3, 16)
    taken = [cache.allocate() for _ in range(3)]
    assert sorted(taken) == [0, 1, 2]
    assert cache.num_free == 0
    with pytest.raises(RuntimeError):
        cache.allocate()
    cache.release(taken[1])
    assert cache.num_free == 1
    assert cache.allocate() == taken[1]


def test_releasing_a_free_or_unknown_slot_is_an_error(model):
    cache = SlotKVCache(model.cfg, 2, 16)
    with pytest.raises(ValueError):
        cache.release(0)
    slot = cache.allocate()
    cache.release(slot)
    with pytest.raises(ValueError):
        cache.release(slot)
    with pytest.raises(ValueError):
        cache.release(7)


def test_prefill_into_any_slot_matches_the_plain_forward(model, token_ids):
    prompt = token_ids[:1, :9]
    cache = SlotKVCache(model.cfg, 4, 32)
    with torch.no_grad():
        expected = model(prompt)
        logits = model.forward_slots(prompt, cache, torch.tensor([2]), positions_for(9))
    assert torch.allclose(logits, expected, atol=1e-5, rtol=1e-5)


def test_batched_decode_at_different_lengths_matches_one_by_one(model):
    g = torch.Generator().manual_seed(7)
    prompts = [torch.randint(0, 128, (1, n), generator=g) for n in (3, 8, 5)]
    next_tokens = torch.randint(0, 128, (3, 1), generator=g)

    cache = SlotKVCache(model.cfg, 3, 32)
    expected = []
    with torch.no_grad():
        for slot, prompt in enumerate(prompts):
            model.forward_slots(prompt, cache, torch.tensor([slot]), positions_for(prompt.shape[1]))
            single = KVCache(model.cfg, 1, 32)
            model(prompt, cache=single, start_pos=0)
            expected.append(model(next_tokens[slot : slot + 1], cache=single, start_pos=prompt.shape[1]))
        lengths = torch.tensor([p.shape[1] for p in prompts])
        logits = model.forward_slots(next_tokens, cache, torch.arange(3), lengths.unsqueeze(1))
    for row in range(3):
        assert torch.allclose(logits[row : row + 1], expected[row], atol=1e-5, rtol=1e-5)


def test_old_contents_of_a_slot_do_not_leak_into_a_new_sequence(model, token_ids):
    prompt = token_ids[:1, :6]
    cache = SlotKVCache(model.cfg, 2, 32)
    cache.keys.normal_()
    cache.values.normal_()
    with torch.no_grad():
        expected = model(prompt)
        logits = model.forward_slots(prompt, cache, torch.tensor([1]), positions_for(6))
    assert torch.allclose(logits, expected, atol=1e-5, rtol=1e-5)


def test_decode_with_only_part_of_the_slots_leaves_the_others_alone(model):
    g = torch.Generator().manual_seed(8)
    a = torch.randint(0, 128, (1, 4), generator=g)
    b = torch.randint(0, 128, (1, 6), generator=g)
    cache = SlotKVCache(model.cfg, 2, 32)
    with torch.no_grad():
        model.forward_slots(a, cache, torch.tensor([0]), positions_for(4))
        model.forward_slots(b, cache, torch.tensor([1]), positions_for(6))
        before = cache.keys[:, 1].clone()
        model.forward_slots(torch.tensor([[5]]), cache, torch.tensor([0]), torch.tensor([[4]]))
    assert torch.equal(cache.keys[:, 1], before)


def test_writing_past_the_cache_length_is_an_error(model):
    cache = SlotKVCache(model.cfg, 1, 8)
    with pytest.raises(ValueError):
        model.forward_slots(torch.zeros(1, 1, dtype=torch.long), cache, torch.tensor([0]), torch.tensor([[8]]))
