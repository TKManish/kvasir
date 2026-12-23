import pytest
import torch

from kvasir.engine.generate import generate
from kvasir.engine.paged_scheduler import PagedScheduler
from kvasir.engine.scheduler import Scheduler
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def prompt_of(seed, length):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 120, (length,), generator=g).tolist()


def reference(model, prompt, new_tokens, eos=None):
    out = generate(model, torch.tensor([prompt]), new_tokens, eos_token_id=eos)[0, len(prompt):].tolist()
    if eos is not None and eos in out:
        out = out[: out.index(eos) + 1]
    return out


def make(model, blocks=64, size=4, cache=True, max_running=8):
    return PagedScheduler(model, blocks, size, max_len=128, max_running=max_running, prefix_caching=cache)


@pytest.mark.parametrize("size", [1, 3, 4, 16])
def test_single_request_matches_plain_generation(model, size):
    prompt = prompt_of(1, 11)
    scheduler = make(model, blocks=200, size=size)
    request_id = scheduler.add_request(prompt, 9)
    assert scheduler.run_until_done()[request_id] == reference(model, prompt, 9)


def test_many_requests_of_different_lengths_match_plain_generation(model):
    lengths = [3, 9, 5, 12, 7, 20]
    news = [6, 4, 9, 5, 8, 3]
    scheduler = make(model)
    ids = [scheduler.add_request(prompt_of(10 + i, n), k) for i, (n, k) in enumerate(zip(lengths, news))]
    results = scheduler.run_until_done()
    for i, (request_id, n, k) in enumerate(zip(ids, lengths, news)):
        assert results[request_id] == reference(model, prompt_of(10 + i, n), k)


def test_paged_output_equals_slot_scheduler_output(model):
    work = [(prompt_of(30 + i, 5 + 3 * i), 6 + i) for i in range(6)]
    paged, slots = make(model), Scheduler(model, 3, 64)
    paged_ids = [paged.add_request(p, k) for p, k in work]
    slot_ids = [slots.add_request(p, k) for p, k in work]
    a, b = paged.run_until_done(), slots.run_until_done()
    assert [a[i] for i in paged_ids] == [b[i] for i in slot_ids]


def test_shared_prefix_is_reused_and_output_is_unchanged(model):
    shared = prompt_of(5, 16)
    prompts = [shared + prompt_of(100 + i, 5) for i in range(3)]
    scheduler = make(model, size=4)
    first = scheduler.add_request(prompts[0], 6)
    scheduler.run_until_done()
    assert scheduler.cached_tokens == 0
    rest = [scheduler.add_request(p, 6) for p in prompts[1:]]
    results = scheduler.run_until_done()
    assert scheduler.cached_tokens == 2 * 16
    assert results[first] == reference(model, prompts[0], 6)
    for request_id, p in zip(rest, prompts[1:]):
        assert results[request_id] == reference(model, p, 6)


def test_identical_prompt_still_prefills_at_least_one_token(model):
    prompt = prompt_of(7, 16)
    scheduler = make(model, size=4)
    scheduler.add_request(prompt, 4)
    scheduler.run_until_done()
    second = scheduler.add_request(prompt, 4)
    results = scheduler.run_until_done()
    assert scheduler.cached_tokens == 12
    assert results[second] == reference(model, prompt, 4)


def test_requests_running_together_share_blocks(model):
    shared = prompt_of(8, 12)
    a, b = shared + [1, 2], shared + [3, 4]
    scheduler = make(model, size=4)
    ia, ib = scheduler.add_request(a, 8), scheduler.add_request(b, 8)
    scheduler.step()
    scheduler.step()
    assert scheduler.cached_tokens == 12
    table_a, table_b = scheduler.blocks[ia], scheduler.blocks[ib]
    assert table_a[:3] == table_b[:3]
    results = scheduler.run_until_done()
    assert results[ia] == reference(model, a, 8)
    assert results[ib] == reference(model, b, 8)


def test_blocks_made_during_decoding_are_reused_by_a_longer_prompt(model):
    prompt = prompt_of(9, 8)
    scheduler = make(model, size=4)
    first = scheduler.add_request(prompt, 8)
    out = scheduler.run_until_done()[first]
    longer = prompt + out[:5]
    second = scheduler.add_request(longer, 3)
    results = scheduler.run_until_done()
    assert scheduler.cached_tokens == 12
    assert results[second] == reference(model, longer, 3)


def test_prefix_caching_off_never_reuses(model):
    prompt = prompt_of(3, 16)
    scheduler = make(model, size=4, cache=False)
    scheduler.add_request(prompt, 3)
    scheduler.run_until_done()
    scheduler.add_request(prompt, 3)
    scheduler.run_until_done()
    assert scheduler.cached_tokens == 0


def test_blocks_are_all_returned_after_everything_finishes(model):
    scheduler = make(model, blocks=40)
    for i in range(5):
        scheduler.add_request(prompt_of(50 + i, 9), 5)
    scheduler.run_until_done()
    assert scheduler.pool.num_available == 40
    assert all(count == 0 for count in scheduler.pool.refs)


def test_requests_wait_when_blocks_run_out_and_still_finish(model):
    scheduler = make(model, blocks=8, size=4)
    ids = [scheduler.add_request(prompt_of(60 + i, 8), 8) for i in range(4)]
    scheduler.step()
    assert len(scheduler.running) == 2
    assert len(scheduler.waiting) == 2
    results = scheduler.run_until_done()
    for i, request_id in enumerate(ids):
        assert results[request_id] == reference(model, prompt_of(60 + i, 8), 8)


def test_request_that_can_never_fit_is_rejected(model):
    scheduler = make(model, blocks=4, size=4)
    with pytest.raises(ValueError):
        scheduler.add_request(prompt_of(1, 10), 10)


def test_cancel_returns_blocks(model):
    scheduler = make(model, blocks=20)
    request_id = scheduler.add_request(prompt_of(2, 9), 20)
    scheduler.step()
    assert scheduler.pool.num_available < 20
    assert scheduler.cancel_request(request_id)
    assert scheduler.pool.num_available == 20


def test_cancelled_request_does_not_poison_the_prefix_cache(model):
    prompt = prompt_of(4, 12)
    scheduler = make(model, size=4)
    request_id = scheduler.add_request(prompt, 20)
    scheduler.step()
    scheduler.step()
    scheduler.cancel_request(request_id)
    again = scheduler.add_request(prompt + [5], 5)
    results = scheduler.run_until_done()
    assert results[again] == reference(model, prompt + [5], 5)


def test_eviction_under_pressure_keeps_outputs_correct(model):
    scheduler = make(model, blocks=12, size=4)
    prompts = [prompt_of(70 + i, 8) for i in range(6)]
    for p in prompts:
        request_id = scheduler.add_request(p, 4)
        assert scheduler.run_until_done()[request_id] == reference(model, p, 4)
    request_id = scheduler.add_request(prompts[0], 4)
    assert scheduler.run_until_done()[request_id] == reference(model, prompts[0], 4)


def test_sampling_with_seed_is_the_same_with_and_without_cached_prefix(model):
    prompt = prompt_of(11, 16)
    warm = make(model, size=4)
    warm.add_request(prompt, 3)
    warm.run_until_done()
    a = warm.add_request(prompt, 12, temperature=0.8, top_k=20, seed=3)
    cold = make(model, size=4)
    b = cold.add_request(prompt, 12, temperature=0.8, top_k=20, seed=3)
    assert warm.run_until_done()[a] == cold.run_until_done()[b]


def test_eos_stops_a_paged_request(model):
    prompt = prompt_of(13, 6)
    full = reference(model, prompt, 12)
    eos = full[3]
    scheduler = make(model)
    request_id = scheduler.add_request(prompt, 12, eos_token_id=eos)
    out = scheduler.run_until_done()[request_id]
    assert out == reference(model, prompt, 12, eos=eos)
    assert out[-1] == eos


def test_stats_report_cache_hits(model):
    prompt = prompt_of(14, 12)
    scheduler = make(model, size=4)
    scheduler.add_request(prompt, 2)
    scheduler.run_until_done()
    scheduler.add_request(prompt, 2)
    scheduler.run_until_done()
    stats = scheduler.stats()
    assert stats["prompt_tokens"] == 24
    assert stats["cached_prompt_tokens"] == 8
    assert stats["free_blocks"] == stats["num_blocks"]
