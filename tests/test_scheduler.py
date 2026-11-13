import signal

import pytest
import torch

from kvasir.engine.generate import generate
from kvasir.engine.scheduler import Scheduler
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


@pytest.fixture(autouse=True)
def fail_instead_of_hanging():
    def give_up(signum, frame):
        raise AssertionError("scheduler is stuck, the test ran for more than 20 seconds")

    signal.signal(signal.SIGALRM, give_up)
    signal.alarm(20)
    yield
    signal.alarm(0)


def make_prompt(seed, length):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, (length,), generator=g).tolist()


def reference(model, prompt, new_tokens, eos=None):
    out = generate(model, torch.tensor([prompt]), new_tokens, eos_token_id=eos)[0, len(prompt):].tolist()
    if eos is not None and eos in out:
        out = out[: out.index(eos) + 1]
    return out


def drain(scheduler, limit=500):
    log = []
    for step_number in range(limit):
        if not scheduler.has_work():
            return log
        log.append(scheduler.step())
    raise AssertionError("scheduler did not finish")


def test_a_single_request_matches_plain_generation(model):
    prompt = make_prompt(1, 7)
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    request_id = scheduler.add_request(prompt, 10)
    results = scheduler.run_until_done()
    assert results[request_id] == reference(model, prompt, 10)


def test_several_requests_of_different_lengths_each_match_plain_generation(model):
    lengths = [3, 9, 5, 12]
    new_tokens = [6, 4, 9, 5]
    scheduler = Scheduler(model, num_slots=4, max_len=64)
    ids = [scheduler.add_request(make_prompt(10 + i, n), k) for i, (n, k) in enumerate(zip(lengths, new_tokens))]
    results = scheduler.run_until_done()
    for i, request_id in enumerate(ids):
        assert results[request_id] == reference(model, make_prompt(10 + i, lengths[i]), new_tokens[i])


def test_more_requests_than_slots_all_finish_correctly(model):
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    prompts = [make_prompt(20 + i, 4 + i) for i in range(6)]
    ids = [scheduler.add_request(p, 5) for p in prompts]
    results = scheduler.run_until_done()
    for request_id, prompt in zip(ids, prompts):
        assert results[request_id] == reference(model, prompt, 5)


def test_running_requests_never_exceed_the_slots(model):
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    for i in range(5):
        scheduler.add_request(make_prompt(30 + i, 5), 6)
    while scheduler.has_work():
        scheduler.step()
        assert len(scheduler.running) <= 2
        assert len(scheduler.running) + scheduler.cache.num_free == 2
    assert scheduler.cache.num_free == 2


def test_with_one_slot_the_others_wait(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    for i in range(3):
        scheduler.add_request(make_prompt(40 + i, 5), 6)
    scheduler.step()
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 2


def test_a_waiting_request_starts_as_soon_as_a_slot_frees_up(model):
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    long_id = scheduler.add_request(make_prompt(50, 5), 12)
    short_id = scheduler.add_request(make_prompt(51, 5), 2)
    late_id = scheduler.add_request(make_prompt(52, 5), 3)
    first, last = {}, {}
    for number, emitted in enumerate(drain(scheduler)):
        for request_id, _ in emitted:
            first.setdefault(request_id, number)
            last[request_id] = number
    assert first[late_id] >= last[short_id]
    assert first[late_id] < last[long_id]


def test_every_running_request_is_decoded_in_one_batched_call(model):
    calls = []
    original = model.forward_slots

    def spy(input_ids, cache, slots, positions):
        calls.append(tuple(input_ids.shape))
        return original(input_ids, cache, slots, positions)

    scheduler = Scheduler(model, num_slots=3, max_len=64)
    model.forward_slots = spy
    try:
        for i in range(3):
            scheduler.add_request(make_prompt(60 + i, 5), 5)
        scheduler.run_until_done()
    finally:
        del model.forward_slots
    decode_calls = [shape for shape in calls if shape[1] == 1]
    assert decode_calls == [(3, 1)] * 4


def test_a_request_emits_at_most_one_token_per_step(model):
    scheduler = Scheduler(model, num_slots=3, max_len=64)
    for i in range(5):
        scheduler.add_request(make_prompt(70 + i, 4), 6)
    for emitted in drain(scheduler):
        ids = [request_id for request_id, _ in emitted]
        assert len(ids) == len(set(ids))


def test_step_reports_every_token_in_order(model):
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    ids = [scheduler.add_request(make_prompt(80 + i, 6), 7) for i in range(3)]
    streamed = {request_id: [] for request_id in ids}
    for emitted in drain(scheduler):
        for request_id, token in emitted:
            streamed[request_id].append(token)
    assert streamed == scheduler.finished


def test_generation_stops_at_the_eos_token_and_keeps_it(model):
    prompt = make_prompt(90, 6)
    full = reference(model, prompt, 10)
    eos = full[2]
    expected = reference(model, prompt, 10, eos=eos)
    assert len(expected) <= 3
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    request_id = scheduler.add_request(prompt, 10, eos_token_id=eos)
    assert scheduler.run_until_done()[request_id] == expected


def test_a_request_that_hits_eos_frees_its_slot_for_the_next_one(model):
    first_prompt = make_prompt(91, 6)
    eos = reference(model, first_prompt, 10)[1]
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    first = scheduler.add_request(first_prompt, 10, eos_token_id=eos)
    second_prompt = make_prompt(92, 6)
    second = scheduler.add_request(second_prompt, 5)
    results = scheduler.run_until_done()
    assert results[first] == reference(model, first_prompt, 10, eos=eos)
    assert results[second] == reference(model, second_prompt, 5)


def test_a_request_for_one_token_finishes_right_after_prefill(model):
    prompt = make_prompt(93, 6)
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    request_id = scheduler.add_request(prompt, 1)
    emitted = scheduler.step()
    assert emitted == [(request_id, reference(model, prompt, 1)[0])]
    assert scheduler.running == []
    assert scheduler.cache.num_free == 1
    assert not scheduler.has_work()


def test_a_slot_that_was_used_before_gives_clean_results(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    long_prompt = make_prompt(94, 20)
    short_prompt = make_prompt(95, 3)
    long_id = scheduler.add_request(long_prompt, 8)
    short_id = scheduler.add_request(short_prompt, 8)
    results = scheduler.run_until_done()
    assert results[long_id] == reference(model, long_prompt, 8)
    assert results[short_id] == reference(model, short_prompt, 8)


def test_requests_added_while_others_are_running_are_picked_up(model):
    scheduler = Scheduler(model, num_slots=3, max_len=64)
    early_prompt = make_prompt(96, 5)
    early = scheduler.add_request(early_prompt, 10)
    scheduler.step()
    scheduler.step()
    late_prompt = make_prompt(97, 8)
    late = scheduler.add_request(late_prompt, 6)
    results = scheduler.run_until_done()
    assert results[early] == reference(model, early_prompt, 10)
    assert results[late] == reference(model, late_prompt, 6)


def test_requests_that_cannot_fit_are_rejected(model):
    scheduler = Scheduler(model, num_slots=1, max_len=16)
    with pytest.raises(ValueError):
        scheduler.add_request(make_prompt(98, 12), 6)
    with pytest.raises(ValueError):
        scheduler.add_request([], 4)
    with pytest.raises(ValueError):
        scheduler.add_request(make_prompt(99, 4), 0)
    assert not scheduler.has_work()


def test_an_idle_scheduler_does_nothing(model):
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    assert not scheduler.has_work()
    assert scheduler.step() == []
    assert scheduler.run_until_done() == {}


def test_token_ids_outside_the_vocabulary_are_rejected(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    with pytest.raises(ValueError):
        scheduler.add_request([1, 2, 128], 4)
    with pytest.raises(ValueError):
        scheduler.add_request([1, -1, 3], 4)
    with pytest.raises(ValueError):
        scheduler.add_request([1, 2, 3], 4, eos_token_id=128)
    assert not scheduler.has_work()


def test_cancelling_a_waiting_request_removes_it(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    kept = scheduler.add_request(make_prompt(100, 5), 4)
    dropped = scheduler.add_request(make_prompt(101, 5), 4)
    assert scheduler.cancel_request(dropped)
    results = scheduler.run_until_done()
    assert list(results) == [kept]


def test_cancelling_a_running_request_frees_its_slot(model):
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    keep_prompt = make_prompt(102, 5)
    kept = scheduler.add_request(keep_prompt, 8)
    dropped = scheduler.add_request(make_prompt(103, 5), 8)
    scheduler.step()
    scheduler.step()
    assert scheduler.cancel_request(dropped)
    assert scheduler.cache.num_free == 1
    assert len(scheduler.running) == 1
    results = scheduler.run_until_done()
    assert results == {kept: reference(model, keep_prompt, 8)}
    assert scheduler.cache.num_free == 2


def test_cancelling_an_unknown_or_finished_request_returns_false(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    request_id = scheduler.add_request(make_prompt(104, 4), 2)
    scheduler.run_until_done()
    assert not scheduler.cancel_request(request_id)
    assert not scheduler.cancel_request(999)


def test_a_cancelled_slot_can_be_reused_with_clean_results(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    dropped = scheduler.add_request(make_prompt(105, 15), 20)
    scheduler.step()
    scheduler.step()
    scheduler.cancel_request(dropped)
    prompt = make_prompt(106, 4)
    request_id = scheduler.add_request(prompt, 6)
    assert scheduler.run_until_done()[request_id] == reference(model, prompt, 6)


def sampled_reference(model, prompt, new_tokens, seed, **options):
    generator = torch.Generator().manual_seed(seed)
    out = generate(model, torch.tensor([prompt]), new_tokens, generator=generator, **options)
    return out[0, len(prompt):].tolist()


def test_a_seeded_sampled_request_matches_plain_sampled_generation(model):
    prompt = make_prompt(110, 6)
    options = dict(temperature=0.8, top_k=20, top_p=0.9)
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    request_id = scheduler.add_request(prompt, 12, seed=7, **options)
    result = scheduler.run_until_done()[request_id]
    assert result == sampled_reference(model, prompt, 12, 7, **options)


def test_the_same_seed_gives_the_same_output_whatever_else_is_running(model):
    prompt = make_prompt(111, 6)
    alone = Scheduler(model, num_slots=4, max_len=64)
    alone_id = alone.add_request(prompt, 12, temperature=1.0, seed=3)
    expected = alone.run_until_done()[alone_id]

    busy = Scheduler(model, num_slots=4, max_len=64)
    for i in range(3):
        busy.add_request(make_prompt(112 + i, 5 + i), 9, temperature=1.0, seed=100 + i)
    target = busy.add_request(prompt, 12, temperature=1.0, seed=3)
    assert busy.run_until_done()[target] == expected


def test_different_seeds_give_different_samples(model):
    prompt = make_prompt(115, 6)
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    first = scheduler.add_request(prompt, 12, temperature=1.5, seed=1)
    second = scheduler.add_request(prompt, 12, temperature=1.5, seed=2)
    results = scheduler.run_until_done()
    assert results[first] != results[second]


def test_greedy_and_sampled_requests_can_share_a_batch(model):
    greedy_prompt = make_prompt(116, 6)
    scheduler = Scheduler(model, num_slots=2, max_len=64)
    greedy = scheduler.add_request(greedy_prompt, 8)
    scheduler.add_request(make_prompt(117, 6), 8, temperature=1.0, seed=5)
    assert scheduler.run_until_done()[greedy] == reference(model, greedy_prompt, 8)


def test_invalid_sampling_settings_are_rejected(model):
    scheduler = Scheduler(model, num_slots=1, max_len=64)
    prompt = make_prompt(118, 4)
    for options in (dict(temperature=-0.1), dict(top_k=0), dict(top_p=0.0), dict(top_p=1.5)):
        with pytest.raises(ValueError):
            scheduler.add_request(prompt, 4, **options)
    assert not scheduler.has_work()
