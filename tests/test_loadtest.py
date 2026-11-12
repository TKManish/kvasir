import pytest

from kvasir import loadtest
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def workload_for(model, count=12, seed=0):
    return loadtest.make_workload(model.cfg.vocab_size, count, (3, 10), (2, 40), seed)


def test_workload_is_reproducible_and_inside_the_ranges(model):
    first = workload_for(model, 20, seed=5)
    again = workload_for(model, 20, seed=5)
    other = workload_for(model, 20, seed=6)
    assert first == again
    assert first != other
    for prompt, new_tokens in first:
        assert 3 <= len(prompt) <= 10
        assert 2 <= new_tokens <= 40
        assert all(0 <= token < model.cfg.vocab_size for token in prompt)


def test_percentile_picks_the_expected_element():
    values = list(range(1, 101))
    assert loadtest.percentile(values, 0.95) == 95
    assert loadtest.percentile(values, 1.0) == 100
    assert loadtest.percentile([7], 0.95) == 7
    assert loadtest.percentile([3, 1, 2], 0.5) == 2


@pytest.mark.parametrize("mode", loadtest.MODES)
def test_every_request_gets_a_first_token_and_finishes_after_it(model, mode):
    workload = workload_for(model)
    result = loadtest.run_mode(model, mode, workload, num_slots=4, max_len=64)
    assert len(result["finish_s"]) == len(workload)
    assert result["tokens"] == sum(n for _, n in workload)
    for first, last in zip(result["first_token_s"], result["finish_s"]):
        assert 0 <= first <= last <= result["total_s"]


def test_static_batching_waits_for_the_whole_group_before_the_next_one(model):
    workload = workload_for(model, 12)
    result = loadtest.run_mode(model, "static", workload, num_slots=4, max_len=64)
    for group in range(1, 3):
        previous = result["finish_s"][(group - 1) * 4 : group * 4]
        current = result["first_token_s"][group * 4 : (group + 1) * 4]
        assert min(current) >= max(previous)


def test_continuous_batching_starts_later_requests_before_the_slowest_one_finishes(model):
    workload = workload_for(model, 12)
    result = loadtest.run_mode(model, "continuous", workload, num_slots=4, max_len=64)
    assert min(result["first_token_s"][4:]) < max(result["finish_s"][:4])


def test_continuous_batching_needs_fewer_steps_than_static_for_mixed_lengths(model):
    workload = workload_for(model, 16)
    continuous = loadtest.run_mode(model, "continuous", workload, num_slots=4, max_len=64)
    static = loadtest.run_mode(model, "static", workload, num_slots=4, max_len=64)
    assert continuous["steps"] < static["steps"]


def test_static_steps_equal_the_longest_request_of_each_group(model):
    workload = workload_for(model, 12)
    static = loadtest.run_mode(model, "static", workload, num_slots=4, max_len=64)
    expected = sum(max(n for _, n in workload[i : i + 4]) for i in range(0, 12, 4))
    assert static["steps"] == expected


def test_unknown_mode_is_rejected(model):
    with pytest.raises(ValueError):
        loadtest.run_mode(model, "magic", workload_for(model), 4, 64)


def test_run_loadtest_returns_one_row_per_mode(model):
    rows = loadtest.run_loadtest(model, ["continuous", "static"], workload_for(model, 8), 4, 64, repeats=2)
    assert [row["mode"] for row in rows] == ["continuous", "static"]
    for row in rows:
        assert row["tokens_per_s"] > 0
        assert row["latency_p95_s"] >= row["latency_mean_s"] * 0.5
