import pytest

from kvasir.hfbench import decode_rate, hf_run_once, run
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def test_decode_rate_does_not_count_the_prefill_token():
    assert decode_rate(4, 11, 2.0) == 20.0


def test_both_engines_are_timed_and_greedy_tokens_match(hf_model, model):
    rows = run(hf_model, model, prompt_len=10, new_tokens=6, batch_sizes=[1, 2], repeats=1, warmup=0)
    assert [(r["engine"], r["batch"]) for r in rows] == [
        ("huggingface", 1), ("kvasir", 1), ("huggingface", 2), ("kvasir", 2)
    ]
    assert all(r["greedy_tokens_identical"] for r in rows)
    assert all(r["decode_tok_s"] > 0 and r["ttft_ms"] > 0 for r in rows)


def test_hf_generates_the_requested_number_of_tokens(hf_model):
    import torch

    prompt = torch.randint(0, 128, (2, 7))
    _, _, full = hf_run_once(hf_model, prompt, 5)
    assert full.shape == (2, 12)
