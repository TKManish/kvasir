import math

import pytest
import torch

from kvasir import verify
from kvasir.evaluate import perplexity


def test_perplexity_of_a_uniform_model_is_the_vocabulary_size():
    ids = torch.arange(40) % 7
    uniform = lambda x: torch.zeros(x.shape[0], x.shape[1], 7)
    assert perplexity(uniform, ids, 16) == pytest.approx(7.0, rel=1e-6)


def test_perplexity_of_a_perfect_model_is_one():
    ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])

    def perfect(x):
        logits = torch.full((1, x.shape[1], 12), -1e4)
        for i in range(x.shape[1] - 1):
            logits[0, i, x[0, i + 1]] = 1e4
        return logits

    assert perplexity(perfect, ids, 4) == pytest.approx(1.0, abs=1e-4)


def test_perplexity_needs_at_least_two_tokens():
    with pytest.raises(ValueError):
        perplexity(lambda x: torch.zeros(1, 1, 5), torch.tensor([1]), 4)


def test_greedy_match_counts_only_the_shared_length():
    result = verify.greedy_match([1, 2, 3, 4], [1, 2, 9])
    assert result["match"] == pytest.approx(2 / 3)
    assert result["exact"] == 0.0
    assert verify.greedy_match([1, 2], [1, 2])["exact"] == 1.0


@pytest.fixture(scope="module")
def saved_checkpoint(hf_model, tiny_tokenizer, tmp_path_factory):
    folder = tmp_path_factory.mktemp("checkpoint")
    hf_model.save_pretrained(folder)
    tiny_tokenizer(1).save_pretrained(folder)
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(2, 120, (700,), generator=generator).tolist()
    text = folder / "text.txt"
    text.write_text(" ".join(f"t{i:03d}" for i in ids))
    return folder, text


def test_verify_reports_a_match_with_hugging_face_for_float_and_a_small_int8_gap(saved_checkpoint):
    folder, text = saved_checkpoint
    report = verify.main(
        [
            "--hf-dir", str(folder),
            "--text-file", str(text),
            "--prompts", "t005 t017 t042 t008", "t090 t091",
            "--new-tokens", "10",
            "--window", "64",
        ]
    )
    flt, q = report["float32"], report["int8"]
    assert flt["relative_error"] < 1e-4
    assert flt["top1_agreement"] == 1.0
    assert flt["greedy_match"] == 1.0
    assert flt["perplexity"] == pytest.approx(report["perplexity_hf"], rel=1e-4)
    assert q["model_mb"] < flt["model_mb"]
    assert math.isfinite(q["perplexity"])
    assert abs(q["perplexity"] / flt["perplexity"] - 1) < 0.1
