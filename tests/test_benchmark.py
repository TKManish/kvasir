import csv

import pytest
import torch

from kvasir.benchmark import (
    build_model,
    decode_tokens_per_second,
    main,
    run_benchmark,
    run_once,
    summarize,
)


@pytest.fixture(scope="module")
def model():
    return build_model("tiny")


def test_summarize_reports_median_min_and_max():
    assert summarize([5.0, 1.0, 3.0]) == {"median": 3.0, "min": 1.0, "max": 5.0}
    assert summarize([4.0, 2.0])["median"] == 3.0


def test_decode_throughput_counts_the_tokens_decode_actually_produced():
    assert decode_tokens_per_second(batch=2, new_tokens=11, decode_seconds=5.0) == 4.0


def test_run_once_prefills_the_whole_prompt_then_decodes_one_token_at_a_time(model):
    seen = []
    original = model.forward

    def spy(input_ids, *args, **kwargs):
        seen.append(input_ids.shape[1])
        return original(input_ids, *args, **kwargs)

    model.forward = spy
    try:
        prefill_s, decode_s = run_once(model, torch.randint(0, 1000, (1, 8)), 5)
    finally:
        del model.forward
    assert seen == [8, 1, 1, 1, 1]
    assert prefill_s > 0 and decode_s > 0


def test_run_benchmark_returns_one_row_per_variant_and_batch(model):
    rows = run_benchmark(model, ["float32", "int8"], [1, 2], prompt_len=8, new_tokens=4, warmup=0, repeats=2)
    assert [(r["variant"], r["batch"]) for r in rows] == [("float32", 1), ("float32", 2), ("int8", 1), ("int8", 2)]
    for row in rows:
        assert row["ttft_ms_min"] <= row["ttft_ms_median"] <= row["ttft_ms_max"]
        assert row["decode_tok_s_min"] <= row["decode_tok_s_median"] <= row["decode_tok_s_max"]
        assert row["decode_tok_s_median"] > 0


def test_kv_cache_size_in_rows_matches_the_formula(model):
    cfg = model.cfg
    rows = run_benchmark(model, ["float32"], [3], prompt_len=10, new_tokens=6, warmup=0, repeats=1)
    expected = 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * 4 * 3 * 16
    assert rows[0]["kv_cache_mb"] == pytest.approx(expected / 1e6)


def test_int8_row_reports_a_smaller_model(model):
    rows = run_benchmark(model, ["float32", "int8"], [1], prompt_len=8, new_tokens=4, warmup=0, repeats=1)
    assert rows[1]["model_mb"] < rows[0]["model_mb"]


def test_benchmark_refuses_settings_that_do_not_fit(model):
    with pytest.raises(ValueError):
        run_benchmark(model, ["float32"], [1], prompt_len=1000, new_tokens=100, warmup=0, repeats=1)
    with pytest.raises(ValueError):
        run_benchmark(model, ["float32"], [1], prompt_len=8, new_tokens=1, warmup=0, repeats=1)
    with pytest.raises(ValueError):
        run_benchmark(model, ["fp8"], [1], prompt_len=8, new_tokens=4, warmup=0, repeats=1)


def test_main_writes_a_csv_with_hardware_columns(tmp_path, capsys):
    path = tmp_path / "out.csv"
    main(["--preset", "tiny", "--prompt-len", "8", "--new-tokens", "4", "--batch-sizes", "1",
          "--warmup", "0", "--repeats", "1", "--csv", str(path)])
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {"variant", "batch", "ttft_ms_median", "decode_tok_s_median", "cpu", "torch_threads", "preset"} <= set(rows[0])
    assert "decode_tok/s" in capsys.readouterr().out
