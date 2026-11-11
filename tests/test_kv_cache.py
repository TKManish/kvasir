import pytest
import torch

from kvasir.engine.kv_cache import KVCache
from kvasir.model.llama import MiniLlama


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def test_step_by_step_decoding_matches_full_forward(model, token_ids):
    batch, total = token_ids.shape
    prefill = 5
    with torch.no_grad():
        full = model(token_ids)
        cache = KVCache(model.cfg, batch, 32)
        pieces = [model(token_ids[:, :prefill], cache=cache, start_pos=0)]
        for pos in range(prefill, total):
            pieces.append(model(token_ids[:, pos : pos + 1], cache=cache, start_pos=pos))
        incremental = torch.cat(pieces, dim=1)
    assert torch.allclose(incremental, full, atol=1e-4, rtol=1e-4)


def test_chunked_prefill_matches_full_forward(model, token_ids):
    batch, total = token_ids.shape
    with torch.no_grad():
        full = model(token_ids)
        cache = KVCache(model.cfg, batch, 32)
        pieces = []
        start = 0
        for size in (4, 3, 5):
            pieces.append(model(token_ids[:, start : start + size], cache=cache, start_pos=start))
            start += size
        chunked = torch.cat(pieces, dim=1)
    assert start == total
    assert torch.allclose(chunked, full, atol=1e-4, rtol=1e-4)


def test_cache_length_tracks_processed_tokens(model, token_ids):
    cache = KVCache(model.cfg, token_ids.shape[0], 32)
    with torch.no_grad():
        model(token_ids[:, :7], cache=cache, start_pos=0)
        assert cache.length == 7
        model(token_ids[:, 7:8], cache=cache, start_pos=7)
        assert cache.length == 8


def test_cache_stores_kv_heads_not_query_heads(model):
    cfg = model.cfg
    cache = KVCache(cfg, 2, 16)
    assert cfg.num_kv_heads < cfg.num_heads
    assert cache.keys.shape == (cfg.num_layers, 2, cfg.num_kv_heads, 16, cfg.head_dim)
    assert cache.values.shape == cache.keys.shape


def test_memory_accounting(model):
    cfg = model.cfg
    cache = KVCache(cfg, 3, 20)
    expected_per_token = 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * 4
    assert cache.bytes_per_token() == expected_per_token
    assert cache.memory_bytes() == expected_per_token * 3 * 20


def test_gqa_cache_is_smaller_than_full_multi_head_cache(model):
    cfg = model.cfg
    cache = KVCache(cfg, 1, 10)
    full_mha_bytes_per_token = 2 * cfg.num_layers * cfg.num_heads * cfg.head_dim * 4
    assert full_mha_bytes_per_token == cache.bytes_per_token() * (cfg.num_heads // cfg.num_kv_heads)


def test_overflowing_the_cache_raises(model, token_ids):
    cache = KVCache(model.cfg, token_ids.shape[0], 4)
    with pytest.raises(ValueError):
        model(token_ids[:, :5], cache=cache, start_pos=0)
