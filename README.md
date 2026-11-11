# kvasir

A small LLM inference engine, built from scratch to understand how serving systems like vLLM work.

## Phase 1 (you are here): the model forward pass

Implement a Llama-style transformer in plain PyTorch ops (no `transformers` modules in the model
itself; HF is used only as the reference in tests). Fill in every `raise NotImplementedError` in:

- `kvasir/model/layers.py`
- `kvasir/model/llama.py` (`MiniLlama.forward`)

### Setup

```
pip install -r requirements.txt
pytest -q
```

At the start 9 tests fail with `NotImplementedError`. Goal: all 10 pass.

### Suggested order (each step has a test that tells you if you got it right)

| # | Implement | Test that checks it |
|---|---|---|
| 1 | `RMSNorm.forward` | `test_rmsnorm_matches_formula_and_hf` |
| 2 | `MLP.forward` | `test_mlp_matches_hf` |
| 3 | `precompute_rope`, `rotate_half`, `apply_rope` | the three `test_rope_*` tests |
| 4 | `Attention.forward` | (only through the model tests below) |
| 5 | `DecoderLayer.forward`, `MiniLlama.forward` | `test_logits_match_hf` |
| 6 | debug with the layer-by-layer test | `test_hidden_states_match_layer_by_layer` |

`test_hidden_states_match_layer_by_layer` names the first hidden state that diverges from HF
(0 = embeddings, 1 = after layer 1, ...). Use it to localise a bug instead of guessing.

### Before you code: be able to answer these

1. Why does RoPE make attention scores depend on the *relative* distance `m - n`, not on `m` and `n`?
2. HF pairs dimension `i` with `i + D/2`. What would go wrong if you paired `i` with `i + 1`
   while loading HF weights?
3. With 4 query heads and 2 KV heads, which KV head does query head 3 use? What does GQA save
   in a KV cache, and why does that matter for serving?
4. Why is the causal mask applied *before* softmax and filled with `-inf`, not 0?
5. Why does `apply_rope` take explicit `positions` instead of assuming `arange(T)`?

### Roadmap

1. Model forward pass (this phase)
2. KV cache + sampling (greedy / temperature / top-k / top-p)
3. Quantization + benchmarks
4. Continuous batching scheduler + FastAPI streaming server
5. Paged KV cache + prefix caching
6. Multi-LoRA serving
7. Speculative decoding (optional)

Rule for the README of the finished project: every number in it must be measured by you, with the
hardware and settings stated.
