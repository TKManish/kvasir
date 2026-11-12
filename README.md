# kvasir

A small LLM inference engine written from scratch in PyTorch, to understand what serving systems like vLLM do under the hood. The transformer is implemented by hand and checked against Hugging Face's `LlamaForCausalLM`; HF is only used as a reference and to load weights.

## What works today

| Part | Details |
|---|---|
| Model | Llama-style decoder: RMSNorm, RoPE, grouped-query attention, SwiGLU MLP. Logits and every hidden state match HF on a tiny random-weight model |
| KV cache | Preallocated, stores K/V per KV head (not per query head), position-aware attention mask and RoPE for decode steps and chunked prefill |
| Sampling | Greedy, temperature, top-k, top-p, seeded for reproducibility |
| Generation | Prefill then one-token decode steps, EOS handling per row, with and without the cache |
| int8 quantization | Weight-only, symmetric, one scale per output channel. Embeddings and `lm_head` stay in float by default |
| Benchmark | Warmup, repeats, median and range, TTFT and decode tokens/sec reported separately, float32 vs int8, several batch sizes, hardware printed, CSV output |

## Planned

- Continuous batching scheduler and a streaming HTTP server
- Paged KV cache and prefix caching
- Multi-LoRA serving
- Speculative decoding

## Setup

```
pip install -r requirements.txt
pytest -q
```

## Benchmark

```
python -m kvasir.benchmark --preset small --prompt-len 128 --new-tokens 64 --batch-sizes 1,4 --repeats 5 --csv results.csv
```

Presets are `tiny`, `small` and `base` (random weights, Llama architecture). To benchmark real weights, point `--hf-dir` at a local Hugging Face Llama-family checkpoint.

Notes on what is measured:

- TTFT is the time for the prefill forward pass plus picking the first token. KV cache allocation is not included.
- Decode tokens/sec is `batch * (new_tokens - 1) / decode_time`, so the token produced by prefill is not counted.
- Prompts are random token ids, so this measures speed, not output quality.

## int8 notes

Weights are stored as int8 with a float scale per output row and converted back to float at matmul time. That reduces memory but does not use int8 matrix-multiply kernels, so on CPU it is not expected to be faster than float32. The benchmark reports memory and speed side by side, and `kvasir.quant.metrics` compares logits and greedy outputs against the float model.

## Results

Measured numbers will be added here together with the hardware they were measured on.

## Layout

```
kvasir/
  config.py        model config, built from a HF config
  model/           layers (RMSNorm, RoPE, attention, MLP) and the full model
  engine/          kv_cache, sampling, generate
  quant/           int8 weight quantization and quality metrics
  benchmark.py     benchmark harness
tests/             reference comparison against HF, cache, sampling, quantization, benchmark
```
