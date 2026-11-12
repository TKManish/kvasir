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
| Continuous batching | Fixed number of KV cache slots. Every step decodes all running requests in one batched forward pass, frees the slot of a finished request and fills free slots from the waiting queue. Requests can also be cancelled |
| Streaming server | FastAPI app that streams tokens as server-sent events. One engine thread runs the scheduler, client disconnects free the request's slot |
| Benchmark | Warmup, repeats, median and range, TTFT and decode tokens/sec reported separately, float32 vs int8, several batch sizes, hardware printed, CSV output |

## Planned

- Paged KV cache and prefix caching
- Multi-LoRA serving
- Speculative decoding

## Setup

```
pip install -r requirements.txt
pytest -q
```

## Server

```
python -m kvasir.server --preset small --num-slots 8 --max-len 512 --port 8000
```

```
curl -N localhost:8000/generate -H 'content-type: application/json' \
  -d '{"prompt_ids": [5, 17, 42, 8], "max_new_tokens": 20}'
```

The request takes token ids and the stream returns token ids, because the presets use random weights and there is no tokenizer. Send `"stream": false` to get all tokens in one JSON response. `GET /stats` shows running and waiting requests and free slots.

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

Measured on an AMD Ryzen 5 5500U (6 torch threads), Python 3.12. Random-weight `small` preset (about 32M parameters), 128-token prompt, 64 new tokens, median of 10 runs after 2 warmup runs. Command: `python -m kvasir.benchmark --preset small --prompt-len 128 --new-tokens 64 --batch-sizes 1,4 --repeats 10`.

| variant | batch | TTFT (ms) | decode (tok/s) | model (MB) | KV cache (MB) |
|---|---|---|---|---|---|
| float32 | 1 | 48.8 | 78.4 | 128.2 | 3.15 |
| float32 | 4 | 148.9 | 247.2 | 128.2 | 12.58 |
| int8 | 1 | 51.8 | 69.2 | 57.6 | 3.15 |
| int8 | 4 | 179.9 | 215.1 | 57.6 | 12.58 |

What the numbers show:

- Decoding 4 sequences at once gave 3.2x the throughput of decoding 1 (78.4 to 247.2 tok/s), while each sequence ran about 21% slower (61.8 tok/s each).
- Prefill gained much less from batching: about 1.3x more tokens per second at batch 4 than at batch 1.
- int8 cut the model from 128.2 MB to 57.6 MB (2.2x). Embeddings and the output layer stay in float32.
- int8 was not faster. In this run its decode speed was 12-13% below float32. In an earlier run with 5 repeats the difference was between +4% and -8%. The batch 4 int8 case varied the most between runs.

Why this probably happens:

- A decode step processes one token per sequence, so every weight matrix is read from memory to do very little arithmetic. That makes decode limited by memory bandwidth, not by compute. With 4 sequences the same weights are read once and used for 4 tokens, so the extra work is cheap and throughput goes up a lot.
- Prefill already pushes 128 tokens through each weight matrix at once, so it is limited by compute. Batching adds no new reuse of the weights, which is why it only gained a little.
- `QuantLinear.forward` converts the int8 weight back to float32 on every call before the matmul. That creates a full float32 copy of each weight on every layer and every step, then multiplies by the scale. The model is smaller in memory, but each step does extra memory traffic and the matmul itself still runs in float32. So int8 here saves memory, not time. Making it faster would need a real int8 kernel or fused dequantization.

These explanations follow from how the code works and were not confirmed with a profiler. The numbers come from one laptop with random weights and random prompts, so they measure speed only, not output quality.

## Layout

```
kvasir/
  config.py        model config, built from a HF config
  model/           layers (RMSNorm, RoPE, attention, MLP) and the full model
  engine/          kv_cache, slot_cache, sampling, generate, scheduler
  server/          engine thread and FastAPI app
  quant/           int8 weight quantization and quality metrics
  benchmark.py     benchmark harness
tests/             reference comparison against HF, cache, sampling, quantization, benchmark, scheduler, server
```
