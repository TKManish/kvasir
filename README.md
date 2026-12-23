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
| Paged KV cache | The cache is one pool of fixed-size blocks. Each request has a block table, so memory is claimed per block instead of one long slot per request. Attention reads the blocks through the table |
| Prefix caching | Full blocks are hashed by their tokens and everything before them. A new request reuses cached blocks for its longest matching prefix and prefills only the rest. Blocks are reference counted and the least recently released ones are evicted first |
| Benchmark | Warmup, repeats, median and range, TTFT and decode tokens/sec reported separately, float32 vs int8, several batch sizes, hardware printed, CSV output |

## Planned

- Multi-LoRA serving
- Speculative decoding

## Setup

```
pip install -r requirements.txt
pytest -q
```

`tests/test_scheduler.py` uses `signal.alarm` as a timeout guard, which does not exist on Windows. On Windows run `pytest -q --ignore=tests/test_scheduler.py`.

## Server

```
python -m kvasir.server --preset small --num-slots 8 --max-len 512 --port 8000
```

```
curl -N localhost:8000/generate -H 'content-type: application/json' \
  -d '{"prompt_ids": [5, 17, 42, 8], "max_new_tokens": 20}'
```

With the random-weight presets the server takes and returns token ids. With a real checkpoint it also takes text:

```
python -m kvasir.server --hf-dir /path/to/checkpoint --num-slots 4 --max-len 512
```

```
curl -N localhost:8000/generate -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_new_tokens": 30, "temperature": 0.7, "top_p": 0.9, "seed": 1}'
```

Send exactly one of `prompt` and `prompt_ids`. Each event has the token id and the new piece of text. Sampling is set per request with `temperature`, `top_k`, `top_p` and `seed`; a seeded request gives the same output no matter what else is running. Send `"stream": false` to get everything in one JSON response. `GET /stats` shows running and waiting requests and free slots.

## Checking against real weights

```
python -m kvasir.verify --hf-dir /path/to/checkpoint --text-file some_text.txt
```

Loads a Hugging Face Llama-architecture checkpoint and compares kvasir with it: logits (relative error, top-1 agreement, KL), greedy generation against `generate` from Hugging Face, and perplexity on a text file, for float32 and then for int8. Checkpoints with scaled rotary embeddings (for example Llama 3.1 and later) are refused instead of giving wrong output.

## Paged cache and prefix caching

```
python -m kvasir.server --preset small --paged --num-blocks 512 --block-size 16 --max-len 512
```

`--no-prefix-cache` turns off reuse but keeps paging. `GET /stats` then shows `free_blocks`, `num_blocks`, `prompt_tokens` and `cached_prompt_tokens`.

How it works:

- A request is admitted only when the pool can give it every block it can ever need (prompt plus `max_new_tokens`), so a running request never runs out of blocks. Requests that do not fit wait in the queue. There is no preemption or swapping.
- Only full blocks are shared or cached, and a request only writes to its own last block, so shared blocks are never modified and no copy-on-write is needed.
- A block's key is a SHA-256 over the previous block's key and its own tokens, so two blocks match only if the whole prefix before them matches.
- At least one prompt token is always recomputed, because the first output token needs fresh logits.
- Blocks filled during decoding are cached when a request finishes, so a later prompt that contains an earlier answer also gets hits. A cancelled request keeps its prompt blocks but not its generated ones.
- Cached blocks that nobody uses stay in the pool and are evicted least recently released first when a new request needs space.

Tests check that paged output equals plain generation for block sizes 1, 3, 4 and 16, that shared prefixes give identical tokens (also with seeded sampling), that blocks are all returned after finishing and cancelling, and that outputs stay correct under eviction.

```
python -m kvasir.prefixbench --preset small --requests 32 --concurrency 8 --shared-len 256 --unique-len 32 --new-tokens 32 --repeats 3
```

Runs the same requests, which all start with the same long prefix, through the slot scheduler, the paged scheduler without reuse and the paged scheduler with reuse, using the same amount of KV memory. It checks that all three give identical tokens and reports how many prompt tokens were actually prefilled.

## Comparison with Hugging Face

```
python -m kvasir.hfbench --hf-dir /path/to/checkpoint --prompt-len 128 --new-tokens 64 --batch-sizes 1,4 --repeats 5
```

Times Hugging Face `generate` and kvasir on the same weights, prompt and greedy decoding, and checks that both produce the same tokens. Time to first token is measured with `max_new_tokens=1`, and decode speed is the extra time of the full run divided by the extra tokens.

## Load test

```
python -m kvasir.loadtest --preset small --requests 32 --slots 8 --repeats 3 --csv loadtest.csv
```

Sends the same set of requests (random prompts of 16-64 tokens, 8-96 new tokens each, all arriving at once) through the scheduler in two ways. `continuous` refills a slot as soon as its request finishes. `static` takes a group of `slots` requests and runs it until every request in the group is done before starting the next group. It reports the number of scheduler steps (independent of hardware), total time, tokens per second, request latency and time to first token (mean and p95). This runs the scheduler in-process, so HTTP overhead is not included.

Measured on an AMD Ryzen 5 7535HS (6 cores, 6 torch threads), 15.2 GB RAM, Windows 11, Python 3.15.2, PyTorch 2.16.0 (CPU build). Random-weight `small` preset, 32 requests, 8 slots, median of 5 runs. Command: `python -m kvasir.loadtest --preset small --requests 32 --slots 8 --repeats 5 --threads 6`.

| mode | steps | total (s) | tokens/s | latency mean (s) | latency p95 (s) | TTFT mean (s) | TTFT p95 (s) |
|---|---|---|---|---|---|---|---|
| continuous | 240 | 5.87 | 284.2 | 3.43 | 5.81 | 2.14 | 4.77 |
| static | 370 | 7.13 | 234.2 | 3.86 | 6.99 | 2.89 | 5.52 |

What the numbers show:

- Continuous batching needed 35% fewer scheduler steps (240 vs 370) and finished 18% sooner (5.87 s vs 7.13 s), which is 21% more tokens per second.
- Request latency improved by 11% on average and 17% at p95. Mean time to first token improved by 26%.
- All 32 requests arrive at time zero, so time to first token mostly measures how long a request waits for a free slot, not how long prefill takes.
- The step count falls more than the time does because steps are not equal in cost: a step with fewer running requests is cheaper, and the static runs have many such steps at the end of each group.

All requests have fixed output lengths and random prompts, from one laptop, so this compares scheduling policies and says nothing about output quality.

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

Weights are stored as int8 with a float scale per output row and converted back to float at matmul time. That reduces memory but does not use int8 matrix-multiply kernels, so it is not designed to be faster than float32. Whether it is faster depends on the machine (see Results). The benchmark reports memory and speed side by side, and `kvasir.quant.metrics` compares logits and greedy outputs against the float model.

## Results

Measured on an AMD Ryzen 5 7535HS (6 cores, 6 torch threads), 15.2 GB RAM, Windows 11, Python 3.15.2, PyTorch 2.16.0 (CPU build). Random-weight `small` preset (about 32M parameters), 128-token prompt, 64 new tokens, median of 10 runs after 2 warmup runs. Command: `python -m kvasir.benchmark --preset small --prompt-len 128 --new-tokens 64 --batch-sizes 1,4 --repeats 10 --threads 6`.

| variant | batch | TTFT (ms) | decode (tok/s) | model (MB) | KV cache (MB) |
|---|---|---|---|---|---|
| float32 | 1 | 36.3 | 92.2 | 128.2 | 3.15 |
| float32 | 4 | 97.2 | 243.7 | 128.2 | 12.58 |
| int8 | 1 | 32.7 | 92.7 | 57.6 | 3.15 |
| int8 | 4 | 96.8 | 269.7 | 57.6 | 12.58 |

What the numbers show:

- Decoding 4 sequences at once gave 2.6x the throughput of decoding 1 (92.2 to 243.7 tok/s), while each sequence ran about 34% slower (60.9 tok/s each).
- Prefill gained less from batching: about 1.5x more tokens per second at batch 4 than at batch 1.
- int8 cut the model from 128.2 MB to 57.6 MB (2.2x). Embeddings and the output layer stay in float32.
- int8 decode speed was the same as float32 at batch 1 (92.7 vs 92.2 tok/s, the ranges overlap) and 11% higher at batch 4 (269.7 vs 243.7 tok/s, the ranges do not overlap).
- This differs from an earlier run on a different laptop (AMD Ryzen 5 5500U), where int8 decoded 12-13% slower than float32. So the speed effect of this int8 implementation depends on the machine; the memory saving does not.

Why decode and prefill scale differently:

- A decode step processes one token per sequence, so every weight matrix is read from memory to do very little arithmetic. That makes decode limited by memory bandwidth, not by compute. With 4 sequences the same weights are read once and used for 4 tokens, so the extra work is cheap and throughput goes up a lot.
- Prefill already pushes 128 tokens through each weight matrix at once, so it is limited by compute. Batching adds no new reuse of the weights, which is why it only gained a little.
- `QuantLinear.forward` converts the int8 weight back to float32 on every call before the matmul, and does not use int8 matrix-multiply kernels.

These explanations follow from how the code works and were not confirmed with a profiler. I do not know why int8 is faster on this machine at batch 4. The numbers come from one laptop with random weights and random prompts, so they measure speed only, not output quality.

## Results on real weights

Model: TinyLlama-1.1B-Chat-v1.0 (Llama architecture, plain rotary embeddings). Same machine: AMD Ryzen 5 7535HS (6 cores, 6 torch threads), 15.2 GB RAM, Windows 11, Python 3.15.2, PyTorch 2.16.0 (CPU build). Everything below runs on the CPU in float32 unless it says int8.

**Correctness against Hugging Face** (`python -m kvasir.verify --hf-dir <checkpoint> --text-file README.md`). Three prompts, 32 greedy tokens each, and perplexity over 3,700 tokens of an earlier version of this README in windows of 256.

| variant | model (MB) | logit rel. error | top-1 agreement | KL | greedy tokens identical | perplexity |
|---|---|---|---|---|---|---|
| Hugging Face float32 | | | | | | 19.0722 |
| kvasir float32 | 4401 | 0.00000 | 1.000 | 0.00000 | 3 of 3 prompts | 19.0722 |
| kvasir int8 | 1496 | 0.04052 | 1.000 | 0.00951 | 2 of 3 prompts | 19.0806 |

- Float32 matches Hugging Face exactly on these checks.
- int8 makes the model 2.9x smaller and raises perplexity by 0.04%, but the greedy text differs from float32 on one of the three prompts (the worst prompt matches 75% of its tokens position by position).
- Perplexity is measured on that README text, not on a standard benchmark, so it is only meaningful as a comparison between the three rows.

**Speed against Hugging Face** (`python -m kvasir.hfbench --hf-dir <checkpoint> --prompt-len 128 --new-tokens 64 --batch-sizes 1,4 --repeats 7 --warmup 1 --threads 6`). Greedy decoding, median of 7 runs after 1 warmup run.

| engine | batch | TTFT (ms) | decode (tok/s) | tokens identical |
|---|---|---|---|---|
| Hugging Face | 1 | 983 | 5.5 | yes |
| kvasir | 1 | 1099 | 5.3 | yes |
| Hugging Face | 4 | 4821 | 8.2 | yes |
| kvasir | 4 | 4570 | 8.4 | yes |

- Both engines generate the same tokens. kvasir is not faster than Hugging Face. Decode speed was within 4% of it in this run (3.6% lower at batch 1, 2.4% higher at batch 4).
- An earlier run with 3 repeats gave the same picture (decode 2-4% lower, TTFT 7-8% higher). Batch 1 TTFT was higher for kvasir in both runs (+12% and +8%), but at batch 4 the sign changed (-5% and +7%). I have not profiled where the TTFT difference comes from.
- Absolute speed moved by up to 32% between those two sessions on the same laptop (Hugging Face batch 1 TTFT 1440 ms vs 983 ms), so only compare the two engines within one run.

**Prefix caching** (`python -m kvasir.prefixbench --hf-dir <checkpoint> --requests 8 --concurrency 4 --shared-len 256 --unique-len 32 --new-tokens 32 --repeats 2 --threads 6`). 8 requests, 4 running at a time, every prompt is the same 256 tokens followed by 32 different tokens. All three modes use the same KV memory (57.7 MB) and produce identical tokens.

| mode | total (s) | tokens/s | TTFT mean (s) | latency mean (s) | prompt tokens prefilled |
|---|---|---|---|---|---|
| slots | 68.58 | 3.7 | 33.53 | 59.61 | 2304 of 2304 |
| paged | 70.37 | 3.6 | 33.71 | 60.66 | 2304 of 2304 |
| paged + prefix cache | 43.52 | 5.9 | 16.42 | 35.23 | 512 of 2304 |

- Prefix caching prefilled 78% fewer prompt tokens, finished 37% sooner and halved the mean time to first token.
- Paging alone did not help (2.6% slower than slots here). The gain comes from reusing the shared prefix.
- This is a best case: 89% of every prompt is shared, and the tokens are random.

How the gain depends on sharing (`python -m kvasir.prefixbench --preset small --requests 16 --concurrency 4 --shared-len N --unique-len 32 --new-tokens 32 --repeats 3 --threads 6`, random-weight `small` model, 32 unique tokens per prompt, median of 3 runs):

| shared tokens | share of prompt | prompt tokens prefilled | slots (s) | paged (s) | paged + prefix (s) |
|---|---|---|---|---|---|
| 0 | 0% | 512 of 512 | 2.38 | 2.45 | 2.45 |
| 32 | 50% | 544 of 1024 | 2.53 | 2.68 | 2.57 |
| 64 | 67% | 576 of 1536 | 2.77 | 2.83 | 2.68 |
| 128 | 80% | 640 of 2560 | 3.02 | 3.18 | 2.85 |
| 256 | 89% | 768 of 4608 | 3.86 | 4.11 | 3.28 |

- The number of prefilled tokens falls exactly with the shared share (47% fewer at 50% shared, 83% fewer at 89% shared), and outputs were identical in every run.
- The time saved is smaller on this model than on the 1.1B one (15% at 89% shared, against 37%). My guess is that prefill is a smaller part of the total time here; I did not profile it.
- Paged without reuse was 2-7% slower than slots at all five points, so paging has a small cost of its own on this model.

Server check on the real model (`python -m kvasir.server --hf-dir <checkpoint> --paged --num-blocks 256 --block-size 16 --max-len 512`): sending the same 47-token prompt twice gave `cached_prompt_tokens: 32` in `/stats` (two full blocks) and all 256 blocks free afterwards. The two responses took 5.00 s and 4.94 s, because generating 20 tokens dominates a prompt this short, so this only shows that the paged server works with real weights.

## Layout

```
kvasir/
  config.py        model config, built from a HF config
  model/           layers (RMSNorm, RoPE, attention, MLP) and the full model
  engine/          kv_cache, slot_cache, block_pool, paged_cache, sampling, generate, scheduler, paged_scheduler
  server/          engine thread and FastAPI app
  quant/           int8 weight quantization and quality metrics
  benchmark.py     benchmark harness
  verify.py        comparison with a real Hugging Face checkpoint
  evaluate.py      perplexity
  loadtest.py      continuous vs static batching load test
  prefixbench.py   slots vs paged vs paged with prefix reuse
  hfbench.py       Hugging Face generate vs kvasir
tests/             reference comparison against HF, cache, sampling, quantization, benchmark, scheduler, server
```
