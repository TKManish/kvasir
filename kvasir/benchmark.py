from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvasir.engine.kv_cache import KVCache
from kvasir.model.llama import MiniLlama
from kvasir.quant.int8 import model_size_bytes, quantized_copy

PRESETS = {
    "tiny": dict(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=704,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=1024,
    ),
    "small": dict(
        vocab_size=8000,
        hidden_size=512,
        intermediate_size=1408,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=2048,
    ),
    "base": dict(
        vocab_size=32000,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=4,
        max_position_embeddings=2048,
    ),
}

VARIANTS = ("float32", "int8")


def build_model(preset: str = "tiny", hf_dir: str | None = None) -> MiniLlama:
    torch.manual_seed(0)
    if hf_dir:
        hf_model = LlamaForCausalLM.from_pretrained(hf_dir).float()
    else:
        hf_model = LlamaForCausalLM(LlamaConfig(**PRESETS[preset]))
    return MiniLlama.from_hf(hf_model.eval())


def hardware_info() -> dict[str, str]:
    cpu = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "torch_threads": str(torch.get_num_threads()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
    }


def summarize(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def decode_tokens_per_second(batch: int, new_tokens: int, decode_seconds: float) -> float:
    return batch * (new_tokens - 1) / decode_seconds


@torch.inference_mode()
def run_once(model: MiniLlama, prompt: torch.Tensor, new_tokens: int) -> tuple[float, float]:
    batch, prompt_len = prompt.shape
    dtype = next(model.parameters()).dtype
    cache = KVCache(model.cfg, batch, prompt_len + new_tokens, dtype=dtype)

    start = time.perf_counter()
    logits = model(prompt, cache=cache, start_pos=0)
    token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    prefill_done = time.perf_counter()

    for step in range(new_tokens - 1):
        logits = model(token, cache=cache, start_pos=prompt_len + step)
        token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    decode_done = time.perf_counter()

    return prefill_done - start, decode_done - prefill_done


def make_prompt(vocab_size: int, batch: int, prompt_len: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(123)
    return torch.randint(0, vocab_size, (batch, prompt_len), generator=generator)


def benchmark_variant(
    model: MiniLlama,
    variant: str,
    batch_sizes: list[int],
    prompt_len: int,
    new_tokens: int,
    warmup: int,
    repeats: int,
) -> list[dict]:
    rows = []
    for batch in batch_sizes:
        prompt = make_prompt(model.cfg.vocab_size, batch, prompt_len)
        for _ in range(warmup):
            run_once(model, prompt, new_tokens)

        prefill_ms = []
        decode_tok_s = []
        for _ in range(repeats):
            prefill_s, decode_s = run_once(model, prompt, new_tokens)
            prefill_ms.append(prefill_s * 1000)
            decode_tok_s.append(decode_tokens_per_second(batch, new_tokens, decode_s))

        cache_bytes = KVCache(model.cfg, batch, prompt_len + new_tokens).memory_bytes()
        ttft = summarize(prefill_ms)
        decode = summarize(decode_tok_s)
        rows.append(
            {
                "variant": variant,
                "batch": batch,
                "prompt_len": prompt_len,
                "new_tokens": new_tokens,
                "repeats": repeats,
                "ttft_ms_median": ttft["median"],
                "ttft_ms_min": ttft["min"],
                "ttft_ms_max": ttft["max"],
                "decode_tok_s_median": decode["median"],
                "decode_tok_s_min": decode["min"],
                "decode_tok_s_max": decode["max"],
                "model_mb": model_size_bytes(model) / 1e6,
                "kv_cache_mb": cache_bytes / 1e6,
            }
        )
    return rows


def run_benchmark(
    model: MiniLlama,
    variants: list[str],
    batch_sizes: list[int],
    prompt_len: int,
    new_tokens: int,
    warmup: int,
    repeats: int,
) -> list[dict]:
    if new_tokens < 2:
        raise ValueError("new_tokens must be at least 2 so decode has at least one step")
    if prompt_len + new_tokens > model.cfg.max_position_embeddings:
        raise ValueError("prompt_len + new_tokens exceeds the model's max_position_embeddings")

    rows = []
    for variant in variants:
        if variant == "float32":
            candidate = model
        elif variant == "int8":
            candidate = quantized_copy(model)
        else:
            raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
        rows.extend(benchmark_variant(candidate, variant, batch_sizes, prompt_len, new_tokens, warmup, repeats))
    return rows


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'variant':8s} {'batch':>5s} {'ttft_ms':>10s} {'ttft_range':>17s} "
        f"{'decode_tok/s':>13s} {'decode_range':>19s} {'model_MB':>9s} {'kv_MB':>8s}"
    )
    print(header)
    for row in rows:
        ttft_range = f"{row['ttft_ms_min']:.1f}-{row['ttft_ms_max']:.1f}"
        decode_range = f"{row['decode_tok_s_min']:.1f}-{row['decode_tok_s_max']:.1f}"
        print(
            f"{row['variant']:8s} {row['batch']:5d} {row['ttft_ms_median']:10.2f} {ttft_range:>17s} "
            f"{row['decode_tok_s_median']:13.1f} {decode_range:>19s} {row['model_mb']:9.1f} {row['kv_cache_mb']:8.2f}"
        )


def write_csv(path: str, rows: list[dict], hardware: dict[str, str], preset: str) -> None:
    extra = {"preset": preset, **hardware}
    fieldnames = list(rows[0].keys()) + list(extra.keys())
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **extra})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kvasir.benchmark")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    parser.add_argument("--hf-dir", default=None)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--batch-sizes", default="1,4")
    parser.add_argument("--variants", default="float32,int8")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--csv", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    model = build_model(args.preset, args.hf_dir)
    hardware = hardware_info()
    label = args.hf_dir or args.preset

    for key, value in hardware.items():
        print(f"{key}: {value}")
    print(f"model: {label}, prompt_len={args.prompt_len}, new_tokens={args.new_tokens}, "
          f"warmup={args.warmup}, repeats={args.repeats}")

    rows = run_benchmark(
        model,
        [item.strip() for item in args.variants.split(",")],
        [int(item) for item in args.batch_sizes.split(",")],
        args.prompt_len,
        args.new_tokens,
        args.warmup,
        args.repeats,
    )
    print_table(rows)

    if args.csv:
        write_csv(args.csv, rows, hardware, label)
        print(f"wrote {args.csv}")
    return rows


if __name__ == "__main__":
    main()
