from __future__ import annotations

import argparse
import csv
import statistics
import time

import torch
from transformers import LlamaForCausalLM

from kvasir.benchmark import PRESETS, hardware_info, make_prompt, run_once
from kvasir.model.llama import MiniLlama


@torch.inference_mode()
def hf_run_once(hf, prompt: torch.Tensor, new_tokens: int) -> tuple[float, float, torch.Tensor]:
    attention_mask = torch.ones_like(prompt)
    start = time.perf_counter()
    first = hf.generate(prompt, attention_mask=attention_mask, max_new_tokens=1, do_sample=False, pad_token_id=0)
    prefill = time.perf_counter() - start
    start = time.perf_counter()
    full = hf.generate(
        prompt, attention_mask=attention_mask, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
        do_sample=False, pad_token_id=0,
    )
    total = time.perf_counter() - start
    return prefill, max(total - prefill, 1e-9), full


@torch.inference_mode()
def kvasir_tokens(model: MiniLlama, prompt: torch.Tensor, new_tokens: int) -> torch.Tensor:
    from kvasir.engine.generate import generate

    return generate(model, prompt, new_tokens)


def decode_rate(batch: int, new_tokens: int, seconds: float) -> float:
    return batch * (new_tokens - 1) / seconds


def run(hf, model: MiniLlama, prompt_len: int, new_tokens: int, batch_sizes: list[int], repeats: int, warmup: int) -> list[dict]:
    rows = []
    for batch in batch_sizes:
        prompt = make_prompt(model.cfg.vocab_size, batch, prompt_len)
        hf_full = hf_run_once(hf, prompt, new_tokens)[2]
        mine = kvasir_tokens(model, prompt, new_tokens)
        same = bool(torch.equal(hf_full, mine))
        for name, fn in (
            ("huggingface", lambda: hf_run_once(hf, prompt, new_tokens)[:2]),
            ("kvasir", lambda: run_once(model, prompt, new_tokens)),
        ):
            for _ in range(warmup):
                fn()
            samples = [fn() for _ in range(repeats)]
            ttft = statistics.median(s[0] for s in samples)
            decode = statistics.median(s[1] for s in samples)
            rows.append(
                {
                    "engine": name,
                    "batch": batch,
                    "prompt_len": prompt_len,
                    "new_tokens": new_tokens,
                    "ttft_ms": ttft * 1000,
                    "decode_tok_s": decode_rate(batch, new_tokens, decode),
                    "greedy_tokens_identical": same,
                }
            )
    return rows


def print_table(rows: list[dict]) -> None:
    print(f"{'engine':12s} {'batch':>5s} {'ttft_ms':>9s} {'decode tok/s':>13s} {'tokens identical':>17s}")
    for row in rows:
        print(
            f"{row['engine']:12s} {row['batch']:5d} {row['ttft_ms']:9.1f} {row['decode_tok_s']:13.1f} "
            f"{str(row['greedy_tokens_identical']):>17s}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kvasir.hfbench")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--hf-dir", default=None)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--batch-sizes", default="1,4")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--csv", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    if args.hf_dir:
        hf = LlamaForCausalLM.from_pretrained(args.hf_dir)
    else:
        from transformers import LlamaConfig

        hf = LlamaForCausalLM(LlamaConfig(**PRESETS[args.preset]))
    hf = hf.to(dtype).eval()
    model = MiniLlama.from_hf(hf)
    hardware = hardware_info()
    for key, value in hardware.items():
        print(f"{key}: {value}")
    print(f"model: {args.hf_dir or args.preset}, dtype={args.dtype}, prompt={args.prompt_len}, new_tokens={args.new_tokens}")
    rows = run(hf, model, args.prompt_len, args.new_tokens, [int(b) for b in args.batch_sizes.split(",")], args.repeats, args.warmup)
    print_table(rows)
    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) + list(hardware))
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, **hardware})
        print(f"wrote {args.csv}")
    return rows


if __name__ == "__main__":
    main()
