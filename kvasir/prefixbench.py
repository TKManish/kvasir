from __future__ import annotations

import argparse
import csv
import statistics
import time

import torch

from kvasir.benchmark import PRESETS, build_model, hardware_info
from kvasir.engine.paged_scheduler import PagedScheduler
from kvasir.engine.scheduler import Scheduler
from kvasir.model.llama import MiniLlama

MODES = ("slots", "paged", "paged+prefix")


def make_workload(vocab_size, requests, shared_len, unique_len, new_tokens, seed=0):
    generator = torch.Generator().manual_seed(seed)
    shared = torch.randint(0, vocab_size, (shared_len,), generator=generator).tolist()
    work = []
    for _ in range(requests):
        tail = torch.randint(0, vocab_size, (unique_len,), generator=generator).tolist()
        work.append((shared + tail, new_tokens))
    return work


def build_scheduler(model: MiniLlama, mode: str, concurrency: int, max_len: int, block_size: int):
    if mode == "slots":
        return Scheduler(model, concurrency, max_len)
    blocks_per_request = -(-max_len // block_size)
    return PagedScheduler(
        model,
        concurrency * blocks_per_request,
        block_size,
        max_len,
        max_running=concurrency,
        prefix_caching=mode == "paged+prefix",
    )


def run_mode(model, mode, work, concurrency, max_len, block_size) -> dict:
    scheduler = build_scheduler(model, mode, concurrency, max_len, block_size)
    first_token, finish = {}, {}
    start = time.perf_counter()
    for prompt, new_tokens in work:
        scheduler.add_request(prompt, new_tokens)
    steps = 0
    while scheduler.has_work():
        emitted = scheduler.step()
        steps += 1
        now = time.perf_counter() - start
        for request_id, _ in emitted:
            first_token.setdefault(request_id, now)
            if request_id in scheduler.finished:
                finish[request_id] = now
    total = time.perf_counter() - start
    prompt_tokens = sum(len(prompt) for prompt, _ in work)
    cached = getattr(scheduler, "cached_tokens", 0)
    return {
        "mode": mode,
        "total_s": total,
        "tokens_per_s": sum(n for _, n in work) / total,
        "ttft_mean_s": statistics.mean(first_token.values()),
        "latency_mean_s": statistics.mean(finish.values()),
        "prompt_tokens": prompt_tokens,
        "prefilled_tokens": prompt_tokens - cached,
        "kv_cache_mb": scheduler.cache.memory_bytes() / 1e6,
        "outputs": [scheduler.finished[i] for i in sorted(scheduler.finished)],
    }


def run(model, work, concurrency, max_len, block_size, repeats, modes=MODES) -> list[dict]:
    rows = []
    for mode in modes:
        run_mode(model, mode, work[: concurrency * 2], concurrency, max_len, block_size)
        runs = [run_mode(model, mode, work, concurrency, max_len, block_size) for _ in range(repeats)]
        row = {key: runs[0][key] for key in ("mode", "prompt_tokens", "prefilled_tokens", "kv_cache_mb", "outputs")}
        for key in ("total_s", "tokens_per_s", "ttft_mean_s", "latency_mean_s"):
            row[key] = statistics.median(r[key] for r in runs)
        rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    print(
        f"{'mode':13s} {'total_s':>8s} {'tok/s':>8s} {'ttft_mean':>10s} {'lat_mean':>9s} "
        f"{'prefilled':>10s} {'of':>7s} {'kv_MB':>8s}"
    )
    for row in rows:
        print(
            f"{row['mode']:13s} {row['total_s']:8.2f} {row['tokens_per_s']:8.1f} {row['ttft_mean_s']:10.2f} "
            f"{row['latency_mean_s']:9.2f} {row['prefilled_tokens']:10d} {row['prompt_tokens']:7d} "
            f"{row['kv_cache_mb']:8.1f}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kvasir.prefixbench")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--hf-dir", default=None)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--shared-len", type=int, default=256)
    parser.add_argument("--unique-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--csv", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    model = build_model(args.preset, args.hf_dir)
    max_len = args.shared_len + args.unique_len + args.new_tokens
    if max_len > model.cfg.max_position_embeddings:
        raise ValueError("shared-len + unique-len + new-tokens exceeds the model's max_position_embeddings")
    work = make_workload(model.cfg.vocab_size, args.requests, args.shared_len, args.unique_len, args.new_tokens)
    hardware = hardware_info()
    for key, value in hardware.items():
        print(f"{key}: {value}")
    print(
        f"model: {args.hf_dir or args.preset}, requests={args.requests}, concurrency={args.concurrency}, "
        f"shared={args.shared_len}, unique={args.unique_len}, new_tokens={args.new_tokens}, "
        f"block_size={args.block_size}, repeats={args.repeats}"
    )
    rows = run(model, work, args.concurrency, max_len, args.block_size, args.repeats)
    reference = rows[0]["outputs"]
    for row in rows[1:]:
        print(f"{row['mode']} outputs identical to slots: {row['outputs'] == reference}")
    print_table(rows)
    if args.csv:
        fields = [k for k in rows[0] if k != "outputs"]
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields + list(hardware))
            writer.writeheader()
            for row in rows:
                writer.writerow({**{k: row[k] for k in fields}, **hardware})
        print(f"wrote {args.csv}")
    return rows


if __name__ == "__main__":
    main()
