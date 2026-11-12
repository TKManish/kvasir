from __future__ import annotations

import argparse
import csv
import math
import statistics
import time

import torch

from kvasir.benchmark import PRESETS, build_model, hardware_info
from kvasir.engine.scheduler import Scheduler
from kvasir.model.llama import MiniLlama

MODES = ("continuous", "static")


def make_workload(
    vocab_size: int,
    num_requests: int,
    prompt_range: tuple[int, int],
    new_tokens_range: tuple[int, int],
    seed: int = 0,
) -> list[tuple[list[int], int]]:
    generator = torch.Generator().manual_seed(seed)
    workload = []
    for _ in range(num_requests):
        prompt_len = int(torch.randint(prompt_range[0], prompt_range[1] + 1, (1,), generator=generator))
        new_tokens = int(torch.randint(new_tokens_range[0], new_tokens_range[1] + 1, (1,), generator=generator))
        prompt = torch.randint(0, vocab_size, (prompt_len,), generator=generator).tolist()
        workload.append((prompt, new_tokens))
    return workload


def drive(scheduler: Scheduler, start: float, first_token: dict, finish: dict) -> int:
    steps = 0
    while scheduler.has_work():
        emitted = scheduler.step()
        steps += 1
        now = time.perf_counter() - start
        for request_id, _ in emitted:
            first_token.setdefault(request_id, now)
            if request_id in scheduler.finished:
                finish[request_id] = now
    return steps


def run_mode(model: MiniLlama, mode: str, workload: list, num_slots: int, max_len: int) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    scheduler = Scheduler(model, num_slots, max_len)
    first_token: dict[int, float] = {}
    finish: dict[int, float] = {}
    steps = 0
    start = time.perf_counter()
    if mode == "continuous":
        for prompt, new_tokens in workload:
            scheduler.add_request(prompt, new_tokens)
        steps = drive(scheduler, start, first_token, finish)
    else:
        for begin in range(0, len(workload), num_slots):
            for prompt, new_tokens in workload[begin : begin + num_slots]:
                scheduler.add_request(prompt, new_tokens)
            steps += drive(scheduler, start, first_token, finish)
    total = time.perf_counter() - start
    order = range(len(workload))
    return {
        "total_s": total,
        "steps": steps,
        "tokens": sum(new_tokens for _, new_tokens in workload),
        "first_token_s": [first_token[i] for i in order],
        "finish_s": [finish[i] for i in order],
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize(result: dict) -> dict[str, float]:
    return {
        "total_s": result["total_s"],
        "steps": result["steps"],
        "tokens_per_s": result["tokens"] / result["total_s"],
        "latency_mean_s": statistics.mean(result["finish_s"]),
        "latency_p95_s": percentile(result["finish_s"], 0.95),
        "ttft_mean_s": statistics.mean(result["first_token_s"]),
        "ttft_p95_s": percentile(result["first_token_s"], 0.95),
    }


def run_loadtest(
    model: MiniLlama,
    modes: list[str],
    workload: list,
    num_slots: int,
    max_len: int,
    repeats: int,
) -> list[dict]:
    rows = []
    for mode in modes:
        run_mode(model, mode, workload[: num_slots * 2], num_slots, max_len)
        runs = [summarize(run_mode(model, mode, workload, num_slots, max_len)) for _ in range(repeats)]
        row = {"mode": mode, "requests": len(workload), "slots": num_slots, "repeats": repeats}
        for key in runs[0]:
            row[key] = statistics.median(run[key] for run in runs)
        rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    print(
        f"{'mode':11s} {'steps':>6s} {'total_s':>8s} {'tok/s':>8s} "
        f"{'lat_mean':>9s} {'lat_p95':>8s} {'ttft_mean':>10s} {'ttft_p95':>9s}"
    )
    for row in rows:
        print(
            f"{row['mode']:11s} {row['steps']:6.0f} {row['total_s']:8.2f} {row['tokens_per_s']:8.1f} "
            f"{row['latency_mean_s']:9.2f} {row['latency_p95_s']:8.2f} "
            f"{row['ttft_mean_s']:10.2f} {row['ttft_p95_s']:9.2f}"
        )


def write_csv(path: str, rows: list[dict], hardware: dict[str, str], preset: str) -> None:
    extra = {"preset": preset, **hardware}
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) + list(extra.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **extra})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kvasir.loadtest")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--hf-dir", default=None)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--prompt-min", type=int, default=16)
    parser.add_argument("--prompt-max", type=int, default=64)
    parser.add_argument("--new-min", type=int, default=8)
    parser.add_argument("--new-max", type=int, default=96)
    parser.add_argument("--modes", default="continuous,static")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--csv", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    model = build_model(args.preset, args.hf_dir)
    max_len = args.prompt_max + args.new_max
    if max_len > model.cfg.max_position_embeddings:
        raise ValueError("prompt-max + new-max exceeds the model's max_position_embeddings")
    workload = make_workload(
        model.cfg.vocab_size,
        args.requests,
        (args.prompt_min, args.prompt_max),
        (args.new_min, args.new_max),
        args.seed,
    )
    hardware = hardware_info()
    label = args.hf_dir or args.preset
    for key, value in hardware.items():
        print(f"{key}: {value}")
    print(
        f"model: {label}, requests={args.requests}, slots={args.slots}, "
        f"prompt={args.prompt_min}-{args.prompt_max}, new_tokens={args.new_min}-{args.new_max}, repeats={args.repeats}"
    )
    rows = run_loadtest(model, [m.strip() for m in args.modes.split(",")], workload, args.slots, max_len, args.repeats)
    print_table(rows)
    if args.csv:
        write_csv(args.csv, rows, hardware, label)
        print(f"wrote {args.csv}")
    return rows


if __name__ == "__main__":
    main()
