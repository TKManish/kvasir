from __future__ import annotations

import argparse
import gc
import json

import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from kvasir.engine.generate import generate
from kvasir.evaluate import perplexity
from kvasir.model.llama import MiniLlama
from kvasir.quant.int8 import model_size_bytes, quantize_model
from kvasir.quant.metrics import compare_logits

DEFAULT_PROMPTS = [
    "The capital of France is",
    "In computer science, a hash table is",
    "def fibonacci(n):",
]


def greedy_match(reference: list[int], candidate: list[int]) -> dict[str, float]:
    common = min(len(reference), len(candidate))
    same = sum(1 for a, b in zip(reference[:common], candidate[:common]) if a == b)
    return {
        "match": same / common if common else 0.0,
        "exact": float(reference == candidate),
        "reference_len": len(reference),
        "candidate_len": len(candidate),
    }


@torch.no_grad()
def measure(model: MiniLlama, prompts: list[torch.Tensor], reference_logits, reference_new, new_tokens, eos) -> dict:
    logits_metrics = [compare_logits(ref, model(ids)) for ref, ids in zip(reference_logits, prompts)]
    matches = []
    for ids, ref_new in zip(prompts, reference_new):
        out = generate(model, ids, new_tokens, eos_token_id=eos)[0, ids.shape[1]:].tolist()
        if eos is not None and eos in out:
            out = out[: out.index(eos) + 1]
        matches.append(greedy_match(ref_new, out))
    return {
        "relative_error": max(m["relative_error"] for m in logits_metrics),
        "top1_agreement": min(m["top1_agreement"] for m in logits_metrics),
        "kl_divergence": max(m["kl_divergence"] for m in logits_metrics),
        "greedy_match": min(m["match"] for m in matches),
        "greedy_exact": sum(m["exact"] for m in matches) / len(matches),
    }


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.hf_dir)
    hf = LlamaForCausalLM.from_pretrained(args.hf_dir).float().eval()
    eos = tokenizer.eos_token_id

    prompts = [torch.tensor([tokenizer.encode(text)]) for text in (args.prompts or DEFAULT_PROMPTS)]
    reference_logits, reference_new = [], []
    with torch.no_grad():
        for ids in prompts:
            reference_logits.append(hf(ids).logits)
            out = hf.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=args.new_tokens,
                do_sample=False,
                pad_token_id=eos if eos is not None else 0,
            )
            reference_new.append(out[0, ids.shape[1]:].tolist())

    eval_ids = None
    report: dict = {"model": args.hf_dir}
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as handle:
            eval_ids = torch.tensor(tokenizer.encode(handle.read())[: args.max_eval_tokens])
        report["eval_tokens"] = len(eval_ids)
        report["perplexity_hf"] = perplexity(lambda x: hf(x).logits, eval_ids, args.window)

    model = MiniLlama.from_hf(hf)
    del hf
    gc.collect()

    report["float32"] = measure(model, prompts, reference_logits, reference_new, args.new_tokens, eos)
    report["float32"]["model_mb"] = model_size_bytes(model) / 1e6
    if eval_ids is not None:
        report["float32"]["perplexity"] = perplexity(model, eval_ids, args.window)

    if not args.skip_int8:
        quantize_model(model)
        gc.collect()
        report["int8"] = measure(model, prompts, reference_logits, reference_new, args.new_tokens, eos)
        report["int8"]["model_mb"] = model_size_bytes(model) / 1e6
        if eval_ids is not None:
            report["int8"]["perplexity"] = perplexity(model, eval_ids, args.window)
    return report


def print_report(report: dict) -> None:
    print(f"model: {report['model']}")
    if "perplexity_hf" in report:
        print(f"eval tokens: {report['eval_tokens']}  hugging face float32 perplexity: {report['perplexity_hf']:.4f}")
    for name in ("float32", "int8"):
        if name not in report:
            continue
        row = report[name]
        line = (
            f"{name:8s} model_MB={row['model_mb']:.1f} rel_err={row['relative_error']:.5f} "
            f"top1={row['top1_agreement']:.3f} kl={row['kl_divergence']:.5f} "
            f"greedy_match={row['greedy_match']:.3f} greedy_exact={row['greedy_exact']:.2f}"
        )
        if "perplexity" in row:
            line += f" perplexity={row['perplexity']:.4f}"
        print(line)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kvasir.verify")
    parser.add_argument("--hf-dir", required=True)
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--max-eval-tokens", type=int, default=4096)
    parser.add_argument("--skip-int8", action="store_true")
    parser.add_argument("--json", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    report = run(args)
    print_report(report)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"wrote {args.json}")
    return report


if __name__ == "__main__":
    main()
