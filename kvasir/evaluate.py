from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def perplexity(logits_fn, token_ids: torch.Tensor, window: int) -> float:
    if window < 2:
        raise ValueError("window must be at least 2")
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, len(token_ids) - 1, window):
        chunk = token_ids[start : start + window]
        if len(chunk) < 2:
            break
        logits = logits_fn(chunk.unsqueeze(0))
        nll = F.cross_entropy(logits[0, :-1].float(), chunk[1:], reduction="sum")
        total_nll += nll.item()
        total_tokens += len(chunk) - 1
    if total_tokens == 0:
        raise ValueError("need at least 2 tokens to measure perplexity")
    return math.exp(total_nll / total_tokens)
