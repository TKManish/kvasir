from __future__ import annotations

import torch
import torch.nn.functional as F

from kvasir.engine.generate import generate


def compare_logits(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    reference = reference.float()
    candidate = candidate.float()
    relative_error = (reference - candidate).norm() / reference.norm()
    top1_agreement = (reference.argmax(dim=-1) == candidate.argmax(dim=-1)).float().mean()
    log_candidate = F.log_softmax(candidate, dim=-1)
    probs_reference = F.softmax(reference, dim=-1)
    kl = F.kl_div(log_candidate, probs_reference, reduction="none").sum(dim=-1).mean()
    return {
        "relative_error": relative_error.item(),
        "top1_agreement": top1_agreement.item(),
        "kl_divergence": kl.item(),
    }


@torch.no_grad()
def greedy_agreement(reference_model, candidate_model, prompt: torch.Tensor, new_tokens: int) -> dict[str, float]:
    prompt_len = prompt.shape[1]
    ref = generate(reference_model, prompt, new_tokens)[:, prompt_len:]
    cand = generate(candidate_model, prompt, new_tokens)[:, prompt_len:]
    same = ref == cand
    token_match = same.float().mean().item()
    first_divergence = []
    for row in same:
        mismatches = (~row).nonzero()
        first_divergence.append(new_tokens if len(mismatches) == 0 else int(mismatches[0]))
    return {
        "token_match": token_match,
        "mean_tokens_before_divergence": sum(first_divergence) / len(first_divergence),
    }
