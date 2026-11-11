from __future__ import annotations

import torch

from kvasir.engine.kv_cache import KVCache
from kvasir.engine.sampling import sample_next_token
from kvasir.model.llama import MiniLlama


@torch.no_grad()
def generate(
    model: MiniLlama,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    batch, prompt_len = input_ids.shape
    tokens = input_ids
    finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)

    cache = None
    if use_cache:
        param = next(model.parameters())
        cache = KVCache(model.cfg, batch, prompt_len + max_new_tokens, dtype=param.dtype, device=param.device)

    for step in range(max_new_tokens):
        if use_cache:
            if step == 0:
                logits = model(tokens, cache=cache, start_pos=0)
            else:
                logits = model(tokens[:, -1:], cache=cache, start_pos=tokens.shape[1] - 1)
        else:
            logits = model(tokens)

        next_token = sample_next_token(logits[:, -1, :], temperature, top_k, top_p, generator)

        if eos_token_id is not None:
            next_token = torch.where(finished, torch.full_like(next_token, eos_token_id), next_token)
            finished = finished | (next_token == eos_token_id)

        tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)

        if eos_token_id is not None and finished.all():
            break

    return tokens
