from __future__ import annotations

import torch
import torch.nn as nn

from kvasir.config import ModelConfig
from kvasir.model.layers import DecoderLayer, RMSNorm, precompute_rope


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class MiniLlama(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor, cache=None, start_pos: int = 0, return_hidden_states: bool = False):
        batch, seq_len = input_ids.shape
        end = start_pos + seq_len
        if end > self.cfg.max_position_embeddings:
            raise ValueError(f"sequence of {end} tokens exceeds max_position_embeddings")
        positions = (start_pos + torch.arange(seq_len, device=input_ids.device)).unsqueeze(0).expand(batch, seq_len)

        x = self.model.embed_tokens(input_ids)
        hidden_states = [x]
        for layer_idx, layer in enumerate(self.model.layers):
            x = layer(x, self.rope_cos, self.rope_sin, positions, cache, layer_idx, start_pos)
            hidden_states.append(x)

        x = self.model.norm(x)
        hidden_states[-1] = x
        logits = self.lm_head(x)

        if cache is not None:
            cache.length = end

        if return_hidden_states:
            return logits, hidden_states
        return logits

    def forward_slots(self, input_ids: torch.Tensor, cache, slots: torch.Tensor, positions: torch.Tensor):
        if int(positions.max()) >= self.cfg.max_position_embeddings:
            raise ValueError("position exceeds max_position_embeddings")
        view = cache.view(slots, positions)
        x = self.model.embed_tokens(input_ids)
        for layer_idx, layer in enumerate(self.model.layers):
            x = layer(x, self.rope_cos, self.rope_sin, positions, view, layer_idx, 0)
        return self.lm_head(self.model.norm(x))

    @classmethod
    def from_hf(cls, hf_model) -> "MiniLlama":
        model = cls(ModelConfig.from_hf(hf_model.config))
        missing, unexpected = model.load_state_dict(hf_model.state_dict(), strict=False)
        assert not missing, f"missing keys: {missing}"
        assert not unexpected, f"unexpected keys: {unexpected}"
        return model.eval()
