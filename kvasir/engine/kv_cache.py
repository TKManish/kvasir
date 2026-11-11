from __future__ import annotations

import torch

from kvasir.config import ModelConfig


class KVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        batch_size: int,
        max_len: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_len = max_len
        shape = (cfg.num_layers, batch_size, cfg.num_kv_heads, max_len, cfg.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.length = 0

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        end = start_pos + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"cache is full: need {end} positions, capacity is {self.max_len}")
        self.keys[layer_idx, :, :, start_pos:end] = k
        self.values[layer_idx, :, :, start_pos:end] = v
        return self.keys[layer_idx, :, :, :end], self.values[layer_idx, :, :, :end]

    def memory_bytes(self) -> int:
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()

    def bytes_per_token(self) -> int:
        return 2 * self.cfg.num_layers * self.cfg.num_kv_heads * self.cfg.head_dim * self.keys.element_size()
