from __future__ import annotations

import torch

from kvasir.config import ModelConfig


class PagedView:
    def __init__(self, cache: "PagedKVCache", tables: torch.Tensor, positions: torch.Tensor):
        self.cache = cache
        self.tables = tables
        self.positions = positions

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int = 0):
        size = self.cache.block_size
        keys = self.cache.keys[layer_idx]
        values = self.cache.values[layer_idx]
        blocks = self.tables.gather(1, self.positions // size)
        offsets = self.positions % size
        keys[blocks, :, offsets] = k.permute(0, 2, 1, 3)
        values[blocks, :, offsets] = v.permute(0, 2, 1, 3)
        total = int(self.positions.max()) + 1
        needed = self.tables[:, : (total + size - 1) // size]
        batch, count = needed.shape
        heads, head_dim = keys.shape[1], keys.shape[3]
        gathered_k = keys[needed].permute(0, 2, 1, 3, 4).reshape(batch, heads, count * size, head_dim)
        gathered_v = values[needed].permute(0, 2, 1, 3, 4).reshape(batch, heads, count * size, head_dim)
        return gathered_k[:, :, :total], gathered_v[:, :, :total]


class PagedKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int,
        max_len: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_len = max_len
        shape = (cfg.num_layers, num_blocks, cfg.num_kv_heads, block_size, cfg.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.device = torch.device(device)

    def view(self, tables: torch.Tensor, positions: torch.Tensor) -> PagedView:
        if int(positions.max()) >= self.max_len:
            raise ValueError(f"position {int(positions.max())} is past the cache length {self.max_len}")
        return PagedView(self, tables, positions)

    def memory_bytes(self) -> int:
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()
