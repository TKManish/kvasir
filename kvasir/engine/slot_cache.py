from __future__ import annotations

import torch

from kvasir.config import ModelConfig


class SlotView:
    def __init__(self, cache: "SlotKVCache", slots: torch.Tensor, positions: torch.Tensor):
        self.cache = cache
        self.slots = slots
        self.positions = positions

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int = 0):
        keys = self.cache.keys[layer_idx]
        values = self.cache.values[layer_idx]
        keys[self.slots[:, None], :, self.positions] = k.permute(0, 2, 1, 3)
        values[self.slots[:, None], :, self.positions] = v.permute(0, 2, 1, 3)
        total = int(self.positions.max()) + 1
        return keys[self.slots, :, :total], values[self.slots, :, :total]


class SlotKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        num_slots: int,
        max_len: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        self.cfg = cfg
        self.num_slots = num_slots
        self.max_len = max_len
        shape = (cfg.num_layers, num_slots, cfg.num_kv_heads, max_len, cfg.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.free_slots = list(range(num_slots))
        self.device = torch.device(device)

    @property
    def num_free(self) -> int:
        return len(self.free_slots)

    def allocate(self) -> int:
        if not self.free_slots:
            raise RuntimeError("no free slots")
        return self.free_slots.pop(0)

    def release(self, slot: int) -> None:
        if slot in self.free_slots or not 0 <= slot < self.num_slots:
            raise ValueError(f"slot {slot} cannot be released")
        self.free_slots.append(slot)

    def view(self, slots: torch.Tensor, positions: torch.Tensor) -> SlotView:
        if int(positions.max()) >= self.max_len:
            raise ValueError(f"position {int(positions.max())} is past the cache length {self.max_len}")
        return SlotView(self, slots, positions)

    def memory_bytes(self) -> int:
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()
