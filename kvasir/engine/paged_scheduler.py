from __future__ import annotations

from collections import deque

import torch

from kvasir.engine.block_pool import BlockPool, chain_hashes
from kvasir.engine.paged_cache import PagedKVCache
from kvasir.engine.scheduler import Request, Scheduler
from kvasir.model.llama import MiniLlama


class PagedScheduler(Scheduler):
    def __init__(
        self,
        model: MiniLlama,
        num_blocks: int,
        block_size: int,
        max_len: int,
        max_running: int = 64,
        prefix_caching: bool = True,
    ):
        param = next(model.parameters())
        self.model = model
        self.cache = PagedKVCache(model.cfg, num_blocks, block_size, max_len, dtype=param.dtype, device=param.device)
        self.pool = BlockPool(num_blocks, block_size)
        self.block_size = block_size
        self.max_running = max_running
        self.prefix_caching = prefix_caching
        self.blocks: dict[int, list[int]] = {}
        self.waiting = deque()
        self.running: list[Request] = []
        self.finished: dict[int, list[int]] = {}
        self.next_id = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0

    def blocks_needed(self, prompt_len: int, max_new_tokens: int) -> int:
        return -(-(prompt_len + max_new_tokens) // self.block_size)

    def check_request(self, prompt_ids, max_new_tokens, *args, **kwargs) -> None:
        super().check_request(prompt_ids, max_new_tokens, *args, **kwargs)
        if self.blocks_needed(len(prompt_ids), max_new_tokens) > self.pool.num_blocks:
            raise ValueError("prompt and new tokens need more blocks than the cache has")

    def release_request(self, request: Request) -> None:
        self.pool.release(self.blocks.pop(request.request_id))

    def register_finished(self, request: Request) -> None:
        stored = request.prompt_ids + request.output_ids[:-1]
        hashes = chain_hashes(stored, self.block_size)
        table = self.blocks[request.request_id]
        for index in range(len(request.prompt_ids) // self.block_size, len(hashes)):
            self.pool.register(table[index], hashes[index])

    def cancel_request(self, request_id: int) -> bool:
        for request in self.waiting:
            if request.request_id == request_id:
                self.waiting.remove(request)
                request.finished = True
                return True
        for request in self.running:
            if request.request_id == request_id:
                self.running.remove(request)
                request.finished = True
                self.release_request(request)
                return True
        return False

    def record_token(self, request: Request, token: int, emitted: list[tuple[int, int]]) -> None:
        request.output_ids.append(token)
        emitted.append((request.request_id, token))
        hit_eos = request.eos_token_id is not None and token == request.eos_token_id
        if hit_eos or len(request.output_ids) >= request.max_new_tokens:
            request.finished = True
            if self.prefix_caching:
                self.register_finished(request)
            self.release_request(request)
            self.finished[request.request_id] = request.output_ids

    def table_tensor(self, requests: list[Request]) -> torch.Tensor:
        width = max(len(self.blocks[r.request_id]) for r in requests)
        rows = [self.blocks[r.request_id] + [0] * (width - len(self.blocks[r.request_id])) for r in requests]
        return torch.tensor(rows)

    @torch.no_grad()
    def decode_running(self, emitted: list[tuple[int, int]]) -> None:
        input_ids = torch.tensor([[r.output_ids[-1]] for r in self.running])
        tables = self.table_tensor(self.running)
        positions = torch.tensor([[len(r.prompt_ids) + len(r.output_ids) - 1] for r in self.running])
        logits = self.model.forward_slots(input_ids, self.cache, tables, positions)
        for request, row in zip(list(self.running), logits[:, -1, :]):
            self.record_token(request, self.pick_token(request, row), emitted)
        self.running = [r for r in self.running if not r.finished]

    def try_admit(self, request: Request) -> bool:
        size = self.block_size
        length = len(request.prompt_ids)
        hashes = chain_hashes(request.prompt_ids, size)
        matched: list[int] = []
        if self.prefix_caching:
            matched = self.pool.match_prefix(hashes[: (length - 1) // size])
        fresh = self.blocks_needed(length, request.max_new_tokens) - len(matched)
        if fresh > self.pool.num_available:
            self.pool.release(matched)
            return False
        self.blocks[request.request_id] = matched + [self.pool.allocate() for _ in range(fresh)]
        request.cached = len(matched) * size
        request.prompt_hashes = hashes
        return True

    @torch.no_grad()
    def prefill(self, request: Request, emitted: list[tuple[int, int]]) -> None:
        length = len(request.prompt_ids)
        start = request.cached
        self.prompt_tokens += length
        self.cached_tokens += start
        input_ids = torch.tensor([request.prompt_ids[start:]])
        tables = self.table_tensor([request])
        positions = torch.arange(start, length).unsqueeze(0)
        logits = self.model.forward_slots(input_ids, self.cache, tables, positions)
        if self.prefix_caching:
            table = self.blocks[request.request_id]
            for index in range(start // self.block_size, len(request.prompt_hashes)):
                self.pool.register(table[index], request.prompt_hashes[index])
        self.record_token(request, self.pick_token(request, logits[0, -1]), emitted)
        if not request.finished:
            self.running.append(request)

    def step(self) -> list[tuple[int, int]]:
        emitted: list[tuple[int, int]] = []
        if self.running:
            self.decode_running(emitted)
        while self.waiting and len(self.running) < self.max_running:
            if not self.try_admit(self.waiting[0]):
                break
            self.prefill(self.waiting.popleft(), emitted)
        return emitted

    def stats(self) -> dict[str, int]:
        return {
            "running": len(self.running),
            "waiting": len(self.waiting),
            "free_blocks": self.pool.num_available,
            "num_blocks": self.pool.num_blocks,
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_tokens,
        }
