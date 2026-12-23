from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from kvasir.engine.sampling import sample_next_token
from kvasir.engine.slot_cache import SlotKVCache
from kvasir.model.llama import MiniLlama


@dataclass
class Request:
    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    eos_token_id: int | None = None
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = None
    generator: torch.Generator | None = None
    output_ids: list[int] = field(default_factory=list)
    slot: int | None = None
    finished: bool = False
    cached: int = 0
    prompt_hashes: list = field(default_factory=list)


class Scheduler:
    def __init__(self, model: MiniLlama, num_slots: int, max_len: int):
        param = next(model.parameters())
        self.model = model
        self.cache = SlotKVCache(model.cfg, num_slots, max_len, dtype=param.dtype, device=param.device)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.finished: dict[int, list[int]] = {}
        self.next_id = 0

    def check_request(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> None:
        vocab_size = self.model.cfg.vocab_size
        if len(prompt_ids) == 0:
            raise ValueError("prompt must not be empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(prompt_ids) + max_new_tokens > self.cache.max_len:
            raise ValueError("prompt and new tokens do not fit in the cache")
        if min(prompt_ids) < 0 or max(prompt_ids) >= vocab_size:
            raise ValueError(f"prompt token ids must be in [0, {vocab_size})")
        if eos_token_id is not None and not 0 <= eos_token_id < vocab_size:
            raise ValueError(f"eos_token_id must be in [0, {vocab_size})")
        if temperature < 0:
            raise ValueError("temperature must not be negative")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    def add_request(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> int:
        self.check_request(prompt_ids, max_new_tokens, eos_token_id, temperature, top_k, top_p)
        request = Request(
            self.next_id, list(prompt_ids), max_new_tokens, eos_token_id, temperature, top_k, top_p, seed
        )
        self.next_id += 1
        self.waiting.append(request)
        return request.request_id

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
                self.cache.release(request.slot)
                return True
        return False

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def record_token(self, request: Request, token: int, emitted: list[tuple[int, int]]) -> None:
        request.output_ids.append(token)
        emitted.append((request.request_id, token))
        hit_eos = request.eos_token_id is not None and token == request.eos_token_id
        if hit_eos or len(request.output_ids) >= request.max_new_tokens:
            request.finished = True
            self.cache.release(request.slot)
            self.finished[request.request_id] = request.output_ids

    def pick_token(self, request: Request, logits: torch.Tensor) -> int:
        if request.temperature > 0 and request.seed is not None and request.generator is None:
            request.generator = torch.Generator(device=logits.device).manual_seed(request.seed)
        token = sample_next_token(
            logits.unsqueeze(0), request.temperature, request.top_k, request.top_p, request.generator
        )
        return int(token[0])

    @torch.no_grad()
    def decode_running(self, emitted: list[tuple[int, int]]) -> None:
        input_ids = torch.tensor([[r.output_ids[-1]] for r in self.running])
        slots = torch.tensor([r.slot for r in self.running])
        positions = torch.tensor([[len(r.prompt_ids) + len(r.output_ids) - 1] for r in self.running])
        logits = self.model.forward_slots(input_ids, self.cache, slots, positions)
        for request, row in zip(self.running, logits[:, -1, :]):
            self.record_token(request, self.pick_token(request, row), emitted)
        self.running = [r for r in self.running if not r.finished]

    @torch.no_grad()
    def prefill(self, request: Request, emitted: list[tuple[int, int]]) -> None:
        request.slot = self.cache.allocate()
        length = len(request.prompt_ids)
        input_ids = torch.tensor([request.prompt_ids])
        slots = torch.tensor([request.slot])
        positions = torch.arange(length).unsqueeze(0)
        logits = self.model.forward_slots(input_ids, self.cache, slots, positions)
        self.record_token(request, self.pick_token(request, logits[0, -1]), emitted)
        if not request.finished:
            self.running.append(request)

    def step(self) -> list[tuple[int, int]]:
        emitted: list[tuple[int, int]] = []
        if self.running:
            self.decode_running(emitted)
        while self.waiting and self.cache.num_free > 0:
            self.prefill(self.waiting.popleft(), emitted)
        return emitted

    def stats(self) -> dict[str, int]:
        return {
            "running": len(self.running),
            "waiting": len(self.waiting),
            "free_slots": self.cache.num_free,
            "num_slots": self.cache.num_slots,
        }

    def run_until_done(self) -> dict[int, list[int]]:
        while self.has_work():
            self.step()
        return dict(self.finished)
