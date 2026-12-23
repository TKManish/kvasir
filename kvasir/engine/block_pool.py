from __future__ import annotations

import hashlib
from collections import OrderedDict


def chain_hashes(tokens: list[int], block_size: int) -> list[bytes]:
    hashes = []
    previous = b""
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block = tokens[start : start + block_size]
        digest = hashlib.sha256(previous + b",".join(str(t).encode() for t in block)).digest()
        hashes.append(digest)
        previous = digest
    return hashes


class BlockPool:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.refs = [0] * num_blocks
        self.hash_of: list[bytes | None] = [None] * num_blocks
        self.cached: dict[bytes, int] = {}
        self.free: list[int] = list(range(num_blocks))
        self.evictable: OrderedDict[int, None] = OrderedDict()

    @property
    def num_available(self) -> int:
        return len(self.free) + len(self.evictable)

    @property
    def num_in_use(self) -> int:
        return self.num_blocks - self.num_available

    def allocate(self) -> int:
        if self.free:
            block = self.free.pop()
        elif self.evictable:
            block, _ = self.evictable.popitem(last=False)
            del self.cached[self.hash_of[block]]
            self.hash_of[block] = None
        else:
            raise RuntimeError("no free blocks")
        self.refs[block] = 1
        return block

    def match_prefix(self, hashes: list[bytes]) -> list[int]:
        blocks = []
        for digest in hashes:
            block = self.cached.get(digest)
            if block is None:
                break
            if self.refs[block] == 0:
                del self.evictable[block]
            self.refs[block] += 1
            blocks.append(block)
        return blocks

    def register(self, block: int, digest: bytes) -> None:
        if digest in self.cached or self.hash_of[block] is not None:
            return
        self.cached[digest] = block
        self.hash_of[block] = digest

    def release(self, blocks: list[int]) -> None:
        for block in blocks:
            if self.refs[block] <= 0:
                raise ValueError(f"block {block} is not in use")
            self.refs[block] -= 1
            if self.refs[block] == 0:
                if self.hash_of[block] is not None:
                    self.evictable[block] = None
                else:
                    self.free.append(block)
