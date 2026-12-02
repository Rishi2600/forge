"""Block manager: hands out fixed-size pages ("blocks") of KV-cache memory.

Analogy: the KV cache is a parking garage with `num_blocks` floors, each
holding `block_size` cars (tokens). A request gets floors one at a time as it
grows, and its "block table" lists which floors it owns, in order. The floors
don't need to be next to each other, which is the whole trick behind paged
attention: no big up-front reservation, no fragmentation.

See docs/05-paged-attention.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    owners: set[int] = field(default_factory=set)  # seq ids (for the console)


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_ids: list[int] = list(range(num_blocks - 1, -1, -1))  # stack

    # ----------------------------------------------------------------- stats
    @property
    def num_free(self) -> int:
        """Blocks that can be handed out right now."""
        return len(self.free_ids)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def usage(self) -> float:
        return self.num_used / self.num_blocks

    # ------------------------------------------------------------ allocation
    def _take_block(self) -> Block:
        if not self.free_ids:
            raise RuntimeError("out of KV-cache blocks")
        blk = self.blocks[self.free_ids.pop()]
        assert blk.ref_count == 0
        return blk

    def _ref(self, blk: Block, seq_id: int) -> None:
        blk.ref_count += 1
        blk.owners.add(seq_id)

    def blocks_needed(self, block_table: list[int], total_tokens: int) -> int:
        need = -(-total_tokens // self.block_size)  # ceil
        return max(0, need - len(block_table))

    def can_allocate(self, n_blocks: int, reserve: int = 0) -> bool:
        return self.num_free - reserve >= n_blocks

    def allocate(self, seq_id: int, block_table: list[int], total_tokens: int) -> None:
        """Grow `block_table` in place so it can hold `total_tokens` tokens."""
        n = self.blocks_needed(block_table, total_tokens)
        if not self.can_allocate(n):
            raise RuntimeError("out of KV-cache blocks")
        for _ in range(n):
            blk = self._take_block()
            self._ref(blk, seq_id)
            block_table.append(blk.block_id)

    def free(self, seq_id: int, block_table: list[int]) -> None:
        for bid in reversed(block_table):
            blk = self.blocks[bid]
            blk.ref_count -= 1
            blk.owners.discard(seq_id)
            assert blk.ref_count >= 0
            if blk.ref_count == 0:
                self.free_ids.append(bid)
        block_table.clear()

    # --------------------------------------------------------------- console
    def snapshot(self) -> list[list]:
        """Per-block state for visualisation: [state, owner, ref_count].

        state: 0 free, 1 in use, 2 shared (ref > 1)
        """
        out = []
        for b in self.blocks:
            if b.ref_count == 0:
                out.append([0, -1, 0])
            else:
                state = 2 if b.ref_count > 1 else 1
                out.append([state, min(b.owners) if b.owners else -1, b.ref_count])
        return out
