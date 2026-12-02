"""Block manager: hands out fixed-size pages ("blocks") of KV-cache memory.

Analogy: the KV cache is a parking garage with `num_blocks` floors, each
holding `block_size` cars (tokens). A request gets floors one at a time as it
grows, and its "block table" lists which floors it owns, in order. The floors
don't need to be next to each other, which is the whole trick behind paged
attention: no big up-front reservation, no fragmentation.

Prefix caching (like vLLM's automatic prefix caching):
  A block that is completely full is immutable. We fingerprint it with a hash
  of (previous block's hash, the tokens in this block). If a new request's
  prompt starts with the same tokens, it simply points its block table at the
  existing blocks (ref_count += 1) and skips computing them.
  When the last owner lets go of a hashed block it is not wiped: it waits in
  an LRU "evictable" pool and can be revived for free until memory is needed.

See docs/05-paged-attention.md.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    block_hash: int | None = None  # set once the block is full and registered
    owners: set[int] = field(default_factory=set)  # seq ids (for the console)


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_ids: list[int] = list(range(num_blocks - 1, -1, -1))  # stack
        self.hash_to_block: dict[int, int] = {}
        self.evictable: OrderedDict[int, None] = OrderedDict()  # LRU of cached, unowned
        # counters for metrics / console
        self.prefix_hit_tokens = 0
        self.prefix_query_tokens = 0
        self.evictions = 0

    # ----------------------------------------------------------------- stats
    @property
    def num_free(self) -> int:
        """Blocks that can be handed out right now (truly free + evictable)."""
        return len(self.free_ids) + len(self.evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def usage(self) -> float:
        return self.num_used / self.num_blocks

    # --------------------------------------------------------------- hashing
    @staticmethod
    def chain_hash(prev_hash: int | None, tokens: tuple[int, ...]) -> int:
        return hash((prev_hash, tokens))

    def block_hashes(self, tokens: list[int], n_full_blocks: int, salt: str | None = None) -> list[int]:
        """Chained fingerprints. `salt` (the LoRA adapter name) starts the chain,
        because the same tokens produce different K/V under a different adapter."""
        bs = self.block_size
        out, prev = [], (hash(("adapter", salt)) if salt else None)
        for b in range(n_full_blocks):
            prev = self.chain_hash(prev, tuple(tokens[b * bs : (b + 1) * bs]))
            out.append(prev)
        return out

    # ------------------------------------------------------------ allocation
    def _take_block(self) -> Block:
        if self.free_ids:
            blk = self.blocks[self.free_ids.pop()]
        elif self.evictable:
            bid, _ = self.evictable.popitem(last=False)  # least recently used
            blk = self.blocks[bid]
            del self.hash_to_block[blk.block_hash]
            blk.block_hash = None
            self.evictions += 1
        else:
            raise RuntimeError("out of KV-cache blocks")
        assert blk.ref_count == 0
        return blk

    def _ref(self, blk: Block, seq_id: int) -> None:
        if blk.ref_count == 0 and blk.block_id in self.evictable:
            del self.evictable[blk.block_id]
        blk.ref_count += 1
        blk.owners.add(seq_id)

    def blocks_needed(self, block_table: list[int], total_tokens: int) -> int:
        need = -(-total_tokens // self.block_size)  # ceil
        return max(0, need - len(block_table))

    def can_allocate(self, n_blocks: int, reserve: int = 0) -> bool:
        return self.num_free - reserve >= n_blocks

    def match_prefix(self, seq_id: int, tokens: list[int], salt: str | None = None) -> tuple[list[int], int]:
        """Find cached blocks for the start of `tokens`. Returns (block_ids, n_tokens).

        Always leaves at least one token uncomputed: the model must run on the
        last prompt token to produce logits for the first new token.
        """
        if not self.enable_prefix_caching:
            return [], 0
        max_blocks = (len(tokens) - 1) // self.block_size
        hits: list[int] = []
        for h in self.block_hashes(tokens, max_blocks, salt):
            bid = self.hash_to_block.get(h)
            if bid is None:
                break
            hits.append(bid)
        self.prefix_query_tokens += len(tokens)
        self.prefix_hit_tokens += len(hits) * self.block_size
        for bid in hits:
            self._ref(self.blocks[bid], seq_id)
            if bid in self.evictable:
                del self.evictable[bid]
        return hits, len(hits) * self.block_size

    def allocate(self, seq_id: int, block_table: list[int], total_tokens: int) -> None:
        """Grow `block_table` in place so it can hold `total_tokens` tokens."""
        n = self.blocks_needed(block_table, total_tokens)
        if not self.can_allocate(n):
            raise RuntimeError("out of KV-cache blocks")
        for _ in range(n):
            blk = self._take_block()
            self._ref(blk, seq_id)
            block_table.append(blk.block_id)

    def register_full_blocks(self, block_table: list[int], tokens: list[int],
                             n_computed: int, n_registered: int, salt: str | None = None) -> int:
        """Fingerprint blocks that just became full. Returns the new registered count."""
        if not self.enable_prefix_caching:
            return n_registered
        n_full = n_computed // self.block_size
        if n_full <= n_registered:
            return n_registered
        hashes = self.block_hashes(tokens, n_full, salt)
        for b in range(n_registered, n_full):
            blk = self.blocks[block_table[b]]
            h = hashes[b]
            if blk.block_hash is None and h not in self.hash_to_block:
                blk.block_hash = h
                self.hash_to_block[h] = blk.block_id
        return n_full

    def free(self, seq_id: int, block_table: list[int]) -> None:
        # free in reverse so the tail (least likely to be shared) is evicted first
        for bid in reversed(block_table):
            blk = self.blocks[bid]
            blk.ref_count -= 1
            blk.owners.discard(seq_id)
            assert blk.ref_count >= 0
            if blk.ref_count == 0:
                if blk.block_hash is not None:
                    self.evictable[bid] = None  # keep contents for reuse
                else:
                    self.free_ids.append(bid)
        block_table.clear()

    def trim(self, seq_id: int, block_table: list[int], total_tokens: int) -> None:
        """Release blocks past what `total_tokens` needs (used after speculation)."""
        keep = -(-total_tokens // self.block_size)
        extra = block_table[keep:]
        del block_table[keep:]
        for bid in reversed(extra):
            blk = self.blocks[bid]
            blk.ref_count -= 1
            blk.owners.discard(seq_id)
            if blk.ref_count == 0:
                if blk.block_hash is not None:
                    self.evictable[bid] = None
                else:
                    self.free_ids.append(bid)

    # --------------------------------------------------------------- console
    def snapshot(self) -> list[list]:
        """Per-block state for visualisation: [state, owner, ref_count].

        state: 0 free, 1 in use, 2 shared (ref > 1), 3 cached-evictable
        """
        out = []
        for b in self.blocks:
            if b.ref_count == 0:
                state = 3 if b.block_id in self.evictable else 0
                out.append([state, -1, 0])
            else:
                state = 2 if b.ref_count > 1 else 1
                out.append([state, min(b.owners) if b.owners else -1, b.ref_count])
        return out
