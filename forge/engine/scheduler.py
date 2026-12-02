"""Continuous-batching scheduler.

Every engine step the scheduler picks which sequences run and how many of
their tokens to feed, under two limits:
  - token budget  (max_batched_tokens): total tokens in one forward pass
  - memory        (KV-cache blocks from the BlockManager)

Policy (close to vLLM v1):
  1. RUNNING sequences go first, oldest first. A decoding sequence feeds 1
     token (plus `lookahead` draft tokens when speculative decoding is on).
     A sequence still reading its prompt feeds as much as the budget allows
     ("chunked prefill"), so one huge prompt can't freeze everyone else.
  2. If a running sequence needs a new block and none are free, the NEWEST
     running sequence is preempted: it frees its blocks and goes back to the
     front of the waiting queue. It is recomputed later (prefix caching
     often makes that recompute almost free).
  3. Leftover budget admits WAITING sequences (first come, first served),
     reusing any cached prefix blocks.

New requests join the very next step after they arrive, and finished ones
leave immediately: that is what makes the batching "continuous".

See docs/06-continuous-batching.md.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .block_manager import BlockManager
from .sequence import Sequence, Status


@dataclass
class ScheduledSeq:
    seq: Sequence
    n_new: int  # real tokens to feed this step (already in seq.tokens)
    lookahead: int = 0  # extra draft tokens the engine will feed (speculation)

    @property
    def is_decode(self) -> bool:
        return self.seq.num_tokens - self.seq.num_computed == 1 and self.n_new == 1


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledSeq] = field(default_factory=list)
    admitted: list[Sequence] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return sum(s.n_new + s.lookahead for s in self.scheduled)


class Scheduler:
    def __init__(self, block_manager: BlockManager, max_batched_tokens: int = 256,
                 max_num_seqs: int = 32, max_model_len: int = 512):
        self.bm = block_manager
        self.max_batched_tokens = max_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.total_preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence, out: SchedulerOutput) -> None:
        self.running.remove(seq)
        self.bm.free(seq.seq_id, seq.block_table)
        seq.num_computed = 0
        seq.num_registered = 0
        seq.draft_computed = 0
        seq.status = Status.WAITING
        seq.num_preemptions += 1
        self.total_preemptions += 1
        self.waiting.appendleft(seq)
        out.preempted.append(seq)

    def schedule(self, lookahead: int = 0) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_batched_tokens

        # 1) running sequences, oldest first
        i = 0
        while i < len(self.running) and budget > 0:
            seq = self.running[i]
            remaining = seq.num_tokens - seq.num_computed
            n_new = min(remaining, budget)
            la = 0
            if remaining == 1 and lookahead:
                # room for drafts, never past the model's max length or the budget
                la = max(0, min(lookahead, budget - 1, self.max_model_len - seq.num_tokens - 1))
            need = self.bm.blocks_needed(seq.block_table, seq.num_computed + n_new + la)
            preempted_self = False
            while not self.bm.can_allocate(need):
                victim = self.running[-1]
                self._preempt(victim, out)
                if victim is seq:
                    preempted_self = True
                    break
            if preempted_self:
                continue  # `seq` is gone; same index now points at the next one
            self.bm.allocate(seq.seq_id, seq.block_table, seq.num_computed + n_new + la)
            out.scheduled.append(ScheduledSeq(seq, n_new, la))
            budget -= n_new + la
            i += 1

        # 2) admit waiting sequences (skip if we just had to preempt: memory is tight)
        while self.waiting and budget > 0 and not out.preempted and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            if seq.num_computed == 0 and not seq.block_table:
                hits, n_cached = self.bm.match_prefix(seq.seq_id, seq.tokens, seq.adapter)
                seq.block_table.extend(hits)
                seq.num_computed = n_cached
                seq.num_registered = len(hits)
                seq.draft_computed = n_cached
                if seq.num_preemptions == 0:
                    seq.cached_tokens = n_cached
            n_new = min(seq.num_tokens - seq.num_computed, budget)
            need = self.bm.blocks_needed(seq.block_table, seq.num_computed + n_new)
            # keep a little headroom so admitted sequences can grow a bit
            reserve = max(1, len(self.running) // 4)
            if not self.bm.can_allocate(need, reserve=reserve if self.running else 0):
                # not enough memory: undo prefix-cache references so those
                # blocks stay evictable, and try again next step
                self.bm.free(seq.seq_id, seq.block_table)
                seq.num_computed = 0
                seq.num_registered = 0
                break
            self.waiting.popleft()
            self.bm.allocate(seq.seq_id, seq.block_table, seq.num_computed + n_new)
            seq.status = Status.RUNNING
            self.running.append(seq)
            out.admitted.append(seq)
            out.scheduled.append(ScheduledSeq(seq, n_new, 0))
            budget -= n_new
        return out

    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        self.bm.free(seq.seq_id, seq.block_table)
        seq.status = Status.FINISHED
