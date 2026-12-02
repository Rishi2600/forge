"""A Sequence is one request moving through the engine.

Lifecycle:  WAITING -> RUNNING -> FINISHED
                 ^         |
                 +---------+  PREEMPTED (memory ran out; it gives back its
                              KV blocks and is recomputed later)

Key counters:
  tokens           prompt + generated tokens so far
  num_computed     how many of `tokens` already have their K/V in the cache
  block_table      which KV-cache blocks hold this sequence, in order
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum

import torch


class Status(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.8  # 0 = greedy (always pick the top token)
    top_k: int = 0  # 0 = off
    top_p: float = 1.0  # 1.0 = off
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    ignore_eos: bool = False


_ids = itertools.count()


class Sequence:
    def __init__(self, prompt_ids: list[int], params: SamplingParams, request_id: str | None = None,
                 adapter: str | None = None):
        self.seq_id = next(_ids)
        self.adapter = adapter  # LoRA adapter name, None = base model
        self.request_id = request_id or f"req-{self.seq_id}"
        self.prompt_len = len(prompt_ids)
        self.tokens: list[int] = list(prompt_ids)
        self.logprobs: list[float] = []
        self.params = params
        self.status = Status.WAITING
        self.num_computed = 0
        self.num_registered = 0  # full blocks already fingerprinted
        self.block_table: list[int] = []
        self.finish_reason: str | None = None
        self.num_preemptions = 0
        self.cached_tokens = 0  # prompt tokens served from prefix cache
        # speculative decoding bookkeeping
        self.draft_computed = 0
        self.spec_proposed = 0
        self.spec_accepted = 0
        # timing
        self.arrival = time.perf_counter()
        self.first_token_time: float | None = None
        self.finish_time: float | None = None
        self.generator = torch.Generator()
        if params.seed is not None:
            self.generator.manual_seed(params.seed)
        else:
            self.generator.seed()
        self.text_offset = 0  # for incremental detokenisation

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def output_ids(self) -> list[int]:
        return self.tokens[self.prompt_len :]

    @property
    def num_output(self) -> int:
        return len(self.tokens) - self.prompt_len

    @property
    def is_finished(self) -> bool:
        return self.status == Status.FINISHED

    def append(self, token: int, logprob: float) -> None:
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()
        self.tokens.append(token)
        self.logprobs.append(logprob)

    def __repr__(self) -> str:
        return (f"Seq({self.seq_id}, {self.status.value}, tokens={self.num_tokens}, "
                f"computed={self.num_computed}, blocks={self.block_table})")
