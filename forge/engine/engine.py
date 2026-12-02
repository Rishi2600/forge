"""LLMEngine: the loop that serves many requests at once.

One call to `step()`:
  1. ask the scheduler who runs this step (continuous batching)
  2. glue all scheduled tokens into one flat batch and run the model once,
     using the paged KV cache
  3. sample each sequence's next token
  4. finish sequences that are done and free their memory

`generate()` is a convenience wrapper that steps until everything finishes.

See docs/06-continuous-batching.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model import Transformer
from ..tokenizer import Tokenizer
from .attention import AttnContext, KVCache, SeqSlice, slots_for
from .block_manager import BlockManager
from .sampler import sample
from .scheduler import Scheduler
from .sequence import SamplingParams, Sequence, Status


@dataclass
class EngineConfig:
    num_blocks: int = 256
    block_size: int = 16
    max_batched_tokens: int = 256
    max_num_seqs: int = 32
    enable_prefix_caching: bool = True


@dataclass
class StepOutput:
    seq: Sequence
    new_ids: list[int]
    finished: bool


class LLMEngine:
    def __init__(self, model: Transformer, tokenizer: Tokenizer, config: EngineConfig | None = None):
        self.model = model.eval()
        self.tok = tokenizer
        self.cfg = config or EngineConfig()
        # a single request must always fit in the whole cache, or it could be
        # preempted forever; cap its length at the cache capacity
        self.max_model_len = min(model.cfg.max_seq_len, self.cfg.num_blocks * self.cfg.block_size)
        self.bm = BlockManager(self.cfg.num_blocks, self.cfg.block_size, self.cfg.enable_prefix_caching)
        self.scheduler = Scheduler(self.bm, self.cfg.max_batched_tokens, self.cfg.max_num_seqs, self.max_model_len)
        dtype = next(model.parameters()).dtype
        self.cache = KVCache(model.cfg, self.cfg.num_blocks, self.cfg.block_size, dtype)

    # ------------------------------------------------------------- public api
    def add_request(self, prompt: str | list[int], params: SamplingParams | None = None,
                    request_id: str | None = None) -> Sequence:
        params = params or SamplingParams()
        ids = self.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            ids = [self.tok.eos_id]  # an empty prompt means "start of a new speech"
        if len(ids) >= self.max_model_len:
            ids = ids[-(self.max_model_len - 1):]
        seq = Sequence(ids, params, request_id)
        self.scheduler.add(seq)
        return seq

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def generate(self, prompts: list[str | list[int]], params: SamplingParams | list[SamplingParams] | None = None) -> list[Sequence]:
        if not isinstance(params, list):
            params = [params or SamplingParams()] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        while self.has_work():
            self.step()
        return seqs

    # ------------------------------------------------------------------- step
    @torch.inference_mode()
    def step(self) -> list[StepOutput]:
        sched = self.scheduler.schedule()
        if not sched.scheduled:
            return []

        # ---- main model forward over the flat batch
        feeds, sample_rows = [], {}
        for e in sched.scheduled:
            seq = e.seq
            toks = seq.tokens[seq.num_computed: seq.num_computed + e.n_new]
            feeds.append((seq, toks, seq.num_computed))
            if seq.num_computed + e.n_new == seq.num_tokens:  # prompt fully read -> sample
                sample_rows[seq.seq_id] = 1
        logits_by_seq = self._forward(self.model, self.cache, feeds, sample_rows)

        # ---- sample, update state
        outputs: list[StepOutput] = []
        for e in sched.scheduled:
            seq = e.seq
            new_ids: list[int] = []
            if seq.seq_id not in sample_rows:
                seq.num_computed += e.n_new  # mid-prompt chunk, nothing to sample yet
                self._register(seq)
            else:
                seq.num_computed += e.n_new
                self._register(seq)  # before sampling: finishing frees the blocks
                tok, lp = sample(logits_by_seq[seq.seq_id][-1], seq.params, seq.generator)
                new_ids = self._append(seq, [(tok, lp)])
            if new_ids or seq.is_finished:
                outputs.append(StepOutput(seq, new_ids, seq.is_finished))
        return outputs

    # ------------------------------------------------------------ internals
    def _forward(self, model: Transformer, cache: KVCache, feeds, sample_rows: dict[int, int]):
        """Run `model` on a flat batch. feeds: [(seq, token_ids, start_pos)].

        Returns {seq_id: logits [rows, V]} for sequences listed in sample_rows
        (rows = how many of that sequence's final positions need logits).
        """
        tokens, positions, slot_parts, slices, logit_rows, owners = [], [], [], [], [], []
        offset = 0
        bs = self.cfg.block_size
        for seq, toks, start in feeds:
            n = len(toks)
            if n == 0:
                continue
            end = start + n
            slots_ctx = slots_for(seq.block_table, bs, 0, end)
            tokens.extend(toks)
            positions.extend(range(start, end))
            slot_parts.append(slots_ctx[start:end])
            slices.append(SeqSlice(offset, n, end, slots_ctx))
            r = sample_rows.get(seq.seq_id, 0)
            if r:
                logit_rows.extend(range(offset + n - r, offset + n))
                owners.append((seq.seq_id, r))
            offset += n
        if not tokens:
            return {}
        ctx = AttnContext(cache, slices, torch.cat(slot_parts))
        idx = torch.tensor(logit_rows, dtype=torch.long) if logit_rows else torch.zeros(0, dtype=torch.long)
        logits = model(torch.tensor(tokens), torch.tensor(positions), ctx=ctx, logits_idx=idx)
        out, i = {}, 0
        for sid, r in owners:
            out[sid] = logits[i:i + r]
            i += r
        return out

    def _register(self, seq: Sequence) -> None:
        """Fingerprint newly completed blocks so other requests can reuse them."""
        seq.num_registered = self.bm.register_full_blocks(
            seq.block_table, seq.tokens, seq.num_computed, seq.num_registered)

    def _append(self, seq: Sequence, toks: list[tuple[int, float]]) -> list[int]:
        """Append tokens one by one, stopping early if the sequence finishes."""
        added = []
        p = seq.params
        for tok, lp in toks:
            seq.append(tok, lp)
            added.append(tok)
            reason = None
            if tok == self.tok.eos_id and not p.ignore_eos:
                reason = "stop"
            elif seq.num_output >= p.max_tokens:
                reason = "length"
            elif seq.num_tokens >= self.max_model_len:
                reason = "length"
            if reason:
                self._finish(seq, reason)
                break
        return added

    def _finish(self, seq: Sequence, reason: str) -> None:
        seq.finish_reason = reason
        self.scheduler.finish(seq)

    def output_text(self, seq: Sequence) -> str:
        ids = [t for t in seq.output_ids if t != self.tok.eos_id]
        return self.tok.decode(ids)

    def prefix_hit_rate(self) -> float:
        q = self.bm.prefix_query_tokens
        return self.bm.prefix_hit_tokens / q if q else 0.0
