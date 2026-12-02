"""LLMEngine: the loop that serves many requests at once.

One call to `step()`:
  1. ask the scheduler who runs this step (continuous batching)
  2. glue all scheduled tokens into one flat batch and run the model once,
     using the paged KV cache
  3. sample each sequence's next token
  4. stream new text out, finish sequences that are done, free their memory

`generate()` is a convenience wrapper that steps until everything finishes.
The server (forge/server) runs `step()` in a background thread and the
console subscribes to the events it emits.

See docs/06-continuous-batching.md.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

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
    text_delta: str
    finished: bool


@dataclass
class Metrics:
    steps: int = 0
    prompt_tokens: int = 0  # prompt tokens run through the model
    generated_tokens: int = 0
    finished: int = 0
    window: deque = field(default_factory=lambda: deque(maxlen=50))  # (t, gen_tokens, batch_tokens)

    def throughput(self) -> tuple[float, float]:
        """(generated tokens/s, total processed tokens/s) over the recent window."""
        if len(self.window) < 2:
            return 0.0, 0.0
        t0 = self.window[0][0]
        t1 = self.window[-1][0]
        if t1 <= t0:
            return 0.0, 0.0
        gen = sum(w[1] for w in list(self.window)[1:])
        proc = sum(w[2] for w in list(self.window)[1:])
        return gen / (t1 - t0), proc / (t1 - t0)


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
        self.listeners: list[Callable[[dict], None]] = []
        self.metrics = Metrics()
        self.seqs: dict[str, Sequence] = {}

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
        self.seqs[seq.request_id] = seq
        self.scheduler.add(seq)
        self._emit({"type": "request", "id": seq.seq_id, "rid": seq.request_id,
                    "prompt": self.tok.decode(ids), "prompt_len": len(ids),
                    "max_tokens": params.max_tokens, "temperature": params.temperature})
        return seq

    def abort(self, request_id: str) -> None:
        seq = self.seqs.get(request_id)
        if seq is None or seq.is_finished:
            return
        if seq in self.scheduler.waiting:
            self.scheduler.waiting.remove(seq)
        self._finish(seq, "abort")
        self._emit_finished(seq)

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
        t0 = time.perf_counter()
        sched = self.scheduler.schedule()
        for s in sched.preempted:
            self._emit({"type": "preempted", "id": s.seq_id})
        for s in sched.admitted:
            self._emit({"type": "admitted", "id": s.seq_id, "cached_tokens": s.num_computed})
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
        n_generated = 0
        prompt_tokens = 0
        batch_info = []
        for e in sched.scheduled:
            seq = e.seq
            phase = "decode" if e.is_decode else "prefill"
            if seq.num_computed < seq.prompt_len:
                prompt_tokens += min(e.n_new, seq.prompt_len - seq.num_computed)
            new_ids: list[int] = []
            if seq.seq_id not in sample_rows:
                seq.num_computed += e.n_new  # mid-prompt chunk, nothing to sample yet
                self._register(seq)
            else:
                seq.num_computed += e.n_new
                self._register(seq)  # before sampling: finishing frees the blocks
                tok, lp = sample(logits_by_seq[seq.seq_id][-1], seq.params, seq.generator)
                new_ids = self._append(seq, [(tok, lp)])
            n_generated += len(new_ids)
            batch_info.append({"id": seq.seq_id, "phase": phase, "n": e.n_new})
            if new_ids or seq.is_finished:
                delta = self._text_delta(seq)
                outputs.append(StepOutput(seq, new_ids, delta, seq.is_finished))
                if new_ids:
                    self._emit({"type": "tokens", "id": seq.seq_id, "ids": new_ids,
                                "pieces": [self.tok.token_str(t) for t in new_ids],
                                "n_output": seq.num_output})
                if seq.is_finished:
                    self._emit_finished(seq)

        # ---- metrics + console event
        dt = time.perf_counter() - t0
        m = self.metrics
        m.steps += 1
        m.prompt_tokens += prompt_tokens
        m.generated_tokens += n_generated
        m.window.append((time.perf_counter(), n_generated, sched.num_tokens))
        gen_tps, proc_tps = m.throughput()
        self._emit({
            "type": "step", "step": m.steps, "dt_ms": round(dt * 1000, 2),
            "batch": batch_info, "batch_tokens": sched.num_tokens,
            "running": len(self.scheduler.running), "waiting": len(self.scheduler.waiting),
            "kv_used": self.bm.num_used, "kv_total": self.bm.num_blocks,
            "blocks": self.bm.snapshot() if self.listeners else None,
            "gen_tps": round(gen_tps, 1), "proc_tps": round(proc_tps, 1),
            "prefix_hit_rate": round(self.prefix_hit_rate(), 3),
            "preemptions": self.scheduler.total_preemptions,
        })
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
            elif p.stop:
                tail = self.tok.decode(seq.output_ids[-32:])
                if any(s in tail for s in p.stop):
                    reason = "stop"
            if reason:
                self._finish(seq, reason)
                break
        return added

    def _finish(self, seq: Sequence, reason: str) -> None:
        seq.finish_reason = reason
        seq.finish_time = time.perf_counter()
        self.scheduler.finish(seq)
        self.metrics.finished += 1

    def _emit_finished(self, seq: Sequence) -> None:
        ttft = (seq.first_token_time - seq.arrival) if seq.first_token_time else None
        total = (seq.finish_time - seq.arrival) if seq.finish_time else None
        self._emit({"type": "finished", "id": seq.seq_id, "reason": seq.finish_reason,
                    "n_output": seq.num_output, "ttft_ms": round(ttft * 1000, 1) if ttft else None,
                    "total_ms": round(total * 1000, 1) if total else None,
                    "cached_tokens": seq.cached_tokens, "preemptions": seq.num_preemptions})

    def output_text(self, seq: Sequence) -> str:
        ids = [t for t in seq.output_ids if t != self.tok.eos_id]
        text = self.tok.decode(ids)
        for s in seq.params.stop:
            if s in text:
                text = text[: text.index(s)]
        return text

    def _text_delta(self, seq: Sequence) -> str:
        """Incremental detokenisation: only emit text that is now stable."""
        text = self.output_text(seq)
        if not seq.is_finished:
            if text.endswith("\ufffd"):  # half of a multi-byte character
                return ""
            for s in seq.params.stop:  # hold back a possible partial stop string
                for k in range(len(s) - 1, 0, -1):
                    if text.endswith(s[:k]):
                        text = text[:-k]
                        break
        delta = text[seq.text_offset:]
        seq.text_offset = max(seq.text_offset, len(text))
        return delta

    def prefix_hit_rate(self) -> float:
        q = self.bm.prefix_query_tokens
        return self.bm.prefix_hit_tokens / q if q else 0.0

    def _emit(self, ev: dict) -> None:
        if not self.listeners:
            return
        ev["t"] = time.time()
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:  # a broken listener must never stall the engine
                pass
