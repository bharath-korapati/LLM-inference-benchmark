"""Static versus continuous batching on the same engine and the same workload.

Static: take up to B waiting requests, run them together, and release the batch
only when its longest request is done. Finished rows keep occupying their slot.
Continuous: whenever a slot frees up, prefill the next waiting request into it
and go on decoding. Prefill blocks decode (no chunked prefill).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .model import span
from .speculative import sync


@dataclass
class Request:
    id: int
    arrival: float
    prompt: list
    max_new: int
    tokens: list = field(default_factory=list)
    start: float = 0.0
    first: float = 0.0
    done: float = 0.0
    slot: int = -1


def make_workload(ids, n, rate, seed=0, prompt_range=(32, 160), new_range=(8, 128)):
    """Poisson arrivals with uniformly random prompt and output lengths."""
    g = torch.Generator().manual_seed(seed)
    gaps = torch.empty(n).exponential_(rate, generator=g)
    arrivals = (gaps.cumsum(0) - gaps[0]).tolist()
    reqs = []
    for i in range(n):
        p = int(torch.randint(prompt_range[0], prompt_range[1] + 1, (1,), generator=g))
        m = int(torch.randint(new_range[0], new_range[1] + 1, (1,), generator=g))
        s = int(torch.randint(0, len(ids) - p, (1,), generator=g))
        reqs.append(Request(i, arrivals[i], ids[s:s + p].tolist(), m))
    return reqs


@torch.inference_mode()
def serve(model, requests, slots, policy="continuous", kv="fp32"):
    """Run the workload in real time. Returns (finished requests, busy-slot samples)."""
    if policy not in ("static", "continuous"):
        raise ValueError("policy must be 'static' or 'continuous'")
    dev = model.device
    queue = sorted(requests, key=lambda r: r.arrival)
    cache = model.new_cache(slots, max(len(r.prompt) + r.max_new for r in queue), kv)
    active, done, busy = {}, [], []
    sync(dev)
    t0 = time.perf_counter()
    clock = lambda: time.perf_counter() - t0

    def admit(batch, free):
        now = clock()
        for r, s in zip(batch, free):
            r.slot, r.start = s, now
            cache.reset_row(s)
        n = [len(r.prompt) for r in batch]
        x = torch.zeros(len(batch), max(n), dtype=torch.long, device=dev)
        for i, r in enumerate(batch):
            x[i, :n[i]] = torch.tensor(r.prompt, device=dev)
        with span("prefill"):
            first = model(x, cache, rows=[r.slot for r in batch], lengths=n, last_only=True)[:, -1].argmax(-1).tolist()
        now = clock()
        for r, t in zip(batch, first):
            r.tokens.append(t)
            r.first = now
            if len(r.tokens) >= r.max_new:
                r.done = now
                done.append(r)
            else:
                active[r.slot] = r

    while queue or active:
        now = clock()
        waiting = [r for r in queue if r.arrival <= now]
        free = [s for s in range(slots) if s not in active]
        if waiting and free and (policy == "continuous" or not active):
            batch = waiting[:len(free)]
            queue = [r for r in queue if r not in batch]
            admit(batch, free)
            members = [r.slot for r in batch]
        if not active:
            if queue:
                time.sleep(max(0.0, min(queue[0].arrival - clock(), 0.002)))
            continue
        # Static batching keeps computing finished rows until the batch ends.
        rows = sorted(active) if policy == "continuous" else members
        last = torch.tensor([[active[s].tokens[-1]] if s in active else [0] for s in rows], device=dev)
        for s in rows:
            if s not in active:
                cache.lens[s] -= 1      # finished row: do the work, keep the length fixed
        with span("decode"):
            nxt = model(last, cache, rows=rows, last_only=True)[:, -1].argmax(-1).tolist()
        now = clock()
        busy.append([round(now, 4), len(active)])
        for s, t in zip(rows, nxt):
            r = active.get(s)
            if r is None:
                continue
            r.tokens.append(t)
            if len(r.tokens) >= r.max_new:
                r.done = now
                done.append(r)
                del active[s]
    return sorted(done, key=lambda r: r.id), busy
