"""Plain and speculative decoding (Leviathan et al. 2023, Chen et al. 2023).

The draft proposes k tokens, the target scores them all in one forward pass, and
each is accepted with probability min(1, p_target / p_draft). On a rejection the
replacement comes from the normalised residual max(0, p_target - p_draft), which
keeps the output distribution identical to sampling from the target alone.
temperature=0 is the greedy special case.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .model import span


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def probs(logits, temperature):
    """Last-dim distribution. Greedy is a one-hot at the argmax."""
    if temperature <= 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    return torch.softmax(logits.float() / temperature, -1)


def pick(p, temperature, gen):
    if temperature <= 0:
        return int(p.argmax())
    return int(torch.multinomial(p, 1, generator=gen))


@dataclass
class Result:
    tokens: list
    ttft: float
    total: float
    times: list                                  # seconds since start at which each token was available
    rounds: list = field(default_factory=list)   # speculative: [proposed, accepted] per round
    trace: list = field(default_factory=list)    # speculative: what the playground displays
    kv_bytes: int = 0

    @property
    def decode_tps(self):
        """Tokens per second after the first token."""
        return (len(self.tokens) - 1) / max(self.times[-1] - self.ttft, 1e-9)

    @property
    def acceptance(self):
        n = sum(r[0] for r in self.rounds)
        return sum(r[1] for r in self.rounds) / n if n else None


@torch.inference_mode()
def generate(target, prompt, max_new, temperature=0.0, kv="fp32", seed=0, on_step=None):
    gen = torch.Generator(target.device).manual_seed(seed)
    cache = target.new_cache(1, len(prompt) + max_new, kv)
    ids = torch.tensor([prompt], device=target.device)
    sync(target.device)
    t0 = time.perf_counter()
    with span("prefill"):
        logits = target(ids, cache, last_only=True)[0, -1]
        tok = pick(probs(logits, temperature), temperature, gen)
    out, times = [tok], [time.perf_counter() - t0]
    if on_step:
        on_step({"token": tok, "kind": "target"})
    while len(out) < max_new:
        with span("decode"):
            logits = target(torch.tensor([[tok]], device=target.device), cache, last_only=True)[0, -1]
            tok = pick(probs(logits, temperature), temperature, gen)
        out.append(tok)
        times.append(time.perf_counter() - t0)
        if on_step:
            on_step({"token": tok, "kind": "target"})
    return Result(out, times[0], times[-1], times, kv_bytes=cache.used_bytes())


@torch.inference_mode()
def speculate(target, draft, prompt, max_new, k=4, temperature=0.0, kv="fp32", seed=0, on_step=None):
    if target.cfg.vocab_size != draft.cfg.vocab_size:
        raise ValueError("target and draft must share a vocabulary")
    if k < 1:
        raise ValueError("k must be at least 1")
    dev = target.device
    gen = torch.Generator(dev).manual_seed(seed)
    cap = len(prompt) + max_new + k + 1
    tc, dc = target.new_cache(1, cap, kv), draft.new_cache(1, cap)
    ids = torch.tensor([prompt], device=dev)
    sync(dev)
    t0 = time.perf_counter()
    with span("prefill"):
        tok = pick(probs(target(ids, tc, last_only=True)[0, -1], temperature), temperature, gen)
    out, times = [tok], [time.perf_counter() - t0]
    trace, rounds = [{"token": tok, "kind": "target"}], []
    if on_step:
        on_step(trace[-1])
    with span("draft_prefill"):
        draft(ids, dc, last_only=True)
    seq = list(prompt) + [tok]          # both caches always hold a prefix of seq
    while len(out) < max_new:
        n = min(k, max_new - len(out) - 1)   # the target adds one token itself
        proposed, qs = [], []
        with span("draft"):
            for _ in range(n):
                feed = (seq + proposed)[dc.lens[0]:]
                q = probs(draft(torch.tensor([feed], device=dev), dc, last_only=True)[0, -1], temperature)
                qs.append(q)
                proposed.append(pick(q, temperature, gen))
        with span("verify"):
            feed = torch.tensor([[seq[-1]] + proposed], device=dev)
            P = probs(target(feed, tc)[0], temperature)
        accepted, fix = 0, None
        for i, d in enumerate(proposed):
            p, q = P[i], qs[i]
            if temperature <= 0:
                ok = bool(p[d] > 0)
            else:
                ok = float(torch.rand((), device=dev, generator=gen)) * float(q[d]) < float(p[d])
            if ok:
                accepted += 1
                continue
            r = (p - q).clamp(min=0)
            fix = pick(r / r.sum() if r.sum() > 0 else p, temperature, gen)
            break
        if fix is None:
            fix = pick(P[n], temperature, gen)   # bonus token: every proposal was accepted
        new = proposed[:accepted] + [fix]
        tc.truncate(len(seq) + accepted)
        dc.truncate(min(dc.lens[0], len(seq) + accepted))
        seq += new
        out += new
        now = time.perf_counter() - t0
        times += [now] * len(new)                # tokens of one round arrive together
        if n:
            rounds.append([n, accepted])
        steps = [{"token": t, "kind": "draft"} for t in proposed[:accepted]]
        steps.append({"token": fix, "kind": "target",
                      "rejected": proposed[accepted] if accepted < n else None})
        trace += steps
        if on_step:
            for s in steps:
                on_step(s)
    return Result(out, times[0], times[-1], times, rounds, trace, tc.used_bytes() + dc.used_bytes())
