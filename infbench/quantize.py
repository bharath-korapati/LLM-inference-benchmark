"""Weight quantisation: round-to-nearest, GPTQ and AWQ-style scaling.

All three use symmetric integers with one scale per group of input channels.
Weights are written back as floats ("fake quant"), so quality is exact but speed
is unchanged. Low-bit speed-ups need dedicated integer kernels, which are out of
scope. `packed_bytes` reports the size a packed checkpoint would have.

The embedding and lm_head stay in full precision, as GPTQ and AWQ releases do.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

METHODS = ("rtn", "gptq", "awq")


def targets(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and n != "lm_head"}


def group_scale(w, bits):
    return (w.abs().amax(-1, keepdim=True) / (2 ** (bits - 1) - 1)).clamp(min=1e-8)


def fake_quant(w, bits, group):
    """Round-to-nearest. w is [out, in]; scales are shared by `group` inputs."""
    qmax = 2 ** (bits - 1) - 1
    parts = []
    for g in w.split(group, 1):
        s = group_scale(g, bits)
        parts.append((g / s).round().clamp(-qmax, qmax) * s)
    return torch.cat(parts, 1)


@torch.no_grad()
def collect(model, batches):
    """Per layer: Hessian X'X / n, and mean |activation| per input channel."""
    stats, hooks = {}, []

    def hook(name):
        def f(_, inp):
            x = inp[0].detach().float().flatten(0, -2)
            s = stats.setdefault(name, {"H": 0, "abs": 0, "n": 0})
            s["H"] = s["H"] + x.T @ x
            s["abs"] = s["abs"] + x.abs().sum(0)
            s["n"] += len(x)
        return f

    for n, m in targets(model).items():
        hooks.append(m.register_forward_pre_hook(hook(n)))
    try:
        for b in batches:
            model(b.to(model.device))
    finally:
        for h in hooks:
            h.remove()
    return {k: {"H": s["H"] / s["n"], "abs": s["abs"] / s["n"]} for k, s in stats.items()}


def gptq(W, H, bits, group, damp=0.01):
    """GPTQ (Frantar et al. 2022): quantise input channels in order and push each
    channel's rounding error onto the channels that are not yet quantised."""
    W, H = W.clone().double(), H.clone().double()
    n = W.shape[1]
    dead = H.diag() == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    d = torch.arange(n, device=W.device)
    H[d, d] += damp * H.diag().mean()
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    qmax = 2 ** (bits - 1) - 1
    Q = torch.zeros_like(W)
    for a in range(0, n, group):
        b = min(a + group, n)
        s = group_scale(W[:, a:b], bits)[:, 0]
        err = torch.zeros(W.shape[0], b - a, dtype=W.dtype, device=W.device)
        for i in range(a, b):
            q = (W[:, i] / s).round().clamp(-qmax, qmax) * s
            Q[:, i] = q
            e = (W[:, i] - q) / U[i, i]
            W[:, i:b] -= e[:, None] * U[i, i:b][None]
            err[:, i - a] = e
        W[:, b:] -= err @ U[a:b, b:]
    return Q


def awq(W, H, mean_abs, bits, group, grid=20):
    """AWQ-style scaling (Lin et al. 2023): enlarge channels with large activations
    before rounding and undo it after. The exponent is searched to minimise output error.
    Simplified: searched per layer, without AWQ's weight clipping step."""
    W, H = W.float(), H.float()
    best, best_err = None, float("inf")
    base = mean_abs.float().clamp(min=1e-5)
    for i in range(grid):
        s = base ** (i / grid)
        s = s / s.log().mean().exp()
        Q = fake_quant(W * s, bits, group) / s
        E = Q - W
        err = float(((E @ H) * E).sum())        # E||(Q-W)x||^2 from the Hessian
        if err < best_err:
            best, best_err = Q, err
    return best


@torch.no_grad()
def quantize(model, method, bits=4, group=32, calib=None, stats=None):
    """Return a quantised copy of the model."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method != "rtn" and stats is None:
        if calib is None:
            raise ValueError(f"{method} needs calibration batches")
        stats = collect(model, calib)
    out = copy.deepcopy(model)
    for n, m in targets(out).items():
        W = m.weight.data
        if method == "rtn":
            Q = fake_quant(W.float(), bits, group)
        elif method == "gptq":
            Q = gptq(W, stats[n]["H"], bits, group)
        else:
            Q = awq(W, stats[n]["H"], stats[n]["abs"], bits, group)
        m.weight.data = Q.to(W.dtype)
    return out


def packed_bytes(model, bits=None, group=32, float_bytes=2):
    """Checkpoint size if quantised layers are packed and the rest stays at fp16."""
    if bits is None:
        return sum(p.numel() for p in model.parameters()) * float_bytes
    quant = {id(m.weight) for m in targets(model).values()}
    total = 0
    for p in model.parameters():
        if id(p) in quant:
            groups = -(-p.shape[1] // group) * p.shape[0]
            total += p.numel() * bits / 8 + groups * float_bytes
        else:
            total += p.numel() * float_bytes
    return int(total)
