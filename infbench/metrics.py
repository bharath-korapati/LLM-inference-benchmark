from __future__ import annotations

import torch


def percentile(xs, q):
    """Linear interpolation between closest ranks (same as numpy's default)."""
    xs = sorted(xs)
    if not xs:
        raise ValueError("no samples")
    i = (len(xs) - 1) * q / 100
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def cost_per_million(tokens_per_second, usd_per_hour):
    """Cost of 1M generated tokens on hardware billed by the hour at full use."""
    return usd_per_hour / 3600 / tokens_per_second * 1e6


def reset_peak(device):
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_gpu_bytes(device):
    """Peak allocated GPU memory, or None on CPU, where there is nothing to report."""
    return torch.cuda.max_memory_allocated() if torch.device(device).type == "cuda" else None
