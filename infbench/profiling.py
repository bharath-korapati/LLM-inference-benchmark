"""Where does the time go, and is decode limited by memory bandwidth?

Two tools:
  bandwidth  measures read bandwidth on this device and compares it with the bytes
             a decode step must read (weights + KV cache). Works on CPU and CUDA.
  nsys       summarises an Nsight Systems capture exported to SQLite. Needs a
             capture from an NVIDIA GPU; see scripts/profile_nsight.sh.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time

import torch

from .speculative import sync


@torch.inference_mode()
def read_bandwidth(device="cpu", size=512 * 2**20, repeats=30):
    """Best-of-N bytes per second for summing `size` bytes.

    Pass the bytes a decode step reads. A fixed large array would measure DRAM, while a
    small model can sit in the CPU's last-level cache, which is faster.
    """
    x = torch.ones(int(size) // 4, dtype=torch.float32, device=device)
    best = float("inf")
    for _ in range(repeats):
        sync(device)
        t = time.perf_counter()
        x.sum()
        sync(device)
        best = min(best, time.perf_counter() - t)
    return x.numel() * 4 / best


def bytes_per_decode_step(model, cache_tokens, kv_bytes_per_token):
    """Bytes read once per step. The embedding is excluded: only one row is looked up."""
    emb = model.model.embed_tokens.weight
    w = model.weight_bytes()
    if not model.cfg.tie_embeddings:
        w -= emb.numel() * emb.element_size()
    return w + cache_tokens * kv_bytes_per_token


def op_breakdown(model, prompt, steps=32, kv="fp32", top=8):
    """Self-time per operator over decode steps only, from the PyTorch profiler."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU]
    if model.device.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    with torch.inference_mode():
        cache = model.new_cache(1, len(prompt) + steps, kv)
        model(torch.tensor([prompt], device=model.device), cache, last_only=True)
        x = torch.tensor([[0]], device=model.device)
        with profile(activities=acts) as prof:
            for _ in range(steps):
                model(x, cache, last_only=True)
    gpu = model.device.type == "cuda"
    rows = [(e.key, e.self_device_time_total if gpu else e.self_cpu_time_total) for e in prof.key_averages()]
    total = sum(t for _, t in rows) or 1
    rows = sorted(rows, key=lambda r: -r[1])
    out = [{"op": k, "share": t / total} for k, t in rows[:top]]
    out.append({"op": "other", "share": sum(t for _, t in rows[top:]) / total})
    return out


def summarize_nsys(path, top=15):
    """Kernel totals, GPU busy fraction, and kernel launches per NVTX range.

    Attribution uses launch time: CUDA calls are asynchronous, so a kernel belongs to
    the range that was open on the CPU when it was launched, not when it ran.
    """
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise ValueError("no GPU kernels in this capture; was it recorded with --trace=cuda,nvtx?")
    kernels = [{"kernel": n, "calls": c, "ms": ns / 1e6} for n, c, ns in db.execute(
        """select s.value, count(*), sum(k.end - k.start) from CUPTI_ACTIVITY_KIND_KERNEL k
           join StringIds s on s.id = k.shortName group by s.value order by 3 desc""")]
    total = sum(k["ms"] for k in kernels)
    for k in kernels:
        k["share"] = k["ms"] / total
    busy, span_end, first = 0, None, None
    for a, b in db.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
        first = a if first is None else first
        if span_end is None or a > span_end:
            busy, span_end = busy + b - a, b
        elif b > span_end:
            busy, span_end = busy + b - span_end, b
    ranges = []
    if {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME"} <= tables:
        ranges = [{"range": n, "kernels": c, "gpu_ms": ns / 1e6} for n, c, ns in db.execute(
            """select coalesce(n.text, s.value), count(*), sum(k.end - k.start)
               from CUPTI_ACTIVITY_KIND_KERNEL k
               join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId
               join NVTX_EVENTS n on n.globalTid = r.globalTid and n.start <= r.start and n.end >= r.end
               left join StringIds s on s.id = n.textId
               group by 1 order by 3 desc""")]
    db.close()
    return {"kernels": kernels[:top], "kernel_ms": total,
            "gpu_busy": busy / (span_end - first) if span_end and span_end > first else None, "ranges": ranges}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("nsys")
    n.add_argument("sqlite")
    b = sub.add_parser("bandwidth")
    b.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "nsys":
        print(json.dumps(summarize_nsys(a.sqlite), indent=2))
    else:
        print(f"{read_bandwidth(a.device) / 1e9:.1f} GB/s")


if __name__ == "__main__":
    main()
