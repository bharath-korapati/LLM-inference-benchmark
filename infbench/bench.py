"""Benchmark harness. Writes one JSON file that the dashboard reads.

CPU, models in this repo:
  python -m infbench.bench --out results/cpu.json
CUDA, open-weight models:
  python -m infbench.bench --device cuda --target Qwen/Qwen2.5-1.5B-Instruct \\
      --draft Qwen/Qwen2.5-0.5B-Instruct --usd-per-hour 1.00 --out results/gpu.json

Timed configurations are interleaved (every configuration runs once per prompt or
repeat) so slow drift in machine load does not favour one of them.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import batching, metrics, profiling, quantize
from .data import ROOT, load_corpus
from .kvcache import FORMATS
from .model import LM, enable_nvtx, load_hf
from .speculative import generate, speculate, sync

SUITES = ("grid", "speculative", "kv", "batching", "weights", "profile", "demo")
DEMO_PROMPTS = ["ROMEO:\nBut soft, what light", "KING RICHARD III:\nNow is the", "JULIET:\nO gentle night,"]


class Bench:
    def __init__(self, a):
        self.a = a
        dtype = torch.float16 if a.device.startswith("cuda") else torch.float32
        if a.target:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.target)
            text = (ROOT / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
            n = int(0.9 * len(text))
            self.encode, self.decode = (lambda s: tok(s, add_special_tokens=False)["input_ids"]), tok.decode
            self.train = torch.tensor(self.encode(text[:200_000]))
            self.val = torch.tensor(self.encode(text[n:]))
            self.target = load_hf(a.target, a.device, dtype)
            self.draft = load_hf(a.draft, a.device, dtype) if a.draft else None
        else:
            tok, self.train, self.val = load_corpus()
            self.encode, self.decode = tok.encode, tok.decode
            self.target = LM.load(ROOT / "checkpoints" / "target.pt", a.device, dtype)
            self.draft = LM.load(ROOT / "checkpoints" / "draft.pt", a.device, dtype)
        self.ctx = min(512, self.target.cfg.max_len)
        self.best_k = 4                              # replaced by the measured best in speculative()

    def prompts(self, n, length):
        """Evenly spaced windows of held-out text."""
        step = (len(self.val) - length) // n
        return [self.val[i * step:i * step + length].tolist() for i in range(n)]

    def windows(self, n, ids=None):
        ids = self.val if ids is None else ids
        n = min(n, (len(ids) - 1) // self.ctx)
        x = torch.stack([ids[i * self.ctx:(i + 1) * self.ctx] for i in range(n)])
        y = torch.stack([ids[i * self.ctx + 1:(i + 1) * self.ctx + 1] for i in range(n)])
        return x, y

    @torch.inference_mode()
    def quality(self, model, kv=None, reference=None, n=32):
        """Held-out loss, and agreement with reference top-1 predictions."""
        x, y = self.windows(8 if self.a.quick else n)
        loss, tops, i = 0.0, [], 0
        for xb, yb in zip(x.split(4), y.split(4)):
            xb, yb = xb.to(model.device), yb.to(model.device)
            cache = model.new_cache(len(xb), self.ctx, kv) if kv else None
            out = model(xb, cache).float()
            loss += F.cross_entropy(out.flatten(0, 1), yb.flatten(), reduction="sum").item()
            tops.append(out.argmax(-1).cpu())
        top = torch.cat(tops)
        agree = None if reference is None else (top == reference).float().mean().item()
        return loss / y.numel(), agree, top

    # ---- suites -------------------------------------------------------------

    @torch.inference_mode()
    def grid(self):
        """TTFT, throughput and token latency across batch size and context length."""
        new = 32 if self.a.quick else 64
        reps = 1 if self.a.quick else 5
        cells = [(b, c) for c in (64, 192, 384) for b in (1, 2, 4, 8, 16)]
        raw = {c: {"ttft": [], "steps": [], "total": []} for c in cells}
        peak = {}
        for rep in range(reps + 1):                 # the first pass is warm-up and is dropped
            for b, c in cells:
                x = torch.tensor(self.prompts(b, c), device=self.target.device)
                cache = self.target.new_cache(b, c + new)
                metrics.reset_peak(self.a.device)
                sync(self.a.device)
                t0 = t = time.perf_counter()
                tok = self.target(x, cache, last_only=True)[:, -1].argmax(-1, keepdim=True)
                tok.cpu()
                ttft = time.perf_counter() - t0
                steps, t = [], time.perf_counter()
                for _ in range(new - 1):
                    tok = self.target(tok, cache, last_only=True)[:, -1].argmax(-1, keepdim=True)
                    tok.cpu()                        # waits for the device, like streaming would
                    now = time.perf_counter()
                    steps.append(now - t)
                    t = now
                if rep:
                    raw[b, c]["ttft"].append(ttft)
                    raw[b, c]["steps"] += steps
                    raw[b, c]["total"].append(t - t0)
                    peak[b, c] = (metrics.peak_gpu_bytes(self.a.device), cache.allocated_bytes())
        out = []
        for (b, c), r in raw.items():
            tps = b * new * reps / sum(r["total"])
            out.append({"batch": b, "context": c, "new_tokens": new, "repeats": reps,
                        "ttft_ms": 1e3 * metrics.percentile(r["ttft"], 50),
                        "tok_p50_ms": 1e3 * metrics.percentile(r["steps"], 50),
                        "tok_p95_ms": 1e3 * metrics.percentile(r["steps"], 95),
                        "tps": tps, "decode_tps": b * len(r["steps"]) / sum(r["steps"]),
                        "peak_gpu_bytes": peak[b, c][0], "kv_bytes": peak[b, c][1]})
        return out

    def speculative(self):
        if self.draft is None:
            return None
        n, new = (3, 48) if self.a.quick else (16, 128)
        ks, temps = (0, 1, 2, 3, 4, 6, 8), (0.0, 0.8)
        ps = self.prompts(n + 1, 64)
        runs = {(k, t): [] for k in ks for t in temps}
        same = {k: 0 for k in ks}
        for i, p in enumerate(ps):
            for t in temps:
                ref = None
                for k in ks:
                    r = (generate(self.target, p, new, t, seed=i) if k == 0 else
                         speculate(self.target, self.draft, p, new, k, t, seed=i))
                    if i == 0:
                        continue                     # warm-up prompt
                    runs[k, t].append(r)
                    if t == 0:
                        ref = r.tokens if k == 0 else ref
                        same[k] += r.tokens == ref
        out = []
        for (k, t), rs in runs.items():
            base = runs[0, t]
            tps = sum(len(r.tokens) - 1 for r in rs) / sum(r.times[-1] - r.ttft for r in rs)
            btps = sum(len(r.tokens) - 1 for r in base) / sum(r.times[-1] - r.ttft for r in base)
            ratios = [r.decode_tps / b.decode_tps for r, b in zip(rs, base)]
            prop = sum(x[0] for r in rs for x in r.rounds)
            out.append({"k": k, "temperature": t, "prompts": len(rs), "new_tokens": new, "decode_tps": tps,
                        "speedup": tps / btps, "speedup_min": min(ratios), "speedup_max": max(ratios),
                        "acceptance": sum(x[1] for r in rs for x in r.rounds) / prop if k else None,
                        "tokens_per_round": sum(len(r.tokens) - 1 for r in rs) / sum(len(r.rounds) for r in rs) if k else 1.0,
                        "ttft_ms": 1e3 * metrics.percentile([r.ttft for r in rs], 50),
                        "e2e_p50_ms": 1e3 * metrics.percentile([r.total for r in rs], 50),
                        "e2e_p95_ms": 1e3 * metrics.percentile([r.total for r in rs], 95),
                        "identical_to_baseline": same[k] if t == 0 else None})
        self.best_k = max((r for r in out if r["k"]), key=lambda r: r["speedup"])["k"]
        return out

    def kv(self):
        n, new, ctx = (2, 32, 384) if self.a.quick else (8, 96, 384)
        ps = self.prompts(n + 1, ctx)
        runs = {f: [] for f in FORMATS}
        for i, p in enumerate(ps):
            for f in FORMATS:
                r = generate(self.target, p, new, kv=f)
                if i:
                    runs[f].append(r)
        _, _, ref = self.quality(self.target, "fp32")
        out = []
        for f in FORMATS:
            loss, agree, _ = self.quality(self.target, f, ref)
            rs = runs[f]
            steps = [b - a for r in rs for a, b in zip(r.times, r.times[1:])]
            cache = self.target.new_cache(1, 1, f)
            out.append({"format": f, "bytes_per_token": cache.bytes_per_token(), "val_loss": loss,
                        "top1_agreement": agree, "context": ctx, "new_tokens": new, "prompts": n,
                        "decode_tps": sum(len(r.tokens) - 1 for r in rs) / sum(r.times[-1] - r.ttft for r in rs),
                        "ttft_ms": 1e3 * metrics.percentile([r.ttft for r in rs], 50),
                        "tok_p50_ms": 1e3 * metrics.percentile(steps, 50),
                        "tok_p95_ms": 1e3 * metrics.percentile(steps, 95)})
        return out

    def batching(self):
        n = 12 if self.a.quick else 48
        slots = 8
        # Calibrate offered load to this machine, so "light" and "heavy" mean the same on CPU and GPU.
        probe = batching.make_workload(self.val, 16, 1e9, seed=99)
        done, _ = batching.serve(self.target, probe, slots, "continuous")
        capacity = len(done) / max(r.done for r in done)
        out = {"slots": slots, "requests": n, "capacity_rps": capacity, "runs": []}
        seeds = 1 if self.a.quick else 3
        for load in (0.5, 0.8, 1.2):
            for policy in ("static", "continuous"):
                done, timeline, busy, spans = [], None, [], []
                for seed in range(seeds):
                    work = batching.make_workload(self.val, n, load * capacity, seed=seed)
                    d, b = batching.serve(self.target, work, slots, policy)
                    done += d
                    busy += b
                    spans.append(max(r.done for r in d) - min(r.arrival for r in d))
                    if seed == 0:
                        timeline = [{"id": r.id, "slot": r.slot, "arrival": r.arrival, "start": r.start,
                                     "first": r.first, "done": r.done, "tokens": len(r.tokens)} for r in d]
                ttft = [1e3 * (r.first - r.arrival) for r in done]
                e2e = [1e3 * (r.done - r.arrival) for r in done]
                out["runs"].append({
                    "load": load, "policy": policy, "requests": len(done), "seeds": seeds,
                    "tps": sum(len(r.tokens) for r in done) / sum(spans),
                    "ttft_p50_ms": metrics.percentile(ttft, 50), "ttft_p95_ms": metrics.percentile(ttft, 95),
                    "e2e_p50_ms": metrics.percentile(e2e, 50), "e2e_p95_ms": metrics.percentile(e2e, 95),
                    "busy_slots": sum(b[1] for b in busy) / len(busy) / slots, "timeline": timeline})
        return out

    def weights(self):
        calib = self.windows(8 if self.a.quick else 32, self.train)[0].split(4)
        stats = quantize.collect(self.target, calib)
        loss, _, ref = self.quality(self.target)
        size = quantize.packed_bytes(self.target)
        out = [{"method": "none", "bits": 16, "val_loss": loss, "top1_agreement": 1.0, "packed_bytes": size}]
        group = 32
        for bits in (8, 4, 3):
            for m in quantize.METHODS:
                q = quantize.quantize(self.target, m, bits, group, stats=stats)
                loss, agree, _ = self.quality(q, reference=ref)
                out.append({"method": m, "bits": bits, "group": group, "val_loss": loss, "top1_agreement": agree,
                            "packed_bytes": quantize.packed_bytes(self.target, bits, group)})
                del q
        return out

    def profile(self):
        out = {"points": []}
        for name, m in (("target", self.target), ("draft", self.draft)):
            if m is None:
                continue
            ctx, new = 256, 64
            times = []
            for p in self.prompts(5, ctx):
                r = generate(m, p, new)
                times += [b - a for a, b in zip(r.times, r.times[1:])]
            step = metrics.percentile(times, 50)
            need = profiling.bytes_per_decode_step(m, ctx + new // 2, m.new_cache(1, 1).bytes_per_token())
            bw = profiling.read_bandwidth(self.a.device, min(need, 2**30))
            out["points"].append({"model": name, "read_bandwidth_bytes_s": bw, "step_ms": 1e3 * step, "bytes_per_step": need,
                                  "bandwidth_floor_ms": 1e3 * need / bw, "share_of_bandwidth": need / step / bw})
        out["ops"] = {f: profiling.op_breakdown(self.target, self.prompts(1, 384)[0], kv=f) for f in ("fp32", "int8")}
        return out

    def demo(self):
        """Recorded runs, so the dashboard can replay them without a server."""
        if self.draft is None:
            return None
        out = []
        for text in DEMO_PROMPTS:
            ids = self.encode(text)
            generate(self.target, ids, 16)
            base = generate(self.target, ids, 200, 0.8, seed=1)
            spec = speculate(self.target, self.draft, ids, 200, self.best_k, 0.8, seed=1)
            out.append({"prompt": text, "k": self.best_k, "temperature": 0.8,
                        "baseline": self.pack(base), "speculative": self.pack(spec)})
        return out

    def pack(self, r):
        trace = r.trace or [{"token": t, "kind": "target"} for t in r.tokens]
        steps = []
        for s, t in zip(trace, r.times):
            d = {"text": self.decode([s["token"]]), "kind": s["kind"], "t": round(t, 5)}
            if s.get("rejected") is not None:
                d["rejected"] = self.decode([s["rejected"]])
            steps.append(d)
        return {"steps": steps, "ttft_ms": 1e3 * r.ttft, "decode_tps": r.decode_tps,
                "acceptance": r.acceptance, "kv_bytes": r.kv_bytes}


def environment(a, b):
    d = {"date": datetime.date.today().isoformat(), "device": a.device, "torch": torch.__version__,
         "python": platform.python_version(), "threads": torch.get_num_threads(), "quick": a.quick}
    if a.device.startswith("cuda"):
        d["hardware"] = torch.cuda.get_device_name()
    else:
        d["hardware"] = platform.processor() or platform.machine()
        try:
            names = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
            d["hardware"] = f"{names[0]}, {len(names)} vCPU"
        except (OSError, IndexError):
            pass
    for role, m in (("target", b.target), ("draft", b.draft)):
        if m is not None:
            d[role] = {"name": getattr(a, role) or f"checkpoints/{role}.pt", "dtype": str(m.dtype)[6:],
                       "params": sum(p.numel() for p in m.parameters()), "weight_bytes": m.weight_bytes()}
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target", help="open-weight checkpoint (folder or Hub name); default: the model in this repo")
    ap.add_argument("--draft", help="smaller checkpoint with the same tokenizer")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--usd-per-hour", type=float, default=0.10, help="hardware price used for cost per 1M tokens")
    ap.add_argument("--quick", action="store_true", help="small sample sizes, for a smoke test")
    ap.add_argument("--nvtx", action="store_true", help="emit NVTX ranges for Nsight Systems")
    ap.add_argument("--out", default="results/run.json")
    a = ap.parse_args()
    suites = a.suites.split(",")
    if bad := set(suites) - set(SUITES):
        ap.error(f"unknown suites: {', '.join(sorted(bad))}")
    enable_nvtx(a.nvtx)
    torch.manual_seed(0)
    b = Bench(a)
    out = {"env": environment(a, b), "usd_per_hour": a.usd_per_hour}
    for s in suites:
        t = time.time()
        out[s] = getattr(b, s)()
        print(f"{s}: {time.time() - t:.0f}s", flush=True)
        path = Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))      # saved after every suite
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
