"""Dashboard server: python -m infbench.server, then open http://127.0.0.1:8000"""
from __future__ import annotations

import argparse
import json
import queue
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .data import ROOT
from .kvcache import FORMATS
from .speculative import generate, speculate

RESULTS = ROOT / "results"
app = FastAPI(title="LLM inference benchmark")
bench = None                     # set in main()
lock = threading.Lock()          # one generation at a time, or timings would be meaningless


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=800)
    max_new: int = Field(200, ge=8, le=400)
    k: int = Field(4, ge=0, le=8)            # 0 = plain decoding
    temperature: float = Field(0.8, ge=0, le=2)
    kv: str = "fp32"
    seed: int = 0


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.get("/api/info")
def info():
    return {"device": bench.a.device, "speculative": bench.draft is not None, "formats": FORMATS,
            "max_context": bench.target.cfg.max_len}


@app.get("/api/results")
def results():
    return [p.name for p in sorted(RESULTS.glob("*.json"))]


@app.get("/api/results/{name}")
def result(name: str):
    if name not in results():        # only names we listed, so no path can escape the folder
        raise HTTPException(404, "no such result file")
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@app.post("/api/generate")
def run(r: GenerateRequest):
    """Streams one JSON object per token, then a summary."""
    if r.kv not in FORMATS:
        raise HTTPException(422, f"kv must be one of {', '.join(FORMATS)}")
    if r.k and bench.draft is None:
        raise HTTPException(422, "no draft model is loaded, so only plain decoding is available")
    ids = bench.encode(r.prompt)
    if len(ids) + r.max_new + r.k + 1 > bench.target.cfg.max_len:
        raise HTTPException(422, f"prompt plus output must fit in {bench.target.cfg.max_len} tokens")
    q: queue.Queue = queue.Queue()

    def step(s):
        d = {"text": bench.decode([s["token"]]), "kind": s["kind"]}
        if s.get("rejected") is not None:
            d["rejected"] = bench.decode([s["rejected"]])
        q.put(d)

    def work():
        try:
            with lock:
                if r.k:
                    out = speculate(bench.target, bench.draft, ids, r.max_new, r.k, r.temperature, r.kv, r.seed, step)
                else:
                    out = generate(bench.target, ids, r.max_new, r.temperature, r.kv, r.seed, step)
            q.put({"done": True, "ttft_ms": 1e3 * out.ttft, "decode_tps": out.decode_tps,
                   "acceptance": out.acceptance, "kv_bytes": out.kv_bytes, "tokens": len(out.tokens)})
        except Exception as e:       # report it to the page instead of leaving the stream hanging
            q.put({"done": True, "error": f"{type(e).__name__}: {e}"})

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while True:
            d = q.get()
            yield json.dumps(d) + "\n"
            if d.get("done"):
                return

    return StreamingResponse(stream(), media_type="application/x-ndjson")


def main():
    global bench
    import uvicorn

    from .bench import Bench
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--target")
    ap.add_argument("--draft")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    a.quick = True
    bench = Bench(a)
    generate(bench.target, bench.encode("warm up"), 8)
    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
