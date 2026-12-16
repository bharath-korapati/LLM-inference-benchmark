# LLM inference benchmark

[![tests](https://github.com/bharath-korapati/LLM-inference-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/bharath-korapati/LLM-inference-benchmark/actions/workflows/tests.yml)

**[See the demo with recorded results](https://bharath-korapati.github.io/LLM-inference-benchmark/)**

A PyTorch inference engine, benchmark harness and web dashboard for four optimizations: speculative decoding, KV-cache quantization (FP8, INT8, INT4), continuous batching, and weight quantization (GPTQ, AWQ-style).

![Dashboard](docs/dashboard.png)

## Results so far

Measured on a 2-vCPU Intel Xeon with a 7.5M-parameter character-level model trained in this repo. **No GPU numbers have been recorded yet.** These results show how each technique behaves, and they do not predict GPU speeds.

| Technique | Result | Cost |
|---|---|---|
| Speculative decoding, k = 2 | 1.31× decode speed, greedy output identical to plain decoding | Slower than plain decoding from k = 6 |
| INT8 KV cache | 3.9× smaller than FP32, 99.7% of top-1 predictions unchanged | 28% lower decode speed in this engine |
| Continuous batching, 120% load | P95 time to first token 3,677 → 1,255 ms, throughput 475 → 676 tokens/s | None measured against static batching |
| GPTQ 4-bit weights | 3.5× smaller than FP16, 97.0% of top-1 predictions unchanged | Quality and size only, no speed-up |

Method, full tables and limits: [docs/REPORT.md](docs/REPORT.md).

## Run the dashboard

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS, Linux
pip install -r requirements.txt
python -m infbench.server
```

Open http://127.0.0.1:8000. Type a prompt and watch plain and speculative decoding run one after the other, with accepted and rejected draft tokens marked. Trained models are included, so nothing else needs downloading.

To look at the recorded results only, open `docs/index.html` in a browser. It needs no server or Python.

## Run the benchmarks

```
python -m infbench.bench --out results/cpu.json       # about 5 minutes on 2 vCPUs
python -m infbench.bench --quick --out results/q.json # about 1 minute, small samples
python scripts/build_static.py                        # refresh docs/index.html
python -m pytest                                      # 24 tests
```

### On an NVIDIA GPU with open-weight models

Install a CUDA build of PyTorch, then:

```
python -m infbench.bench --device cuda --target Qwen/Qwen2.5-1.5B-Instruct --draft Qwen/Qwen2.5-0.5B-Instruct --usd-per-hour <your GPU price> --out results/gpu.json
```

The new file appears in the dashboard's Results menu. Qwen2, Qwen2.5 and Llama-architecture checkpoints without RoPE scaling are supported, and others are refused with an error. The target and draft must share a tokenizer.

Kernel profile with NVIDIA Nsight Systems (needs `nsys` and bash):

```
scripts/profile_nsight.sh --target Qwen/Qwen2.5-1.5B-Instruct --draft Qwen/Qwen2.5-0.5B-Instruct
```

### What has been tested

| Part | Status |
|---|---|
| All techniques, harness and dashboard on CPU | Run and measured |
| Open-weight model loading | Logits match Hugging Face Transformers on small random Qwen2 and Llama models. Not yet run with downloaded weights |
| CUDA path and peak GPU memory | Written, not yet run on a GPU |
| Nsight script | Not yet run. Its summary code is tested on a synthetic capture |

## Layout

| Path | Contents |
|---|---|
| `infbench/model.py` | Llama/Qwen2-style decoder and checkpoint loading |
| `infbench/kvcache.py` | KV cache in FP32, FP16, FP8, INT8, INT4 |
| `infbench/speculative.py` | Plain and speculative decoding |
| `infbench/batching.py` | Static and continuous batching |
| `infbench/quantize.py` | Rounding, GPTQ, AWQ-style scaling |
| `infbench/bench.py`, `metrics.py`, `profiling.py` | Harness, percentiles and cost, bandwidth and Nsight analysis |
| `infbench/server.py`, `infbench/web/` | Dashboard |
| `infbench/train.py` | Trains the two included models |

## References

- Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323)
- Lin et al., [AWQ](https://arxiv.org/abs/2306.00978)
- Yu et al., [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (continuous batching)

## License

[MIT](LICENSE)
