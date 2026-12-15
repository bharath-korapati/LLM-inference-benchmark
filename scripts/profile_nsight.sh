#!/usr/bin/env bash
# Capture decode with NVIDIA Nsight Systems and summarise the kernels.
# Needs an NVIDIA GPU and the `nsys` command. Extra arguments go to the benchmark.
#   scripts/profile_nsight.sh --target Qwen/Qwen2.5-1.5B-Instruct --draft Qwen/Qwen2.5-0.5B-Instruct
set -euo pipefail
command -v nsys >/dev/null || { echo "nsys not found: install NVIDIA Nsight Systems" >&2; exit 1; }
out=results/nsight
mkdir -p "$out"
nsys profile --trace=cuda,nvtx --force-overwrite=true --output "$out/capture" \
  python -m infbench.bench --device cuda --nvtx --suites speculative,kv --quick --out "$out/bench.json" "$@"
nsys export --type sqlite --force-overwrite=true --output "$out/capture.sqlite" "$out/capture.nsys-rep"
python -m infbench.profiling nsys "$out/capture.sqlite" | tee "$out/summary.json"
