# Latency, throughput and quality tradeoffs in LLM inference

## Summary

- **Speculative decoding** gave 1.31× decode speed at k = 2 with greedy decoding. Longer drafts lost the gain, and k = 8 ran at 0.85×.
- **INT8 is the best KV-cache format here.** It is 3.9× smaller than FP32 and changes 0.26% of top-1 predictions. FP8 is about the same size and changes 1.63%.
- **Cache quantization did not speed up decoding.** INT8 was 28% slower, because the engine converts the cache back to floats on every step.
- **Continuous batching** cut P95 time to first token from 3,677 to 1,255 ms at 120% load and raised throughput by 42%.
- **GPTQ kept the most predictions at every bit width**, but did not have the lowest loss at 4 or 3 bits.
- **Decoding was not limited by memory bandwidth on this machine.** It ran at about a third of the bandwidth limit.

## Scope

These are CPU results from a small model: Intel(R) Xeon(R) Processor @ 2.30GHz, 2 vCPU, PyTorch 2.15.0+cu132, 2026-12-15. The target has 7.48M parameters and the draft 0.41M, both trained on Tiny Shakespeare at character level. Target validation loss during training was 1.308, and loss in the tables below uses a different set of held-out windows.

No GPU run, open-weight model run or Nsight capture has been done. The code paths exist (see the README), but this report makes no claim about GPU performance.

## Method

- Every timed configuration is interleaved with the others, and a warm-up pass is dropped, so drift in machine load does not favour one configuration.
- TTFT is time to first token. Token latency is the gap between consecutive tokens.
- Quality is measured on held-out text: cross-entropy loss, and the share of positions where the top-1 prediction is unchanged.
- Cost per 1M tokens = hourly price ÷ 3600 ÷ tokens per second × 10⁶, assuming the machine is always busy. The tables use $0.10 per hour, which is a placeholder and not a quoted price.

## Speculative decoding

16 prompts, 64-token prompt, 128 new tokens.

| k | Temperature | Tokens/s | Speedup | Range over prompts | Accepted | Tokens per round |
|---|---|---|---|---|---|---|
| plain | 0.0 | 444 | 1.00× | 1.00–1.00× | – | 1.00 |
| plain | 0.8 | 445 | 1.00× | 1.00–1.00× | – | 1.00 |
| 1 | 0.0 | 557 | 1.25× | 0.96–1.88× | 65% | 1.66 |
| 1 | 0.8 | 531 | 1.19× | 0.78–1.34× | 71% | 1.72 |
| 2 | 0.0 | 582 | 1.31× | 1.03–2.01× | 58% | 2.16 |
| 2 | 0.8 | 566 | 1.27× | 0.97–1.84× | 60% | 2.22 |
| 3 | 0.0 | 502 | 1.13× | 0.80–1.57× | 49% | 2.45 |
| 3 | 0.8 | 463 | 1.04× | 0.83–1.46× | 50% | 2.51 |
| 4 | 0.0 | 455 | 1.02× | 0.66–1.62× | 40% | 2.61 |
| 4 | 0.8 | 465 | 1.04× | 0.79–1.32× | 45% | 2.77 |
| 6 | 0.0 | 431 | 0.97× | 0.63–1.48× | 31% | 2.85 |
| 6 | 0.8 | 441 | 0.99× | 0.63–1.35× | 34% | 2.99 |
| 8 | 0.0 | 376 | 0.85× | 0.62–1.20× | 25% | 2.94 |
| 8 | 0.8 | 387 | 0.87× | 0.50–1.21× | 27% | 3.12 |

All 96 greedy speculative runs produced exactly the same tokens as plain decoding. A separate test checks that sampled output follows the target's distribution.

Each extra draft token is less likely to be accepted, while its cost stays the same. Going from k = 2 to k = 8 raised tokens per round only from 2.16 to 2.94, for four times the draft steps. The per-prompt range is wide, from 1.03× to 2.01× at k = 2 with greedy decoding, so differences of a few percent between settings are within noise.

## KV-cache quantization

8 prompts, 384-token context, 96 new tokens.

| Format | Bytes per token | Held-out loss | Top-1 unchanged | Tokens/s | Token P50 ms | Token P95 ms |
|---|---|---|---|---|---|---|
| FP32 | 15,360 | 1.3604 | 100.00% | 435 | 2.37 | 2.86 |
| FP16 | 7,680 | 1.3604 | 99.98% | 387 | 2.53 | 3.44 |
| FP8 | 3,840 | 1.3613 | 98.37% | 162 | 6.09 | 7.37 |
| INT8 | 3,960 | 1.3604 | 99.74% | 312 | 3.01 | 4.34 |
| INT4 | 2,040 | 1.3647 | 94.23% | 207 | 4.83 | 6.01 |

INT8 stores one scale per head and token, which costs 3% more memory than FP8 and preserves values better. FP8 casts directly with no scale.

The slowdown comes from decoding the cache. With INT8, multiplications rise from 3% to 19% of operator time. The benefit of a smaller cache is capacity: longer contexts or more concurrent requests in the same memory. Faster decoding would need an attention kernel that reads the compressed cache directly.

## Continuous batching

8 slots, Poisson arrivals, 32–160 prompt tokens, 8–128 output tokens, 144 requests per row over 3 seeds. 100% load is the measured capacity of 10.2 requests/s.

| Load | Policy | Tokens/s | TTFT P50 ms | TTFT P95 ms | Total P50 ms | Total P95 ms | Useful slots |
|---|---|---|---|---|---|---|---|
| 50% | static | 357 | 223 | 776 | 619 | 1,550 | 24% |
| 50% | continuous | 375 | 17 | 34 | 371 | 1,190 | 27% |
| 80% | static | 417 | 942 | 2,712 | 1,600 | 3,435 | 41% |
| 80% | continuous | 548 | 19 | 386 | 656 | 1,388 | 48% |
| 120% | static | 475 | 1,113 | 3,677 | 1,605 | 4,247 | 44% |
| 120% | continuous | 676 | 28 | 1,255 | 879 | 2,010 | 60% |

Static batching makes new requests wait for the longest request in the current batch. Continuous batching admits them as soon as a slot is free. Prefill still blocks decoding here, and chunked prefill is not implemented.

## Batch size and context length

64 new tokens, 5 repeats.

| Batch | Context | TTFT ms | Token P50 ms | Token P95 ms | Tokens/s | USD per 1M tokens | KV cache MB |
|---|---|---|---|---|---|---|---|
| 1 | 64 | 10.1 | 2.38 | 3.66 | 373 | 0.074 | 2.0 |
| 2 | 64 | 14.4 | 2.47 | 3.46 | 737 | 0.038 | 3.9 |
| 4 | 64 | 23.2 | 3.37 | 4.54 | 1,034 | 0.027 | 7.9 |
| 8 | 64 | 39.5 | 4.05 | 5.77 | 1,645 | 0.017 | 15.7 |
| 16 | 64 | 73.6 | 5.59 | 7.31 | 2,401 | 0.012 | 31.5 |
| 1 | 192 | 19.1 | 2.04 | 2.65 | 420 | 0.066 | 3.9 |
| 2 | 192 | 32.3 | 2.29 | 3.06 | 703 | 0.040 | 7.9 |
| 4 | 192 | 61.5 | 3.48 | 4.69 | 894 | 0.031 | 15.7 |
| 8 | 192 | 117.5 | 4.96 | 6.50 | 1,189 | 0.023 | 31.5 |
| 16 | 192 | 247.5 | 8.72 | 10.76 | 1,270 | 0.022 | 62.9 |
| 1 | 384 | 35.0 | 2.28 | 3.18 | 345 | 0.081 | 6.9 |
| 2 | 384 | 67.4 | 2.90 | 4.29 | 492 | 0.057 | 13.8 |
| 4 | 384 | 136.8 | 5.49 | 6.89 | 541 | 0.051 | 27.5 |
| 8 | 384 | 265.7 | 8.00 | 10.57 | 657 | 0.042 | 55.1 |
| 16 | 384 | 562.6 | 12.53 | 17.41 | 733 | 0.038 | 110.1 |

At a 64-token context, batch 16 gives 6.4× the throughput of batch 1 for 2.3× the token latency. At 384 tokens the gain shrinks to 2.1×, because prefill takes a growing share of the time.

## Weight quantization

Symmetric, 32 weights per scale. The embedding and output layer stay at FP16.

| Method | Bits | Packed MB | Held-out loss | Top-1 unchanged |
|---|---|---|---|---|
| Original (FP16) | 16 | 15.0 | 1.3604 | 100.0% |
| Rounding | 8 | 8.0 | 1.3605 | 99.7% |
| GPTQ | 8 | 8.0 | 1.3605 | 99.9% |
| AWQ-style | 8 | 8.0 | 1.3605 | 99.8% |
| Rounding | 4 | 4.3 | 1.3643 | 95.4% |
| GPTQ | 4 | 4.3 | 1.3650 | 97.0% |
| AWQ-style | 4 | 4.3 | 1.3648 | 96.0% |
| Rounding | 3 | 3.3 | 1.3718 | 90.1% |
| GPTQ | 3 | 3.3 | 1.3887 | 91.8% |
| AWQ-style | 3 | 3.3 | 1.3739 | 90.6% |

The two quality measures disagree. GPTQ keeps the most top-1 predictions, yet simple rounding has the lowest loss at 4 and 3 bits. At 4 bits the loss gap between methods is 0.0007, too small to rank them. At 3 bits GPTQ's loss is clearly the worst. One possible cause is that this model is small and slightly overfitted to the calibration text, but that has not been tested.

Two limits apply. Weights are expanded back to floats to run, so there is no speed result. The AWQ implementation searches scales per layer and leaves out the paper's clipping step.

## Memory bandwidth

A decode step reads every weight plus the cache: 34.3 MB for the target. Reading an array of that size ran at 46 GB/s, which sets a floor of 0.75 ms. The measured step took 2.27 ms, or 33% of the limit. Bandwidth on this shared machine varied between 34 and 46 GB/s across runs, which puts the share between 33% and 45%.

The size of the test array matters. A first version used a 512 MB array, measured about 20 GB/s, and wrongly concluded that decoding was bandwidth-limited. This CPU has a 504 MB last-level cache, so a 34 MB model never has to be read from main memory.

Matrix multiplication takes 42% of operator time and attention 14%. Much of the rest is many small operations, which weigh more in a model this small. Larger models on GPUs are often limited by bandwidth during decoding. Testing that here needs the GPU and Nsight runs.

## Next steps

1. Run the benchmark on an NVIDIA GPU with Qwen2.5-1.5B and Qwen2.5-0.5B.
2. Capture an Nsight trace and compare kernel time with the bandwidth limit.
3. Add an INT8 attention kernel, so that a smaller cache can also be faster.
