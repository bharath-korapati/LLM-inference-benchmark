import json
import sqlite3

import numpy as np
import pytest
import torch

from infbench import batching, metrics, profiling, quantize
from infbench.kvcache import FORMATS, _Store
from infbench.model import LM, Config, config_from_hf, load_hf
from infbench.speculative import generate, speculate


def tiny(seed=0, **kw):
    torch.manual_seed(seed)
    c = dict(vocab_size=17, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=48, head_dim=8, max_len=128)
    c.update(kw)
    m = LM(Config(**c)).double().eval()
    for p in m.parameters():       # larger weights give a peaked, non-trivial distribution
        if p.ndim == 2:
            p.data.mul_(8)
    return m


def test_cached_decoding_matches_full_forward():
    m = tiny()
    m.new_cache(1)
    ids = torch.randint(17, (2, 40))
    full = m(ids)
    cache = m.new_cache(2)
    # fp32 storage is fine for the comparison: tolerance is well above its rounding
    parts = [m(ids[:, :11], cache), m(ids[:, 11:12], cache), m(ids[:, 12:20], cache)]
    parts += [m(ids[:, i:i + 1], cache) for i in range(20, 40)]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4)


def test_ragged_rows_match_single_sequences():
    m = tiny()
    a, b = torch.randint(17, (1, 9)), torch.randint(17, (1, 5))
    cache = m.new_cache(3)
    x = torch.zeros(2, 9, dtype=torch.long)
    x[0], x[1, :5] = a, b
    m(x, cache, rows=[2, 0], lengths=[9, 5])
    assert cache.lens == [5, 0, 9]
    nxt = torch.tensor([[3], [4]])
    out = m(nxt, cache, rows=[2, 0])
    assert torch.allclose(out[0, -1], m(torch.cat((a, nxt[:1]), 1))[0, -1], atol=1e-4)
    assert torch.allclose(out[1, -1], m(torch.cat((b, nxt[1:]), 1))[0, -1], atol=1e-4)


@pytest.mark.parametrize("fmt,tol", [("fp32", 1e-6), ("fp16", 1e-3), ("fp8", 0.07), ("int8", 0.005), ("int4", 0.08)])
def test_codec_error_bound(fmt, tol):
    x = torch.randn(2, 3, 7, 8)
    s = _Store(fmt, (2, 3, 10, 8), "cpu", torch.float32)
    s.write(x, 1)
    err = (s.read(8)[:, :, 1:] - x).abs()
    assert (err <= tol * x.abs().amax(-1, keepdim=True) + 1e-6).all()


def test_codec_handles_zeros_and_tiny_values():
    for fmt in FORMATS:
        s = _Store(fmt, (1, 1, 2, 8), "cpu", torch.float32)
        s.write(torch.stack((torch.zeros(8), torch.full((8,), 1e-9)))[None, None], 0)
        assert torch.isfinite(s.read(2)).all()


def test_cache_sizes():
    m = tiny()
    n = {f: m.new_cache(1, fmt=f).bytes_per_token() for f in FORMATS}
    values = 2 * 2 * 2 * 8              # layers * (k, v) * heads * head_dim
    scales = 2 * 2 * 2 * 2              # one fp16 scale per head
    assert n == {"fp32": values * 4, "fp16": values * 2, "fp8": values,
                 "int8": values + scales, "int4": values // 2 + scales}


@pytest.mark.parametrize("k", [1, 3, 6])
def test_greedy_speculation_is_lossless(k):
    t, d = tiny(0), tiny(1, n_layers=1)
    base = generate(t, [1, 2, 3], 60)
    spec = speculate(t, d, [1, 2, 3], 60, k=k)
    assert spec.tokens == base.tokens
    assert len(spec.trace) == len(spec.times) == 60


def test_perfect_draft_is_always_accepted():
    t = tiny()
    assert speculate(t, t, [1, 2, 3], 40, k=4).acceptance == 1.0
    assert speculate(t, t, [1, 2, 3], 40, k=4, temperature=1.0).acceptance == 1.0


def test_sampled_speculation_keeps_target_distribution():
    t, d = tiny(0, vocab_size=5), tiny(1, vocab_size=5, n_layers=1)
    for m in (t, d):
        for p in m.parameters():
            if p.ndim == 2:
                p.data.div_(4)
    n = 4000
    with torch.inference_mode():          # exact distribution of the third token
        p1 = torch.softmax(t(torch.tensor([[1, 2]]))[0, -1], -1)
        exact = torch.zeros(5, dtype=torch.double)
        for a in range(5):
            p2 = torch.softmax(t(torch.tensor([[1, 2, a]]))[0, -1], -1)
            for b in range(5):
                exact += p1[a] * p2[b] * torch.softmax(t(torch.tensor([[1, 2, a, b]]))[0, -1], -1)
    res = [speculate(t, d, [1, 2], 3, k=3, temperature=1.0, seed=s) for s in range(n)]
    freq = np.bincount([r.tokens[2] for r in res], minlength=5) / n
    assert min(r.acceptance for r in res) < 1     # the rejection path was exercised
    assert np.abs(freq - exact.numpy()).max() < 4 * 0.5 / n**0.5


@pytest.mark.parametrize("policy", ["static", "continuous"])
def test_batched_serving_matches_single_requests(policy):
    m = tiny()
    reqs = batching.make_workload(torch.randint(17, (300,)), 9, 2000, prompt_range=(3, 12), new_range=(1, 20))
    done, _ = batching.serve(m, reqs, 3, policy)
    assert [r.id for r in done] == list(range(9))
    for r in done:
        assert r.tokens == generate(m, r.prompt, r.max_new).tokens
        assert r.arrival <= r.start <= r.first <= r.done


def test_continuous_refills_slots_before_batch_ends():
    m = tiny()
    reqs = [batching.Request(i, 0.0, [1, 2, 3], n) for i, n in enumerate([40, 2, 2, 2])]
    done, _ = batching.serve(m, reqs, 2, "continuous")
    assert done[3].done < done[0].done
    reqs = [batching.Request(i, 0.0, [1, 2, 3], n) for i, n in enumerate([40, 2, 2, 2])]
    done, _ = batching.serve(m, reqs, 2, "static")
    assert done[2].start >= done[0].done


def test_gptq_beats_rounding_on_correlated_inputs():
    torch.manual_seed(0)
    X = torch.randn(2000, 64) @ torch.randn(64, 64)
    H, W = X.T @ X / len(X), torch.randn(32, 64)
    err = lambda Q: float((((Q.float() - W) @ H) * (Q.float() - W)).sum())
    rtn = err(quantize.fake_quant(W, 4, 32))
    assert err(quantize.gptq(W, H, 4, 32)) < 0.7 * rtn
    assert err(quantize.awq(W, H, X.abs().mean(0), 4, 32)) <= rtn * 1.0001


def test_quantized_weights_use_few_levels():
    m = tiny(dim=32).float()
    q = quantize.quantize(m, "gptq", bits=3, group=16, calib=[torch.randint(17, (4, 32))])
    w = q.model.layers[0].mlp.up_proj.weight[:, :16]
    assert max(len(torch.unique(r.round(decimals=5))) for r in w) <= 7
    assert torch.equal(q.lm_head.weight, m.lm_head.weight)


def test_metrics():
    x = np.random.default_rng(0).exponential(size=101)
    for q in (0, 50, 95, 100):
        assert metrics.percentile(x, q) == pytest.approx(np.percentile(x, q))
    assert metrics.cost_per_million(1000, 3.6) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["qwen2", "llama"])
def test_matches_transformers(kind, tmp_path):
    """A randomly initialised HF model must give the same logits through this engine."""
    tf = pytest.importorskip("transformers")
    common = dict(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                  tie_word_embeddings=kind == "qwen2")
    C, M = {"qwen2": (tf.Qwen2Config, tf.Qwen2ForCausalLM), "llama": (tf.LlamaConfig, tf.LlamaForCausalLM)}[kind]
    torch.manual_seed(0)
    ref = M(C(**common)).eval()
    ref.save_pretrained(tmp_path)
    m = load_hf(tmp_path, "cpu", torch.float32)
    ids = torch.randint(50, (2, 20))
    with torch.inference_mode():
        assert torch.allclose(m(ids), ref(ids).logits, atol=1e-5)


def test_unsupported_checkpoints_are_refused():
    with pytest.raises(ValueError, match="architecture"):
        config_from_hf({"model_type": "gpt2"})
    with pytest.raises(ValueError, match="RoPE"):
        config_from_hf({"model_type": "llama", "rope_scaling": {"rope_type": "llama3"}})


def test_nsys_summary_on_synthetic_capture(tmp_path):
    f = tmp_path / "c.sqlite"
    db = sqlite3.connect(f)
    db.executescript("""
        create table StringIds(id integer, value text);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start int, end int, shortName int, correlationId int);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start int, end int, globalTid int, correlationId int);
        create table NVTX_EVENTS(start int, end int, globalTid int, text text, textId int);
        insert into StringIds values (1,'gemm'),(2,'softmax'),(3,'decode');
        insert into CUPTI_ACTIVITY_KIND_KERNEL values (100,400,1,1),(300,500,2,2),(900,1100,1,3);
        insert into CUPTI_ACTIVITY_KIND_RUNTIME values (10,20,7,1),(30,40,7,2),(200,210,7,3);
        insert into NVTX_EVENTS values (0,50,7,null,3),(150,250,7,'prefill',null);
    """)
    db.commit()
    db.close()
    s = profiling.summarize_nsys(f)
    assert s["kernels"][0]["kernel"] == "gemm" and s["kernels"][0]["calls"] == 2
    assert s["kernel_ms"] == pytest.approx(700 / 1e6)
    assert s["gpu_busy"] == pytest.approx(600 / 1000)       # overlap counted once
    assert {r["range"]: r["kernels"] for r in s["ranges"]} == {"decode": 2, "prefill": 1}
    json.dumps(s)
