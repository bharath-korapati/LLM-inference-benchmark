"""Train the small target and draft models used for the CPU results.

python -m infbench.train target --minutes 35
python -m infbench.train draft  --minutes 5
"""
import argparse
import math
import time

import torch
import torch.nn.functional as F

from .data import ROOT, load_corpus
from .model import LM, Config

PRESETS = {
    "target": Config(dim=320, n_layers=6, n_heads=5, n_kv_heads=5, ffn_dim=864, head_dim=64),
    "draft": Config(dim=128, n_layers=2, n_heads=2, n_kv_heads=2, ffn_dim=344, head_dim=64),
}


@torch.no_grad()
def val_loss(model, val, ctx, n=16):
    model.eval()
    x = torch.stack([val[i * ctx:i * ctx + ctx] for i in range(n)])
    y = torch.stack([val[i * ctx + 1:i * ctx + ctx + 1] for i in range(n)])
    with torch.autocast("cpu", torch.bfloat16):
        out = model(x)
    model.train()
    return F.cross_entropy(out.float().flatten(0, 1), y.flatten()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=PRESETS)
    ap.add_argument("--minutes", type=float, default=30, help="time budget; the LR schedule follows it")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tok, train, val = load_corpus()
    cfg = PRESETS[a.which]
    cfg.vocab_size = len(tok.chars)
    model = LM(cfg)
    ctx = cfg.max_len
    print(f"{a.which}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
    out = ROOT / "checkpoints" / f"{a.which}.pt"
    best, step, t0 = 9.0, 0, time.time()
    while (p := (time.time() - t0) / (a.minutes * 60)) < 1:
        lr = a.lr * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr
        i = torch.randint(len(train) - ctx - 1, (a.batch,))
        x = torch.stack([train[j:j + ctx] for j in i])
        y = torch.stack([train[j + 1:j + ctx + 1] for j in i])
        with torch.autocast("cpu", torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            v = val_loss(model, val, ctx)
            if v < best:
                best = v
                model.save(out)
            print(f"step {step} train {loss.item():.3f} val {v:.3f} best {best:.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
