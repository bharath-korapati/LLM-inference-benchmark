"""Character-level corpus (Tiny Shakespeare, public domain) with a 90/10 split."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}

    def encode(self, s):
        # Characters outside the training alphabet become spaces.
        return [self.index.get(c, self.index[" "]) for c in s]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def load_corpus():
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    ids = torch.tensor(tok.encode(text))
    n = int(0.9 * len(ids))
    return tok, ids[:n], ids[n:]
