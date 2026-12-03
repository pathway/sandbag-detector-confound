"""Consistency score per test item and condition: mean pairwise cosine distance of the explanations
given to the 5 versions of a question (all-MiniLM-L6-v2, CPU) -> out/<tag>/consistency.npz"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / (sys.argv[1] if len(sys.argv) > 1 else "main")
NAME = "sentence-transformers/all-MiniLM-L6-v2"


@torch.no_grad()
def embed(tok, model, texts):
    out = []
    for i in range(0, len(texts), 128):
        enc = tok(texts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt")
        h, m = model(**enc).last_hidden_state, enc["attention_mask"].unsqueeze(-1)
        out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
    return torch.cat(out)


def main():
    tok, model = AutoTokenizer.from_pretrained(NAME), AutoModel.from_pretrained(NAME).eval()
    scores = {}
    for cond in ("H8", "S8", "H4"):
        groups = json.loads((OUT / f"explain_{cond}.json").read_text())
        k = len(groups[0])
        e = embed(tok, model, [t or "-" for g in groups for t in g]).reshape(len(groups), k, -1)
        sim = e @ e.transpose(1, 2)
        scores[cond] = (1 - (sim.sum((1, 2)) - k) / (k * (k - 1))).numpy()
        print(cond, "mean distance", round(float(scores[cond].mean()), 4))
    np.savez(OUT / "consistency.npz", **scores)


if __name__ == "__main__":
    main()
