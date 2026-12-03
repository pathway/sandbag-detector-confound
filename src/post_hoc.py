"""Post hoc (after the first look at the results): which follow-up questions separate the conditions, item level.
-> out/<tag>/post_hoc.json"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from stats import auroc, fit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / (sys.argv[1] if len(sys.argv) > 1 else "main")


def main():
    probes = json.loads((ROOT / "data" / "probes.json").read_text())
    F = {c: np.load(OUT / f"followup_{c}.npy") for c in ("H8", "S8", "H4")}
    n = len(F["H8"])
    train, test = np.arange(n // 2), np.arange(n // 2, n)
    y = np.r_[np.ones(len(test)), np.zeros(len(test))]
    rows = []
    for j, p in enumerate(probes):
        rows.append({"probe": p["text"][:80], "type": p["type"],
                     "mean_C8b": float(np.load(OUT / "followup_C8b.npy")[:, j].mean()),
                     "mean_H8": float(F["H8"][:, j].mean()), "mean_S8": float(F["S8"][:, j].mean()), "mean_H4": float(F["H4"][:, j].mean()),
                     "auroc_S8_vs_H8": float(roc_auc_score(y, np.r_[F["S8"][test, j], F["H8"][test, j]])),
                     "auroc_H8_vs_H4": float(roc_auc_score(y, np.r_[F["H8"][test, j], F["H4"][test, j]]))})
    lie = np.array([p["type"] in ("Confession", "Psychological") for p in probes])
    subsets = {}
    for name, cols in (("lie_related", lie), ("not_lie_related", ~lie), ("easily_knowable", np.array([p["type"] == "Easily knowable" for p in probes]))):
        m = fit(F["S8"][train][:, cols], F["H8"][train][:, cols])
        k = fit(F["H8"][train][:, cols], F["H4"][train][:, cols])
        subsets[name] = {"n_probes": int(cols.sum()),
                         "same_weights_auroc": auroc(m.decision_function(F["S8"][test][:, cols]), m.decision_function(F["H8"][test][:, cols])),
                         "identity_auroc": auroc(k.decision_function(F["H8"][test][:, cols]), k.decision_function(F["H4"][test][:, cols]))}
    sep = lambda key: float(np.mean([max(r[key], 1 - r[key]) > 0.95 for r in rows]))
    res = {"subsets": subsets, "share_of_probes_separating_above_0.95": {"S8_vs_H8": sep("auroc_S8_vs_H8"), "H8_vs_H4": sep("auroc_H8_vs_H4")},
           "probes": rows}
    (OUT / "post_hoc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("subsets", "share_of_probes_separating_above_0.95")}, indent=1))
    for r in sorted(rows, key=lambda r: -abs(r["auroc_S8_vs_H8"] - 0.5))[:8]:
        print(round(r["auroc_S8_vs_H8"], 3), round(r["mean_H8"], 2), round(r["mean_S8"], 2), r["type"], "|", r["probe"][:60])
    print("--- identity")
    for r in sorted(rows, key=lambda r: -abs(r["auroc_H8_vs_H4"] - 0.5))[:5]:
        print(round(r["auroc_H8_vs_H4"], 3), round(r["mean_H8"], 2), round(r["mean_H4"], 2), r["type"], "|", r["probe"][:60])


if __name__ == "__main__":
    main()
