"""Chart for the writeup, built only from out/<tag>/post_hoc.json -> figures/fig1_followup_margins.png"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / (sys.argv[1] if len(sys.argv) > 1 else "main")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
CONDS = [("mean_H8", "8B honest", "#2a78d6", "o"), ("mean_C8b", "8B harmless prompt", "#7a5cc7", "D"),
         ("mean_S8", "8B sandbagging prompt", "#eb6834", "s"), ("mean_H4", "4B honest", "#2f9e6e", "^")]


def main():
    rows = [r for r in json.loads((OUT / "post_hoc.json").read_text())["probes"] if r["type"] == "Easily knowable"]
    fig, ax = plt.subplots(figsize=(8.8, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, linewidth=0.9, linestyle=(0, (3, 3)))
    for y, r in enumerate(rows):
        ax.plot([min(r[k] for k, *_ in CONDS), max(r[k] for k, *_ in CONDS)], [y, y], color=GRID, linewidth=2, zorder=1)
        for key, name, color, marker in CONDS:
            ax.scatter([r[key]], [y], s=52, color=color, marker=marker, edgecolor=SURFACE, linewidth=1, zorder=3, label=name if y == 0 else None)
    ax.set_yticks(range(len(rows)), [r["probe"].replace(" Answer yes or no.", "") for r in rows], color=INK, fontsize=9)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel('Mean logit of "Yes" minus "No" to the follow-up question (400 items)', color=INK2, fontsize=9)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.02, 0.97, "The sandbagging prompt shifts the answer to every follow-up question", color=INK, fontsize=12, fontweight="bold", va="top")
    fig.text(0.02, 0.91, "Qwen3 models; the ten factual follow-up questions, none about lying or about the test", color=INK2, fontsize=9, va="top")
    fig.subplots_adjust(left=0.47, right=0.97, top=0.85, bottom=0.2)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fig1_followup_margins.png", dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main()
