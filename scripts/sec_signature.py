"""The one figure that is only ours: what the teacher is worth, as a function of the damage.

Every team can draw an accuracy-versus-size curve. Nobody else swept both recoveries across the
whole ladder, so nobody else can draw this: the gain from distilling the recovery is not monotonic
in the prune depth. It is nothing where the damage is small, seven and a half points where the
damage is large enough that one label per image stops being enough to rebuild from, and nearly
nothing again where there is no capacity left to teach.

That window is the design's signature, and it is why the submitted model is a 60 % prune.

  python scripts/sec_signature.py --out submission/signature.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#15242E", "#6b7680", "#e9ecee"
KD, HARD, BAND = "#0072B2", "#B9C2C8", "#E8F2F8"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hard", default="results/sec2026_real/sweep.csv")
    ap.add_argument("--deep", default="results/sec2026_deep/sweep.csv")
    ap.add_argument("--kd", default="results/sec2026_kd/sweep.csv")
    ap.add_argument("--out", default="submission/signature.png")
    a = ap.parse_args()

    hard = pd.concat([pd.read_csv(a.hard), pd.read_csv(a.deep)],
                     ignore_index=True).set_index("variant")
    kd = pd.read_csv(a.kd).set_index("variant")
    ratios = [50, 60, 70]
    gain = [(kd.loc[f"p{r}_int8", "worst_class_recall"]
             - hard.loc[f"p{r}_int8", "worst_class_recall"]) * 100 for r in ratios]

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9d0d4")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=13, length=0)
    ax.set_ylim(-2.3, 10.6)

    # the window is a region, not something the reader has to infer from three bars
    ax.add_patch(mpatches.Rectangle((0.52, -2.3), 0.96, 11.7, facecolor=BAND, edgecolor="none",
                                    zorder=0))
    ax.text(1.0, 9.5, "the window where the teacher pays", fontsize=13, color=KD, ha="center",
            style="italic")

    ax.bar(range(3), gain, width=0.46, zorder=3, color=[HARD if g < 2 else KD for g in gain])
    for i, g in enumerate(gain):
        big = g > 2
        ax.text(i, g + (0.35 if g > 0 else -0.38), f"{g:+.1f}", ha="center",
                va="bottom" if g > 0 else "top", fontsize=30 if big else 19,
                color=KD if big else MUTED, fontweight="bold")
    ax.axhline(0, color="#aab3b9", linewidth=1.2, zorder=2)

    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{r}% pruned" for r in ratios], fontsize=15, color=INK)
    ax.set_ylabel("points of weakest-class recall\nthe teacher recovers", fontsize=13, color=MUTED)
    ax.set_yticks([0, 2, 4, 6, 8])

    ax.set_title("The teacher is worth nothing, then everything, then nothing again",
                 fontsize=19, color=INK, loc="left", pad=38)
    ax.text(0, 1.05, "Gain from distilling the recovery instead of training on hard labels — "
                     "same cut, same architecture, same quantization",
            transform=ax.transAxes, fontsize=12.5, color=MUTED, va="bottom")

    # every label is sized to its column: a caption wider than its bar lands on the axis or on the
    # neighbouring one, which is how the first draft of this figure read as a mistake
    ax.text(0, 2.5, "hard labels were\nalready enough", fontsize=12, color=MUTED, ha="center",
            va="bottom")
    ax.text(2, 2.4, "no capacity left\nto teach", fontsize=12, color=MUTED, ha="center",
            va="bottom")
    ax.text(1, 5.2, "we ship\nthis one", fontsize=13, color="#FFFFFF", ha="center", va="center",
            fontweight="bold")

    fig.text(0.013, 0.012, "Valiant Joy  ·  SEC 2026 Minimalist Edge AI Challenge  ·  "
                           "weakest of ten per-class recalls, 5,400 held-out images",
             fontsize=10, color="#9aa4ab")
    fig.savefig(a.out, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"wrote {a.out}   gains: " + ", ".join(f"{r}%: {g:+.1f}" for r, g in zip(ratios, gain)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
