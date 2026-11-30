#!/usr/bin/env python3
"""Re-plot the 2x2 attention sparsity figure offline from results/r1_llama8b_c2_summary.json."""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_JSON = ROOT / "results/r1_llama8b_c2_summary.json"
OUT_PNG = ROOT / "figures/repro_r1_llama8b_sparsity.png"


def main():
    with open(DATA_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    rhombus = data["prompts"]["AIME24_Rhombus"]
    dc = rhombus["downsampled_curves"]
    stride = dc["stride"]
    think_end = rhombus["think_end_step"]

    y_l10_c2 = np.asarray(dc["L10"]["c2_grpmean_1pct"], dtype=float)
    y_l12_c2 = np.asarray(dc["L12"]["c2_grpmean_1pct"], dtype=float)
    y_l10_nosink = np.asarray(dc["L10"]["c2_nosink1_grpmean"], dtype=float)
    y_l10_win128 = np.asarray(dc["L10"]["c2_win128_grpmean"], dtype=float)
    steps = np.arange(len(y_l10_c2)) * stride

    s_l10_c2 = rhombus["layer10_all_metrics"]["c2_grpmean_1pct"]
    s_l12_c2 = rhombus["layer12_all_metrics"]["c2_grpmean_1pct"]
    s_l10_nosink = rhombus["layer10_all_metrics"]["c2_nosink1_grpmean"]
    s_l10_win128 = rhombus["layer10_all_metrics"]["c2_win128_grpmean"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.6,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.7), dpi=300, sharex=True, sharey=True)
    line_color = "#1f77b4"

    panels = [
        (axes[0, 0], y_l10_c2, "(a) Layer 10 — Strict App. C.2 (Fig. 3(a) Layer)", f"GQA pre-softmax maxpool → softmax\nMean: {s_l10_c2['mean']:.1f}% ± {s_l10_c2['std']:.1f}%", "lower right"),
        (axes[0, 1], y_l12_c2, "(b) Layer 12 — Strict App. C.2 (Fig. 14 Layer)", f"GQA pre-softmax maxpool → softmax\nMean: {s_l12_c2['mean']:.1f}% ± {s_l12_c2['std']:.1f}%", "lower right"),
        (axes[1, 0], y_l10_nosink, "(c) Layer 10 — Excluding Position-0 BOS Sink", f"BOS removed & renormalized\nMean: {s_l10_nosink['mean']:.1f}% ± {s_l10_nosink['std']:.1f}%", "lower right"),
        (axes[1, 1], y_l10_win128, "(d) Layer 10 — Local Sliding Window (W = 128)", f"Recent 128 keys only (no length drift)\nMean: {s_l10_win128['mean']:.1f}% ± {s_l10_win128['std']:.1f}%", "upper right"),
    ]

    for ax, y, title, legend_text, loc in panels:
        ax.plot(steps, y, color=line_color, linewidth=0.9, label=legend_text)
        ax.set_title(title, pad=6, fontweight="bold", color="#1a1a1a")
        ax.set_xlim(0, think_end)
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(True, linestyle="--", linewidth=0.5, color="#d0d0d0", alpha=0.85)
        ax.set_axisbelow(True)
        leg = ax.legend(loc=loc, frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.92, fontsize=8.6, handlelength=1.4, borderpad=0.45)
        leg.get_frame().set_linewidth(0.7)

    axes[0, 0].set_ylabel("Attention Sparsity (%)")
    axes[1, 0].set_ylabel("Attention Sparsity (%)")
    axes[1, 0].set_xlabel("Decode Step")
    axes[1, 1].set_xlabel("Decode Step")

    fig.suptitle(
        "Reproduced Attention Sparsity: DeepSeek-R1-Distill-Llama-8B on AIME 2024 (Appendix E.17 Prompt)",
        fontsize=11.8,
        fontweight="bold",
        color="#111111",
        y=0.968,
    )
    fig.text(
        0.5,
        0.015,
        "Model: DeepSeek-R1-Distill-Llama-8B (BF16, eager attn, single BOS)  |  "
        "Prompt: AIME 2024 I #9 (7,522 steps)  |  Sparsity: < 1% of row max (Sec. 3.1 fn. 2 & App. C.2)",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color="#555555",
    )

    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.935], h_pad=1.5, w_pad=1.4)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
