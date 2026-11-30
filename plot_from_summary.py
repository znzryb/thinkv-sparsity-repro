#!/usr/bin/env python3
"""Offline plotting script (No GPU required).

Generates two figures from the archived JSON summaries in `results/`:
  1. `figures/repro_r1_llama8b_sparsity.png`:
     2x2 sparsity curves with paper-matched vertical background shading
     (Reasoning / Execution / Transition) and matched x-axis step intervals.
  2. `figures/repro_kde_and_preproc_overview.png`:
     2x2 diagnostic overview covering KDE probability density curves,
     21 literature matrix preprocessings (R-KV / SnapKV / PagedAttn / RaaS),
     live evicted-KV closed-loop runs (TBE / H2O), and the 315,000-combo
     offline post-processing / KDE sweep.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
C2_JSON = ROOT / "results/r1_llama8b_c2_summary.json"
EXP_A_JSON = ROOT / "results/exp_matrix_preproc_summary.json"
EXP_B_JSON = ROOT / "results/exp_evicted_kv_summary.json"
SWEEP_JSON = ROOT / "results/postproc_kde_sweep_summary.json"
OUT_MAIN = ROOT / "figures/repro_r1_llama8b_sparsity_v3.png"
OUT_DIAG = ROOT / "figures/repro_kde_and_preproc_overview_v2.png"

BG_COLORS = {
    "R": "#d8e8f3",
    "E": "#fdf0e2",
    "T": "#f7dcdf",
}
LEGEND_HANDLES = [
    Patch(facecolor="#a7c9e2", edgecolor="none", label="Reasoning"),
    Patch(facecolor="#fbe1c6", edgecolor="none", label="Execution"),
    Patch(facecolor="#efb2b8", edgecolor="none", label="Transition"),
]


def shade_vertical_regimes(ax, steps: np.ndarray, y: np.ndarray, theta1: float = 58.0, theta2: float = 80.0):
    if len(steps) < 2:
        return
    labels = np.where(y >= theta2, "T", np.where(y >= theta1, "R", "E"))
    step_w = float(steps[1] - steps[0])
    start_idx = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start_idx]:
            ax.axvspan(float(steps[start_idx]), float(steps[i - 1]) + step_w, color=BG_COLORS[labels[start_idx]], alpha=0.95, lw=0, zorder=0)
            start_idx = i


def gaussian_kde_curve(samples: np.ndarray, grid: np.ndarray, bw_factor: float = 0.22) -> np.ndarray:
    v = samples[np.isfinite(samples)]
    std = float(np.std(v, ddof=1))
    h = max(bw_factor * std, 0.4)
    diff = (grid[:, None] - v[None, :]) / h
    dens = np.exp(-0.5 * diff ** 2).mean(axis=1) / (h * np.sqrt(2.0 * np.pi))
    return dens


def plot_main_figure(c2: dict):
    rh = c2["prompts"]["AIME24_Rhombus"]
    dc = rh["downsampled_curves"]
    stride = dc["stride"]
    think_end = rh["think_end_step"]

    y_l10_c2 = np.asarray(dc["L10"]["c2_grpmean_1pct"], dtype=float)
    y_l12_c2 = np.asarray(dc["L12"]["c2_grpmean_1pct"], dtype=float)
    y_l10_nosink = np.asarray(dc["L10"]["c2_nosink1_grpmean"], dtype=float)
    y_l10_win128 = np.asarray(dc["L10"]["c2_win128_grpmean"], dtype=float)
    steps_full = np.arange(len(y_l10_c2)) * stride

    mask_2750 = steps_full <= 2750
    steps_l12 = steps_full[mask_2750]
    y_l12_2750 = y_l12_c2[mask_2750]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.8), dpi=300)
    line_color = "#1f77b4"

    panels = [
        (axes[0, 0], steps_full, y_l10_c2, (0, 10800), [2000, 4000, 6000, 8000, 10000],
         f"(a) Layer 10 — Strict App. C.2 (Fig. 3(a) Layer, μ={y_l10_c2.mean():.1f}%)", "lower right", think_end),
        (axes[0, 1], steps_l12, y_l12_2750, (0, 2750), [500, 1000, 1500, 2000, 2500],
         f"(b) Layer 12 — Strict App. C.2 (0–2750 Matched, μ={y_l12_2750.mean():.1f}%)", "lower right", None),
        (axes[1, 0], steps_full, y_l10_nosink, (0, 10800), [2000, 4000, 6000, 8000, 10000],
         f"(c) Layer 10 — Excluding BOS Sink (μ={y_l10_nosink.mean():.1f}%)", "lower right", think_end),
        (axes[1, 1], steps_full, y_l10_win128, (0, 10800), [2000, 4000, 6000, 8000, 10000],
         f"(d) Layer 10 — Local Sliding Window W=128 (μ={y_l10_win128.mean():.1f}%)", "upper right", think_end),
    ]

    for ax, st, y, xlim, xticks, title, loc, end_marker in panels:
        shade_vertical_regimes(ax, st, y, theta1=58.0, theta2=80.0)
        ax.plot(st, y, color=line_color, linewidth=0.85, zorder=2)
        if end_marker is not None and end_marker < xlim[1]:
            ax.axvline(end_marker, color="#555555", linestyle="--", linewidth=1.0, zorder=3)
            label_y = 52 if loc == "lower right" else 42
            ax.text(
                end_marker + 220,
                label_y,
                f"</think>\n({end_marker:,} steps)",
                fontsize=7.8,
                color="#444444",
                va="center",
                ha="left",
                zorder=4,
            )
        ax.set_title(title, pad=6, fontweight="bold", color="#1a1a1a")
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Decode Step")
        ax.set_ylabel("Attention Sparsity (%)")
        ax.grid(True, linestyle="--", linewidth=0.45, color="#b8b8b8", alpha=0.6, zorder=1)
        leg = ax.legend(handles=LEGEND_HANDLES, loc=loc, frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.92, fontsize=8.4)
        leg.get_frame().set_linewidth(0.7)

    fig.suptitle(
        "Reproduced Attention Sparsity: DeepSeek-R1-Distill-Llama-8B on AIME 2024 (Appendix E.17 Prompt)",
        fontsize=11.8, fontweight="bold", color="#111111", y=0.97,
    )
    fig.text(
        0.5, 0.013,
        "Vertical shading follows paper thresholds (<58% Execution, 58–80% Reasoning, ≥80% Transition)  |  Threshold: < 1% row max (Sec. 3.1 fn. 2 & App. C.2)",
        ha="center", va="bottom", fontsize=8.0, color="#555555",
    )

    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.94], h_pad=1.5, w_pad=1.4)
    OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_MAIN, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_MAIN}")


def plot_diagnostic_overview(c2: dict, exp_a: dict, exp_b: dict, sweep: dict):
    rh = c2["prompts"]["AIME24_Rhombus"]
    dc = rh["downsampled_curves"]
    grid = np.linspace(0.0, 100.0, 501)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=300)

    # (a) KDE probability density curves (L10) vs synthetic tri-modal reference
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    synth = np.concatenate([rng.normal(48, 4.0, 300), rng.normal(70, 4.5, 350), rng.normal(90, 3.8, 300)])
    d_synth = gaussian_kde_curve(synth, grid, bw_factor=0.22)
    ax.plot(grid, d_synth / d_synth.max(), color="#888888", linestyle="--", linewidth=1.4, label="Synthetic Fig. 3(a) Tri-Modal Ref")

    for key, lbl, col in [
        ("c2_grpmean_1pct", "Strict App. C.2 (Unimodal ~99%)", "#d62728"),
        ("c2_nosink1_grpmean", "No BOS Sink (Unimodal ~96%)", "#1f77b4"),
        ("c2_win1024_grpmean", "Window W=1024 (Unimodal ~91%)", "#2ca02c"),
        ("c2_win128_grpmean", "Window W=128 (Unimodal ~38%)", "#ff7f0e"),
    ]:
        arr = np.asarray(dc["L10"][key], dtype=float)[4:]
        dens = gaussian_kde_curve(arr, grid, bw_factor=0.22)
        ax.plot(grid, dens / dens.max(), color=col, linewidth=1.6, label=lbl)

    ax.set_title("(a) Layer 10 KDE Density Curves (bw = 0.22, Normalized)", fontweight="bold", fontsize=9.8, pad=6)
    ax.set_xlabel("Attention Sparsity (%)")
    ax.set_ylabel("Normalized Density")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.48)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, linestyle="--", linewidth=0.45, color="#cccccc", alpha=0.8)
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        columnspacing=0.9,
        handlelength=1.4,
    )

    # (b) Selected Literature Matrix-Level Preprocessings (Exp A, L10 on Rhombus)
    ax = axes[0, 1]
    ms = exp_a["prompts"]["AIME24_Rhombus"]["metrics_summary"]
    sel_a = [
        ("c2_grpmean_1pct", "Strict App. C.2"),
        ("rkv_maxpool1d_k15", "R-KV MaxPool1D (k=15)"),
        ("snapkv_avgpool1d_k15", "SnapKV AvgPool1D (k=15)"),
        ("obswin_q32_nosink4_avgp5", "SnapKV Full (32Q+NoSink4)"),
        ("dyn_drop_top16", "Dynamic Drop Top-16 Keys"),
        ("block16_sum_nosink", "PagedAttn Block-16 Sum"),
        ("block128_sum_nosink", "Segment-128 Sum"),
        ("raas_abs_1e4", "RaaS Abs Threshold (<1e-4)"),
    ]
    labels_a = [lbl for _, lbl in sel_a]
    means_a = [ms[k]["L10_mean"] for k, _ in sel_a]
    stds_a = [ms[k]["L10_std"] for k, _ in sel_a]
    y_pos = np.arange(len(sel_a))
    ax.barh(y_pos, means_a, xerr=stds_a, height=0.62, color="#4c8cbf", alpha=0.85, capsize=3, error_kw={"lw": 1.0, "color": "#333333"})
    for idx, (k, _) in enumerate(sel_a):
        tx = max(means_a[idx] + stds_a[idx] + 2.5, 104.0) if (means_a[idx] + stds_a[idx]) > 96.0 else (means_a[idx] + stds_a[idx] + 2.5)
        ax.text(tx, idx, "0/32 tri", va="center", ha="left", fontsize=7.8, color="#b22222", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 126)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Layer 10 Sparsity Mean ± Std (%)")
    ax.set_title("(b) 21 Literature Matrix Preprocessings (All 0/32 Tri-Modal)", fontweight="bold", fontsize=9.8, pad=6)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.45, color="#cccccc", alpha=0.8)

    # (c) Live Evicted-KV Closed Loops (Exp B: ThinKV TBE & H2O k=512)
    ax = axes[1, 0]
    tbe_m = exp_b["regimes"]["tbe_anneal"]["metrics_summary"]
    h2o_m = exp_b["regimes"]["h2o_k512"]["metrics_summary"]
    sel_b = [
        ("c2_grpmean_1pct", "Strict C.2"),
        ("c2_nosink1_grpmean", "No BOS Sink"),
        ("rkv_maxpool1d_k5", "R-KV MaxP5"),
        ("snapkv_avgpool1d_k5", "SnapKV AvgP5"),
        ("dyn_drop_top4", "Drop Top-4"),
        ("block16_sum_nosink", "Block-16 Sum"),
    ]
    xb = np.arange(len(sel_b))
    w = 0.35
    ax.bar(xb - w / 2, [tbe_m[k]["L10_mean"] for k, _ in sel_b], width=w, label="TBE-Style Annealing Proxy (0/32 tri)", color="#2a9d8f", alpha=0.9)
    ax.bar(xb + w / 2, [h2o_m[k]["L10_mean"] for k, _ in sel_b], width=w, label="H2O k=512 Fixed Budget (0/32 tri)", color="#e76f51", alpha=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in sel_b], fontsize=8.2, rotation=18, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Layer 10 Sparsity Mean (%)")
    ax.set_title("(c) Live Evicted-KV Closed Loops (4.5K Steps, No Length Drift)", fontweight="bold", fontsize=9.8, pad=6)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.45, color="#cccccc", alpha=0.8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # (d) Detrended Autocorrelation acf(50) & 315,000-Combo Post-Processing Sweep
    ax = axes[1, 1]
    acf_items = [
        ("Synthetic Ref", sweep["synthetic_fig3_reference"]["detrended_acf50"], "#7f7f7f"),
        ("Strict C.2", ms["c2_grpmean_1pct"]["L10_det_acf50"], "#1f77b4"),
        ("R-KV MaxP15", ms["rkv_maxpool1d_k15"]["L10_det_acf50"], "#4c8cbf"),
        ("SnapKV Full", ms["obswin_q32_nosink4_avgp5"]["L10_det_acf50"], "#4c8cbf"),
        ("Block-16 Sum", ms["block16_sum_nosink"]["L10_det_acf50"], "#4c8cbf"),
        ("TBE Proxy", tbe_m["c2_nosink1_grpmean"]["L10_det_acf50"], "#2a9d8f"),
        ("H2O k=512", h2o_m["c2_nosink1_grpmean"]["L10_det_acf50"], "#e76f51"),
    ]
    xa = np.arange(len(acf_items))
    vals_a = [v for _, v, _ in acf_items]
    cols_a = [c for _, _, c in acf_items]
    bars = ax.bar(xa, vals_a, width=0.58, color=cols_a, alpha=0.88)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax.axhline(0.40, color="#b22222", linestyle="--", linewidth=1.0, label="Plateau Persistence Threshold (0.40)")
    ax.set_xticks(xa)
    ax.set_xticklabels([n for n, _, _ in acf_items], fontsize=8.0, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Detrended Autocorrelation acf(lag=50)")
    ax.set_title(f"(d) Plateau Persistence & {sweep['total_combinations_tested']:,}-Combo Sweep (0 Hits)", fontweight="bold", fontsize=9.8, pad=6)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.45, color="#cccccc", alpha=0.8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(
        "Extended Diagnostics: KDE Probability Density, 21 Matrix Preprocessings, Evicted-KV Loops & Post-Processing Sweep",
        fontsize=11.6, fontweight="bold", color="#111111", y=0.975,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945], h_pad=1.8, w_pad=1.6)
    fig.savefig(OUT_DIAG, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_DIAG}")


def main():
    c2 = json.loads(C2_JSON.read_text(encoding="utf-8"))
    exp_a = json.loads(EXP_A_JSON.read_text(encoding="utf-8"))
    exp_b = json.loads(EXP_B_JSON.read_text(encoding="utf-8"))
    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    plot_main_figure(c2)
    plot_diagnostic_overview(c2, exp_a, exp_b, sweep)


if __name__ == "__main__":
    main()
