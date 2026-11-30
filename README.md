# ThinKV Attention Sparsity Reproduction

[![Open In Colab](https://colab.research.google.com/github/znzryb/thinkv-sparsity-repro/blob/main/thinkv_sparsity_repro.ipynb)](https://colab.research.google.com/github/znzryb/thinkv-sparsity-repro/blob/main/thinkv_sparsity_repro.ipynb)

A complete, self-contained reproduction suite and runnable Google Colab notebook for inspecting the layer-wise attention sparsity curves and tri-modal KDE distributions reported in **ThinKV (ICLR 2026)** (*ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models*, Fig. 3(a) & Fig. 14).

> **Purpose:** This repository transparently documents all of our reproduction attempts—from the literal Appendix §C.2 definition to 21 literature matrix-level preprocessings (R-KV, SnapKV, StreamingLLM, PagedAttention blocks, RaaS), live evicted-KV closed loops (ThinKV TBE annealing & H2O), a 315,000-combination offline post-processing/KDE sweep, and Qwen3-8B all-36-layer checks—so anyone (especially the authors) can quickly inspect our code and point out any implementation detail we might have missed.

---

## Summary of All Reproduction Attempts

All experiments on `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (BF16, Hugging Face `eager` attention, verified single BOS) pass a strict **0.0 max logit-difference equivalence gate** against native unmodified `eager` attention on both prefill and multi-step `DynamicCache` decoding before collecting metrics.

| Experiment | Script | Scope Tested | Tri-Modal Layers / Hits | Recorded Summary |
| :--- | :--- | :--- | :---: | :--- |
| **1. Strict App. §C.2 + Common Variants** | [`reproduce_sparsity.py`](reproduce_sparsity.py) | 32 layers × 15 metrics + 8 KV groups (`AIME24 I #9` 7,522 steps & `#1` 1,623 steps) | **`0 / 32`** layers (`0 / 8` KV groups) | [`r1_llama8b_c2_summary.json`](results/r1_llama8b_c2_summary.json) |
| **1b. Post-Softmax + Per-Q-Head Scan** | [`reproduce_sparsity.py`](reproduce_sparsity.py) | 32 layers × 13 post-softmax metrics + all 32 independent Q-heads on L10 | **`0 / 32`** layers (`0 / 32` Q-heads) | [`r1_llama8b_postsoftmax_summary.json`](results/r1_llama8b_postsoftmax_summary.json) |
| **2. Literature Matrix Preprocessings** | [`scripts/exp_matrix_preprocessing.py`](scripts/exp_matrix_preprocessing.py) | **21 matrix-level methods** across 32 layers: R-KV 1D MaxPool (`k=5,15,31`), SnapKV 1D AvgPool (`k=5,15,31`), 16/32-query observation windows, drop-4-sinks, dynamic top-`K` key removal (`K=1,4,16`), PagedAttention block sums (`16,64,128`), RaaS absolute thresholds (`1e-3, 1e-4`) | **`0 / 32`** across all 21 methods (`det_acf(50) = 0.03–0.12`) | [`exp_matrix_preproc_summary.json`](results/exp_matrix_preproc_summary.json) |
| **3. Live Evicted-KV Closed Loops** | [`scripts/exp_evicted_kv_closedloop.py`](scripts/exp_evicted_kv_closedloop.py) | Live physical KV eviction over 4,500 decode steps: **TBE-style annealing proxy** (keyword-triggered §4.3 schedule `R={64..4}` with top-k retention, `kv_len=116–1025`, 66 evictions) & **H2O `k=512` fixed budget** (123 evictions, zero length drift) | **`0 / 32`** across both regimes (`det_acf(50) = 0.08–0.25`) | [`exp_evicted_kv_summary.json`](results/exp_evicted_kv_summary.json) |
| **4. Offline Post-Processing & KDE Sweep** | [`scripts/exp_postproc_kde_sweep.py`](scripts/exp_postproc_kde_sweep.py) | **315,000 combinations** (250 recorded layer/metric series × 3 warmup trims × 3 non-linear transforms × 4 detrendings × 7 smoothers × 5 KDE bandwidths; no GPU required) | **`0 / 315,000`** clean tri-modal plateau hits (vs. synthetic Fig. 3 ref: `3 modes, vd=0.56, acf50=0.88`) | [`postproc_kde_sweep_summary.json`](results/postproc_kde_sweep_summary.json) |
| **5. Qwen3-8B All-36-Layer Check** | [`scripts/exp_qwen3_36layers.py`](scripts/exp_qwen3_36layers.py) | `Qwen/Qwen3-8B` (evaluated in ThinKV App. §E.13), all 36 layers, per-head & GQA max-pool | **`0 / 36`** layers | [`qwen3_8b_summary.json`](results/qwen3_8b_summary.json) |

---

## Visual Overview

### 1. Sparsity Trajectories (Paper-Matched Vertical Shading & Step Intervals)

Using the exact same vertical background shading convention as ThinKV Fig. 3(a) / Fig. 14 (`<58%` Execution, `58–80%` Reasoning, `≥80%` Transition) and matched x-axis step ticks (`2,000`-step ticks for L10; exact `0–2,750` range with `500`-step ticks for L12):

![Reproduced Attention Sparsity](figures/repro_r1_llama8b_sparsity.png?raw=1&v=2)

### 2. KDE Probability Density Curves, 21 Matrix Preprocessings, Evicted-KV Loops & 315K Sweep

![Extended Diagnostics](figures/repro_kde_and_preproc_overview.png?raw=1&v=2)

---

## Quick Start

### Option 1: Run on Google Colab (One Click)

Click the **Open in Colab** badge at the top of this README, select a GPU with $\ge 20\text{ GB}$ VRAM (e.g., **NVIDIA L4** or **A100**), choose which experiment(s) to run, and execute all cells.

### Option 2: Run Locally

```bash
pip install -r requirements.txt

# Exp 1: Strict App. C.2 (15 metrics, 32 layers, 0.0-diff equivalence guard)
python reproduce_sparsity.py --prompt rhombus --max-new-tokens 12288 --out-dir ./outputs

# Exp 2: 21 literature matrix-level preprocessings (R-KV, SnapKV, PagedAttn, RaaS, etc.)
python scripts/exp_matrix_preprocessing.py --prompt rhombus --trajectory-npz ./outputs/AIME24_Rhombus_sparsity.npz

# Exp 3: Live evicted-KV closed-loop runs (ThinKV TBE annealing & H2O k=512)
python scripts/exp_evicted_kv_closedloop.py --regimes tbe_anneal h2o_k512 --max-steps 4500

# Exp 4: 315,000-combination offline post-processing & KDE sweep (CPU only, ~30s)
python scripts/exp_postproc_kde_sweep.py

# Exp 5: Qwen3-8B all-36-layer check
python scripts/exp_qwen3_36layers.py --max-new-tokens 2048
```

### Option 3: Re-Generate All Figures Offline (No GPU Needed)

```bash
pip install matplotlib numpy
python plot_from_summary.py
```

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── reproduce_sparsity.py                         # Exp 1: Core strict App. C.2 + 0.0 equiv guard
├── thinkv_sparsity_repro.ipynb                   # Runnable Google Colab notebook for Exp 1–5
├── plot_from_summary.py                          # Re-generate all figures offline from JSONs
├── scripts/
│   ├── exp_matrix_preprocessing.py               # Exp 2: 21 literature matrix preprocessings
│   ├── exp_evicted_kv_closedloop.py              # Exp 3: Live TBE annealing & H2O k=512 loops
│   ├── exp_postproc_kde_sweep.py                 # Exp 4: 315,000-combo offline KDE sweep (CPU)
│   └── exp_qwen3_36layers.py                     # Exp 5: Qwen3-8B all-36-layer check
├── results/
│   ├── r1_llama8b_c2_summary.json                # Exp 1 archived summary
│   ├── r1_llama8b_postsoftmax_summary.json       # Exp 1b archived summary (incl. 32 Q-heads)
│   ├── exp_matrix_preproc_summary.json           # Exp 2 archived summary (21 methods x 32L)
│   ├── exp_evicted_kv_summary.json               # Exp 3 archived summary (TBE & H2O)
│   ├── postproc_kde_sweep_summary.json           # Exp 4 archived summary (315,000 combos)
│   └── qwen3_8b_summary.json                     # Exp 5 archived summary (Qwen3-8B 36L)
└── figures/
    ├── repro_r1_llama8b_sparsity.png             # Paper-matched vertical shading 2x2 figure
    └── repro_kde_and_preproc_overview.png        # KDE density + 21 preproc + evicted KV + sweep
```
