# ThinKV Attention Sparsity Reproduction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/znzryb/thinkv-sparsity-repro/blob/main/thinkv_sparsity_repro.ipynb)

A minimal, self-contained reproduction script and runnable Google Colab notebook for inspecting the layer-wise attention sparsity curves reported in **ThinKV (ICLR 2026)** (*ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models*, Fig. 3(a) & Fig. 14).

> **Purpose:** This repository was created while studying ThinKV to share our exact implementation cleanly and transparently, in case we missed an implementation or preprocessing detail when attempting to reproduce the tri-modal sparsity pattern. Feedback and pointers are very welcome!

---

## Setup

- **Model:** [`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) (BF16, Hugging Face `eager` attention, verified single BOS token)
- **Prompts:** AIME 2024 I #9 (the rhombus problem from Appendix §E.17) and AIME 2024 I #1 (Aya's walk)
- **Target Layers:** Layer 10 (Fig. 3(a)) and Layer 12 (Fig. 14), plus full 32-layer logging
- **Sparsity Definitions Implemented:**
  - **Strict Appendix §C.2 Eq. (2)–(4) (`c2_grpmean_1pct` / `c2_pergrp_1pct`):** Intercept pre-softmax scaled dot-product logits $q_{h,g}K_h^\top/\sqrt{d}$, apply GQA group-wise `maxpool`, apply `softmax`, average across groups, and compute the fraction of entries below $1\%$ of the row-wise maximum (§3.1 Footnote 2).
  - **Equivalence Guard:** Before generation, the hooked `eager_attention_forward` is verified against unmodified native `eager` attention on both prefill (`use_cache=False`) and 5-step cached decoding (`DynamicCache`), achieving `max |diff| = 0.0` across all 32 layers.
  - **Additional Diagnostic Variants:** Excluding position-0 BOS sink (`c2_nosink1_grpmean`), excluding first 4 sinks (`c2_nosink4_grpmean`), generated-tokens-only (`c2_genonly_grpmean`), local sliding windows (`W = 1024`, `W = 128`), unscaled logits, stricter thresholds (`0.1%`, `0.01%`), top-99% CDF coverage, and post-softmax baselines (`post_head_1pct`, `post_gqa_1pct`).

---

## Observed Output (NVIDIA L4, 22 GB VRAM)

Using the archived run in [`results/r1_llama8b_c2_summary.json`](results/r1_llama8b_c2_summary.json) (AIME 2024 I #9 Rhombus, 7,522 thinking steps):

![Reproduced Attention Sparsity](figures/repro_r1_llama8b_sparsity.png)

| Metric (Layer 10, AIME24 I #9) | Mean ± Std | L10 Trimodal Modes (KDE) |
| :--- | :---: | :---: |
| `c2_grpmean_1pct` (Strict App. §C.2) | `97.8% ± 3.2%` | Unimodal (~99.0%) |
| `c2_pergrp_1pct` (Per-group then avg) | `97.8% ± 2.9%` | Unimodal (~98.9%) |
| `c2_nosink1_grpmean` (BOS removed) | `90.6% ± 12.8%` | Unimodal (~96.1%) |
| `c2_win128_grpmean` (Sliding window `W=128`) | `38.9% ± 16.9%` | Unimodal (~38.3%) |
| `c2_sink0_weight` (Position-0 BOS share) | `30.1% ± 7.5%` | — |

---

## Quick Start

### Option 1: Run on Google Colab (Recommended)

Click the **Open in Colab** badge at the top of this README, select a GPU with $\ge 20\text{ GB}$ VRAM (e.g., **NVIDIA L4** or **A100**), and run all cells.

### Option 2: Run Locally on a GPU

```bash
pip install -r requirements.txt

# Run on the Appendix E.17 rhombus prompt (default, ~15-20 min on NVIDIA L4)
python reproduce_sparsity.py --prompt rhombus --max-new-tokens 12288 --out-dir ./outputs

# Quick smoke run (2,048 steps, ~3 min on NVIDIA L4)
python reproduce_sparsity.py --prompt aya --max-new-tokens 2048 --out-dir ./outputs
```

### Option 3: Re-plot from Included Summary JSON (No GPU Needed)

```bash
pip install matplotlib numpy
python plot_from_summary.py
```

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── reproduce_sparsity.py                 # Self-contained CLI script (hook + 0.0 equiv check + decode + plot)
├── thinkv_sparsity_repro.ipynb           # One-click Google Colab notebook
├── plot_from_summary.py                  # Re-generate figure offline from JSON summary
├── results/
│   └── r1_llama8b_c2_summary.json        # Recorded 32-layer x 15-metric summary (AIME24 I #1 & #9)
└── figures/
    └── repro_r1_llama8b_sparsity.png     # 2x2 sparsity plot rendered from the summary JSON
```
