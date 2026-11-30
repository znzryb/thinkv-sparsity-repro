# ThinKV Attention Sparsity — Learning & Reproduction Notes

[![Open In Colab](figures/open_in_colab.svg)](https://colab.research.google.com/github/znzryb/thinkv-sparsity-repro/blob/main/thinkv_sparsity_repro.ipynb)

Hi! I am a student recently learning about KV cache compression for large reasoning models. While reading **ThinKV (ICLR 2026)** (*ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models*), I found the idea of connecting CoT thought dynamics with thought-adaptive quantization/eviction very inspiring, so I tried to reproduce the layer-wise attention sparsity curves in **Figure 3(a)** and **Figure 14** as a learning exercise.

> **Note:** Since I am still quite new to this area, the curves I obtained so far look quite different from the tri-modal patterns shown in the paper. I suspect I may have misunderstood a detail or missed an important preprocessing/implementation step. I put my scripts and recorded outputs here purely for transparency and learning—**any pointers, corrections, or issues would be greatly appreciated!**

---

## What I Have Tried So Far

Before running the measurements on `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (BF16, Hugging Face `eager` attention, single BOS token), I added a quick sanity check verifying that my pre-softmax attention hook matches unmodified native `eager` attention on prefill and 5-step `DynamicCache` decoding.

| Attempt | Script | What I Tested | What I Observed in My Runs | Saved Summary |
| :--- | :--- | :--- | :--- | :--- |
| **1. Literal App. §C.2 + Basic Variants** | [`reproduce_sparsity.py`](reproduce_sparsity.py) | 32 layers × 15 definitions (pre-softmax GQA maxpool → softmax, `< 1%` row max, excluding BOS sink, local windows `W=128/1024`, etc.) on AIME 2024 I `#9` (7,522 steps) & `#1` (1,623 steps) | Curves climbed monotonically and saturated near ~95%–99% (unimodal KDE across 32 layers and 8 KV groups) | [`r1_llama8b_c2_summary.json`](results/r1_llama8b_c2_summary.json) |
| **1b. Post-Softmax & Per-Head Check** | [`reproduce_sparsity.py`](reproduce_sparsity.py) | 13 post-softmax definitions across 32 layers, plus inspecting all 32 individual Q-heads at Layer 10 | Similar unimodal curves; individual Q-heads also stayed high without three clear plateaus | [`r1_llama8b_postsoftmax_summary.json`](results/r1_llama8b_postsoftmax_summary.json) |
| **2. Common Matrix Preprocessings** | [`scripts/exp_matrix_preprocessing.py`](scripts/exp_matrix_preprocessing.py) | 21 matrix-level preprocessings borrowed from related KV-compression works (R-KV 1D MaxPool, SnapKV 1D AvgPool & 16/32-query observation windows, dropping 4 sinks, dynamic top-`K` removal, PagedAttention block sums, RaaS absolute thresholds) | Lowered the average sparsity into the ~40%–90% range, though the trajectories still looked unimodal with short-range fluctuations (`acf(50) ≈ 0.03–0.12`) | [`exp_matrix_preproc_summary.json`](results/exp_matrix_preproc_summary.json) |
| **3. Bounded / Evicted-KV Proxy Loops** | [`scripts/exp_evicted_kv_closedloop.py`](scripts/exp_evicted_kv_closedloop.py) | Live physical KV eviction over 4,500 steps to test whether bounded KV length helps: a simplified keyword-triggered, top-`k` **TBE-style annealing proxy** (`kv_len=116–1025`) and a fixed-budget **H2O `k=512`** loop | Removed the upward length drift, though I still did not see clear tri-modal plateaus under these simplified proxies | [`exp_evicted_kv_summary.json`](results/exp_evicted_kv_summary.json) |
| **4. Offline Post-Processing & KDE Sweep** | [`scripts/exp_postproc_kde_sweep.py`](scripts/exp_postproc_kde_sweep.py) | Exploratory CPU sweep over 315,000 combinations of warmup trimming, rescaling, detrending, smoothing, and KDE bandwidths across the recorded series | Did not find a combination producing both 3 well-separated KDE modes and plateau-like persistence | [`postproc_kde_sweep_summary.json`](results/postproc_kde_sweep_summary.json) |
| **5. Qwen3-8B Check** | [`scripts/exp_qwen3_36layers.py`](scripts/exp_qwen3_36layers.py) | `Qwen/Qwen3-8B` (evaluated in App. §E.13), inspecting all 36 layers with per-head and GQA max-pool sparsity | Observed unimodal upward-drifting curves across layers | [`qwen3_8b_summary.json`](results/qwen3_8b_summary.json) |

---

## Where I Might Be Missing Something

Because I am reproducing solely from the paper text without official code, there are several places where my implementation may differ from what the authors actually did:
- Whether attention sparsity in Fig. 3 / Fig. 14 is computed over a specific token window, after excluding prompt/sink tokens in a particular way, or over a specific subset of heads;
- Whether there is a smoothing/aggregation step across decode steps (or across a full thought segment) before plotting and fitting KDE;
- Whether my simplified eviction proxy (top-`k` instead of post-RoPE K-means clustering, without 4/2-bit TBQ quantization) behaves differently from the full ThinKV system.

If you spot an obvious mistake in my code, please feel free to open an issue or reach out—I would be very grateful to learn!

---

## Plots From My Current Runs

### 1. Side-by-Side Comparison: ThinKV Paper (Left) vs. My Reproduction (Right & Bottom)

![Attention Sparsity Comparison](figures/comparison_paper_vs_repro.png)

*Panels (a) and (c) are excerpted from ThinKV (Ramachandran et al., ICLR 2026), Fig. 3(a) and Fig. 14, solely for side-by-side visual comparison.*

### 2. KDE Density Curves & Additional Diagnostic Checks

![Extended Diagnostics](figures/repro_kde_and_preproc_overview_v2.png)

---

## How to Run

### Option 1: Google Colab (One Click)

Click the **Open in Colab** badge at the top of this README, select a GPU with $\ge 20\text{ GB}$ VRAM (e.g., **NVIDIA L4** or **A100**), and run the cells you are interested in.

### Option 2: Local GPU / CPU

```bash
pip install -r requirements.txt

# 1. Core App. C.2 script (DeepSeek-R1-Distill-Llama-8B)
python reproduce_sparsity.py --prompt rhombus --max-new-tokens 12288 --out-dir ./outputs

# 2. 21 matrix-level preprocessings (replays saved trajectory)
python scripts/exp_matrix_preprocessing.py --prompt rhombus --trajectory-npz ./outputs/AIME24_Rhombus_sparsity.npz

# 3. Simplified evicted-KV proxy loops (TBE-style annealing proxy & H2O k=512)
python scripts/exp_evicted_kv_closedloop.py --regimes tbe_anneal h2o_k512 --max-steps 4500

# 4. Offline post-processing & KDE sweep (CPU only, ~30s)
python scripts/exp_postproc_kde_sweep.py

# 5. Qwen3-8B all-36-layer check
python scripts/exp_qwen3_36layers.py --max-new-tokens 2048
```

### Option 3: Re-Plot From Included Summaries (No GPU Needed)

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
├── reproduce_sparsity.py                         # Core App. C.2 sparsity logging script
├── thinkv_sparsity_repro.ipynb                   # Runnable Google Colab notebook
├── plot_from_summary.py                          # Offline plotting script
├── scripts/
│   ├── exp_matrix_preprocessing.py               # 21 matrix-level preprocessings
│   ├── exp_evicted_kv_closedloop.py              # Simplified evicted-KV proxy loops
│   ├── exp_postproc_kde_sweep.py                 # Offline post-processing & KDE sweep (CPU)
│   └── exp_qwen3_36layers.py                     # Qwen3-8B all-36-layer script
├── results/
│   ├── r1_llama8b_c2_summary.json                # App. C.2 recorded summary
│   ├── r1_llama8b_postsoftmax_summary.json       # Post-softmax & 32 Q-head recorded summary
│   ├── exp_matrix_preproc_summary.json           # 21 matrix preprocessings summary
│   ├── exp_evicted_kv_summary.json               # Evicted-KV proxy loops summary
│   ├── postproc_kde_sweep_summary.json           # Offline KDE sweep summary
│   └── qwen3_8b_summary.json                     # Qwen3-8B recorded summary
└── figures/
    ├── open_in_colab.svg                         # Local Colab badge
    ├── comparison_paper_vs_repro.png             # Side-by-side comparison figure (paper vs. repro)
    ├── repro_r1_llama8b_sparsity_v3.png          # Standalone 2x2 reproduction figure (from plot_from_summary.py)
    └── repro_kde_and_preproc_overview_v2.png     # KDE & diagnostic overview figure
```
