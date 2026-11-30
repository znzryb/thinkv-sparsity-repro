#!/usr/bin/env python3
"""Minimal reproduction of ThinKV (ICLR 2026) layer-wise attention sparsity.

Implements the attention sparsity definition from Sec. 3.1 Footnote 2 and
Appendix C.2 Eq. (2)-(4) (pre-softmax GQA group maxpool -> softmax -> <1% of
row max) on DeepSeek-R1-Distill-Llama-8B, alongside common diagnostic variants
(excluding position-0 BOS sink, local sliding windows, and post-softmax).

Verified to match native Hugging Face `eager` attention with 0.0 max logit diff
on both prefill and multi-step DynamicCache decoding before running generation.
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import transformers.models.llama.modeling_llama as m_llama
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

AIME_PROMPTS = {
    "rhombus": {
        "id": "AIME24_Rhombus",
        "title": "AIME 2024 I #9 (Appendix E.17 Rhombus)",
        "prompt": (
            "Let ABCD be a rhombus whose vertices all lie on the hyperbola "
            "x^2/20 - y^2/24 = 1 and are in that order. If its diagonals intersect "
            "at the origin, find the largest number less than BD^2 for all rhombuses ABCD.\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        ),
    },
    "aya": {
        "id": "AIME24_P1_Aya",
        "title": "AIME 2024 I #1 (Aya's Walk)",
        "prompt": (
            "Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop afterwards. "
            "When she walks at a constant speed of s kilometers per hour, the walk takes her 4 hours, "
            "including t minutes spent in the coffee shop. When she walks at s + 2 kilometers per hour, "
            "the walk takes her 2 hours and 24 minutes, including t minutes spent in the coffee shop. "
            "Suppose Aya walks at s + 1/2 kilometers per hour. Find the number of minutes the walk takes her, "
            "including the t minutes spent in the coffee shop.\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        ),
    },
}

METRIC_NAMES = [
    "c2_grpmean_1pct",      # 0: Strict App. C.2 Eq.(2)-(4): softmax(maxpool(logits)), avg across groups, <1% row max
    "c2_pergrp_1pct",       # 1: Strict App. C.2 Eq.(2)-(4): <1% row max per KV group, then avg across groups
    "c2_nosink1_grpmean",   # 2: Strict App. C.2 excluding pos-0 BOS token before softmax
    "c2_nosink4_grpmean",   # 3: Strict App. C.2 excluding first 4 sink tokens before softmax
    "c2_genonly_grpmean",   # 4: Strict App. C.2 over generated tokens only (prompt_len:)
    "c2_win1024_grpmean",   # 5: Strict App. C.2 over most recent 1024 keys
    "c2_win128_grpmean",    # 6: Strict App. C.2 over most recent 128 keys
    "c2_unscaled_fn2",      # 7: Literal fn. 2 without 1/sqrt(d) scaling
    "c2_0p1pct",            # 8: Strict App. C.2 with <0.1% row max threshold
    "c2_0p01pct",           # 9: Strict App. C.2 with <0.01% row max threshold
    "c2_cdf99_sparse",      # 10: Fraction of keys outside top-99% cumulative attention mass
    "c2_sink0_weight",      # 11: Position-0 (BOS) attention share (%)
    "c2_row_max",           # 12: Row maximum attention weight (%)
    "post_head_1pct",       # 13: Post-softmax per-Q-head <1% row max, averaged across Q heads
    "post_gqa_1pct",        # 14: Post-softmax GQA maxpool, <1% row max
]


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _c2_sparsity_from_group_logits(grp_logits: torch.Tensor):
    a_grp = torch.softmax(grp_logits, dim=-1)  # Eq. (4): [H_kv, L]
    a_bar = a_grp.mean(dim=0)                  # Averaged across KV groups: [L]
    s_bar = (a_bar < (0.01 * a_bar.max())).float().mean().item() * 100.0
    return a_grp, a_bar, s_bar


@torch.no_grad()
def compute_metrics(
    pre_logits: torch.Tensor,
    post_attn: torch.Tensor,
    prompt_len: int,
    num_kv_heads: int,
    gqa_group: int,
    sqrt_head_dim: float,
):
    lg = pre_logits[0, :, -1, :].float()  # [H_q, seq_len]
    pa = post_attn[0, :, -1, :].float()   # [H_q, seq_len]
    seq_len = lg.shape[-1]

    # Strict Appendix C.2 Eq. (2)-(4): pre-softmax GQA group maxpool -> softmax
    lg_g = lg.view(num_kv_heads, gqa_group, seq_len)
    grp_logits = lg_g.max(dim=1).values  # [H_kv, seq_len]
    a_grp, a_bar, c2_grpmean_1pct = _c2_sparsity_from_group_logits(grp_logits)

    per_grp_vec = (a_grp < (0.01 * a_grp.max(dim=-1, keepdim=True).values)).float().mean(dim=-1) * 100.0
    c2_pergrp_1pct = per_grp_vec.mean().item()

    _, _, c2_nosink1 = _c2_sparsity_from_group_logits(grp_logits[:, 1:]) if seq_len > 1 else (None, None, c2_grpmean_1pct)
    _, _, c2_nosink4 = _c2_sparsity_from_group_logits(grp_logits[:, 4:]) if seq_len > 4 else (None, None, c2_nosink1)

    if seq_len > prompt_len + 4:
        _, _, c2_genonly = _c2_sparsity_from_group_logits(grp_logits[:, prompt_len:])
    else:
        c2_genonly = c2_grpmean_1pct

    _, _, c2_win1024 = _c2_sparsity_from_group_logits(grp_logits[:, -1024:]) if seq_len > 1024 else (None, None, c2_grpmean_1pct)
    _, _, c2_win128 = _c2_sparsity_from_group_logits(grp_logits[:, -128:]) if seq_len > 128 else (None, None, c2_grpmean_1pct)
    _, _, c2_unscaled = _c2_sparsity_from_group_logits(grp_logits * sqrt_head_dim)

    bar_max = a_bar.max()
    c2_0p1pct = (a_bar < (0.001 * bar_max)).float().mean().item() * 100.0
    c2_0p01pct = (a_bar < (0.0001 * bar_max)).float().mean().item() * 100.0

    sorted_bar, _ = torch.sort(a_bar, descending=True)
    csum = torch.cumsum(sorted_bar, dim=-1)
    k99 = (csum < 0.99).float().sum().item() + 1.0
    c2_cdf99 = (1.0 - min(k99 / seq_len, 1.0)) * 100.0

    c2_sink0 = a_bar[0].item() * 100.0
    c2_row_max = bar_max.item() * 100.0

    # Post-softmax baselines
    pa_max = pa.max(dim=-1, keepdim=True).values
    post_head_1pct = (pa < (0.01 * pa_max)).float().mean().item() * 100.0
    pa_grp = pa.view(num_kv_heads, gqa_group, seq_len).max(dim=1).values
    post_gqa_1pct = (pa_grp < (0.01 * pa_grp.max(dim=-1, keepdim=True).values)).float().mean().item() * 100.0

    return (
        c2_grpmean_1pct, c2_pergrp_1pct,
        c2_nosink1, c2_nosink4, c2_genonly,
        c2_win1024, c2_win128, c2_unscaled,
        c2_0p1pct, c2_0p01pct, c2_cdf99,
        c2_sink0, c2_row_max,
        post_head_1pct, post_gqa_1pct,
    )


def sample_next_token(logits: torch.Tensor, temperature: float = 0.6, top_p: float = 0.95):
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumprobs - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    next_idx = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_indices.gather(-1, next_idx)


def _shade_vertical_regimes(ax, steps: np.ndarray, y: np.ndarray, theta1: float = 58.0, theta2: float = 80.0):
    bg = {"R": "#d8e8f3", "E": "#fdf0e2", "T": "#f7dcdf"}
    if len(steps) < 2:
        return
    labels = np.where(y >= theta2, "T", np.where(y >= theta1, "R", "E"))
    step_w = float(steps[1] - steps[0])
    start_idx = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start_idx]:
            ax.axvspan(float(steps[start_idx]), float(steps[i - 1]) + step_w, color=bg[labels[start_idx]], alpha=0.95, lw=0, zorder=0)
            start_idx = i


def plot_result(metrics: np.ndarray, think_end: int, prompt_title: str, out_png: Path):
    from matplotlib.patches import Patch

    steps = np.arange(think_end)
    l12_end = min(think_end, 2750)
    steps_l12 = np.arange(l12_end)
    legend_handles = [
        Patch(facecolor="#a7c9e2", edgecolor="none", label="Reasoning"),
        Patch(facecolor="#fbe1c6", edgecolor="none", label="Execution"),
        Patch(facecolor="#efb2b8", edgecolor="none", label="Transition"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.8), dpi=300)
    line_color = "#1f77b4"

    l10_xmax = max(10800, think_end)
    l10_ticks = list(range(2000, l10_xmax + 1, 2000))
    l12_xmax = 2750
    l12_ticks = [500, 1000, 1500, 2000, 2500]

    panels = [
        (axes[0, 0], steps, metrics[0, 10, :think_end], (0, l10_xmax), l10_ticks,
         f"(a) Layer 10 — Strict App. C.2 (μ={metrics[0, 10, :think_end].mean():.1f}%)", "lower right", think_end),
        (axes[0, 1], steps_l12, metrics[0, 12, :l12_end], (0, l12_xmax), l12_ticks,
         f"(b) Layer 12 — Strict App. C.2 (0–2750 Matched, μ={metrics[0, 12, :l12_end].mean():.1f}%)", "lower right", l12_end if l12_end < l12_xmax else None),
        (axes[1, 0], steps, metrics[2, 10, :think_end], (0, l10_xmax), l10_ticks,
         f"(c) Layer 10 — Excluding BOS Sink (μ={metrics[2, 10, :think_end].mean():.1f}%)", "lower right", think_end),
        (axes[1, 1], steps, metrics[6, 10, :think_end], (0, l10_xmax), l10_ticks,
         f"(d) Layer 10 — Local Sliding Window W=128 (μ={metrics[6, 10, :think_end].mean():.1f}%)", "upper right", think_end),
    ]

    for ax, st, y, xlim, xticks, title, loc, end_marker in panels:
        _shade_vertical_regimes(ax, st, y, theta1=58.0, theta2=80.0)
        ax.plot(st, y, color=line_color, linewidth=0.85, zorder=2)
        if end_marker is not None and end_marker < xlim[1]:
            ax.axvline(end_marker, color="#555555", linestyle="--", linewidth=1.0, zorder=3)
            offset = (xlim[1] - xlim[0]) * 0.02
            label_y = 52 if loc == "lower right" else 42
            ax.text(
                end_marker + offset,
                label_y,
                f"</think>\n({end_marker:,} steps)",
                fontsize=7.8,
                color="#444444",
                va="center",
                ha="left",
                zorder=4,
            )
        ax.set_title(title, pad=6, fontweight="bold", fontsize=10.3)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Decode Step")
        ax.set_ylabel("Attention Sparsity (%)")
        ax.grid(True, linestyle="--", linewidth=0.45, color="#b8b8b8", alpha=0.6, zorder=1)
        ax.legend(handles=legend_handles, loc=loc, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.4)

    fig.suptitle(f"Reproduced Attention Sparsity: DeepSeek-R1-Distill-Llama-8B on {prompt_title}", fontsize=11.8, fontweight="bold", y=0.968)
    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.935], h_pad=1.5, w_pad=1.4)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Reproduce ThinKV layer-wise attention sparsity curves.")
    parser.add_argument("--prompt", choices=["rhombus", "aya", "both"], default="rhombus")
    parser.add_argument("--max-new-tokens", type=int, default=12288)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required (>= 20 GB VRAM recommended for BF16 8B).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_q_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_q_heads)
    gqa_group = num_q_heads // num_kv_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_q_heads)
    sqrt_head_dim = math.sqrt(head_dim)
    print(f"Loaded {MODEL_ID}: L={num_layers}, H_q={num_q_heads}, H_kv={num_kv_heads}, GQA={gqa_group}, d={head_dim}")

    capture_state = {"enabled": False, "prompt_len": 0, "step_metrics": None}

    def hooked_eager_attention_forward(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        scaling: float,
        dropout: float = 0.0,
        **kwargs,
    ):
        key_states = _repeat_kv(key, module.num_key_value_groups)
        value_states = _repeat_kv(value, module.num_key_value_groups)

        attn_logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_logits = attn_logits + causal_mask

        attn_weights = nn.functional.softmax(attn_logits, dim=-1, dtype=torch.float32).to(query.dtype)

        if capture_state["enabled"] and query.shape[2] == 1:
            capture_state["step_metrics"][module.layer_idx] = compute_metrics(
                attn_logits, attn_weights, capture_state["prompt_len"],
                num_kv_heads, gqa_group, sqrt_head_dim,
            )

        attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    # --- Strict equivalence verification (Prefill + 5-step DynamicCache decode) ---
    orig_eager = getattr(m_llama, "_ORIG_THINKV_EAGER", m_llama.eager_attention_forward)
    m_llama._ORIG_THINKV_EAGER = orig_eager

    with torch.no_grad():
        test_ids = tokenizer("Let ABCD be a rhombus on x^2/20 - y^2/24 = 1.", return_tensors="pt").input_ids.to(model.device)
        model.config._attn_implementation = "eager"
        m_llama.eager_attention_forward = orig_eager
        if "eager" in ALL_ATTENTION_FUNCTIONS:
            del ALL_ATTENTION_FUNCTIONS["eager"]

        ref_prefill = model(input_ids=test_ids, use_cache=False).logits
        cache_ref = DynamicCache()
        r0 = model(input_ids=test_ids, past_key_values=cache_ref, use_cache=True).logits[:, -1, :]
        ref_toks = [r0.argmax(dim=-1, keepdim=True)]
        ref_dec = []
        for _ in range(5):
            rs = model(input_ids=ref_toks[-1], past_key_values=cache_ref, use_cache=True).logits[:, -1, :]
            ref_dec.append(rs)
            ref_toks.append(rs.argmax(dim=-1, keepdim=True))

        m_llama.eager_attention_forward = hooked_eager_attention_forward
        new_prefill = model(input_ids=test_ids, use_cache=False).logits
        prefill_diff = (ref_prefill - new_prefill).abs().max().item()
        assert prefill_diff < 1e-5, f"Prefill mismatch: {prefill_diff}"

        cache_new = DynamicCache()
        n0 = model(input_ids=test_ids, past_key_values=cache_new, use_cache=True).logits[:, -1, :]
        cache_prefill_diff = (r0 - n0).abs().max().item()
        assert cache_prefill_diff < 1e-5, f"Cached prefill mismatch: {cache_prefill_diff}"

        max_dec_diff = 0.0
        capture_state["prompt_len"] = test_ids.shape[1]
        for s in range(5):
            capture_state["enabled"] = True
            capture_state["step_metrics"] = [None] * num_layers
            ns = model(input_ids=ref_toks[s], past_key_values=cache_new, use_cache=True).logits[:, -1, :]
            capture_state["enabled"] = False
            max_dec_diff = max(max_dec_diff, (ref_dec[s] - ns).abs().max().item())
            assert sum(x is not None for x in capture_state["step_metrics"]) == num_layers

        assert max_dec_diff < 1e-5, f"Decode mismatch: {max_dec_diff}"
        print(f"[Equivalence Check PASSED] prefill_diff={prefill_diff:.2e}, decode_diff={max_dec_diff:.2e}, 32/32 layers captured")

    # --- Run selected prompt(s) ---
    prompt_keys = ["rhombus", "aya"] if args.prompt == "both" else [args.prompt]
    eos_ids = model.config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [tokenizer.eos_token_id])

    for key in prompt_keys:
        item = AIME_PROMPTS[key]
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # Single-BOS guard: apply_chat_template already prepends BOS for R1-Llama-8B
        input_ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        if tokenizer.bos_token_id is not None and (input_ids.shape[1] == 0 or input_ids[0, 0].item() != tokenizer.bos_token_id):
            bos = torch.tensor([[tokenizer.bos_token_id]], device=model.device, dtype=input_ids.dtype)
            input_ids = torch.cat([bos, input_ids], dim=1)

        prompt_len = input_ids.shape[1]
        t0 = time.time()

        with torch.no_grad():
            past_kv = DynamicCache()
            capture_state["enabled"] = False
            out = model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)
            next_token = sample_next_token(out.logits[:, -1, :], args.temperature, args.top_p)
            del out

            metrics = np.zeros((len(METRIC_NAMES), num_layers, args.max_new_tokens), dtype=np.float32)
            gen_ids = []
            capture_state["prompt_len"] = prompt_len
            valid_steps = 0

            for step in range(args.max_new_tokens):
                tok_id = next_token.item()
                gen_ids.append(tok_id)
                if tok_id in eos_set:
                    break

                capture_state["enabled"] = True
                capture_state["step_metrics"] = [None] * num_layers
                out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
                capture_state["enabled"] = False

                for l_idx in range(num_layers):
                    metrics[:, l_idx, step] = capture_state["step_metrics"][l_idx]

                next_token = sample_next_token(out.logits[:, -1, :], args.temperature, args.top_p)
                del out
                valid_steps = step + 1

                if valid_steps % 500 == 0:
                    l10 = metrics[:, 10, valid_steps - 1]
                    print(
                        f"[{item['id']}] step={valid_steps}/{args.max_new_tokens} ({time.time()-t0:.1f}s) | "
                        f"L10 c2_grpmean={l10[0]:.1f}%, nosink1={l10[2]:.1f}%, win128={l10[6]:.1f}%, sink0={l10[11]:.1f}%"
                    )

        metrics = metrics[:, :, :valid_steps]
        token_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_ids[:valid_steps]]
        think_end = next((i for i, ts in enumerate(token_strs) if "</think>" in ts), valid_steps)

        npz_path = args.out_dir / f"{item['id']}_sparsity.npz"
        png_path = args.out_dir / f"{item['id']}_sparsity.png"
        summary_path = args.out_dir / f"{item['id']}_summary.json"

        np.savez_compressed(npz_path, metrics=metrics, gen_ids=np.array(gen_ids[:valid_steps], dtype=np.int32))
        plot_result(metrics, think_end, item["title"], png_path)

        summary = {
            "model_id": MODEL_ID,
            "prompt_id": item["id"],
            "prompt_len": int(prompt_len),
            "valid_steps": int(valid_steps),
            "think_end_step": int(think_end),
            "layer10_stats": {
                name: {
                    "mean": round(float(metrics[i, 10, :think_end].mean()), 2),
                    "std": round(float(metrics[i, 10, :think_end].std()), 2),
                }
                for i, name in enumerate(METRIC_NAMES)
            },
            "layer12_stats": {
                name: {
                    "mean": round(float(metrics[i, 12, :think_end].mean()), 2),
                    "std": round(float(metrics[i, 12, :think_end].std()), 2),
                }
                for i, name in enumerate(METRIC_NAMES)
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[DONE] {item['id']} | think_steps={think_end} | saved {png_path} & {summary_path}")

        del past_kv
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
