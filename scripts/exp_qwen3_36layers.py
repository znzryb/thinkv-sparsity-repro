#!/usr/bin/env python3
"""Exp 5: Qwen3-8B All-36-Layer Attention Sparsity & KDE Mode Check.

Reproduces layer-wise attention sparsity (Sec. 3.1 fn. 2) on `Qwen/Qwen3-8B`
(evaluated in ThinKV Appendix E.13) using zero-OOM step-by-step DynamicCache
decoding with `enable_thinking=True`. Records both per-head mean and GQA group
max-pool sparsity across all 36 layers and checks KDE trimodality.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen3-8B"
GRID_X = np.linspace(0.0, 100.0, 1001)

DEFAULT_PROMPT = (
    "Let ABCD be a rhombus whose vertices all lie on the hyperbola x^2/20 - y^2/24 = 1 and are in that order. "
    "If its diagonals intersect at the origin, find the largest number less than BD^2 for all rhombuses ABCD.\n"
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def sample_next_token(logits: torch.Tensor, temperature: float = 0.6, top_p: float = 0.95):
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumprobs - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    next_idx = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_indices.gather(-1, next_idx)


def count_kde_modes(seq: np.ndarray, bw: float = 0.22):
    v = seq[np.isfinite(seq)]
    if len(v) < 40 or np.std(v) < 0.2:
        return 0, []
    dens = gaussian_kde(v, bw_method=bw)(GRID_X)
    max_d = float(dens.max())
    peaks, _ = find_peaks(dens, prominence=max_d * 0.05, distance=35)
    peaks = [p for p in peaks if dens[p] >= max_d * 0.10]
    return len(peaks), [round(float(GRID_X[p]), 2) for p in peaks]


def main():
    parser = argparse.ArgumentParser(description="Inspect all 36 layers of Qwen3-8B for ThinKV sparsity modes.")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/qwen3_8b"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (>= 20 GB VRAM recommended for BF16 Qwen3-8B).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto", attn_implementation="eager")
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_q = model.config.num_attention_heads
    num_kv = getattr(model.config, "num_key_value_heads", num_q)
    gqa = num_q // num_kv

    torch.manual_seed(args.seed)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": DEFAULT_PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    input_ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)

    per_head = np.zeros((num_layers, args.max_new_tokens), dtype=np.float32)
    gqa_pool = np.zeros((num_layers, args.max_new_tokens), dtype=np.float32)
    gen_ids = []

    eos_ids = model.config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [tokenizer.eos_token_id])

    t0 = time.time()
    with torch.no_grad():
        past_kv = DynamicCache()
        out = model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)
        next_token = sample_next_token(out.logits[:, -1, :])
        del out

        valid_steps = 0
        for step in range(args.max_new_tokens):
            tok_id = next_token.item()
            gen_ids.append(tok_id)
            if tok_id in eos_set:
                break
            out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True, output_attentions=True)
            for l_idx, attn in enumerate(out.attentions):
                a = attn[0, :, -1, :].float()  # [H_q, seq_len]
                per_head[l_idx, step] = (a < 0.01 * a.max(dim=-1, keepdim=True).values).float().mean().item() * 100.0
                ag = a.view(num_kv, gqa, -1).max(dim=1).values
                gqa_pool[l_idx, step] = (ag < 0.01 * ag.max(dim=-1, keepdim=True).values).float().mean().item() * 100.0
            next_token = sample_next_token(out.logits[:, -1, :])
            del out
            valid_steps = step + 1

    per_head = per_head[:, :valid_steps]
    gqa_pool = gqa_pool[:, :valid_steps]
    tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_ids[:valid_steps]]
    think_end = next((i for i, ts in enumerate(tok_strs) if "</think>" in ts), valid_steps)

    layer_stats = {}
    tri_head, tri_gqa = 0, 0
    for l in range(num_layers):
        nh, mh = count_kde_modes(per_head[l, 32:think_end], bw=0.22)
        ng, mg = count_kde_modes(gqa_pool[l, 32:think_end], bw=0.22)
        if nh >= 3:
            tri_head += 1
        if ng >= 3:
            tri_gqa += 1
        layer_stats[f"L{l}"] = {
            "per_head_mean": round(float(per_head[l, 32:think_end].mean()), 2),
            "per_head_std": round(float(per_head[l, 32:think_end].std()), 2),
            "per_head_modes": mh,
            "gqa_mean": round(float(gqa_pool[l, 32:think_end].mean()), 2),
            "gqa_modes": mg,
        }

    summary = {
        "model_id": MODEL_ID,
        "num_layers": num_layers,
        "think_end_step": int(think_end),
        "elapsed_sec": round(time.time() - t0, 1),
        "trimodal_layers_per_head": tri_head,
        "trimodal_layers_gqa": tri_gqa,
        "layers": layer_stats,
    }
    out_json = args.out_dir / "qwen3_8b_36layers_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Qwen3-8B | think_steps={think_end} | trimodal layers: per_head={tri_head}/{num_layers}, gqa={tri_gqa}/{num_layers}")
    del past_kv
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
