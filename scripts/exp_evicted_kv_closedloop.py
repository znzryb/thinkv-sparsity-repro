#!/usr/bin/env python3
"""Exp 3: Live Evicted-KV Closed-Loop Sparsity Measurement (ThinKV TBE & H2O k=512).

Tests whether attention sparsity only exhibits tri-modal plateaus when measured
inside an actively evicted (bounded-length) KV cache rather than full KV.
Runs two live physical-eviction regimes on DeepSeek-R1-Distill-Llama-8B:
  1. `tbe_anneal`: ThinKV-style progressive segment annealing (R={64,32,16,8,4}, cap k=1024)
  2. `h2o_k512`:   Fixed-budget heavy-hitter eviction (4 sinks + 380 heavy hitters + 128 recent)
"""

import argparse
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.llama.modeling_llama as m_llama
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
WARMUP_STEPS = 32
GRID_X = np.linspace(0.0, 100.0, 1001)
TRANSITION_PAT = re.compile(
    r"\b(wait|hmm|alternatively|hold on|actually|but wait|let me check|re-?check)\b",
    re.I,
)

PROMPT_TEXT = (
    "Let ABCD be a rhombus whose vertices all lie on the hyperbola x^2/20 - y^2/24 = 1 and are in that order. "
    "If its diagonals intersect at the origin, find the largest number less than BD^2 for all rhombuses ABCD.\n"
    "Please reason step by step, and put your final answer within \\boxed{}."
)

METRIC_NAMES = [
    "c2_grpmean_1pct",
    "c2_pergrp_1pct",
    "c2_nosink1_grpmean",
    "rkv_maxpool1d_k5",
    "snapkv_avgpool1d_k5",
    "dyn_drop_top1",
    "dyn_drop_top4",
    "block16_sum_nosink",
    "c2_sink0_weight",
    "active_kv_len",
]


def cache_get_kv(cache: DynamicCache, l_idx: int):
    if hasattr(cache, "layers") and len(cache.layers) > l_idx:
        return cache.layers[l_idx].keys, cache.layers[l_idx].values
    return cache.key_cache[l_idx], cache.value_cache[l_idx]


def cache_set_kv(cache: DynamicCache, l_idx: int, k: torch.Tensor, v: torch.Tensor):
    if hasattr(cache, "layers") and len(cache.layers) > l_idx:
        cache.layers[l_idx].keys = k
        cache.layers[l_idx].values = v
    else:
        cache.key_cache[l_idx] = k
        cache.value_cache[l_idx] = v


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    b, h_kv, slen, d = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return hidden_states[:, :, None, :, :].expand(b, h_kv, n_rep, slen, d).reshape(b, h_kv * n_rep, slen, d)


def _sp1(vec: torch.Tensor) -> float:
    return float((vec < (0.01 * vec.max().clamp(min=1e-12))).float().mean().item() * 100.0)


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
        return 0, [], 0.0
    dens = gaussian_kde(v, bw_method=bw)(GRID_X)
    max_d = float(dens.max())
    peaks, _ = find_peaks(dens, prominence=max_d * 0.05, distance=35)
    peaks = [p for p in peaks if dens[p] >= max_d * 0.10]
    vds = [1.0 - float(dens[a:b + 1].min()) / min(float(dens[a]), float(dens[b])) for a, b in zip(peaks[:-1], peaks[1:])] if len(peaks) >= 2 else []
    return len(peaks), [round(float(GRID_X[p]), 2) for p in peaks], round(float(min(vds) if vds else 0.0), 3)


def detrended_acf(seq: np.ndarray, lag: int) -> float:
    v = np.asarray(seq, dtype=np.float64)
    if len(v) <= lag + 20 or np.std(v) < 1e-6:
        return 0.0
    t = np.arange(len(v))
    vd = v - np.polyval(np.polyfit(t, v, 2), t)
    vd -= vd.mean()
    denom = float(np.dot(vd, vd))
    return float(np.dot(vd[:-lag], vd[lag:]) / denom) if denom > 1e-12 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Live evicted-KV closed-loop sparsity check.")
    parser.add_argument("--regimes", nargs="+", choices=["tbe_anneal", "h2o_k512"], default=["tbe_anneal", "h2o_k512"])
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/evicted_kv"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (>= 20 GB VRAM recommended for BF16 8B).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[GPU] {gpu_name} ({vram_gb:.1f} GB) | dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto", attn_implementation="eager")
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_q_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_q_heads)
    gqa_group = num_q_heads // num_kv_heads

    capture = {"enabled": False, "step_vals": None, "step_abar": None}

    @torch.no_grad()
    def compute_step_metrics(attn_logits: torch.Tensor):
        lg = attn_logits[0, :, -1, :].float()
        L = lg.shape[-1]
        grp_logits = lg.view(num_kv_heads, gqa_group, L).max(dim=1).values
        a_grp = torch.softmax(grp_logits, dim=-1)
        a_bar = a_grp.mean(dim=0)

        c2_grp = _sp1(a_bar)
        c2_per = float((a_grp < (0.01 * a_grp.max(dim=-1, keepdim=True).values)).float().mean().item() * 100.0)
        c2_ns1 = _sp1(torch.softmax(grp_logits[:, 1:], dim=-1).mean(dim=0)) if L > 1 else c2_grp

        mp5 = F.max_pool1d(a_bar.view(1, 1, L), kernel_size=5, stride=1, padding=2).view(L)
        ap5 = F.avg_pool1d(a_bar.view(1, 1, L), kernel_size=5, stride=1, padding=2, count_include_pad=False).view(L)
        rkv_mp5, snap_ap5 = _sp1(mp5), _sp1(ap5)

        if L > 8:
            t1 = torch.topk(a_bar, 1).indices
            m1 = torch.ones(L, dtype=torch.bool, device=a_bar.device); m1[t1] = False
            dt1 = _sp1(a_bar[m1])
            t4 = torch.topk(a_bar, 4).indices
            m4 = torch.ones(L, dtype=torch.bool, device=a_bar.device); m4[t4] = False
            dt4 = _sp1(a_bar[m4])
        else:
            dt1 = dt4 = c2_grp

        n_blk = (L + 15) // 16
        if n_blk > 2:
            pad = n_blk * 16 - L
            ap = F.pad(a_bar, (0, pad), value=0.0) if pad > 0 else a_bar
            blk16 = _sp1(ap.view(n_blk, 16).sum(dim=-1)[1:])
        else:
            blk16 = 0.0

        sink0 = float(a_bar[0].item() * 100.0)
        return (c2_grp, c2_per, c2_ns1, rkv_mp5, snap_ap5, dt1, dt4, blk16, sink0, float(L)), a_bar

    def hooked_eager(module: nn.Module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = _repeat_kv(key, module.num_key_value_groups)
        value_states = _repeat_kv(value, module.num_key_value_groups)
        attn_logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_logits = attn_logits + attention_mask[:, :, :, : key_states.shape[-2]]
        if capture["enabled"] and query.shape[2] == 1:
            vals, a_bar = compute_step_metrics(attn_logits)
            capture["step_vals"][module.layer_idx] = vals
            if module.layer_idx == 10:
                capture["step_abar"] = a_bar.detach()
        attn_weights = F.softmax(attn_logits, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        return torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous(), attn_weights

    orig_eager = getattr(m_llama, "_ORIG_EXP_B_EAGER", m_llama.eager_attention_forward)
    m_llama._ORIG_EXP_B_EAGER = orig_eager
    model.config._attn_implementation = "eager"
    if "eager" in ALL_ATTENTION_FUNCTIONS:
        del ALL_ATTENTION_FUNCTIONS["eager"]

    with torch.no_grad():
        t_ids = tokenizer("Let ABCD be a rhombus on x^2/20 - y^2/24 = 1.", return_tensors="pt").input_ids.to(model.device)
        m_llama.eager_attention_forward = orig_eager
        ref = model(input_ids=t_ids, use_cache=False).logits
        m_llama.eager_attention_forward = hooked_eager
        capture["enabled"] = False
        new = model(input_ids=t_ids, use_cache=False).logits
        diff = (ref - new).abs().max().item()
        assert diff < 1e-5, f"Hook equivalence failed: {diff}"
        print(f"[GATE] Hook equivalence max_diff = {diff:.2e}")

    def evict_cache_indices(cache: DynamicCache, keep_idx: torch.Tensor):
        for l_idx in range(num_layers):
            k, v = cache_get_kv(cache, l_idx)
            cache_set_kv(cache, l_idx, k[:, :, keep_idx, :].contiguous(), v[:, :, keep_idx, :].contiguous())

    summary = {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "model_id": MODEL_ID, "metric_names": METRIC_NAMES, "regimes": {}}
    eos_ids = model.config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [tokenizer.eos_token_id])

    for regime_name in args.regimes:
        print(f"\n=== Running Live Evicted Regime: {regime_name} (max_steps={args.max_steps}) ===")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        rendered = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT_TEXT}], tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        if tokenizer.bos_token_id is not None and input_ids[0, 0].item() != tokenizer.bos_token_id:
            bos = torch.tensor([[tokenizer.bos_token_id]], device=model.device, dtype=input_ids.dtype)
            input_ids = torch.cat([bos, input_ids], dim=1)
        prompt_len = int(input_ids.shape[1])

        with torch.no_grad():
            past_kv = DynamicCache()
            capture["enabled"] = False
            out = model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)
            next_token = sample_next_token(out.logits[:, -1, :])
            del out

            cur_len = prompt_len
            cum_scores = torch.zeros(cur_len, device=model.device, dtype=torch.float32)
            tbe_segments = []
            active_seg_len = 0
            retention_sched = [64, 32, 16, 8, 4]
            evict_count = 0

            metrics = np.zeros((len(METRIC_NAMES), num_layers, args.max_steps), dtype=np.float32)
            gen_ids, tok_strs, t_steps = [], [], []
            t_start = time.time()
            valid_steps = 0

            for step in range(args.max_steps):
                tok_id = next_token.item()
                if tok_id in eos_set:
                    break
                gen_ids.append(tok_id)
                ts = tokenizer.decode([tok_id], skip_special_tokens=False)
                tok_strs.append(ts)

                capture["enabled"] = True
                capture["step_vals"] = [None] * num_layers
                capture["step_abar"] = None
                pos_ids = torch.tensor([[prompt_len + step]], device=model.device, dtype=torch.long)
                out = model(input_ids=next_token, position_ids=pos_ids, past_key_values=past_kv, use_cache=True)
                capture["enabled"] = False

                for l_idx in range(num_layers):
                    metrics[:, l_idx, step] = capture["step_vals"][l_idx]

                a_bar_l10 = capture["step_abar"]
                if len(cum_scores) + 1 == len(a_bar_l10):
                    cum_scores = torch.cat([cum_scores, torch.zeros(1, device=model.device, dtype=torch.float32)])
                elif len(cum_scores) != len(a_bar_l10):
                    cum_scores = torch.zeros(len(a_bar_l10), device=model.device, dtype=torch.float32)
                cum_scores = cum_scores + a_bar_l10
                cur_len = len(cum_scores)
                active_seg_len += 1

                chk = "".join(tok_strs[max(0, step - 1) : step + 1])
                is_trans = bool(TRANSITION_PAT.search(ts) or (step > 0 and "hold on" in chk.lower()))
                trans_fired = False
                if is_trans and (not t_steps or step - t_steps[-1] > 15):
                    t_steps.append(step)
                    trans_fired = True

                if regime_name == "tbe_anneal":
                    if active_seg_len >= 128:
                        tbe_segments.append({"size": active_seg_len, "anneal_idx": -1})
                        active_seg_len = 0
                    if trans_fired and len(tbe_segments) > 0:
                        keep_parts = [torch.arange(prompt_len, device=model.device, dtype=torch.long)]
                        offset, new_segs = prompt_len, []
                        for seg in tbe_segments:
                            sz = seg["size"]
                            next_ai = min(seg["anneal_idx"] + 1, len(retention_sched) - 1)
                            target = min(sz, retention_sched[next_ai])
                            top_local = torch.topk(cum_scores[offset : offset + sz], k=target).indices.sort().values
                            keep_parts.append(offset + top_local)
                            new_segs.append({"size": int(target), "anneal_idx": next_ai})
                            offset += sz
                        if offset < cur_len:
                            keep_parts.append(torch.arange(offset, cur_len, device=model.device, dtype=torch.long))
                        keep_idx = torch.cat(keep_parts)
                        if len(keep_idx) < cur_len:
                            evict_cache_indices(past_kv, keep_idx)
                            cum_scores = cum_scores[keep_idx]
                            tbe_segments, cur_len = new_segs, len(keep_idx)
                            evict_count += 1
                    if cur_len > 1024 and len(tbe_segments) > 0:
                        keep_parts = [torch.arange(prompt_len, device=model.device, dtype=torch.long)]
                        offset, shrunk, new_segs = prompt_len, False, []
                        for seg in tbe_segments:
                            sz, ai = seg["size"], seg["anneal_idx"]
                            if not shrunk and sz > 4:
                                ai = min(ai + 1, len(retention_sched) - 1)
                                target = min(sz, retention_sched[ai])
                                top_local = torch.topk(cum_scores[offset : offset + sz], k=target).indices.sort().values
                                keep_parts.append(offset + top_local)
                                new_segs.append({"size": int(target), "anneal_idx": ai})
                                shrunk = True
                            else:
                                keep_parts.append(torch.arange(offset, offset + sz, device=model.device, dtype=torch.long))
                                new_segs.append(seg)
                            offset += sz
                        if offset < cur_len:
                            keep_parts.append(torch.arange(offset, cur_len, device=model.device, dtype=torch.long))
                        keep_idx = torch.cat(keep_parts)
                        if len(keep_idx) < cur_len:
                            evict_cache_indices(past_kv, keep_idx)
                            cum_scores = cum_scores[keep_idx]
                            tbe_segments, cur_len = new_segs, len(keep_idx)
                            evict_count += 1

                elif regime_name == "h2o_k512":
                    BUDGET, RECENT, SINKS = 512, 128, 4
                    if cur_len > BUDGET + 32:
                        mid_end = cur_len - RECENT
                        n_hh = BUDGET - SINKS - RECENT
                        top_mid = SINKS + torch.topk(cum_scores[SINKS:mid_end], k=n_hh).indices.sort().values
                        keep_idx = torch.cat([
                            torch.arange(SINKS, device=model.device, dtype=torch.long),
                            top_mid,
                            torch.arange(mid_end, cur_len, device=model.device, dtype=torch.long),
                        ])
                        evict_cache_indices(past_kv, keep_idx)
                        cum_scores = cum_scores[keep_idx]
                        cur_len = len(keep_idx)
                        evict_count += 1

                next_token = sample_next_token(out.logits[:, -1, :])
                del out
                valid_steps = step + 1

                if valid_steps % 500 == 0:
                    l10 = metrics[:, 10, valid_steps - 1]
                    print(f"  [{regime_name}] step={valid_steps}/{args.max_steps} | kv_len={int(l10[9])} evicts={evict_count} | L10 c2={l10[0]:.1f}% ns1={l10[2]:.1f}%")

        metrics = metrics[:, :, :valid_steps]
        think_end = next((i for i, ts in enumerate(tok_strs) if "</think>" in ts), valid_steps)
        sl = slice(WARMUP_STEPS, think_end)
        st_sl = slice(min(1000, think_end // 3), think_end)

        m_sum = {}
        for mi, mname in enumerate(METRIC_NAMES):
            tri22 = [l for l in range(num_layers) if count_kde_modes(metrics[mi, l, sl], bw=0.22)[0] >= 3]
            l10_seq = metrics[mi, 10, sl]
            _, l10_modes, _ = count_kde_modes(l10_seq, bw=0.22)
            l10_a50 = detrended_acf(metrics[mi, 10, st_sl], 50)
            m_sum[mname] = {
                "L10_mean": round(float(l10_seq.mean()), 2),
                "L10_std": round(float(l10_seq.std()), 2),
                "L10_modes_bw22": l10_modes,
                "L10_det_acf50": round(l10_a50, 3),
                "tri_layers_bw22": tri22,
            }
        summary["regimes"][regime_name] = {
            "valid_steps": valid_steps,
            "think_end": think_end,
            "evict_count": evict_count,
            "kv_len_min_med_max": [int(metrics[9, 10, sl].min()), int(np.median(metrics[9, 10, sl])), int(metrics[9, 10, sl].max())],
            "metrics_summary": m_sum,
        }
        del past_kv
        gc.collect()
        torch.cuda.empty_cache()

    out_json = args.out_dir / "exp_evicted_kv_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json}")


if __name__ == "__main__":
    main()
