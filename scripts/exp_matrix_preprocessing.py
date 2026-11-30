#!/usr/bin/env python3
"""Exp 2: 21 Literature Matrix-Level Attention Preprocessings across all 32 layers.

Tests whether standard matrix-level attention preprocessings used in KV compression
literature (R-KV 1D maxpool, SnapKV 1D avgpool & multi-query observation window,
StreamingLLM sink removal, dynamic top-K key removal, PagedAttention block-sum
aggregation, and RaaS fixed absolute thresholds) produce tri-modal sparsity on
DeepSeek-R1-Distill-Llama-8B.

Supports either:
  (a) Fast chunked causal replay over an existing trajectory `.npz` produced by
      `reproduce_sparsity.py` (--trajectory-npz), OR
  (b) Generating a trajectory on the fly if --trajectory-npz is omitted.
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

AIME_PROMPTS = {
    "rhombus": {
        "id": "AIME24_Rhombus",
        "prompt": (
            "Let ABCD be a rhombus whose vertices all lie on the hyperbola "
            "x^2/20 - y^2/24 = 1 and are in that order. If its diagonals intersect "
            "at the origin, find the largest number less than BD^2 for all rhombuses ABCD.\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        ),
    },
    "aya": {
        "id": "AIME24_P1_Aya",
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
    "c2_grpmean_1pct",           # 0: Exact App. C.2 sanity check
    "rkv_maxpool1d_k5",          # 1: R-KV 1D maxpool along keys (k=5)
    "rkv_maxpool1d_k15",         # 2: R-KV 1D maxpool along keys (k=15)
    "rkv_maxpool1d_k31",         # 3: R-KV 1D maxpool along keys (k=31)
    "snapkv_avgpool1d_k5",       # 4: SnapKV 1D avgpool along keys (k=5)
    "snapkv_avgpool1d_k15",      # 5: SnapKV 1D avgpool along keys (k=15)
    "snapkv_avgpool1d_k31",      # 6: SnapKV 1D avgpool along keys (k=31)
    "snapkv_nosink4_avgpool5",   # 7: Drop first 4 sinks + renorm + avgpool(k=5)
    "snapkv_nosink4_maxpool15",  # 8: Drop first 4 sinks + renorm + maxpool(k=15)
    "obswin_q16_mean",           # 9: SnapKV/R-KV observation window (16 queries mean)
    "obswin_q32_mean",           # 10: SnapKV/R-KV observation window (32 queries mean)
    "obswin_q32_avgpool5",       # 11: SnapKV full: 32q mean + avgpool(k=5)
    "obswin_q32_nosink4_avgp5",  # 12: SnapKV full + drop first 4 sinks + renorm
    "dyn_drop_top1",             # 13: Dynamic drop top-1 extreme key + renorm
    "dyn_drop_top4",             # 14: Dynamic drop top-4 extreme keys + renorm
    "dyn_drop_top16",            # 15: Dynamic drop top-16 extreme keys + renorm
    "block16_sum_nosink",        # 16: PagedAttention block_size=16 sum (excluding block 0)
    "block64_sum_nosink",        # 17: 64-token segment sum (excluding block 0)
    "block128_sum_nosink",       # 18: 128-token ThinKV tau=128 segment sum (excluding block 0)
    "raas_abs_1e3",              # 19: RaaS fixed absolute threshold < 1e-3
    "raas_abs_1e4",              # 20: RaaS fixed absolute threshold < 1e-4
]


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    b, h_kv, slen, d = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return hidden_states[:, :, None, :, :].expand(b, h_kv, n_rep, slen, d).reshape(b, h_kv * n_rep, slen, d)


def _sparsity_1pct_masked(P: torch.Tensor, valid_mask: torch.Tensor, L_vec: torch.Tensor) -> torch.Tensor:
    P_m = P.masked_fill(~valid_mask, -1.0)
    rmax = P_m.max(dim=-1, keepdim=True).values.clamp(min=1e-12)
    n_sp = ((P < 0.01 * rmax) & valid_mask).sum(dim=-1).float()
    return (n_sp / L_vec) * 100.0


def _pool1d_avg_valid(P: torch.Tensor, valid_mask: torch.Tensor, k: int) -> torch.Tensor:
    num = F.avg_pool1d((P * valid_mask).unsqueeze(1), kernel_size=k, stride=1, padding=k // 2, count_include_pad=False).squeeze(1)
    den = F.avg_pool1d(valid_mask.float().unsqueeze(1), kernel_size=k, stride=1, padding=k // 2, count_include_pad=False).squeeze(1).clamp(min=1e-6)
    return (num / den) * valid_mask


def _pool1d_max_valid(P: torch.Tensor, valid_mask: torch.Tensor, k: int) -> torch.Tensor:
    return F.max_pool1d((P * valid_mask).unsqueeze(1), kernel_size=k, stride=1, padding=k // 2).squeeze(1) * valid_mask


def _dyn_drop_topk_sparsity(a_bar: torch.Tensor, valid_mask: torch.Tensor, L_vec: torch.Tensor, topk: int) -> torch.Tensor:
    C, K = a_bar.shape
    if K <= topk + 4:
        return _sparsity_1pct_masked(a_bar, valid_mask, L_vec)
    P = a_bar * valid_mask
    top_idx = torch.topk(P, k=topk, dim=-1).indices
    keep_mask = valid_mask.clone()
    keep_mask.scatter_(1, top_idx, False)
    P_kept = P * keep_mask
    P_kept = P_kept / P_kept.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    L_kept = keep_mask.sum(dim=-1).float().clamp(min=1.0)
    return _sparsity_1pct_masked(P_kept, keep_mask, L_kept)


def _block_sum_nosink_sparsity(a_bar: torch.Tensor, valid_mask: torch.Tensor, past_len: int, blk_size: int) -> torch.Tensor:
    C, K = a_bar.shape
    n_blk = (K + blk_size - 1) // blk_size
    if n_blk <= 2:
        return torch.zeros(C, device=a_bar.device, dtype=torch.float32)
    pad = n_blk * blk_size - K
    P = a_bar * valid_mask
    P_pad = F.pad(P, (0, pad), value=0.0) if pad > 0 else P
    blk_sums_ns = P_pad.view(C, n_blk, blk_size).sum(dim=-1)[:, 1:]
    row_L = past_len + torch.arange(C, device=a_bar.device) + 1
    blk_starts = torch.arange(1, n_blk, device=a_bar.device) * blk_size
    blk_valid = blk_starts[None, :] < row_L[:, None]
    n_valid = blk_valid.sum(dim=-1).float().clamp(min=1.0)
    return _sparsity_1pct_masked(blk_sums_ns, blk_valid, n_valid)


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
    parser = argparse.ArgumentParser(description="Evaluate 21 literature matrix-level attention preprocessings.")
    parser.add_argument("--prompt", choices=["rhombus", "aya"], default="rhombus")
    parser.add_argument("--trajectory-npz", type=Path, default=None, help="Optional `.npz` containing `gen_ids` from reproduce_sparsity.py")
    parser.add_argument("--max-new-tokens", type=int, default=7522)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/matrix_preproc"))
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

    capture = {"enabled": False, "past_len": 0, "chunk_start": 0, "metrics_buf": None, "obs_ring": None}

    @torch.no_grad()
    def compute_chunk_metrics(l_idx: int, attn_logits: torch.Tensor):
        C, K = attn_logits.shape[2], attn_logits.shape[3]
        past_len = capture["past_len"]
        dev = attn_logits.device

        lg = attn_logits[0].float().view(num_kv_heads, gqa_group, C, K)
        grp_logits = lg.max(dim=1).values
        a_bar = torch.softmax(grp_logits, dim=-1).mean(dim=0)

        k_idx = torch.arange(K, device=dev)[None, :]
        q_pos = (past_len + torch.arange(C, device=dev))[:, None]
        valid_mask = k_idx <= q_pos
        L_vec = (past_len + torch.arange(C, device=dev) + 1).float()

        res = torch.empty((len(METRIC_NAMES), C), device=dev, dtype=torch.float32)
        res[0] = _sparsity_1pct_masked(a_bar, valid_mask, L_vec)
        res[1] = _sparsity_1pct_masked(_pool1d_max_valid(a_bar, valid_mask, 5), valid_mask, L_vec)
        res[2] = _sparsity_1pct_masked(_pool1d_max_valid(a_bar, valid_mask, 15), valid_mask, L_vec)
        res[3] = _sparsity_1pct_masked(_pool1d_max_valid(a_bar, valid_mask, 31), valid_mask, L_vec)
        res[4] = _sparsity_1pct_masked(_pool1d_avg_valid(a_bar, valid_mask, 5), valid_mask, L_vec)
        res[5] = _sparsity_1pct_masked(_pool1d_avg_valid(a_bar, valid_mask, 15), valid_mask, L_vec)
        res[6] = _sparsity_1pct_masked(_pool1d_avg_valid(a_bar, valid_mask, 31), valid_mask, L_vec)

        if K > 8:
            a_ns4 = torch.softmax(grp_logits[:, :, 4:], dim=-1).mean(dim=0)
            vm_ns4 = valid_mask[:, 4:]
            L_ns4 = vm_ns4.sum(dim=-1).float().clamp(min=1.0)
            res[7] = _sparsity_1pct_masked(_pool1d_avg_valid(a_ns4, vm_ns4, 5), vm_ns4, L_ns4)
            res[8] = _sparsity_1pct_masked(_pool1d_max_valid(a_ns4, vm_ns4, 15), vm_ns4, L_ns4)
        else:
            res[7], res[8] = res[4], res[2]

        prev = capture["obs_ring"][l_idx]
        if prev is None:
            ext, n_prev = a_bar, 0
        else:
            pad_cols = K - prev.shape[1]
            prev_pad = F.pad(prev, (0, pad_cols), value=0.0) if pad_cols > 0 else prev
            ext, n_prev = torch.cat([prev_pad, a_bar], dim=0), prev.shape[0]
        capture["obs_ring"][l_idx] = ext[-32:].detach()

        csum_q = torch.cat([torch.zeros((1, K), device=dev, dtype=torch.float32), torch.cumsum(ext, dim=0)], dim=0)
        for m_idx, W, do_pool, drop_s4 in [(9, 16, False, False), (10, 32, False, False), (11, 32, True, False), (12, 32, True, True)]:
            r_end = n_prev + torch.arange(C, device=dev) + 1
            r_start = (r_end - W).clamp(min=0)
            obs_mean = (csum_q[r_end] - csum_q[r_start]) / (r_end - r_start).float()[:, None]
            pref_len = (past_len + torch.arange(C, device=dev) + 1 - (r_end - r_start - 1)).clamp(min=1)
            pref_mask = k_idx < pref_len[:, None]
            if drop_s4 and K > 8:
                om, pm = obs_mean[:, 4:], pref_mask[:, 4:]
                pl = pm.sum(dim=-1).float().clamp(min=1.0)
                om = (om * pm) / (om * pm).sum(dim=-1, keepdim=True).clamp(min=1e-12)
                if do_pool:
                    om = _pool1d_avg_valid(om, pm, 5)
                res[m_idx] = _sparsity_1pct_masked(om, pm, pl)
            else:
                om = obs_mean * pref_mask
                if do_pool:
                    om = _pool1d_avg_valid(om, pref_mask, 5)
                res[m_idx] = _sparsity_1pct_masked(om, pref_mask, pref_len.float())

        res[13] = _dyn_drop_topk_sparsity(a_bar, valid_mask, L_vec, 1)
        res[14] = _dyn_drop_topk_sparsity(a_bar, valid_mask, L_vec, 4)
        res[15] = _dyn_drop_topk_sparsity(a_bar, valid_mask, L_vec, 16)
        res[16] = _block_sum_nosink_sparsity(a_bar, valid_mask, past_len, 16)
        res[17] = _block_sum_nosink_sparsity(a_bar, valid_mask, past_len, 64)
        res[18] = _block_sum_nosink_sparsity(a_bar, valid_mask, past_len, 128)
        res[19] = (((a_bar < 1e-3) & valid_mask).sum(dim=-1).float() / L_vec) * 100.0
        res[20] = (((a_bar < 1e-4) & valid_mask).sum(dim=-1).float() / L_vec) * 100.0

        t_s = capture["chunk_start"]
        capture["metrics_buf"][:, l_idx, t_s : t_s + C] = res.cpu().numpy()

    def hooked_eager(module: nn.Module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = _repeat_kv(key, module.num_key_value_groups)
        value_states = _repeat_kv(value, module.num_key_value_groups)
        attn_logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_logits = attn_logits + attention_mask[:, :, :, : key_states.shape[-2]]
        if capture["enabled"]:
            compute_chunk_metrics(module.layer_idx, attn_logits)
        attn_weights = F.softmax(attn_logits, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        return torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous(), attn_weights

    # --- 0.0-error equivalence gate ---
    orig_eager = getattr(m_llama, "_ORIG_EXP_A_EAGER", m_llama.eager_attention_forward)
    m_llama._ORIG_EXP_A_EAGER = orig_eager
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

    item = AIME_PROMPTS[args.prompt]
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if tokenizer.bos_token_id is not None and prompt_ids[0, 0].item() != tokenizer.bos_token_id:
        bos = torch.tensor([[tokenizer.bos_token_id]], device=model.device, dtype=prompt_ids.dtype)
        prompt_ids = torch.cat([bos, prompt_ids], dim=1)
    prompt_len = int(prompt_ids.shape[1])

    if args.trajectory_npz is not None:
        gen_ids = np.load(args.trajectory_npz)["gen_ids"][: args.max_new_tokens]
        print(f"[REPLAY] Loaded {len(gen_ids)} tokens from {args.trajectory_npz}")
    else:
        print(f"[GENERATE] No --trajectory-npz provided; generating up to {args.max_new_tokens} tokens first...")
        torch.manual_seed(args.seed)
        capture["enabled"] = False
        with torch.no_grad():
            out_ids = model.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0, prompt_len:].cpu().numpy()

    tok_strs = [tokenizer.decode([int(x)], skip_special_tokens=False) for x in gen_ids]
    T = next((i for i, ts in enumerate(tok_strs) if "</think>" in ts), len(gen_ids))
    gen_ids = gen_ids[:T]

    t0 = time.time()
    metrics_buf = np.zeros((len(METRIC_NAMES), num_layers, T), dtype=np.float32)
    past_kv = DynamicCache()
    capture["enabled"] = False
    with torch.no_grad():
        _ = model(input_ids=prompt_ids, past_key_values=past_kv, use_cache=True)

    capture["metrics_buf"] = metrics_buf
    capture["obs_ring"] = [None] * num_layers
    for s in range(0, T, args.chunk_size):
        e = min(s + args.chunk_size, T)
        chunk = torch.tensor(gen_ids[s:e], device=model.device, dtype=torch.long).unsqueeze(0)
        capture["past_len"] = prompt_len + s
        capture["chunk_start"] = s
        capture["enabled"] = True
        with torch.no_grad():
            _ = model(input_ids=chunk, past_key_values=past_kv, use_cache=True)
        capture["enabled"] = False

    t_steps = []
    for i in range(T):
        chk = "".join(tok_strs[max(0, i - 1) : min(T, i + 2)])
        if TRANSITION_PAT.search(tok_strs[i]) or (i > 0 and "hold on" in chk.lower()):
            if not t_steps or i - t_steps[-1] > 15:
                t_steps.append(i)

    sl = slice(WARMUP_STEPS, T)
    st_sl = slice(min(2000, T // 3), T)
    summary = {"model_id": MODEL_ID, "prompt_id": item["id"], "think_steps": int(T), "elapsed_sec": round(time.time() - t0, 1), "metrics_summary": {}}

    for mi, mname in enumerate(METRIC_NAMES):
        tri22, tri15 = [], []
        max_acf50, max_acf50_l = -1.0, -1
        for l in range(num_layers):
            n22, _, _ = count_kde_modes(metrics_buf[mi, l, sl], bw=0.22)
            n15, _, vd15 = count_kde_modes(metrics_buf[mi, l, sl], bw=0.15)
            if n22 >= 3:
                tri22.append(l)
            if n15 >= 3 and vd15 >= 0.10:
                tri15.append(l)
            a50 = detrended_acf(metrics_buf[mi, l, st_sl], 50)
            if a50 > max_acf50:
                max_acf50, max_acf50_l = a50, l

        l10 = metrics_buf[mi, 10, sl]
        _, l10_modes, l10_vd = count_kde_modes(l10, bw=0.22)
        l10_a50 = detrended_acf(metrics_buf[mi, 10, st_sl], 50)
        tr_vals = [float(metrics_buf[mi, 10, max(0, ts - 2) : min(T, ts + 3)].mean()) for ts in t_steps if ts >= WARMUP_STEPS]
        tr_delta = round(float(np.mean(tr_vals) - np.mean(l10)), 2) if tr_vals else 0.0

        summary["metrics_summary"][mname] = {
            "L10_mean": round(float(l10.mean()), 2),
            "L10_std": round(float(l10.std()), 2),
            "L10_modes_bw22": l10_modes,
            "L10_det_acf50": round(l10_a50, 3),
            "L10_trans_delta_pp": tr_delta,
            "tri_layers_bw22": tri22,
            "tri_layers_bw15_vd10": tri15,
            "max32L_det_acf50": round(max_acf50, 3),
            "max32L_det_acf50_layer": max_acf50_l,
        }
        print(f"  {mname:25s} | L10={l10.mean():5.1f}±{l10.std():4.1f}% | tri22={len(tri22)}/32 | acf50={l10_a50:+.2f} | dT={tr_delta:+.2f}pp")

    out_json = args.out_dir / f"matrix_preproc_{item['id']}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json}")
    del past_kv, metrics_buf
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
