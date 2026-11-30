#!/usr/bin/env python3
"""Exp 4: Exhaustive Offline Post-Processing & Multi-Bandwidth KDE Sweep (Pure NumPy, No GPU Required).

Systematically sweeps scalar post-processing transforms (warmup trimming, non-linear
rescaling, detrending, smoothing/windowing) and Gaussian KDE bandwidths across the
recorded layer-wise sparsity series from both Strict App. C.2 (15 metrics) and
Post-Softmax (13 metrics) runs, checking whether any combination yields a clean
tri-modal KDE comparable to ThinKV Fig. 3(a) (3 prominent modes with valley depth
>= 0.15 and plateau persistence acf(lag~50) >= 0.40).
"""

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C2_JSON = ROOT / "results/r1_llama8b_c2_summary.json"
POST_JSON = ROOT / "results/r1_llama8b_postsoftmax_summary.json"
OUT_JSON = ROOT / "results/postproc_kde_sweep_summary.json"

GRID = np.linspace(0.0, 1.0, 201)


def apply_detrend(y: np.ndarray, mode: str) -> np.ndarray:
    t = np.arange(len(y), dtype=np.float64)
    if mode == "none":
        return y.copy()
    if mode == "linear":
        return y - np.polyval(np.polyfit(t, y, 1), t)
    if mode == "poly2":
        return y - np.polyval(np.polyfit(t, y, 2), t)
    if mode == "inv_len":
        x = 1.0 / (t + 50.0)
        return y - np.polyval(np.polyfit(x, y, 1), x)
    raise ValueError(mode)


def apply_smooth(y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return y
    if mode.startswith("ma"):
        w = int(mode[2:])
        if w <= 1 or len(y) < w:
            return y
        pad_l = w // 2
        pad_r = w - 1 - pad_l
        yp = np.pad(y, (pad_l, pad_r), mode="edge")
        csum = np.concatenate([[0.0], np.cumsum(yp)])
        return (csum[w:] - csum[:-w]) / float(w)
    if mode.startswith("med"):
        w = int(mode[3:])
        if w <= 1 or len(y) < w:
            return y
        pad = w // 2
        yp = np.pad(y, (pad, pad), mode="edge")
        shape = (len(y), w)
        strides = (yp.strides[0], yp.strides[0])
        windows = np.lib.stride_tricks.as_strided(yp, shape=shape, strides=strides)
        return np.median(windows, axis=1)
    if mode.startswith("ema"):
        alpha = float(mode[3:])
        out = np.empty_like(y)
        out[0] = y[0]
        for i in range(1, len(y)):
            out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
        return out
    if mode.startswith("blk"):
        w = int(mode[3:])
        n = len(y) // w
        return y[: n * w].reshape(n, w).mean(axis=1) if n >= 30 else y
    raise ValueError(mode)


def apply_transform(y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "identity":
        return y
    if mode == "log1m":
        c = np.clip(y / 100.0, 1e-4, 1.0 - 1e-4)
        return np.log(1.0 - c)
    if mode == "logit":
        c = np.clip(y / 100.0, 1e-4, 1.0 - 1e-4)
        return np.log(c / (1.0 - c))
    raise ValueError(mode)


def gaussian_kde_1d(samples: np.ndarray, bw_factor: float) -> np.ndarray:
    """Fast 1D Gaussian KDE matching scipy.stats.gaussian_kde(samples, bw_method=bw_factor)."""
    std = float(np.std(samples, ddof=1))
    h = bw_factor * std
    if h < 1e-6:
        return np.zeros_like(GRID)
    # Histogram-binned exact-grid convolution (ultra fast for 50k+ sweeps)
    counts, _ = np.histogram(samples, bins=len(GRID), range=(0.0, 1.0))
    counts = counts.astype(np.float64) / max(len(samples), 1)
    dx = GRID[1] - GRID[0]
    rad = int(np.ceil(4.0 * h / dx))
    kx = np.arange(-rad, rad + 1, dtype=np.float64) * dx
    kernel = np.exp(-0.5 * (kx / h) ** 2)
    kernel /= kernel.sum() * dx
    return np.convolve(counts, kernel, mode="same")


def evaluate_kde_trimodality(y: np.ndarray, bw: float):
    v = y[np.isfinite(y)]
    if len(v) < 40:
        return 0, 0.0
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    if hi - lo < 1e-6:
        return 0, 0.0
    vn = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    if np.std(vn) < 1e-4:
        return 0, 0.0
    dens = gaussian_kde_1d(vn, bw)
    max_d = float(dens.max())
    if max_d <= 0.0:
        return 0, 0.0

    # Local maxima with min height >= 10% of max and min spacing >= 10 grid pts (5% range)
    raw_peaks = [i for i in range(1, len(dens) - 1) if dens[i] > dens[i - 1] and dens[i] >= dens[i + 1] and dens[i] >= 0.10 * max_d]
    # Greedy non-maximum suppression by height with min distance 10
    raw_peaks.sort(key=lambda idx: dens[idx], reverse=True)
    kept = []
    for p in raw_peaks:
        if all(abs(p - q) >= 10 for q in kept):
            kept.append(p)
    kept.sort()
    if len(kept) < 2:
        return len(kept), 0.0

    # Filter out spurious ripples with valley depth < 0.05 relative to adjacent peak
    vds = [1.0 - float(dens[a : b + 1].min()) / min(float(dens[a]), float(dens[b])) for a, b in zip(kept[:-1], kept[1:])]
    return len(kept), float(min(vds))


def lag_acf(y: np.ndarray, lag: int) -> float:
    if len(y) <= lag + 10:
        return 0.0
    v = y - y.mean()
    denom = float(np.dot(v, v))
    return float(np.dot(v[:-lag], v[lag:]) / denom) if denom > 1e-12 else 0.0


def main():
    t0 = time.time()
    c2 = json.loads(C2_JSON.read_text(encoding="utf-8"))
    post = json.loads(POST_JSON.read_text(encoding="utf-8"))

    series_pool = []
    for src_name, blob in [("strict_c2", c2), ("post_softmax", post)]:
        for pid, pdata in blob["prompts"].items():
            dc = pdata.get("downsampled_curves", {})
            stride = dc.get("stride", 8)
            for lkey, mdict in dc.items():
                if not lkey.startswith("L") or not isinstance(mdict, dict):
                    continue
                for mname, arr in mdict.items():
                    if "sink0" in mname or "row_max" in mname:
                        continue
                    y = np.asarray(arr, dtype=np.float64)
                    if len(y) >= 120:
                        series_pool.append((src_name, pid, lkey, mname, stride, y))

    trims = [0.0, 0.05, 0.15]
    transforms = ["identity", "log1m", "logit"]
    detrends = ["none", "linear", "poly2", "inv_len"]
    smooths = ["raw", "ma3", "ma8", "ma16", "med5", "ema0.2", "blk4"]
    bws = [0.12, 0.15, 0.18, 0.22, 0.28]

    total_tested = 0
    raw_trimodal_hits = 0
    clean_trimodal_hits = 0
    sample_hits = []

    for src_name, pid, lkey, mname, stride, y_full in series_pool:
        lag_pts = max(1, round(50 / stride))
        intrinsic_acf50 = lag_acf(apply_detrend(y_full[int(len(y_full) * 0.15) :], "poly2"), lag_pts)

        for trim_frac in trims:
            y_trim = y_full[int(len(y_full) * trim_frac) :]
            for tf in transforms:
                y_tf = apply_transform(y_trim, tf)
                for dt in detrends:
                    y_dt = apply_detrend(y_tf, dt)
                    for sm in smooths:
                        y_sm = apply_smooth(y_dt, sm)
                        for bw in bws:
                            total_tested += 1
                            n_modes, min_vd = evaluate_kde_trimodality(y_sm, bw)
                            if n_modes == 3 and min_vd >= 0.15:
                                raw_trimodal_hits += 1
                                if intrinsic_acf50 >= 0.40:
                                    clean_trimodal_hits += 1
                                if len(sample_hits) < 10:
                                    sample_hits.append({
                                        "source": src_name,
                                        "prompt": pid,
                                        "layer": lkey,
                                        "metric": mname,
                                        "trim": trim_frac,
                                        "transform": tf,
                                        "detrend": dt,
                                        "smooth": sm,
                                        "bw": bw,
                                        "min_valley_depth": round(min_vd, 3),
                                        "intrinsic_det_acf50": round(intrinsic_acf50, 3),
                                    })

    # Synthetic Fig. 3(a)-like tri-modal step baseline
    rng = np.random.default_rng(42)
    synth = np.concatenate([
        rng.normal(70, 5, 180), rng.normal(48, 4, 150), rng.normal(90, 4, 160),
        rng.normal(70, 5, 180), rng.normal(48, 4, 150), rng.normal(90, 4, 120),
    ])
    synth_modes, synth_vd = evaluate_kde_trimodality(synth, bw=0.22)
    synth_acf50 = lag_acf(apply_detrend(synth, "poly2"), max(1, round(50 / 8)))

    report = {
        "n_base_series": len(series_pool),
        "total_combinations_tested": total_tested,
        "elapsed_sec": round(time.time() - t0, 2),
        "grid_axes": {
            "trims": trims,
            "transforms": transforms,
            "detrends": detrends,
            "smooths": smooths,
            "kde_bandwidths": bws,
        },
        "raw_3mode_vd15_hits": raw_trimodal_hits,
        "raw_3mode_vd15_rate_pct": round(100.0 * raw_trimodal_hits / max(total_tested, 1), 3),
        "clean_trimodal_plateau_hits": clean_trimodal_hits,
        "synthetic_fig3_reference": {
            "modes_bw22": synth_modes,
            "min_valley_depth_bw22": round(synth_vd, 3),
            "detrended_acf50": round(synth_acf50, 3),
        },
        "sample_raw_hits": sample_hits,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[POSTPROC SWEEP] Base series: {len(series_pool)} | Total combinations: {total_tested:,} ({report['elapsed_sec']}s)")
    print(f"  Raw 3-mode (vd>=0.15) hits: {raw_trimodal_hits} ({report['raw_3mode_vd15_rate_pct']}%)")
    print(f"  Clean plateau tri-modal hits (3 modes + vd>=0.15 + intrinsic acf50>=0.40): {clean_trimodal_hits}")
    print(f"  Synthetic Fig.3 reference: modes={synth_modes}, vd={synth_vd:.3f}, acf50={synth_acf50:.3f}")
    print(f"  Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
