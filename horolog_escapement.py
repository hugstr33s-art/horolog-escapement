#!/usr/bin/env python3
"""
Horolog Escapement (v5.1.0) — Standalone Signal-Connection Diagnostic Engine
============================================================================
Freeware / Open-Source (MIT License) | Authors: Christopher Daniel Kelley & Soren
Zero training. Zero GPU. Zero external dependencies beyond NumPy + Python stdlib.

Named after the escapement in a mechanical horolog—the piece that turns raw motion
into a diagnosable heartbeat—Horolog Escapement monitors multivariate signal links
for both human operators and AI agents (emergency telemetry, medical/ICU feeds,
SRE/cloud fleets, marine/environmental buoys, industrial SCADA, and AI-human links).

Detectors (100% causal, first-principles physics):
  1. Hard Life-Safety Bounds (optional, enforced BEFORE flatline/polarity checks so
     a pinned-flat 0 bpm or 250 ppm CO reading NEVER masks as a benign dead wire).
  2. Dead-Link Flatline Gate   : Variance collapse (std <= 0.08x baseline)
  3. Noise-Tolerant Symmetry Locks (exact OR centered-corr >= 0.985 with scale lock,
     immune to DC offsets and real-world 2-5% ADC/quantization jitter):
     - FROZEN_REPEAT_LOCK      : Frozen/stuck buffer replaying previous window
     - POLARITY_INVERSION_LOCK : Sign, sensor-lead, or byte-order inversion
     - TIME_REVERSE_LOCK       : Reversed / LIFO packet replay
  4. Directed Multi-Lag Structural Engine (5-lag directed cross/auto-covariance):
     - CHANNEL_LAG_MIGRATION   : Zero-lag coherence collapse + shifted-lag recovery
     - KINETIC_RHYTHMIC_BURST  : Amplitude-preserving high-frequency rhythmic/harmonic burst
                                 (trimmed median line-length surge + structural break)
     - CREEPING_SLOW_DRIFT     : Monotonic slow level drift (mean shift + high linear R^2)
     - STRUCTURAL_REGIME_SHIFT : Directional dynamical break across coupled channels
  5. Spike-Guarded Surge Gate  : Winsorized/trimmed RMS surge (immune to 1-2 tick glitches
                                 and quiet traffic drops)
  6. Early-Warning Telemetry   : Critical Slowing (lag-1 autocorrelation delta),
                                 Kinetic Line-Length ratio, and Cohort Resonance.

RESEARCH & DIAGNOSTIC UTILITY — NOT AN FDA-CLEARED OR CERTIFIED LIFE-SAFETY DEVICE.
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "5.1.0"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "escapement_config.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "name": "Horolog Escapement",
    "version": VERSION,
    "thresholds": {
        "exact_symmetry_tol": 1e-5,
        "noisy_symmetry_corr": 0.985,
        "noisy_symmetry_std_lo": 0.85,
        "noisy_symmetry_std_hi": 1.18,
        "flatline_std_ratio": 0.08,
        "flatline_abs_std": 1e-5,
        "amplitude_surge_rms": 1.65,
        "amplitude_surge_ratio": 1.50,
        "surge_trim_k": 2,
        "structural_shift_z": 1.50,
        "structural_z_cap": 3.0,
        "lag_mig_max_lag": 32,
        "lag_mig_min_prev_r0": 0.55,
        "lag_mig_min_best_r": 0.55,
        "lag_mig_min_lag_shift": 4,
        "lag_mig_min_drop": 0.35,
        "lag_mig_min_gain": 0.35,
        "lag_mig_min_score": 0.35,
        "kinetic_burst_med_ll_ratio": 1.65,
        "kinetic_burst_mean_ll_ratio": 1.50,
        "kinetic_burst_min_rms": 0.50,
        "kinetic_burst_struct_z": 2.50,
        "slow_drift_mean_shift": 1.10,
        "slow_drift_trend_r2": 0.50,
        "cohort_min_units": 3,
        "cohort_sub_z": 1.60,
    },
    "weights": {
        "hard_limit_bonus": 12.0,
        "flatline_bonus": 6.5,
        "exact_symmetry_bonus": 6.0,
        "channel_lag_migration_bonus": 5.5,
        "kinetic_burst_bonus": 5.0,
        "slow_drift_bonus": 4.5,
        "amplitude_surge_bonus": 4.0,
        "structural_shift": 1.0,
    },
    "directed_lags": [1, 2, 4, 8, 16],
}


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = path or DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(DEFAULT_CONFIG))


def robust_z(arr: np.ndarray) -> np.ndarray:
    """Median/MAD Z-score with a 0.35*std floor to prevent MAD collapse on quiet fleets."""
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    std = float(np.std(arr))
    scale = max(1.4826 * mad, 0.35 * std)
    if scale < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - med) / scale


def trimmed_rms(x: np.ndarray, trim_k: int = 2) -> float:
    """Spike-guarded RMS dropping the top `trim_k` isolated samples (immune to 1-2 tick glitches, preserves >=4-sample surges)."""
    n = len(x)
    if n == 0:
        return 0.0
    k = min(int(trim_k), max(0, n // 16))
    if k <= 0:
        return float(np.sqrt(np.mean(x * x)))
    mags = np.sort(np.abs(x))
    kept = mags[: n - k]
    return float(np.sqrt(np.mean(kept * kept)))


def centered_corr_all_ch(a: np.ndarray, b: np.ndarray) -> float:
    """Minimum zero-mean Pearson correlation across all channels of `(T, C)`."""
    corrs = []
    for c in range(a.shape[1]):
        xa = a[:, c] - np.mean(a[:, c])
        xb = b[:, c] - np.mean(b[:, c])
        sa, sb = float(np.std(xa)), float(np.std(xb))
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        corrs.append(float(np.mean(xa * xb) / (sa * sb + 1e-12)))
    # Return the weakest magnitude correlation (signed) so ALL channels must agree
    idx = int(np.argmin(np.abs(corrs)))
    return corrs[idx]


def linear_trend_r2(x: np.ndarray) -> Tuple[float, float]:
    """Compute linear trend R^2 and total linear span across window `x`."""
    n = len(x)
    if n < 4 or float(np.std(x)) < 1e-9:
        return 0.0, 0.0
    t = np.linspace(-1.0, 1.0, n)
    tc = t - np.mean(t)
    xc = x - np.mean(x)
    denom = float(np.sum(tc * tc))
    slope = float(np.sum(tc * xc) / (denom + 1e-12))
    pred = slope * tc
    ss_tot = float(np.sum(xc * xc)) + 1e-12
    ss_res = float(np.sum((xc - pred) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    return r2, abs(2.0 * slope)


def directed_lag_signature(window: np.ndarray, lags: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized directed multi-lag cross-covariance `(L, C, C)` and auto-even `(L, C)` for `(T, C)`."""
    T, C = window.shape
    mean = np.mean(window, axis=0, keepdims=True)
    centered = window - mean
    std = np.std(centered, axis=0, keepdims=True)
    safe_std = np.where(std < 1e-9, 1.0, std)
    Z = np.where(std < 1e-9, 0.0, centered / safe_std)

    active = [int(lg) for lg in lags if 0 < int(lg) < T - 2]
    if not active:
        active = [1]
    L = len(active)
    cross = np.zeros((L, C, C), dtype=np.float64)
    auto = np.zeros((L, C), dtype=np.float64)
    for li, lg in enumerate(active):
        a = Z[:-lg, :]
        b = Z[lg:, :]
        mat = (a.T @ b) / float(T - lg)
        cross[li] = mat
        auto[li] = np.diag(mat)
    return cross, auto


def xcorr_profile(ch0: np.ndarray, ch1: np.ndarray, max_lag: int = 32) -> Tuple[float, int, float]:
    """Compute zero-lag correlation and peak directed cross-channel lag correlation."""
    x = ch0 - np.mean(ch0)
    y = ch1 - np.mean(ch1)
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0, 0, 0.0
    max_lag = min(int(max_lag), max(1, len(x) // 4))
    lags = np.arange(-max_lag, max_lag + 1)
    vals = np.zeros(len(lags), dtype=np.float64)
    for k, lag in enumerate(lags):
        if lag == 0:
            a, b = x, y
        elif lag > 0:
            a, b = x[lag:], y[:-lag]
        else:
            a, b = x[:lag], y[-lag:]
        denom = float(np.std(a) * np.std(b)) + 1e-12
        vals[k] = float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / denom)
    r0 = float(vals[max_lag])
    best_idx = int(np.argmax(np.abs(vals)))
    return r0, int(lags[best_idx]), float(vals[best_idx])


def lag1_autocorr(x: np.ndarray) -> float:
    """Lag-1 autocorrelation for critical-slowing early warning."""
    if len(x) < 3 or np.std(x) < 1e-9:
        return 0.0
    a, b = x[:-1], x[1:]
    denom = float(np.std(a) * np.std(b)) + 1e-12
    return float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / denom)


def kinetic_line_length(x: np.ndarray) -> Tuple[float, float]:
    """Return (mean_ll, median_ll) — median_ll is immune to 1-2 tick glitch spikes."""
    if len(x) < 2:
        return 0.0, 0.0
    d = np.abs(np.diff(x))
    return float(np.mean(d)), float(np.median(d))


def prescribe(flags: List[str]) -> Tuple[str, str]:
    """Translate raw Escapement flags into a plain-English diagnosis and next action."""
    if not flags:
        return ("HEALTHY", "No action required.")
    joined = " ".join(flags)
    if "HARD_LIMIT_BREACH" in joined:
        return ("CRITICAL_HARD_LIMIT_BREACH", "Immediate emergency intervention: channel breached hard life-safety bound.")
    if "LINK_FLATLINE" in joined:
        return ("DEAD_OR_DROPPED_LINK", "Immediate reconnect/failover: signal collapsed to flatline.")
    if "FROZEN_REPEAT_LOCK" in joined:
        return ("FROZEN_STUCK_FEED", "Verify live heartbeat: telemetry is replaying the previous window.")
    if "POLARITY_INVERSION_LOCK" in joined:
        return ("POLARITY_INVERSION", "Check sensor leads, SDK sign convention, or byte-order flip.")
    if "TIME_REVERSE_LOCK" in joined:
        return ("REVERSED_REPLAY_ORDER", "Check LIFO/FIFO queue ordering or reversed batch timestamps.")
    if "CHANNEL_LAG_MIGRATION" in joined:
        return ("CHANNEL_LAG_SKEW", "Directed cross-channel lag shifted: check stale cache, clock drift, or async queue lag.")
    if "KINETIC_RHYTHMIC_BURST" in joined:
        return ("SILENT_RHYTHMIC_BURST", "Amplitude-preserving rhythmic/harmonic oscillation detected: inspect source.")
    if "CREEPING_SLOW_DRIFT" in joined:
        return ("CREEPING_SLOW_DRIFT", "Sustained monotonic baseline drift detected before threshold breach: intervene early.")
    if "AMP_SURGE" in joined and "STRUCTURAL_REGIME_SHIFT" in joined:
        return ("ACTIVE_STRUCTURAL_OUTAGE", "Confirmed surge + structural break: escalate and isolate primary.")
    if "AMP_SURGE" in joined:
        return ("LOUD_AMPLITUDE_SURGE", "Sustained threshold breach without structural break: inspect load/saturation.")
    if "STRUCTURAL_REGIME_SHIFT" in joined:
        return ("STRUCTURAL_REGIME_SHIFT", "Directed multi-lag structure broke without raw amplitude spike: inspect stream.")
    return ("ANOMALY_DETECTED", "Inspect primary telemetry stream.")


def diagnose_windows(
    prev_windows: np.ndarray,
    cur_windows: np.ndarray,
    labels: Optional[Sequence[str]] = None,
    hard_bounds: Optional[Dict[int, Tuple[Optional[float], Optional[float]]]] = None,
    config: Optional[Dict[str, Any]] = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    """
    Compare previous baseline windows `(N, T, C)` against current windows `(N, T, C)`
    and return ranked per-primary diagnoses, flags, cohort resonance, and early-warning telemetry.
    """
    cfg = config or load_config()
    th = cfg["thresholds"]
    wt = cfg["weights"]
    lags = cfg.get("directed_lags", [1, 2, 4, 8, 16])

    prev = np.asarray(prev_windows, dtype=np.float64)
    cur = np.asarray(cur_windows, dtype=np.float64)
    if prev.ndim == 2:
        prev = prev[:, :, None]
        cur = cur[:, :, None]
    if prev.shape != cur.shape or prev.ndim != 3:
        raise ValueError(f"Expected matching (N, T, C) arrays, got {prev.shape} vs {cur.shape}")

    N, T, C = cur.shape
    names = list(labels) if (labels and len(labels) == N) else [f"P{i+1:02d}" for i in range(N)]

    tol = float(th["exact_symmetry_tol"])
    sym_corr_th = float(th.get("noisy_symmetry_corr", 0.985))
    sym_lo = float(th.get("noisy_symmetry_std_lo", 0.85))
    sym_hi = float(th.get("noisy_symmetry_std_hi", 1.18))
    trim_k = int(th.get("surge_trim_k", 2))

    struct_raw = np.zeros(N, dtype=np.float64)
    amp_rms = np.zeros(N, dtype=np.float64)
    amp_ratio = np.ones(N, dtype=np.float64)
    std_ratio = np.ones(N, dtype=np.float64)
    lag_mig_score = np.zeros(N, dtype=np.float64)
    lag_mig_best = np.zeros(N, dtype=np.int32)
    slowing_delta = np.zeros(N, dtype=np.float64)
    ll_ratio = np.ones(N, dtype=np.float64)
    med_ll_ratio = np.ones(N, dtype=np.float64)
    trend_r2_arr = np.zeros(N, dtype=np.float64)
    mean_shift_arr = np.zeros(N, dtype=np.float64)

    hard_breach = np.zeros(N, dtype=bool)
    link_flat = np.zeros(N, dtype=bool)
    frozen_lock = np.zeros(N, dtype=bool)
    polarity_lock = np.zeros(N, dtype=bool)
    reverse_lock = np.zeros(N, dtype=bool)
    amp_surge = np.zeros(N, dtype=bool)
    lag_mig_flag = np.zeros(N, dtype=bool)
    slow_drift_flag = np.zeros(N, dtype=bool)

    hb_min_cnt = max(1, (T + 3) // 4)

    for i in range(N):
        pw = np.where(np.isfinite(prev[i]), prev[i], 0.0)
        cw = np.where(np.isfinite(cur[i]), cur[i], 0.0)
        p0, c0 = pw[:, 0], cw[:, 0]

        # 1. Hard Life-Safety Bounds FIRST (pinned-flat 0 bpm never hides as dead wire!)
        if hard_bounds:
            for ch_idx, (lo, hi) in hard_bounds.items():
                if 0 <= ch_idx < C:
                    col = cw[:, ch_idx]
                    m = np.zeros(T, dtype=bool)
                    if lo is not None:
                        m |= (col <= lo)
                    if hi is not None:
                        m |= (col >= hi)
                    consec4 = bool(T >= 4 and np.any(m[:-3] & m[1:-2] & m[2:-1] & m[3:]))
                    if int(np.sum(m)) >= hb_min_cnt or consec4:
                        hard_breach[i] = True

        # 2. Spike-Guarded Amplitude & Flatline Gate (Order-Statistic Support)
        rms_c = float(np.sqrt(np.mean(c0 * c0)))
        rms_p = float(np.sqrt(np.mean(p0 * p0)))
        rms_c_trim = trimmed_rms(c0, trim_k)
        std_c = float(np.std(c0))
        std_p = float(np.std(p0))
        amp_rms[i] = rms_c
        amp_ratio[i] = rms_c / (rms_p + 1e-8)
        std_ratio[i] = std_c / (std_p + 1e-8)

        if (not hard_breach[i]) and (std_ratio[i] <= th["flatline_std_ratio"] or std_c <= th["flatline_abs_std"]):
            link_flat[i] = True
        # Order-statistic support gate: reject 1-2 tick isolated glitches; require sustained energy OR >=4 samples >= 2.5*scale
        scale_p_ref = max(rms_p, std_p, 1e-6)
        n_elev = int(np.sum(np.abs(c0) >= 2.5 * scale_p_ref))
        surge_supported = (rms_c_trim >= 1.40) or (n_elev >= 4)
        if rms_c >= th["amplitude_surge_rms"] and amp_ratio[i] >= th["amplitude_surge_ratio"] and surge_supported:
            amp_surge[i] = True

        # 3. Noise-Tolerant Window Symmetry Locks (exact OR high-correlation + scale preservation)
        scale_ref = max(float(np.sqrt(np.mean(p0 * p0))), std_p, 1e-6)
        if not link_flat[i]:
            d_rep = float(np.sqrt(np.mean((cw - pw) ** 2))) / scale_ref
            d_pol = float(np.sqrt(np.mean((cw + pw) ** 2))) / scale_ref
            d_rev = float(np.sqrt(np.mean((cw - pw[::-1, :]) ** 2))) / scale_ref

            scale_ok = (sym_lo <= std_ratio[i] <= sym_hi)
            r_same = centered_corr_all_ch(cw, pw) if scale_ok else 0.0
            r_rev = centered_corr_all_ch(cw, pw[::-1, :]) if scale_ok else 0.0

            if d_rep <= tol or r_same >= sym_corr_th:
                frozen_lock[i] = True
            elif d_pol <= tol or r_same <= -sym_corr_th:
                polarity_lock[i] = True
            elif d_rev <= tol or r_rev >= sym_corr_th:
                reverse_lock[i] = True

        # 4. Directed Multi-Lag Structural Departure
        cr_p, au_p = directed_lag_signature(pw, lags)
        cr_c, au_c = directed_lag_signature(cw, lags)
        rms_cross = float(np.sqrt(np.mean((cr_c - cr_p) ** 2)))
        rms_auto = float(np.sqrt(np.mean((au_c - au_p) ** 2)))
        struct_raw[i] = 0.65 * rms_cross + 0.35 * rms_auto

        # 5. Directed Cross-Channel Lag Migration (when C >= 2)
        if C >= 2 and not link_flat[i]:
            r0_p, _, _ = xcorr_profile(pw[:, 0], pw[:, 1], th["lag_mig_max_lag"])
            r0_c, lc, br_c = xcorr_profile(cw[:, 0], cw[:, 1], th["lag_mig_max_lag"])
            drop = max(0.0, abs(r0_p) - abs(r0_c))
            gain = max(0.0, abs(br_c) - abs(r0_c))
            if (abs(r0_p) >= th["lag_mig_min_prev_r0"]
                    and abs(br_c) >= th["lag_mig_min_best_r"]
                    and abs(lc) >= th["lag_mig_min_lag_shift"]
                    and drop >= th["lag_mig_min_drop"]
                    and gain >= th["lag_mig_min_gain"]):
                sc = float(np.sqrt(drop * gain) * abs(r0_p))
                lag_mig_score[i] = sc
                lag_mig_best[i] = lc
                if sc >= th["lag_mig_min_score"]:
                    lag_mig_flag[i] = True

        # 6. Monotonic Creeping Slow-Drift Gate (Gear 2)
        if not (link_flat[i] or frozen_lock[i] or polarity_lock[i] or reverse_lock[i]):
            r2, _ = linear_trend_r2(c0)
            m_shift = abs(float(np.mean(c0)) - float(np.mean(p0))) / (std_p + 1e-8)
            trend_r2_arr[i] = r2
            mean_shift_arr[i] = m_shift
            if m_shift >= th.get("slow_drift_mean_shift", 1.10) and r2 >= th.get("slow_drift_trend_r2", 0.50):
                slow_drift_flag[i] = True

        # 7. Early-Warning & Kinetic Line-Length Telemetry
        slowing_delta[i] = lag1_autocorr(c0) - lag1_autocorr(p0)
        mean_ll_c, med_ll_c = kinetic_line_length(c0)
        mean_ll_p, med_ll_p = kinetic_line_length(p0)
        ll_ratio[i] = mean_ll_c / (mean_ll_p + 1e-8)
        med_ll_ratio[i] = med_ll_c / max(med_ll_p, 0.15 * std_p, 1e-8)

    z_struct = robust_z(struct_raw) if N >= 3 else struct_raw * 3.0

    rows = []
    sub_stress_count = 0
    for i in range(N):
        flags: List[str] = []
        bonus = 0.0
        if hard_breach[i]:
            flags.append("HARD_LIMIT_BREACH")
            bonus += wt["hard_limit_bonus"]
        if link_flat[i]:
            flags.append(f"LINK_FLATLINE(std={std_ratio[i]:.3f}x)")
            bonus += wt["flatline_bonus"]
        if frozen_lock[i]:
            flags.append("FROZEN_REPEAT_LOCK")
            bonus += wt["exact_symmetry_bonus"]
        if polarity_lock[i]:
            flags.append("POLARITY_INVERSION_LOCK")
            bonus += wt["exact_symmetry_bonus"]
        if reverse_lock[i]:
            flags.append("TIME_REVERSE_LOCK")
            bonus += wt["exact_symmetry_bonus"]
        if lag_mig_flag[i]:
            flags.append(f"CHANNEL_LAG_MIGRATION(lag={lag_mig_best[i]:+d},s={lag_mig_score[i]:.2f})")
            bonus += wt["channel_lag_migration_bonus"]

        has_sym_or_flat = bool(frozen_lock[i] or polarity_lock[i] or reverse_lock[i] or link_flat[i])

        # Kinetic Rhythmic Burst (amplitude-preserving high-freq burst, spike-guarded via median LL)
        kinetic_burst = (
            (not has_sym_or_flat)
            and (amp_rms[i] >= th.get("kinetic_burst_min_rms", 0.50))
            and (ll_ratio[i] >= th.get("kinetic_burst_mean_ll_ratio", 1.50))
            and (med_ll_ratio[i] >= th.get("kinetic_burst_med_ll_ratio", 1.65))
            and (z_struct[i] >= th.get("kinetic_burst_struct_z", 2.50))
        )
        if kinetic_burst:
            flags.append(f"KINETIC_RHYTHMIC_BURST(med_ll={med_ll_ratio[i]:.2f}x,z={z_struct[i]:.2f})")
            bonus += wt.get("kinetic_burst_bonus", 5.0)

        if slow_drift_flag[i] and not amp_surge[i]:
            flags.append(f"CREEPING_SLOW_DRIFT(dmu={mean_shift_arr[i]:.2f}s,R2={trend_r2_arr[i]:.2f})")
            bonus += wt.get("slow_drift_bonus", 4.5)

        if z_struct[i] >= th["structural_shift_z"] and not (has_sym_or_flat or kinetic_burst):
            flags.append(f"STRUCTURAL_REGIME_SHIFT(z={z_struct[i]:.2f})")

        if amp_surge[i]:
            flags.append(f"AMP_SURGE({amp_rms[i]:.2f}s,{amp_ratio[i]:.2f}x)")
            bonus += wt["amplitude_surge_bonus"] * min(2.0, float(amp_rms[i] / th["amplitude_surge_rms"]))

        if th["cohort_sub_z"] <= z_struct[i] < 3.0 and not hard_breach[i]:
            sub_stress_count += 1

        z_capped = min(float(th.get("structural_z_cap", 3.0)), max(0.0, float(z_struct[i])))
        score = float(wt["structural_shift"] * z_capped + bonus)
        diag, action = prescribe(flags)
        rows.append({
            "primary": i + 1,
            "label": names[i],
            "score": round(score, 3),
            "diagnosis": diag,
            "recommended_action": action,
            "z_struct": round(float(z_struct[i]), 2),
            "struct_raw": round(float(struct_raw[i]), 4),
            "amp_rms": round(float(amp_rms[i]), 2),
            "amp_ratio": round(float(amp_ratio[i]), 2),
            "std_ratio": round(float(std_ratio[i]), 3),
            "lag_migration_score": round(float(lag_mig_score[i]), 3),
            "lag_migration_lag": int(lag_mig_best[i]),
            "critical_slowing_delta": round(float(slowing_delta[i]), 3),
            "kinetic_ll_ratio": round(float(ll_ratio[i]), 2),
            "kinetic_med_ll_ratio": round(float(med_ll_ratio[i]), 2),
            "trend_r2": round(float(trend_r2_arr[i]), 3),
            "flags": flags,
        })

    rows.sort(key=lambda r: r["score"], reverse=True)

    warnings: List[str] = []
    n_hb = int(hard_breach.sum())
    n_pol, n_rev, n_rep = int(polarity_lock.sum()), int(reverse_lock.sum()), int(frozen_lock.sum())
    if n_hb > 0:
        warnings.append(f"CRITICAL_HARD_LIMIT_BREACH: {n_hb}/{N} primaries breached life-safety bounds.")
    if n_pol == N:
        warnings.append(f"GLOBAL_POLARITY_LOCK ({N}/{N}): Entire fleet inverted polarity.")
    elif n_pol or n_rev or n_rep:
        warnings.append(f"SYMMETRY_LOCKS: {n_rep} frozen repeat(s), {n_pol} polarity flip(s), {n_rev} time-reversal(s).")
    if sub_stress_count >= th["cohort_min_units"]:
        warnings.append(f"COHORT_RESONANCE: {sub_stress_count}/{N} streams show correlated sub-threshold structural stress.")
    if not warnings:
        warnings.append("NO_GLOBAL_LOCK: Per-primary dynamical, lag, or link-level telemetry active.")

    return {
        "tool": cfg.get("name", "Horolog Escapement"),
        "version": VERSION,
        "mode": "standalone_batch",
        "n_primaries": N,
        "window_len": T,
        "n_channels": C,
        "warnings": warnings,
        "cohort_resonance": sub_stress_count >= th["cohort_min_units"],
        "flagged_count": sum(1 for r in rows if r["flags"]),
        "all_primaries": rows,
        "top_primaries": rows[:top_k],
    }


class EscapementStream:
    """
    Strictly causal streaming ring-buffer monitor for live tick-by-tick telemetry `(N, C)`.
    Maintains a baseline window and rolling live window with zero future lookahead.
    """

    def __init__(
        self,
        n_primaries: int,
        n_channels: int,
        window_len: int = 64,
        labels: Optional[Sequence[str]] = None,
        hard_bounds: Optional[Dict[int, Tuple[Optional[float], Optional[float]]]] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.n_primaries = int(n_primaries)
        self.n_channels = int(n_channels)
        self.window_len = int(window_len)
        self.labels = list(labels) if labels else [f"P{i+1:02d}" for i in range(self.n_primaries)]
        self.hard_bounds = hard_bounds
        self.config = config or load_config()
        self._ring = np.zeros((self.n_primaries, self.window_len, self.n_channels), dtype=np.float64)
        self._baseline: Optional[np.ndarray] = None
        self._ptr = 0
        self._count = 0

    def fit_baseline(self, baseline_window: np.ndarray) -> None:
        arr = np.asarray(baseline_window, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape != (self.n_primaries, self.window_len, self.n_channels):
            raise ValueError(f"Expected baseline shape {(self.n_primaries, self.window_len, self.n_channels)}, got {arr.shape}")
        self._baseline = arr.copy()
        self._ring = arr.copy()
        self._ptr = 0
        self._count = self.window_len

    def step_tick(self, sample: np.ndarray, evaluate: bool = True) -> Optional[Dict[str, Any]]:
        """Ingest one live sample `(N, C)` (or `(N,)` if C=1). Returns diagnosis dict when ready."""
        x = np.asarray(sample, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape != (self.n_primaries, self.n_channels):
            raise ValueError(f"Expected sample shape {(self.n_primaries, self.n_channels)}, got {x.shape}")
        self._ring[:, self._ptr, :] = x
        self._ptr = (self._ptr + 1) % self.window_len
        self._count += 1
        if self._baseline is None and self._count == self.window_len:
            self._baseline = self._ordered_ring()
            return None
        if not evaluate or self._baseline is None or self._count < self.window_len:
            return None
        cur = self._ordered_ring()
        res = diagnose_windows(
            self._baseline, cur, labels=self.labels, hard_bounds=self.hard_bounds, config=self.config
        )
        res["mode"] = "standalone_stream"
        res["tick"] = self._count
        return res

    def _ordered_ring(self) -> np.ndarray:
        if self._ptr == 0:
            return self._ring.copy()
        return np.concatenate([self._ring[:, self._ptr:, :], self._ring[:, :self._ptr, :]], axis=1)




def _bartlett_lr_std(arr: np.ndarray) -> float:
    """Pure mathematical Bartlett/AR(1) long-run std (neutralizes autocorrelation false warnings)."""
    xc = arr - float(np.mean(arr))
    sd = float(np.std(xc))
    if sd < 1e-9 or arr.size < 8:
        return sd + 1e-6
    r1 = float(np.mean(xc[:-1] * xc[1:]) / (sd * sd + 1e-12))
    r1 = max(0.0, min(0.80, r1))
    return sd * float(np.sqrt((1.0 + r1) / (1.0 - r1))) + 1e-6


class FastMultiGearStream:
    """
    Pure Mathematical Gearing — Two-Tier Anticipatory + Reactive Causal Streaming Engine (v4.0.0).
    Zero ML, zero training, strictly causal (zero future lookahead), self-calibrated on calm prefix:

      TIER 1 — EARLY WARNING (Gear P: Anticipatory Pre-Failure Horizon, O(1)/tick):
        Bartlett-normalized bounded quadratic-ratio CUSUMs catch impending failures 35-92+ ticks
        AHEAD of threshold breach or collapse:
          * PRE_CRITICAL_SLOWING  : Collapse of scale-invariant diff ratio (z_t - z_{t-1})^2 / (z_t^2 + z_{t-1}^2 + 0.5)
          * PRE_COHERENCE_EROSION : Rise of scale-invariant channel divergence (z0 - sgn*z1)^2 / (z0^2 + z1^2 + 0.5)
          * PRE_VAR_DESTAB        : Upward log-energy log(1 + z^2) destabilization
          * PRE_TRAJECTORY_DRIFT  : Bartlett-normalized gentle pre-breach drift + deterministic ETA to hard_bounds

      TIER 2 — FAULT ALERTS (Gears 0, 1, 2, 4: High-Speed Confirmed Fault Detection):
        * Gear 0: 4-tick Hard-Limit Breach, Calm-Calibrated 16-tick Flatline, Record/Sustained Shock
        * Gear 1: Self-Periodicity-Guarded 24-tick Symmetry Lock, 32-tick Coupling, 16-tick Kinetic, 32-tick Structural
        * Gear 2: Calm-Calibrated EWMA (lam=0.20) + Two-Sided Page's CUSUM (k=0.5)
        * Gear 4: Fleet Cohort Resonance (>=3 units in correlated sub-threshold stress)
    """

    def __init__(
        self,
        n_primaries: int,
        n_channels: int,
        w_fast: int = 16,
        w_sym: int = 24,
        w_mid: int = 32,
        lags: Sequence[int] = (1, 2, 4, 8),
        hard_bounds: Optional[Dict[int, Tuple[Optional[float], Optional[float]]]] = None,
        cohort_min_units: int = 3,
        pre_u_cap: float = 2.0,
    ):
        self.N = int(n_primaries)
        self.C = int(n_channels)
        self.w_fast = int(w_fast)
        self.w_sym = int(w_sym)
        self.w_mid = int(w_mid)
        self.lags = tuple(int(lg) for lg in lags)
        self.hard_bounds = hard_bounds
        self.cohort_min_units = int(cohort_min_units)
        self.ewma_lam = 0.20
        self.pre_u_cap = float(pre_u_cap)
        self._calibrated = False

    def _dir_lag_sig(self, w: np.ndarray) -> np.ndarray:
        T, C = w.shape
        wc = w - np.mean(w, axis=0, keepdims=True)
        sd = np.std(wc, axis=0, keepdims=True)
        Z = np.where(sd < 1e-9, 0.0, wc / np.where(sd < 1e-9, 1.0, sd))
        mats = [(Z[:-lg].T @ Z[lg:]) / float(T - lg) for lg in self.lags if lg < T - 2]
        return np.stack(mats, axis=0)

    def _r0(self, w: np.ndarray) -> float:
        if w.shape[1] < 2:
            return 0.0
        a = w[:, 0] - np.mean(w[:, 0])
        b = w[:, 1] - np.mean(w[:, 1])
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        return float(np.mean(a * b) / (sa * sb + 1e-12))

    def _check_sym_lock(self, idx: int, w_sym_ch0: np.ndarray) -> Optional[str]:
        if not self._sym_enabled[idx]:
            return None
        bank_sd = self._bank_sd[idx]
        if len(bank_sd) == 0:
            return None
        xc = w_sym_ch0 - float(np.mean(w_sym_ch0))
        sd = float(np.std(xc))
        if sd < self._sym_min_sd[idx]:
            return None
        xn = xc / (sd * np.sqrt(xc.size))
        ratio = sd / (bank_sd + 1e-12)
        ok = (ratio >= 0.90) & (ratio <= 1.11)
        if not np.any(ok):
            return None
        r_th = self._r_sym_th[idx]
        bank_ok = self._bank_norm[idx][ok]
        dots = bank_ok @ xn
        if float(np.max(dots)) >= r_th:
            return "GEAR1_REPLAY_LOCK"
        if float(np.min(dots)) <= -r_th:
            return "GEAR1_POLARITY_LOCK"
        dots_rev = bank_ok @ xn[::-1]
        if float(np.max(dots_rev)) >= r_th:
            return "GEAR1_REVERSE_LOCK"
        return None

    def _estimate_bound_eta(self, idx: int, w32_ch0: np.ndarray) -> Optional[float]:
        """Deterministic linear first-passage ETA (ticks until hard_bounds[0] breach, if R^2 >= 0.50)."""
        if not self.hard_bounds or 0 not in self.hard_bounds:
            return None
        lo_b, hi_b = self.hard_bounds[0]
        if lo_b is None and hi_b is None:
            return None
        t = np.arange(w32_ch0.size, dtype=np.float64)
        tc = t - float(np.mean(t))
        xc = w32_ch0 - float(np.mean(w32_ch0))
        ss_x = float(np.sum(xc * xc))
        if ss_x < 1e-12:
            return None
        sl = float(np.sum(tc * xc) / (np.sum(tc * tc) + 1e-12))
        if abs(sl) < 1e-7:
            return None
        r2 = 1.0 - float(np.sum((xc - sl * tc) ** 2)) / ss_x
        if r2 < 0.50:
            return None
        x_now = float(np.mean(w32_ch0)) + sl * (0.5 * (w32_ch0.size - 1))
        if hi_b is not None and sl > 0 and x_now < hi_b:
            return round((hi_b - x_now) / sl, 1)
        if lo_b is not None and sl < 0 and x_now > lo_b:
            return round((x_now - lo_b) / (-sl), 1)
        return None

    def fit_baseline(self, calm_stream: np.ndarray) -> None:
        """Calibrate all anticipatory (Gear P) and reactive (Gears 0-4) gears strictly on `calm_stream` `(N, T_calm, C)`."""
        arr = np.asarray(calm_stream, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape[0] != self.N or arr.shape[2] != self.C or arr.shape[1] < self.w_mid + 8:
            raise ValueError(f"Expected calm_stream ({self.N}, T>={self.w_mid+8}, {self.C}), got {arr.shape}")

        T_c = arr.shape[1]
        self.mu_all = np.mean(arr, axis=1)
        self.sd_all = np.std(arr, axis=1) + 1e-8
        self.mu0 = self.mu_all[:, 0]
        self.sd0 = self.sd_all[:, 0]
        self.med_ll_ref = np.zeros(self.N, dtype=np.float64)
        self.ref_r0 = np.zeros(self.N, dtype=np.float64)
        self.ref_sig: List[np.ndarray] = []

        self.flat_th = np.full(self.N, -1.0, dtype=np.float64)
        self.max_calm_z0 = np.zeros(self.N, dtype=np.float64)
        self.th_struct = np.zeros(self.N, dtype=np.float64)
        self.th_r0 = np.zeros(self.N, dtype=np.float64)
        self.th_kll = np.zeros(self.N, dtype=np.float64)
        self.th_cusum = np.zeros(self.N, dtype=np.float64)
        self.th_ewma = np.zeros(self.N, dtype=np.float64)
        self._sig_e = np.zeros(self.N, dtype=np.float64)
        self._ew = np.zeros(self.N, dtype=np.float64)

        self._bank_norm: List[np.ndarray] = []
        self._bank_sd: List[np.ndarray] = []
        self._sym_min_sd = np.zeros(self.N, dtype=np.float64)
        self._r_sym_th = np.full(self.N, 0.9975, dtype=np.float64)
        self._sym_enabled = np.zeros(self.N, dtype=bool)

        # Gear P (Anticipatory Pre-Failure) parameters
        self._p_k = 0.35
        self._p_csd_mu = np.zeros(self.N, dtype=np.float64)
        self._p_csd_lr = np.ones(self.N, dtype=np.float64)
        self._p_coh_use = np.zeros(self.N, dtype=bool)
        self._p_coh_sgn = np.ones(self.N, dtype=np.float64)
        self._p_coh_mu = np.zeros(self.N, dtype=np.float64)
        self._p_coh_lr = np.ones(self.N, dtype=np.float64)
        self._p_var_mu = np.zeros(self.N, dtype=np.float64)
        self._p_var_lr = np.ones(self.N, dtype=np.float64)
        self._p_z_lr = np.ones(self.N, dtype=np.float64)
        self._p_th_csd = np.full(self.N, 12.5, dtype=np.float64)
        self._p_th_coh = np.full(self.N, 14.0, dtype=np.float64)
        self._p_th_var = np.full(self.N, 14.0, dtype=np.float64)
        self._p_th_dr = np.full(self.N, 14.0, dtype=np.float64)
        self._p_z_prev = np.zeros(self.N, dtype=np.float64)

        lam = self.ewma_lam
        ew_scale = float(np.sqrt(lam / (2.0 - lam)))

        for i in range(self.N):
            seq = arr[i]
            x0 = seq[:, 0]
            mu0_i, sd0_i = float(self.mu0[i]), float(self.sd0[i])
            Zc = (seq - self.mu_all[i]) / self.sd_all[i]
            z0c = Zc[:, 0]
            self._p_z_prev[i] = float(z0c[-1])

            self.med_ll_ref[i] = max(float(np.median(np.abs(np.diff(x0)))), 0.15 * sd0_i)
            self.ref_r0[i] = self._r0(seq)
            sigs = [self._dir_lag_sig(seq[t - self.w_mid : t]) for t in range(self.w_mid, T_c, 4)]
            rsig = np.median(np.stack(sigs, axis=0), axis=0)
            self.ref_sig.append(rsig)

            min_w16_sd = min(float(np.std(x0[t - self.w_fast : t])) for t in range(self.w_fast, T_c, 2))
            self.flat_th[i] = -1.0 if min_w16_sd <= 1e-4 * sd0_i else min(0.03 * sd0_i, 0.35 * min_w16_sd)
            self.max_calm_z0[i] = float(np.max(np.abs(z0c)))

            # Gear P calm calibration (Bartlett-normalized quadratic-ratio invariants)
            csd_c = ((z0c[1:] - z0c[:-1]) ** 2) / (z0c[1:] ** 2 + z0c[:-1] ** 2 + 0.5)
            self._p_csd_mu[i] = float(np.mean(csd_c))
            self._p_csd_lr[i] = _bartlett_lr_std(csd_c)

            if self.C >= 2:
                r0_raw = float(np.mean(Zc[:, 0] * Zc[:, 1]))
                if abs(r0_raw) >= 0.45:
                    sgn = 1.0 if r0_raw >= 0 else -1.0
                    coh_c = ((Zc[:, 0] - sgn * Zc[:, 1]) ** 2) / (Zc[:, 0] ** 2 + Zc[:, 1] ** 2 + 0.5)
                    self._p_coh_use[i] = True
                    self._p_coh_sgn[i] = sgn
                    self._p_coh_mu[i] = float(np.mean(coh_c))
                    self._p_coh_lr[i] = _bartlett_lr_std(coh_c)
                else:
                    coh_c = np.zeros(T_c, dtype=np.float64)
            else:
                coh_c = np.zeros(T_c, dtype=np.float64)

            var_c = np.log1p(z0c ** 2)
            self._p_var_mu[i] = float(np.mean(var_c))
            self._p_var_lr[i] = _bartlett_lr_std(var_c)
            self._p_z_lr[i] = _bartlett_lr_std(np.clip(z0c, -4.5, 4.5))

            g_csd = g_coh = g_var = g_dp = g_dm = 0.0
            mx_csd = mx_coh = mx_var = mx_dr = 0.0
            ucap = self.pre_u_cap
            for t in range(1, T_c):
                u_csd = float(np.clip((self._p_csd_mu[i] - csd_c[t - 1]) / self._p_csd_lr[i], -ucap, ucap))
                g_csd = max(0.0, g_csd + u_csd - self._p_k)
                mx_csd = max(mx_csd, g_csd)
                if self._p_coh_use[i]:
                    u_coh = float(np.clip((coh_c[t] - self._p_coh_mu[i]) / self._p_coh_lr[i], -ucap, ucap))
                    g_coh = max(0.0, g_coh + u_coh - self._p_k)
                    mx_coh = max(mx_coh, g_coh)
                u_var = float(np.clip((var_c[t] - self._p_var_mu[i]) / self._p_var_lr[i], -ucap, ucap))
                g_var = max(0.0, g_var + u_var - self._p_k)
                mx_var = max(mx_var, g_var)
                u_z = float(np.clip(z0c[t] / self._p_z_lr[i], -ucap, ucap))
                g_dp = max(0.0, g_dp + u_z - 0.35)
                g_dm = max(0.0, g_dm - u_z - 0.35)
                mx_dr = max(mx_dr, g_dp, g_dm)

            self._p_th_csd[i] = max(12.5, 1.45 * mx_csd)
            self._p_th_coh[i] = max(12.5, 1.45 * mx_coh)
            self._p_th_var[i] = max(12.5, 1.45 * mx_var)
            self._p_th_dr[i] = max(12.5, 1.45 * mx_dr)

            # Self-periodicity-guarded 24-tick symmetry bank
            min_sd_gate = 0.08 * sd0_i
            self._sym_min_sd[i] = min_sd_gate
            b_vecs, b_sds, b_ts = [], [], []
            for t in range(self.w_sym, T_c + 1):
                seg = x0[t - self.w_sym : t]
                sc = seg - float(np.mean(seg))
                s = float(np.std(sc))
                if s >= min_sd_gate:
                    b_vecs.append(sc / (s * np.sqrt(sc.size)))
                    b_sds.append(s)
                    b_ts.append(t)
            bnorm = np.stack(b_vecs, axis=0) if b_vecs else np.zeros((0, self.w_sym), dtype=np.float64)
            bsd = np.array(b_sds, dtype=np.float64) if b_sds else np.zeros((0,), dtype=np.float64)
            bt = np.array(b_ts, dtype=np.int32) if b_ts else np.zeros((0,), dtype=np.int32)
            self._bank_norm.append(bnorm)
            self._bank_sd.append(bsd)

            max_self_r = 0.0
            if len(bsd) >= 2:
                G = np.abs(bnorm @ bnorm.T)
                sep = np.abs(bt[:, None] - bt[None, :]) >= self.w_sym
                srat = bsd[:, None] / (bsd[None, :] + 1e-12)
                ok_pair = sep & (srat >= 0.90) & (srat <= 1.11)
                if np.any(ok_pair):
                    max_self_r = float(np.max(G[ok_pair]))
            self._r_sym_th[i] = max(0.9975, min(0.9999, max_self_r + 0.002))
            self._sym_enabled[i] = bool(max_self_r < 0.9985)

            # Calibrate reactive Gears 1 & 2 on calm
            max_st = max_r0 = max_kll = max_cu = max_ew = 0.0
            gp = gm = 0.0
            sig_e = sd0_i * ew_scale
            ew = mu0_i
            for t in range(self.w_mid, T_c):
                wm = seq[t - self.w_mid : t]
                wf = seq[t - self.w_fast : t]
                max_st = max(max_st, float(np.sqrt(np.mean((self._dir_lag_sig(wm) - rsig) ** 2))))
                if self.C >= 2 and abs(self.ref_r0[i]) >= 0.45:
                    max_r0 = max(max_r0, abs(self.ref_r0[i] - self._r0(wm)))
                kll = float(np.median(np.abs(np.diff(wf[:, 0])))) / self.med_ll_ref[i]
                max_kll = max(max_kll, kll)
                z = (x0[t] - mu0_i) / sd0_i
                gp = max(0.0, gp + z - 0.5)
                gm = max(0.0, gm - z - 0.5)
                max_cu = max(max_cu, gp, gm)
                ew = lam * x0[t] + (1.0 - lam) * ew
                max_ew = max(max_ew, abs(ew - mu0_i) / (sig_e + 1e-8))

            self.th_struct[i] = max(0.48, 1.30 * max_st)
            self.th_r0[i] = max(0.58, 1.25 * max_r0)
            self.th_kll[i] = max(2.10, 1.45 * max_kll)
            self.th_cusum[i] = max(14.0, 1.50 * max_cu)
            self.th_ewma[i] = max(3.0, 1.15 * max_ew)
            self._sig_e[i] = sig_e
            self._ew[i] = ew

        self._ring = arr[:, -self.w_mid :, :].copy()
        self._ptr = 0
        self._tick = 0
        self._gp = np.zeros(self.N, dtype=np.float64)
        self._gm = np.zeros(self.N, dtype=np.float64)
        self._p_g_csd = np.zeros(self.N, dtype=np.float64)
        self._p_g_coh = np.zeros(self.N, dtype=np.float64)
        self._p_g_var = np.zeros(self.N, dtype=np.float64)
        self._p_g_dp = np.zeros(self.N, dtype=np.float64)
        self._p_g_dm = np.zeros(self.N, dtype=np.float64)
        self._consec_flat = np.zeros(self.N, dtype=np.int32)
        self._consec_hb = np.zeros(self.N, dtype=np.int32)
        self._consec_sust = np.zeros(self.N, dtype=np.int32)
        self._consec_sym = np.zeros(self.N, dtype=np.int32)
        self._consec_r0 = np.zeros(self.N, dtype=np.int32)
        self._consec_st = np.zeros(self.N, dtype=np.int32)
        self._calibrated = True

    def step_tick(self, sample: np.ndarray) -> Dict[str, Any]:
        """Advance all N streams by 1 tick `(N, C)` strictly causally.
        Returns Tier-1 `early_warnings` (anticipatory pre-failure precursors + ETA) and Tier-2 `alerts`."""
        if not self._calibrated:
            raise RuntimeError("Call fit_baseline() before step_tick().")
        x = np.asarray(sample, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]

        if self._ptr == 0:
            prev_ordered = self._ring.copy()
        else:
            prev_ordered = np.concatenate([self._ring[:, self._ptr :, :], self._ring[:, : self._ptr, :]], axis=1)

        self._ring[:, self._ptr, :] = x
        self._ptr = (self._ptr + 1) % self.w_mid
        self._tick += 1

        if self._ptr == 0:
            ordered = self._ring
        else:
            ordered = np.concatenate([self._ring[:, self._ptr :, :], self._ring[:, : self._ptr, :]], axis=1)

        early_warnings: List[Dict[str, Any]] = []
        alerts: List[Dict[str, Any]] = []
        sub_drift_hits = 0
        lam = self.ewma_lam

        for i in range(self.N):
            wm = ordered[i]
            w24 = wm[-self.w_sym :]
            wf = wm[-self.w_fast :]
            w_prev = prev_ordered[i, :, 0]

            # === TIER 1: GEAR P (ANTICIPATORY PRE-FAILURE PRECURSORS, O(1)) ===
            zt = (x[i] - self.mu_all[i]) / self.sd_all[i]
            z0 = float(zt[0])
            z_prev = float(self._p_z_prev[i])
            pre_flags: List[str] = []

            ucap = self.pre_u_cap
            csd_now = ((z0 - z_prev) ** 2) / (z0 * z0 + z_prev * z_prev + 0.5)
            u_csd = float(np.clip((self._p_csd_mu[i] - csd_now) / self._p_csd_lr[i], -ucap, ucap))
            self._p_g_csd[i] = max(0.0, self._p_g_csd[i] + u_csd - self._p_k)
            if self._p_g_csd[i] > self._p_th_csd[i]:
                pre_flags.append("PRE_CRITICAL_SLOWING")

            if self._p_coh_use[i]:
                z1 = float(zt[1])
                coh_now = ((z0 - self._p_coh_sgn[i] * z1) ** 2) / (z0 * z0 + z1 * z1 + 0.5)
                u_coh = float(np.clip((coh_now - self._p_coh_mu[i]) / self._p_coh_lr[i], -ucap, ucap))
                self._p_g_coh[i] = max(0.0, self._p_g_coh[i] + u_coh - self._p_k)
                if self._p_g_coh[i] > self._p_th_coh[i]:
                    pre_flags.append("PRE_COHERENCE_EROSION")

            var_now = float(np.log1p(z0 * z0))
            u_var = float(np.clip((var_now - self._p_var_mu[i]) / self._p_var_lr[i], -ucap, ucap))
            self._p_g_var[i] = max(0.0, self._p_g_var[i] + u_var - self._p_k)
            if self._p_g_var[i] > self._p_th_var[i]:
                pre_flags.append("PRE_VAR_DESTAB")

            u_z = float(np.clip(z0 / self._p_z_lr[i], -ucap, ucap))
            self._p_g_dp[i] = max(0.0, self._p_g_dp[i] + u_z - 0.35)
            self._p_g_dm[i] = max(0.0, self._p_g_dm[i] - u_z - 0.35)
            if max(self._p_g_dp[i], self._p_g_dm[i]) > self._p_th_dr[i]:
                pre_flags.append("PRE_TRAJECTORY_DRIFT")

            self._p_z_prev[i] = z0
            if pre_flags:
                eta = self._estimate_bound_eta(i, wm[:, 0])
                early_warnings.append({
                    "primary": i + 1,
                    "precursors": pre_flags,
                    "eta_ticks_to_bound": eta,
                    "tick": self._tick,
                })

            # === TIER 2: GEARS 0, 1, 2 (CONFIRMED FAULT ALERTS) ===
            gears: List[str] = []

            hb_now = False
            if self.hard_bounds:
                for ch_idx, (lo, hi) in self.hard_bounds.items():
                    if 0 <= ch_idx < self.C:
                        v = x[i, ch_idx]
                        if (lo is not None and v <= lo) or (hi is not None and v >= hi):
                            hb_now = True
            self._consec_hb[i] = (self._consec_hb[i] + 1) if hb_now else 0
            if self._consec_hb[i] >= 4:
                gears.append("GEAR0_HARD_LIMIT_BREACH")

            if (not gears) and self.flat_th[i] >= 0.0 and float(np.std(wf[:, 0])) <= self.flat_th[i]:
                self._consec_flat[i] += 1
                if self._consec_flat[i] >= 2:
                    gears.append("GEAR0_MICRO_FLATLINE")
            else:
                self._consec_flat[i] = 0

            z0_abs = abs(z0)
            rz_now = abs(x[i, 0] - float(np.mean(w_prev))) / (float(np.std(w_prev)) + 1e-8)
            if z0_abs > max(4.2, self.max_calm_z0[i]) and rz_now > 5.0:
                gears.append("GEAR0_RECORD_SHOCK")
            if z0_abs > 4.5 and rz_now > 4.5:
                self._consec_sust[i] += 1
                if self._consec_sust[i] >= 2:
                    gears.append("GEAR0_SUSTAINED_SHOCK")
            else:
                self._consec_sust[i] = 0

            if self._tick >= self.w_sym and "GEAR0_MICRO_FLATLINE" not in gears:
                sym = self._check_sym_lock(i, w24[:, 0])
                if sym is not None:
                    self._consec_sym[i] += 1
                    if self._consec_sym[i] >= 2:
                        gears.append(sym)
                else:
                    self._consec_sym[i] = 0

            if self.C >= 2 and abs(self.ref_r0[i]) >= 0.45 and "GEAR0_MICRO_FLATLINE" not in gears:
                if abs(self.ref_r0[i] - self._r0(wm)) > self.th_r0[i]:
                    self._consec_r0[i] += 1
                    if self._consec_r0[i] >= 2:
                        gears.append("GEAR1_COUPLING_BREAK")
                else:
                    self._consec_r0[i] = 0

            kll = float(np.median(np.abs(np.diff(wf[:, 0])))) / self.med_ll_ref[i]
            if kll > self.th_kll[i]:
                gears.append("GEAR1_KINETIC_BURST")

            st_val = float(np.sqrt(np.mean((self._dir_lag_sig(wm) - self.ref_sig[i]) ** 2)))
            if st_val > self.th_struct[i] and "GEAR0_MICRO_FLATLINE" not in gears:
                self._consec_st[i] += 1
                if self._consec_st[i] >= 2:
                    gears.append("GEAR1_STRUCTURAL_BREAK")
            else:
                self._consec_st[i] = 0

            self._gp[i] = max(0.0, self._gp[i] + z0 - 0.5)
            self._gm[i] = max(0.0, self._gm[i] - z0 - 0.5)
            self._ew[i] = lam * x[i, 0] + (1.0 - lam) * self._ew[i]
            ew_z = abs(self._ew[i] - self.mu0[i]) / (self._sig_e[i] + 1e-8)
            cu_val = max(self._gp[i], self._gm[i])
            if ew_z > self.th_ewma[i]:
                gears.append("GEAR2_EWMA_DRIFT")
            elif cu_val > self.th_cusum[i]:
                gears.append("GEAR2_CUSUM_DRIFT")
            elif cu_val > 0.50 * self.th_cusum[i] or ew_z > 0.70 * self.th_ewma[i]:
                sub_drift_hits += 1

            if gears:
                alerts.append({"primary": i + 1, "gears": gears, "tick": self._tick})

        cohort_alert = sub_drift_hits >= self.cohort_min_units
        return {
            "tick": self._tick,
            "early_warning_count": len(early_warnings),
            "early_warnings": early_warnings,
            "alert_count": len(alerts),
            "cohort_resonance_alert": cohort_alert,
            "cohort_sub_units": sub_drift_hits,
            "alerts": alerts,
        }



class EscapementSwarm:
    """
    Pure Mathematical Gearing — Vectorized SIMD Escapement Army (v4.3.0).
    Supports two modes in pure NumPy (zero GPU, zero ML):
      - orthogonal=True (default, v4.3.0): 5 mathematically distinct attack gears
        per stream (csd_slow, coh_couple, var_energy, drift_trend, spec_jerk).
        Eliminates clone redundancy (only 12 scalars/stream -> ~9.6 B/escapement
        in float32!), enabling tens of millions of simultaneous escapements on CPU.
      - orthogonal=False (v4.2.0 compatible): M horizon-scaled clones of the 4
        core Gear-P invariants (with drift slack now properly honoring self._ks).
    Includes chunked fit_baseline(), optional conditional adaptive diurnal baseline
    (adapt_alpha > 0 only updates unflagged streams), and per-gear telemetry()
    for long-run individual gear tuning.
    """

    ORTHO_NAMES = ("csd_slow", "coh_couple", "var_energy", "drift_trend", "spec_jerk")

    def __init__(
        self,
        n_streams: int,
        n_channels: int = 2,
        army_specs: Optional[Sequence[Tuple[str, float, float, float, float]]] = None,
        orthogonal: bool = True,
        dtype: Any = np.float64,
        adapt_alpha: float = 0.0,
    ):
        self.N = int(n_streams)
        self.C = int(n_channels)
        self.orthogonal = bool(orthogonal)
        self.dtype = np.dtype(dtype)
        self.adapt_alpha = float(adapt_alpha)
        if self.orthogonal:
            # Per-gear tunable specs: (name, u_cap, k, h_floor, h_mult)
            self.specs = list(army_specs) if army_specs else [
                ("csd_slow",    2.0, 0.35, 12.5, 1.45),
                ("coh_couple",  2.0, 0.35, 12.5, 1.45),
                ("var_energy",  2.0, 0.38, 13.0, 1.48),
                ("drift_trend", 1.8, 0.42, 13.5, 1.50),
                ("spec_jerk",   2.0, 0.38, 13.0, 1.48),
            ]
        else:
            self.specs = list(army_specs) if army_specs else [
                ("micro_fast", 2.4, 0.45, 11.5, 1.40),
                ("mid_fast",   2.2, 0.38, 12.0, 1.42),
                ("balanced",   2.0, 0.35, 12.5, 1.45),
                ("deep_guard", 1.8, 0.30, 13.0, 1.48),
                ("sentinel",   1.6, 0.25, 13.5, 1.50),
            ]
        self.M = len(self.specs)
        self.names = [s[0] for s in self.specs]
        self._ucaps = np.array([s[1] for s in self.specs], dtype=self.dtype)
        self._ks = np.array([s[2] for s in self.specs], dtype=self.dtype)
        self._hfl = np.array([s[3] for s in self.specs], dtype=self.dtype)
        self._hm = np.array([s[4] for s in self.specs], dtype=self.dtype)
        self.gear_hits = np.zeros(self.M, dtype=np.int64)
        self.ticks_run = 0
        self._calibrated = False

    def _lr_std_vec(self, X: np.ndarray) -> np.ndarray:
        dt = self.dtype
        Xc = X - np.mean(X, axis=1, keepdims=True, dtype=dt)
        sd = np.std(Xc, axis=1, dtype=dt)
        r1 = np.mean(Xc[:, :-1] * Xc[:, 1:], axis=1, dtype=dt) / (sd * sd + dt.type(1e-12))
        r1 = np.clip(r1, dt.type(0.0), dt.type(0.80))
        return sd * np.sqrt((dt.type(1.0) + r1) / (dt.type(1.0) - r1)) + dt.type(1e-6)

    def _alloc_state(self) -> None:
        dt = self.dtype
        if self.orthogonal:
            self.mu = np.empty((self.N, self.C), dtype=dt)
            self.sd = np.empty((self.N, self.C), dtype=dt)
            self.csd_mu = np.empty(self.N, dtype=dt)
            self.csd_lr = np.empty(self.N, dtype=dt)
            self.coh_use = np.zeros(self.N, dtype=bool)
            self.coh_sgn = np.ones(self.N, dtype=dt)
            self.coh_mu = np.zeros(self.N, dtype=dt)
            self.coh_lr = np.ones(self.N, dtype=dt)
            self.var_mu = np.empty(self.N, dtype=dt)
            self.var_lr = np.empty(self.N, dtype=dt)
            self.z_lr = np.empty(self.N, dtype=dt)
            self.jrk_mu = np.empty(self.N, dtype=dt)
            self.jrk_lr = np.empty(self.N, dtype=dt)
            self.th_csd = np.empty(self.N, dtype=dt)
            self.th_coh = np.empty(self.N, dtype=dt)
            self.th_var = np.empty(self.N, dtype=dt)
            self.th_dr = np.empty(self.N, dtype=dt)
            self.th_jrk = np.empty(self.N, dtype=dt)
            self.g_csd = np.zeros(self.N, dtype=dt)
            self.g_coh = np.zeros(self.N, dtype=dt)
            self.g_var = np.zeros(self.N, dtype=dt)
            self.g_dp = np.zeros(self.N, dtype=dt)
            self.g_dm = np.zeros(self.N, dtype=dt)
            self.g_jrk = np.zeros(self.N, dtype=dt)
            self.z_prev = np.zeros(self.N, dtype=dt)
            self.z_prev2 = np.zeros(self.N, dtype=dt)
        else:
            self.mu = np.empty((self.N, self.C), dtype=dt)
            self.sd = np.empty((self.N, self.C), dtype=dt)
            self.csd_mu = np.empty(self.N, dtype=dt)
            self.csd_lr = np.empty(self.N, dtype=dt)
            self.coh_use = np.zeros(self.N, dtype=bool)
            self.coh_sgn = np.ones(self.N, dtype=dt)
            self.coh_mu = np.zeros(self.N, dtype=dt)
            self.coh_lr = np.ones(self.N, dtype=dt)
            self.var_mu = np.empty(self.N, dtype=dt)
            self.var_lr = np.empty(self.N, dtype=dt)
            self.z_lr = np.empty(self.N, dtype=dt)
            self.th_csd = np.empty((self.N, self.M), dtype=dt)
            self.th_coh = np.empty((self.N, self.M), dtype=dt)
            self.th_var = np.empty((self.N, self.M), dtype=dt)
            self.th_dr = np.empty((self.N, self.M), dtype=dt)
            self.g_csd = np.zeros((self.N, self.M), dtype=dt)
            self.g_coh = np.zeros((self.N, self.M), dtype=dt)
            self.g_var = np.zeros((self.N, self.M), dtype=dt)
            self.g_dp = np.zeros((self.N, self.M), dtype=dt)
            self.g_dm = np.zeros((self.N, self.M), dtype=dt)
            self.z_prev = np.zeros(self.N, dtype=dt)

    def _fit_chunk(self, arr: np.ndarray, sl: slice) -> None:
        dt = self.dtype
        half = dt.type(0.5)
        zero = dt.type(0.0)
        eps = dt.type(1e-8)
        n_c = arr.shape[0]
        T = arr.shape[1]

        mu = np.mean(arr, axis=1, dtype=dt)
        sd = np.std(arr, axis=1, dtype=dt) + eps
        self.mu[sl] = mu
        self.sd[sl] = sd
        Zc = (arr - mu[:, None, :]) / sd[:, None, :]
        z0 = Zc[:, :, 0]

        csd_c = ((z0[:, 1:] - z0[:, :-1]) ** 2) / (z0[:, 1:] ** 2 + z0[:, :-1] ** 2 + half)
        csd_mu = np.mean(csd_c, axis=1, dtype=dt)
        csd_lr = self._lr_std_vec(csd_c)
        self.csd_mu[sl] = csd_mu
        self.csd_lr[sl] = csd_lr

        if self.C >= 2:
            r0 = np.mean(Zc[:, :, 0] * Zc[:, :, 1], axis=1, dtype=dt)
            cuse = np.abs(r0) >= dt.type(0.45)
            csgn = np.where(r0 >= zero, dt.type(1.0), dt.type(-1.0)).astype(dt)
            coh_c = ((Zc[:, :, 0] - csgn[:, None] * Zc[:, :, 1]) ** 2) / (
                Zc[:, :, 0] ** 2 + Zc[:, :, 1] ** 2 + half
            )
            coh_mu = np.mean(coh_c, axis=1, dtype=dt)
            coh_lr = self._lr_std_vec(coh_c)
            self.coh_use[sl] = cuse
            self.coh_sgn[sl] = csgn
            self.coh_mu[sl] = coh_mu
            self.coh_lr[sl] = coh_lr
        else:
            coh_c = None
            coh_mu = None
            coh_lr = None

        var_c = np.log1p(z0 ** 2)
        var_mu = np.mean(var_c, axis=1, dtype=dt)
        var_lr = self._lr_std_vec(var_c)
        z_lr = self._lr_std_vec(np.clip(z0, dt.type(-3.5), dt.type(3.5)))
        self.var_mu[sl] = var_mu
        self.var_lr[sl] = var_lr
        self.z_lr[sl] = z_lr

        if self.orthogonal:
            d2 = z0[:, 2:] - dt.type(2.0) * z0[:, 1:-1] + z0[:, :-2]
            jrk_c = (d2 * d2) / (z0[:, 2:] ** 2 + z0[:, 1:-1] ** 2 + z0[:, :-2] ** 2 + half)
            jrk_mu = np.mean(jrk_c, axis=1, dtype=dt)
            jrk_lr = self._lr_std_vec(jrk_c)
            self.jrk_mu[sl] = jrk_mu
            self.jrk_lr[sl] = jrk_lr

            g_csd = np.zeros(n_c, dtype=dt); mx_csd = np.zeros(n_c, dtype=dt)
            g_coh = np.zeros(n_c, dtype=dt); mx_coh = np.zeros(n_c, dtype=dt)
            g_var = np.zeros(n_c, dtype=dt); mx_var = np.zeros(n_c, dtype=dt)
            g_dp = np.zeros(n_c, dtype=dt); g_dm = np.zeros(n_c, dtype=dt); mx_dr = np.zeros(n_c, dtype=dt)
            g_jrk = np.zeros(n_c, dtype=dt); mx_jrk = np.zeros(n_c, dtype=dt)

            uc, ks = self._ucaps, self._ks
            for t in range(1, T):
                u = np.clip((csd_mu - csd_c[:, t - 1]) / csd_lr, -uc[0], uc[0])
                g_csd = np.maximum(zero, g_csd + u - ks[0]); mx_csd = np.maximum(mx_csd, g_csd)
                if self.C >= 2 and coh_c is not None:
                    u = np.clip((coh_c[:, t] - coh_mu) / coh_lr, -uc[1], uc[1])
                    g_coh = np.maximum(zero, g_coh + u - ks[1]); mx_coh = np.maximum(mx_coh, g_coh)
                u = np.clip((var_c[:, t] - var_mu) / var_lr, -uc[2], uc[2])
                g_var = np.maximum(zero, g_var + u - ks[2]); mx_var = np.maximum(mx_var, g_var)
                u = np.clip(z0[:, t] / z_lr, -uc[3], uc[3])
                g_dp = np.maximum(zero, g_dp + u - ks[3]); g_dm = np.maximum(zero, g_dm - u - ks[3])
                mx_dr = np.maximum(mx_dr, np.maximum(g_dp, g_dm))
                if t >= 2:
                    u = np.clip((jrk_c[:, t - 2] - jrk_mu) / jrk_lr, -uc[4], uc[4])
                    g_jrk = np.maximum(zero, g_jrk + u - ks[4]); mx_jrk = np.maximum(mx_jrk, g_jrk)

            self.th_csd[sl] = np.maximum(self._hfl[0], self._hm[0] * mx_csd)
            self.th_coh[sl] = np.maximum(self._hfl[1], self._hm[1] * mx_coh)
            self.th_var[sl] = np.maximum(self._hfl[2], self._hm[2] * mx_var)
            self.th_dr[sl] = np.maximum(self._hfl[3], self._hm[3] * mx_dr)
            self.th_jrk[sl] = np.maximum(self._hfl[4], self._hm[4] * mx_jrk)
            self.z_prev[sl] = z0[:, -1]
            self.z_prev2[sl] = z0[:, -2]
        else:
            uc_m = self._ucaps[None, :]
            ks_m = self._ks[None, :]
            hfl_m = self._hfl[None, :]
            hm_m = self._hm[None, :]
            g_csd = np.zeros((n_c, self.M), dtype=dt); mx_csd = np.zeros((n_c, self.M), dtype=dt)
            g_coh = np.zeros((n_c, self.M), dtype=dt); mx_coh = np.zeros((n_c, self.M), dtype=dt)
            g_var = np.zeros((n_c, self.M), dtype=dt); mx_var = np.zeros((n_c, self.M), dtype=dt)
            g_dp = np.zeros((n_c, self.M), dtype=dt); g_dm = np.zeros((n_c, self.M), dtype=dt); mx_dr = np.zeros((n_c, self.M), dtype=dt)

            for t in range(1, T):
                u = np.clip(((csd_mu - csd_c[:, t - 1]) / csd_lr)[:, None], -uc_m, uc_m)
                g_csd = np.maximum(zero, g_csd + u - ks_m); mx_csd = np.maximum(mx_csd, g_csd)
                if self.C >= 2 and coh_c is not None:
                    u = np.clip(((coh_c[:, t] - coh_mu) / coh_lr)[:, None], -uc_m, uc_m)
                    g_coh = np.maximum(zero, g_coh + u - ks_m); mx_coh = np.maximum(mx_coh, g_coh)
                u = np.clip(((var_c[:, t] - var_mu) / var_lr)[:, None], -uc_m, uc_m)
                g_var = np.maximum(zero, g_var + u - ks_m); mx_var = np.maximum(mx_var, g_var)
                u = np.clip((z0[:, t] / z_lr)[:, None], -uc_m, uc_m)
                g_dp = np.maximum(zero, g_dp + u - ks_m); g_dm = np.maximum(zero, g_dm - u - ks_m)
                mx_dr = np.maximum(mx_dr, np.maximum(g_dp, g_dm))

            self.th_csd[sl] = np.maximum(hfl_m, hm_m * mx_csd)
            self.th_coh[sl] = np.maximum(hfl_m, hm_m * mx_coh)
            self.th_var[sl] = np.maximum(hfl_m, hm_m * mx_var)
            self.th_dr[sl] = np.maximum(hfl_m, hm_m * mx_dr)
            self.z_prev[sl] = z0[:, -1]

    def fit_baseline(self, calm: np.ndarray, chunk_size: int = 250_000) -> None:
        arr = np.asarray(calm, dtype=self.dtype)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape[0] != self.N or arr.shape[2] != self.C or arr.shape[1] < 16:
            raise ValueError(f"Expected calm ({self.N}, T>=16, {self.C}), got {arr.shape}")
        self._alloc_state()
        cs = max(1, int(chunk_size))
        for start in range(0, self.N, cs):
            end = min(self.N, start + cs)
            self._fit_chunk(arr[start:end], slice(start, end))
        self.gear_hits[:] = 0
        self.ticks_run = 0
        self._calibrated = True

    def step_tick(self, sample: np.ndarray, quorum: Optional[int] = None) -> Dict[str, Any]:
        """Step all N x M escapements forward by 1 tick in pure vectorized NumPy."""
        if not self._calibrated:
            raise RuntimeError("Call fit_baseline() before step_tick().")
        dt = self.dtype
        zero = dt.type(0.0)
        half = dt.type(0.5)
        x = np.asarray(sample, dtype=dt)
        if x.ndim == 1:
            x = x[:, None]
        if quorum is not None:
            q = int(quorum)
        else:
            q = 2 if self.orthogonal else (self.M // 2 + 1)

        zt = (x - self.mu) / self.sd
        z0 = zt[:, 0]

        if self.orthogonal:
            uc, ks = self._ucaps, self._ks
            hit = np.zeros((self.N, 5), dtype=bool)

            csd_now = ((z0 - self.z_prev) ** 2) / (z0 * z0 + self.z_prev * self.z_prev + half)
            u_csd = np.clip((self.csd_mu - csd_now) / self.csd_lr, -uc[0], uc[0])
            self.g_csd = np.maximum(zero, self.g_csd + u_csd - ks[0])
            hit[:, 0] = self.g_csd > self.th_csd

            if self.C >= 2:
                z1 = zt[:, 1]
                coh_now = ((z0 - self.coh_sgn * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
                u_coh = np.clip((coh_now - self.coh_mu) / self.coh_lr, -uc[1], uc[1])
                self.g_coh = np.maximum(zero, self.g_coh + u_coh - ks[1])
                hit[:, 1] = (self.g_coh > self.th_coh) & self.coh_use

            var_now = np.log1p(z0 * z0)
            u_var = np.clip((var_now - self.var_mu) / self.var_lr, -uc[2], uc[2])
            self.g_var = np.maximum(zero, self.g_var + u_var - ks[2])
            hit[:, 2] = self.g_var > self.th_var

            u_z = np.clip(z0 / self.z_lr, -uc[3], uc[3])
            self.g_dp = np.maximum(zero, self.g_dp + u_z - ks[3])
            self.g_dm = np.maximum(zero, self.g_dm - u_z - ks[3])
            hit[:, 3] = np.maximum(self.g_dp, self.g_dm) > self.th_dr

            d2 = z0 - dt.type(2.0) * self.z_prev + self.z_prev2
            jrk_now = (d2 * d2) / (z0 * z0 + self.z_prev * self.z_prev + self.z_prev2 * self.z_prev2 + half)
            u_jrk = np.clip((jrk_now - self.jrk_mu) / self.jrk_lr, -uc[4], uc[4])
            self.g_jrk = np.maximum(zero, self.g_jrk + u_jrk - ks[4])
            hit[:, 4] = self.g_jrk > self.th_jrk

            self.z_prev2 = self.z_prev
            self.z_prev = z0
        else:
            uc_m = self._ucaps[None, :]
            ks_m = self._ks[None, :]
            csd_now = ((z0 - self.z_prev) ** 2) / (z0 * z0 + self.z_prev * self.z_prev + half)
            u_csd = np.clip(((self.csd_mu - csd_now) / self.csd_lr)[:, None], -uc_m, uc_m)
            self.g_csd = np.maximum(zero, self.g_csd + u_csd - ks_m)
            hit = self.g_csd > self.th_csd

            if self.C >= 2:
                z1 = zt[:, 1]
                coh_now = ((z0 - self.coh_sgn * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
                u_coh = np.clip(((coh_now - self.coh_mu) / self.coh_lr)[:, None], -uc_m, uc_m)
                self.g_coh = np.maximum(zero, self.g_coh + u_coh - ks_m)
                hit |= (self.g_coh > self.th_coh) & self.coh_use[:, None]

            var_now = np.log1p(z0 * z0)
            u_var = np.clip(((var_now - self.var_mu) / self.var_lr)[:, None], -uc_m, uc_m)
            self.g_var = np.maximum(zero, self.g_var + u_var - ks_m)
            hit |= self.g_var > self.th_var

            u_z = np.clip((z0 / self.z_lr)[:, None], -uc_m, uc_m)
            self.g_dp = np.maximum(zero, self.g_dp + u_z - ks_m)
            self.g_dm = np.maximum(zero, self.g_dm - u_z - ks_m)
            hit |= np.maximum(self.g_dp, self.g_dm) > self.th_dr
            self.z_prev = z0

        votes = np.sum(hit, axis=1)
        flagged_mask = votes >= q
        flagged = np.nonzero(flagged_mask)[0]

        # Conditional slow adaptive baseline: only unflagged streams adapt mu
        if self.adapt_alpha > 0.0:
            a = dt.type(self.adapt_alpha)
            keep = ~flagged_mask
            if np.any(keep):
                self.mu[keep] = (dt.type(1.0) - a) * self.mu[keep] + a * x[keep]

        self.gear_hits += np.sum(hit, axis=0, dtype=np.int64)
        self.ticks_run += 1
        return {
            "total_escapements": self.N * self.M,
            "flagged_count": int(flagged.size),
            "flagged_indices": flagged,
            "votes": votes,
            "hit_matrix": hit,
        }

    def telemetry(self) -> Dict[str, Any]:
        """Return per-gear cumulative hit rates for tuning individual escapements."""
        denom = float(max(1, self.N * self.ticks_run))
        return {
            "ticks_run": self.ticks_run,
            "total_escapements": self.N * self.M,
            "orthogonal": self.orthogonal,
            "dtype": str(self.dtype),
            "per_gear_hits": {self.names[i]: int(self.gear_hits[i]) for i in range(self.M)},
            "per_gear_rate": {self.names[i]: float(self.gear_hits[i]) / denom for i in range(self.M)},
        }


class HorologCouncil:
    """
    Pure Mathematical Gearing — Hierarchical Command Architecture (v5.0.0).
    Combines massive-scale frontline EscapementSwarm soldiers (5 orthogonal
    Gear-P laws in float32 SIMD) with a Divisional Council of 5 full-power
    FastMultiGearStream Horolog Generals sitting ABOVE them.

    Key v5.0.0 Architectural Principles (discovered via live war games):
      1. Stationary raw-innovation packets (NO double-integration of g_* CUSUMs)
         prevent random-walk drift inside the Generals' own Gear-P stacks.
      2. Robust squad aggregation (median + clipped q90) keeps 1.5% heavy-tail
         spikes from shifting squad baselines via 1/sqrt(N) mean collapse.
      3. Open-loop command reporting (NO hair-trigger feedback into raw soldier
         thresholds) eliminates fleet-wide DEFCON panic runaway.
      4. Sniper-locked containment via clean Divisions (csd_slow, drift_trend,
         spec_jerk) alongside full 5-Division cascade early warning.
    """

    LAW_NAMES = ("csd_slow", "coh_couple", "var_energy", "drift_trend", "spec_jerk")
    CLEAN_DIVS = (0, 3, 4)  # csd_slow, drift_trend, spec_jerk

    def __init__(
        self,
        n_streams: int,
        n_channels: int = 2,
        n_squads: int = 10,
        dtype: Any = np.float32,
        adapt_alpha: float = 0.0,
        z_clip: float = 3.0,
        pre_u_cap: float = 2.0,
        use_median: bool = True,
    ):
        self.N = int(n_streams)
        self.C = int(n_channels)
        self.K = max(1, min(int(n_squads), self.N))
        if self.N % self.K != 0:
            raise ValueError(f"n_streams ({self.N}) must be divisible by n_squads ({self.K})")
        self.squad_size = self.N // self.K
        self.z_clip = float(z_clip)
        self.use_median = bool(use_median)
        self.pre_u_cap = float(pre_u_cap)
        self.soldiers = EscapementSwarm(
            n_streams=self.N,
            n_channels=self.C,
            orthogonal=True,
            dtype=dtype,
            adapt_alpha=adapt_alpha,
        )
        self.generals: List[FastMultiGearStream] = []
        self._calibrated = False

    def _raw_packets(self, x: np.ndarray) -> List[np.ndarray]:
        s = self.soldiers
        dt = s.dtype
        xd = np.asarray(x, dtype=dt)
        if xd.ndim == 1:
            xd = xd[:, None]
        zt = (xd - s.mu) / s.sd
        zc = dt.type(self.z_clip)
        half = dt.type(0.5)

        z0 = np.clip(zt[:, 0], -zc, zc)
        d_csd = ((z0 - s.z_prev) ** 2) / (z0 * z0 + s.z_prev * s.z_prev + half)
        if self.C >= 2:
            z1 = np.clip(zt[:, 1], -zc, zc)
            d_coh = ((z0 - s.coh_sgn * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
        else:
            d_coh = np.zeros(self.N, dtype=dt)
        d_var = np.log1p(z0 * z0)
        d_dr = z0
        d2 = z0 - dt.type(2.0) * s.z_prev + s.z_prev2
        d_jrk = (d2 * d2) / (z0 * z0 + s.z_prev * s.z_prev + s.z_prev2 * s.z_prev2 + half)

        pkts: List[np.ndarray] = []
        for arr in (d_csd, d_coh, d_var, d_dr, d_jrk):
            m = arr.reshape(self.K, self.squad_size)
            if self.use_median:
                c0 = np.median(m, axis=1)
                c1 = np.quantile(m, 0.85, axis=1)
            else:
                c0 = np.mean(m, axis=1)
                c1 = np.quantile(m, 0.90, axis=1)
            pkts.append(np.stack([c0, c1], axis=1).astype(np.float64))
        return pkts

    def fit_baseline(self, calm_soldiers: np.ndarray, calm_council_ticks: np.ndarray, chunk_size: int = 250_000) -> None:
        """
        Fit Tier-1 EscapementSwarm soldiers on calm_soldiers (N, T_s, C), then
        calibrate the 5 Divisional Horolog Generals on calm_council_ticks (T_c, N, C).
        """
        self.soldiers.fit_baseline(calm_soldiers, chunk_size=chunk_size)
        hist: List[List[np.ndarray]] = [[] for _ in range(5)]
        for t in range(calm_council_ticks.shape[0]):
            pkts = self._raw_packets(calm_council_ticks[t])
            self.soldiers.step_tick(calm_council_ticks[t], quorum=2)
            for i in range(5):
                hist[i].append(pkts[i])

        self.generals = []
        for i in range(5):
            g = FastMultiGearStream(n_primaries=self.K, n_channels=2, pre_u_cap=self.pre_u_cap)
            cal_arr = np.transpose(np.stack(hist[i], axis=0), (1, 0, 2))
            g.fit_baseline(cal_arr)
            self.generals.append(g)
        self._calibrated = True

    def step_tick(self, sample: np.ndarray, soldier_quorum: int = 2) -> Dict[str, Any]:
        if not self._calibrated:
            raise RuntimeError("Call fit_baseline() before step_tick().")
        pkts = self._raw_packets(sample)
        s_out = self.soldiers.step_tick(sample, quorum=soldier_quorum)

        div_squads: Dict[str, List[int]] = {}
        div_hard: Dict[str, List[int]] = {}
        active_divs = 0
        clean_divs = 0
        squad_votes = np.zeros(self.K, dtype=np.int32)
        for i, name in enumerate(self.LAW_NAMES):
            res = self.generals[i].step_tick(pkts[i])
            hard = sorted(set(a["primary"] - 1 for a in res.get("alerts", [])))
            early = sorted(set(w["primary"] - 1 for w in res.get("early_warnings", [])))
            hit_sq = sorted(set(hard) | set(early))
            div_squads[name] = hit_sq
            div_hard[name] = hard
            if hit_sq:
                active_divs += 1
                if i in self.CLEAN_DIVS:
                    clean_divs += 1
                for sq in hit_sq:
                    squad_votes[sq] += 1

        if active_divs >= 3 and int(np.sum(squad_votes >= 2)) >= max(2, self.K // 2):
            state = "FLEET_CASCADE"
        elif clean_divs >= 2 and int(np.sum(squad_votes >= 2)) >= 1:
            state = "LOCAL_FAULT"
        elif active_divs >= 2:
            state = "WATCH"
        else:
            state = "CALM"

        return {
            "command_state": state,
            "soldier_flagged": s_out["flagged_count"],
            "soldier_total": self.N,
            "active_divisions": active_divs,
            "clean_divisions": clean_divs,
            "squad_votes": squad_votes,
            "flagged_squads": [int(i) for i in np.nonzero(squad_votes >= 2)[0]],
            "division_squads": div_squads,
            "division_hard": div_hard,
        }


class UnifiedEscapement:
    """
    One Unified Escapement Tool (v5.1.0) — Automatically turns any fleet size N
    (from a single device to millions of streams) into the right pure-math army:
      - N <= 10:  Direct FastMultiGearStream (zero squad overhead)
      - N > 10:   Self-sized HorologCouncil (5 orthogonal float32 Gear-P soldier
                  laws + 5 Divisional FastMultiGearStream Horolog Generals over
                  stationary median+q85 raw-innovation packets).
    Handles arbitrary/prime N seamlessly via transparent tail padding so callers
    never need to manage squad divisibility, dtype, or packet wiring manually.
    """

    def __init__(
        self,
        n_streams: int,
        n_channels: int = 2,
        n_squads: Optional[int] = None,
        dtype: Any = np.float32,
        adapt_alpha: float = 0.0,
        pre_u_cap: float = 2.0,
    ):
        self.N_raw = int(n_streams)
        self.C = int(n_channels)
        self.dtype = np.dtype(dtype)
        self.adapt_alpha = float(adapt_alpha)
        self.pre_u_cap = float(pre_u_cap)
        if self.N_raw <= 10:
            self.mode = "direct"
            self.K = 1
            self.N_pad = self.N_raw
            self.engine: Any = FastMultiGearStream(
                n_primaries=self.N_raw, n_channels=self.C, pre_u_cap=self.pre_u_cap
            )
        else:
            self.mode = "council"
            if n_squads is None:
                auto_k = int(round(np.sqrt(self.N_raw)))
                self.K = max(2, min(64, auto_k))
            else:
                self.K = max(2, min(int(n_squads), self.N_raw))
            self.N_pad = int(np.ceil(self.N_raw / self.K) * self.K)
            self.engine = HorologCouncil(
                n_streams=self.N_pad,
                n_channels=self.C,
                n_squads=self.K,
                dtype=self.dtype,
                adapt_alpha=self.adapt_alpha,
                pre_u_cap=self.pre_u_cap,
            )
        self._calibrated = False

    def _pad_3d(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=self.dtype if self.mode == "council" else np.float64)
        if x.ndim == 2:
            x = x[:, :, None]
        if x.shape[0] == self.N_pad:
            return x
        pad_n = self.N_pad - x.shape[0]
        # Repeat last stream cleanly so padded slots match real baseline statistics
        tail = np.repeat(x[-1:, :, :], pad_n, axis=0)
        return np.concatenate([x, tail], axis=0)

    def _pad_2d(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=self.dtype if self.mode == "council" else np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] == self.N_pad:
            return arr
        pad_n = self.N_pad - arr.shape[0]
        tail = np.repeat(arr[-1:, :], pad_n, axis=0)
        return np.concatenate([arr, tail], axis=0)

    def fit(self, calm: np.ndarray, council_cal_ticks: Optional[int] = None) -> "UnifiedEscapement":
        """Fit the entire unified tool from one calm array (N, T, C)."""
        arr = np.asarray(calm)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape[0] != self.N_raw or arr.shape[2] != self.C:
            raise ValueError(f"Expected calm ({self.N_raw}, T, {self.C}), got {arr.shape}")
        if self.mode == "direct":
            self.engine.fit_baseline(arr.astype(np.float64))
        else:
            T = arr.shape[1]
            # Split calm window cleanly into soldier fit + council calibration when T >= 96;
            # otherwise mirror the tail ticks so short calm windows work seamlessly.
            if council_cal_ticks is None:
                t_cal = min(64, max(32, T // 2)) if T >= 96 else min(48, T)
            else:
                t_cal = max(16, min(int(council_cal_ticks), T))
            if T >= 96:
                c_sold = self._pad_3d(arr[:, : T - t_cal, :])
                c_coun = np.transpose(self._pad_3d(arr[:, T - t_cal :, :]), (1, 0, 2))
            else:
                c_sold = self._pad_3d(arr)
                c_coun = np.transpose(self._pad_3d(arr[:, -t_cal:, :]), (1, 0, 2))
            self.engine.fit_baseline(c_sold, c_coun)
        self._calibrated = True
        return self

    @classmethod
    def from_calm(cls, calm: np.ndarray, **kwargs: Any) -> "UnifiedEscapement":
        arr = np.asarray(calm)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        return cls(n_streams=arr.shape[0], n_channels=arr.shape[2], **kwargs).fit(arr)

    def tick(self, sample: np.ndarray) -> Dict[str, Any]:
        """Step the entire unified army forward by 1 tick."""
        if not self._calibrated:
            raise RuntimeError("Call fit() or from_calm() before tick().")
        if self.mode == "direct":
            x = np.asarray(sample, dtype=np.float64)
            if x.ndim == 1:
                x = x[:, None]
            res = self.engine.step_tick(x)
            n_hard = len(set(a["primary"] for a in res.get("alerts", [])))
            n_warn = len(set(w["primary"] for w in res.get("early_warnings", [])))
            state = "FLEET_CASCADE" if n_hard >= max(2, self.N_raw // 2) else (
                "LOCAL_FAULT" if n_hard >= 1 else ("WATCH" if n_warn >= 1 else "CALM")
            )
            return {
                "mode": "direct",
                "command_state": state,
                "n_streams": self.N_raw,
                "n_squads": 1,
                "soldier_flagged": n_hard,
                "early_warnings": n_warn,
                "flagged_squads": [0] if (n_hard + n_warn) > 0 else [],
            }
        out = self.engine.step_tick(self._pad_2d(sample))
        out["mode"] = "council"
        out["n_streams"] = self.N_raw
        out["n_squads"] = self.K
        out["total_escapements"] = self.N_pad * 5 + 5
        return out


def run_selftest() -> bool:
    """Self-contained 11-check gauntlet verifying all fault classes, noisy locks, spike guard, and streaming."""
    rng = np.random.default_rng(42)
    N, T, C = 24, 128, 2
    t = np.linspace(0, 6 * np.pi, T)
    prev = np.zeros((N, T, C), dtype=np.float64)
    cur = np.zeros((N, T, C), dtype=np.float64)
    for i in range(N):
        f = 1.0 + 0.08 * i
        ph = 0.25 * i
        prev[i, :, 0] = np.sin(f * t + ph) + 0.15 * rng.standard_normal(T)
        prev[i, :, 1] = 0.85 * prev[i, :, 0] + 0.25 * np.cos(f * t) + 0.10 * rng.standard_normal(T)
        cur[i, :, 0] = np.sin(f * (t + 6 * np.pi) + ph) + 0.15 * rng.standard_normal(T)
        cur[i, :, 1] = 0.85 * cur[i, :, 0] + 0.25 * np.cos(f * (t + 6 * np.pi)) + 0.10 * rng.standard_normal(T)

    # Inject 9 realistic faults + 1 healthy single-tick spike distractor
    cur[0] = prev[0] + 0.03 * rng.standard_normal((T, C))     # P01: noisy frozen feed (3% jitter)
    cur[1] = -prev[1] + 0.35 + 0.03 * rng.standard_normal((T, C))  # P02: noisy polarity + DC
    cur[2] = prev[2, ::-1, :] + 0.03 * rng.standard_normal((T, C))  # P03: noisy reversed replay
    cur[3] = np.full((T, C), 0.5)                              # P04: dead flatline link
    cur[4, :, 1] = np.roll(cur[4, :, 1], 24)                   # P05: channel lag skew
    cur[5] *= 4.0                                              # P06: loud amplitude surge
    cur[6, :, 0] = -10.0                                       # P07: hard-limit breach pinned flat
    ramp = np.linspace(0.0, 2.2, T)
    cur[7, :, 0] = 0.4 * cur[7, :, 0] + ramp                   # P08: creeping slow drift
    burst = np.sin(5.0 * t)
    cur[8, :, 0] = burst / np.std(burst) * np.std(prev[8, :, 0])  # P09: silent rhythmic burst
    cur[8, :, 1] = 0.8 * cur[8, :, 0]
    cur[15, 64, 0] += 15.0                                     # P16: healthy 1-tick glitch (MUST NOT surge!)

    res = diagnose_windows(prev, cur, hard_bounds={0: (-5.0, 50.0)}, top_k=10)
    diags = {r["primary"]: r["diagnosis"] for r in res["all_primaries"]}
    checks = [
        (diags[1] == "FROZEN_STUCK_FEED", f"P01 expected FROZEN_STUCK_FEED, got {diags[1]}"),
        (diags[2] == "POLARITY_INVERSION", f"P02 expected POLARITY_INVERSION, got {diags[2]}"),
        (diags[3] == "REVERSED_REPLAY_ORDER", f"P03 expected REVERSED_REPLAY_ORDER, got {diags[3]}"),
        (diags[4] == "DEAD_OR_DROPPED_LINK", f"P04 expected DEAD_OR_DROPPED_LINK, got {diags[4]}"),
        (diags[5] == "CHANNEL_LAG_SKEW", f"P05 expected CHANNEL_LAG_SKEW, got {diags[5]}"),
        (diags[6] in ("LOUD_AMPLITUDE_SURGE", "ACTIVE_STRUCTURAL_OUTAGE"), f"P06 expected surge, got {diags[6]}"),
        (diags[7] == "CRITICAL_HARD_LIMIT_BREACH", f"P07 expected CRITICAL_HARD_LIMIT_BREACH, got {diags[7]}"),
        (diags[8] == "CREEPING_SLOW_DRIFT", f"P08 expected CREEPING_SLOW_DRIFT, got {diags[8]}"),
        (diags[9] == "SILENT_RHYTHMIC_BURST", f"P09 expected SILENT_RHYTHMIC_BURST, got {diags[9]}"),
        ("SURGE" not in diags[16], f"P16 healthy 1-tick glitch falsely triggered {diags[16]}"),
    ]

    stream = EscapementStream(n_primaries=N, n_channels=C, window_len=T, hard_bounds={0: (-5.0, 50.0)})
    stream.fit_baseline(prev)
    last_out = None
    for k in range(T):
        last_out = stream.step_tick(cur[:, k, :], evaluate=(k == T - 1))
    checks.append((last_out is not None and last_out["all_primaries"][0]["primary"] == 7, "Streaming hard-limit check failed"))

    # 12th check: FastMultiGearStream catches calm-calibrated 16-tick dead flatline in <= 18 ticks
    fg = FastMultiGearStream(n_primaries=2, n_channels=2, w_fast=16, w_mid=32)
    fg.fit_baseline(prev[:2])
    flat_tick = None
    for k in range(24):
        samp = np.array([[0.5, 0.5], cur[10, k]], dtype=np.float64)
        out_fg = fg.step_tick(samp)
        if any(a["primary"] == 1 and "GEAR0_MICRO_FLATLINE" in a["gears"] for a in out_fg["alerts"]):
            flat_tick = k
            break
    checks.append((flat_tick is not None and flat_tick <= 18, f"FastMultiGearStream flatline took {flat_tick} ticks"))

    # 13th check: FastMultiGearStream catches exact replay lock in <= 28 ticks
    fg2 = FastMultiGearStream(n_primaries=2, n_channels=2, w_fast=16, w_sym=24, w_mid=32)
    fg2.fit_baseline(prev[:2])
    sym_tick = None
    for k in range(32):
        samp = np.array([prev[0, k], cur[10, k]], dtype=np.float64)
        out_fg2 = fg2.step_tick(samp)
        if any(a["primary"] == 1 and "GEAR1_REPLAY_LOCK" in a["gears"] for a in out_fg2["alerts"]):
            sym_tick = k
            break
    checks.append((sym_tick is not None and sym_tick <= 28, f"FastMultiGearStream replay lock took {sym_tick} ticks"))

    # 14th check: Gear P catches Pure Critical Slowing Down AHEAD of tipping jump (t < 140)
    rng_p = np.random.default_rng(777)
    Tc_p, Tl_p = 256, 140
    Xp = np.zeros((2, Tc_p + Tl_p, 2))
    tv = (0.50 ** 2) / (1.0 - 0.35 ** 2)
    for i_u in range(2):
        for t_u in range(1, Tc_p + Tl_p):
            if i_u == 0 and t_u >= Tc_p:
                phi_t = 0.35 + 0.59 * ((t_u - Tc_p) / float(Tl_p))
            else:
                phi_t = 0.35
            sig_t = np.sqrt(tv * (1.0 - phi_t ** 2))
            e0 = rng_p.normal(0, sig_t)
            e1 = 0.80 * e0 + 0.60 * rng_p.normal(0, sig_t)
            Xp[i_u, t_u, 0] = phi_t * Xp[i_u, t_u - 1, 0] + e0
            Xp[i_u, t_u, 1] = phi_t * Xp[i_u, t_u - 1, 1] + e1
    fg_p = FastMultiGearStream(n_primaries=2, n_channels=2)
    fg_p.fit_baseline(Xp[:, :Tc_p, :])
    csd_tick = None
    for k in range(Tl_p):
        out_p = fg_p.step_tick(Xp[:, Tc_p + k, :])
        if any(w["primary"] == 1 and "PRE_CRITICAL_SLOWING" in w["precursors"] for w in out_p["early_warnings"]):
            csd_tick = k
            break
    checks.append((csd_tick is not None and csd_tick < 120, f"Gear P Critical Slowing failed (tick={csd_tick})"))

    # 15th check: Gear P catches Progressive Coherence Erosion AHEAD of disconnect (t < 140)
    Xc = np.zeros((2, Tc_p + Tl_p, 2))
    for i_u in range(2):
        for t_u in range(1, Tc_p + Tl_p):
            e0 = rng_p.normal(0, 0.35)
            e1 = 0.85 * e0 + np.sqrt(1 - 0.85 ** 2) * rng_p.normal(0, 0.35)
            Xc[i_u, t_u, 0] = 0.55 * Xc[i_u, t_u - 1, 0] + e0
            Xc[i_u, t_u, 1] = 0.55 * Xc[i_u, t_u - 1, 1] + e1
            if i_u == 0 and t_u >= Tc_p + 20:
                prog = (t_u - Tc_p - 20) / float(Tl_p - 20)
                Xc[i_u, t_u, 1] = (1.0 - prog) * Xc[i_u, t_u, 1] + np.sqrt(max(0.0, 1.0 - (1.0 - prog) ** 2)) * (0.55 * Xc[i_u, t_u - 1, 1] + rng_p.normal(0, 0.35))
    fg_c = FastMultiGearStream(n_primaries=2, n_channels=2)
    fg_c.fit_baseline(Xc[:, :Tc_p, :])
    coh_tick = None
    for k in range(Tl_p):
        out_c = fg_c.step_tick(Xc[:, Tc_p + k, :])
        if any(w["primary"] == 1 and "PRE_COHERENCE_EROSION" in w["precursors"] for w in out_c["early_warnings"]):
            coh_tick = k
            break
    checks.append((coh_tick is not None and coh_tick <= 125, f"Gear P Coherence Erosion failed (tick={coh_tick})"))

    # 16th check: EscapementSwarm runs 1,000 streams x 5 gears (5,000 Escapements) cleanly
    sw = EscapementSwarm(n_streams=1000, n_channels=2)
    sw.fit_baseline(rng_p.normal(0, 1, (1000, 64, 2)))
    sw_out = sw.step_tick(rng_p.normal(0, 1, (1000, 2)))
    checks.append((sw_out["total_escapements"] == 5000 and sw_out["hit_matrix"].shape == (1000, 5), "EscapementSwarm 5,000-unit check failed"))

    # 17th check: EscapementSwarm v4.3.0 orthogonal float32 + conditional adapt_alpha + telemetry
    sw_o = EscapementSwarm(n_streams=500, n_channels=2, orthogonal=True, dtype=np.float32, adapt_alpha=0.005)
    sw_o.fit_baseline(rng_p.normal(0, 1, (500, 64, 2)), chunk_size=200)
    sw_o_out = sw_o.step_tick(rng_p.normal(0, 1, (500, 2)))
    tel = sw_o.telemetry()
    checks.append((
        sw_o_out["total_escapements"] == 2500
        and sw_o.g_csd.dtype == np.float32
        and tel["ticks_run"] == 1
        and "spec_jerk" in tel["per_gear_rate"],
        "EscapementSwarm v4.3.0 orthogonal/float32/telemetry check failed",
    ))

    # 18th check: HorologCouncil v5.0.0 (5 Divisional Horolog Generals over raw-innovation packets)
    N_hc, K_hc = 200, 4
    c_hc = rng_p.normal(0, 1, (N_hc, 32, 2)).astype(np.float32)
    c_hc[:, :, 1] = 0.8 * c_hc[:, :, 0] + 0.6 * c_hc[:, :, 1]
    t_hc = rng_p.normal(0, 1, (64, N_hc, 2)).astype(np.float32)
    t_hc[:, :, 1] = 0.8 * t_hc[:, :, 0] + 0.6 * t_hc[:, :, 1]
    hc = HorologCouncil(n_streams=N_hc, n_channels=2, n_squads=K_hc, dtype=np.float32)
    hc.fit_baseline(c_hc, t_hc)
    # Feed calm -> verify valid state & structure
    x_calm = rng_p.normal(0, 1, (N_hc, 2)).astype(np.float32)
    x_calm[:, 1] = 0.8 * x_calm[:, 0] + 0.6 * x_calm[:, 1]
    hc_out = hc.step_tick(x_calm)
    # Feed strong fleet cascade -> verify HorologCouncil escalates to WATCH/LOCAL_FAULT/FLEET_CASCADE
    hc_hit = False
    for step_k in range(15):
        x_bad = rng_p.normal(0, 1, (N_hc, 2)).astype(np.float32) * np.float32(1.0 + 0.15 * (step_k + 1))
        x_bad[:, 0] += np.float32(0.4 * (step_k + 1))
        r_bad = hc.step_tick(x_bad)
        if r_bad["command_state"] in ("FLEET_CASCADE", "LOCAL_FAULT", "WATCH"):
            hc_hit = True
            break
    checks.append((
        "command_state" in hc_out and len(hc_out["division_squads"]) == 5 and hc_hit,
        f"HorologCouncil v5.0.0 check failed (state={hc_out.get('command_state')}, hit={hc_hit})",
    ))

    # 19th check: UnifiedEscapement self-sizes cleanly for N=1, prime N=17, and N=250
    u1 = UnifiedEscapement.from_calm(rng_p.normal(0, 1, (1, 64, 2)))
    u1_out = u1.tick(rng_p.normal(0, 1, (1, 2)))
    u17 = UnifiedEscapement.from_calm(rng_p.normal(0, 1, (17, 96, 2)))
    u17_out = u17.tick(rng_p.normal(0, 1, (17, 2)))
    u250 = UnifiedEscapement.from_calm(rng_p.normal(0, 1, (250, 96, 2)))
    u250_out = u250.tick(rng_p.normal(0, 1, (250, 2)))
    checks.append((
        u1_out["mode"] == "direct"
        and u17_out["mode"] == "council"
        and u250_out["mode"] == "council"
        and u17_out["n_streams"] == 17
        and u250_out["n_streams"] == 250,
        f"UnifiedEscapement v5.1.0 check failed ({u1_out['mode']}, {u17_out['mode']}, {u250_out['mode']})",
    ))

    ok = all(c[0] for c in checks)
    print(f"=== HOROLOG ESCAPEMENT v{VERSION} SELFTEST: {'PASS' if ok else 'FAIL'} ({sum(c[0] for c in checks)}/{len(checks)}) ===")
    for passed, msg in checks:
        if not passed:
            print(f"  [FAIL] {msg}")
    return ok


def print_table(res: Dict[str, Any], top_k: int) -> None:
    print(f"\n=== {res['tool'].upper()} v{res['version']} [{res['mode']}] | N={res['n_primaries']} T={res['window_len']} C={res['n_channels']} ===")
    for w in res["warnings"]:
        print(f"  [!] {w}")
    print(f"Flagged: {res['flagged_count']}/{res['n_primaries']} (showing top {top_k}):")
    print(f"  {'Rk':>2s} {'P#':>3s} {'Label':20s} {'Score':>6s} | {'Diagnosis':26s} | Flags")
    for rank, r in enumerate(res["all_primaries"][:top_k], 1):
        fl = ", ".join(r["flags"]) if r["flags"] else "-"
        print(f"  {rank:2d} P{r['primary']:02d} {r['label']:20s} {r['score']:6.2f} | {r['diagnosis']:26s} | {fl}")


def main() -> None:
    p = argparse.ArgumentParser(description="Horolog Escapement — Standalone Signal-Connection Diagnostic Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Run built-in 19-check diagnostic, spike-guard, swarm & council self-test")
    am = sub.add_parser("army", help="Run the unified Horolog Escapement army (UnifiedEscapement)")
    am.add_argument("--demo", action="store_true", help="Run built-in 3-phase showcase (default if no --npz)")
    am.add_argument("--streams", type=int, default=1000, help="Fleet size for --demo (default: 1000)")
    am.add_argument("--npz", type=Path, default=None, help="Optional aligned .npz file (home + live)")

    b = sub.add_parser("diagnose", help="Diagnose an aligned .npz dataset (key 'live' shape [S, N, T, C])")
    b.add_argument("npz", type=Path, help="Path to aligned .npz file")
    b.add_argument("--step", type=int, default=-1, help="Target step index (default: latest)")
    b.add_argument("--labels", type=Path, default=None, help="Optional JSON file with primary labels")
    b.add_argument("--top", type=int, default=8, help="Number of top primaries to display")
    b.add_argument("--json", action="store_true", help="Emit machine-readable JSON for AI agent handoffs")

    a = p.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if run_selftest() else 1)

    if a.cmd == "army":
        if a.npz is not None:
            with np.load(a.npz, allow_pickle=False) as zf:
                home = zf["home"][0]
                live = zf["live"][-1]
            tool = UnifiedEscapement.from_calm(home)
            states: Dict[str, int] = {}
            t0 = time.perf_counter()
            for t_i in range(live.shape[1]):
                r = tool.tick(live[:, t_i, :])
                st = r["command_state"]
                states[st] = states.get(st, 0) + 1
            el_ms = (time.perf_counter() - t0) * 1000.0
            print(f"=== UNIFIED ESCAPEMENT v{VERSION} [{tool.mode.upper()}] | N={tool.N_raw} squads={tool.K} | {live.shape[1]} ticks in {el_ms:.1f} ms ===")
            print(f"  Command state distribution: {states}")
            sys.exit(0)
        N_d = max(1, int(a.streams))
        rng_d = np.random.default_rng(312)
        calm_d = rng_d.standard_normal((N_d, 160, 2), dtype=np.float32)
        calm_d[:, :, 1] = 0.8 * calm_d[:, :, 0] + 0.6 * calm_d[:, :, 1]
        t0 = time.perf_counter()
        tool = UnifiedEscapement.from_calm(calm_d)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        print(f"=== UNIFIED ESCAPEMENT v{VERSION} DEMO [{tool.mode.upper()}] | N={N_d:,} squads={tool.K} | fit={fit_ms:.1f} ms ===")
        t1 = time.perf_counter()
        n_ticks = 60
        for t_i in range(n_ticks):
            x_d = rng_d.standard_normal((N_d, 2), dtype=np.float32)
            x_d[:, 1] = 0.8 * x_d[:, 0] + 0.6 * x_d[:, 1]
            if t_i < 20:
                spk = rng_d.random(N_d) < 0.015
                ns = int(spk.sum())
                if ns:
                    x_d[spk, 0] += (rng_d.choice([-1.0, 1.0], ns) * rng_d.uniform(5.0, 9.0, ns)).astype(np.float32)
                ph = "SPIKES  "
            elif t_i < 40:
                n_sab = max(1, min(N_d, max(1, tool.N_pad // tool.K) // 5))
                x_d[:n_sab, 0] += np.float32(3.0)
                x_d[:n_sab, 1] -= np.float32(2.5)
                ph = "SABOTAGE"
            else:
                k = t_i - 39
                x_d *= np.float32(1.0 + 0.03 * k)
                x_d[:, 0] += np.float32(0.09 * k)
                ph = "CASCADE "
            r = tool.tick(x_d)
            if t_i in (10, 19, 25, 39, 43, 50, 59):
                print(f"  t={t_i:>2} [{ph}] | state={r['command_state']:13s} | soldiers={r['soldier_flagged']:>5}/{N_d} | squads={r['flagged_squads'][:6]}")
        el_ms = (time.perf_counter() - t1) * 1000.0
        print(f"  Done: {n_ticks} ticks in {el_ms:.1f} ms ({el_ms/n_ticks:.2f} ms/tick)")
        sys.exit(0)

    with np.load(a.npz, allow_pickle=False) as zf:
        live = zf["live"]
    s_idx = a.step if a.step >= 0 else (live.shape[0] - 1)
    if s_idx < 1 or s_idx >= live.shape[0]:
        raise ValueError(f"Invalid --step {s_idx} for dataset with {live.shape[0]} steps.")

    lbls = None
    if a.labels and a.labels.exists():
        raw = json.loads(a.labels.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            lbls = [str(x["service"] if isinstance(x, dict) and "service" in x else (x["station"] if isinstance(x, dict) and "station" in x else x)) for x in raw]
        elif isinstance(raw, dict):
            for key in ("cities", "labels"):
                if key in raw:
                    lbls = raw[key]
            if lbls is None and "services" in raw:
                lbls = [s["service"] for s in raw["services"]]
            elif lbls is None and "stations" in raw:
                lbls = [s["station"] for s in raw["stations"]]

    n_use = len(lbls) if lbls else live.shape[1]
    res = diagnose_windows(live[s_idx - 1, :n_use], live[s_idx, :n_use], labels=lbls, top_k=a.top)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print_table(res, a.top)


if __name__ == "__main__":
    main()
