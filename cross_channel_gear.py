"""
Horolog Escapement — CrossChannelGear v1.0.0 (Regularized EMA-Mahalanobis Specialist).
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

Built to solve multivariate industrial/sensor-array failures where univariate clipped CUSUM
(`z_cap`) saturates on large step jumps or misses pure cross-channel correlation breaks
(e.g., SKAB pump/valve failures, pressure-vs-flow decoupling).

Pure-math design:
  - Standardizes each channel strictly on calm calibration (`mu`, `MAD`/`std` robust floor).
  - Fits ridge-regularized inverse covariance `icov = (cov + reg * I)^-1` once in `fit()`.
  - Streams in O(C^2) per tick with causal EMA smoothing and ZERO `z_cap` clipping on `score`,
    preserving sharp ranking (AUC) on extreme step faults AND catching pure coupling breaks
    even when every individual sensor stays inside its marginal +/-3σ band.
  - Hardened NaN/Inf shielding: finite per-channel state, full-tick blanking when >50% NaN.
"""
from __future__ import annotations
from typing import Any, Dict
import numpy as np

VERSION = "1.0.0"


class CrossChannelGear:
    """Pure-math O(C^2) regularized EMA-Mahalanobis anomaly & coupling-break gear."""

    def __init__(
        self,
        n_channels: int,
        reg: float = 0.05,
        ema_alpha: float = 0.15,
        th_pct: float = 99.5,
        th_mult: float = 1.75,
        use_mad: bool = False,
        sd_floor: float = 1e-6,
    ):
        self.C = int(n_channels)
        self.reg = float(reg)
        self.ema_alpha = float(ema_alpha)
        self.th_pct = float(th_pct)
        self.th_mult = float(th_mult)
        self.use_mad = bool(use_mad)
        self.sd_floor = float(sd_floor)
        self._ready = False

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd

    def fit(self, calm: np.ndarray) -> "CrossChannelGear":
        a = np.asarray(calm, dtype=np.float64).reshape(self.C, -1)
        T = a.shape[1]
        if T < max(10, self.C + 2):
            raise ValueError(f"Need T >= {max(10, self.C + 2)} calm ticks for {self.C} channels, got {T}")

        with np.errstate(all="ignore"):
            if self.use_mad:
                mu = np.nanmedian(a, axis=1)
                sd = np.nanmedian(np.abs(a - mu[:, None]), axis=1) * 1.4826
            else:
                mu = np.nanmean(a, axis=1)
                sd = np.nanstd(a, axis=1)

        self.mu = np.where(np.isfinite(mu), mu, 0.0)
        self.sd = np.where(np.isfinite(sd) & (sd > self.sd_floor), sd, max(self.sd_floor, 1e-4))

        # Impute NaNs with calm center strictly for covariance estimation
        ok = np.isfinite(a)
        a_clean = np.where(ok, a, self.mu[:, None])
        z = (a_clean - self.mu[:, None]) / self.sd[:, None]
        # Replace any degenerate huge outliers in covariance only when calm has NaN gaps
        cov = (z @ z.T) / max(1, T - 1)
        cov = 0.5 * (cov + cov.T) + self.reg * np.eye(self.C, dtype=np.float64)
        self.icov = np.linalg.inv(cov)

        # Replay calm ticks causally to calibrate EMA-Mahalanobis alarm threshold
        ema = 0.0
        hist = np.empty(T, dtype=np.float64)
        for t in range(T):
            xr = a[:, t]
            fin = np.isfinite(xr)
            if float(fin.mean()) < 0.5:
                hist[t] = ema
                continue
            xc = np.where(fin, xr, self.mu)
            zt = self._standardize(xc)
            m = float(np.sqrt(max(0.0, float(zt @ (self.icov @ zt)))))
            ema = (1.0 - self.ema_alpha) * ema + self.ema_alpha * m
            hist[t] = ema

        self.ema = 0.0
        self.last_ok = self.mu.copy()
        w0 = min(15, T // 4)
        ref = float(np.percentile(hist[w0:], self.th_pct))
        self.th = max(ref * self.th_mult, 1.0)
        self.calm_med = float(np.median(hist[w0:]))
        self._ready = True
        return self

    def step(self, x: np.ndarray) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        xr = np.asarray(x, dtype=np.float64).reshape(self.C)
        fin = np.isfinite(xr)
        bad_frac = 1.0 - float(fin.mean())
        if bad_frac > 0.5:
            # Majority outage: hold state safely, do not fire false alarms
            return {
                "raw_mah": 0.0,
                "score": float(self.ema),
                "alarm": False,
                "degraded": True,
                "max_z": 0.0,
            }

        xc = np.where(fin, xr, self.last_ok)
        self.last_ok = np.where(fin, xr, self.last_ok)
        zt = self._standardize(xc)
        raw_mah = float(np.sqrt(max(0.0, float(zt @ (self.icov @ zt)))))
        self.ema = (1.0 - self.ema_alpha) * self.ema + self.ema_alpha * raw_mah
        return {
            "raw_mah": raw_mah,
            "score": float(self.ema),
            "alarm": bool(self.ema >= self.th),
            "degraded": bool(bad_frac > 0.0),
            "max_z": float(np.max(np.abs(zt))),
        }

    def score_batch(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Convenience streaming batch runner over shape (C, T)."""
        a = np.asarray(X, dtype=np.float64).reshape(self.C, -1)
        T = a.shape[1]
        raw = np.empty(T, dtype=np.float64)
        sc = np.empty(T, dtype=np.float64)
        al = np.empty(T, dtype=bool)
        for t in range(T):
            o = self.step(a[:, t])
            raw[t] = o["raw_mah"]
            sc[t] = o["score"]
            al[t] = o["alarm"]
        return {"raw_mah": raw, "score": sc, "alarm": al}
