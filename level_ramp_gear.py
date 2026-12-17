"""
Horolog Escapement — LevelRampGear v1.0.2 (Ceiling-Safe Monotonic Step & Flash-Flood Specialist).
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

Completes the 3-Gear Horolog Escapement architecture:
  1. TsunamiBandpassGear v8.2.0 — oscillatory wave packets (tsunamis, swells, seismic swarms)
  2. CompoundFloodGear   v1.1.0 — bounded nonlinear coupled boundaries (tide x river runoff)
  3. LevelRampGear       v1.0.2 — monotonic step drifts & flash-flood ramps (PM2.5 sensor drift,
                                  15-min inland river crests, co-seismic permanent datum steps)

Pure-math O(1) design:
  - Exact 5-sample median ring buffer (med5): kills length <= 2 spikes completely.
  - Exact NaN-recovery rearm + 4-tick blanking: kills post-outage jump false alarms.
  - Dual-channel CUSUM:
      * Level-excess channel (z_lvl): |xm - med| / sd  (or one-sided + for flood mode)
      * Velocity channel     (z_vel): |xm - xm_lag| / (scale * d_sd)
  - v1.0.2 adds geometric-series ceiling guard (`c_ceil`, `blind_mask`, optional `max_th_frac`)
    so `auto_threshold=True` can never silently blind a stream.

Known scope boundary: tuned for high-rate flash ramps (15-min rivers, hourly PM2.5 drift).
Not recommended without seasonal detrending on daily seasonal mainstem rivers (e.g., Ohio River
at Louisville, 2021-2024: 6/9 caught at 1.82% calm FP with 3-4 day median-filter lag).
"""
from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np

VERSION = "1.0.2"


class LevelRampGear:
    """Pure-math O(1) monotonic step-drift and flash-flood ramp detector."""

    def __init__(
        self,
        n_streams: int,
        mode: str = "twosided",  # "twosided" (sensor drift/step) | "positive" (flash flood)
        k_slack: float = 3.8,
        h_cusum: float = 20.0,
        decay: float = 0.90,
        z_cap: float = 6.0,
        vel_weight: float = 0.4,
        vel_lag: int = 5,
        sd_floor: float = 1e-3,
        auto_threshold: bool = False,
        max_th_frac: Optional[float] = None,
    ):
        self.N = int(n_streams)
        if mode not in ("twosided", "positive"):
            raise ValueError(f"mode must be 'twosided' or 'positive', got {mode}")
        self.mode = mode
        self.k_slack = np.float32(k_slack)
        self.h_cusum = np.float32(h_cusum)
        self.decay = np.float32(decay)
        self.z_cap = np.float32(z_cap)
        self.c_ceil = np.float32((float(z_cap) - float(k_slack)) / max(1e-6, 1.0 - float(decay)))
        self.vel_weight = np.float32(vel_weight)
        self.vel_lag = max(1, int(vel_lag))
        self.sd_floor = np.float32(sd_floor)
        self.auto_threshold = bool(auto_threshold)
        self.max_th_frac = None if max_th_frac is None else np.float32(max_th_frac)
        self._ready = False

    @staticmethod
    def _med5(ring: np.ndarray) -> np.ndarray:
        return np.partition(ring, 2, axis=1)[:, 2]

    def fit(self, calm: np.ndarray) -> "LevelRampGear":
        a = np.asarray(calm, dtype=np.float32).reshape(self.N, -1)
        T = a.shape[1]
        if T < 30:
            raise ValueError(f"Need T >= 30 calm ticks, got {T}")

        with np.errstate(all="ignore"):
            med = np.nanmedian(a, axis=1)
            mad = np.nanmedian(np.abs(a - med[:, None]), axis=1) * np.float32(1.4826)
            diff_a = np.diff(a, axis=1)
            dmad = np.nanmedian(np.abs(diff_a - np.nanmedian(diff_a, axis=1, keepdims=True)), axis=1) * np.float32(1.4826)
        self.med = np.where(np.isfinite(med), med, np.float32(0.0)).astype(np.float32)
        self.sd = np.maximum(np.where(np.isfinite(mad), mad, self.sd_floor), self.sd_floor).astype(np.float32)
        self.dsd = np.maximum(np.where(np.isfinite(dmad), dmad, self.sd_floor * np.float32(0.2)), self.sd_floor * np.float32(0.2)).astype(np.float32)

        f0 = np.where(np.isfinite(a[:, 0]), a[:, 0], self.med)
        ring = np.repeat(f0[:, None], 5, axis=1).astype(np.float32)
        lag_buf = np.repeat(f0[:, None], self.vel_lag, axis=1).astype(np.float32)
        was_nan = ~np.isfinite(a[:, 0])
        gb = np.where(was_nan, np.int16(4), np.int16(0))
        r_idx = 0
        l_idx = 0

        ct = np.zeros(self.N, dtype=np.float32)
        cm = np.zeros(self.N, dtype=np.float32)
        for t in range(T):
            xr = a[:, t]
            ok = np.isfinite(xr)
            re = ok & was_nan
            if np.any(re):
                ring[re, :] = xr[re, None]
                lag_buf[re, :] = xr[re, None]
                gb[re] = np.int16(4)
            if np.any(ok):
                ring[ok, r_idx] = xr[ok]
            r_idx = (r_idx + 1) % 5
            xm = self._med5(ring)
            x_old = lag_buf[:, l_idx]
            if np.any(ok):
                lag_buf[ok, l_idx] = xm[ok]
            l_idx = (l_idx + 1) % self.vel_lag
            skip = (~ok) | (gb > 0)
            gb = np.where(ok & (gb > 0), gb - np.int16(1), gb)
            was_nan = ~ok

            if self.mode == "positive":
                zl = np.maximum(np.float32(0.0), (xm - self.med) / self.sd)
                zv = np.maximum(np.float32(0.0), (xm - x_old) / (np.sqrt(np.float32(self.vel_lag)) * self.dsd))
            else:
                zl = np.abs(xm - self.med) / self.sd
                zv = np.abs(xm - x_old) / (np.sqrt(np.float32(self.vel_lag)) * self.dsd)
            z = np.clip(zl + self.vel_weight * zv, np.float32(0.0), self.z_cap)
            z = np.where(skip, np.float32(0.0), z)
            ct = np.maximum(np.float32(0.0), self.decay * ct + z - self.k_slack)
            cm = np.maximum(cm, ct)

        self.ring = ring
        self.r_idx = r_idx
        self.lag_buf = lag_buf
        self.l_idx = l_idx
        self.was_nan = was_nan
        self.gb = gb
        self.cusum = np.zeros(self.N, dtype=np.float32)

        th_raw = np.maximum(self.h_cusum, np.float32(1.40) * cm) if self.auto_threshold else np.full(self.N, self.h_cusum, dtype=np.float32)
        self.th_raw = th_raw.copy()
        if self.max_th_frac is not None:
            th_cap = self.max_th_frac * self.c_ceil
            self.th = np.minimum(th_raw, th_cap).astype(np.float32)
            self.clamped_mask = th_raw > th_cap
        else:
            self.th = th_raw
            self.clamped_mask = np.zeros(self.N, dtype=bool)
        self.blind_mask = self.th > (np.float32(0.90) * self.c_ceil)
        self._ready = True
        return self

    def step(self, x: np.ndarray) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        xr = np.asarray(x, dtype=np.float32).reshape(self.N)
        ok = np.isfinite(xr)
        re = ok & self.was_nan
        if np.any(re):
            self.ring[re, :] = xr[re, None]
            self.lag_buf[re, :] = xr[re, None]
            self.cusum[re] = np.float32(0.0)
            self.gb[re] = np.int16(4)
        if np.any(ok):
            self.ring[ok, self.r_idx] = xr[ok]
        self.r_idx = (self.r_idx + 1) % 5
        xm = self._med5(self.ring)
        x_old = self.lag_buf[:, self.l_idx]
        if np.any(ok):
            self.lag_buf[ok, self.l_idx] = xm[ok]
        self.l_idx = (self.l_idx + 1) % self.vel_lag

        skip = (~ok) | (self.gb > 0)
        self.gb = np.where(ok & (self.gb > 0), self.gb - np.int16(1), self.gb)
        self.was_nan = ~ok

        if self.mode == "positive":
            zl = np.maximum(np.float32(0.0), (xm - self.med) / self.sd)
            zv = np.maximum(np.float32(0.0), (xm - x_old) / (np.sqrt(np.float32(self.vel_lag)) * self.dsd))
        else:
            zl = np.abs(xm - self.med) / self.sd
            zv = np.abs(xm - x_old) / (np.sqrt(np.float32(self.vel_lag)) * self.dsd)

        z = np.clip(zl + self.vel_weight * zv, np.float32(0.0), self.z_cap)
        z = np.where(skip, np.float32(0.0), z)
        self.cusum = np.maximum(np.float32(0.0), self.decay * self.cusum + z - self.k_slack)
        alarm = self.cusum >= self.th
        return {
            "xm": xm,
            "z": z,
            "cusum": self.cusum.copy(),
            "alarm": alarm,
            "alarm_count": int(alarm.sum()),
            "blind_count": int(self.blind_mask.sum()),
        }
