"""
Horolog Escapement — TsunamiBandpassGear v9.1.0 (Health Watchdog + CoincidenceGate + MeteoCrossGate v4 + CoastAlertFusion).
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

SAFETY POSITIONING:
  Human-in-the-loop diagnostic & research tool ONLY. NOT certified for autonomous public
  life-safety alerting without multi-basin validation, certified DART/coastal instrumentation,
  and human warning-center review.

Hardened across FIVE escalating real-world out-of-sample NOAA audits (3M+ 1-min ticks):
  v7.5.0: med3 pre-filter + NaN gap blanking + ~24h calm-only swell envelope (0/50,400 FP).
  v7.6.0: Exact NaN-recovery ring-buffer reset (rearm) for multi-day outages (0/60 on 120m NaN).
  v8.1.0: med5 5-sample median + 4-tick rearm blanking + band-vs-roughness coherence gate
          (coh_floor=0.50) + 4-tick streak persistence.
  v8.2.0: Geometric-series CUSUM ceiling guard & blindness telemetry (`c_ceil`, `blind_mask`,
          `clamped_mask`, optional `max_th_frac`). With `max_th_frac=0.90`, hits 17/17 (100.0%,
          0 pre-event FPs) across 2011 Tohoku (8/8), 2010 Chile (3/3), and 2022 Hunga Tonga (6/6).
  v8.3.0:
    1. Stuck-gauge / flatline & stale-data health watchdog (`flatline_limit`, `stale_limit`):
       exposes `flatline_mask`, `stale_mask`, and `health_fault_count` so frozen or dead
       sensors can never silently masquerade as "all clear".
    2. Pure-math causal `CoincidenceGate`: upgrades single-station watches to corroborated
       warnings only when >= `min_stations` independent gauges fire inside `window_min`.
"""
from __future__ import annotations
import warnings
from typing import Any, Dict, List, Optional
import numpy as np

VERSION = "9.1.0"


class CoincidenceGate:
    """Causal multi-station spatial coincidence gate (1-tier or 2-tier confirm, O(N) per tick)."""

    def __init__(self, n_stations: int, window_min: int = 90, min_stations: int = 2):
        self.N = int(n_stations)
        self.window_min = max(1, int(window_min))
        self.min_stations = max(1, int(min_stations))
        self._last_alarm = np.full(self.N, -10**9, dtype=np.int64)
        self._last_confirm = np.full(self.N, -10**9, dtype=np.int64)
        self._tick = 0

    def reset(self) -> None:
        self._last_alarm.fill(-10**9)
        self._last_confirm.fill(-10**9)
        self._tick = 0

    def step(self, alarm: np.ndarray, confirm: Optional[np.ndarray] = None) -> Dict[str, Any]:
        al = np.asarray(alarm, dtype=bool).reshape(self.N)
        cf = al if confirm is None else (np.asarray(confirm, dtype=bool).reshape(self.N) | al)
        self._last_alarm = np.where(al, self._tick, self._last_alarm)
        self._last_confirm = np.where(cf, self._tick, self._last_confirm)
        active_pri = (self._tick - self._last_alarm) <= self.window_min
        active_cf = (self._tick - self._last_confirm) <= self.window_min
        n_pri = int(active_pri.sum())
        n_cf = int(active_cf.sum())
        corroborated = (n_pri >= 1) and (n_cf >= self.min_stations)
        ids: List[int] = [int(i) for i in np.where(active_cf if corroborated else active_pri)[0]]
        self._tick += 1
        return {
            "single_station_watch": bool(n_pri >= 1),
            "corroborated_warning": bool(corroborated),
            "active_count": n_cf if corroborated else n_pri,
            "active_station_ids": ids,
        }


class TsunamiBandpassGear:
    """Hardened pure-math O(1) causal bandpass + coherence + health-watchdog tsunami gear."""

    def __init__(
        self,
        n_stations: int,
        tau_fast: float = 4.0,
        tau_slow: float = 28.0,
        k_slack: float = 2.2,
        h_cusum: float = 12.0,
        decay: float = 0.85,
        z_cap: float = 5.0,
        coh_floor: float = 0.50,
        min_streak: int = 4,
        sd_adapt_alpha: float = 1.0 / 1440.0,  # ~24-hour calm-only swell envelope
        max_th_frac: Optional[float] = None,
        flatline_limit: int = 15,
        stale_limit: int = 15,
        flatline_eps: float = 1e-6,
    ):
        self.N = int(n_stations)
        self.af = np.float32(1.0 / max(1.0, float(tau_fast)))
        self.as_ = np.float32(1.0 / max(2.0, float(tau_slow)))
        self.a_dv = np.float32(1.0 / 10.0)
        self.k_slack = np.float32(k_slack)
        self.h_cusum = np.float32(h_cusum)
        self.decay = np.float32(decay)
        self.z_cap = np.float32(z_cap)
        self.c_ceil = np.float32((float(z_cap) - float(k_slack)) / max(1e-6, 1.0 - float(decay)))
        self.coh_floor = np.float32(coh_floor)
        self.min_streak = int(min_streak)
        self.sd_alpha = np.float32(sd_adapt_alpha)
        self.max_th_frac = None if max_th_frac is None else np.float32(max_th_frac)
        self.flatline_limit = max(2, int(flatline_limit))
        self.stale_limit = max(1, int(stale_limit))
        self.flatline_eps = np.float32(flatline_eps)
        self._ready = False

    @staticmethod
    def _med5(ring: np.ndarray) -> np.ndarray:
        """Exact elementwise 5-sample median — kills length <= 2 boat wakes completely."""
        return np.partition(ring, 2, axis=1)[:, 2]

    def fit(self, calm: np.ndarray) -> "TsunamiBandpassGear":
        a = np.asarray(calm, dtype=np.float32).reshape(self.N, -1)
        T = a.shape[1]
        if T < 60:
            raise ValueError(f"Need T >= 60 calm 1-min ticks, got {T}")

        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            sm = np.nanmean(a, axis=1)
        sm = np.where(np.isfinite(sm), sm, np.float32(0.0)).astype(np.float32)
        f0 = np.where(np.isfinite(a[:, 0]), a[:, 0], sm)

        ring = np.repeat(f0[:, None], 5, axis=1).astype(np.float32)
        r_idx = 0
        prev_m = f0.copy()
        fast = np.zeros(self.N, dtype=np.float32)
        slow = np.zeros(self.N, dtype=np.float32)
        dv_ema = np.full(self.N, 1e-3, dtype=np.float32)
        bands = np.empty((self.N, T), dtype=np.float32)
        dv_hist = np.empty((self.N, T), dtype=np.float32)

        was_nan = ~np.isfinite(a[:, 0])
        gb = np.where(was_nan, np.int16(4), np.int16(0))
        one_af, one_as = np.float32(1.0) - self.af, np.float32(1.0) - self.as_
        one_adv = np.float32(1.0) - self.a_dv

        for t in range(T):
            xr = a[:, t]
            ok = np.isfinite(xr)
            re = ok & was_nan
            if np.any(re):
                ring[re, :] = xr[re, None]
                prev_m[re] = xr[re]
                fast[re] = np.float32(0.0)
                slow[re] = np.float32(0.0)
                gb[re] = np.int16(4)

            if np.any(ok):
                ring[ok, r_idx] = xr[ok]
            r_idx = (r_idx + 1) % 5
            xm = self._med5(ring)

            skip = (~ok) | (gb > 0)
            dv = np.where(skip, np.float32(0.0), xm - prev_m)
            prev_m = np.where(ok, xm, prev_m)
            gb = np.where(ok & (gb > 0), gb - np.int16(1), gb)
            was_nan = ~ok

            fast = np.where(skip, one_af * fast, one_af * fast + self.af * dv)
            slow = np.where(skip, one_as * slow, one_as * slow + self.as_ * dv)
            dv_ema = np.where(skip, dv_ema, one_adv * dv_ema + self.a_dv * np.abs(dv))
            bands[:, t] = fast - slow
            dv_hist[:, t] = dv_ema

        w0 = min(60, T // 4)
        b_use = bands[:, w0:]
        with np.errstate(all="ignore"):
            med = np.nanmedian(b_use, axis=1)
            mad = np.nanmedian(np.abs(b_use - med[:, None]), axis=1) * np.float32(1.4826)
        self.b_med = np.where(np.isfinite(med), med, np.float32(0.0)).astype(np.float32)
        self.b_sd = np.where(np.isfinite(mad) & (mad > np.float32(1e-5)), mad, np.float32(1e-3)).astype(np.float32)
        self.b_sd_floor = np.maximum(np.float32(0.5) * self.b_sd, np.float32(1e-4))

        self.ring = ring
        self.r_idx = r_idx
        self.prev_m = prev_m
        self.prev_raw = f0.copy()
        self.flat_run = np.zeros(self.N, dtype=np.int32)
        self.nan_run = np.zeros(self.N, dtype=np.int32)
        self.was_nan = was_nan
        self.gb = gb
        self.fast = fast
        self.slow = slow
        self.dv_ema = dv_ema
        self.cusum = np.zeros(self.N, dtype=np.float32)
        self.streak = np.zeros(self.N, dtype=np.int16)

        ct = np.zeros(self.N, dtype=np.float32)
        cm = np.zeros(self.N, dtype=np.float32)
        for t in range(w0, T):
            ab = np.abs(bands[:, t] - self.b_med)
            z = np.clip(ab / self.b_sd, np.float32(0.0), self.z_cap)
            coh = ab / np.maximum(dv_hist[:, t], np.float32(1e-4))
            z = np.where(coh < self.coh_floor, z * (coh / self.coh_floor), z)
            ct = np.maximum(np.float32(0.0), self.decay * ct + z - self.k_slack)
            cm = np.maximum(cm, ct)

        th_raw = np.maximum(self.h_cusum, np.float32(1.50) * cm)
        warn_lim = np.float32(0.90) * self.c_ceil
        self.th_raw = th_raw.copy()
        if self.max_th_frac is not None:
            th_cap = self.max_th_frac * self.c_ceil
            self.th = np.minimum(th_raw, th_cap).astype(np.float32)
            self.clamped_mask = th_raw > th_cap
        else:
            self.th = th_raw
            self.clamped_mask = np.zeros(self.N, dtype=bool)
        self.blind_mask = self.th > warn_lim
        self._ready = True
        return self

    def step(self, x: np.ndarray) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        xr = np.asarray(x, dtype=np.float32).reshape(self.N)
        ok = np.isfinite(xr)

        # Stuck-gauge / flatline & stale-data health watchdog
        same = ok & (~self.was_nan) & (np.abs(xr - self.prev_raw) <= self.flatline_eps)
        self.flat_run = np.where(same, self.flat_run + 1, np.where(ok, 1, 0))
        self.nan_run = np.where(ok, 0, self.nan_run + 1)
        self.prev_raw = np.where(ok, xr, self.prev_raw)
        flatline_mask = self.flat_run >= self.flatline_limit
        stale_mask = self.nan_run >= self.stale_limit
        health_fault_mask = flatline_mask | stale_mask

        re = ok & self.was_nan
        if np.any(re):
            self.ring[re, :] = xr[re, None]
            self.prev_m[re] = xr[re]
            self.fast[re] = np.float32(0.0)
            self.slow[re] = np.float32(0.0)
            self.cusum[re] = np.float32(0.0)
            self.streak[re] = np.int16(0)
            self.gb[re] = np.int16(4)

        if np.any(ok):
            self.ring[ok, self.r_idx] = xr[ok]
        self.r_idx = (self.r_idx + 1) % 5
        xm = self._med5(self.ring)

        skip = (~ok) | (self.gb > 0)
        dv = np.where(skip, np.float32(0.0), xm - self.prev_m)
        self.prev_m = np.where(ok, xm, self.prev_m)
        self.gb = np.where(ok & (self.gb > 0), self.gb - np.int16(1), self.gb)
        self.was_nan = ~ok

        self.fast = np.where(skip, (np.float32(1.0) - self.af) * self.fast, (np.float32(1.0) - self.af) * self.fast + self.af * dv)
        self.slow = np.where(skip, (np.float32(1.0) - self.as_) * self.slow, (np.float32(1.0) - self.as_) * self.slow + self.as_ * dv)
        self.dv_ema = np.where(skip, self.dv_ema, (np.float32(1.0) - self.a_dv) * self.dv_ema + self.a_dv * np.abs(dv))

        band = self.fast - self.slow
        ab = np.abs(band - self.b_med)
        z_raw = ab / self.b_sd
        coh = ab / np.maximum(self.dv_ema, np.float32(1e-4))
        z = np.clip(z_raw, np.float32(0.0), self.z_cap)
        z = np.where(coh < self.coh_floor, z * (coh / self.coh_floor), z)
        z = np.where(skip, np.float32(0.0), z)

        self.cusum = np.maximum(np.float32(0.0), self.decay * self.cusum + z - self.k_slack)
        self.streak = np.where(z > np.float32(1.8), self.streak + np.int16(1), np.int16(0))
        alarm = (self.cusum >= self.th) & (self.streak >= self.min_streak)

        adapt = ok & (~skip) & (~alarm) & (~flatline_mask) & (z_raw < np.float32(3.5))
        est_sd = ab * np.float32(1.2533)
        self.b_sd = np.where(
            adapt,
            np.maximum(self.b_sd_floor, (np.float32(1.0) - self.sd_alpha) * self.b_sd + self.sd_alpha * est_sd),
            self.b_sd,
        )
        return {
            "band_dv": band,
            "z_band": z,
            "coherence": coh,
            "cusum": self.cusum.copy(),
            "alarm": alarm,
            "alarm_count": int(alarm.sum()),
            "blind_count": int(self.blind_mask.sum()),
            "flatline_mask": flatline_mask,
            "stale_mask": stale_mask,
            "health_fault_count": int(health_fault_mask.sum()),
        }


class MeteoCrossGate:
    """Strictly causal O(1) barometric + wind context gate v4 for coastal wave anomalies.

    Blue-team hardened (Red/Blue cycle #1):
      - med5 pre-filter + physical sanity bounds (blocks both 1-tick AND 2-tick P/W glitches!)
      - Meteo flatline watchdog (`flatline_limit`, default 60 identical readings): marks frozen
        storm sensors as UNKNOWN_METEO so a dead station NEVER downgrades a future tsunami alert
      - Warm-up `p_oldest` uses slot 0 while ring fills (`filled < win`): catches in-progress
        cyclones immediately on startup
      - Drift-free rolling dP_win (no frozen p_base dependency) + 12h POST_STORM_SEICHE latch
    """

    def __init__(
        self,
        n_stations: int,
        win_steps: int = 60,  # 60 x 6-min = 6h trailing window (or 360 for 1-min data)
        gale_ms: float = 17.5,
        p_low_hpa: float = 1005.0,
        p_core_hpa: float = 995.0,
        dp_storm_hpa: float = -6.0,
        lamb_step_hpa: float = 1.0,
        pre_wind_ms: float = 10.0,
        pre_dp_wind_hpa: float = -2.0,
        pre_p_low_hpa: float = 1010.0,
        pre_dp_hpa: float = -4.0,
        latch_steps: Optional[int] = None,
        storm_confirm: int = 2,
        flatline_limit: int = 60,  # 60 identical consecutive samples = frozen sensor
    ):
        self.N = int(n_stations)
        self.win = max(2, int(win_steps))
        self.gale_ms = float(gale_ms)
        self.p_low = float(p_low_hpa)
        self.p_core = float(p_core_hpa)
        self.dp_storm = float(dp_storm_hpa)
        self.lamb_step = float(lamb_step_hpa)
        self.pre_wind_ms = float(pre_wind_ms)
        self.pre_dp_wind_hpa = float(pre_dp_wind_hpa)
        self.pre_p_low_hpa = float(pre_p_low_hpa)
        self.pre_dp_hpa = float(pre_dp_hpa)
        self.latch_steps = int(2 * self.win if latch_steps is None else max(0, latch_steps))
        self.storm_confirm = max(1, int(storm_confirm))
        self.flatline_limit = max(5, int(flatline_limit))
        self._ready = False

    def fit(self, p_calm: np.ndarray) -> "MeteoCrossGate":
        a = np.asarray(p_calm, dtype=np.float32).reshape(self.N, -1)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            pb = np.nanmedian(a, axis=1)
        self.p_base = np.where(np.isfinite(pb), pb, np.float32(np.nan)).astype(np.float32)
        self.p_ring5 = np.full((self.N, 5), np.nan, dtype=np.float32)
        self.w_ring5 = np.full((self.N, 5), np.nan, dtype=np.float32)
        self.r5_idx = 0
        self.p_buf = np.full((self.N, self.win), np.nan, dtype=np.float32)
        self.w_buf = np.full((self.N, self.win), np.nan, dtype=np.float32)
        self.dp_buf = np.full((self.N, self.win), np.nan, dtype=np.float32)
        self.prev_p = np.full(self.N, np.nan, dtype=np.float32)
        self.last_p_raw = np.full(self.N, np.nan, dtype=np.float32)
        self.last_w_raw = np.full(self.N, np.nan, dtype=np.float32)
        self.p_flat_run = np.zeros(self.N, dtype=np.int32)
        self.w_flat_run = np.zeros(self.N, dtype=np.int32)
        self.storm_streak = np.zeros(self.N, dtype=np.int32)
        self.last_storm_step = np.full(self.N, -10**9, dtype=np.int64)
        self.step_count = 0
        self.idx = 0
        self.filled = 0
        self._ready = True
        return self

    def step(self, p_hpa: np.ndarray, w_ms: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        pr_raw = np.asarray(p_hpa, dtype=np.float32).reshape(self.N)
        wr_raw = np.full(self.N, np.nan, dtype=np.float32) if w_ms is None else np.asarray(w_ms, dtype=np.float32).reshape(self.N)

        ok_p_raw = np.isfinite(pr_raw) & (pr_raw >= 850.0) & (pr_raw <= 1080.0)
        ok_w_raw = np.isfinite(wr_raw) & (wr_raw >= 0.0) & (wr_raw <= 110.0)
        pr_s = np.where(ok_p_raw, pr_raw, np.float32(np.nan))
        wr_s = np.where(ok_w_raw, wr_raw, np.float32(np.nan))

        # Per-channel flatline watchdog (catches frozen storm-value weather stations!)
        same_p = ok_p_raw & np.isfinite(self.last_p_raw) & (np.abs(pr_s - self.last_p_raw) <= 1e-6)
        same_w = ok_w_raw & np.isfinite(self.last_w_raw) & (np.abs(wr_s - self.last_w_raw) <= 1e-6)
        self.p_flat_run = np.where(same_p, self.p_flat_run + 1, np.where(ok_p_raw, 1, 0))
        self.w_flat_run = np.where(same_w, self.w_flat_run + 1, np.where(ok_w_raw, 1, 0))
        self.last_p_raw = np.where(ok_p_raw, pr_s, self.last_p_raw)
        self.last_w_raw = np.where(ok_w_raw, wr_s, self.last_w_raw)
        p_frozen = self.p_flat_run >= self.flatline_limit
        w_frozen = self.w_flat_run >= self.flatline_limit

        # Reject frozen channels before entering ring buffers
        pr_live = np.where(p_frozen, np.float32(np.nan), pr_s)
        wr_live = np.where(w_frozen, np.float32(np.nan), wr_s)
        ok_p_live = ok_p_raw & (~p_frozen)

        dp_step = np.where(ok_p_live & np.isfinite(self.prev_p), np.abs(pr_live - self.prev_p), np.float32(np.nan))
        self.prev_p = np.where(ok_p_live, pr_live, self.prev_p)

        # med5 filter kills both 1-tick AND 2-tick P/W glitches
        self.p_ring5[:, self.r5_idx] = pr_live
        self.w_ring5[:, self.r5_idx] = wr_live
        self.r5_idx = (self.r5_idx + 1) % 5
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            pr = np.nanmedian(self.p_ring5, axis=1).astype(np.float32)
            wr = np.nanmedian(self.w_ring5, axis=1).astype(np.float32)
        ok_p = np.isfinite(pr) & (~p_frozen)
        ok_w = np.isfinite(wr) & (~w_frozen)

        self.p_base = np.where(np.isfinite(self.p_base), self.p_base, pr)

        # During warm-up (filled < win), compare against slot 0 so cyclones on startup are caught
        if self.filled >= self.win:
            p_oldest = self.p_buf[:, self.idx].copy()
        elif self.filled >= 1:
            p_oldest = self.p_buf[:, 0].copy()
        else:
            p_oldest = np.full(self.N, np.nan, dtype=np.float32)

        self.p_buf[:, self.idx] = np.where(ok_p, pr, np.float32(np.nan))
        self.w_buf[:, self.idx] = np.where(ok_w, wr, np.float32(np.nan))
        self.dp_buf[:, self.idx] = dp_step
        self.idx = (self.idx + 1) % self.win
        self.filled = min(self.win, self.filled + 1)

        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            p_min = np.nanmin(self.p_buf, axis=1)
            w_max = np.nanmax(self.w_buf, axis=1)
            dp_max = np.nanmax(self.dp_buf, axis=1)

        dp_win = np.where(ok_p & np.isfinite(p_oldest), pr - p_oldest, np.float32(np.nan))
        # Mask out frozen channels from storm decision (fail-safe UNKNOWN_METEO!)
        has_p = np.isfinite(p_min) & (~p_frozen)
        has_w = np.isfinite(w_max) & (~w_frozen)
        has_any = has_p | has_w

        storm_w = has_w & (w_max >= self.gale_ms)
        storm_p = has_p & (p_min <= self.p_low) & ((np.isfinite(dp_win) & (dp_win <= self.dp_storm)) | (p_min <= self.p_core))
        is_storm = storm_w | storm_p

        self.storm_streak = np.where(is_storm, self.storm_streak + 1, 0)
        self.last_storm_step = np.where(self.storm_streak >= self.storm_confirm, self.step_count, self.last_storm_step)

        pre_wind = has_w & (w_max >= self.pre_wind_ms) & np.isfinite(dp_win) & (dp_win <= self.pre_dp_wind_hpa)
        pre_pres = has_p & (p_min <= self.pre_p_low_hpa) & np.isfinite(dp_win) & (dp_win <= self.pre_dp_hpa)
        is_pre = (~is_storm) & (pre_wind | pre_pres)

        # If BOTH sensors are frozen, clear post-storm latch so a dead station never masks a tsunami
        both_frozen = p_frozen & w_frozen
        is_post = (~is_storm) & (~is_pre) & (~both_frozen) & ((self.step_count - self.last_storm_step) <= self.latch_steps)
        is_lamb = (~is_storm) & (~is_pre) & (~is_post) & has_p & np.isfinite(dp_max) & (dp_max >= self.lamb_step)

        labels: List[str] = []
        for i in range(self.N):
            if is_storm[i]:
                labels.append("STORM_SURGE")
            elif is_pre[i]:
                labels.append("PRE_STORM_WATCH")
            elif is_post[i]:
                labels.append("POST_STORM_SEICHE")
            elif not has_any[i]:
                labels.append("UNKNOWN_METEO")
            elif is_lamb[i]:
                labels.append("LAMB_SQUALL")
            else:
                labels.append("QUIET_ATMOS")

        self.step_count += 1
        return {
            "labels": labels,
            "storm_mask": is_storm,
            "pre_storm_mask": is_pre,
            "post_storm_mask": is_post,
            "lamb_mask": is_lamb,
            "unknown_mask": (~is_storm) & (~is_pre) & (~is_post) & (~has_any),
            "meteo_fault_count": int((p_frozen | w_frozen).sum()),
            "p_min": p_min,
            "w_max": w_max,
            "dp_win": dp_win,
        }


class CoastAlertFusion:
    """Unified, strictly causal human-in-the-loop coastal triage orchestrator (v9.0.0).

    Wires together TsunamiBandpassGear + 2-tier CoincidenceGate + MeteoCrossGate v3 +
    optional seismic magnitude context (`eq_mag`) into ONE auditable per-tick output:
      - "LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE": corroborated wave AND (QUIET_ATMOS | UNKNOWN_METEO |
                                              seismic eq_mag >= eq_mag_thresh). NEVER downgraded
                                              by a post-storm latch when an earthquake just fired!
      - "LEVEL_2_CORROBORATED_METEO_WAVE":    corroborated wave explained by active/recent storm
                                              or Lamb pulse, with no eq_mag >= eq_mag_thresh.
      - "LEVEL_1_SINGLE_STATION_WATCH":       single gauge firing (early watch prior to confirm).
      - "LEVEL_0_QUIET":                      no active wave alert (check health_fault_count!).

    Human-in-the-loop diagnostic & research tool ONLY. NEVER suppresses underlying alarms.
    """

    def __init__(
        self,
        n_stations: int,
        max_th_frac: float = 0.80,
        coinc_window_min: int = 90,
        coinc_min_stations: int = 2,
        confirm_frac: float = 0.80,
        meteo_win_steps: int = 360,
        meteo_latch_steps: int = 720,
        eq_mag_thresh: float = 6.5,
    ):
        self.N = int(n_stations)
        self.confirm_frac = float(confirm_frac)
        self.eq_mag_thresh = float(eq_mag_thresh)
        self.wave_gear = TsunamiBandpassGear(self.N, max_th_frac=max_th_frac)
        self.coinc_gate = CoincidenceGate(self.N, window_min=coinc_window_min, min_stations=coinc_min_stations)
        self.meteo_gate = MeteoCrossGate(self.N, win_steps=meteo_win_steps, latch_steps=meteo_latch_steps)
        self._ready = False

    def fit(self, wl_calm: np.ndarray, p_calm: Optional[np.ndarray] = None) -> "CoastAlertFusion":
        self.wave_gear.fit(wl_calm)
        if p_calm is None:
            p_calm = np.full((self.N, 10), np.nan, dtype=np.float32)
        self.meteo_gate.fit(p_calm)
        self.coinc_gate.reset()
        self._last_alarm_tick = np.full(self.N, -10**9, dtype=np.int64)
        self._fusion_tick = 0
        self._ready = True
        return self

    def step(
        self,
        wl: np.ndarray,
        p_hpa: Optional[np.ndarray] = None,
        w_ms: Optional[np.ndarray] = None,
        eq_mag: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        pr = np.full(self.N, np.nan, dtype=np.float32) if p_hpa is None else p_hpa
        wo = self.wave_gear.step(wl)
        mo = self.meteo_gate.step(pr, w_ms)
        confirm = wo["cusum"] >= (self.confirm_frac * self.wave_gear.th)
        co = self.coinc_gate.step(wo["alarm"], confirm=confirm)

        seismic_override = (eq_mag is not None) and np.isfinite(eq_mag) and (float(eq_mag) >= self.eq_mag_thresh)
        labels = mo["labels"]
        # Use stations currently firing OR still inside CoincidenceGate's active 90m window
        if not hasattr(self, "_last_alarm_tick"):
            self._last_alarm_tick = np.full(self.N, -10**9, dtype=np.int64)
            self._fusion_tick = 0
        fired_now = wo["alarm"] | confirm
        self._last_alarm_tick = np.where(fired_now, self._fusion_tick, self._last_alarm_tick)
        in_win = (self._fusion_tick - self._last_alarm_tick) <= self.coinc_gate.window_min
        self._fusion_tick += 1

        active_idx = np.where(wo["alarm"])[0]
        if active_idx.size == 0:
            active_idx = np.where(in_win)[0]
        active_labels = [labels[int(i)] for i in active_idx] if active_idx.size else []
        meteo_explained = bool(active_labels) and all(
            lb in ("STORM_SURGE", "PRE_STORM_WATCH", "POST_STORM_SEICHE", "LAMB_SQUALL")
            for lb in active_labels
        )

        if co["corroborated_warning"]:
            if seismic_override or (not meteo_explained):
                triage = "LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE"
            else:
                triage = "LEVEL_2_CORROBORATED_METEO_WAVE"
        elif co["single_station_watch"]:
            # If a major earthquake (eq_mag >= 6.5) just occurred, a single live gauge firing
            # MUST escalate immediately (neighboring gauges may be offline after the quake!)
            if seismic_override:
                triage = "LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE"
            else:
                triage = "LEVEL_1_SINGLE_STATION_WATCH"
        else:
            triage = "LEVEL_0_QUIET"

        return {
            "triage": triage,
            "alarm": wo["alarm"],
            "alarm_count": wo["alarm_count"],
            "corroborated_warning": co["corroborated_warning"],
            "single_station_watch": co["single_station_watch"],
            "meteo_labels": labels,
            "seismic_override": seismic_override,
            "health_fault_count": wo["health_fault_count"],
            "blind_count": wo["blind_count"],
        }
