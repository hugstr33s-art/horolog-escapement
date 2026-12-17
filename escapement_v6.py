"""
Horolog Escapement v6.9.0 — Vectorized Fractal EscapementOne Army & Per-Site Spatial Guard.
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

Runs B completely autonomous EscapementOne brains simultaneously in pure vectorized
NumPy float32 SIMD (zero Python loops over B, zero external Horolog dependency):
  - Each brain b in [0..B) manages K squads x S streams = N_unit streams
  - 5 orthogonal Huber-capped Bartlett-normalized Gear-P laws per stream
    (csd_slow, coh_couple, var_energy, drift_trend, spec_jerk)
  - Built-in stationary raw-innovation (median + q85) squad council per brain
  - Per-brain state codes: 0=CALM, 1=WATCH, 2=LOCAL_FAULT, 3=FLEET_CASCADE
  - Hardened NaN/Inf & zero-variance calm guards inside BOTH the army and SpatialHealthGuard
  - SpatialHealthGuard v6.6.0 adds:
      * Per-site/per-brain `group_size` vectorized spatial median/MAD/gain cancellation
        (so a coastal buoy never subtracts an AWS server's median in mixed-domain fleets!)
      * Lag-1 Clock-Slip Guard
      * Calm-normalized, site-median-relative Gain-Drift Guard (unclipped up to 8σ)
"""
from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np

VERSION = "6.9.0"
STATE_NAMES = ("CALM", "WATCH", "LOCAL_FAULT", "FLEET_CASCADE")


class FractalEscapementArmy:
    def __init__(
        self,
        n_brains: int,
        n_squads: int = 2,
        squad_size: int = 8,
        n_channels: int = 2,
        u_cap: float = 2.0,
        k: float = 0.35,
        h_floor: float = 12.5,
        h_mult: float = 1.45,
        z_clip: float = 3.0,
        sq_decay: float = 0.975,
        require_clean_cascade: bool = True,
    ):
        self.B = int(n_brains)
        self.K = int(n_squads)
        self.S = int(squad_size)
        self.N_unit = self.K * self.S
        self.N = self.B * self.N_unit
        self.C = int(n_channels)
        self.u_cap = np.float32(u_cap)
        self.k = np.float32(k)
        self.h_floor = np.float32(h_floor)
        self.h_mult = np.float32(h_mult)
        self.z_clip = np.float32(z_clip)
        self.sq_decay = np.float32(sq_decay)
        self.require_clean_cascade = bool(require_clean_cascade)
        self._ready = False

    @staticmethod
    def _lr(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=1, keepdims=True)
        sd = Xc.std(axis=1)
        r1 = np.clip((Xc[:, :-1] * Xc[:, 1:]).mean(axis=1) / (sd * sd + np.float32(1e-12)), 0.0, 0.80)
        lr = sd * np.sqrt((np.float32(1.0) + r1) / (np.float32(1.0) - r1))
        return np.where(np.isfinite(lr) & (lr > np.float32(1e-6)), lr, np.float32(1.0))

    def _sq_stats(self, raw_list):
        out = np.empty((5, self.B, self.K), dtype=np.float32)
        for i, r in enumerate(raw_list):
            m = r.reshape(self.B, self.K, self.S)
            out[i] = np.float32(0.5) * (np.median(m, axis=2) + np.quantile(m, 0.85, axis=2))
        return out

    def fit(self, calm: np.ndarray, chunk_brains: int = 5000) -> "FractalEscapementArmy":
        """Fit all B brains from calm shape (B, N_unit, T, C) in chunks for low peak RAM."""
        arr = np.asarray(calm, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[0] != self.B or arr.shape[1] != self.N_unit or arr.shape[3] != self.C:
            raise ValueError(f"Expected calm ({self.B}, {self.N_unit}, T, {self.C}), got {arr.shape}")
        T = arr.shape[2]
        if T < 16:
            raise ValueError(f"Need T >= 16 calm ticks, got {T}")
        half = np.float32(0.5)

        self.mu = np.empty((self.N, self.C), dtype=np.float32)
        self.sd = np.empty((self.N, self.C), dtype=np.float32)
        self.coh_use = np.zeros(self.N, dtype=bool)
        self.coh_sgn = np.ones(self.N, dtype=np.float32)
        self.base_mu = [np.empty(self.N, dtype=np.float32) for _ in range(5)]
        self.base_lr = [np.empty(self.N, dtype=np.float32) for _ in range(5)]
        self.th = [np.empty(self.N, dtype=np.float32) for _ in range(5)]
        self.sq_mu = np.empty((5, self.B, self.K), dtype=np.float32)
        self.sq_sd = np.empty((5, self.B, self.K), dtype=np.float32)
        self.sq_th = np.empty((5, self.B, self.K), dtype=np.float32)
        self.z_prev = np.empty(self.N, dtype=np.float32)
        self.z_prev2 = np.empty(self.N, dtype=np.float32)

        cb = max(1, int(chunk_brains))
        for b0 in range(0, self.B, cb):
            b1 = min(self.B, b0 + cb)
            bc = b1 - b0
            n0, n1 = b0 * self.N_unit, b1 * self.N_unit
            nc = n1 - n0
            a = arr[b0:b1].reshape(nc, T, self.C)

            # NaN/Inf & zero-variance calm guard inside army fit()
            mu = np.nanmean(a, axis=1)
            mu = np.where(np.isfinite(mu), mu, np.float32(0.0))
            sd = np.nanstd(a, axis=1)
            sd = np.where(np.isfinite(sd) & (sd > np.float32(1e-6)), sd, np.float32(1.0))
            self.mu[n0:n1] = mu
            self.sd[n0:n1] = sd
            a_clean = np.where(np.isfinite(a), a, mu[:, None, :])
            Zc = (a_clean - mu[:, None, :]) / sd[:, None, :]
            z0 = np.clip(Zc[:, :, 0], -self.z_clip, self.z_clip)

            csd_c = ((z0[:, 1:] - z0[:, :-1]) ** 2) / (z0[:, 1:] ** 2 + z0[:, :-1] ** 2 + half)
            if self.C >= 2:
                z1 = np.clip(Zc[:, :, 1], -self.z_clip, self.z_clip)
                r0 = (z0 * z1).mean(axis=1)
                self.coh_use[n0:n1] = np.isfinite(r0) & (np.abs(r0) >= np.float32(0.45))
                csgn = np.where(r0 >= 0, np.float32(1.0), np.float32(-1.0))
                self.coh_sgn[n0:n1] = csgn
                coh_c = ((z0 - csgn[:, None] * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
            else:
                coh_c = np.zeros((nc, T), dtype=np.float32)

            var_c = np.log1p(z0 * z0)
            d2 = z0[:, 2:] - np.float32(2.0) * z0[:, 1:-1] + z0[:, :-2]
            jrk_c = (d2 * d2) / (z0[:, 2:] ** 2 + z0[:, 1:-1] ** 2 + z0[:, :-2] ** 2 + half)

            bmu = [csd_c.mean(axis=1), coh_c.mean(axis=1), var_c.mean(axis=1), np.zeros(nc, dtype=np.float32), jrk_c.mean(axis=1)]
            blr = [self._lr(csd_c), self._lr(coh_c), self._lr(var_c), self._lr(z0), self._lr(jrk_c)]
            for i in range(5):
                self.base_mu[i][n0:n1] = np.where(np.isfinite(bmu[i]), bmu[i], np.float32(0.0))
                self.base_lr[i][n0:n1] = blr[i]

            g = [np.zeros(nc, dtype=np.float32) for _ in range(5)]
            g_dm = np.zeros(nc, dtype=np.float32)
            mx = [np.zeros(nc, dtype=np.float32) for _ in range(5)]
            sq_hist = []

            for t in range(2, T):
                raw = (csd_c[:, t - 1], coh_c[:, t], var_c[:, t], z0[:, t], jrk_c[:, t - 2])
                sq_t = np.empty((5, bc, self.K), dtype=np.float32)
                for i, r in enumerate(raw):
                    m = r.reshape(bc, self.K, self.S)
                    sq_t[i] = np.float32(0.5) * (np.median(m, axis=2) + np.quantile(m, 0.85, axis=2))
                sq_hist.append(sq_t)

                for i in range(5):
                    if i == 0:
                        u = np.clip((self.base_mu[0][n0:n1] - raw[0]) / blr[0], -self.u_cap, self.u_cap)
                    elif i == 3:
                        u = np.clip(raw[3] / blr[3], -self.u_cap, self.u_cap)
                        g[3] = np.maximum(0.0, g[3] + u - self.k)
                        g_dm = np.maximum(0.0, g_dm - u - self.k)
                        mx[3] = np.maximum(mx[3], np.maximum(g[3], g_dm))
                        continue
                    else:
                        u = np.clip((raw[i] - self.base_mu[i][n0:n1]) / blr[i], -self.u_cap, self.u_cap)
                    g[i] = np.maximum(0.0, g[i] + u - self.k)
                    mx[i] = np.maximum(mx[i], g[i])

            cal_boost = np.float32(1.0 + 3.0 / max(8.0, float(T)))
            for i in range(5):
                self.th[i][n0:n1] = np.maximum(self.h_floor * cal_boost, self.h_mult * mx[i])

            sq_arr = np.stack(sq_hist, axis=1)  # (5, T-2, bc, K)
            smu = sq_arr.mean(axis=1)
            ssd = sq_arr.std(axis=1)
            ssd = np.where(np.isfinite(ssd) & (ssd > np.float32(1e-4)), ssd, np.float32(1e-4))
            self.sq_mu[:, b0:b1, :] = smu
            self.sq_sd[:, b0:b1, :] = ssd
            sg = np.zeros((5, bc, self.K), dtype=np.float32)
            sgm = np.zeros((bc, self.K), dtype=np.float32)
            smx = np.zeros((5, bc, self.K), dtype=np.float32)
            for ti in range(sq_arr.shape[1]):
                for i in range(5):
                    z = (smu[i] - sq_arr[i, ti]) / ssd[i] if i == 0 else (sq_arr[i, ti] - smu[i]) / ssd[i]
                    zc = np.clip(z, -np.float32(2.5), np.float32(3.0))
                    sg[i] = np.maximum(0.0, self.sq_decay * sg[i] + zc - np.float32(0.5))
                    if i == 3:
                        sgm = np.maximum(0.0, self.sq_decay * sgm - zc - np.float32(0.5))
                        smx[3] = np.maximum(smx[3], np.maximum(sg[3], sgm))
                    else:
                        smx[i] = np.maximum(smx[i], sg[i])
            self.sq_th[:, b0:b1, :] = np.maximum(np.float32(8.0) * cal_boost, np.float32(1.5) * smx)
            self.z_prev[n0:n1] = z0[:, -1]
            self.z_prev2[n0:n1] = z0[:, -2]

        self.g = [np.zeros(self.N, dtype=np.float32) for _ in range(5)]
        self.g_dm = np.zeros(self.N, dtype=np.float32)
        self.sq_g = np.zeros((5, self.B, self.K), dtype=np.float32)
        self.sq_gm = np.zeros((self.B, self.K), dtype=np.float32)
        self._ready = True
        return self

    def step(self, sample: np.ndarray) -> Dict[str, Any]:
        """Step all B autonomous EscapementOne brains forward by 1 tick in pure SIMD."""
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        x_raw = np.asarray(sample, dtype=np.float32).reshape(self.N, self.C)
        x = np.where(np.isfinite(x_raw), x_raw, self.mu)
        zt = (x - self.mu) / self.sd
        z0 = np.clip(zt[:, 0], -self.z_clip, self.z_clip)
        half = np.float32(0.5)

        d_csd = ((z0 - self.z_prev) ** 2) / (z0 * z0 + self.z_prev * self.z_prev + half)
        if self.C >= 2:
            z1 = np.clip(zt[:, 1], -self.z_clip, self.z_clip)
            d_coh = ((z0 - self.coh_sgn * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
        else:
            d_coh = np.zeros(self.N, dtype=np.float32)
        d_var = np.log1p(z0 * z0)
        d_dr = z0
        d2 = z0 - np.float32(2.0) * self.z_prev + self.z_prev2
        d_jrk = (d2 * d2) / (z0 * z0 + self.z_prev * self.z_prev + self.z_prev2 * self.z_prev2 + half)
        raw = (d_csd, d_coh, d_var, d_dr, d_jrk)

        votes = np.zeros(self.N, dtype=np.int32)
        for i in range(5):
            if i == 0:
                u = np.clip((self.base_mu[0] - raw[0]) / self.base_lr[0], -self.u_cap, self.u_cap)
            elif i == 3:
                u = np.clip(raw[3] / self.base_lr[3], -self.u_cap, self.u_cap)
                self.g[3] = np.maximum(0.0, self.g[3] + u - self.k)
                self.g_dm = np.maximum(0.0, self.g_dm - u - self.k)
                votes += (np.maximum(self.g[3], self.g_dm) > self.th[3])
                continue
            else:
                u = np.clip((raw[i] - self.base_mu[i]) / self.base_lr[i], -self.u_cap, self.u_cap)
            self.g[i] = np.maximum(0.0, self.g[i] + u - self.k)
            if i == 1:
                votes += (self.g[1] > self.th[1]) & self.coh_use
            else:
                votes += (self.g[i] > self.th[i])

        sq_now = self._sq_stats(raw)
        law_active = np.zeros((5, self.B), dtype=np.int32)
        sq_votes = np.zeros((self.B, self.K), dtype=np.int32)
        for i in range(5):
            z = (self.sq_mu[i] - sq_now[i]) / self.sq_sd[i] if i == 0 else (sq_now[i] - self.sq_mu[i]) / self.sq_sd[i]
            zc = np.clip(z, -np.float32(2.5), np.float32(3.0))
            self.sq_g[i] = np.maximum(0.0, self.sq_decay * self.sq_g[i] + zc - np.float32(0.5))
            if i == 3:
                self.sq_gm = np.maximum(0.0, self.sq_decay * self.sq_gm - zc - np.float32(0.5))
                hit = np.maximum(self.sq_g[3], self.sq_gm) > self.sq_th[3]
            else:
                hit = self.sq_g[i] > self.sq_th[i]
            law_active[i] = np.any(hit, axis=1).astype(np.int32)
            sq_votes += hit.astype(np.int32)

        active_laws = law_active.sum(axis=0)
        clean_laws = law_active[0] + law_active[3] + law_active[4]
        flagged_squads = (sq_votes >= 2).sum(axis=1)

        brain_stream_hits = (votes >= 2).reshape(self.B, self.N_unit).sum(axis=1)
        states = np.zeros(self.B, dtype=np.int32)
        states[active_laws >= 2] = 1
        states[(flagged_squads >= 1) & ((clean_laws >= 2) | ((brain_stream_hits >= 1) & (active_laws >= 2)))] = 2
        has_struct = (law_active[0] + law_active[4]) >= 1
        cas_mask = (active_laws >= 3) & (flagged_squads >= max(2, self.K // 2))
        if self.require_clean_cascade:
            cas_mask &= has_struct & ((brain_stream_hits >= 1) | (active_laws >= 4))
        states[cas_mask] = 3

        self.z_prev2 = self.z_prev
        self.z_prev = z0
        return {
            "states": states,
            "counts": {STATE_NAMES[c]: int(np.sum(states == c)) for c in range(4)},
            "flagged_streams": int(np.sum(votes >= 2)),
            "total_brains": self.B,
            "total_streams": self.N,
            "total_gears": self.N * 5,
        }


class SpatialHealthGuard:
    """
    Pure Mathematical Gearing — Per-Site Spatial Defect & Interference Guard (v6.9.0).
    Zero ML, zero training, zero GPU.
      1. NaN/Inf Poison Shield: detects non-finite sensors, uses nanmedian so 1 dead wire
         can NEVER blind the fleet/site, and replaces bad slots safely in cm_canceled.
      2. Per-Site Common-Mode Cancellation (`group_size`): computes spatial median, MAD,
         and relative gain median PER site/brain (e.g. group_size=16) so mixed-domain
         fleets never cross-subtract unrelated sensors. Defaults to whole fleet if None.
      3. Flatline + Sample-and-Hold guard: solid freezes (streak >= 4) and buffered repeats
         (leaky duplicate ratio flat_ewma > 0.55).
      4. Linear-Ramp / Constant-Velocity Spoof guard: zero-curvature synthetic ramps
         (|x_t - 2*x_{t-1} + x_{t-2}| < 1e-4 for >= 6 ticks).
      5. Spatial Orphan guard (|z - median_site(z)| / MAD_site(z) > orphan_z).
      6. DC-drift-immune Polarity Flip guard (diff(z0) * diff(z1)).
      7. Lag-1 Clock-Slip / Phase-Lag guard (EWMA cross-correlation vs 0-lag).
      8. Calm-Normalized, Site-Median-Relative Gain-Drift guard (unclipped up to 8σ).
    """

    def __init__(
        self,
        n_streams: int,
        n_channels: int = 2,
        group_size: Optional[int] = None,
        cancel_mode: str = "auto",
        orphan_z: float = 4.5,
        flat_streak: int = 4,
        pol_streak: int = 3,
        ramp_streak: int = 6,
        slip_streak: int = 4,
        gain_alpha: float = 0.14,
        gain_hi: float = 1.75,
        gain_lo: float = 0.52,
        gain_streak: int = 8,
    ):
        self.N = int(n_streams)
        self.C = int(n_channels)
        if group_size is None:
            self.G_size = self.N
            self.n_groups = 1
        else:
            gs = int(group_size)
            if gs <= 0 or (self.N % gs) != 0:
                raise ValueError(f"group_size ({gs}) must evenly divide n_streams ({self.N})")
            self.G_size = gs
            self.n_groups = self.N // gs
        if cancel_mode not in ("auto", "sigma", "raw"):
            raise ValueError(f"cancel_mode must be 'auto', 'sigma', or 'raw', got {cancel_mode}")
        self.cancel_mode = cancel_mode
        self.orphan_z = float(orphan_z)
        self.flat_streak_lim = int(flat_streak)
        self.pol_streak_lim = int(pol_streak)
        self.ramp_streak_lim = int(ramp_streak)
        self.slip_streak_lim = int(slip_streak)
        self.gain_alpha = np.float32(gain_alpha)
        self.gain_hi = float(gain_hi)
        self.gain_lo = float(gain_lo)
        self.gain_streak_lim = int(gain_streak)
        self._ready = False

    def fit(self, calm: np.ndarray) -> "SpatialHealthGuard":
        a = np.asarray(calm, dtype=np.float32).reshape(self.N, -1, self.C)
        self.mu = np.nanmean(a, axis=1)
        self.mu = np.where(np.isfinite(self.mu), self.mu, np.float32(0.0))
        sd_raw = np.nanstd(a, axis=1)
        self.zero_var_mask = ~np.isfinite(sd_raw[:, 0]) | (sd_raw[:, 0] <= np.float32(1e-6))
        self.sd = np.where(np.isfinite(sd_raw) & (sd_raw > np.float32(1e-6)), sd_raw, np.float32(1.0))

        a_clean = np.where(np.isfinite(a), a, self.mu[:, None, :])
        z = (a_clean - self.mu[:, None, :]) / self.sd[:, None, :]
        dz0 = np.diff(z[:, :, 0], axis=1)
        self.dz0_sd = dz0.std(axis=1)
        self.dz0_sd = np.where(np.isfinite(self.dz0_sd) & (self.dz0_sd > np.float32(1e-5)), self.dz0_sd, np.float32(1.0))

        d0n_calm_g = np.clip(dz0 / self.dz0_sd[:, None], -np.float32(8.0), np.float32(8.0))
        self.amp_base = np.mean(np.abs(d0n_calm_g), axis=1) + np.float32(0.05)
        self.amp_base = np.where(np.isfinite(self.amp_base), self.amp_base, np.float32(0.85))
        self.amp_ewma = self.amp_base.copy()

        if self.C >= 2:
            dz1 = np.diff(z[:, :, 1], axis=1)
            self.dz1_sd = dz1.std(axis=1)
            self.dz1_sd = np.where(np.isfinite(self.dz1_sd) & (self.dz1_sd > np.float32(1e-5)), self.dz1_sd, np.float32(1.0))
            d0n = dz0 / self.dz0_sd[:, None]
            d1n = dz1 / self.dz1_sd[:, None]
            self.r_diff_calm = np.mean(d0n * d1n, axis=1)
            self.r_diff_sgn = np.where(self.r_diff_calm >= 0, np.float32(1.0), np.float32(-1.0))
            self.prev_d0n = d0n[:, -1].copy()
            self.prev_d1n = d1n[:, -1].copy()
            self.c0_ewma = self.r_diff_calm.copy()
            self.cp_ewma = np.mean(d0n[:, 1:] * d1n[:, :-1], axis=1) if d0n.shape[1] >= 2 else np.zeros(self.N, dtype=np.float32)
            self.cn_ewma = np.mean(d0n[:, :-1] * d1n[:, 1:], axis=1) if d0n.shape[1] >= 2 else np.zeros(self.N, dtype=np.float32)
            d1n_calm_g = np.clip(dz1 / self.dz1_sd[:, None], -np.float32(8.0), np.float32(8.0))
            self.amp1_base = np.mean(np.abs(d1n_calm_g), axis=1) + np.float32(0.05)
            self.amp1_base = np.where(np.isfinite(self.amp1_base), self.amp1_base, np.float32(0.85))
            self.amp1_ewma = self.amp1_base.copy()
        else:
            self.dz1_sd = np.ones(self.N, dtype=np.float32)
            self.r_diff_calm = np.zeros(self.N, dtype=np.float32)
            self.r_diff_sgn = np.ones(self.N, dtype=np.float32)
            self.prev_d0n = np.zeros(self.N, dtype=np.float32)
            self.prev_d1n = np.zeros(self.N, dtype=np.float32)
            self.c0_ewma = np.zeros(self.N, dtype=np.float32)
            self.cp_ewma = np.zeros(self.N, dtype=np.float32)
            self.cn_ewma = np.zeros(self.N, dtype=np.float32)
            self.amp1_base = np.ones(self.N, dtype=np.float32)
            self.amp1_ewma = np.ones(self.N, dtype=np.float32)

        self.prev_x = np.where(np.isfinite(a[:, -1, :]), a[:, -1, :], self.mu).copy()
        self.prev_x2 = np.where(np.isfinite(a[:, -2, :]), a[:, -2, :], self.mu).copy() if a.shape[1] >= 2 else self.prev_x.copy()
        self.prev_z = z[:, -1, :].copy()
        self.flat_streak = np.zeros(self.N, dtype=np.int32)
        self.flat_ewma = np.zeros(self.N, dtype=np.float32)
        self.ramp_streak = np.zeros(self.N, dtype=np.int32)
        self.pol_streak = np.zeros(self.N, dtype=np.int32)
        self.slip_streak = np.zeros(self.N, dtype=np.int32)
        self.gain_streak = np.zeros(self.N, dtype=np.int32)
        self._tick = 0
        self._ready = True
        return self

    def _group_med_mad(self, zt: np.ndarray, nonfin_mask: np.ndarray):
        """Vectorized per-site median & MAD, ignoring non-finite sensors safely."""
        if self.n_groups == 1:
            if np.any(nonfin_mask):
                zv = zt[~nonfin_mask]
                med = np.median(zv, axis=0) if zv.shape[0] > 0 else np.zeros(self.C, dtype=np.float32)
                mad = (np.median(np.abs(zv[:, 0] - med[0])) * np.float32(1.4826) + np.float32(1e-4)) if zv.shape[0] > 0 else np.float32(1.0)
            else:
                med = np.median(zt, axis=0)
                mad = np.median(np.abs(zt[:, 0] - med[0])) * np.float32(1.4826) + np.float32(1e-4)
            med_n = np.broadcast_to(med[None, :], (self.N, self.C))
            mad_n = np.full(self.N, mad, dtype=np.float32)
            return med_n, mad_n, float(med[0])

        zg = zt.reshape(self.n_groups, self.G_size, self.C)
        if np.any(nonfin_mask):
            z_nan = zg.copy()
            z_nan[nonfin_mask.reshape(self.n_groups, self.G_size)] = np.nan
            med_g = np.nanmedian(z_nan, axis=1)
            med_g = np.where(np.isfinite(med_g), med_g, np.float32(0.0))
            mad_g = np.nanmedian(np.abs(z_nan[:, :, 0] - med_g[:, None, 0]), axis=1) * np.float32(1.4826) + np.float32(1e-4)
            mad_g = np.where(np.isfinite(mad_g), mad_g, np.float32(1.0))
        else:
            med_g = np.median(zg, axis=1)
            mad_g = np.median(np.abs(zg[:, :, 0] - med_g[:, None, 0]), axis=1) * np.float32(1.4826) + np.float32(1e-4)
        med_n = np.repeat(med_g, self.G_size, axis=0)
        mad_n = np.repeat(mad_g, self.G_size, axis=0)
        return med_n, mad_n, float(np.median(med_g[:, 0]))

    def step(self, sample: np.ndarray, return_cm_canceled: bool = False) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        self._tick += 1
        x_raw = np.asarray(sample, dtype=np.float32).reshape(self.N, self.C)

        # 1. NaN / Inf Poison Shield
        nonfin_mask = ~np.all(np.isfinite(x_raw), axis=1)
        x = np.where(np.isfinite(x_raw), x_raw, self.prev_x)
        zt = (x - self.mu) / self.sd

        # 2. Per-site median / MAD (mixed-domain safe!)
        med_n, mad_n, storm_med = self._group_med_mad(zt, nonfin_mask)

        # 3. Spatial Orphan (ignore non-finite slots)
        orph_mask = ((np.abs(zt[:, 0] - med_n[:, 0]) / mad_n) > np.float32(self.orphan_z)) & (~nonfin_mask)

        # 4. Flatline + Sample-and-Hold repeat ratio
        flat_now = (np.abs(x[:, 0] - self.prev_x[:, 0]) < np.float32(1e-5)) & (~nonfin_mask)
        self.flat_streak = np.where(flat_now, self.flat_streak + 1, 0)
        self.flat_ewma = np.float32(0.85) * self.flat_ewma + np.float32(0.15) * flat_now.astype(np.float32)
        flat_mask = (self.flat_streak >= self.flat_streak_lim) | (self.flat_ewma > np.float32(0.55))

        # 5. Linear-Ramp / Constant-Velocity Spoof (zero second difference d2x == 0, non-flat)
        d2x = np.abs(x[:, 0] - np.float32(2.0) * self.prev_x[:, 0] + self.prev_x2[:, 0])
        ramp_now = (d2x < np.float32(1e-4)) & (~flat_now) & (~nonfin_mask)
        self.ramp_streak = np.where(ramp_now, self.ramp_streak + 1, 0)
        ramp_mask = self.ramp_streak >= self.ramp_streak_lim

        # 6. DC-drift-immune Polarity Flip + 7. Lag-1 Clock-Slip Guard
        dz0 = zt[:, 0] - self.prev_z[:, 0]
        d0n = np.clip(dz0 / self.dz0_sd, -np.float32(4.0), np.float32(4.0))
        d0n_gain = np.clip(dz0 / self.dz0_sd, -np.float32(8.0), np.float32(8.0))
        if self.C >= 2:
            dz1 = zt[:, 1] - self.prev_z[:, 1]
            d1n = np.clip(dz1 / self.dz1_sd, -np.float32(4.0), np.float32(4.0))
            pol_now = (
                (np.abs(self.r_diff_calm) >= np.float32(0.45))
                & ((self.r_diff_calm * dz0 * dz1) < np.float32(-0.20))
                & (~nonfin_mask)
            )
            self.pol_streak = np.where(pol_now, self.pol_streak + 1, np.maximum(0, self.pol_streak - 1))
            pol_mask = self.pol_streak >= self.pol_streak_lim

            a_ewma = np.float32(0.20)
            valid_c = (~nonfin_mask) & (~flat_now)
            self.c0_ewma = np.where(valid_c, (np.float32(1.0) - a_ewma) * self.c0_ewma + a_ewma * (d0n * d1n), self.c0_ewma)
            self.cp_ewma = np.where(valid_c, (np.float32(1.0) - a_ewma) * self.cp_ewma + a_ewma * (d0n * self.prev_d1n), self.cp_ewma)
            self.cn_ewma = np.where(valid_c, (np.float32(1.0) - a_ewma) * self.cn_ewma + a_ewma * (self.prev_d0n * d1n), self.cn_ewma)
            best_lag = np.maximum(self.r_diff_sgn * self.cp_ewma, self.r_diff_sgn * self.cn_ewma)
            lag0 = self.r_diff_sgn * self.c0_ewma
            slip_now = (
                (np.abs(self.r_diff_calm) >= np.float32(0.45))
                & (best_lag > np.float32(0.30))
                & ((best_lag - lag0) > np.float32(0.25))
                & valid_c
            )
            self.slip_streak = np.where(slip_now, self.slip_streak + 1, np.maximum(0, self.slip_streak - 1))
            slip_mask = self.slip_streak >= self.slip_streak_lim
            self.prev_d0n = np.where(valid_c, d0n, self.prev_d0n)
            self.prev_d1n = np.where(valid_c, d1n, self.prev_d1n)
        else:
            pol_mask = np.zeros(self.N, dtype=bool)
            slip_mask = np.zeros(self.N, dtype=bool)

        # 8. Cross-Channel Gain-Ratio Guard (storm- & wave-immune for coupled C>=2; per-site median fallback for uncoupled/C==1)
        abs_d0 = np.abs(d0n_gain)
        valid_g = (~nonfin_mask) & (~flat_now) & (~ramp_mask) & (~self.zero_var_mask)
        self.amp_ewma = np.where(valid_g, (np.float32(1.0) - self.gain_alpha) * self.amp_ewma + self.gain_alpha * abs_d0, self.amp_ewma)
        rel_amp = self.amp_ewma / self.amp_base
        if self.C >= 2:
            d1n_gain = np.clip(dz1 / self.dz1_sd, -np.float32(8.0), np.float32(8.0))
            abs_d1 = np.abs(d1n_gain)
            self.amp1_ewma = np.where(valid_g, (np.float32(1.0) - self.gain_alpha) * self.amp1_ewma + self.gain_alpha * abs_d1, self.amp1_ewma)
            rel_amp1 = self.amp1_ewma / self.amp1_base
            xch_ratio = rel_amp / np.maximum(rel_amp1, np.float32(0.05))
            coupled = np.abs(self.r_diff_calm) >= np.float32(0.45)
        else:
            xch_ratio = np.ones(self.N, dtype=np.float32)
            coupled = np.zeros(self.N, dtype=bool)
        if self.n_groups == 1:
            med_rel_n = np.full(self.N, np.median(rel_amp[valid_g]) if np.any(valid_g) else np.float32(1.0), dtype=np.float32)
        else:
            rg = rel_amp.reshape(self.n_groups, self.G_size)
            med_rg = np.median(rg, axis=1)
            med_rg = np.where(np.isfinite(med_rg) & (med_rg > np.float32(1e-3)), med_rg, np.float32(1.0))
            med_rel_n = np.repeat(med_rg, self.G_size)
        site_ratio = (rel_amp + np.float32(0.05)) / (med_rel_n + np.float32(0.05))
        gain_ratio = np.where(coupled, xch_ratio, site_ratio)
        gain_now = ((gain_ratio > np.float32(self.gain_hi)) | (gain_ratio < np.float32(self.gain_lo))) & valid_g
        self.gain_streak = np.where(gain_now, self.gain_streak + 1, np.maximum(0, self.gain_streak - 1))
        gain_mask = self.gain_streak >= self.gain_streak_lim

        self.prev_x2 = self.prev_x.copy()
        self.prev_x = x.copy()
        self.prev_z = zt.copy()

        defect_mask = nonfin_mask | orph_mask | flat_mask | ramp_mask | pol_mask | slip_mask | gain_mask
        out: Dict[str, Any] = {
            "storm_med_sigma": storm_med,
            "nonfinite_mask": nonfin_mask,
            "orphan_mask": orph_mask,
            "flat_mask": flat_mask,
            "ramp_mask": ramp_mask,
            "polarity_mask": pol_mask,
            "slip_mask": slip_mask,
            "gain_mask": gain_mask,
            "defect_mask": defect_mask,
            "nonfinite_count": int(nonfin_mask.sum()),
            "orphan_count": int(orph_mask.sum()),
            "flat_count": int(flat_mask.sum()),
            "ramp_count": int(ramp_mask.sum()),
            "polarity_count": int(pol_mask.sum()),
            "slip_count": int(slip_mask.sum()),
            "gain_count": int(gain_mask.sum()),
        }
        if return_cm_canceled:
            if self.cancel_mode == "sigma":
                cm = (zt - med_n) * self.sd + self.mu
            elif self.cancel_mode == "raw":
                dx = x - self.mu
                if self.n_groups == 1:
                    if np.any(nonfin_mask):
                        dv = dx[~nonfin_mask]
                        rmed = np.median(dv, axis=0) if dv.shape[0] > 0 else np.zeros(self.C, dtype=np.float32)
                    else:
                        rmed = np.median(dx, axis=0)
                    rmed_n = np.broadcast_to(rmed[None, :], (self.N, self.C))
                else:
                    dg = dx.reshape(self.n_groups, self.G_size, self.C)
                    if np.any(nonfin_mask):
                        d_nan = dg.copy()
                        d_nan[nonfin_mask.reshape(self.n_groups, self.G_size)] = np.nan
                        rmed_g = np.nanmedian(d_nan, axis=1)
                        rmed_g = np.where(np.isfinite(rmed_g), rmed_g, np.float32(0.0))
                    else:
                        rmed_g = np.median(dg, axis=1)
                    rmed_n = np.repeat(rmed_g, self.G_size, axis=0)
                cm = x - rmed_n
            else:
                # Pure-math 'auto' mode: per site, compare cross-site MAD dispersion after
                # sigma-median cancellation vs raw-offset-median cancellation, pick the tighter one.
                cm_sig = (zt - med_n) * self.sd + self.mu
                dx = x - self.mu
                if self.n_groups == 1:
                    if np.any(nonfin_mask):
                        dv = dx[~nonfin_mask]
                        rmed = np.median(dv, axis=0) if dv.shape[0] > 0 else np.zeros(self.C, dtype=np.float32)
                    else:
                        rmed = np.median(dx, axis=0)
                    rmed_n = np.broadcast_to(rmed[None, :], (self.N, self.C))
                    cm_raw = x - rmed_n
                    z_raw = (cm_raw - self.mu) / self.sd
                    v_sig = float(np.median(np.abs((zt[:, 0] - med_n[:, 0])[~nonfin_mask]))) if np.any(~nonfin_mask) else 0.0
                    v_raw = float(np.median(np.abs(z_raw[:, 0][~nonfin_mask]))) if np.any(~nonfin_mask) else 0.0
                    cm = cm_raw if v_raw < v_sig else cm_sig
                else:
                    dg = dx.reshape(self.n_groups, self.G_size, self.C)
                    if np.any(nonfin_mask):
                        d_nan = dg.copy()
                        d_nan[nonfin_mask.reshape(self.n_groups, self.G_size)] = np.nan
                        rmed_g = np.nanmedian(d_nan, axis=1)
                        rmed_g = np.where(np.isfinite(rmed_g), rmed_g, np.float32(0.0))
                    else:
                        rmed_g = np.median(dg, axis=1)
                    rmed_n = np.repeat(rmed_g, self.G_size, axis=0)
                    cm_raw = x - rmed_n
                    z_raw = (cm_raw - self.mu) / self.sd
                    d_sig = np.abs(zt[:, 0] - med_n[:, 0]).reshape(self.n_groups, self.G_size)
                    d_raw = np.abs(z_raw[:, 0]).reshape(self.n_groups, self.G_size)
                    if np.any(nonfin_mask):
                        nf_g = nonfin_mask.reshape(self.n_groups, self.G_size)
                        d_sig = np.where(nf_g, np.nan, d_sig)
                        d_raw = np.where(nf_g, np.nan, d_raw)
                        use_raw_g = np.nanmedian(d_raw, axis=1) < np.nanmedian(d_sig, axis=1)
                    else:
                        use_raw_g = np.median(d_raw, axis=1) < np.median(d_sig, axis=1)
                    use_raw_n = np.repeat(use_raw_g, self.G_size)[:, None]
                    cm = np.where(use_raw_n, cm_raw, cm_sig)
            if np.any(nonfin_mask):
                cm[nonfin_mask] = self.mu[nonfin_mask]
            out["cm_canceled"] = cm.astype(np.float32)
        return out
