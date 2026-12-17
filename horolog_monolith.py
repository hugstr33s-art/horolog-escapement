"""
Horolog Escapement v7.3.0 — MonolithHorolog (Truly Fused Single-Pass Pure-Math Engine).
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

Replaces the two-object wrapper (SpatialHealthGuard + FractalEscapementArmy) with ONE
single fused, encapsulated class sharing:
  - ONE mu / sd normalization pass (zero duplicate z-scoring or cm_canceled round-trip!)
  - ONE NaN/Inf Poison Shield + Per-Site 'auto' common-mode cancellation straight to z0, z1
  - ONE fused defect pass: Flatline/Sample-and-Hold, Linear-Ramp, Ring-Buffer Replay-Loop
    (v7.0.0), Spatial Orphan, Polarity Flip, Lag-1 Clock-Slip, Cross-Channel Gain-Ratio
  - ONE fused Gear-P hierarchy: 5 laws/stream -> Squad Horologs -> B Brains ->
    O Horolog Officers -> G Horolog Generals -> 1 Grand Horolog Marshal
  - Minimal hot-path allocations (pass detail=True when per-stream defect masks are needed)
"""
from __future__ import annotations
from typing import Any, Dict
import numpy as np

VERSION = "7.3.0"
STATE_NAMES = ("CALM", "WATCH", "LOCAL_FAULT", "FLEET_CASCADE")

def _fast_med(a: np.ndarray, axis: int) -> np.ndarray:
    """Exact median via a single np.sort (much faster than np.median for small axes)."""
    s = np.sort(a, axis=axis)
    n = s.shape[axis]
    h = n // 2
    if n % 2 == 1:
        return np.take(s, h, axis=axis)
    return np.float32(0.5) * (np.take(s, h - 1, axis=axis) + np.take(s, h, axis=axis))


def _fast_sq_med_q85(m: np.ndarray) -> np.ndarray:
    """Exact 0.5 * (median + linear q85) on axis=2 via ONE np.sort (~5x faster than median+quantile)."""
    s = np.sort(m, axis=2)
    n = s.shape[2]
    h = n // 2
    med = s[:, :, h] if (n % 2 == 1) else np.float32(0.5) * (s[:, :, h - 1] + s[:, :, h])
    pos = 0.85 * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    w = np.float32(pos - lo)
    q85 = (np.float32(1.0) - w) * s[:, :, lo] + w * s[:, :, hi]
    return np.float32(0.5) * (med + q85)



class MonolithHorolog:
    """Truly fused, single-pass, zero-ML pure-math signal-connection diagnostic engine."""

    def __init__(
        self,
        n_brains: int,
        n_squads: int = 2,
        squad_size: int = 8,
        n_channels: int = 2,
        brains_per_officer: int = 16,
        officers_per_general: int = 16,
        cancel_mode: str = "auto",
        use_spatial_cancel: bool = True,
        u_cap: float = 2.0,
        k: float = 0.35,
        h_floor: float = 12.5,
        h_mult: float = 1.45,
        z_clip: float = 3.0,
        sq_decay: float = 0.975,
        officer_decay: float = 0.92,
        officer_th: float = 2.5,
        general_decay: float = 0.92,
        general_th: float = 2.0,
        replay_max_lag: int = 6,
    ):
        self.B = int(n_brains)
        self.K = int(n_squads)
        self.S = int(squad_size)
        self.N_unit = self.K * self.S
        self.N = self.B * self.N_unit
        self.C = int(n_channels)
        self.BPO = int(brains_per_officer)
        self.OPG = int(officers_per_general)
        if self.B % self.BPO != 0:
            raise ValueError(f"n_brains ({self.B}) must be divisible by brains_per_officer ({self.BPO})")
        self.O = self.B // self.BPO
        if self.O % self.OPG != 0:
            raise ValueError(f"n_officers ({self.O}) must be divisible by officers_per_general ({self.OPG})")
        self.G = self.O // self.OPG
        if cancel_mode not in ("auto", "sigma", "raw"):
            raise ValueError(f"cancel_mode must be 'auto', 'sigma', or 'raw', got {cancel_mode}")
        self.cancel_mode = cancel_mode
        self.use_spatial_cancel = bool(use_spatial_cancel)

        self.u_cap = np.float32(u_cap)
        self.k = np.float32(k)
        self.h_floor = np.float32(h_floor)
        self.h_mult = np.float32(h_mult)
        self.z_clip = np.float32(z_clip)
        self.sq_decay = np.float32(sq_decay)
        self.off_decay = np.float32(officer_decay)
        self.off_th = np.float32(officer_th)
        self.gen_decay = np.float32(general_decay)
        self.gen_th = np.float32(general_th)
        self.replay_L = max(2, int(replay_max_lag))
        self._ready = False

    @staticmethod
    def _lr(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=1, keepdims=True)
        sd = Xc.std(axis=1)
        r1 = np.clip((Xc[:, :-1] * Xc[:, 1:]).mean(axis=1) / (sd * sd + np.float32(1e-12)), 0.0, 0.80)
        lr = sd * np.sqrt((np.float32(1.0) + r1) / (np.float32(1.0) - r1))
        return np.where(np.isfinite(lr) & (lr > np.float32(1e-6)), lr, np.float32(1.0))

    def fit(self, calm: np.ndarray, chunk_brains: int = 3200) -> "MonolithHorolog":
        """Single-pass fused calibration from calm (B, N_unit, T, C)."""
        arr = np.asarray(calm, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[0] != self.B or arr.shape[1] != self.N_unit or arr.shape[3] != self.C:
            raise ValueError(f"Expected calm ({self.B}, {self.N_unit}, T, {self.C}), got {arr.shape}")
        T = arr.shape[2]
        if T < 16:
            raise ValueError(f"Need T >= 16 calm ticks, got {T}")
        half = np.float32(0.5)

        # Single shared calibration state (NO duplicate mu/sd!)
        self.mu = np.empty((self.N, self.C), dtype=np.float32)
        self.sd = np.empty((self.N, self.C), dtype=np.float32)
        self.inv_sd = np.empty((self.N, self.C), dtype=np.float32)
        self.zero_var = np.zeros(self.N, dtype=bool)
        self.coh_use = np.zeros(self.N, dtype=bool)
        self.coh_sgn = np.ones(self.N, dtype=np.float32)
        self.base_mu = [np.empty(self.N, dtype=np.float32) for _ in range(5)]
        self.base_lr = [np.empty(self.N, dtype=np.float32) for _ in range(5)]
        self.th = [np.empty(self.N, dtype=np.float32) for _ in range(5)]
        self.sq_mu = np.empty((5, self.B, self.K), dtype=np.float32)
        self.sq_sd = np.empty((5, self.B, self.K), dtype=np.float32)
        self.sq_th = np.empty((5, self.B, self.K), dtype=np.float32)

        # Guard calibration arrays
        self.dz0_sd = np.empty(self.N, dtype=np.float32)
        self.amp0_base = np.empty(self.N, dtype=np.float32)
        self.dz1_sd = np.ones(self.N, dtype=np.float32)
        self.amp1_base = np.ones(self.N, dtype=np.float32)
        self.r_diff_calm = np.zeros(self.N, dtype=np.float32)
        self.r_diff_sgn = np.ones(self.N, dtype=np.float32)
        self.prev_d0n = np.zeros(self.N, dtype=np.float32)
        self.prev_d1n = np.zeros(self.N, dtype=np.float32)
        self.c0_ewma = np.zeros(self.N, dtype=np.float32)
        self.cp_ewma = np.zeros(self.N, dtype=np.float32)
        self.cn_ewma = np.zeros(self.N, dtype=np.float32)

        # Single shared history state
        self.z_prev = np.empty(self.N, dtype=np.float32)
        self.z_prev2 = np.empty(self.N, dtype=np.float32)
        self.z1_prev = np.empty(self.N, dtype=np.float32)
        self.prev_x = np.empty((self.N, self.C), dtype=np.float32)
        self.prev_x2 = np.empty(self.N, dtype=np.float32)  # ch0 only needed for d2x ramp check!
        # Compact ch0 ring buffer for Replay-Loop detection (shape: (replay_L, N) float32)
        self.ring_x0 = np.empty((self.replay_L, self.N), dtype=np.float32)
        self._ring_ptr = 0

        cb = max(1, int(chunk_brains))
        for b0 in range(0, self.B, cb):
            b1 = min(self.B, b0 + cb)
            bc = b1 - b0
            n0, n1 = b0 * self.N_unit, b1 * self.N_unit
            nc = n1 - n0
            a = arr[b0:b1].reshape(nc, T, self.C)

            mu = np.nanmean(a, axis=1)
            mu = np.where(np.isfinite(mu), mu, np.float32(0.0))
            sd_raw = np.nanstd(a, axis=1)
            self.zero_var[n0:n1] = ~np.isfinite(sd_raw[:, 0]) | (sd_raw[:, 0] <= np.float32(1e-6))
            sd = np.where(np.isfinite(sd_raw) & (sd_raw > np.float32(1e-6)), sd_raw, np.float32(1.0))
            self.mu[n0:n1] = mu
            self.sd[n0:n1] = sd
            inv_sd = np.float32(1.0) / sd
            self.inv_sd[n0:n1] = inv_sd

            ac = np.where(np.isfinite(a), a, mu[:, None, :])
            Zc = (ac - mu[:, None, :]) * inv_sd[:, None, :]
            z0 = np.clip(Zc[:, :, 0], -self.z_clip, self.z_clip)

            dz0 = np.diff(Zc[:, :, 0], axis=1)
            d0s = dz0.std(axis=1)
            d0s = np.where(np.isfinite(d0s) & (d0s > np.float32(1e-5)), d0s, np.float32(1.0))
            self.dz0_sd[n0:n1] = d0s
            d0ng = np.clip(dz0 / d0s[:, None], -np.float32(8.0), np.float32(8.0))
            a0b = np.mean(np.abs(d0ng), axis=1) + np.float32(0.05)
            self.amp0_base[n0:n1] = np.where(np.isfinite(a0b), a0b, np.float32(0.85))

            csd_c = ((z0[:, 1:] - z0[:, :-1]) ** 2) / (z0[:, 1:] ** 2 + z0[:, :-1] ** 2 + half)
            if self.C >= 2:
                z1 = np.clip(Zc[:, :, 1], -self.z_clip, self.z_clip)
                r0 = (z0 * z1).mean(axis=1)
                self.coh_use[n0:n1] = np.isfinite(r0) & (np.abs(r0) >= np.float32(0.45))
                csgn = np.where(r0 >= 0, np.float32(1.0), np.float32(-1.0))
                self.coh_sgn[n0:n1] = csgn
                coh_c = ((z0 - csgn[:, None] * z1) ** 2) / (z0 * z0 + z1 * z1 + half)

                dz1 = np.diff(Zc[:, :, 1], axis=1)
                d1s = dz1.std(axis=1)
                d1s = np.where(np.isfinite(d1s) & (d1s > np.float32(1e-5)), d1s, np.float32(1.0))
                self.dz1_sd[n0:n1] = d1s
                d0n = dz0 / d0s[:, None]
                d1n = dz1 / d1s[:, None]
                rd = np.mean(d0n * d1n, axis=1)
                self.r_diff_calm[n0:n1] = np.where(np.isfinite(rd), rd, np.float32(0.0))
                self.r_diff_sgn[n0:n1] = np.where(self.r_diff_calm[n0:n1] >= 0, np.float32(1.0), np.float32(-1.0))
                self.prev_d0n[n0:n1] = d0n[:, -1]
                self.prev_d1n[n0:n1] = d1n[:, -1]
                self.c0_ewma[n0:n1] = self.r_diff_calm[n0:n1]
                if d0n.shape[1] >= 2:
                    self.cp_ewma[n0:n1] = np.mean(d0n[:, 1:] * d1n[:, :-1], axis=1)
                    self.cn_ewma[n0:n1] = np.mean(d0n[:, :-1] * d1n[:, 1:], axis=1)
                d1ng = np.clip(d1n, -np.float32(8.0), np.float32(8.0))
                a1b = np.mean(np.abs(d1ng), axis=1) + np.float32(0.05)
                self.amp1_base[n0:n1] = np.where(np.isfinite(a1b), a1b, np.float32(0.85))
                self.z1_prev[n0:n1] = Zc[:, -1, 1]
            else:
                coh_c = np.zeros((nc, T), dtype=np.float32)
                self.z1_prev[n0:n1] = np.float32(0.0)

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
                    sq_t[i] = _fast_sq_med_q85(m)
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

            sq_arr = np.stack(sq_hist, axis=1)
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
                    sg[i] = np.maximum(0.0, self.sq_decay * sg[i] + zc - half)
                    if i == 3:
                        sgm = np.maximum(0.0, self.sq_decay * sgm - zc - half)
                        smx[3] = np.maximum(smx[3], np.maximum(sg[3], sgm))
                    else:
                        smx[i] = np.maximum(smx[i], sg[i])
            self.sq_th[:, b0:b1, :] = np.maximum(np.float32(8.0) * cal_boost, np.float32(1.5) * smx)

            self.z_prev[n0:n1] = z0[:, -1]
            self.z_prev2[n0:n1] = z0[:, -2]
            self.prev_x[n0:n1] = ac[:, -1, :]
            self.prev_x2[n0:n1] = ac[:, -2, 0]
            tail_L = min(self.replay_L, T)
            for l_i in range(self.replay_L):
                self.ring_x0[l_i, n0:n1] = ac[:, -(tail_L - (l_i % tail_L)), 0]

        # Runtime state arrays (single set!)
        self.g = [np.zeros(self.N, dtype=np.float32) for _ in range(5)]
        self.g_dm = np.zeros(self.N, dtype=np.float32)
        self.sq_g = np.zeros((5, self.B, self.K), dtype=np.float32)
        self.sq_gm = np.zeros((self.B, self.K), dtype=np.float32)
        self.off_cusum = np.zeros(self.O, dtype=np.float32)
        self.gen_cusum = np.zeros(self.G, dtype=np.float32)

        self.flat_streak = np.zeros(self.N, dtype=np.int32)
        self.flat_ewma = np.zeros(self.N, dtype=np.float32)
        self.ramp_streak = np.zeros(self.N, dtype=np.int32)
        self.replay_streak = np.zeros(self.N, dtype=np.int32)
        self.pol_streak = np.zeros(self.N, dtype=np.int32)
        self.slip_streak = np.zeros(self.N, dtype=np.int32)
        self.gain_streak = np.zeros(self.N, dtype=np.int32)
        self.amp0_ewma = self.amp0_base.copy()
        self.amp1_ewma = self.amp1_base.copy()
        self._ready = True
        return self

    def step(self, sample: np.ndarray, detail: bool = False) -> Dict[str, Any]:
        """Single fused pass: Guard + Cancel + 5 Gear-P laws + Squads + Brains + Officers + Generals + Marshal."""
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        half = np.float32(0.5)
        x_raw = np.asarray(sample, dtype=np.float32).reshape(self.N, self.C)

        # 1. NaN / Inf Poison Shield
        nonfin = ~np.all(np.isfinite(x_raw), axis=1)
        x = np.where(np.isfinite(x_raw), x_raw, self.prev_x)
        has_nf = bool(np.any(nonfin))

        # 2. ONE normalization + optional per-site common-mode cancellation straight to zc (ZERO round-trip!)
        dx = x - self.mu
        zt = dx * self.inv_sd
        if not self.use_spatial_cancel:
            zc = zt.copy()
            if has_nf:
                zc[nonfin] = np.float32(0.0)
            orph = np.zeros(self.N, dtype=bool)
        else:
            zg = zt.reshape(self.B, self.N_unit, self.C)
            if has_nf:
                z_nan = zg.copy()
                z_nan[nonfin.reshape(self.B, self.N_unit)] = np.nan
                med_sig = np.nanmedian(z_nan, axis=1)
                med_sig = np.where(np.isfinite(med_sig), med_sig, np.float32(0.0))
                mad_sig = np.nanmedian(np.abs(z_nan[:, :, 0] - med_sig[:, None, 0]), axis=1) * np.float32(1.4826) + np.float32(1e-4)
            else:
                med_sig = _fast_med(zg, axis=1)
                mad_sig = _fast_med(np.abs(zg[:, :, 0] - med_sig[:, None, 0]), axis=1) * np.float32(1.4826) + np.float32(1e-4)

            zc_sig = zg - med_sig[:, None, :]
            if self.cancel_mode == "sigma":
                zc = zc_sig.reshape(self.N, self.C)
            else:
                dg = dx.reshape(self.B, self.N_unit, self.C)
                if has_nf:
                    d_nan = dg.copy()
                    d_nan[nonfin.reshape(self.B, self.N_unit)] = np.nan
                    rmed = np.nanmedian(d_nan, axis=1)
                    rmed = np.where(np.isfinite(rmed), rmed, np.float32(0.0))
                else:
                    rmed = _fast_med(dg, axis=1)
                zc_raw = ((dg - rmed[:, None, :]).reshape(self.N, self.C)) * self.inv_sd
                if self.cancel_mode == "raw":
                    zc = zc_raw
                else:
                    ds = np.abs(zc_sig[:, :, 0])
                    dr = np.abs(zc_raw[:, 0]).reshape(self.B, self.N_unit)
                    if has_nf:
                        nfg = nonfin.reshape(self.B, self.N_unit)
                        use_raw = np.nanmedian(np.where(nfg, np.nan, dr), axis=1) < np.nanmedian(np.where(nfg, np.nan, ds), axis=1)
                    else:
                        use_raw = _fast_med(dr, axis=1) < _fast_med(ds, axis=1)
                    zc = np.where(np.repeat(use_raw, self.N_unit)[:, None], zc_raw, zc_sig.reshape(self.N, self.C))

            if has_nf:
                zc[nonfin] = np.float32(0.0)

            # 3. Fused Defect Checks (single pass over x and zc!)
            mad_n = np.repeat(mad_sig, self.N_unit)
            orph = (np.abs(zc_sig[:, :, 0].reshape(self.N)) / mad_n > np.float32(4.5)) & (~nonfin)

        x0 = x[:, 0]
        px0 = self.prev_x[:, 0]
        flat_now = (np.abs(x0 - px0) < np.float32(1e-5)) & (~nonfin)
        self.flat_streak = np.where(flat_now, self.flat_streak + 1, 0)
        self.flat_ewma = np.float32(0.85) * self.flat_ewma + np.float32(0.15) * flat_now.astype(np.float32)
        flat_m = (self.flat_streak >= 6) | (self.flat_ewma > np.float32(0.68))

        ramp_now = (np.abs(x0 - np.float32(2.0) * px0 + self.prev_x2) < np.float32(1e-4)) & (~flat_now) & (~nonfin)
        self.ramp_streak = np.where(ramp_now, self.ramp_streak + 1, 0)
        ramp_m = self.ramp_streak >= 6

        # v7.2.0 Quantization-safe Ring-Buffer Replay-Loop Guard (lags 2..replay_L)
        rep_now = np.zeros(self.N, dtype=bool)
        r_min = self.ring_x0[0].copy()
        r_max = self.ring_x0[0].copy()
        for l_i in range(1, self.replay_L):
            rv = self.ring_x0[l_i]
            r_min = np.minimum(r_min, rv)
            r_max = np.maximum(r_max, rv)
        for l_i in range(2, self.replay_L + 1):
            slot = (self._ring_ptr - l_i) % self.replay_L
            prev_slot = (self._ring_ptr - l_i - 1) % self.replay_L
            # Require genuine non-constant step transition at the matched historical slot
            rep_now |= (
                (np.abs(x0 - self.ring_x0[slot]) < np.float32(1e-4))
                & (np.abs(px0 - self.ring_x0[prev_slot]) < np.float32(1e-4))
                & (np.abs(self.ring_x0[slot] - self.ring_x0[prev_slot]) > np.float32(1e-4))
            )
        ring_active = (r_max - r_min) > np.maximum(np.float32(1e-3), np.float32(0.05) * self.sd[:, 0])
        rep_now &= ring_active & (~flat_now) & (~nonfin)
        self.replay_streak = np.where(rep_now, self.replay_streak + 1, np.maximum(0, self.replay_streak - 1))
        replay_m = self.replay_streak >= 3

        # Coupled checks directly on canceled zc (ZERO recompute!)
        z0 = np.clip(zc[:, 0], -self.z_clip, self.z_clip)
        dz0 = zc[:, 0] - self.z_prev
        d0n = np.clip(dz0 / self.dz0_sd, -np.float32(4.0), np.float32(4.0))
        d0ng = np.abs(np.clip(dz0 / self.dz0_sd, -np.float32(8.0), np.float32(8.0)))
        valid_g = (~nonfin) & (~flat_now) & (~ramp_now) & (~self.zero_var)
        self.amp0_ewma = np.where(valid_g, np.float32(0.86) * self.amp0_ewma + np.float32(0.14) * d0ng, self.amp0_ewma)
        rel0 = self.amp0_ewma / self.amp0_base

        if self.C >= 2:
            z1 = np.clip(zc[:, 1], -self.z_clip, self.z_clip)
            dz1 = zc[:, 1] - self.z1_prev
            d1n = np.clip(dz1 / self.dz1_sd, -np.float32(4.0), np.float32(4.0))
            pol_now = (np.abs(self.r_diff_calm) >= np.float32(0.45)) & ((self.r_diff_calm * dz0 * dz1) < np.float32(-0.20)) & (~nonfin)
            self.pol_streak = np.where(pol_now, self.pol_streak + 1, np.maximum(0, self.pol_streak - 1))
            pol_m = self.pol_streak >= 3

            vc = (~nonfin) & (~flat_now)
            self.c0_ewma = np.where(vc, np.float32(0.80) * self.c0_ewma + np.float32(0.20) * (d0n * d1n), self.c0_ewma)
            self.cp_ewma = np.where(vc, np.float32(0.80) * self.cp_ewma + np.float32(0.20) * (d0n * self.prev_d1n), self.cp_ewma)
            self.cn_ewma = np.where(vc, np.float32(0.80) * self.cn_ewma + np.float32(0.20) * (self.prev_d0n * d1n), self.cn_ewma)
            blag = np.maximum(self.r_diff_sgn * self.cp_ewma, self.r_diff_sgn * self.cn_ewma)
            slip_now = (np.abs(self.r_diff_calm) >= np.float32(0.45)) & (blag > np.float32(0.35)) & ((blag - self.r_diff_sgn * self.c0_ewma) > np.float32(0.30)) & vc
            self.slip_streak = np.where(slip_now, self.slip_streak + 1, np.maximum(0, self.slip_streak - 1))
            slip_m = self.slip_streak >= 5
            self.prev_d0n = np.where(vc, d0n, self.prev_d0n)
            self.prev_d1n = np.where(vc, d1n, self.prev_d1n)

            d1ng = np.abs(np.clip(dz1 / self.dz1_sd, -np.float32(8.0), np.float32(8.0)))
            self.amp1_ewma = np.where(valid_g, np.float32(0.86) * self.amp1_ewma + np.float32(0.14) * d1ng, self.amp1_ewma)
            xch_ratio = rel0 / np.maximum(self.amp1_ewma / self.amp1_base, np.float32(0.05))
            coupled = np.abs(self.r_diff_calm) >= np.float32(0.45)
            d_coh = ((z0 - self.coh_sgn * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
            self.z1_prev = zc[:, 1]
        else:
            pol_m = np.zeros(self.N, dtype=bool)
            slip_m = np.zeros(self.N, dtype=bool)
            xch_ratio = np.ones(self.N, dtype=np.float32)
            coupled = np.zeros(self.N, dtype=bool)
            d_coh = np.zeros(self.N, dtype=np.float32)

        rg = _fast_med(rel0.reshape(self.B, self.N_unit), axis=1)
        rg = np.where(np.isfinite(rg) & (rg > np.float32(1e-3)), rg, np.float32(1.0))
        site_ratio = (rel0 + np.float32(0.05)) / (np.repeat(rg, self.N_unit) + np.float32(0.05))
        gr = np.where(coupled, xch_ratio, site_ratio)
        gain_now = ((gr > np.float32(1.85)) | (gr < np.float32(0.55))) & valid_g
        self.gain_streak = np.where(gain_now, self.gain_streak + 1, np.maximum(0, self.gain_streak - 1))
        gain_m = self.gain_streak >= 9

        # 4. 5 Orthogonal Gear-P Laws directly on canceled z0, z1!
        d_csd = ((z0 - self.z_prev) ** 2) / (z0 * z0 + self.z_prev * self.z_prev + half)
        d_var = np.log1p(z0 * z0)
        d2 = z0 - np.float32(2.0) * self.z_prev + self.z_prev2
        d_jrk = (d2 * d2) / (z0 * z0 + self.z_prev * self.z_prev + self.z_prev2 * self.z_prev2 + half)
        raw = (d_csd, d_coh, d_var, z0, d_jrk)

        votes = np.zeros(self.N, dtype=np.int32)
        law_active = np.zeros((5, self.B), dtype=np.int32)
        sq_votes = np.zeros((self.B, self.K), dtype=np.int32)
        for i in range(5):
            r = raw[i]
            if i == 0:
                u = np.clip((self.base_mu[0] - r) / self.base_lr[0], -self.u_cap, self.u_cap)
                self.g[0] = np.maximum(0.0, self.g[0] + u - self.k)
                votes += (self.g[0] > self.th[0])
            elif i == 3:
                u = np.clip(r / self.base_lr[3], -self.u_cap, self.u_cap)
                self.g[3] = np.maximum(0.0, self.g[3] + u - self.k)
                self.g_dm = np.maximum(0.0, self.g_dm - u - self.k)
                votes += (np.maximum(self.g[3], self.g_dm) > self.th[3])
            else:
                u = np.clip((r - self.base_mu[i]) / self.base_lr[i], -self.u_cap, self.u_cap)
                self.g[i] = np.maximum(0.0, self.g[i] + u - self.k)
                votes += ((self.g[1] > self.th[1]) & self.coh_use) if i == 1 else (self.g[i] > self.th[i])

            # Fused Squad Horolog update right inside same loop (no extra list!)
            m = r.reshape(self.B, self.K, self.S)
            sq_now = _fast_sq_med_q85(m)
            zs = (self.sq_mu[i] - sq_now) / self.sq_sd[i] if i == 0 else (sq_now - self.sq_mu[i]) / self.sq_sd[i]
            zc_s = np.clip(zs, -np.float32(2.5), np.float32(3.0))
            self.sq_g[i] = np.maximum(0.0, self.sq_decay * self.sq_g[i] + zc_s - half)
            if i == 3:
                self.sq_gm = np.maximum(0.0, self.sq_decay * self.sq_gm - zc_s - half)
                hit = np.maximum(self.sq_g[3], self.sq_gm) > self.sq_th[3]
            else:
                hit = self.sq_g[i] > self.sq_th[i]
            law_active[i] = np.any(hit, axis=1).astype(np.int32)
            sq_votes += hit.astype(np.int32)

        # 5. Fused Brain -> Officer -> General -> Marshal
        active_laws = law_active.sum(axis=0)
        clean_laws = law_active[0] + law_active[3] + law_active[4]
        flagged_sq = (sq_votes >= 2).sum(axis=1)
        brain_hits = (votes >= 2).reshape(self.B, self.N_unit).sum(axis=1)

        bs = np.zeros(self.B, dtype=np.int32)
        bs[active_laws >= 2] = 1
        bs[(flagged_sq >= 1) & ((clean_laws >= 2) | ((brain_hits >= 1) & (active_laws >= 2)))] = 2
        bs[(active_laws >= 3) & (flagged_sq >= max(2, self.K // 2)) & ((law_active[0] + law_active[4]) >= 1) & ((brain_hits >= 1) | (active_laws >= 4))] = 3

        bm = bs.reshape(self.O, self.BPO)
        o_loc = np.sum(bm == 2, axis=1)
        o_cas = np.sum(bm == 3, axis=1)
        o_sev = o_loc + o_cas
        o_pkt = (o_loc.astype(np.float32) + np.float32(2.0) * o_cas.astype(np.float32)) / np.float32(self.BPO)
        self.off_cusum = np.maximum(np.float32(0.0), self.off_decay * self.off_cusum + o_pkt)
        os_ = np.zeros(self.O, dtype=np.int32)
        os_[(o_sev >= 1) | (self.off_cusum > np.float32(0.5))] = 1
        os_[(o_sev >= 2) | (self.off_cusum >= self.off_th)] = 2
        os_[(o_cas >= max(2, self.BPO // 2)) & (self.off_cusum >= self.off_th)] = 3

        om = os_.reshape(self.G, self.OPG)
        g_w = np.sum(om >= 1, axis=1)
        g_f = np.sum(om >= 2, axis=1)
        g_c = np.sum(om == 3, axis=1)
        g_pkt = (g_f.astype(np.float32) + np.float32(2.0) * g_c.astype(np.float32)) / np.float32(self.OPG)
        self.gen_cusum = np.maximum(np.float32(0.0), self.gen_decay * self.gen_cusum + g_pkt)
        gs = np.zeros(self.G, dtype=np.int32)
        gs[g_w >= 1] = 1
        gs[(g_f >= 1) | (self.gen_cusum >= self.gen_th)] = 2
        gs[(g_c >= max(2, self.OPG // 4)) | ((g_f >= max(3, self.OPG // 2)) & (self.gen_cusum >= self.gen_th))] = 3

        n_gf, n_gc = int(np.sum(gs >= 2)), int(np.sum(gs == 3))
        ms = 3 if n_gc >= max(2, self.G // 10) else (2 if n_gf >= 1 else (1 if int(np.sum(gs >= 1)) >= 1 else 0))

        # Single in-place state rollover
        self.ring_x0[self._ring_ptr] = x0
        self._ring_ptr = (self._ring_ptr + 1) % self.replay_L
        self.prev_x2 = px0
        self.prev_x = x
        self.z_prev2 = self.z_prev
        self.z_prev = z0

        def_mask = nonfin | orph | flat_m | ramp_m | replay_m | pol_m | slip_m | gain_m
        out: Dict[str, Any] = {
            "marshal_state": STATE_NAMES[ms],
            "marshal_code": ms,
            "brain_states": bs,
            "brain_counts": {STATE_NAMES[c]: int(np.sum(bs == c)) for c in range(4)},
            "officer_states": os_,
            "officer_counts": {STATE_NAMES[c]: int(np.sum(os_ == c)) for c in range(4)},
            "general_states": gs,
            "general_counts": {STATE_NAMES[c]: int(np.sum(gs == c)) for c in range(4)},
            "defect_count": int(def_mask.sum()),
            "flagged_streams": int(np.sum(votes >= 2)),
        }
        if detail:
            out["defects"] = {
                "nonfinite_mask": nonfin,
                "orphan_mask": orph,
                "flat_mask": flat_m,
                "ramp_mask": ramp_m,
                "replay_mask": replay_m,
                "polarity_mask": pol_m,
                "slip_mask": slip_m,
                "gain_mask": gain_m,
                "defect_mask": def_mask,
            }
        return out
