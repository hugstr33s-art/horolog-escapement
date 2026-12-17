"""
Escapement One (v6.2.0) — The Entire Army in One Self-Contained Pure-Math Tool.
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

Distills the full multi-tier Horolog + EscapementSwarm command architecture into ONE
compact, standalone class with ZERO external Horolog dependency:
  - 5 orthogonal Huber-capped Bartlett-normalized Gear-P laws per stream
    (csd_slow, coh_couple, var_energy, drift_trend, spec_jerk) in float32 SIMD
  - Built-in stationary raw-innovation squad rollup (median + q85, no double-integration!)
  - Built-in calm-calibrated squad CUSUMs (zero feedback runaway)
  - Scales cleanly from the smallest multi-squad unit (N=16, 2x8) to 100,000+ streams.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional
import numpy as np


class EscapementOne:
    LAWS = ("csd_slow", "coh_couple", "var_energy", "drift_trend", "spec_jerk")
    CLEAN = (0, 3, 4)  # csd_slow, drift_trend, spec_jerk

    def __init__(
        self,
        n_streams: int,
        n_channels: int = 2,
        n_squads: Optional[int] = None,
        u_cap: float = 2.0,
        k: float = 0.35,
        h_floor: float = 12.5,
        h_mult: float = 1.45,
        z_clip: float = 3.0,
        adapt_alpha: float = 0.0,
        sq_decay: float = 0.975,
        require_clean_cascade: bool = True,
    ):
        self.N_raw = int(n_streams)
        self.C = int(n_channels)
        self.K = max(2, min(64, int(round(np.sqrt(self.N_raw))))) if n_squads is None else max(1, min(int(n_squads), self.N_raw))
        self.N = int(np.ceil(self.N_raw / self.K) * self.K)
        self.S = self.N // self.K
        self.u_cap = np.float32(u_cap)
        self.k = np.float32(k)
        self.h_floor = np.float32(h_floor)
        self.h_mult = np.float32(h_mult)
        self.z_clip = np.float32(z_clip)
        self.adapt_alpha = np.float32(adapt_alpha)
        self.sq_decay = np.float32(sq_decay)
        self.require_clean_cascade = bool(require_clean_cascade)
        self._ready = False

    def _pad3(self, x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=np.float32)
        if a.ndim == 2:
            a = a[:, :, None]
        if a.shape[0] == self.N:
            return a
        return np.concatenate([a, np.repeat(a[-1:, :, :], self.N - a.shape[0], axis=0)], axis=0)

    def _pad2(self, x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        if a.shape[0] == self.N:
            return a
        return np.concatenate([a, np.repeat(a[-1:, :], self.N - a.shape[0], axis=0)], axis=0)

    @staticmethod
    def _lr(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=1, keepdims=True)
        sd = Xc.std(axis=1)
        r1 = np.clip((Xc[:, :-1] * Xc[:, 1:]).mean(axis=1) / (sd * sd + np.float32(1e-12)), 0.0, 0.80)
        return sd * np.sqrt((np.float32(1.0) + r1) / (np.float32(1.0) - r1)) + np.float32(1e-6)

    def _innovations(self, x: np.ndarray, z_prev: np.ndarray, z_prev2: np.ndarray):
        zt = (x - self.mu) / self.sd
        z0 = np.clip(zt[:, 0], -self.z_clip, self.z_clip)
        half = np.float32(0.5)
        d_csd = ((z0 - z_prev) ** 2) / (z0 * z0 + z_prev * z_prev + half)
        if self.C >= 2:
            z1 = np.clip(zt[:, 1], -self.z_clip, self.z_clip)
            d_coh = ((z0 - self.coh_sgn * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
        else:
            d_coh = np.zeros(self.N, dtype=np.float32)
        d_var = np.log1p(z0 * z0)
        d_dr = z0
        d2 = z0 - np.float32(2.0) * z_prev + z_prev2
        d_jrk = (d2 * d2) / (z0 * z0 + z_prev * z_prev + z_prev2 * z_prev2 + half)
        return z0, (d_csd, d_coh, d_var, d_dr, d_jrk)

    def _squad_stats(self, raw_tuple) -> np.ndarray:
        # Stationary squad packet (5, K): robust median + q85 blend (spike-immune!)
        out = np.empty((5, self.K), dtype=np.float32)
        for i, r in enumerate(raw_tuple):
            m = r.reshape(self.K, self.S)
            out[i] = np.float32(0.5) * (np.median(m, axis=1) + np.quantile(m, 0.85, axis=1))
        return out

    def fit(self, calm: np.ndarray) -> "EscapementOne":
        a = self._pad3(calm)
        T = a.shape[1]
        if T < 16:
            raise ValueError(f"Need T >= 16 calm ticks, got {T}")
        self.mu = a.mean(axis=1)
        self.sd = a.std(axis=1) + np.float32(1e-8)
        Zc = (a - self.mu[:, None, :]) / self.sd[:, None, :]
        z0 = np.clip(Zc[:, :, 0], -self.z_clip, self.z_clip)

        half = np.float32(0.5)
        csd_c = ((z0[:, 1:] - z0[:, :-1]) ** 2) / (z0[:, 1:] ** 2 + z0[:, :-1] ** 2 + half)
        if self.C >= 2:
            z1 = np.clip(Zc[:, :, 1], -self.z_clip, self.z_clip)
            r0 = (z0 * z1).mean(axis=1)
            self.coh_use = np.abs(r0) >= np.float32(0.45)
            self.coh_sgn = np.where(r0 >= 0, np.float32(1.0), np.float32(-1.0))
            coh_c = ((z0 - self.coh_sgn[:, None] * z1) ** 2) / (z0 * z0 + z1 * z1 + half)
        else:
            self.coh_use = np.zeros(self.N, dtype=bool)
            self.coh_sgn = np.ones(self.N, dtype=np.float32)
            coh_c = np.zeros((self.N, T), dtype=np.float32)

        var_c = np.log1p(z0 * z0)
        d2 = z0[:, 2:] - np.float32(2.0) * z0[:, 1:-1] + z0[:, :-2]
        jrk_c = (d2 * d2) / (z0[:, 2:] ** 2 + z0[:, 1:-1] ** 2 + z0[:, :-2] ** 2 + half)

        # Baselines (direction: CSD drops, others rise)
        self.base_mu = [csd_c.mean(axis=1), coh_c.mean(axis=1), var_c.mean(axis=1), np.zeros(self.N, dtype=np.float32), jrk_c.mean(axis=1)]
        self.base_lr = [self._lr(csd_c), self._lr(coh_c), self._lr(var_c), self._lr(z0), self._lr(jrk_c)]

        # Calibrate soldier thresholds + built-in squad CUSUMs in ONE pass (no external Horolog!)
        self.g = [np.zeros(self.N, dtype=np.float32) for _ in range(5)]
        self.g_dm = np.zeros(self.N, dtype=np.float32)
        mx = [np.zeros(self.N, dtype=np.float32) for _ in range(5)]
        sq_hist = []

        for t in range(2, T):
            raw = (csd_c[:, t - 1], coh_c[:, t], var_c[:, t], z0[:, t], jrk_c[:, t - 2])
            sq_hist.append(self._squad_stats(raw))
            for i in range(5):
                if i == 0:
                    u = (self.base_mu[i] - raw[i]) / self.base_lr[i]
                elif i == 3:
                    u = raw[i] / self.base_lr[i]
                    u_c = np.clip(u, -self.u_cap, self.u_cap)
                    self.g[3] = np.maximum(0.0, self.g[3] + u_c - self.k)
                    self.g_dm = np.maximum(0.0, self.g_dm - u_c - self.k)
                    mx[3] = np.maximum(mx[3], np.maximum(self.g[3], self.g_dm))
                    continue
                else:
                    u = (raw[i] - self.base_mu[i]) / self.base_lr[i]
                u_c = np.clip(u, -self.u_cap, self.u_cap)
                self.g[i] = np.maximum(0.0, self.g[i] + u_c - self.k)
                mx[i] = np.maximum(mx[i], self.g[i])

        cal_boost = np.float32(1.0 + 3.0 / max(8.0, float(T)))
        self.th = [np.maximum(self.h_floor * cal_boost, self.h_mult * m) for m in mx]
        # Squad-level baselines (5, K)
        sq_arr = np.stack(sq_hist, axis=1)  # (5, T-2, K)
        self.sq_mu = sq_arr.mean(axis=1)
        self.sq_sd = sq_arr.std(axis=1) + np.float32(1e-4)
        self.sq_g = np.zeros((5, self.K), dtype=np.float32)
        self.sq_gm = np.zeros(self.K, dtype=np.float32)
        sq_mx = np.zeros((5, self.K), dtype=np.float32)
        for ti in range(sq_arr.shape[1]):
            for i in range(5):
                z = (self.sq_mu[i] - sq_arr[i, ti]) / self.sq_sd[i] if i == 0 else (sq_arr[i, ti] - self.sq_mu[i]) / self.sq_sd[i]
                zc = np.clip(z, -np.float32(2.5), np.float32(3.0))
                self.sq_g[i] = np.maximum(0.0, self.sq_decay * self.sq_g[i] + zc - np.float32(0.5))
                if i == 3:
                    self.sq_gm = np.maximum(0.0, self.sq_decay * self.sq_gm - zc - np.float32(0.5))
                    sq_mx[3] = np.maximum(sq_mx[3], np.maximum(self.sq_g[3], self.sq_gm))
                else:
                    sq_mx[i] = np.maximum(sq_mx[i], self.sq_g[i])
        self.sq_th = np.maximum(np.float32(8.0) * cal_boost, np.float32(1.5) * sq_mx)

        # Reset runtime states
        self.g = [np.zeros(self.N, dtype=np.float32) for _ in range(5)]
        self.g_dm[:] = 0.0
        self.sq_g[:] = 0.0
        self.sq_gm[:] = 0.0
        self.z_prev = z0[:, -1].copy()
        self.z_prev2 = z0[:, -2].copy()
        self._ready = True
        return self

    def step(self, sample: np.ndarray) -> Dict[str, Any]:
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        x = self._pad2(sample)
        z0, raw = self._innovations(x, self.z_prev, self.z_prev2)

        # 1. Update soldiers (5 orthogonal laws)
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

        # 2. Update built-in stationary squad council (ZERO external Horolog needed!)
        sq_now = self._squad_stats(raw)
        sq_votes = np.zeros(self.K, dtype=np.int32)
        active_laws: List[str] = []
        clean_hits = 0
        for i in range(5):
            z = (self.sq_mu[i] - sq_now[i]) / self.sq_sd[i] if i == 0 else (sq_now[i] - self.sq_mu[i]) / self.sq_sd[i]
            zc = np.clip(z, -np.float32(2.5), np.float32(3.0))
            self.sq_g[i] = np.maximum(0.0, self.sq_decay * self.sq_g[i] + zc - np.float32(0.5))
            if i == 3:
                self.sq_gm = np.maximum(0.0, self.sq_decay * self.sq_gm - zc - np.float32(0.5))
                hit = np.maximum(self.sq_g[3], self.sq_gm) > self.sq_th[3]
            else:
                hit = self.sq_g[i] > self.sq_th[i]
            if np.any(hit):
                active_laws.append(self.LAWS[i])
                if i in self.CLEAN:
                    clean_hits += 1
                sq_votes += hit.astype(np.int32)

        flagged_streams = int(np.sum(votes[: self.N_raw] >= 2))
        flagged_squads = [int(i) for i in np.nonzero(sq_votes >= 2)[0]]
        has_struct = ("csd_slow" in active_laws) or ("spec_jerk" in active_laws)
        cas_ok = (has_struct and (flagged_streams >= 1 or len(active_laws) >= 4)) if self.require_clean_cascade else True
        if len(active_laws) >= 3 and len(flagged_squads) >= max(2, self.K // 2) and cas_ok:
            state = "FLEET_CASCADE"
        elif len(flagged_squads) >= 1 and (clean_hits >= 2 or (flagged_streams >= 1 and len(active_laws) >= 2)):
            state = "LOCAL_FAULT"
        elif len(active_laws) >= 2:
            state = "WATCH"
        else:
            state = "CALM"

        # Conditional slow baseline adaptation on quiet streams only
        if self.adapt_alpha > 0.0:
            keep = votes < 2
            if np.any(keep):
                a = self.adapt_alpha
                self.mu[keep] = (np.float32(1.0) - a) * self.mu[keep] + a * x[keep]

        self.z_prev2 = self.z_prev
        self.z_prev = z0
        return {
            "command_state": state,
            "flagged_streams": flagged_streams,
            "n_streams": self.N_raw,
            "flagged_squads": flagged_squads,
            "active_laws": active_laws,
        }


if __name__ == "__main__":
    rng = np.random.default_rng(312)
    N = 16  # Smallest clean multi-squad army: 2 squads x 8 streams = 80 gears, ZERO external Horolog!
    calm = rng.standard_normal((N, 128, 2), dtype=np.float32)
    calm[:, :, 1] = 0.8 * calm[:, :, 0] + 0.6 * calm[:, :, 1]
    unit = EscapementOne(n_streams=N, n_channels=2, n_squads=2).fit(calm)
    print(f"=== ESCAPEMENT ONE (NO EXTERNAL HOROLOG) | N={N} (2 squads x 8 = {N*5} gears) ===")
    for t in range(60):
        x = rng.standard_normal((N, 2), dtype=np.float32)
        x[:, 1] = 0.8 * x[:, 0] + 0.6 * x[:, 1]
        if t < 20:
            spk = rng.random(N) < 0.02
            ns = int(spk.sum())
            if ns:
                x[spk, 0] += (rng.choice([-1.0, 1.0], ns) * rng.uniform(5.0, 9.0, ns)).astype(np.float32)
            ph = "SPIKES  "
        elif t < 40:
            x[:8, 0] += np.float32(3.0)
            x[:8, 1] -= np.float32(2.5)
            ph = "SABOTAGE"
        else:
            k = t - 39
            x *= np.float32(1.0 + 0.04 * k)
            x[:, 0] += np.float32(0.12 * k)
            ph = "CASCADE "
        r = unit.step(x)
        if t in (10, 19, 25, 32, 39, 43, 47, 55, 59):
            print(f"  t={t:>2} [{ph}] | state={r['command_state']:13s} | streams={r['flagged_streams']:>2}/{N} | sq={r['flagged_squads']} | laws={r['active_laws']}")
