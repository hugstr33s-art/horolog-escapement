"""
Horolog Escapement v6.9.0 — Enclosed Fractal Horolog Command Hierarchy.
MIT License | 100% Pure Mathematical Gearing (NumPy + stdlib only, zero ML, zero GPU).

Reconsolidates the entire multi-tier fleet into ONE single enclosed unit:
  Streams (N) -> 5 orthogonal Huber-capped Bartlett Gear-P laws per stream (5*N gears)
    -> Squads (K per brain, stationary median + q85 Horolog councils)
      -> Autonomous Brains (B EscapementOne units)
        -> Horolog Officers (O = B / brains_per_officer, vectorized quorum + CUSUM watch)
          -> Horolog Generals (G = O / officers_per_general, vectorized division watch)
            -> Grand Horolog Marshal (1 supreme command verdict)

Wrapped behind per-site SpatialHealthGuard (v6.7.0) inside EnclosedHorologCommand.
One .fit(calm) and one .step(sample) call runs the entire hierarchy in pure float32 SIMD.
"""
from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np

from escapement_v6 import FractalEscapementArmy, SpatialHealthGuard

VERSION = "6.9.0"
STATE_NAMES = ("CALM", "WATCH", "LOCAL_FAULT", "FLEET_CASCADE")


class EnclosedHorologCommand:
    """Single enclosed pure-math command unit wrapping Guard + Army + Officers + Generals + Marshal."""

    def __init__(
        self,
        n_brains: int,
        n_squads: int = 2,
        squad_size: int = 8,
        n_channels: int = 2,
        brains_per_officer: int = 16,
        officers_per_general: int = 16,
        use_spatial_guard: bool = True,
        cancel_mode: str = "auto",
        officer_decay: float = 0.92,
        officer_th: float = 2.5,
        general_decay: float = 0.92,
        general_th: float = 2.0,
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

        self.use_spatial_guard = bool(use_spatial_guard)
        self.officer_decay = np.float32(officer_decay)
        self.officer_th = np.float32(officer_th)
        self.general_decay = np.float32(general_decay)
        self.general_th = np.float32(general_th)

        self.guard: Optional[SpatialHealthGuard] = (
            SpatialHealthGuard(self.N, self.C, group_size=self.N_unit, cancel_mode=cancel_mode) if self.use_spatial_guard else None
        )
        self.army = FractalEscapementArmy(self.B, self.K, self.S, self.C)
        self._ready = False

    def fit(self, calm: np.ndarray, chunk_brains: int = 3200) -> "EnclosedHorologCommand":
        """Fit Guard + Army + reset Officer/General/Marshal CUSUM registers from calm (B, N_unit, T, C)."""
        arr = np.asarray(calm, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[0] != self.B or arr.shape[1] != self.N_unit or arr.shape[3] != self.C:
            raise ValueError(f"Expected calm ({self.B}, {self.N_unit}, T, {self.C}), got {arr.shape}")
        if self.guard is not None:
            self.guard.fit(arr.reshape(self.N, arr.shape[2], self.C))
        self.army.fit(arr, chunk_brains=chunk_brains)

        # Pure-math Officer & General watch registers (O and G float32 accumulators — tiny RAM!)
        self.off_cusum = np.zeros(self.O, dtype=np.float32)
        self.gen_cusum = np.zeros(self.G, dtype=np.float32)
        self._ready = True
        return self

    def step(self, sample: np.ndarray) -> Dict[str, Any]:
        """Step the entire enclosed hierarchy forward 1 tick (zero Python loops)."""
        if not self._ready:
            raise RuntimeError("Call fit() before step().")
        x = np.asarray(sample, dtype=np.float32).reshape(self.N, self.C)

        guard_out: Optional[Dict[str, Any]] = None
        if self.guard is not None:
            guard_out = self.guard.step(x, return_cm_canceled=True)
            x_clean = guard_out["cm_canceled"]
        else:
            x_clean = x

        army_out = self.army.step(x_clean)
        b_states = army_out["states"]  # (B,) int32 in {0,1,2,3}

        # --- Horolog Officer Tier (vectorized over O officers, each commanding BPO brains) ---
        b_mat = b_states.reshape(self.O, self.BPO)
        off_loc = np.sum(b_mat == 2, axis=1).astype(np.int32)
        off_cas = np.sum(b_mat == 3, axis=1).astype(np.int32)
        off_sev = np.sum(b_mat >= 2, axis=1).astype(np.float32)
        # Officer signal: fraction of subordinate brains in fault/cascade, boosted by cascade consensus
        off_pkt = (off_loc.astype(np.float32) + np.float32(2.0) * off_cas.astype(np.float32)) / np.float32(self.BPO)
        self.off_cusum = np.maximum(np.float32(0.0), self.officer_decay * self.off_cusum + off_pkt)

        # Officer state: 0=CALM, 1=WATCH (single sniper brain), 2=LOCAL_FAULT (sustained/multi), 3=DIVISION_CASCADE
        off_states = np.zeros(self.O, dtype=np.int32)
        off_states[(off_sev >= 1.0) | (self.off_cusum > np.float32(0.5))] = 1
        off_states[(off_sev >= 2.0) | (self.off_cusum >= self.officer_th)] = 2
        off_states[(off_cas >= max(2, self.BPO // 2)) & (self.off_cusum >= self.officer_th)] = 3

        # --- Horolog General Tier (vectorized over G generals, each commanding OPG officers) ---
        o_mat = off_states.reshape(self.G, self.OPG)
        gen_watch = np.sum(o_mat >= 1, axis=1).astype(np.int32)
        gen_fault = np.sum(o_mat >= 2, axis=1).astype(np.int32)
        gen_cas = np.sum(o_mat == 3, axis=1).astype(np.int32)
        gen_pkt = (gen_fault.astype(np.float32) + np.float32(2.0) * gen_cas.astype(np.float32)) / np.float32(self.OPG)
        self.gen_cusum = np.maximum(np.float32(0.0), self.general_decay * self.gen_cusum + gen_pkt)

        gen_states = np.zeros(self.G, dtype=np.int32)
        gen_states[gen_watch >= 1] = 1
        gen_states[(gen_fault >= 1) | (self.gen_cusum >= self.general_th)] = 2
        gen_states[(gen_cas >= max(2, self.OPG // 4)) | ((gen_fault >= max(3, self.OPG // 2)) & (self.gen_cusum >= self.general_th))] = 3

        # --- Grand Horolog Marshal (1 supreme enclosed verdict) ---
        n_gen_fault = int(np.sum(gen_states >= 2))
        n_gen_cas = int(np.sum(gen_states == 3))
        if n_gen_cas >= max(2, self.G // 10):
            marshal_state = 3
        elif n_gen_fault >= 1:
            marshal_state = 2
        elif int(np.sum(gen_states >= 1)) >= 1:
            marshal_state = 1
        else:
            marshal_state = 0

        res: Dict[str, Any] = {
            "marshal_state": STATE_NAMES[marshal_state],
            "marshal_code": marshal_state,
            "brain_states": b_states,
            "brain_counts": army_out["counts"],
            "officer_states": off_states,
            "officer_counts": {STATE_NAMES[c]: int(np.sum(off_states == c)) for c in range(4)},
            "general_states": gen_states,
            "general_counts": {STATE_NAMES[c]: int(np.sum(gen_states == c)) for c in range(4)},
            "flagged_streams": army_out["flagged_streams"],
            "topology": {
                "brains": self.B,
                "officers": self.O,
                "generals": self.G,
                "streams": self.N,
                "gears": self.N * 5,
            },
        }
        if guard_out is not None:
            res["guard"] = guard_out
        return res
