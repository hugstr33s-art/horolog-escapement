# Horolog Escapement (`v7.1.0`)

Standalone, **100% pure mathematical gearing** signal-connection diagnostic engine (zero ML, zero training, zero GPU — pure NumPy + Python stdlib).

Created by **Christopher Daniel Kelley** & **Soren**.

## What's New in `v7.1.0` (`v4.1.0` -> `v7.1.0`)

- **`MonolithHorolog` (`horolog_monolith.py`) — Single-Sort Pure-NumPy Kernel:**
  - Replaces `np.median` + `np.quantile` with exact single-sort pure-NumPy kernels (`_fast_sq_med_q85 = 4.99x` faster, `max_diff = 4.77e-07`).
  - Pushes **`4,096,000` live gears** (`819,200` streams, `51,200` brains, `3,200` Officers, `200` Generals, `1` Marshal) to **`16.88M gear-ticks/s`** (`1.76x` faster, `fit 7.62s`, `764.9 MB` peak RSS) while preserving **`160/160` replay-loop (`0` FP)** and **`0/16` raw storm cascades**.
- **Hierarchical Command (`escapement_command.py`):** Multi-tier Marshal -> General -> Officer -> Brain fractal supervision built cleanly on top of pure-math gearing.
- **`FractalEscapementArmy` (`escapement_v6.py`) & `EscapementOne` (`escapement_one.py`):** Runs `B` completely autonomous `EscapementOne` brains simultaneously in pure vectorized NumPy `float32` SIMD with zero external Horolog dependency.
  - Internal `NaN`/`Inf` and zero-variance calm guards inside both `FractalEscapementArmy` and `SpatialHealthGuard`.
- **Hardened `SpatialHealthGuard` (`v6.3.0` -> `v6.6.0`, 100% Pure Math):**
  - Per-site vectorized spatial cancellation & Cross-Channel Gain-Ratio Guard (`93.2%` `2.2x` / `99.2%` `0.3x` catch at `0.04%` FP on `100,000` streams inside a `+10σ` storm — `309x` FP cut vs `v6.5.0`).
  - Common-mode storm cancellation (`55 -> 1` false `FLEET_CASCADE` under `+10.46σ / -8.48σ` waves), `9/9` defects caught (`0/1,591` FP), `16/16` blinded streams caught, `NaN`/`Inf` isolation (`160 -> 0`), ramp-spoof & freeze guards (`8/8`, `0/152` FP), and lag-1 clock-slip guard.
- **`horolog_escapement.py` (`v5.1.0`):** **`19/19` selftest PASS**.

## Quick Verification

```bash
python3 horolog_escapement.py selftest
python3 escapement_one.py
python3 escapement_v6.py
python3 escapement_command.py
python3 horolog_monolith.py
```

## License

MIT License — see `LICENSE`.
