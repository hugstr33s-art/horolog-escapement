# Horolog Escapement (v3.3.0)

**Standalone, pure mathematical gearing signal-connection diagnostic engine for humans and AI agents.**  
Freeware / Open-Source (**MIT License**) | Zero ML. Zero training. Zero GPU. Pure NumPy + Python stdlib.

Named after the escapement in a mechanical horolog—the piece that turns raw motion into a diagnosable heartbeat—**Horolog Escapement** monitors multivariate telemetry links across cloud/SRE fleets, emergency coastal buoys, clinical bedside monitors, industrial SCADA, and AI-human connection watchdogs.

---

## Pure Mathematical Gearing Architecture

1. **Batch Window Diagnostics (`diagnose_windows` / `EscapementStream`)**:
   - **Hard Life-Safety Bounds** (enforced before flatline/symmetry checks so a pinned-flat 0 bpm or hazardous reading never masks as a benign dead wire).
   - **Dead-Link Flatline Gate** (`std <= 0.08x` baseline).
   - **Noise-Tolerant Symmetry Locks** (`|r| >= 0.985` + scale lock `0.85..1.18`): catches frozen/replayed buffers, polarity inversions, and time-reversed replays even under 2–5% real-world jitter.
   - **Directed 5-Lag Multi-Channel Structural Engine** (`lags = 1, 2, 4, 8, 16`): catches `CHANNEL_LAG_MIGRATION`, amplitude-preserving `KINETIC_RHYTHMIC_BURST`, monotonic `CREEPING_SLOW_DRIFT`, and `STRUCTURAL_REGIME_SHIFT`.
   - **Order-Statistic Spike-Guarded Surge Gate**: immune to 1–2 tick glitches.

2. **Causal Multi-Gear Streaming Engine (`FastMultiGearStream` v3.3.0)**:
   - **Gear 0 (Micro-Shock & Life-Safety)**: 4-tick Hard-Limit Breach, calm-calibrated 16-tick Flatline (auto-disabled if calm naturally idles flat), Joint Global-Record + Local-Shock Gate, and 2-tick Sustained Shock Gate.
   - **Gear 1 (Fast 16/24/32-Tick Structural & Symmetry Locks)**: Self-periodicity-guarded 24-tick inner-product Symmetry Lock (Replay / Polarity / Time-Reverse), 32-tick Cross-Channel Coupling Break, 16-tick Median Kinetic Burst, and 32-tick Directed Multi-Lag Structural Departure.
   - **Gear 2 (Macro Drift Integrators)**: Calm-calibrated EWMA (`lambda = 0.20`) + two-sided Page's CUSUM (`k = 0.5`).
   - **Gear 4 (Fleet Cohort Resonance)**: Fires when `>= 3` streams experience correlated sub-threshold stress simultaneously.

---

## Verified Real-World Benchmarks (v3.3.0)

### 72-Stream Real-World Causal Streaming Race (Speed vs. Rolling-Z / EWMA / CUSUM)
Strictly causal (zero future lookahead), calibrated on 256-tick calm prefixes, evaluated on 128-tick live incident windows across 3 real-world 24-stream fleets (18 real faults + 54 healthy real streams):

| Real-World Fleet | Best Standard Baseline (Mean TTD) | Horolog Escapement v3.3.0 (Mean TTD) | Speed Gain | Misses | Healthy FPs |
|---|---|---|---|---|---|
| **AWS CloudWatch Outages** (`aws_cloud_24`) | EWMA: `28.8t` (`4/18` FP) / CUSUM: `31.0t` (`6/18` FP) | **`20.2t`** | **`+30.1%` faster** | **`0/6`** | `6/18` |
| **AWS Silent Microservice Bugs** (`aws_silent_bugs_24`) | RollZ: `103.5t` (`4/6` misses) | **`53.5t`** | **`+48.3%` faster** | **`1/6`** | `6/18` |
| **Emergency Coastal Buoys** (`emergency_buoys_24`, blind) | CUSUM: `89.3t` (`3/6` misses, `7/18` FP) | **`19.0t`** | **`+78.7%` faster** | **`0/6`** | `7/18` |

### 6-Field Batch Accuracy Gauntlet (AUROC vs. Standard Industry Baseline)
- **Cloud SRE Outages (Real NAB `aws_cloud_24`)**: `1.0000` (vs `0.9537`)
- **Silent Microservice Bugs (Real NAB `aws_silent_bugs_24`)**: `1.0000` (vs `0.5463`, `+45.4%`)
- **Emergency Coastal Buoys (Real Open-Meteo `emergency_buoys_24`)**: `0.9630` (vs `0.4907`, `+47.2%`)
- **Clinical Bedside Integrity (Noisy + Spikes)**: `0.9815` (vs `0.4444`, `+53.7%`)
- **AI-Human Link Watchdog (Noisy + Spikes)**: `0.8704` (vs `0.5000`, `+37.0%`)
- **Industrial / Grid SCADA (Noisy + Spikes)**: `1.0000` (vs `0.4444`, `+55.6%`)

---

## Quick Start

```bash
# Run built-in 13-check diagnostic & streaming self-test
python3 horolog_escapement.py selftest

# Diagnose an aligned .npz dataset (key 'live' shape [S, N, T, C])
python3 horolog_escapement.py diagnose path/to/data.npz --step 3 --top 10
```

```python
import numpy as np
from horolog_escapement import FastMultiGearStream

stream = FastMultiGearStream(n_primaries=24, n_channels=2)
stream.fit_baseline(calm_data)  # shape (24, 256, 2)

for t in range(live_data.shape[1]):
    report = stream.step_tick(live_data[:, t, :])
    if report["alert_count"] or report["cohort_resonance_alert"]:
        print(report)
```

---

*RESEARCH & DIAGNOSTIC UTILITY — NOT AN FDA-CLEARED OR CERTIFIED LIFE-SAFETY DEVICE.*
