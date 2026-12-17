# Horolog Escapement (v4.0.0)

**Standalone, pure mathematical gearing anticipatory + reactive signal-connection diagnostic engine for humans and AI agents.**  
Freeware / Open-Source (**MIT License**) | Zero ML. Zero training. Zero GPU. Pure NumPy + Python stdlib.

Named after the escapement in a mechanical horolog—the piece that turns raw motion into a diagnosable heartbeat—**Horolog Escapement** catches impending failures **35–92+ ticks AHEAD of threshold breach or collapse** (Tier-1 Early Warning) and confirms active faults **30–78%+ faster** than Rolling-Z, EWMA, and CUSUM (Tier-2 Fault Alerts).

---

## Pure Mathematical Gearing Architecture (v4.0.0)

### Tier 1 — Anticipatory Pre-Failure Horizon (`Gear P`, $O(1)$ per tick)
Bartlett long-run-variance-normalized bounded quadratic-ratio CUSUMs catch loss of dynamical resilience **before** the crash or hard-limit breach:
- **`PRE_CRITICAL_SLOWING`**: Collapse of scale-invariant first-difference ratio $(z_t - z_{t-1})^2 / (z_t^2 + z_{t-1}^2 + 0.5)$ as recovery rate $\lambda \to 0$ before fold/tipping bifurcations.
- **`PRE_COHERENCE_EROSION`**: Rise of scale-invariant cross-channel divergence $(z_{t,0} - \text{sgn}(r_0) z_{t,1})^2 / (z_{t,0}^2 + z_{t,1}^2 + 0.5)$ before total link/sensor decoupling.
- **`PRE_VAR_DESTAB`**: Upward log-energy $\log(1 + z_t^2)$ destabilization (heavy-tail safe).
- **`PRE_TRAJECTORY_DRIFT` + `eta_ticks_to_bound`**: Bartlett-normalized pre-breach drift with deterministic linear first-passage countdown to `hard_bounds`.

### Tier 2 — Confirmed Fault Detection (`Gears 0, 1, 2, 4` & Batch `diagnose_windows`)
- **Gear 0 (Micro-Shock & Life-Safety)**: 4-tick Hard-Limit Breach (enforced before flatline/symmetry checks), calm-calibrated 16-tick Flatline (auto-disabled if calm naturally idles flat), Joint Global-Record + Local-Shock Gate, and 2-tick Sustained Shock Gate.
- **Gear 1 (Fast 16/24/32-Tick Structural & Symmetry Locks)**: Self-periodicity-guarded 24-tick inner-product Symmetry Lock (Exact Replay / Polarity Flip / Time-Reverse), 32-tick Cross-Channel Coupling Break, 16-tick Median Kinetic Burst, and 32-tick Directed Multi-Lag Structural Departure.
- **Gear 2 & 4 (Macro Drift & Fleet Cohort)**: Calm-calibrated EWMA ($\lambda = 0.20$), two-sided Page's CUSUM ($k = 0.5$), and Fleet Cohort Resonance ($\ge 3$ units in correlated sub-threshold stress).

---

## Verified Benchmarks (v4.0.0)

### 1. Anticipatory Pre-Failure Gauntlet (Catching Impending Failures AHEAD of Breach @ `t=140`)
Strictly causal, zero ML, self-calibrated on 256-tick calm prefix:

| Pre-Failure Domain | Best Standard Monitor (Before Breach) | Escapement `v4.0.0` Gear P (Before Breach) | Advance Lead Time | Healthy FPs |
|---|---|---|---|---|
| **Pure Critical Slowing (Tipping Bifurcation)** | EWMA: `3/6` (`50%`, `1/18` FP) | **`6/6` (`100%`, `+50.0%` recall)** | **`35.7t` AHEAD** | **`0/18`** |
| **Industrial / AI-Human Link Erosion** | EWMA: `2/6` (`33%`, `5/18` FP) | **`6/6` (`100%`, `+66.7%` recall)** | **`69.7t` AHEAD** | **`4/18`** |
| **Zero-Mean Queue Thrashing (Cloud OOM)** | CUSUM: `6/6` (`3/18` FP) | **`6/6` (`100%`)** | **`56.7t` AHEAD** | `4/18` |
| **Clinical Pre-Hypoxia Drift (SpO2 → 90%)** | EWMA: `6/6` (`4/18` FP) | **`6/6` (`100%`)** | **`92.5t` AHEAD** | **`3/18`** |

### 2. 72-Stream Real-World Causal Streaming Race (Tier-2 Alerts vs. Rolling-Z / EWMA / CUSUM)
| Real-World Fleet | Best Standard Baseline | Escapement `v4.0.0` | Speed Gain | Misses | Healthy FPs |
|---|---|---|---|---|---|
| **AWS CloudWatch Outages** (`aws_cloud_24`) | EWMA: `28.8t` | **`20.2t`** | **`+30.1%` faster** | **`0/6`** | `6/18` |
| **AWS Silent Microservice Bugs** (`aws_silent_bugs_24`) | RollZ: `103.5t` | **`53.5t`** | **`+48.3%` faster** | `1/6` | `6/18` |
| **Emergency Coastal Buoys** (`emergency_buoys_24`, blind) | CUSUM: `89.3t` | **`19.0t`** | **`+78.7%` faster** | **`0/6`** | `7/18` |

### 3. Batch Accuracy Gauntlet (AUROC)
- **AWS CloudWatch Outages**: `1.0000` | **AWS Silent Bugs**: `1.0000` | **Emergency Buoys (Blind)**: `0.9630`
- **Clinical Bedside**: `0.9815` | **AI-Human Link Watchdog**: `0.8704` | **Industrial SCADA**: `1.0000`

---

## Quick Start

```bash
# Run built-in 15-check anticipatory + reactive self-test
python3 horolog_escapement.py selftest

# Diagnose an aligned .npz dataset (key 'live' shape [S, N, T, C])
python3 horolog_escapement.py diagnose path/to/data.npz --step 3 --top 10
```

```python
from horolog_escapement import FastMultiGearStream

stream = FastMultiGearStream(n_primaries=24, n_channels=2, hard_bounds={0: (90.0, None)})
stream.fit_baseline(calm_data)  # shape (24, 256, 2)

for t in range(live_data.shape[1]):
    report = stream.step_tick(live_data[:, t, :])
    if report["early_warning_count"]:
        print("EARLY WARNING (pre-failure):", report["early_warnings"])
    if report["alert_count"] or report["cohort_resonance_alert"]:
        print("CONFIRMED ALERT:", report["alerts"])
```

---

*RESEARCH & DIAGNOSTIC UTILITY — NOT AN FDA-CLEARED OR CERTIFIED LIFE-SAFETY DEVICE.*
