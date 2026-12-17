# Horolog Escapement

**MIT License | 100% Pure Mathematical Gearing (`NumPy` + Python stdlib only — zero ML, zero training, zero GPU)**

A standalone, causal, O(1)-per-tick signal-connection diagnostic engine and ocean-physics gear suite built to catch silent sensor failures, coastal flooding, and tsunami waves *before* they cross critical thresholds.

> **Current repository release: v9.1.0.** Modules in this repository have independent version numbers; use the [repository map](REPOSITORY_MAP.md) to find the current entry points and distinguish module versions from release tags.

## Core Modules

- **`horolog_monolith.py` (`v7.3.0`)** — Fused single-pass `MonolithHorolog` engine (`SpatialHealthGuard` + `FractalEscapementArmy` + Horolog Officers/Generals + Grand Marshal). Scaled safely up to `40.96M` gears (`B=512,000` brains, `3.9 GB` RSS, `15.25M` gear-ticks/s) with workhorse `B=102,400` (`8.19M` gears, `19.25M` gear-ticks/s).
- **`tsunami_gear.py` (`v9.1.0`)** — Current coastal alert fusion module; see its source header and release notes for the current gate versions.
- **`compound_flood_gear.py` (`v1.2.0`)** — Physically bounded nonlinear estuary coupling gear (`T_z + Q_log + T_z·tanh(0.5·Q_log) + tanh(0.5·dQ_z)`), avoiding out-of-distribution polynomial blow-ups during hurricane floods.
- **`escapement_command.py`, `escapement_v6.py`, `escapement_one.py`, `horolog_escapement.py`** — Modular command pyramid and legacy single/army reference gears.

See the [repository map](REPOSITORY_MAP.md) for the full module catalog, test entry point, and versioning notes.

Run the certification suite with `python3 tests/test_certification.py`.

## Verified Real-World Ocean Audits (Zero Retuning)

### Problem #4 — 1-Minute Tsunami Separation (`TsunamiBandpassGear v7.6.0`)
- **60-day / 12-station multi-ocean audit (`1,019,520` unseen min, Oct 1 – Nov 29, 2024)**: `132` FP ticks (`0.0129%`), `29` episodes (`0.041 FA/st-day`) vs `3σ |dv|` baseline `82,608` FP ticks (`8.10%`), `3,506` episodes (`4.95 FA/st-day`) — **626× fewer FP ticks, 121× fewer false episodes**; `7/12` stations had `0` FP for all 60 days.
- **Full-year 2024 West Coast audit (`1,917,399` valid unseen min, 5 stations)**: `229` FP ticks (`0.0119%`), `40` episodes (`0.030 FA/st-day`) vs `3σ |dv|` `59,163` ticks (`3,307` episodes) — **258× fewer FP ticks, 83× fewer false episodes**.
- **Edge-case torture**: `0/60` 1-min boat wakes (`+0.30 m`), `0/60` 5-min `NaN` dropouts, `0/60` 120-min `NaN` outages.
- **Real historical tsunamis**: `6/6` **2022 Hunga Tonga** stations (`0` pre-eruption FP); `2/3` **2010 M8.8 Chile** stations (`0` pre-quake FP; SF missed due to stormy Feb 26 calibration threshold `th=22.02` vs `max_cusum=17.72`).

### Problem #2 — Nonlinear Compound Flooding (`CompoundFloodGear v1.1.0`)
Paired live NOAA `hourly_height` + `predictions` with live USGS river discharge (`00060`, cfs), fitted strictly on the first 40% calm hours and tested on the unseen last 60%:
- **St. Johns River / Hurricane Ian (2022, `983` hrs)**: Tide-only `0.246 m` → Linear `0.169 m` → **NL `0.154 m` (`+8.9%` vs linear, `+37.4%` vs tide-only)**.
- **Wilmington / Hurricane Debby (2024, `1,390` hrs)**: Tide-only `0.285 m` → Linear `0.118 m` → **NL `0.112 m` (`+5.1%` vs linear, `+60.7%` vs tide-only, `R² 0.306 → 0.375`)**.
- **Honest open-coast checks**: Cedar Key / Helene (`-0.1%`, pure Gulf wind surge) and Savannah / Helene (`-5.5%`, surge led upstream river crest).

### Problem #1 — Century-Scale Tidal Mismatch (`1899–2024`, `3,617,906` Real Hourly Readings)
Across **12 long-record US stations (418 station-years, 4 coasts)**, coupling observed `ΔMSL` with observed variance amplification (`amp_ratio`) beat standard Linear SLR-Only models on **`11/12` cities for moderate flooding** and **`8/12` cities for minor flooding** (with `12/12` showing positive `99.9th`-percentile extreme tail excess `+2.3 mm` to `+91.7 mm`).
- **Portland, ME**: minor `-26.7% → +0.9%` (`30×` tighter), moderate `-25.1% → +6.9%`
- **San Francisco, CA**: minor `-27.7% → -3.2%` (`8.7×` tighter), moderate `-39.7% → -16.0%`
- **The Battery, NY**: minor `-17.6% → +3.5%` (`5.0×` tighter), moderate `-21.1% → +2.6%` (`8.1×` tighter)
- **Pensacola, FL**: minor `-40.7% → -11.5%`, moderate `-60.2% → -17.9%` (`+91.7 mm` tail excess)
- **Key West, FL (`308.2×` minor flood jump)**: minor `-23.8% → +5.8%`, moderate `-61.9% → -28.1%`

## License
MIT License — `Christopher Daniel Kelley & Soren`
