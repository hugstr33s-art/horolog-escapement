"""
Horolog Escapement — Standalone Battle-Certification Test Suite (v8.6.0).
MIT License | 100% Pure Mathematical Gearing (NumPy + Python stdlib only).

Verifies:
  1. Strict Pure-Math Purity (AST scan: zero ML/GPU/SciPy imports across all .py modules)
  2. Determinism (bitwise-identical outputs across repeated runs)
  3. NaN / Inf / All-NaN Outage Shielding (no crashes, no NaN state leakage)
  4. Spike & Outage Immunity (med5 blocks 1-tick and 2-tick spikes; rearm blocks 120-tick gaps)
  5. Core Detection Proofs across all 3 specialist gears:
       - TsunamiBandpassGear v8.2.0 (wave packet catch, double wake 0 FP, ceiling guard & blindness flag)
       - CompoundFloodGear   v1.1.0 (nonlinear backwater beat + 50x flood OOD boundedness)
       - LevelRampGear       v1.0.2 (twosided step catch, positive ramp catch, spike/NaN 0 FP, ceiling guard)
  6. O(1) Streaming Throughput Check

Run:  python3 tests/test_certification.py
Exit code 0 = BATTLE CERTIFIED.
"""
from __future__ import annotations
import ast
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from tsunami_gear import TsunamiBandpassGear, CoincidenceGate, MeteoCrossGate, CoastAlertFusion, VERSION as TSUNAMI_V
from compound_flood_gear import CompoundFloodGear, VERSION as COMPOUND_V
from level_ramp_gear import LevelRampGear, VERSION as RAMP_V
from cross_channel_gear import CrossChannelGear, VERSION as CROSS_V
from seasonal_river_gear import SeasonalRiverGear, VERSION as RIVER_V
from nexrad_pure import haversine_km, polar_to_latlon
from tornado_vortex_gear import TornadoVortexGear, VortexTracker, wrapped_diff, find_tds_in_pair, project_eta, VERSION as TORNADO_V

BANNED_IMPORTS = {
    "torch", "tensorflow", "keras", "jax", "sklearn", "scipy",
    "xgboost", "lightgbm", "catboost", "cupy", "pyopencl", "numba",
}

RESULTS = []


def check(name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    RESULTS.append((status, name, detail))
    print(f"  [{status}] {name:<54} {detail}")
    if not cond:
        raise AssertionError(f"Certification FAILED: {name} ({detail})")


def test_pure_math_imports():
    py_files = sorted(f for f in os.listdir(HERE) if f.endswith(".py") and f != os.path.basename(__file__))
    bad = []
    for fn in py_files:
        with open(os.path.join(HERE, fn), "r", encoding="utf-8", errors="ignore") as _fh:
            src = _fh.read()
        tree = ast.parse(src, filename=fn)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORTS:
                        bad.append((fn, root))
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORTS:
                    bad.append((fn, root))
    check("1. Pure-math AST import audit (zero ML/GPU/SciPy)", len(bad) == 0, f"{len(py_files)} files scanned, violations={bad}")


def test_tsunami_gear():
    rng = np.random.default_rng(101)
    T_cal, T_ev = 480, 300
    t_cal = np.arange(T_cal, dtype=np.float32)
    t_ev = np.arange(T_cal, T_cal + T_ev, dtype=np.float32)
    tide_cal = 0.8 * np.sin(2 * np.pi * t_cal / 745.0) + rng.normal(0.0, 0.008, T_cal).astype(np.float32)
    tide_ev = 0.8 * np.sin(2 * np.pi * t_ev / 745.0) + rng.normal(0.0, 0.008, T_ev).astype(np.float32)

    g1 = TsunamiBandpassGear(1).fit(tide_cal[None, :])
    g2 = TsunamiBandpassGear(1).fit(tide_cal[None, :])
    c1 = np.array([g1.step(np.array([x]))["cusum"][0] for x in tide_ev])
    c2 = np.array([g2.step(np.array([x]))["cusum"][0] for x in tide_ev])
    check("2a. TsunamiGear determinism (bit-exact)", bool(np.array_equal(c1, c2)), f"max_diff={float(np.max(np.abs(c1-c2))):.1e}")

    g = TsunamiBandpassGear(1).fit(tide_cal[None, :])
    fp_calm = sum(int(g.step(np.array([x]))["alarm"][0]) for x in tide_ev)
    check("2b. TsunamiGear calm tide 0 FP", fp_calm == 0, f"fp={fp_calm}/{T_ev}")

    w = tide_ev.copy()
    w[100:102] += 0.50
    g = TsunamiBandpassGear(1).fit(tide_cal[None, :])
    fp_w2 = sum(int(g.step(np.array([x]))["alarm"][0]) for x in w)
    check("2c. TsunamiGear double 2-min wake immunity", fp_w2 == 0, f"fp={fp_w2} (spike=+0.50m x2)")

    w_nan = tide_ev.copy()
    w_nan[50:170] = np.nan
    w_nan[210] = np.inf
    w_nan[211] = -np.inf
    g = TsunamiBandpassGear(1).fit(tide_cal[None, :])
    outs = [g.step(np.array([x])) for x in w_nan]
    fp_nan = sum(int(o["alarm"][0]) for o in outs)
    all_fin = all(bool(np.isfinite(o["cusum"][0]) and np.isfinite(o["band_dv"][0])) for o in outs)
    check("2d. TsunamiGear 120m NaN + Inf shield", fp_nan == 0 and all_fin, f"fp={fp_nan}, all_finite={all_fin}")

    w_ts = tide_ev.copy()
    w_ts[100:160] += (0.15 * np.sin(2 * np.pi * np.arange(60) / 15.0)).astype(np.float32)
    g = TsunamiBandpassGear(1).fit(tide_cal[None, :])
    lag = next((t - 100 for t, x in enumerate(w_ts) if g.step(np.array([x]))["alarm"][0] and t >= 100), None)
    check("2e. TsunamiGear 15-min tsunami catch (+0.15m)", lag is not None and lag <= 15, f"lag={lag} min")

    all_nan = np.full((2, 120), np.nan, dtype=np.float32)
    g_an = TsunamiBandpassGear(2).fit(all_nan)
    o_an = g_an.step(np.array([1.0, np.nan], dtype=np.float32))
    check("2f. TsunamiGear all-NaN calibration safe", bool(np.all(np.isfinite(o_an["cusum"]))), "zero crash, finite state")

    # Gate 14: Ceiling guard + blindness detection (reproduces 6-min step-hold glitch)
    noisy_cal = tide_cal.copy()
    for k in range(340, 460, 6):
        noisy_cal[k:k+6] = noisy_cal[k] + (0.45 if (k // 6) % 2 == 0 else -0.45)
    g_raw = TsunamiBandpassGear(1).fit(noisy_cal[None, :])
    g_safe = TsunamiBandpassGear(1, max_th_frac=0.90).fit(noisy_cal[None, :])
    expected_ceil = (5.0 - 2.2) / (1.0 - 0.85)
    ceil_ok = abs(float(g_raw.c_ceil) - expected_ceil) < 1e-4
    blind_flagged = bool(g_raw.blind_mask[0]) and float(g_raw.th[0]) > float(g_raw.c_ceil)
    unblinded = (not bool(g_safe.blind_mask[0])) and float(g_safe.th[0]) <= 0.90 * float(g_safe.c_ceil) + 1e-4
    # Gate 2h: Stuck-gauge / flatline & stale-data watchdog
    g_hw = TsunamiBandpassGear(2, flatline_limit=15, stale_limit=15).fit(np.vstack([tide_cal, tide_cal]))
    flat_seen = stale_seen = False
    for _ in range(15):
        o_hw = g_hw.step(np.array([1.234, np.nan], dtype=np.float32))
        flat_seen = flat_seen or bool(o_hw["flatline_mask"][0])
        stale_seen = stale_seen or bool(o_hw["stale_mask"][1])
    check("2h. TsunamiGear flatline & stale health watchdog", flat_seen and stale_seen, f"flat={flat_seen}, stale={stale_seen}")

    # Gate 2i: Multi-station spatial CoincidenceGate
    cg = CoincidenceGate(3, window_min=90, min_stations=2)
    o_s1 = cg.step(np.array([True, False, False]))
    o_s2 = cg.step(np.array([False, True, False]))
    cg2 = CoincidenceGate(3, window_min=90, min_stations=2)
    o_a = cg2.step(np.array([True, False, False]), confirm=np.array([True, False, False]))
    o_b = cg2.step(np.array([False, False, False]), confirm=np.array([False, True, False]))
    check(
        "2j. CoincidenceGate 2-tier confirm (0.80*th)",
        (o_a["single_station_watch"] and not o_a["corroborated_warning"]) and o_b["corroborated_warning"],
        f"pri_only={o_a['corroborated_warning']}, with_confirm={o_b['corroborated_warning']}",
    )
    check(
        "2i. CoincidenceGate single watch vs corroborated",
        (o_s1["single_station_watch"] and not o_s1["corroborated_warning"]) and o_s2["corroborated_warning"],
        f"1st_active={o_s1['active_count']}, 2nd_active={o_s2['active_count']}",
    )

    # Gate 2k: MeteoCrossGate storm / Lamb-squall / quiet classification
    mg = MeteoCrossGate(3, win_steps=10).fit(np.array([[1012.0]*10, [1016.0]*10, [1018.0]*10], dtype=np.float32))
    mg.step(np.array([1012.0, 1016.0, 1018.0], dtype=np.float32), np.array([5.0, 4.0, 3.0], dtype=np.float32))
    mg.step(np.array([995.0, 1014.5, 1017.8], dtype=np.float32), np.array([22.0, 5.0, 3.5], dtype=np.float32))
    mg.step(np.array([995.0, 1014.5, 1017.8], dtype=np.float32), np.array([22.0, 5.0, 3.5], dtype=np.float32))
    om = mg.step(np.array([995.0, 1014.5, 1017.8], dtype=np.float32), np.array([22.0, 5.0, 3.5], dtype=np.float32))
    check(
        "2k. MeteoCrossGate storm/Lamb/quiet classify",
        om["labels"] == ["STORM_SURGE", "LAMB_SQUALL", "QUIET_ATMOS"],
        f"labels={om['labels']}",
    )

    # Gate 2l: High-pressure drift (Crescent City edge case) must NOT be STORM_SURGE
    mg_hp = MeteoCrossGate(1, win_steps=10).fit(np.array([[1029.0]*10], dtype=np.float32))
    om_hp = mg_hp.step(np.array([1017.9], dtype=np.float32), np.array([6.7], dtype=np.float32))
    check("2l. MeteoCrossGate high-pressure drift safe", om_hp["labels"][0] != "STORM_SURGE", f"label={om_hp['labels'][0]}")

    # Gate 2m: Missing/dead meteo sensors -> UNKNOWN_METEO fail-safe (never suppress!)
    mg_na = MeteoCrossGate(1, win_steps=10).fit(np.array([[1013.0]*10], dtype=np.float32))
    om_na = mg_na.step(np.array([np.nan], dtype=np.float32), np.array([np.nan], dtype=np.float32))
    check("2m. MeteoCrossGate missing sensor fail-safe", om_na["labels"][0] == "UNKNOWN_METEO", f"label={om_na['labels'][0]}")

    check(
        "2g. TsunamiGear ceiling guard & blind_mask",
        ceil_ok and blind_flagged and unblinded,
        f"ceil={float(g_raw.c_ceil):.2f}, th_raw={float(g_raw.th[0]):.2f}(blind={blind_flagged}) -> th_safe={float(g_safe.th[0]):.2f}",
    )


    # 2j. MeteoCrossGate v2 PRE_STORM_WATCH (outer-band approach: W>=10 m/s & dP_win<=-2 hPa)
    mg2 = MeteoCrossGate(1, win_steps=6, latch_steps=4).fit(np.full((1, 20), 1012.0, dtype=np.float32))
    for p_v, w_v in [(1012.0, 5.0)] * 6:
        mg2.step(np.array([p_v], dtype=np.float32), np.array([w_v], dtype=np.float32))
    mg2.step(np.array([1009.5], dtype=np.float32), np.array([11.0], dtype=np.float32))
    mg2.step(np.array([1009.5], dtype=np.float32), np.array([11.0], dtype=np.float32))
    o_pre = mg2.step(np.array([1009.5], dtype=np.float32), np.array([11.0], dtype=np.float32))
    check("2n. MeteoCrossGate v2 PRE_STORM_WATCH outer-band", o_pre["labels"][0] == "PRE_STORM_WATCH", f"label={o_pre['labels'][0]}")

    # 2o. MeteoCrossGate v3 POST_STORM_SEICHE latch + clean expiry (2 sustained storm ticks -> med3 passes)
    mg4 = MeteoCrossGate(1, win_steps=2, latch_steps=6, storm_confirm=2).fit(np.full((1, 20), 1012.0, dtype=np.float32))
    mg4.step(np.array([990.0], dtype=np.float32), np.array([22.0], dtype=np.float32))
    mg4.step(np.array([990.0], dtype=np.float32), np.array([22.0], dtype=np.float32))
    mg4.step(np.array([990.0], dtype=np.float32), np.array([22.0], dtype=np.float32))
    for _ in range(4):
        mg4.step(np.array([1012.0], dtype=np.float32), np.array([4.0], dtype=np.float32))
    o_in_latch = mg4.step(np.array([1012.0], dtype=np.float32), np.array([4.0], dtype=np.float32))
    for _ in range(8):
        o_exp = mg4.step(np.array([1012.0], dtype=np.float32), np.array([4.0], dtype=np.float32))
    check("2o. MeteoCrossGate v3 POST_STORM_SEICHE latch & expiry", o_in_latch["labels"][0] == "POST_STORM_SEICHE" and o_exp["labels"][0] == "QUIET_ATMOS", f"in={o_in_latch['labels'][0]}, exp={o_exp['labels'][0]}")


    # 2p. MeteoCrossGate v3 1-tick barometer + wind glitch immunity (0 poisoned storm/post ticks)
    mg_g = MeteoCrossGate(1, win_steps=10, latch_steps=10).fit(np.full((1, 20), 1013.0, dtype=np.float32))
    for _ in range(10):
        mg_g.step(np.array([1013.0], dtype=np.float32), np.array([3.0], dtype=np.float32))
    mg_g.step(np.array([950.0], dtype=np.float32), np.array([45.0], dtype=np.float32))  # 1-tick dual glitch
    bad_g = 0
    for _ in range(25):
        og = mg_g.step(np.array([1013.0], dtype=np.float32), np.array([3.0], dtype=np.float32))
        if og["labels"][0] in ("STORM_SURGE", "POST_STORM_SEICHE"):
            bad_g += 1
    check("2p. MeteoCrossGate v3 1-tick P/W glitch immunity", bad_g == 0, f"poisoned={bad_g}")

    # 2q. MeteoCrossGate v3 seasonal barometer drift immunity (1026->999 hPa calm = 0 STORM_SURGE)
    mg_d = MeteoCrossGate(1, win_steps=60, latch_steps=120).fit(np.full((1, 50), 1026.0, dtype=np.float32))
    storm_d = 0
    for k in range(1440):
        pr_d = 1026.0 - 27.0 * (k / 1439.0)
        od = mg_d.step(np.array([pr_d], dtype=np.float32), np.array([4.0], dtype=np.float32))
        if od["labels"][0] == "STORM_SURGE":
            storm_d += 1
    check("2q. MeteoCrossGate v3 seasonal drift immunity", storm_d == 0, f"storm_fp={storm_d}/1440")


def test_compound_flood_gear():
    rng = np.random.default_rng(202)
    T_tr, T_te = 600, 400
    T = T_tr + T_te
    t = np.arange(T, dtype=np.float64)
    tp = 0.7 * np.sin(2 * np.pi * t / 12.42)
    q_calm = 1000.0 + 300.0 * np.sin(2 * np.pi * t[:T_tr] / 140.0) + rng.normal(0, 40, T_tr)
    q_storm = 1000.0 + 49000.0 * np.exp(-0.5 * ((t[T_tr:] - (T_tr + 200)) / 40.0) ** 2)
    q = np.maximum(100.0, np.concatenate([q_calm, q_storm]))
    ql = np.log1p(q)
    ql_z = (ql - ql[:T_tr].mean()) / max(ql[:T_tr].std(), 0.25)
    tp_z = (tp - tp[:T_tr].mean()) / tp[:T_tr].std()
    h = tp + 0.15 * ql_z + 0.22 * tp_z * np.tanh(0.5 * ql_z) + rng.normal(0, 0.02, T)

    g = CompoundFloodGear(ridge=0.25).fit(h[:T_tr], tp[:T_tr], q[:T_tr])
    out = g.predict(tp[T_tr:], q[T_tr:])
    r_lin = float(np.sqrt(np.mean((h[T_tr:] - out["h_lin"]) ** 2)))
    r_nl = float(np.sqrt(np.mean((h[T_tr:] - out["h_nl"]) ** 2)))
    max_pred = float(np.max(np.abs(out["h_nl"])))
    check("3a. CompoundFloodGear beats linear backwater", r_nl < r_lin * 0.90, f"lin={r_lin:.3f}m -> NL={r_nl:.3f}m")
    check("3b. CompoundFloodGear 50x flood OOD bounded", np.isfinite(max_pred) and max_pred < 10.0, f"max|h_nl|={max_pred:.2f}m (no Q^2 blow-up)")


def test_level_ramp_gear():
    rng = np.random.default_rng(303)
    calm = rng.normal(10.0, 1.0, (2, 240)).astype(np.float32)

    ev = rng.normal(10.0, 1.0, (2, 200)).astype(np.float32)
    ev[0, 80:] += 6.0
    ev[1, 50:52] += 80.0
    ev[1, 100:115] = np.nan
    g = LevelRampGear(2, mode="twosided", k_slack=3.0, h_cusum=16.0, vel_weight=0.0).fit(calm)
    outs = [g.step(ev[:, t]) for t in range(ev.shape[1])]
    s0_hit = next((t - 80 for t, o in enumerate(outs) if o["alarm"][0] and t >= 80), None)
    s1_fp = sum(int(o["alarm"][1]) for o in outs)
    check("4a. LevelRampGear twosided step catch (+6σ)", s0_hit is not None and s0_hit <= 15, f"lag={s0_hit} ticks")
    check("4b. LevelRampGear 2-tick spike + 15-tick NaN 0 FP", s1_fp == 0, f"fp={s1_fp}/200")

    ev_r = rng.normal(10.0, 1.0, (1, 200)).astype(np.float32)
    ev_r[0, 60:] += np.linspace(0.0, 12.0, 140, dtype=np.float32)
    gf = LevelRampGear(1, mode="positive", k_slack=3.0, h_cusum=16.0, vel_weight=0.25).fit(calm[:1])
    lag_r = next((t - 60 for t in range(200) if gf.step(ev_r[:, t])["alarm"][0] and t >= 60), None)
    check("4c. LevelRampGear positive flash-flood ramp catch", lag_r is not None and lag_r <= 75, f"lag={lag_r}/140 ticks (pre-halfway!)")

    # Gate 15: LevelRampGear auto_threshold ceiling guard
    noisy_r = calm[:1].copy()
    noisy_r[0, 100:180] += 15.0
    gr_raw = LevelRampGear(1, auto_threshold=True).fit(noisy_r)
    gr_safe = LevelRampGear(1, auto_threshold=True, max_th_frac=0.90).fit(noisy_r)
    expected_r_ceil = (6.0 - 3.8) / (1.0 - 0.90)
    ok_r = (
        abs(float(gr_raw.c_ceil) - expected_r_ceil) < 1e-4
        and bool(gr_raw.blind_mask[0])
        and (not bool(gr_safe.blind_mask[0]))
        and float(gr_safe.th[0]) <= 0.90 * float(gr_safe.c_ceil) + 1e-4
    )
    check(
        "4d. LevelRampGear ceiling guard & blind_mask",
        ok_r,
        f"ceil={float(gr_raw.c_ceil):.2f}, th_raw={float(gr_raw.th[0]):.2f} -> th_safe={float(gr_safe.th[0]):.2f}",
    )




def test_cross_channel_gear():
    rng = np.random.default_rng(505)
    u = rng.normal(0.0, 1.0, 520)
    v = rng.normal(0.0, 1.0, 520)
    rho = 0.95
    c0 = u
    c1 = np.concatenate([
        rho * u[:360] + np.sqrt(1 - rho ** 2) * v[:360],
        -rho * u[360:] + np.sqrt(1 - rho ** 2) * v[360:],
    ])
    X = np.vstack([c0, c1])
    g = CrossChannelGear(2, reg=0.05, ema_alpha=0.15, th_mult=1.75).fit(X[:, :240])
    out = g.score_batch(X[:, 240:])
    caught = bool(np.any(out["alarm"][120:]))
    calm_fp = int(out["alarm"][:120].sum())
    check("5a. CrossChannelGear pure coupling-break catch", caught and calm_fp == 0, f"caught={caught}, calm_fp={calm_fp}/120")

    # Majority outage + Inf resilience
    g_n = CrossChannelGear(4).fit(rng.normal(0.0, 1.0, (4, 120)))
    o1 = g_n.step(np.array([np.nan, np.nan, np.nan, 1.0]))
    o2 = g_n.step(np.array([np.inf, 0.2, -0.1, 0.0]))
    check("5b. CrossChannelGear NaN/Inf/majority-outage safe", bool(o1["degraded"] and np.isfinite(o2["score"])), "zero crash, finite state")

    # Throughput check (8 ch x 20k ticks)
    Xb = rng.normal(0.0, 1.0, (8, 20000))
    gb = CrossChannelGear(8).fit(Xb[:, :200])
    t0 = time.perf_counter()
    gb.score_batch(Xb)
    rate = 20000 / max(time.perf_counter() - t0, 1e-9)
    check("5c. CrossChannelGear throughput (8 ch x 20k)", rate >= 25_000, f"{rate:,.0f} multi-ch ticks/s")


def test_seasonal_river_gear():
    rng = np.random.default_rng(606)
    n_tr = 730
    doy_tr = (np.arange(n_tr) % 365) + 1.0
    q_tr = np.exp(11.5 + 0.5 * np.cos(2 * np.pi * doy_tr / 365.25) + rng.normal(0.0, 0.25, n_tr))
    g = SeasonalRiverGear(n_harmonics=0, flood_mult=3.0).fit(q_tr, doy_tr)
    # Inject flood ramp + NaN gap
    outs = [g.step(float(q_tr[i]), float(doy_tr[i])) for i in range(60)]
    g.step(float("nan"), 61.0)
    flood_q = 4.0 * g.train_med
    o_f = None
    for k in range(5):
        o_f = g.step(flood_q * (0.5 + 0.2 * k), 62.0 + k)
    check("6a. SeasonalRiverGear 2-tier flood watch/warning", bool(o_f["watch"] and o_f["warning"] and o_f["tier"] == 2), f"tier={o_f['tier']}, c_ceil={g.c_ceil:.2f}")
    check("6b. SeasonalRiverGear ceiling guard & NaN safe", bool((not g.blind_mask) and np.isfinite(o_f["cusum"])), f"blind={g.blind_mask}, th={g.th:.2f}")


def test_coast_alert_fusion():
    rng = np.random.default_rng(909)
    t_ax = np.arange(720, dtype=np.float32)
    calm = 0.01 * rng.normal(size=(2, 720)).astype(np.float32) + np.sin(2 * np.pi * t_ax / 745.0)[None, :]
    p_calm = np.full((2, 720), 1013.0, dtype=np.float32)

    # 8a: Calm -> LEVEL_0_QUIET
    f0 = CoastAlertFusion(2, max_th_frac=0.80).fit(calm, p_calm)
    o0 = f0.step(calm[:, -1], np.array([1013.0, 1013.0], dtype=np.float32), np.array([4.0, 4.0], dtype=np.float32))
    check("8a. CoastAlertFusion calm -> LEVEL_0_QUIET", o0["triage"] == "LEVEL_0_QUIET", f"triage={o0['triage']}")

    # 8b: Single-station wave -> LEVEL_1_SINGLE_STATION_WATCH
    f1 = CoastAlertFusion(2, max_th_frac=0.80).fit(calm, p_calm)
    seen_l1 = False
    for k in range(40):
        base = float(np.sin(2 * np.pi * (720 + k) / 745.0))
        wv = np.array([base + 0.40 * np.sin(2 * np.pi * k / 15.0), base], dtype=np.float32)
        o1 = f1.step(wv, np.array([1013.0, 1013.0], dtype=np.float32), np.array([4.0, 4.0], dtype=np.float32))
        if o1["triage"] == "LEVEL_1_SINGLE_STATION_WATCH":
            seen_l1 = True
            break
    check("8b. CoastAlertFusion single station -> LEVEL_1", seen_l1, f"seen_l1={seen_l1}")

    # 8c: Corroborated storm surge -> LEVEL_2_CORROBORATED_METEO_WAVE
    f2 = CoastAlertFusion(2, max_th_frac=0.80).fit(calm, p_calm)
    seen_l2 = False
    for k in range(40):
        base = float(np.sin(2 * np.pi * (720 + k) / 745.0))
        wv = np.array([base + 0.40 * np.sin(2 * np.pi * k / 15.0)] * 2, dtype=np.float32)
        o2 = f2.step(wv, np.array([990.0, 990.0], dtype=np.float32), np.array([24.0, 24.0], dtype=np.float32))
        if o2["triage"] == "LEVEL_2_CORROBORATED_METEO_WAVE":
            seen_l2 = True
            break
    check("8c. CoastAlertFusion storm surge -> LEVEL_2_METEO", seen_l2, f"seen_l2={seen_l2}")

    # 8d: Same corroborated storm + eq_mag=7.5 -> MUST escalate to LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE
    f3 = CoastAlertFusion(2, max_th_frac=0.80).fit(calm, p_calm)
    seen_l3_eq = False
    for k in range(40):
        base = float(np.sin(2 * np.pi * (720 + k) / 745.0))
        wv = np.array([base + 0.40 * np.sin(2 * np.pi * k / 15.0)] * 2, dtype=np.float32)
        o3 = f3.step(wv, np.array([990.0, 990.0], dtype=np.float32), np.array([24.0, 24.0], dtype=np.float32), eq_mag=7.5)
        if o3["triage"] == "LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE" and o3["seismic_override"]:
            seen_l3_eq = True
            break
    check("8d. CoastAlertFusion seismic override -> LEVEL_3", seen_l3_eq, f"seen_l3_eq={seen_l3_eq}")

    # 8e: Corroborated wave + dead/missing meteo -> fail-safe LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE
    f4 = CoastAlertFusion(2, max_th_frac=0.80).fit(calm)
    seen_l3_na = False
    for k in range(40):
        base = float(np.sin(2 * np.pi * (720 + k) / 745.0))
        wv = np.array([base + 0.40 * np.sin(2 * np.pi * k / 15.0)] * 2, dtype=np.float32)
        o4 = f4.step(wv)
        if o4["triage"] == "LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE":
            seen_l3_na = True
            break
    check("8e. CoastAlertFusion missing meteo -> LEVEL_3", seen_l3_na, f"seen_l3_na={seen_l3_na}")


    # 8f: Single live gauge wave + eq_mag=7.2 (neighbors offline) -> LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE
    f5 = CoastAlertFusion(2, max_th_frac=0.80).fit(calm, p_calm)
    seen_l3_1st = False
    for k in range(40):
        base = float(np.sin(2 * np.pi * (720 + k) / 745.0))
        wv = np.array([base + 0.40 * np.sin(2 * np.pi * k / 15.0), np.nan], dtype=np.float32)
        o5 = f5.step(wv, np.array([1013.0, np.nan], dtype=np.float32), np.array([4.0, np.nan], dtype=np.float32), eq_mag=7.2)
        if o5["triage"] == "LEVEL_3_CRITICAL_TSUNAMI_CANDIDATE" and o5["seismic_override"]:
            seen_l3_1st = True
            break
    check("8f. CoastAlertFusion 1-st + eq>=6.5 -> LEVEL_3", seen_l3_1st, f"seen_l3_1st={seen_l3_1st}")


def test_throughput():
    N, T = 5000, 200
    rng = np.random.default_rng(404)
    cal = rng.normal(0.0, 0.05, (N, 120)).astype(np.float32)
    ev = rng.normal(0.0, 0.05, (N, T)).astype(np.float32)
    g = TsunamiBandpassGear(N).fit(cal)
    t0 = time.perf_counter()
    for t in range(T):
        g.step(ev[:, t])
    dt_s = time.perf_counter() - t0
    rate = (N * T) / max(dt_s, 1e-9)
    check("7. Streaming throughput (5,000 stations x 200 ticks)", rate >= 500_000, f"{rate:,.0f} station-ticks/s ({dt_s:.3f}s)")



def test_tornado_vortex_gear():
    from datetime import datetime, timedelta, timezone
    # 9a. Nyquist-immune wrapped azimuthal shear kills flat background wind wraps
    d_wrap = wrapped_diff(np.array([-29.9], dtype=np.float32), np.array([29.9], dtype=np.float32), 30.0)
    check("9a. TornadoVortexGear Nyquist flat-wind wrap immunity", abs(float(d_wrap[0]) - 0.2) < 0.05, f"dv_wrap={float(d_wrap[0]):.3f} m/s")

    # 9b. Synthetic 3D vertically-coupled Rankine vortex localization (< 2 km GPS error)
    rlat, rlon = 37.0, -88.0
    n_rays, n_gates = 720, 400
    az = np.linspace(0.0, 359.5, n_rays, dtype=np.float32)
    rng_km = np.arange(n_gates, dtype=np.float32) * 0.25 + 0.5
    tgt_r, tgt_az = 40.0, 180.0
    tgt_lat, tgt_lon = polar_to_latlon(rlat, rlon, tgt_r, tgt_az)

    def make_vortex_sweep(elev_deg, elev_num, with_vortex=True, with_tds=False, v_spread=26.0):
        vel = np.full((n_rays, n_gates), 2.0, dtype=np.float32)
        ref = np.full((n_rays, n_gates), 48.0, dtype=np.float32)
        rho = np.full((n_rays, n_gates), 0.98, dtype=np.float32)
        if with_vortex:
            gi0 = int(round((tgt_r - 0.5) / 0.25))
            ri0 = int(round(tgt_az / 0.5))
            for dr in range(-5, 6):
                r_idx = (ri0 + dr) % n_rays
                # Cyclonic couplet: lower az inbound (-), higher az outbound (+)
                val = np.clip(dr * (v_spread / 3.0), -v_spread / 2.0, v_spread / 2.0)
                vel[r_idx, max(0, gi0 - 4):min(n_gates, gi0 + 5)] = val
                ref[r_idx, max(0, gi0 - 4):min(n_gates, gi0 + 5)] = 58.0
        if with_tds:
            gi0 = int(round((tgt_r - 0.5) / 0.25))
            ri0 = int(round(tgt_az / 0.5))
            for dr in range(-2, 3):
                rho[(ri0 + dr) % n_rays, gi0 - 2:gi0 + 3] = 0.35
                ref[(ri0 + dr) % n_rays, gi0 - 2:gi0 + 3] = 60.0
        return {
            "elev_num": elev_num, "elev_deg": elev_deg,
            "time": datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "azimuth": az,
            "moments": {
                "REF": {"data": ref, "first_gate_m": 500.0, "gate_size_m": 250.0},
                "VEL": {"data": vel, "first_gate_m": 500.0, "gate_size_m": 250.0},
                "RHO": {"data": rho, "first_gate_m": 500.0, "gate_size_m": 250.0},
            },
        }

    vol = {"station": "KTST", "time": datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc), "sweeps": [
        make_vortex_sweep(0.5, 1, True, True, 28.0),
        make_vortex_sweep(1.3, 3, True, False, 26.0),
        make_vortex_sweep(1.8, 5, True, False, 24.0),
    ]}
    tvg = TornadoVortexGear()
    res = tvg.analyze_volume(vol, rlat, rlon)
    ok_pre = len(res) == 1 and len(res[0]["pre_tor"]) >= 1
    err_km = haversine_km(res[0]["pre_tor"][0]["lat"], res[0]["pre_tor"][0]["lon"], tgt_lat, tgt_lon) if ok_pre else 999.0
    check("9b. TornadoVortexGear 3D coupled vortex (< 2 km GPS)", ok_pre and err_km < 2.0, f"err={err_km:.2f} km")

    # 9c. Active TDS confirmed vs drifting non-rotating fallout plume rejected
    sw_active = make_vortex_sweep(0.5, 1, True, True, 30.0)
    sw_plume = make_vortex_sweep(0.5, 1, True, True, 6.0)
    c_act = find_tds_in_pair(sw_active, sw_active, rlat, rlon)
    c_plm = find_tds_in_pair(sw_plume, sw_plume, rlat, rlon)
    check("9c. TornadoVortexGear TDS active vs fallout plume", len(c_act) >= 1 and len(c_plm) == 0, f"active={len(c_act)}, plume={len(c_plm)}")

    # 9d. Quiet uniform sweep produces zero false alerts
    vol_q = {"station": "KTST", "time": datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc), "sweeps": [
        make_vortex_sweep(0.5, 1, False, False),
        make_vortex_sweep(1.3, 3, False, False),
        make_vortex_sweep(1.8, 5, False, False),
    ]}
    res_q = tvg.analyze_volume(vol_q, rlat, rlon)
    q_ok = len(res_q) == 1 and len(res_q[0]["pre_tor"]) == 0 and len(res_q[0]["tds"]) == 0
    check("9d. TornadoVortexGear quiet sweep 0 false alerts", q_ok, f"pre={len(res_q[0]['pre_tor'])}, tds={len(res_q[0]['tds'])}")

    # 9e. VortexTracker fuses PRE-TOR + TDS, confirms at age>=2, guards <2m jitter speed
    vt = VortexTracker()
    t0 = datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone.utc)
    p1 = [{"lat": 36.50, "lon": -89.00, "shear_e3": 16.0, "dv_ms": 26.0, "vert_layers": 3}]
    d1 = [{"lat": 36.505, "lon": -88.995, "rho_min": 0.30, "gates": 12, "vel_pp": 50.0}]
    a1 = vt.update(t0, p1, d1)
    a1_conf, a1_tier, a1_id = a1[0]["confirmed"], a1[0]["tier"], a1[0]["id"]
    # 30s jitter update should NOT spike speed > 0
    p2 = [{"lat": 36.515, "lon": -88.990, "shear_e3": 18.0, "dv_ms": 28.0, "vert_layers": 3}]
    a2 = vt.update(t0 + timedelta(seconds=30), p2, [])
    a2_conf, a2_spd = a2[0]["confirmed"], a2[0]["speed_kmh"]
    # 4 min update should compute realistic speed and stay confirmed
    p3 = [{"lat": 36.540, "lon": -88.960, "shear_e3": 22.0, "dv_ms": 30.0, "vert_layers": 4}]
    d3 = [{"lat": 36.540, "lon": -88.960, "rho_min": 0.25, "gates": 25, "vel_pp": 55.0}]
    a3 = vt.update(t0 + timedelta(minutes=4), p3, d3)
    ok_9e = (
        len(a1) == 1 and not a1_conf and a1_tier == "CANDIDATE"
        and len(a2) == 1 and a2_conf and a2_spd == 0.0
        and len(a3) == 1 and a3[0]["id"] == a1_id and a3[0]["tier"] == "TORNADO_DEBRIS_CONFIRMED"
        and 30.0 <= a3[0]["speed_kmh"] <= 140.0 and a3[0]["shear_trend_e3_per_min"] > 0.0
    )
    check("9e. VortexTracker persistence + jitter guard", ok_9e,
          f"spd={a3[0]['speed_kmh']:.1f}km/h, dshr={a3[0]['shear_trend_e3_per_min']:.2f}/m, tier={a3[0]['tier']}")

    # 9f. project_eta dead-reckoning accuracy
    eta = project_eta([(t0, 36.50, -89.00), (t0 + timedelta(minutes=30), 36.70, -88.70)], 36.90, -88.40)
    ok_9f = eta is not None and 25.0 <= eta["eta_minutes"] <= 35.0 and eta["speed_mph"] > 20.0
    check("9f. TornadoVortexGear project_eta math", ok_9f,
          f"eta={eta['eta_minutes']:.1f}m, {eta['speed_mph']:.1f}mph@{eta['bearing_deg']:.0f}°")



def main():
    print("=" * 84)
    print(f"HOROLOG ESCAPEMENT BATTLE CERTIFICATION (Tsunami {TSUNAMI_V} | Compound {COMPOUND_V} | Ramp {RAMP_V} | Cross {CROSS_V} | River {RIVER_V} | Tornado {TORNADO_V})")
    print("=" * 84)
    test_pure_math_imports()
    test_tsunami_gear()
    test_compound_flood_gear()
    test_level_ramp_gear()
    test_cross_channel_gear()
    test_seasonal_river_gear()
    test_coast_alert_fusion()
    test_tornado_vortex_gear()
    test_throughput()
    print("-" * 84)
    print(f"VERDICT: {len(RESULTS)}/{len(RESULTS)} CHECKS PASSED — BATTLE CERTIFIED")
    print("=" * 84)


if __name__ == "__main__":
    main()
