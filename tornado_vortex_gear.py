"""
TornadoVortexGear v1.3.0 — Pure-Math 3D Pre-Touchdown & Active Tornado Engine
100% NumPy + Python stdlib. Zero ML, zero training, zero GPU, zero SciPy, zero Py-ART.

MIT License. Human-in-the-loop diagnostic & research tool ONLY.
NOT certified for autonomous public life-safety alerting without multi-basin
validation, NWS/warning-center human review, and certified operational feeds.

Architecture (per NEXRAD SAILS 0.5° sweep):
  1. PRE-TOUCHDOWN / CYCLING MESOCYCLONE (PRE-TOR):
     Nyquist-immune wrapped azimuthal shear:
       dv_wrap = ((v_right - v_left + nyq) % (2 * nyq)) - nyq
     Requires REF >= 30 dBZ echo mask, 3x3 neighborhood coherence,
     REF_max >= 38 dBZ, and 3D vertical coupling across 0.5° + 1.2°-3.2° tilts.
  2. ACTIVE GROUND VORTEX (ACTIVE TDS):
     Vectorized dual-pol debris signature (REF >= 43 dBZ, RHO/CC < 0.72, >= 3 gates)
     paired directly with local Doppler velocity spread (Vpp >= 22 m/s within 4 km)
     to separate live rotating tornadoes from drifting lofted debris fallout plumes.
  3. MULTI-SCAN PERSISTENT TRACKER (VortexTracker):
     Links PRE-TOR + TDS detections across consecutive SAILS sweeps into unified
     tracks with exact speed (km/h, mph), heading (deg), shear trend d(shear)/dt,
     persistence confirmation (age >= 2 kills single-sweep noise), and town ETA.
"""
from datetime import timedelta
import numpy as np
from nexrad_pure import polar_to_latlon, haversine_km

VERSION = "1.3.0"


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlon = np.radians(lon2 - lon1)
    p1, p2 = np.radians(lat1), np.radians(lat2)
    x = np.sin(dlon) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlon)
    return float((np.degrees(np.arctan2(x, y)) + 360.0) % 360.0)


def wrapped_diff(a: np.ndarray, b: np.ndarray, nyq: float) -> np.ndarray:
    """Signed wrapped velocity difference (a - b) in [-nyq, +nyq].
    Immune to flat background winds crossing the ±nyq aliasing boundary.
    """
    return (a - b + nyq) % (2.0 * nyq) - nyq


def _nyquist(vel: np.ndarray) -> float:
    fin = vel[np.isfinite(vel)]
    if fin.size < 200:
        return 30.0
    return float(np.clip(np.percentile(np.abs(fin), 99.8), 25.0, 40.0))


def find_phasor_vortices(sweep, radar_lat: float, radar_lon: float,
                         min_ref: float = 30.0, min_range_km: float = 8.0,
                         max_range_km: float = 150.0, min_shear_e3: float = 8.0,
                         min_dv: float = 10.0):
    """Detect compact cyclonic vortices using Nyquist-immune wrapped azimuthal shear."""
    vel = sweep["moments"]["VEL"]["data"]
    n_rays, n_gates = vel.shape
    az = sweep["azimuth"]
    first_m = sweep["moments"]["VEL"]["first_gate_m"]
    gate_m = sweep["moments"]["VEL"]["gate_size_m"]
    rng_km = (first_m + np.arange(n_gates) * gate_m) / 1000.0
    rng_mask = (rng_km >= min_range_km) & (rng_km <= max_range_km)

    nyq = _nyquist(vel)
    ref_raw = sweep["moments"]["REF"]["data"] if "REF" in sweep["moments"] else None
    sw_raw = sweep["moments"]["SW"]["data"] if "SW" in sweep["moments"] else None
    if ref_raw is not None:
        mg = min(n_gates, ref_raw.shape[1])
        ref = ref_raw[:, :mg]
        vel = vel[:, :mg]
        rng_km = rng_km[:mg]
        rng_mask = rng_mask[:mg]
        n_gates = mg
    else:
        ref = None
    sw = sw_raw[:, :n_gates] if (sw_raw is not None and sw_raw.shape[1] >= n_gates) else None

    v = vel.copy()
    if ref is not None:
        v[ref < min_ref] = np.nan
    v[:, ~rng_mask] = np.nan

    daz = 360.0 / n_rays
    s1 = max(1, int(round(0.5 / daz)))
    s2 = max(2, int(round(1.0 / daz)))
    s3 = max(3, int(round(1.5 / daz)))

    with np.errstate(invalid="ignore"):
        dv1 = wrapped_diff(np.roll(v, -s1, axis=0), np.roll(v, s1, axis=0), nyq)
        dv2 = wrapped_diff(np.roll(v, -s2, axis=0), np.roll(v, s2, axis=0), nyq)
        dv3 = wrapped_diff(np.roll(v, -s3, axis=0), np.roll(v, s3, axis=0), nyq)

        arc1 = np.maximum(0.4, rng_km[None, :] * np.radians(2.0 * s1 * daz))
        arc2 = np.maximum(0.6, rng_km[None, :] * np.radians(2.0 * s2 * daz))
        shr1 = dv1 / arc1
        shr2 = dv2 / arc2

        agree = np.isfinite(dv1) & np.isfinite(dv2) & (dv1 > 3.0) & (dv2 > 5.0)
        shr = np.where(agree, np.fmax(shr1, shr2), np.nan)
        dv_best = np.where(
            agree,
            np.fmax(np.fmax(dv1, dv2), np.where(np.isfinite(dv3) & (dv3 > 0), dv3, 0.0)),
            np.nan,
        )
        ok = np.isfinite(shr) & (shr >= min_shear_e3) & (dv_best >= min_dv)

    cand = np.argwhere(ok)
    if cand.shape[0] == 0:
        return []

    order = np.argsort(-shr[cand[:, 0], cand[:, 1]])
    dets = []
    for idx in order[:400]:
        ri, gi = int(cand[idx, 0]), int(cand[idx, 1])
        r_km = float(rng_km[gi])
        a_deg = float(az[ri])
        lat, lon = polar_to_latlon(radar_lat, radar_lon, r_km, a_deg)
        if any(haversine_km(lat, lon, d["lat"], d["lon"]) < 8.0 for d in dets):
            continue
        g0, g1 = max(0, gi - 3), min(n_gates, gi + 4)
        r_idxs = np.arange(ri - 3, ri + 4) % n_rays
        sp = shr[np.ix_(r_idxs, range(g0, g1))]
        coh = int(np.sum(np.isfinite(sp) & (sp >= 0.65 * min_shear_e3)))
        if coh < 3:
            continue
        ref_loc = float(np.nanmax(ref[np.ix_(r_idxs, range(g0, g1))])) if ref is not None else float("nan")
        if np.isfinite(ref_loc) and ref_loc < 38.0:
            continue
        sw_patch = sw[np.ix_(r_idxs, range(g0, g1))] if sw is not None else None
        sw_p90 = (float(np.nanpercentile(sw_patch, 90))
                  if (sw_patch is not None and np.any(np.isfinite(sw_patch))) else float("nan"))
        dets.append({
            "lat": lat,
            "lon": lon,
            "range_km": r_km,
            "az_deg": a_deg,
            "shear_e3": float(shr[ri, gi]),
            "dv_ms": float(dv_best[ri, gi]),
            "ref_max": ref_loc,
            "sw_p90": sw_p90,
            "coh": coh,
            "elev_deg": sweep["elev_deg"],
        })
        if len(dets) >= 10:
            break
    return dets


def find_tds_in_pair(rho_sw, vel_sw, radar_lat: float, radar_lon: float,
                     min_ref: float = 43.0, max_rho: float = 0.72,
                     min_gates: int = 3, min_vpp: float = 22.0,
                     min_range_km: float = 5.0, max_range_km: float = 160.0):
    """Detect active Tornado Debris Signatures (TDS) co-located with active Doppler spread.
    Uses vectorized NumPy masking for fast clustering even on large EF4/EF5 debris balls.
    """
    rho = rho_sw["moments"]["RHO"]["data"]
    n_rays, n_gates = rho.shape
    ref = rho_sw["moments"]["REF"]["data"][:, :n_gates]
    az = rho_sw["azimuth"]
    rng_km = (rho_sw["moments"]["RHO"]["first_gate_m"] +
              np.arange(n_gates) * rho_sw["moments"]["RHO"]["gate_size_m"]) / 1000.0
    rng_mask = (rng_km >= min_range_km) & (rng_km <= max_range_km)

    with np.errstate(invalid="ignore"):
        mask = np.isfinite(rho) & np.isfinite(ref) & (ref >= min_ref) & (rho < max_rho) & rng_mask[None, :]
    ys, xs = np.where(mask)
    if ys.size == 0:
        return []

    pix_rho = rho[ys, xs]
    pix_ref = ref[ys, xs]
    pix_rng = rng_km[xs]
    pix_az = az[ys]
    order = np.argsort(pix_rho)
    used = np.zeros(ys.size, dtype=bool)
    clusters = []
    for k in order:
        if used[k]:
            continue
        r0 = pix_rng[k]
        a0 = pix_az[k]
        d_az = np.abs((pix_az - a0 + 180.0) % 360.0 - 180.0)
        in_grp = (~used) & (np.abs(pix_rng - r0) <= 4.0) & (r0 * np.radians(d_az) <= 4.0)
        used |= in_grp
        if int(np.sum(in_grp)) < min_gates:
            continue
        rv = pix_rho[in_grp]
        rfv = pix_ref[in_grp]
        w = np.maximum(0.01, 0.85 - rv)
        c_rng = float(np.average(pix_rng[in_grp], weights=w))
        rad = np.radians(pix_az[in_grp])
        c_az = float((np.degrees(np.arctan2(np.average(np.sin(rad), weights=w),
                                            np.average(np.cos(rad), weights=w))) + 360.0) % 360.0)
        c_lat, c_lon = polar_to_latlon(radar_lat, radar_lon, c_rng, c_az)

        vel_pp = float("nan")
        if vel_sw is not None:
            vel = vel_sw["moments"]["VEL"]["data"]
            vaz = vel_sw["azimuth"]
            vrng = (vel_sw["moments"]["VEL"]["first_gate_m"] +
                    np.arange(vel.shape[1]) * vel_sw["moments"]["VEL"]["gate_size_m"]) / 1000.0
            vri = int(np.argmin(np.abs((vaz - c_az + 180.0) % 360.0 - 180.0)))
            vgi = int(np.argmin(np.abs(vrng - c_rng)))
            vb = vel[np.ix_(np.arange(vri - 6, vri + 7) % vel.shape[0],
                            range(max(0, vgi - 10), min(vel.shape[1], vgi + 11)))]
            vf = vb[np.isfinite(vb)]
            if vf.size >= 4:
                vel_pp = float(np.max(vf) - np.min(vf))

        if np.isfinite(vel_pp) and vel_pp >= min_vpp:
            clusters.append({
                "lat": c_lat,
                "lon": c_lon,
                "range_km": c_rng,
                "az_deg": c_az,
                "gates": int(rv.size),
                "rho_min": float(np.min(rv)),
                "ref_max": float(np.max(rfv)),
                "vel_pp": vel_pp,
                "score": float(np.sum(np.maximum(0.0, 0.80 - rv))),
            })
    clusters.sort(key=lambda c: -c["score"])
    return clusters


def project_eta(track_pts, target_lat: float, target_lon: float):
    """Estimate storm motion speed (km/h), bearing (deg), and ETA to target from
    at least 2 chronological (datetime_utc, lat, lon) detections.
    """
    if len(track_pts) < 2:
        return None
    t0, la0, lo0 = track_pts[0]
    t1, la1, lo1 = track_pts[-1]
    dt_hr = (t1 - t0).total_seconds() / 3600.0
    if dt_hr <= 0.0:
        return None
    dist_km = haversine_km(la0, lo0, la1, lo1)
    speed_kmh = dist_km / dt_hr
    hdg = bearing_deg(la0, lo0, la1, lo1)
    rem_km = haversine_km(la1, lo1, target_lat, target_lon)
    eta_min = (rem_km / speed_kmh) * 60.0 if speed_kmh > 1.0 else float("inf")
    return {
        "speed_kmh": float(speed_kmh),
        "speed_mph": float(speed_kmh * 0.621371),
        "bearing_deg": float(hdg),
        "remaining_km": float(rem_km),
        "eta_minutes": float(eta_min),
        "eta_utc": (t1 + timedelta(minutes=eta_min)) if np.isfinite(eta_min) else None,
    }


class VortexTracker:
    """
    Pure-math multi-scan persistent tracker unifying PRE-TOR + ACTIVE TDS detections.
    Eliminates single-sweep stray noise (confirmed requires age >= 2 sweeps) and
    computes live storm motion vector, shear intensification trend d(shear)/dt,
    and per-cell threat tier.
    """
    def __init__(self, merge_km: float = 10.0, link_km: float = 14.0,
                 max_gap_min: float = 10.0, min_confirm_age: int = 2):
        self.merge_km = float(merge_km)
        self.link_km = float(link_km)
        self.max_gap_min = float(max_gap_min)
        self.min_confirm_age = int(min_confirm_age)
        self._next_id = 1
        self.tracks = []  # active track dicts

    def update(self, sweep_time, pre_tor_list, tds_list):
        # 1. Fuse co-located PRE-TOR + TDS detections in this sweep into unified cells
        cells = []
        used_tds = set()
        for p in pre_tor_list:
            best_ti = None
            best_d = self.merge_km
            for ti, td in enumerate(tds_list):
                if ti in used_tds:
                    continue
                d = haversine_km(p["lat"], p["lon"], td["lat"], td["lon"])
                if d <= best_d:
                    best_d = d
                    best_ti = ti
            td_obj = None
            if best_ti is not None:
                used_tds.add(best_ti)
                td_obj = tds_list[best_ti]
            cells.append({
                "time": sweep_time,
                "lat": td_obj["lat"] if td_obj is not None else p["lat"],
                "lon": td_obj["lon"] if td_obj is not None else p["lon"],
                "shear_e3": float(p["shear_e3"]),
                "dv_ms": float(p["dv_ms"]),
                "vert_layers": int(p["vert_layers"]),
                "has_pre": True,
                "has_tds": td_obj is not None,
                "rho_min": float(td_obj["rho_min"]) if td_obj is not None else float("nan"),
                "tds_gates": int(td_obj["gates"]) if td_obj is not None else 0,
            })
        for ti, td in enumerate(tds_list):
            if ti in used_tds:
                continue
            cells.append({
                "time": sweep_time,
                "lat": td["lat"],
                "lon": td["lon"],
                "shear_e3": float("nan"),
                "dv_ms": float(td["vel_pp"]),
                "vert_layers": 0,
                "has_pre": False,
                "has_tds": True,
                "rho_min": float(td["rho_min"]),
                "tds_gates": int(td["gates"]),
            })

        # 2. Prune expired tracks
        alive = []
        for tr in self.tracks:
            gap_min = (sweep_time - tr["last_time"]).total_seconds() / 60.0
            if gap_min <= self.max_gap_min:
                alive.append(tr)
        self.tracks = alive

        # 3. Greedy nearest-neighbor link to existing tracks
        used_tr = set()
        for cell in cells:
            best_idx = None
            best_d = self.link_km
            for i, tr in enumerate(self.tracks):
                if i in used_tr:
                    continue
                d = haversine_km(cell["lat"], cell["lon"], tr["lat"], tr["lon"])
                if d <= best_d:
                    best_d = d
                    best_idx = i
            if best_idx is not None:
                used_tr.add(best_idx)
                tr = self.tracks[best_idx]
                tr["history"].append(cell)
                if len(tr["history"]) > 30:
                    tr["history"] = tr["history"][-30:]
                tr["lat"] = cell["lat"]
                tr["lon"] = cell["lon"]
                tr["last_time"] = sweep_time
                tr["age"] += 1
                tr["tds_hits"] += int(cell["has_tds"])
                tr["pre_hits"] += int(cell["has_pre"])
                self._refresh_stats(tr)
            else:
                tr = {
                    "id": self._next_id,
                    "lat": cell["lat"],
                    "lon": cell["lon"],
                    "first_time": sweep_time,
                    "last_time": sweep_time,
                    "age": 1,
                    "tds_hits": int(cell["has_tds"]),
                    "pre_hits": int(cell["has_pre"]),
                    "history": [cell],
                    "speed_kmh": 0.0,
                    "bearing_deg": 0.0,
                    "shear_trend_e3_per_min": 0.0,
                    "confirmed": False,
                    "tier": "CANDIDATE",
                }
                self._next_id += 1
                self._refresh_stats(tr)
                self.tracks.append(tr)
                used_tr.add(len(self.tracks) - 1)

        return [tr for tr in self.tracks if tr["last_time"] == sweep_time]

    def _refresh_stats(self, tr):
        hist = tr["history"]
        latest = hist[-1]
        if len(hist) >= 2:
            b = hist[-1]
            # Pick oldest point within last 15 min that is at least 2.0 min earlier (kills <1-min jitter spikes)
            a = None
            for cand in hist:
                dt_m = (b["time"] - cand["time"]).total_seconds() / 60.0
                if 2.0 <= dt_m <= 15.0:
                    a = cand
                    break
            if a is not None:
                dt_hr = (b["time"] - a["time"]).total_seconds() / 3600.0
                raw_spd = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) / dt_hr
                tr["speed_kmh"] = float(np.clip(raw_spd, 0.0, 140.0))
                tr["bearing_deg"] = bearing_deg(a["lat"], a["lon"], b["lat"], b["lon"])
        # Shear intensification trend over finite PRE-TOR points in last 5 entries
        shrs = [(h["time"], h["shear_e3"]) for h in hist[-5:] if np.isfinite(h["shear_e3"])]
        if len(shrs) >= 2:
            dt_m = (shrs[-1][0] - shrs[0][0]).total_seconds() / 60.0
            if dt_m > 0.1:
                tr["shear_trend_e3_per_min"] = (shrs[-1][1] - shrs[0][1]) / dt_m
        # Stationary clutter guard: wind turbines / mountain peaks / towers stay fixed (<1.5 km over >=4 min)
        dt_span_m = (hist[-1]["time"] - hist[0]["time"]).total_seconds() / 60.0
        disp_km = haversine_km(hist[0]["lat"], hist[0]["lon"], hist[-1]["lat"], hist[-1]["lon"])
        is_static_clutter = (tr["age"] >= 3 and dt_span_m >= 4.0 and disp_km < 1.5)
        tr["static_clutter"] = is_static_clutter
        # Require 3D vertically-coupled PRE-TOR history (pre_hits >= 1) and reject stationary clutter
        tr["confirmed"] = (tr["age"] >= self.min_confirm_age) and (tr["pre_hits"] >= 1) and (not is_static_clutter)
        if is_static_clutter:
            tr["tier"] = "STATIC_CLUTTER"
        elif not tr["confirmed"]:
            tr["tier"] = "CANDIDATE"
        elif latest["has_tds"] and tr["tds_hits"] >= 2 and tr["pre_hits"] >= 1:
            tr["tier"] = "TORNADO_DEBRIS_CONFIRMED"
        elif latest["has_pre"] and (latest["shear_e3"] >= 15.0 or tr["shear_trend_e3_per_min"] > 0.5):
            tr["tier"] = "PRE_TOR_INTENSIFYING"
        else:
            tr["tier"] = "MESO_TRACKING"


class TornadoVortexGear:
    """Pure-math 3D NEXRAD tornado precursor & active TDS diagnostic gear."""
    VERSION = VERSION

    def __init__(self, pre_dv_ms: float = 20.0, pre_shear_e3: float = 12.0,
                 pre_min_layers: int = 2, max_rho: float = 0.72, min_vpp: float = 22.0):
        self.pre_dv_ms = float(pre_dv_ms)
        self.pre_shear_e3 = float(pre_shear_e3)
        self.pre_min_layers = int(pre_min_layers)
        self.max_rho = float(max_rho)
        self.min_vpp = float(min_vpp)

    def analyze_volume(self, vol, radar_lat: float, radar_lon: float):
        sweeps = vol["sweeps"]
        mid_v = []
        for s in sweeps:
            if "VEL" in s["moments"] and 1.15 <= s["elev_deg"] <= 3.25:
                mid_v.extend(find_phasor_vortices(s, radar_lat, radar_lon, min_shear_e3=6.5, min_dv=9.0))

        low_vel_idxs = [i for i, s in enumerate(sweeps) if "VEL" in s["moments"] and s["elev_deg"] < 0.70]
        out = []
        for li in low_vel_idxs:
            vs = sweeps[li]
            rs = None
            for j in range(max(0, li - 2), li + 1):
                if ("RHO" in sweeps[j]["moments"] and "REF" in sweeps[j]["moments"]
                        and abs(sweeps[j]["elev_deg"] - vs["elev_deg"]) < 0.25):
                    rs = sweeps[j]
            tds = (find_tds_in_pair(rs, vs, radar_lat, radar_lon,
                                    max_rho=self.max_rho, min_vpp=self.min_vpp)
                   if rs is not None else [])
            vorts = find_phasor_vortices(vs, radar_lat, radar_lon, min_shear_e3=8.0, min_dv=10.0)
            coupled = []
            for v in vorts:
                matches = [m for m in mid_v if haversine_km(v["lat"], v["lon"], m["lat"], m["lon"]) <= 9.0]
                v["vert_layers"] = len(set(round(m["elev_deg"], 1) for m in matches))
                if (v["dv_ms"] >= self.pre_dv_ms and v["shear_e3"] >= self.pre_shear_e3
                        and v["vert_layers"] >= self.pre_min_layers):
                    coupled.append(v)
            coupled.sort(key=lambda m: -(m["dv_ms"] * np.sqrt(m["shear_e3"]) * (1.0 + 0.35 * m["vert_layers"])))
            out.append({
                "time": vs["time"],
                "elev_num": vs["elev_num"],
                "tds": tds,
                "pre_tor": coupled,
            })
        return out
