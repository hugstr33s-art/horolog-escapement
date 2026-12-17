"""
Pure-Python stdlib + NumPy NEXRAD Level II (AR2V) Message-31 decoder (v1.1).
Zero Py-ART, zero SciPy, zero external dependencies.

Extracts exact per-sweep UTC timestamps (from Message-31 collect_date / collect_ms)
plus REF, VEL, SW, ZDR, RHO moments grouped by elevation number.
"""
import bz2
import struct
from datetime import datetime, timedelta, timezone
import numpy as np


def _nexrad_epoch(days: int, ms: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=days - 1, milliseconds=ms)


def decode_nexrad_l2(path: str, moments=("REF", "VEL", "SW", "ZDR", "RHO"), max_elev_deg: float = 4.5):
    with open(path, "rb") as f:
        raw = f.read()

    hdr = raw[:24]
    if hdr[:4] != b"AR2V":
        raise ValueError(f"Not an AR2V NEXRAD Level II file: {hdr[:4]!r}")
    vol_date, vol_ms = struct.unpack(">II", hdr[12:20])
    station = hdr[20:24].decode("ascii", errors="replace").strip("\x00 ")
    vol_time = _nexrad_epoch(vol_date, vol_ms)

    pos = 24
    n = len(raw)
    want = set(moments)
    elev_rays = {}  # elev_num -> list of (elev_deg, az, ts_sec, moment_dict)

    while pos + 4 <= n:
        rec_len = struct.unpack(">i", raw[pos:pos + 4])[0]
        pos += 4
        abs_len = abs(rec_len)
        if abs_len == 0 or pos + abs_len > n:
            break
        block = raw[pos:pos + abs_len]
        pos += abs_len
        if block[:2] == b"BZ":
            try:
                uncomp = bz2.decompress(block)
            except Exception:
                continue
        else:
            uncomp = block

        mpos = 0
        ulen = len(uncomp)
        while mpos + 28 <= ulen:
            msg_size_hw, rda_chan, msg_type, id_seq, jdate, ms, n_seg, seg_num = struct.unpack(
                ">HBBHHIHH", uncomp[mpos + 12:mpos + 28]
            )
            if msg_type == 31:
                msg_bytes = msg_size_hw * 2
                msg_start = mpos + 28
                msg_end = mpos + 12 + msg_bytes
                if msg_end > ulen:
                    break
                if msg_start + 68 <= msg_end:
                    collect_ms, collect_date = struct.unpack(">IH", uncomp[msg_start + 4:msg_start + 10])
                    az_angle = struct.unpack(">f", uncomp[msg_start + 12:msg_start + 16])[0]
                    elev_num = uncomp[msg_start + 22]
                    elev_angle = struct.unpack(">f", uncomp[msg_start + 24:msg_start + 28])[0]
                    db_count = struct.unpack(">H", uncomp[msg_start + 30:msg_start + 32])[0]

                    if elev_angle <= max_elev_deg + 0.3:
                        n_ptrs = min(db_count, 9)
                        ptrs = struct.unpack(f">{n_ptrs}I", uncomp[msg_start + 32:msg_start + 32 + 4 * n_ptrs])
                        ray_moms = {}
                        for p in ptrs:
                            if p == 0:
                                continue
                            bstart = msg_start + p
                            if bstart + 28 > msg_end:
                                continue
                            if uncomp[bstart:bstart + 1] != b"D":
                                continue
                            bname = uncomp[bstart + 1:bstart + 4].decode("ascii", errors="ignore").strip()
                            if bname not in want:
                                continue
                            ngates, first_m, size_m = struct.unpack(">HHH", uncomp[bstart + 8:bstart + 14])
                            word_bits = uncomp[bstart + 19]
                            scale, offset = struct.unpack(">ff", uncomp[bstart + 20:bstart + 28])
                            dstart = bstart + 28
                            if word_bits == 8:
                                raw_arr = np.frombuffer(uncomp, dtype=np.uint8, count=ngates, offset=dstart)
                            elif word_bits == 16:
                                raw_arr = np.frombuffer(uncomp, dtype=">u2", count=ngates, offset=dstart)
                            else:
                                continue
                            arr = raw_arr.astype(np.float32)
                            valid = raw_arr >= 2
                            out = np.full(ngates, np.nan, dtype=np.float32)
                            if scale != 0.0:
                                out[valid] = (arr[valid] - offset) / scale
                            else:
                                out[valid] = arr[valid] - offset
                            ray_moms[bname] = (out, float(first_m), float(size_m))
                        if ray_moms:
                            ts = _nexrad_epoch(collect_date, collect_ms).timestamp()
                            elev_rays.setdefault(elev_num, []).append((elev_angle, az_angle, ts, ray_moms))
                mpos += 12 + msg_bytes
            else:
                mpos += 2432

    sweeps = []
    for elev_num in sorted(elev_rays.keys()):
        rays = elev_rays[elev_num]
        if len(rays) < 180:
            continue
        rays.sort(key=lambda r: r[1])
        az = np.array([r[1] for r in rays], dtype=np.float32)
        elev_deg = float(np.median([r[0] for r in rays]))
        med_ts = float(np.median([r[2] for r in rays]))
        sweep_time = datetime.fromtimestamp(med_ts, tz=timezone.utc)
        moms_out = {}
        for name in want:
            entries = [r[3][name] for r in rays if name in r[3]]
            if len(entries) < 180:
                continue
            first_m = entries[0][1]
            size_m = entries[0][2]
            max_g = max(e[0].shape[0] for e in entries)
            grid = np.full((len(rays), max_g), np.nan, dtype=np.float32)
            for i, r in enumerate(rays):
                if name in r[3]:
                    d = r[3][name][0]
                    grid[i, :d.shape[0]] = d
            moms_out[name] = {
                "data": grid,
                "first_gate_m": first_m,
                "gate_size_m": size_m,
            }
        if moms_out:
            sweeps.append({
                "elev_num": elev_num,
                "elev_deg": elev_deg,
                "time": sweep_time,
                "azimuth": az,
                "moments": moms_out,
            })

    return {
        "station": station,
        "time": vol_time,
        "sweeps": sweeps,
    }


def polar_to_latlon(radar_lat: float, radar_lon: float, range_km: float, az_deg: float):
    R = 6371.0
    d = range_km / R
    brng = np.radians(az_deg)
    lat1 = np.radians(radar_lat)
    lon1 = np.radians(radar_lon)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(brng))
    lon2 = lon1 + np.arctan2(
        np.sin(brng) * np.sin(d) * np.cos(lat1),
        np.cos(d) - np.sin(lat1) * np.sin(lat2),
    )
    return float(np.degrees(lat2)), float(np.degrees(lon2))


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * R * np.arcsin(np.sqrt(a)))
