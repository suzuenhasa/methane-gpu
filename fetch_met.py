#!/usr/bin/env python3
"""
Fetch real synoptic pressure-level meteorology (T(P), surface_pressure, elevation)
for any Sentinel-5P orbit date/UTC hour via the free Open-Meteo Historical Forecast
API (ECMWF IFS / GFS archive) and save a compact binary grid (.metbin, "SMET" v1)
consumed directly by disamar-swath-gpu --met <file>.

Usage:
  python3 fetch_met.py --date 2025-06-03 --hour 18 \
    --lat-min -60 --lat-max 80 --lon-min -140 --lon-max -30 --step 5 \
    --out data/orbit39588_met_20250603T18Z.metbin
"""
import argparse
import json
import os
import struct
import time
import urllib.request
import numpy as np

SMET_MAGIC = 0x54454D53  # "SMET"
PLEVS_HPA = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 100, 50]


def fetch_batch(lats, lons, date_str, hour_idx):
    lat_s = ",".join(f"{x:.2f}" for x in lats)
    lon_s = ",".join(f"{x:.2f}" for x in lons)
    vars_list = [f"temperature_{p}hPa" for p in PLEVS_HPA] + ["surface_pressure", "temperature_2m"]
    url = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={lat_s}&longitude={lon_s}"
        f"&start_date={date_str}&end_date={date_str}"
        f"&hourly={','.join(vars_list)}&timezone=UTC"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "disamar-gpu/swath_v2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict):
        data = [data]
    out_T = np.full((len(lats), len(PLEVS_HPA)), np.nan, dtype=np.float32)
    out_sp = np.full(len(lats), 1013.25, dtype=np.float32)
    out_elev = np.full(len(lats), 0.0, dtype=np.float32)
    for i, item in enumerate(data):
        out_elev[i] = float(item.get("elevation", 0.0) or 0.0) * 1e-3  # m -> km
        h = item.get("hourly", {})
        sp_arr = h.get("surface_pressure", [])
        if len(sp_arr) > hour_idx and sp_arr[hour_idx] is not None:
            out_sp[i] = float(sp_arr[hour_idx])
        t2_arr = h.get("temperature_2m", [])
        t2_k = (float(t2_arr[hour_idx]) + 273.15) if (len(t2_arr) > hour_idx and t2_arr[hour_idx] is not None) else 288.15
        for k, p in enumerate(PLEVS_HPA):
            arr = h.get(f"temperature_{p}hPa", [])
            if len(arr) > hour_idx and arr[hour_idx] is not None:
                out_T[i, k] = float(arr[hour_idx]) + 273.15
        # Fill any missing low/high levels smoothly
        if np.isnan(out_T[i, 0]):
            out_T[i, 0] = t2_k
        valid = np.where(np.isfinite(out_T[i]))[0]
        if len(valid) > 0 and len(valid) < len(PLEVS_HPA):
            out_T[i] = np.interp(np.arange(len(PLEVS_HPA)), valid, out_T[i, valid])
        elif len(valid) == 0:
            out_T[i] = np.array([288, 284, 279, 268, 252, 240, 228, 222, 217, 217, 217], dtype=np.float32)
    return out_T, out_sp, out_elev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--hour", type=int, default=18, help="UTC hour (0..23)")
    ap.add_argument("--lat-min", type=float, default=-60.0)
    ap.add_argument("--lat-max", type=float, default=80.0)
    ap.add_argument("--lon-min", type=float, default=-140.0)
    ap.add_argument("--lon-max", type=float, default=-30.0)
    ap.add_argument("--step", type=float, default=5.0, help="Grid spacing in degrees")
    ap.add_argument("--out", required=True, help="Output .metbin path")
    args = ap.parse_args()

    lats_1d = np.arange(args.lat_min, args.lat_max + 0.01, args.step, dtype=np.float32)
    lons_1d = np.arange(args.lon_min, args.lon_max + 0.01, args.step, dtype=np.float32)
    n_lat, n_lon, n_p = len(lats_1d), len(lons_1d), len(PLEVS_HPA)
    lat_grid, lon_grid = np.meshgrid(lats_1d, lons_1d, indexing="ij")
    flat_lat = lat_grid.ravel()
    flat_lon = lon_grid.ravel()
    total = len(flat_lat)
    print(f"[fetch_met] Fetching {n_lat}x{n_lon} = {total} points ({n_p} p-levels) for {args.date} {args.hour:02d}:00 UTC ...")

    T_all = np.zeros((total, n_p), dtype=np.float32)
    sp_all = np.zeros(total, dtype=np.float32)
    elev_all = np.zeros(total, dtype=np.float32)

    B = 30
    for i0 in range(0, total, B):
        i1 = min(total, i0 + B)
        for attempt in range(3):
            try:
                t_b, sp_b, el_b = fetch_batch(flat_lat[i0:i1], flat_lon[i0:i1], args.date, args.hour)
                T_all[i0:i1] = t_b
                sp_all[i0:i1] = sp_b
                elev_all[i0:i1] = el_b
                print(f"  [{i1}/{total}] ok", flush=True)
                break
            except Exception as e:
                print(f"  batch {i0}..{i1} retry {attempt+1}: {e}", flush=True)
                time.sleep(1.0)
        else:
            raise RuntimeError(f"Failed batch {i0}..{i1}")
        time.sleep(0.1)

    T_grid = T_all.reshape(n_lat, n_lon, n_p)
    sp_grid = sp_all.reshape(n_lat, n_lon)
    elev_grid = elev_all.reshape(n_lat, n_lon)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        # Header: magic, version=1, n_lat, n_lon, n_p, lat0, dlat, lon0, dlon
        f.write(struct.pack("<5I4f", SMET_MAGIC, 1, n_lat, n_lon, n_p,
                            float(lats_1d[0]), float(args.step), float(lons_1d[0]), float(args.step)))
        np.asarray(PLEVS_HPA, dtype=np.float32).tofile(f)
        T_grid.astype(np.float32).tofile(f)
        sp_grid.astype(np.float32).tofile(f)
        elev_grid.astype(np.float32).tofile(f)

    print(f"[fetch_met] Saved {args.out} ({os.path.getsize(args.out)/1024:.1f} KB)")
    print(f"  T(1000 hPa): {T_grid[:,:,0].min():.1f}..{T_grid[:,:,0].max():.1f} K | "
          f"T(200 hPa): {T_grid[:,:,8].min():.1f}..{T_grid[:,:,8].max():.1f} K | "
          f"T(50 hPa): {T_grid[:,:,10].min():.1f}..{T_grid[:,:,10].max():.1f} K")


if __name__ == "__main__":
    main()
