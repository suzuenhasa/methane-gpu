#!/usr/bin/env python3
"""
Download global 0.05-deg (~5.5 km, matching TROPOMI footprint) ETOPO1 terrain
elevation & land/ocean mask from NOAA CoastWatch ERDDAP and write a compact
binary grid (cache/global_dem_0p05deg.bin, ~52 MB int16 meters) consumed by
methane-swath-gpu --dem <path> for standalone L1B mode.

Usage:
  python3 fetch_dem.py --step 3 --out cache/global_dem_0p05deg.bin
"""
import argparse
import ctypes
import os
import struct
import urllib.request
import numpy as np

DEM_MAGIC = 0x314D4544  # "DEM1"


def read_nc_var(nc_path, var_name):
    """Read classic NetCDF3/4 variable using system libnetcdf or libhdf5/scipy."""
    try:
        from scipy.io import netcdf_file
        with netcdf_file(nc_path, "r", mmap=False) as f:
            return np.array(f.variables[var_name][:])
    except Exception:
        pass
    h5 = ctypes.CDLL("/home/suzunik/anaconda3/lib/libhdf5.so")
    h5.H5open()
    h5.H5Fopen.restype = ctypes.c_int64; h5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
    h5.H5Dopen2.restype = ctypes.c_int64; h5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
    h5.H5Dget_space.restype = ctypes.c_int64; h5.H5Dget_space.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_ndims.restype = ctypes.c_int; h5.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_dims.restype = ctypes.c_int; h5.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
    h5.H5Dread.restype = ctypes.c_int; h5.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    h5.H5Dclose.argtypes = [ctypes.c_int64]; h5.H5Sclose.argtypes = [ctypes.c_int64]; h5.H5Fclose.argtypes = [ctypes.c_int64]
    H5T_NATIVE_FLOAT = ctypes.c_int64.in_dll(h5, "H5T_NATIVE_FLOAT_g").value
    f = h5.H5Fopen(nc_path.encode(), 0, 0)
    d = h5.H5Dopen2(f, var_name.encode(), 0)
    sp = h5.H5Dget_space(d)
    nd = h5.H5Sget_simple_extent_ndims(sp)
    dims = (ctypes.c_uint64 * nd)()
    h5.H5Sget_simple_extent_dims(sp, dims, None)
    arr = np.empty([dims[i] for i in range(nd)], dtype=np.float32)
    h5.H5Dread(d, H5T_NATIVE_FLOAT, 0, 0, 0, arr.ctypes.data)
    h5.H5Sclose(sp); h5.H5Dclose(d); h5.H5Fclose(f)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=3, help="Arcmin stride (3=0.05 deg, 6=0.10 deg)")
    ap.add_argument("--out", default="cache/global_dem_0p05deg.bin")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_nc = args.out + ".tmp.nc"
    url = f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude%5B(-90):{args.step}:(90)%5D%5B(-180):{args.step}:(180)%5D"
    print(f"[DEM] Downloading ETOPO1 ({args.step}-arcmin) from NOAA ERDDAP ...")
    req = urllib.request.Request(url, headers={"User-Agent": "methane-gpu/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_nc, "wb") as f:
        while True:
            blk = resp.read(1 << 20)
            if not blk:
                break
            f.write(blk)
    print(f"[DEM] Downloaded {os.path.getsize(tmp_nc)/1e6:.1f} MB -> parsing ...")

    lat = read_nc_var(tmp_nc, "latitude").astype(np.float64)
    lon = read_nc_var(tmp_nc, "longitude").astype(np.float64)
    alt = read_nc_var(tmp_nc, "altitude").astype(np.float32)
    os.remove(tmp_nc)

    # Ensure ascending latitude
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        alt = alt[::-1, :]
    dlat = float((lat[-1] - lat[0]) / (len(lat) - 1))
    dlon = float((lon[-1] - lon[0]) / (len(lon) - 1))
    alt_i16 = np.clip(np.rint(alt), -12000, 10000).astype(np.int16)

    with open(args.out, "wb") as f:
        f.write(struct.pack("<4I4f", DEM_MAGIC, 1, len(lat), len(lon),
                            float(lat[0]), dlat, float(lon[0]), dlon))
        alt_i16.tofile(f)
    print(f"[DEM] Wrote {args.out}: {len(lat)}x{len(lon)} (dlat={dlat:.4f}, dlon={dlon:.4f}, {os.path.getsize(args.out)/1e6:.2f} MB)")
    print(f"      Land fraction (z > 0 m): {100.0 * (alt_i16 > 0).mean():.1f}%, max elev={alt_i16.max()} m")


if __name__ == "__main__":
    main()
