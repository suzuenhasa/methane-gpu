#!/usr/bin/env python3
"""
Validate and plot full-orbit Sentinel-5P TROPOMI GPU methane retrievals
against official ESA/SRON S5P_OFFL_L2__CH4___ (Orbit 39560, 2025-06-01).

Generates:
  1. assets/orbit39560_swath_validation.png
     (4-panel: GPU Full-Physics XCH4 map, SRON L2 map, pixel-for-pixel scatter,
      multi-gas H2O/CO & albedo-dependence SWIR-only vs Full-Physics comparison)
  2. assets/orbit39560_permian_and_spectra.png
     (4-panel: Permian Basin GPU XCH4 plume zoom, Permian Basin SRON L2 zoom,
      real Band 7+8 SWIR spectral fit, real Band 6 NIR O2-A fit + 12-layer AK)
"""
import argparse
import json
import os
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

CH4_DTYPE = np.dtype([
    ("scan", "i4"), ("gpx", "i4"),
    ("lat", "f4"), ("lon", "f4"), ("sza", "f4"), ("vza", "f4"), ("raa", "f4"),
    ("ps", "f4"), ("zs", "f4"),
    ("xch4", "f4"), ("prec", "f4"), ("h2o", "f4"), ("co", "f4"),
    ("aodn", "f4"), ("aods", "f4"), ("asz", "f4"), ("az", "f4"),
    ("albs", "f4"), ("albn", "f4"), ("dls7", "f4"), ("dls8", "f4"), ("dln", "f4"), ("fl", "f4"),
    ("c2s", "f4"), ("c2n", "f4"), ("rmss", "f4"), ("rmsn", "f4"), ("dfsc", "f4"), ("dfsa", "f4"),
    ("niter", "i4"), ("conv", "i4"),
    ("ak", "12f4"), ("prof", "12f4"),
    ("l2qa", "f4"), ("l2r", "f4"), ("l2b", "f4"), ("l2p", "f4"),
    ("l2h2o", "f4"), ("l2co", "f4"), ("l2aodn", "f4"), ("l2aods", "f4"),
    ("l2asz", "f4"), ("l2az", "f4"), ("l2albn", "f4"), ("l2albs", "f4"),
    ("l2c2s", "f4"), ("l2c2n", "f4"),
])


def load_ch4out(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I8f", f.read(64))
    arr = np.fromfile(path, dtype=CH4_DTYPE, offset=64)
    meta = {
        "P_total": hdr[2], "n_scan": hdr[3], "n_gpx": hdr[4], "mode_id": hdr[6],
        "gpu_s": hdr[8], "wall_s": hdr[9], "tput": hdr[10],
    }
    return meta, arr


def load_geojson_lines(path):
    segs = []
    if not os.path.exists(path):
        return segs
    with open(path, "r") as f:
        gj = json.load(f)
    for feat in gj.get("features", []):
        g = feat.get("geometry", {})
        t = g.get("type", "")
        c = g.get("coordinates", [])
        if t == "Polygon":
            for ring in c:
                segs.append(np.asarray(ring, dtype=np.float32))
        elif t == "MultiPolygon":
            for poly in c:
                for ring in poly:
                    segs.append(np.asarray(ring, dtype=np.float32))
        elif t == "LineString":
            segs.append(np.asarray(c, dtype=np.float32))
        elif t == "MultiLineString":
            for ln in c:
                segs.append(np.asarray(ln, dtype=np.float32))
    return segs


def draw_map_bg(ax, land_segs, border_segs, xlim, ylim):
    ax.set_facecolor("#eef3f7")
    for s in land_segs:
        if len(s) < 2:
            continue
        if s[:, 0].max() < xlim[0] - 5 or s[:, 0].min() > xlim[1] + 5:
            continue
        if s[:, 1].max() < ylim[0] - 5 or s[:, 1].min() > ylim[1] + 5:
            continue
        ax.plot(s[:, 0], s[:, 1], color="#55606e", lw=0.45, zorder=3)
    for s in border_segs:
        if len(s) < 2:
            continue
        if s[:, 0].max() < xlim[0] - 5 or s[:, 0].min() > xlim[1] + 5:
            continue
        if s[:, 1].max() < ylim[0] - 5 or s[:, 1].min() > ylim[1] + 5:
            continue
        ax.plot(s[:, 0], s[:, 1], color="#7a8490", lw=0.35, ls="--", zorder=3)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(True, color="#cbd5e1", lw=0.4, ls=":")


def calc_stats(x, y):
    d = x - y
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else 0.0
    bias = float(np.median(d))
    mbias = float(np.mean(d))
    sd = float(np.std(d))
    rmse = float(np.sqrt(np.mean(d ** 2)))
    mad = float(1.4826 * np.median(np.abs(d - bias)))
    return dict(n=len(x), r=r, bias=bias, mbias=mbias, sd=sd, rmse=rmse, mad=mad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp", required=True, help="Full-physics .ch4out")
    ap.add_argument("--swir", default="", help="Optional SWIR-only .ch4out")
    ap.add_argument("--spec", default="", help="Optional pixel 0 spectrum CSV")
    ap.add_argument("--out-dir", default="assets")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    m_fp, fp = load_ch4out(args.fp)
    ok = np.isfinite(fp["xch4"]) & (fp["xch4"] > 1500) & (fp["xch4"] < 2400) & (fp["l2r"] > 1500) & (fp["l2r"] < 2400)
    # Quality screen matching operational chi2 / RMS filtering
    ok_q = ok & (fp["rmss"] < 3.0) & (fp["rmsn"] < 3.0)

    st_raw = calc_stats(fp["xch4"][ok_q], fp["l2r"][ok_q])
    st_bc  = calc_stats(fp["xch4"][ok_q], fp["l2b"][ok_q])
    st_h2o = calc_stats(fp["h2o"][ok_q], fp["l2h2o"][ok_q])
    st_co  = calc_stats(fp["co"][ok_q], fp["l2co"][ok_q])

    print(f"\n=== FULL-PHYSICS ORBIT 39560 VALIDATION (N={st_raw['n']}/{len(fp)}, GPU={m_fp['gpu_s']:.2f}s, {m_fp['tput']:.1f} px/s) ===")
    print(f"  XCH4 vs SRON L2 raw: r={st_raw['r']:.4f} | med bias={st_raw['bias']:+.2f} ppb | SD={st_raw['sd']:.2f} ppb | MAD={st_raw['mad']:.2f} ppb | RMSE={st_raw['rmse']:.2f} ppb")
    print(f"  XCH4 vs SRON L2 bc : r={st_bc['r']:.4f} | med bias={st_bc['bias']:+.2f} ppb | SD={st_bc['sd']:.2f} ppb | MAD={st_bc['mad']:.2f} ppb | RMSE={st_bc['rmse']:.2f} ppb")
    print(f"  H2O  vs SRON L2    : r={st_h2o['r']:.4f} | med {np.median(fp['h2o'][ok_q]):.1f} vs {np.median(fp['l2h2o'][ok_q]):.1f} mol/m^2")
    print(f"  CO   vs SRON L2    : r={st_co['r']:.4f} | med {np.median(fp['co'][ok_q]):.4f} vs {np.median(fp['l2co'][ok_q]):.4f} mol/m^2")
    print(f"  AOD_NIR med={np.median(fp['aodn'][ok_q]):.3f} (L2 {np.median(fp['l2aodn'][ok_q]):.3f}) | AOD_SWIR med={np.median(fp['aods'][ok_q]):.3f} (L2 {np.median(fp['l2aods'][ok_q]):.3f})")
    print(f"  SWIR RMS med={np.median(fp['rmss'][ok_q]):.3f}% | NIR RMS med={np.median(fp['rmsn'][ok_q]):.3f}% | DFS_CH4={np.median(fp['dfsc'][ok_q]):.2f} | DFS_aer={np.median(fp['dfsa'][ok_q]):.2f}")

    # Regional checks: Permian Basin & Lamont OK
    m_perm = ok_q & (fp["lat"] >= 30.5) & (fp["lat"] <= 33.5) & (fp["lon"] >= -104.5) & (fp["lon"] <= -101.0)
    m_lam  = ok_q & (fp["lat"] >= 35.6) & (fp["lat"] <= 37.6) & (fp["lon"] >= -98.5) & (fp["lon"] <= -96.5)
    if m_perm.sum() > 10:
        sp = calc_stats(fp["xch4"][m_perm], fp["l2r"][m_perm])
        print(f"  Permian Basin (N={m_perm.sum()}): GPU med={np.median(fp['xch4'][m_perm]):.1f} p95={np.percentile(fp['xch4'][m_perm],95):.1f} ppb | "
              f"SRON raw med={np.median(fp['l2r'][m_perm]):.1f} p95={np.percentile(fp['l2r'][m_perm],95):.1f} ppb | r={sp['r']:.4f} sd={sp['sd']:.1f} ppb")
    if m_lam.sum() > 10:
        sl = calc_stats(fp["xch4"][m_lam], fp["l2r"][m_lam])
        print(f"  Lamont OK     (N={m_lam.sum()}): GPU med={np.median(fp['xch4'][m_lam]):.1f} ppb | SRON raw med={np.median(fp['l2r'][m_lam]):.1f} ppb | r={sl['r']:.4f} sd={sl['sd']:.1f} ppb")

    sw = None
    m_sw = None
    if args.swir and os.path.exists(args.swir):
        m_sw, sw = load_ch4out(args.swir)
        ok_sw = np.isfinite(sw["xch4"]) & (sw["xch4"] > 1500) & (sw["xch4"] < 2400) & (sw["l2r"] > 1500) & (sw["l2r"] < 2400) & (sw["rmss"] < 3.0)
        st_sw_r = calc_stats(sw["xch4"][ok_sw], sw["l2r"][ok_sw])
        st_sw_b = calc_stats(sw["xch4"][ok_sw], sw["l2b"][ok_sw])
        print(f"\n=== SWIR-ONLY BASELINE (N={st_sw_r['n']}/{len(sw)}, GPU={m_sw['gpu_s']:.2f}s, {m_sw['tput']:.1f} px/s) ===")
        print(f"  XCH4 vs SRON L2 raw: r={st_sw_r['r']:.4f} | med bias={st_sw_r['bias']:+.2f} ppb | SD={st_sw_r['sd']:.2f} ppb | MAD={st_sw_r['mad']:.2f} ppb")
        print(f"  XCH4 vs SRON L2 bc : r={st_sw_b['r']:.4f} | med bias={st_sw_b['bias']:+.2f} ppb | SD={st_sw_b['sd']:.2f} ppb | MAD={st_sw_b['mad']:.2f} ppb")

    land_segs = load_geojson_lines("cache/ne_50m_land.geojson")
    border_segs = load_geojson_lines("cache/ne_50m_borders.geojson")

    # ========================================================================
    # FIGURE 1: Full-Orbit Swath Maps + Pixel-for-Pixel Validation + Albedo/Gas
    # ========================================================================
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=160)
    xlim, ylim = (-130, -52), (-52, 68)
    vmin, vmax = 1810, 1955

    # Panel A: GPU Full-Physics XCH4
    ax = axes[0, 0]
    draw_map_bg(ax, land_segs, border_segs, xlim, ylim)
    sc = ax.scatter(fp["lon"][ok_q], fp["lat"][ok_q], c=fp["xch4"][ok_q],
                    s=1.2, cmap="turbo", vmin=vmin, vmax=vmax, rasterized=True, zorder=4)
    ax.plot([-103.2, -90.5, -90.5, -103.2, -103.2], [27.5, 27.5, 37.5, 37.5, 27.5], color="black", lw=1.1, zorder=5)
    ax.text(-89.8, 25.5, "S.-Central US (Fig. 2)", fontsize=7.6, fontweight="bold", color="#111",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94a3b8", alpha=0.88), zorder=6)
    cb = plt.colorbar(sc, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("XCH$_4$ (ppb)")
    ax.set_title(f"(a) methane-gpu Full-Physics NIR+SWIR (N={st_raw['n']:,}, {m_fp['gpu_s']:.1f}s GPU)")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")

    # Panel B: Official ESA/SRON L2__CH4___ (bias-corrected operational product)
    ax = axes[0, 1]
    draw_map_bg(ax, land_segs, border_segs, xlim, ylim)
    sc2 = ax.scatter(fp["lon"][ok_q], fp["lat"][ok_q], c=fp["l2b"][ok_q],
                     s=1.2, cmap="turbo", vmin=vmin, vmax=vmax, rasterized=True, zorder=4)
    ax.plot([-103.2, -90.5, -90.5, -103.2, -103.2], [27.5, 27.5, 37.5, 37.5, 27.5], color="black", lw=1.1, zorder=5)
    cb2 = plt.colorbar(sc2, ax=ax, fraction=0.042, pad=0.02)
    cb2.set_label("XCH$_4$ (ppb)")
    ax.set_title("(b) Official ESA/SRON L2__CH4___ (bias-corrected, Orbit 39560)")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")

    # Panel C: Pixel-for-Pixel 2D Density Scatter (GPU vs SRON bias-corrected)
    ax = axes[1, 0]
    x_ref = fp["l2b"][ok_q]
    y_gpu = fp["xch4"][ok_q]
    h = ax.hist2d(x_ref, y_gpu, bins=110, range=[[1780, 2000], [1780, 2000]],
                  cmap="inferno", norm=LogNorm(vmin=1), cmin=1)
    ax.plot([1780, 2000], [1780, 2000], color="#475569", ls="--", lw=1.2, label="1:1")
    ax.plot([1780, 2000], [1780 + st_bc["bias"], 2000 + st_bc["bias"]], "c-", lw=1.0, alpha=0.8,
            label=f"Median offset ({st_bc['bias']:+.1f} ppb)")
    plt.colorbar(h[3], ax=ax, fraction=0.046, pad=0.02, label="Pixels / bin")
    txt = (f"N = {st_bc['n']:,}\n"
           f"vs L2 bc: r = {st_bc['r']:.4f}\n"
           f"  bias = {st_bc['bias']:+.2f} ppb | SD = {st_bc['sd']:.2f} ppb\n"
           f"  MAD = {st_bc['mad']:.2f} ppb\n"
           f"vs L2 raw: r = {st_raw['r']:.4f} | bias = {st_raw['bias']:+.2f} ppb\n"
           f"H$_2$O r = {st_h2o['r']:.4f} | CO r = {st_co['r']:.4f}")
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#94a3b8", alpha=0.92))
    ax.set_title("(c) Pixel-for-Pixel XCH$_4$ Validation (Full-Physics vs SRON L2)")
    ax.set_xlabel("SRON L2__CH4___ XCH$_4$ bias-corrected (ppb)")
    ax.set_ylabel("methane-gpu Full-Physics XCH$_4$ (ppb)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, color="#cbd5e1", lw=0.4, ls=":")

    # Panel D: Albedo-binned XCH4 bias vs SRON L2 bias-corrected (Full-Physics vs SWIR-only)
    ax = axes[1, 1]
    bins = np.array([0.02, 0.05, 0.08, 0.11, 0.14, 0.18, 0.23, 0.30, 0.42])
    mids, fp_med, fp_iqr, sw_med, sw_iqr = [], [], [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mb = ok_q & (fp["l2albs"] >= b0) & (fp["l2albs"] < b1)
        if mb.sum() < 25:
            continue
        mids.append(0.5 * (b0 + b1))
        df = fp["xch4"][mb] - fp["l2b"][mb]
        fp_med.append(np.median(df))
        fp_iqr.append(0.5 * (np.percentile(df, 75) - np.percentile(df, 25)))
        if sw is not None:
            mbs = ok_sw & (sw["l2albs"] >= b0) & (sw["l2albs"] < b1)
            if mbs.sum() >= 25:
                ds = sw["xch4"][mbs] - sw["l2b"][mbs]
                sw_med.append(np.median(ds))
                sw_iqr.append(0.5 * (np.percentile(ds, 75) - np.percentile(ds, 25)))
            else:
                sw_med.append(np.nan); sw_iqr.append(np.nan)
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.errorbar(mids, fp_med, yerr=fp_iqr, fmt="o-", color="#0f766e", lw=2.0, capsize=3,
                label=f"Full-Physics NIR+SWIR (SD={st_bc['sd']:.1f} ppb)")
    if sw is not None and len(sw_med) == len(mids):
        ax.errorbar(mids, sw_med, yerr=sw_iqr, fmt="s--", color="#c2410c", lw=1.7, capsize=3,
                    label=f"SWIR-Only Baseline (SD={st_sw_b['sd']:.1f} ppb)")
    ax.set_title("(d) Surface-Albedo Bias (GPU $-$ SRON bias-corrected)")
    ax.set_xlabel("SWIR Surface Albedo (2345 nm)")
    ax.set_ylabel("Median $\\Delta$XCH$_4$ $\\pm$ IQR/2 (ppb)")
    ax.set_ylim(-65, 25)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, color="#cbd5e1", lw=0.4, ls=":")

    fig.suptitle("Sentinel-5P TROPOMI Orbit 39560 (2025-06-01) — Full-Physics GPU Methane Retrieval", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p1 = os.path.join(args.out_dir, "orbit39560_swath_validation.png")
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    print(f"[FIG] Saved {p1}")

    # ========================================================================
    # FIGURE 2: South-Central US Zoom + Real SWIR & NIR Spectral Fits + Col AK
    # ========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=160)
    pxlim, pylim = (-103.2, -90.5), (27.5, 37.5)
    pvmin, pvmax = 1875, 1965

    # Panel A: South-Central US GPU Full-Physics
    ax = axes[0, 0]
    draw_map_bg(ax, land_segs, border_segs, pxlim, pylim)
    mp = ok_q & (fp["lon"] >= pxlim[0]) & (fp["lon"] <= pxlim[1]) & (fp["lat"] >= pylim[0]) & (fp["lat"] <= pylim[1])
    sc_p1 = ax.scatter(fp["lon"][mp], fp["lat"][mp], c=fp["xch4"][mp], s=10, marker="s",
                       cmap="turbo", vmin=pvmin, vmax=pvmax, edgecolors="none", zorder=4)
    ax.plot(-102.1, 31.9, "w*", ms=8, mec="k", mew=0.6, zorder=6)
    ax.text(-101.8, 31.3, "Permian", fontsize=7.8, fontweight="bold", color="#111",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75), zorder=7)
    ax.plot(-97.49, 36.60, "w^", ms=6.5, mec="k", mew=0.6, zorder=6)
    ax.text(-97.2, 36.65, "Lamont TCCON", fontsize=7.5, fontweight="bold", color="#111",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75), zorder=7)
    plt.colorbar(sc_p1, ax=ax, fraction=0.045, pad=0.02, label="XCH$_4$ (ppb)")
    ax.set_title(f"(a) South-Central US — methane-gpu Full-Physics (N={mp.sum():,})")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")

    # Panel B: South-Central US SRON L2__CH4___ (bias-corrected)
    ax = axes[0, 1]
    draw_map_bg(ax, land_segs, border_segs, pxlim, pylim)
    sc_p2 = ax.scatter(fp["lon"][mp], fp["lat"][mp], c=fp["l2b"][mp], s=10, marker="s",
                       cmap="turbo", vmin=pvmin, vmax=pvmax, edgecolors="none", zorder=4)
    ax.plot(-102.1, 31.9, "w*", ms=8, mec="k", mew=0.6, zorder=6)
    ax.plot(-97.49, 36.60, "w^", ms=6.5, mec="k", mew=0.6, zorder=6)
    plt.colorbar(sc_p2, ax=ax, fraction=0.045, pad=0.02, label="XCH$_4$ (ppb)")
    sp_box = calc_stats(fp["xch4"][mp], fp["l2b"][mp]) if mp.sum() > 5 else {"r": 0, "sd": 0}
    ax.set_title(f"(b) South-Central US — Official SRON L2 bc (r={sp_box['r']:.3f}, SD={sp_box['sd']:.1f} ppb)")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")

    # Panel C: SWIR Band 7+8 Spectral Fit
    ax = axes[1, 0]
    if args.spec and os.path.exists(args.spec):
        sd = np.loadtxt(args.spec, delimiter=",", skiprows=1)
        ms = ((sd[:, 0] == 7) | (sd[:, 0] == 8)) & (sd[:, 4] > 0)
        wl_s, ym_s, yf_s = sd[ms, 1], sd[ms, 2], sd[ms, 3]
        rms_s = 100.0 * np.sqrt(np.mean((ym_s - yf_s) ** 2)) / np.max(ym_s)
        ax.plot(wl_s, ym_s, color="#1e293b", lw=0.9, label="TROPOMI L1B BD7+BD8")
        ax.plot(wl_s, yf_s, color="#e11d48", lw=0.75, alpha=0.88, label=f"GPU Full-Physics (RMS={rms_s:.2f}%)")
        ax.plot(wl_s, (ym_s - yf_s) * 5.0 + 0.005, color="#0284c7", lw=0.6, alpha=0.85, label="Residual $\\times 5$ (offset +0.005)")
        ax.axvline(2342.6, color="#64748b", lw=0.7, ls=":")
        ax.text(2318, np.max(ym_s) * 0.94, "Band 7", fontsize=8, color="#475569")
        ax.text(2360, np.max(ym_s) * 0.94, "Band 8", fontsize=8, color="#475569")
        ax.set_xlim(2305, 2385)
        ax.legend(loc="lower left", fontsize=8)
    ax.set_title("(c) Real SWIR Band 7+8 Spectral Fit (CH$_4$ + H$_2$O + CO, 863 ch)")
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance")
    ax.grid(True, color="#cbd5e1", lw=0.4, ls=":")

    # Panel D: NIR Band 6 O2-A Fit + Inset 12-Layer Column Averaging Kernel
    ax = axes[1, 1]
    if args.spec and os.path.exists(args.spec):
        mn = (sd[:, 0] == 6) & (sd[:, 4] > 0)
        wl_n, ym_n, yf_n = sd[mn, 1], sd[mn, 2], sd[mn, 3]
        rms_n = 100.0 * np.sqrt(np.mean((ym_n - yf_n) ** 2)) / np.max(ym_n)
        ax.plot(wl_n, ym_n, color="#1e293b", lw=1.2, label="TROPOMI L1B BD6 (native)")
        ax.plot(wl_n, yf_n, color="#059669", lw=1.0, ls="--", label=f"GPU 6-Stream AD (RMS={rms_n:.2f}%)")
        ax.plot(wl_n, (ym_n - yf_n) * 5.0 + 0.01, color="#7c3aed", lw=0.7, label="Residual $\\times 5$ (offset +0.01)")
        ax.set_xlim(758.3, 769.7)
        ax.set_ylim(-0.025, np.max(ym_n) * 1.12)
        ax.legend(loc="lower right", fontsize=7.4, framealpha=0.94)
        # Inset: 12-layer column averaging kernel placed cleanly in open mid-right space
        ax_in = ax.inset_axes([0.59, 0.29, 0.37, 0.35])
        ax_in.set_facecolor("white")
        ax_in.patch.set_alpha(0.95)
        ak_med = np.median(fp["ak"][ok_q], axis=0)
        p_norm = (np.arange(12) + 0.5) / 12.0
        ax_in.plot(ak_med, p_norm, "o-", color="#0f766e", ms=3.5, lw=1.4)
        ax_in.axvline(1.0, color="#64748b", lw=0.7, ls="--")
        ax_in.invert_yaxis()
        ax_in.set_xlim(0.45, 1.20)
        ax_in.set_xlabel("Col AK", fontsize=7.2, labelpad=1)
        ax_in.set_ylabel("$P / P_s$", fontsize=7.2, labelpad=1)
        ax_in.text(0.05, 0.14, f"DFS={np.median(fp['dfsc'][ok_q]):.2f}", transform=ax_in.transAxes,
                   fontsize=7.0, fontweight="bold", color="#0f766e")
        ax_in.tick_params(labelsize=6.6)
        ax_in.grid(True, lw=0.3, ls=":")
    ax.set_title("(d) Co-Registered Band-6 O$_2$-A Fit & 12-Layer Column AK")
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance")
    ax.grid(True, color="#cbd5e1", lw=0.4, ls=":")

    fig.suptitle("South-Central US Methane Field & Coupled NIR+SWIR Radiative Transfer Diagnostics", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p2 = os.path.join(args.out_dir, "orbit39560_permian_and_spectra.png")
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    print(f"[FIG] Saved {p2}")


if __name__ == "__main__":
    main()
