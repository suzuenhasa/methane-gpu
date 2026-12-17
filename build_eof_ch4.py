#!/usr/bin/env python3
"""
build_eof_ch4.py — Extract wavelength-mapped SWIR (Band 7+8, 2305-2385 nm) and
NIR (Band 6 O2-A, 758.3-769.7 nm) Empirical Orthogonal Functions (K_EOF = 2
per band) via SVD from a single training orbit residual dump (--dump-res).

All other orbits & TCCON sites remain 100% strictly OUT-OF-SAMPLE!
"""
import struct
import sys
import numpy as np

CH4R_MAGIC = 0x52344843  # "CH4R"
CH4E_MAGIC = 0x45344843  # "CH4E"
K_EOF = 2


def fit_band_eof(wl_mat, res_mat, wmin, wmax, nw, tag, max_rms=0.03):
    wg = np.linspace(wmin, wmax, nw, dtype=np.float64)
    N = res_mat.shape[0]
    M = np.zeros((N, nw), dtype=np.float64)
    ok = np.zeros(N, dtype=bool)
    for i in range(N):
        w = wl_mat[i]
        r = res_mat[i]
        m_v = np.isfinite(w) & np.isfinite(r) & (w > wmin - 1.0) & (w < wmax + 1.0) & (np.abs(r) < 0.2)
        if m_v.sum() < 40:
            continue
        rms = np.sqrt(np.mean(r[m_v] ** 2))
        if rms > max_rms or rms < 1e-6:
            continue
        wi = w[m_v]; ri = r[m_v]
        order = np.argsort(wi)
        M[i] = np.interp(wg, wi[order], ri[order], left=0.0, right=0.0)
        ok[i] = True
    M = M[ok]
    M[:, :6] = 0.0
    M[:, -6:] = 0.0
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    scales = S[:K_EOF] / np.sqrt(max(1, M.shape[0]))
    vecs = (Vt[:K_EOF] * scales[:, None]).astype(np.float32)
    var_exp = 100.0 * np.sum(S[:K_EOF] ** 2) / max(np.sum(S ** 2), 1e-18)
    rms_raw = 100.0 * np.sqrt(np.mean(M ** 2))
    M_proj = M - (U[:, :K_EOF] * S[:K_EOF]) @ Vt[:K_EOF]
    rms_after = 100.0 * np.sqrt(np.mean(M_proj ** 2))
    print(f"  [{tag:4s}] N_ok={M.shape[0]:5d} | top-{K_EOF} EOFs explain {var_exp:5.1f}% var | RMS {rms_raw:.3f}% -> {rms_after:.3f}%")
    return wg.astype(np.float32), vecs


def main():
    res_path = sys.argv[1] if len(sys.argv) > 1 else "out/res_train_36506.bin"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "cache/ch4_eof_v1.bin"

    with open(res_path, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        magic, ver, N, N_swir, N_nir, n_gpx_s, n_gpx_n, _ = hdr
        assert magic == CH4R_MAGIC, f"Bad magic 0x{magic:08x}"
        wl_s_row = np.frombuffer(f.read(4 * n_gpx_s * N_swir), dtype=np.float32).reshape(n_gpx_s, N_swir)
        wl_n_row = np.frombuffer(f.read(4 * n_gpx_n * N_nir),  dtype=np.float32).reshape(n_gpx_n, N_nir)
        gpx_s = np.frombuffer(f.read(4 * N), dtype=np.int32)
        gpx_n = np.frombuffer(f.read(4 * N), dtype=np.int32)
        res_s = np.frombuffer(f.read(4 * N * N_swir), dtype=np.float32).reshape(N, N_swir)
        res_n = np.frombuffer(f.read(4 * N * N_nir),  dtype=np.float32).reshape(N, N_nir)

    print(f"[CH4-EOF] Loaded {N:,} residual spectra from {res_path} (N_swir={N_swir}, N_nir={N_nir})")
    wl_s_mat = wl_s_row[np.clip(gpx_s, 0, n_gpx_s - 1)]
    wl_n_mat = wl_n_row[np.clip(gpx_n, 0, n_gpx_n - 1)]

    wg_s, vecs_s = fit_band_eof(wl_s_mat, res_s, 2305.5, 2384.5, 800, "SWIR", max_rms=0.025)
    wg_n, vecs_n = fit_band_eof(wl_n_mat, res_n,  758.4,  769.6, 160, "NIR",  max_rms=0.025)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<8I", CH4E_MAGIC, 1, K_EOF, len(wg_s), len(wg_n), 0, 0, 0))
        wg_s.tofile(f)
        vecs_s.tofile(f)
        wg_n.tofile(f)
        vecs_n.tofile(f)
    print(f"[CH4-EOF] Saved {out_path} ({(32 + 4*(len(wg_s)*(1+K_EOF) + len(wg_n)*(1+K_EOF)))/1024:.1f} KB)")


if __name__ == "__main__":
    main()
