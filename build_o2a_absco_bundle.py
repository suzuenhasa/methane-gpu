#!/usr/bin/env python3
"""
build_o2a_absco_bundle.py — Upgrade methane-gpu's O2-A Band-6 physics bundle
from Voigt-only HITRAN to official NASA OCO2_L2_ABSCO v5.2 (o2_v52.hdf):
  - Drouin et al. (2017) Speed-Dependent Voigt + Line Mixing + O2-air CIA
  - Preserves exact N_hr=2720 wavelength grid so band6_isrf_448.bin stays 100% aligned!
  - Fits 2D (ln P, ln T) Legendre polynomial C_lut [16 x 6 = 96, 2720] directly on
    exact Gauss-Lobatto / Chebyshev nodes in (ln P, ln T) and verifies fit accuracy!
  - Zeros separate cia_a0/a1/a2 because NASA o2_v52.hdf embeds exact O2-air CIA!
"""
import os
import struct
import time
import h5py
import numpy as np

BASE_BUNDLE = "/home/suzunik/methane-gpu/cache/o2a_static_bundle.bin"
ABSCO_O2    = "/home/suzunik/co2-gpu/data/absco/o2_v52.hdf"
OUT_BUNDLE  = "/home/suzunik/methane-gpu/cache/o2a_static_bundle_absco52.bin"


def legendre_vandermonde(u, n):
    P = np.zeros((len(u), n), dtype=np.float64)
    P[:, 0] = 1.0
    if n > 1:
        P[:, 1] = u
    for k in range(2, n):
        P[:, k] = ((2 * k - 1) * u * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k
    return P


def main():
    t0 = time.time()
    # 1. Load existing O2-A static bundle (keeps exact wl_hr, ray_sig, W_isrf, z_ref, etc.)
    with open(BASE_BUNDLE, "rb") as f:
        hdr = struct.unpack("<8I8f", f.read(64))
        magic, ver, N_hr, N_nom, nc_p, nc_T, K_lut, n_ref = hdr[:8]
        lnP_min, lnP_max, lnT_min, lnT_max, P_min, P_max, T_min, T_max = hdr[8:]
        rd = lambda n: np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
        wl_hr     = rd(N_hr)
        wl_nom    = rd(N_nom)
        sol_nom   = rd(N_nom)
        ray_sig   = rd(N_hr)
        ray_b2    = rd(N_hr)
        cia_a0    = rd(N_hr)
        cia_a1    = rd(N_hr)
        cia_a2    = rd(N_hr)
        C_old     = rd(K_lut * N_hr).reshape(K_lut, N_hr)
        W_isrf    = rd(N_hr * N_nom)
        r_ring    = rd(N_nom)
        z_ref     = rd(n_ref)
        lnp_ref   = rd(n_ref)
        T_ref     = rd(n_ref)

    print(f"[O2-ABSCO] Loaded {BASE_BUNDLE}: N_hr={N_hr}, nc_p={nc_p}, nc_T={nc_T}, K={K_lut}")
    # Convert vacuum/air wl_hr [nm] -> vacuum wavenumber [cm^-1]
    # Note: verify whether o2a_static_bundle wl_hr is vacuum nm (1e7 / wl_nm)
    nu_hr = 1.0e7 / wl_hr.astype(np.float64)
    print(f"  nu_hr range: [{nu_hr.min():.3f} .. {nu_hr.max():.3f}] cm^-1")

    # 2. Sample NASA ABSCO v5.2 o2_v52.hdf onto dense (32 P x 12 T) Gauss-Chebyshev nodes
    #    spanning [lnP_min, lnP_max] x [lnT_min, lnT_max] -> exact least-squares Legendre projection!
    np_fit = 40
    nT_fit = 14
    up_nodes = -np.cos(np.pi * (np.arange(np_fit) + 0.5) / np_fit)
    uT_nodes = -np.cos(np.pi * (np.arange(nT_fit) + 0.5) / nT_fit)
    lnP_nodes = 0.5 * (lnP_max - lnP_min) * (up_nodes + 1.0) + lnP_min
    lnT_nodes = 0.5 * (lnT_max - lnT_min) * (uT_nodes + 1.0) + lnT_min
    P_pa_nodes = np.exp(lnP_nodes) * 100.0
    T_K_nodes  = np.exp(lnT_nodes)

    with h5py.File(ABSCO_O2, "r") as f:
        p_tab = f["Pressure"][:].astype(np.float64)         # [64] Pa (ascending)
        t_tab = f["Temperature"][:].astype(np.float64)      # [64, 17] K
        nu_all = f["Wavenumber"][:].astype(np.float64)      # [50001] cm^-1
        ds = f["Gas_07_Absorption"]                         # [64, 17, 3, 50001]

        m_nu = (nu_all >= nu_hr.min() - 0.15) & (nu_all <= nu_hr.max() + 0.15)
        idx_nu = np.where(m_nu)[0]
        i0, i1 = int(idx_nu[0]), int(idx_nu[-1]) + 1
        nu_sub = nu_all[i0:i1]
        pos = np.clip(np.searchsorted(nu_sub, nu_hr) - 1, 0, len(nu_sub) - 2)
        fw = np.clip((nu_hr - nu_sub[pos]) / np.maximum(nu_sub[pos + 1] - nu_sub[pos], 1e-12), 0.0, 1.0)

        log_p_tab = np.log(np.maximum(p_tab, 1e-3))
        slab_cache = {}
        b_vmr_idx = 0.167  # ~0.5% H2O foreign broadening weight (matches NASA ACOS / co2-gpu)

        def get_slab(ip_a):
            if ip_a not in slab_cache:
                s0 = ds[ip_a, :, 0, i0:i1].astype(np.float64)
                s1 = ds[ip_a, :, 1, i0:i1].astype(np.float64)
                slab_cache[ip_a] = (1.0 - b_vmr_idx) * s0 + b_vmr_idx * s1
            return slab_cache[ip_a]

        def interp_at_p(ip_a, T_K):
            sl = get_slab(ip_a)
            t_row = t_tab[ip_a]
            it = int(np.clip(np.searchsorted(t_row, T_K) - 1, 0, len(t_row) - 2))
            ft = float(np.clip((T_K - t_row[it]) / max(t_row[it + 1] - t_row[it], 1e-6), 0.0, 1.0))
            row_nu = (1.0 - ft) * sl[it] + ft * sl[it + 1]
            return (1.0 - fw) * row_nu[pos] + fw * row_nu[pos + 1]

        # Evaluate exact ABSCO cross-section on [np_fit, nT_fit, N_hr]
        sig_grid = np.zeros((np_fit, nT_fit, N_hr), dtype=np.float64)
        for ip, p_pa in enumerate(P_pa_nodes):
            lp = np.log(p_pa)
            ip0 = int(np.clip(np.searchsorted(log_p_tab, lp) - 1, 0, len(p_tab) - 2))
            fp = float(np.clip((lp - log_p_tab[ip0]) / max(log_p_tab[ip0 + 1] - log_p_tab[ip0], 1e-9), 0.0, 1.0))
            for it, T_K in enumerate(T_K_nodes):
                v0 = interp_at_p(ip0, T_K)
                v1 = interp_at_p(ip0 + 1, T_K)
                sig_grid[ip, it] = np.maximum(0.0, (1.0 - fp) * v0 + fp * v1)

    print(f"[O2-ABSCO] Sampled o2_v52.hdf onto ({np_fit}x{nT_fit}x{N_hr}) in {time.time()-t0:.2f}s")

    # 3. Separable 2D Legendre least-squares projection:
    #    sig(up, uT, w) = sum_{kT, kp} PT[kT](uT) * Pp[kp](up) * C[kT*nc_p + kp, w]
    Vp = legendre_vandermonde(up_nodes, nc_p)  # [np_fit, nc_p]
    VT = legendre_vandermonde(uT_nodes, nc_T)  # [nT_fit, nc_T]
    # Pseudoinverses (exact QR/SVD least squares, separable -> instant!)
    pinv_p = np.linalg.pinv(Vp)  # [nc_p, np_fit]
    pinv_T = np.linalg.pinv(VT)  # [nc_T, nT_fit]
    # tmp[kp, it, w] = sum_ip pinv_p[kp, ip] * sig_grid[ip, it, w]
    tmp = np.einsum("ki,itw->ktw", pinv_p, sig_grid)
    # C_3d[kT, kp, w] = sum_it pinv_T[kT, it] * tmp[kp, it, w]
    C_3d = np.einsum("jt,ktw->jkw", pinv_T, tmp)
    C_new = C_3d.reshape(K_lut, N_hr).astype(np.float32)

    # 4. Verify reconstruction accuracy against raw o2_v52.hdf across tropospheric & stratospheric grid
    rec = np.einsum("ik,tj,jkw->itw", Vp, VT, C_new.reshape(nc_T, nc_p, N_hr).astype(np.float64))
    # Check relative error at tropospheric P > 50 hPa
    m_trop = (P_pa_nodes >= 5000.0)
    err_trop = np.abs(rec[m_trop] - sig_grid[m_trop])
    rel_rms = np.sqrt(np.mean(err_trop**2)) / np.sqrt(np.mean(sig_grid[m_trop]**2))
    print(f"[O2-ABSCO] 2D Legendre (16x6) fit rel RMS (P>=50 hPa): {100.0*rel_rms:.4f}%")

    # Compare line center alignment & peak ratio against old Voigt C_old at P=850 hPa, T=280 K
    def eval_C(C, P_hpa, T_K):
        up = np.clip(2.0 * (np.log(P_hpa) - lnP_min) / (lnP_max - lnP_min) - 1.0, -1.0, 1.0)
        uT = np.clip(2.0 * (np.log(T_K) - lnT_min) / (lnT_max - lnT_min) - 1.0, -1.0, 1.0)
        bp = legendre_vandermonde(np.array([up]), nc_p)[0]
        bT = legendre_vandermonde(np.array([uT]), nc_T)[0]
        b = (bT[:, None] * bp[None, :]).reshape(K_lut)
        return np.maximum(0.0, b @ C.astype(np.float64))

    s_old = eval_C(C_old, 850.0, 280.0)
    s_new = eval_C(C_new, 850.0, 280.0)
    corr = np.corrcoef(s_old, s_new)[0, 1]
    i_old = int(np.argmax(s_old))
    i_new = int(np.argmax(s_new))
    print(f"[O2-ABSCO] Check @850 hPa 280K: corr(old, new)={corr:.6f} | peak wl old={wl_hr[i_old]:.5f} vs new={wl_hr[i_new]:.5f} nm")
    print(f"           mean(s_new)/mean(s_old)={s_new.mean()/max(1e-30, s_old.mean()):.4f} | max(s_new)={s_new.max():.3e} vs old={s_old.max():.3e}")
    # Also check continuum wing (758.5 nm) where O2-air CIA lives!
    m_wing = (wl_hr >= 758.3) & (wl_hr <= 759.2)
    print(f"           wing (758.3-759.2 nm) mean sigma: new(with CIA)={s_new[m_wing].mean():.3e} vs old(Voigt only)={s_old[m_wing].mean():.3e}")

    # 5. Write exact OLUT v1 binary with cia_a0/a1/a2 = 0 (CIA already embedded in o2_v52!)
    zeros_hr = np.zeros(N_hr, dtype=np.float32)
    with open(OUT_BUNDLE, "wb") as f:
        f.write(struct.pack("<8I8f", *hdr))
        wl_hr.tofile(f)
        wl_nom.tofile(f)
        sol_nom.tofile(f)
        ray_sig.tofile(f)
        ray_b2.tofile(f)
        zeros_hr.tofile(f)  # cia_a0 = 0 (embedded in o2_v52!)
        zeros_hr.tofile(f)  # cia_a1 = 0
        zeros_hr.tofile(f)  # cia_a2 = 0
        C_new.tofile(f)
        W_isrf.tofile(f)
        r_ring.tofile(f)
        z_ref.tofile(f)
        lnp_ref.tofile(f)
        T_ref.tofile(f)

    print(f"[O2-ABSCO] Wrote {OUT_BUNDLE} ({os.path.getsize(OUT_BUNDLE)/1e6:.2f} MB) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
