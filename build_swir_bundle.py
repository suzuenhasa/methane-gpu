#!/usr/bin/env python3
"""
Build SWIR (2304-2386 nm) Static Physics Bundle (cache/swir_static_bundle.bin, MSWR v1)
and 215-row ESA CKD Band-7 + Band-8 ISRF Bundle (cache/swir_isrf_215.bin, SISF v1).

Uses GPU FP64 Weideman (N=32) Voigt evaluation across ALL HITRAN2020 lines:
  - CH4: 18,413 lines (isotopologues 1-4, TIPS q32..q35)
  - H2O:  3,176 lines (isotopologues 1-4, TIPS q1..q4)
  - CO :    271 lines (isotopologues 1-3, TIPS q26..q28)
Cross-verified against scipy.special.wofz and high-res grid convergence check.
"""
import ctypes
import os
import struct
import subprocess
import time
import numpy as np
from numpy.polynomial.legendre import legval
from scipy.special import wofz

MSWR_MAGIC = 0x5257534D  # "MSWR"
SISF_MAGIC = 0x46534953  # "SISF"

ROOT = "/home/suzunik/methane-gpu"
HITRAN_DIR = os.path.join(ROOT, "data/hitran")
O2A_BUNDLE = os.path.join(ROOT, "cache/o2a_static_bundle.bin")
ESA_ISRF_NC = "/tmp/S5P_OPER_AUX_ISRF.nc"
IR_SIR_NC = os.path.join(ROOT, "data/orbits/S5P_OFFL_L1B_IR_SIR_20250531T050239_20250531T064409_39538_03_020101_20250531T082923.nc")
OUT_BUNDLE = os.path.join(ROOT, "cache/swir_static_bundle.bin")
OUT_ISRF = os.path.join(ROOT, "cache/swir_isrf_215.bin")
VOIGT_SO = os.path.join(ROOT, "bin/libvoigt_lut.so")

# Exact isotopologue molecular masses [amu] & TIPS q-file IDs
GAS_SPEC = {
    "ch4": {
        "mol_id": 6,
        "par": os.path.join(HITRAN_DIR, "ch4_swir.par"),
        "iso_mass": {1: 16.031300, 2: 17.034655, 3: 17.037475, 4: 18.040830},
        "iso_qfile": {1: "q32.txt", 2: "q33.txt", 3: "q34.txt", 4: "q35.txt"},
        "vmr_self": 1.9e-6,
    },
    "h2o": {
        "mol_id": 1,
        "par": os.path.join(HITRAN_DIR, "h2o_swir.par"),
        "iso_mass": {1: 18.010565, 2: 20.014811, 3: 19.014780, 4: 19.016740},
        "iso_qfile": {1: "q1.txt", 2: "q2.txt", 3: "q3.txt", 4: "q4.txt"},
        "vmr_self": 0.01,
    },
    "co": {
        "mol_id": 5,
        "par": os.path.join(HITRAN_DIR, "co_swir.par"),
        "iso_mass": {1: 27.994915, 2: 28.998270, 3: 29.999161},
        "iso_qfile": {1: "q26.txt", 2: "q27.txt", 3: "q28.txt"},
        "vmr_self": 1.0e-7,
    },
}


class HitranLineC(ctypes.Structure):
    _fields_ = [
        ("nu0", ctypes.c_double),
        ("S0", ctypes.c_double),
        ("g_air", ctypes.c_double),
        ("g_self", ctypes.c_double),
        ("E_low", ctypes.c_double),
        ("n_air", ctypes.c_double),
        ("delta", ctypes.c_double),
        ("inv_sqrt_M", ctypes.c_double),
        ("iso_idx", ctypes.c_int),
        ("pad", ctypes.c_int),
    ]


def weideman_coeffs(N=32):
    """Exact Weideman (1994) rational Faddeeva coefficients (eq. 38)."""
    M = 2 * N
    M2 = 2 * M
    k = np.arange(-M + 1, M)
    L = np.sqrt(N / np.sqrt(2.0))
    theta = k * np.pi / M
    t = L * np.tan(theta / 2.0)
    f = np.exp(-t * t) * (L * L + t * t)
    f = np.concatenate(([0.0], f))
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / M2
    # a_1..a_N in descending order (for Horner matching Weideman MATLAB cef.m: flipud(a(2:N+1)))
    a_poly = np.flip(a[1:N + 1]).astype(np.float64).copy()
    # Self-test against scipy.special.wofz!
    xs = np.array([0.0, 0.01, 0.5, 2.0, 10.0, 50.0, -3.7])
    ys = np.array([1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0])
    max_err = 0.0
    for y in ys:
        z = xs + 1j * y
        Z = (L + 1j * z) / (L - 1j * z)
        p = np.polyval(a_poly, Z)
        w_weid = 2.0 * p / ((L - 1j * z) ** 2) + 1.0 / (np.sqrt(np.pi) * (L - 1j * z))
        w_ref = wofz(z)
        err = np.max(np.abs(np.real(w_weid) - np.real(w_ref)))
        max_err = max(max_err, err)
    assert max_err < 1e-11, f"Weideman self-test failed: max_err={max_err}"
    print(f"[Weideman N={N}] Self-test vs scipy.special.wofz: max |err| = {max_err:.3e}")
    return a_poly, float(L)


def load_tips_q(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def parse_hitran(gas_name, nu_min=4160.0, nu_max=4370.0):
    spec = GAS_SPEC[gas_name]
    iso_keys = sorted(spec["iso_mass"].keys())
    iso_to_idx = {k: i for i, k in enumerate(iso_keys)}
    q_tables = [load_tips_q(os.path.join(HITRAN_DIR, spec["iso_qfile"][k])) for k in iso_keys]

    rows = []
    with open(spec["par"], "r") as f:
        for raw in f:
            if len(raw) < 67:
                continue
            mol = int(raw[0:2])
            if mol != spec["mol_id"]:
                continue
            iso_ch = raw[2]
            iso = int(iso_ch) if iso_ch.isdigit() else 10
            if iso not in iso_to_idx:
                continue
            nu0 = float(raw[3:15])
            if nu0 < nu_min or nu0 > nu_max:
                continue
            S0 = float(raw[15:25])
            g_air = float(raw[35:40])
            g_self = float(raw[40:45])
            E_low = float(raw[45:55])
            n_air = float(raw[55:59])
            delta = float(raw[59:67])
            if g_air <= 0.0:
                g_air = 0.05
            if g_self <= 0.0:
                g_self = g_air
            M = spec["iso_mass"][iso]
            rows.append((nu0, S0, g_air, g_self, E_low, n_air, delta, 1.0 / np.sqrt(M), iso_to_idx[iso]))

    rows.sort(key=lambda r: r[0])
    arr = (HitranLineC * len(rows))()
    for i, r in enumerate(rows):
        arr[i] = HitranLineC(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], 0)
    print(f"[HITRAN {gas_name.upper():3s}] Parsed {len(rows):6d} lines across {len(iso_keys)} isotopologues")
    return arr, len(rows), q_tables, spec["vmr_self"], rows


def eval_cpu_wofz_ref(nu_grid, rows, q_tables, vmr_self, P_hpa, T_k, wing_cm1=25.0):
    """Exact CPU scipy.special.wofz reference for cross-checking GPU kernel."""
    T_ref, c2 = 296.0, 1.4387769
    P_atm = P_hpa / 1013.25
    qr = np.array([np.interp(T_ref, qt[0], qt[1]) / np.interp(T_k, qt[0], qt[1]) for qt in q_tables])
    nu0 = np.array([r[0] for r in rows])
    S0 = np.array([r[1] for r in rows])
    ga = np.array([r[2] for r in rows])
    gs = np.array([r[3] for r in rows])
    El = np.array([r[4] for r in rows])
    na = np.array([r[5] for r in rows])
    dl = np.array([r[6] for r in rows])
    ism = np.array([r[7] for r in rows])
    iso = np.array([r[8] for r in rows], dtype=np.int32)

    S_T = S0 * qr[iso] * np.exp(-c2 * El * (1.0 / T_k - 1.0 / T_ref)) * (
        (1.0 - np.exp(-c2 * nu0 / T_k)) / (1.0 - np.exp(-c2 * nu0 / T_ref))
    )
    nu_s = nu0 + dl * P_atm
    gamma_L = ((T_ref / T_k) ** na) * (ga * (1.0 - vmr_self) + gs * vmr_self) * P_atm
    alpha_D = 3.581163e-7 * nu_s * np.sqrt(T_k) * ism
    inv_aD = np.sqrt(np.log(2.0)) / alpha_D
    y = gamma_L * inv_aD
    pref = S_T * inv_aD / np.sqrt(np.pi)

    sig = np.zeros_like(nu_grid)
    for i, nu in enumerate(nu_grid):
        m = np.abs(nu - nu_s) <= wing_cm1
        if np.any(m):
            z = (nu - nu_s[m]) * inv_aD[m] + 1j * y[m]
            sig[i] = np.sum(pref[m] * np.real(wofz(z)))
    return np.maximum(0.0, sig)


def bodhaine_rayleigh(wl_nm):
    wl_um = wl_nm * 1e-3
    inv_l2 = 1.0 / (wl_um ** 2)
    n_minus_1 = 1e-8 * (8060.51 + 2480990.0 / (132.274 - inv_l2) + 17455.7 / (39.32957 - inv_l2))
    n = 1.0 + n_minus_1
    F_N2 = 1.034 + 3.17e-4 * inv_l2
    F_O2 = 1.096 + 1.385e-3 * inv_l2 + 1.448e-4 * (inv_l2 ** 2)
    F_air = (78.084 * F_N2 + 20.946 * F_O2 + 0.934 * 1.0 + 0.036 * 1.15) / (78.084 + 20.946 + 0.934 + 0.036)
    Ns = 2.546899e19
    wl_cm = wl_nm * 1e-7
    sigma = (24.0 * (np.pi ** 3) / ((wl_cm ** 4) * (Ns ** 2))) * (((n ** 2 - 1.0) / (n ** 2 + 2.0)) ** 2) * F_air
    rho = 6.0 * (F_air - 1.0) / (3.0 + 7.0 * F_air)
    beta2 = 0.5 * (1.0 - rho) / (1.0 + 0.5 * rho)
    return sigma.astype(np.float32), beta2.astype(np.float32)


def read_us76_from_o2a(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I8f", f.read(64))
        N_hr, N_nom, K_lut, n_ref = hdr[2], hdr[3], hdr[6], hdr[7]
        skip = (N_hr + N_nom + N_nom + N_hr + N_hr + 3 * N_hr + K_lut * N_hr + N_hr * N_nom + N_nom) * 4
        f.seek(64 + skip)
        z_ref = np.frombuffer(f.read(n_ref * 4), dtype=np.float32).copy()
        lnp_ref = np.frombuffer(f.read(n_ref * 4), dtype=np.float32).copy()
        T_ref = np.frombuffer(f.read(n_ref * 4), dtype=np.float32).copy()
    return z_ref, lnp_ref, T_ref


def compile_voigt_lib():
    os.makedirs(os.path.dirname(VOIGT_SO), exist_ok=True)
    src = os.path.join(ROOT, "cuda/build_voigt_lut.cu")
    cmd = ["/usr/local/cuda-11.8/bin/nvcc", "-O3", "-arch=sm_75", "--shared", "-Xcompiler", "-fPIC", src, "-o", VOIGT_SO]
    print("[nvcc]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(VOIGT_SO)
    lib.gpu_eval_voigt_grid.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def build_swir_bundle_and_isrf():
    t_all = time.time()
    lib = compile_voigt_lib()
    a_weid, L_weid = weideman_coeffs(32)
    z_ref, lnp_ref, T_ref = read_us76_from_o2a(O2A_BUNDLE)

    # Uniform high-res wavelength grid: 2304.0 .. 2386.0 nm, N_hr = 18224 (dwl = 0.004500 nm, dnu ~ 0.0082 cm^-1)
    N_hr = 18224
    wl_min, wl_max = 2304.0, 2386.0
    wl_hr = np.linspace(wl_min, wl_max, N_hr, dtype=np.float64)
    nu_hr = 1.0e7 / wl_hr  # vacuum cm^-1

    # 2D Legendre domain & quadrature nodes
    P_min, P_max = 0.2, 1100.0
    T_min, T_max = 175.0, 325.0
    lnP_min, lnP_max = np.log(P_min), np.log(P_max)
    lnT_min, lnT_max = np.log(T_min), np.log(T_max)
    nc_p, nc_T = 16, 8
    K_lut = nc_p * nc_T  # 128

    Np_q, NT_q = 28, 14
    xp, wp = np.polynomial.legendre.leggauss(Np_q)
    xT, wT = np.polynomial.legendre.leggauss(NT_q)
    P_nodes = np.exp(0.5 * (xp + 1.0) * (lnP_max - lnP_min) + lnP_min)
    T_nodes = np.exp(0.5 * (xT + 1.0) * (lnT_max - lnT_min) + lnT_min)
    P_grid, T_grid = np.meshgrid(P_nodes, T_nodes, indexing="ij")
    P_flat = np.ascontiguousarray(P_grid.ravel(), dtype=np.float64)
    T_flat = np.ascontiguousarray(T_grid.ravel(), dtype=np.float64)
    N_pt = len(P_flat)

    Pp = np.array([legval(xp, [0] * k + [1]) for k in range(nc_p)])  # [nc_p, Np_q]
    PT = np.array([legval(xT, [0] * k + [1]) for k in range(nc_T)])  # [nc_T, NT_q]
    # Precompute projection matrix M_proj[K_lut, Np_q * NT_q]
    M_proj = np.zeros((K_lut, N_pt), dtype=np.float64)
    for kT in range(nc_T):
        cT = (2 * kT + 1) * 0.5 * (wT * PT[kT])
        for kp in range(nc_p):
            cp = (2 * kp + 1) * 0.5 * (wp * Pp[kp])
            M_proj[kT * nc_p + kp] = np.outer(cp, cT).ravel()

    C_luts = {}
    for gas in ("ch4", "h2o", "co"):
        t0 = time.time()
        c_lines, n_lines, q_tables, vmr_self, rows = parse_hitran(gas)
        n_iso = len(q_tables)
        q_ratio = np.zeros((N_pt, n_iso), dtype=np.float64)
        for j, (Tq, Qq) in enumerate(q_tables):
            q296 = np.interp(296.0, Tq, Qq)
            q_ratio[:, j] = q296 / np.interp(T_flat, Tq, Qq)
        q_ratio = np.ascontiguousarray(q_ratio)

        F_flat = np.empty((N_pt, N_hr), dtype=np.float64)
        lib.gpu_eval_voigt_grid(
            N_hr, nu_hr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_lines, ctypes.cast(c_lines, ctypes.c_void_p),
            N_pt, P_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iso, q_ratio.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vmr_self, 25.0,
            a_weid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), L_weid,
            F_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        # Project onto 128 2D Legendre modes: C_lut[K_lut, N_hr]
        C_lut = (M_proj @ F_flat).astype(np.float32)
        C_luts[gas] = C_lut
        dt = time.time() - t0

        # Cross-check GPU kernel vs CPU scipy.special.wofz on 64 wavelengths at (700 hPa, 265 K)
        nu_chk = np.ascontiguousarray(nu_hr[::285])
        P_chk = np.array([700.0, 200.0, 950.0], dtype=np.float64)
        T_chk = np.array([265.0, 215.0, 300.0], dtype=np.float64)
        qr_chk = np.ascontiguousarray(np.column_stack([
            np.interp(296.0, Tq, Qq) / np.interp(T_chk, Tq, Qq) for (Tq, Qq) in q_tables
        ]))
        sig_gpu = np.empty((3, len(nu_chk)), dtype=np.float64)
        lib.gpu_eval_voigt_grid(
            len(nu_chk), nu_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_lines, ctypes.cast(c_lines, ctypes.c_void_p),
            3, P_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iso, qr_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vmr_self, 25.0,
            a_weid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), L_weid,
            sig_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        sig_cpu0 = eval_cpu_wofz_ref(nu_chk, rows, q_tables, vmr_self, 700.0, 265.0)
        gpu_vs_cpu = np.max(np.abs(sig_gpu[0] - sig_cpu0)) / max(1e-30, np.max(sig_cpu0))

        # Check 2D Legendre LUT reconstruction error at all 3 test (P, T) points across ALL N_hr!
        sig_exact_full = np.empty((3, N_hr), dtype=np.float64)
        lib.gpu_eval_voigt_grid(
            N_hr, nu_hr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_lines, ctypes.cast(c_lines, ctypes.c_void_p),
            3, P_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_iso, qr_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vmr_self, 25.0,
            a_weid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), L_weid,
            sig_exact_full.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        errs = []
        for idx in range(3):
            up = 2.0 * (np.log(P_chk[idx]) - lnP_min) / (lnP_max - lnP_min) - 1.0
            uT = 2.0 * (np.log(T_chk[idx]) - lnT_min) / (lnT_max - lnT_min) - 1.0
            bp = np.array([legval(up, [0] * k + [1]) for k in range(nc_p)])
            bT = np.array([legval(uT, [0] * k + [1]) for k in range(nc_T)])
            rec = np.dot(np.outer(bT, bp).ravel(), C_lut.astype(np.float64))
            peak = np.max(sig_exact_full[idx])
            rel = np.max(np.abs(rec - sig_exact_full[idx])) / max(1e-30, peak)
            errs.append(rel * 100.0)
        print(f"  [{gas.upper():3s}] Built in {dt:.2f}s | GPU vs wofz={gpu_vs_cpu:.2e} | "
              f"LUT max rel err: 700hPa={errs[0]:.4f}%, 200hPa={errs[1]:.4f}%, 950hPa={errs[2]:.4f}%")

        # Grid resolution convergence check for CH4 (dwl=0.0045 nm vs 0.001 nm on 0.23 nm convolved transmission)
        if gas == "ch4":
            wl_fine = np.linspace(2315.0, 2325.0, 10001, dtype=np.float64)
            nu_fine = np.ascontiguousarray(1.0e7 / wl_fine)
            sig_fine = np.empty((1, len(nu_fine)), dtype=np.float64)
            P1, T1 = np.array([500.0]), np.array([250.0])
            qr1 = np.ascontiguousarray(np.column_stack([
                np.interp(296.0, Tq, Qq) / np.interp(T1, Tq, Qq) for (Tq, Qq) in q_tables
            ]))
            lib.gpu_eval_voigt_grid(
                len(nu_fine), nu_fine.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_lines, ctypes.cast(c_lines, ctypes.c_void_p),
                1, P1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                T1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_iso, qr1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vmr_self, 25.0,
                a_weid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), L_weid,
                sig_fine.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            # Total vertical CH4 column ~ 4e19 mol/cm^2 * AMF=2.5 = 1e20 mol/cm^2
            tr_fine = np.exp(-1.0e20 * sig_fine[0])
            m_sub = (wl_hr >= 2315.0) & (wl_hr <= 2325.0)
            up = 2.0 * (np.log(500.0) - lnP_min) / (lnP_max - lnP_min) - 1.0
            uT = 2.0 * (np.log(250.0) - lnT_min) / (lnT_max - lnT_min) - 1.0
            bp = np.array([legval(up, [0] * k + [1]) for k in range(nc_p)])
            bT = np.array([legval(uT, [0] * k + [1]) for k in range(nc_T)])
            sig_c = np.maximum(0.0, np.dot(np.outer(bT, bp).ravel(), C_lut[:, m_sub].astype(np.float64)))
            tr_c = np.exp(-1.0e20 * sig_c)
            # Convolve both with 0.23 nm Gaussian at 2317..2323 nm
            w_eval = np.linspace(2317.0, 2323.0, 65)
            sg = 0.23 / 2.35482
            c_f = np.array([np.sum(tr_fine * np.exp(-0.5 * ((wl_fine - w) / sg) ** 2)) / np.sum(np.exp(-0.5 * ((wl_fine - w) / sg) ** 2)) for w in w_eval])
            c_c = np.array([np.sum(tr_c * np.exp(-0.5 * ((wl_hr[m_sub] - w) / sg) ** 2)) / np.sum(np.exp(-0.5 * ((wl_hr[m_sub] - w) / sg) ** 2)) for w in w_eval])
            print(f"  [CH4 Grid Conv] dwl=0.0045 nm + LUT vs 0.001 nm exact Voigt (0.23nm ISRF): "
                  f"max |dT|={np.max(np.abs(c_c - c_f)):.5f}, RMS={np.sqrt(np.mean((c_c - c_f)**2)):.5f}")

    # Bodhaine Rayleigh & NASA TSIS-1 HSRS solar spectrum
    ray_sig, ray_b2 = bodhaine_rayleigh(wl_hr)
    tsis = np.loadtxt(os.path.join(HITRAN_DIR, "tsis1_hsrs_swir.csv"), delimiter=",", skiprows=1)
    wl_t = tsis[:, 0]
    irr_mol = tsis[:, 1] * (wl_t * 1e-9) / (6.62607015e-34 * 2.99792458e8 * 6.02214076e23)
    sol_hr = np.interp(wl_hr, wl_t, irr_mol).astype(np.float32)

    # Save MSWR v1 static bundle
    os.makedirs(os.path.dirname(OUT_BUNDLE), exist_ok=True)
    with open(OUT_BUNDLE, "wb") as f:
        # Header: 64 bytes (<8I8f)
        # magic, version, N_hr, n_gases(3), nc_p, nc_T, K_lut, n_ref
        # lnP_min, lnP_max, lnT_min, lnT_max, wl_min, wl_max, dwl_hr, reserved
        dwl_hr = (wl_max - wl_min) / (N_hr - 1)
        f.write(struct.pack(
            "<8I8f",
            MSWR_MAGIC, 1, N_hr, 3, nc_p, nc_T, K_lut, len(z_ref),
            lnP_min, lnP_max, lnT_min, lnT_max, wl_min, wl_max, dwl_hr, 0.0,
        ))
        wl_hr.astype(np.float32).tofile(f)
        sol_hr.tofile(f)
        ray_sig.tofile(f)
        ray_b2.tofile(f)
        C_luts["ch4"].tofile(f)
        C_luts["h2o"].tofile(f)
        C_luts["co"].tofile(f)
        z_ref.tofile(f)
        lnp_ref.tofile(f)
        T_ref.tofile(f)
    print(f"[MSWR v1] Wrote {OUT_BUNDLE} ({os.path.getsize(OUT_BUNDLE)/1e6:.2f} MB)")

    # Build 215-row Band-7 + Band-8 ESA CKD ISRF bundle (SISF v1)
    h5 = ctypes.CDLL("/home/suzunik/anaconda3/lib/libhdf5.so")
    h5.H5open()
    for fn in ["H5Fopen", "H5Dopen2", "H5Dget_space"]:
        getattr(h5, fn).restype = ctypes.c_int64
    h5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
    h5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
    h5.H5Dget_space.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
    h5.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    h5.H5Sclose.argtypes = [ctypes.c_int64]; h5.H5Dclose.argtypes = [ctypes.c_int64]; h5.H5Fclose.argtypes = [ctypes.c_int64]
    H5T_F32 = ctypes.c_int64.in_dll(h5, "H5T_NATIVE_FLOAT_g").value

    def rd_f32(fid, path):
        d = h5.H5Dopen2(fid, path.encode(), 0); s = h5.H5Dget_space(d)
        nd = h5.H5Sget_simple_extent_ndims(s); dims = (ctypes.c_uint64 * nd)()
        h5.H5Sget_simple_extent_dims(s, dims, None)
        a = np.empty(tuple(int(dims[i]) for i in range(nd)), dtype=np.float32)
        h5.H5Dread(d, H5T_F32, 0, 0, 0, a.ctypes.data)
        h5.H5Sclose(s); h5.H5Dclose(d); return a

    fid = h5.H5Fopen(ESA_ISRF_NC.encode(), 0, 0)
    b7_cwl = rd_f32(fid, "/band_7/central_wavelength")
    b7_dwl = rd_f32(fid, "/band_7/delta_wavelength")
    b7_isrf = np.maximum(0.0, rd_f32(fid, "/band_7/isrf")).astype(np.float64)  # (215, 24, 1025)
    b8_cwl = rd_f32(fid, "/band_8/central_wavelength")
    b8_dwl = rd_f32(fid, "/band_8/delta_wavelength")
    b8_isrf = np.maximum(0.0, rd_f32(fid, "/band_8/isrf")).astype(np.float64)  # (215, 26, 1025)
    h5.H5Fclose(fid)

    assert b7_isrf.shape[0] == 215 and b8_isrf.shape[0] == 215
    assert b7_isrf.shape[2] == b8_isrf.shape[2] == 1025
    assert np.allclose(b7_dwl, b8_dwl, atol=1e-6)
    n_gpx, n_cwl7, n_dwl = b7_isrf.shape
    n_cwl8 = b8_isrf.shape[1]
    dwl_min, dwl_max = float(b7_dwl[0]), float(b7_dwl[-1])
    dwl_step = (dwl_max - dwl_min) / (n_dwl - 1)

    # Verify exact ESA CKD ISRF convolution of TSIS-1 HSRS against real on-orbit L1B_IR_SIR!
    fs = h5.H5Fopen(IR_SIR_NC.encode(), 0, 0)
    for tag, grp, cwl_b, isrf_b in [
        ("Band 7", "BAND7_IRRADIANCE", b7_cwl, b7_isrf),
        ("Band 8", "BAND8_IRRADIANCE", b8_cwl, b8_isrf),
    ]:
        ir_row = rd_f32(fs, f"/{grp}/STANDARD_MODE/OBSERVATIONS/irradiance")[0, 0, 107]
        wl_row = rd_f32(fs, f"/{grp}/STANDARD_MODE/INSTRUMENT/calibrated_wavelength")[0, 107]
        sel = (wl_row >= 2305.0) & (wl_row <= 2385.0) & np.isfinite(ir_row) & (ir_row > 0) & (ir_row < 1e10)
        ws = wl_row[sel]; irs = ir_row[sel]
        conv = np.zeros_like(ws)
        for k, w0 in enumerate(ws):
            ic = max(0, min(len(cwl_b) - 2, int(np.searchsorted(cwl_b, w0)) - 1))
            tc = np.clip((w0 - cwl_b[ic]) / (cwl_b[ic + 1] - cwl_b[ic]), 0.0, 1.0)
            m = (wl_t >= w0 + dwl_min) & (wl_t <= w0 + dwl_max)
            u = (wl_t[m] - w0 - dwl_min) / dwl_step
            i0 = np.clip(np.floor(u).astype(np.int32), 0, n_dwl - 2)
            fu = u - i0
            k0 = (1.0 - fu) * isrf_b[107, ic, i0] + fu * isrf_b[107, ic, i0 + 1]
            k1 = (1.0 - fu) * isrf_b[107, ic + 1, i0] + fu * isrf_b[107, ic + 1, i0 + 1]
            ker = (1.0 - tc) * k0 + tc * k1
            conv[k] = np.dot(ker, irr_mol[m]) / max(1e-30, np.sum(ker))
        x = (ws - ws.mean()) / 20.0
        r = np.corrcoef(conv / np.polyval(np.polyfit(x, conv, 2), x),
                        irs / np.polyval(np.polyfit(x, irs, 2), x))[0, 1]
        print(f"[SISF Check {tag}] Exact CKD-convolved TSIS-1 vs on-orbit IR_SIR (row 107): "
              f"r = {r:.5f} | ratio = {np.median(irs / conv):.5f}")
    h5.H5Fclose(fs)

    # Quantize to uint16 (<1.5e-5 max rel error)
    b7_peak = np.maximum(1e-12, b7_isrf.max(axis=2)).astype(np.float32)
    b7_u16 = np.clip(np.rint((b7_isrf / b7_peak[:, :, None]) * 65535.0), 0, 65535).astype(np.uint16)
    b8_peak = np.maximum(1e-12, b8_isrf.max(axis=2)).astype(np.float32)
    b8_u16 = np.clip(np.rint((b8_isrf / b8_peak[:, :, None]) * 65535.0), 0, 65535).astype(np.uint16)

    # sol_hr_dw = sol_hr * dw_hr (trapezoidal weights on uniform wl_hr)
    dw_trap = np.full(N_hr, dwl_hr, dtype=np.float64)
    dw_trap[0] *= 0.5; dw_trap[-1] *= 0.5
    sol_hr_dw = (sol_hr.astype(np.float64) * dw_trap).astype(np.float32)

    with open(OUT_ISRF, "wb") as f:
        # Header: 64 bytes (<8I8f)
        # magic, version, n_gpx(215), n_cwl7(24), n_cwl8(26), n_dwl(1025), N_hr(18224), reserved
        # dwl_min, dwl_max, dwl_step, wl_min, wl_max, dwl_hr, 0, 0
        f.write(struct.pack(
            "<8I8f",
            SISF_MAGIC, 1, n_gpx, n_cwl7, n_cwl8, n_dwl, N_hr, 0,
            dwl_min, dwl_max, dwl_step, wl_min, wl_max, dwl_hr, 0.0, 0.0,
        ))
        b7_cwl.astype(np.float32).tofile(f)
        b8_cwl.astype(np.float32).tofile(f)
        sol_hr_dw.tofile(f)
        b7_peak.tofile(f)
        b7_u16.tofile(f)
        b8_peak.tofile(f)
        b8_u16.tofile(f)
    print(f"[SISF v1] Wrote {OUT_ISRF} ({os.path.getsize(OUT_ISRF)/1e6:.2f} MB) | total build {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    build_swir_bundle_and_isrf()
