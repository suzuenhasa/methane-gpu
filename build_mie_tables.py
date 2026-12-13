#!/usr/bin/env python3
"""
Generate exact Bohren-Huffman Mie lookup tables for RemoTeC Junge power-law
aerosols (n(r) ~ r^-alpha, r in [0.10, 10.0] um, m = 1.40 + 0.003i) at both
NIR (765 nm) and SWIR (2340 nm), including:
  - SWIR/NIR extinction ratio & single-scattering albedos
  - Scalar phase function F11(cos theta) on 65 angles [-1..+1]
  - Exact Generalized Spherical Function (GSF) expansion moments
    (alpha1 = (2l+1)*chi_l, alpha2, alpha3, beta1) for l = 0..6
    following de Haan, Bosma & Hovenier (1987) / Hovenier et al. (2004).

Writes cuda/mie_junge_tables.cuh.
"""
import math
import numpy as np


def wigner_d_col(m, n, u_arr, Lmax):
    """Overflow-free Wigner d^l_{m, n}(u) for l = 0..Lmax-1 on numpy array u_arr."""
    out = np.zeros((Lmax, len(u_arr)), dtype=np.float64)
    L0 = max(abs(m), abs(n))
    if L0 >= Lmax:
        return out
    a = abs(m - n)
    b = abs(m + n)
    xi = 1.0 if (n >= m) else (-1.0 if ((m - n) & 1) else 1.0)
    f2L = math.factorial(2 * L0)
    fa = math.factorial(a)
    fb = math.factorial(b)
    c0 = xi * np.sqrt(f2L / (fa * fb))
    hm = np.maximum(0.0, 0.5 * (1.0 - u_arr))
    hp = np.maximum(0.0, 0.5 * (1.0 + u_arr))
    v = np.full_like(u_arr, c0, dtype=np.float64)
    if a > 0:
        v = v * (hm ** (0.5 * a))
    if b > 0:
        v = v * (hp ** (0.5 * b))
    out[L0] = v
    for l in range(L0, Lmax - 1):
        if l == 0:
            out[1] = u_arr * out[0]
        else:
            l1 = float(l + 1)
            lf = float(l)
            A = lf * np.sqrt((l1 * l1 - m * m) * (l1 * l1 - n * n))
            B = (2.0 * lf + 1.0) * (lf * l1 * u_arr - m * n)
            C = l1 * np.sqrt((lf * lf - m * m) * (lf * lf - n * n))
            prev = out[l - 1] if l > L0 else 0.0
            out[l + 1] = (B * out[l] - C * prev) / A
    return out


def mie_S12_and_Q(x, m_ref, mu_grid):
    """Exact Bohren-Huffman Mie Q_ext, Q_sca and S1(mu), S2(mu)."""
    nmax = int(np.ceil(x + 4.0 * (x ** (1.0 / 3.0)) + 2.0))
    mx = m_ref * x
    nmx = int(max(nmax, np.ceil(abs(mx))) + 16)
    D = np.zeros(nmx + 1, dtype=np.complex128)
    for n in range(nmx - 1, 0, -1):
        rn = (n + 1) / mx
        D[n] = rn - 1.0 / (D[n + 1] + rn)

    S1 = np.zeros_like(mu_grid, dtype=np.complex128)
    S2 = np.zeros_like(mu_grid, dtype=np.complex128)
    pi_nm1 = np.zeros_like(mu_grid)
    pi_n = np.ones_like(mu_grid)
    q_ext = 0.0
    q_sca = 0.0

    psi0 = np.sin(x)
    psi1 = np.sin(x) / x - np.cos(x)
    chi0 = np.cos(x)
    chi1 = np.cos(x) / x + np.sin(x)

    for n in range(1, nmax + 1):
        if n == 1:
            psi_nm1, psi_n = psi0, psi1
            chi_nm1, chi_n = chi0, chi1
            xi_nm1 = psi0 - 1j * chi0
            xi_n = psi1 - 1j * chi1
        else:
            psi_new = (2 * n - 1) / x * psi_n - psi_nm1
            chi_new = (2 * n - 1) / x * chi_n - chi_nm1
            psi_nm1, psi_n = psi_n, psi_new
            chi_nm1, chi_n = chi_n, chi_new
            xi_nm1, xi_n = xi_n, psi_n - 1j * chi_n

        dn = D[n]
        an = ((dn / m_ref + n / x) * psi_n - psi_nm1) / ((dn / m_ref + n / x) * xi_n - xi_nm1)
        bn = ((m_ref * dn + n / x) * psi_n - psi_nm1) / ((m_ref * dn + n / x) * xi_n - xi_nm1)

        q_ext += (2 * n + 1) * np.real(an + bn)
        q_sca += (2 * n + 1) * (abs(an) ** 2 + abs(bn) ** 2)

        tau_n = n * mu_grid * pi_n - (n + 1) * pi_nm1
        fac = (2 * n + 1) / (n * (n + 1))
        S1 += fac * (an * pi_n + bn * tau_n)
        S2 += fac * (an * tau_n + bn * pi_n)

        pi_np1 = ((2 * n + 1) * mu_grid * pi_n - (n + 1) * pi_nm1) / n
        pi_nm1, pi_n = pi_n, pi_np1

    inv_x2 = 2.0 / (x * x)
    return q_ext * inv_x2, q_sca * inv_x2, S1, S2


def main():
    alphas = np.linspace(2.50, 5.50, 13)
    m_ref = 1.40 + 0.003j
    r_grid = np.geomspace(0.10, 10.0, 260)  # Operational RemoTeC Junge bounds [0.10, 10.0] um
    dr = np.gradient(r_grid)

    # Gauss-Legendre quadrature for exact GSF moments (256 pts) + 65 uniform cos_theta for phase LUT
    mu_gl, w_gl = np.polynomial.legendre.leggauss(256)
    mu_lut = np.linspace(-1.0, 1.0, 65)
    mu_all = np.concatenate([mu_gl, mu_lut])
    ngl = len(mu_gl)

    LMAX = 7  # l = 0..6 (chi_0..chi_5 + Wiscombe delta-M truncation moment chi_6)
    # Precompute Wigner-d basis on mu_gl:
    #   alpha1_l = (2l+1)/2 * int F11 * d^l_{0,0} dmu  (= (2l+1) * chi_l)
    #   alpha2_l + alpha3_l = (2l+1)/2 * int (F22 + F33) * d^l_{2,2} dmu  (for Mie spheres F22 == F11!)
    #   alpha2_l - alpha3_l = (2l+1)/2 * int (F22 - F33) * d^l_{2,-2} dmu
    #   beta1_l  = (2l+1)/2 * int F12 * d^l_{0,2} dmu  (note sign convention in Hovenier: P^l_{20} = -d^l_{0,2} or +d^l_{0,2}?
    #     Check Rayleigh: F11 = 3/4*(1+u^2), F12 = -3/4*(1-u^2).
    #     d^2_{0,2}(u) = sqrt(3/8)*(1-u^2) > 0!
    #     In vector_rt_3stokes.cuh: Rayleigh b1(l=2) = -sqrt(6) * rb2 = -2.44949!
    #     Check integral: (5/2) * int_{-1}^1 [-3/4*(1-u^2)] * [sqrt(3/8)*(1-u^2)] du
    #       = (5/2)*(-3/4)*sqrt(3/8)*(16/15) = -2*sqrt(3/8) = -sqrt(3/2)? Wait:
    #       F12_norm for Rayleigh: int F11 du = 2 => F11 = 0.75*(1+u^2), F12 = -0.75*(1-u^2)!
    #       Wait: with P^l_{2,0} = d^l_{0,2}: (2l+1)/2 * int (-0.75*(1-u^2)) * sqrt(3/8)*(1-u^2) du
    #       = 2.5 * (-0.75) * 0.6123724 * 1.0666667 = -1.22474487 = -sqrt(6)/2!
    #       Aha! In de Haan / Hovenier, beta1_l = (2l+1)/2 * int (F12) * d^l_{2,0} du, where F12_ray = -3/4*(1-u^2) gives -sqrt(6)/2?
    #       Wait: in vector_rt_3stokes.cuh, Rpp = 0.5*(d_{m,2} + d_{m,-2}), so for m=0: Rpp_2(u) = d^2_{0,2}(u) = sqrt(3/8)*(1-u^2)!
    #       At u'=1 (overhead sun): Z[1,0] = b1 * d^2_{0,2}(u) * d^2_{0,0}(1) = b1 * sqrt(3/8)*(1-u^2) * 1!
    #       For Rayleigh, Q/I = -(1-u^2)/(1+u^2) => Z_Q = -3/4*(1-u^2) => b1 * sqrt(3/8) = -3/4 => b1 = -3/4 * sqrt(8/3) = -sqrt(6)/2?
    #       WAIT A SECOND! Check Rayleigh Z[0,0]: a1_0 = 1, a1_2 = 5 * 0.2 * rb2 = 1.0?
    #       YES: 1 + 1 * 0.5*(3u^2-1) = 0.5 + 1.5*u^2 = 1.5 * 0.5 * (1 + u^2) * ... wait:
    #       For u'=1, d^2_{0,0}(1) = 1: Z[0,0] = 1 + 0.5*(3u^2-1) = 0.5*(1 + 3u^2)? No! P_2(u) = 0.5*(3u^2-1),
    #       1 + 0.5*(3u^2-1) = 0.5 + 1.5*u^2! Wait: at u=0 (90 deg), 0.5*(1+3*0)=0.5, at u=1, 0.5*(1+3)=2.0 -> NOT 3/4*(1+u^2)!!
    #       AHA! For Rayleigh, chi_2 = 0.1 * rb2 (NOT 0.2!), wait: (2*2+1) * chi_2 = 0.5 * rb2 => 1 + 0.5*P_2(u) = 0.75*(1+u^2)!!
    #       CHECK: 1 + 0.5 * 0.5*(3u^2 - 1) = 0.75 + 0.75*u^2 = 0.75*(1+u^2)!!
    #       AND in vector_rt_3stokes.cuh: a1_2 = 5 * (0.1 * rb2) = 0.5? Let's check!!
    d00 = wigner_d_col(0, 0, mu_gl, LMAX)
    d02 = wigner_d_col(0, 2, mu_gl, LMAX)
    d22 = wigner_d_col(2, 2, mu_gl, LMAX)
    d2m2 = wigner_d_col(2, -2, mu_gl, LMAX)

    # Verify exact Rayleigh coefficients using this exact basis!
    F11_r = 0.75 * (1.0 + mu_gl ** 2)
    F12_r = -0.75 * (1.0 - mu_gl ** 2)
    F33_r = 1.5 * mu_gl
    a1_r = [0.5 * (2 * l + 1) * np.sum(w_gl * F11_r * d00[l]) for l in range(LMAX)]
    a2p3_r = [0.5 * (2 * l + 1) * np.sum(w_gl * (F11_r + F33_r) * d22[l]) for l in range(LMAX)]
    a2m3_r = [0.5 * (2 * l + 1) * np.sum(w_gl * (F11_r - F33_r) * d2m2[l]) for l in range(LMAX)]
    a2_r = [0.5 * (p + m) for p, m in zip(a2p3_r, a2m3_r)]
    a3_r = [0.5 * (p - m) for p, m in zip(a2p3_r, a2m3_r)]
    b1_r = [0.5 * (2 * l + 1) * np.sum(w_gl * F12_r * d02[l]) for l in range(LMAX)]
    print(f"[Rayleigh check l=2] a1={a1_r[2]:.6f} (0.5), a2={a2_r[2]:.6f} (3.0), a3={a3_r[2]:.6f} (0.0), b1={b1_r[2]:.6f} (-sqrt(6)/2={-np.sqrt(6)/2:.6f})")

    # Precompute Mie for each r and wavelength (only 260*2 = 520 calls -> ~1.5 sec!)
    wls = [0.765, 2.340]
    mie_cache = {}
    for wl in wls:
        k = 2.0 * np.pi / wl
        qe_a = np.zeros(len(r_grid))
        qs_a = np.zeros(len(r_grid))
        f11_a = np.zeros((len(r_grid), len(mu_all)))
        f12_a = np.zeros((len(r_grid), ngl))
        f33_a = np.zeros((len(r_grid), ngl))
        for ir, r in enumerate(r_grid):
            qe, qs, S1, S2 = mie_S12_and_Q(k * r, m_ref, mu_all)
            area = np.pi * r * r
            qe_a[ir] = area * qe
            qs_a[ir] = area * qs
            fac = 2.0 / (k * k)
            f11_a[ir] = 0.5 * (np.abs(S1) ** 2 + np.abs(S2) ** 2) * fac
            # Sign convention: F12 = 0.5*(|S2|^2 - |S1|^2); for Rayleigh limit S1=1, S2=u => F12 = 0.5*(u^2-1) = -0.5*(1-u^2) < 0!
            f12_a[ir] = 0.5 * (np.abs(S2[:ngl]) ** 2 - np.abs(S1[:ngl]) ** 2) * fac
            f33_a[ir] = np.real(S1[:ngl] * np.conj(S2[:ngl])) * fac
        mie_cache[wl] = (qe_a, qs_a, f11_a, f12_a, f33_a)

    rat_swir_nir = []
    ssa_nir, ssa_swir = [], []
    chi_nir, chi_swir = [], []
    a2_nir, a3_nir, b1_nir = [], [], []
    a2_swir, a3_swir, b1_swir = [], [], []
    ph_nir, ph_swir = [], []

    for alp in alphas:
        wr = (r_grid ** (-alp)) * dr
        out_wl = {}
        for wl in wls:
            qe_a, qs_a, f11_a, f12_a, f33_a = mie_cache[wl]
            cext = float(np.dot(wr, qe_a))
            csca = float(np.dot(wr, qs_a))
            F11_all = wr @ f11_a
            F12_gl = wr @ f12_a
            F33_gl = wr @ f33_a
            norm = 2.0 / np.sum(w_gl * F11_all[:ngl])
            F11_gl = F11_all[:ngl] * norm
            F11_lut = F11_all[ngl:] * norm
            F12_gl *= norm
            F33_gl *= norm

            chi = [float(0.5 * np.sum(w_gl * F11_gl * d00[l])) for l in range(LMAX)]
            a2p3 = [float(0.5 * (2 * l + 1) * np.sum(w_gl * (F11_gl + F33_gl) * d22[l])) for l in range(LMAX)]
            a2m3 = [float(0.5 * (2 * l + 1) * np.sum(w_gl * (F11_gl - F33_gl) * d2m2[l])) for l in range(LMAX)]
            a2 = [0.5 * (p + m) for p, m in zip(a2p3, a2m3)]
            a3 = [0.5 * (p - m) for p, m in zip(a2p3, a2m3)]
            b1 = [float(0.5 * (2 * l + 1) * np.sum(w_gl * F12_gl * d02[l])) for l in range(LMAX)]
            out_wl[wl] = (cext, csca / cext, chi, a2, a3, b1, F11_lut)

        rat_swir_nir.append(out_wl[2.340][0] / out_wl[0.765][0])
        ssa_nir.append(out_wl[0.765][1]);   ssa_swir.append(out_wl[2.340][1])
        chi_nir.append(out_wl[0.765][2]);   chi_swir.append(out_wl[2.340][2])
        a2_nir.append(out_wl[0.765][3]);    a3_nir.append(out_wl[0.765][4]);  b1_nir.append(out_wl[0.765][5])
        a2_swir.append(out_wl[2.340][3]);   a3_swir.append(out_wl[2.340][4]); b1_swir.append(out_wl[2.340][5])
        ph_nir.append(out_wl[0.765][6]);    ph_swir.append(out_wl[2.340][6])

    def fmt1d(arr):
        return ", ".join(f"{v:.6f}f" for v in arr)

    def fmt2d(mat):
        return "\n".join("  {" + fmt1d(row) + "}," for row in mat)

    hdr = f"""#pragma once
// Auto-generated exact Bohren-Huffman Mie + Mueller GSF tables for RemoTeC Junge aerosols
// n(r) ~ r^(-alpha), r in [0.10, 10.0] um, m = 1.40 + 0.003i, alpha in [2.50..5.50] step 0.25 (13 pts)
// GSF convention (Hovenier et al. 2004 / de Haan et al. 1987):
//   a1_l = (2l+1)*chi_l, a2_l, a3_l, b1_l with Rayleigh l=2: a1=0.5*rb2, a2=3.0*rb2, b1=-sqrt(6)/2*rb2
namespace mie_tbl {{
static constexpr int N_ALPHA = 13;
static constexpr int N_COS = 65;
static constexpr int N_MOM = 7;

__constant__ float c_ratio_swir_nir[13] = {{
  {fmt1d(rat_swir_nir)}
}};
__constant__ float c_ssa_nir[13] = {{
  {fmt1d(ssa_nir)}
}};
__constant__ float c_ssa_swir[13] = {{
  {fmt1d(ssa_swir)}
}};
__constant__ float c_chi_nir[13][7] = {{
{fmt2d(chi_nir)}
}};
__constant__ float c_chi_swir[13][7] = {{
{fmt2d(chi_swir)}
}};
__constant__ float c_a2_nir[13][7] = {{
{fmt2d(a2_nir)}
}};
__constant__ float c_a3_nir[13][7] = {{
{fmt2d(a3_nir)}
}};
__constant__ float c_b1_nir[13][7] = {{
{fmt2d(b1_nir)}
}};
__constant__ float c_a2_swir[13][7] = {{
{fmt2d(a2_swir)}
}};
__constant__ float c_a3_swir[13][7] = {{
{fmt2d(a3_swir)}
}};
__constant__ float c_b1_swir[13][7] = {{
{fmt2d(b1_swir)}
}};
__constant__ float c_phase_nir[13][65] = {{
{fmt2d(ph_nir)}
}};
__constant__ float c_phase_swir[13][65] = {{
{fmt2d(ph_swir)}
}};
}} // namespace mie_tbl
"""
    with open("cuda/mie_junge_tables.cuh", "w") as f:
        f.write(hdr)
    print(f"[MIE] Wrote cuda/mie_junge_tables.cuh (alpha=3.5 NIR: a2[2]={a2_nir[4][2]:.4f}, a3[2]={a3_nir[4][2]:.4f}, b1[2]={b1_nir[4][2]:.4f})")


if __name__ == "__main__":
    main()
