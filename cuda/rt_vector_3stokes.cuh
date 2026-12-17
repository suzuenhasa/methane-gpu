#pragma once
// ============================================================================
// Exact 6-Stream 3-Stokes Vector ([I, Q, U]) Delta-M Adding-Doubling RT Core
// (methane-gpu/cuda/rt_vector_3stokes.cuh)
//
// Follows de Haan, Bosma & Hovenier (1987) / Hovenier, van der Mee & Domke (2004):
//   - Overflow-free Wigner d^l_{m,0}, d^l_{m,2}, d^l_{m,-2} Generalized Spherical Functions
//   - Pure-real 3x3 Fourier phase matrix Z^m_real(u, u') with exact Rayleigh
//     depolarization + exact Bohren-Huffman Mie Mueller GSF moments (a1, a2, a3, b1)
//   - Block-2x2 (m=0, U decouples -> 16x16) and Block-3x3 (m=1,2 -> 24x24) matrices
//   - Exact D3 = diag(1, 1, -1) bottom-illumination symmetry for m > 0
//   - Fast parallel Neumann-squaring (I - A)^{-1} B (zero serial barriers)
//   - Unpolarized solar incidence [1, 0, 0]^T and depolarizing Lambertian surface
//     A*diag(1, 0, 0) returning exact AnchorRT (R_ms, T_d_diff, T_u_diff, s_bar)
// ============================================================================
#include "rt_core_swir_nir.cuh"

namespace rt_vec3 {

using rt_core::NG;
using rt_core::N_STR;
using rt_core::N_LAY;
using rt_core::AnchorRT;

// Full Mueller Mie optics interpolated across Junge alpha in [2.50..5.50]
struct MieOpticsVec3 {
    float ratio_swir_nir;
    float ssa_nir, ssa_swir;
    float chi_nir[7], chi_swir[7];
    float a2_nir[7], a3_nir[7], b1_nir[7];
    float a2_swir[7], a3_swir[7], b1_swir[7];
};

__device__ __forceinline__ MieOpticsVec3 eval_junge_mie_vec3(float alpha) {
    float u = fminf(11.9999f, fmaxf(0.0f, (alpha - 2.50f) * 4.0f));
    int i0 = (int)floorf(u);
    float f = u - i0, omf = 1.0f - f;
    MieOpticsVec3 m;
    m.ratio_swir_nir = omf * mie_tbl::c_ratio_swir_nir[i0] + f * mie_tbl::c_ratio_swir_nir[i0 + 1];
    m.ssa_nir        = omf * mie_tbl::c_ssa_nir[i0]        + f * mie_tbl::c_ssa_nir[i0 + 1];
    m.ssa_swir       = omf * mie_tbl::c_ssa_swir[i0]       + f * mie_tbl::c_ssa_swir[i0 + 1];
    #pragma unroll
    for (int l = 0; l < 7; ++l) {
        m.chi_nir[l]  = omf * mie_tbl::c_chi_nir[i0][l]  + f * mie_tbl::c_chi_nir[i0 + 1][l];
        m.chi_swir[l] = omf * mie_tbl::c_chi_swir[i0][l] + f * mie_tbl::c_chi_swir[i0 + 1][l];
        m.a2_nir[l]   = omf * mie_tbl::c_a2_nir[i0][l]   + f * mie_tbl::c_a2_nir[i0 + 1][l];
        m.a3_nir[l]   = omf * mie_tbl::c_a3_nir[i0][l]   + f * mie_tbl::c_a3_nir[i0 + 1][l];
        m.b1_nir[l]   = omf * mie_tbl::c_b1_nir[i0][l]   + f * mie_tbl::c_b1_nir[i0 + 1][l];
        m.a2_swir[l]  = omf * mie_tbl::c_a2_swir[i0][l]  + f * mie_tbl::c_a2_swir[i0 + 1][l];
        m.a3_swir[l]  = omf * mie_tbl::c_a3_swir[i0][l]  + f * mie_tbl::c_a3_swir[i0 + 1][l];
        m.b1_swir[l]  = omf * mie_tbl::c_b1_swir[i0][l]  + f * mie_tbl::c_b1_swir[i0 + 1][l];
    }
    return m;
}

// Overflow-free Wigner d^l_{m, n}(u) recurrence for l = 0..NG-1
__device__ __forceinline__ void eval_wigner_d(int m, int n, float u, float* out) {
    #pragma unroll
    for (int l = 0; l < NG; ++l) out[l] = 0.0f;
    int an = (n >= 0) ? n : -n;
    int L0 = (m > an) ? m : an;
    if (L0 >= NG) return;
    int a = (m - n >= 0) ? (m - n) : (n - m);
    int b = (m + n >= 0) ? (m + n) : -(m + n);
    float xi = (n >= m) ? 1.0f : (((m - n) & 1) ? -1.0f : 1.0f);
    float f2L = 1.0f, fa = 1.0f, fb = 1.0f;
    for (int k = 2; k <= 2 * L0; ++k) f2L *= (float)k;
    for (int k = 2; k <= a; ++k) fa *= (float)k;
    for (int k = 2; k <= b; ++k) fb *= (float)k;
    float c0 = xi * sqrtf(f2L / (fa * fb));
    float hm = fmaxf(0.0f, 0.5f * (1.0f - u));
    float hp = fmaxf(0.0f, 0.5f * (1.0f + u));
    float v = c0;
    if (a > 0) v *= powf(hm, 0.5f * (float)a);
    if (b > 0) v *= powf(hp, 0.5f * (float)b);
    out[L0] = v;
    for (int l = L0; l + 1 < NG; ++l) {
        if (l == 0) {
            out[1] = u * out[0];
        } else {
            float l1 = (float)(l + 1), lf = (float)l;
            float A = lf * sqrtf((l1 * l1 - (float)(m * m)) * (l1 * l1 - (float)(n * n)));
            float B = (2.0f * lf + 1.0f) * (lf * l1 * u - (float)(m * n));
            float C = l1 * sqrtf((lf * lf - (float)(m * m)) * (lf * lf - (float)(n * n)));
            float prev = (l > L0) ? out[l - 1] : 0.0f;
            out[l + 1] = (B * out[l] - C * prev) / A;
        }
    }
}

// Parallel Neumann-squaring solver for (I - A) X = B (STEPS=3 -> 8 terms, STEPS=4 -> 16 terms)
// A only has non-zero columns c < NG_D (quadrature weights = 0 for sun/view streams!)
template<int STEPS>
__device__ __forceinline__ void solve_neumann_vec3(
    int D, int NG_D, float* A, const float* B, float* Q, float* X
) {
    const int tid = threadIdx.x, bdim = blockDim.x, D2 = D * D;
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = B[idx];
        for (int k = 0; k < NG_D; ++k) s = fmaf(A[r * D + k], B[k * D + c], s);
        X[idx] = s;
    }
    __syncthreads();
    if constexpr (STEPS <= 1) return;

    float* curA = A;
    float* nxtA = Q;
    for (int st = 1; st < STEPS; ++st) {
        for (int idx = tid; idx < D * NG_D; idx += bdim) {
            int r = idx / NG_D, c = idx % NG_D;
            float s = 0.0f;
            for (int k = 0; k < NG_D; ++k) s = fmaf(curA[r * D + k], curA[k * D + c], s);
            nxtA[r * D + c] = s;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float s = X[idx];
            for (int k = 0; k < NG_D; ++k) s = fmaf(nxtA[r * D + k], X[k * D + c], s);
            curA[idx] = s;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) X[idx] = curA[idx];
        __syncthreads();
        float* tmp = curA; curA = nxtA; nxtA = tmp;
    }
}

// Build single homogeneous 3-Stokes layer (Rl, Tl, El) for mode m in {0, 1, 2}
// Matrices store unweighted physical reflectances; quadrature weights wm[k] applied during multiplies.
__device__ void build_homog_layer_vec3(
    int m, int ns, float tau_orig, float ssa_orig, float af_orig,
    const float* __restrict__ chi_aer,
    const float* __restrict__ a2_aer, const float* __restrict__ a3_aer, const float* __restrict__ b1_aer,
    float ray_b2,
    const float* __restrict__ mu_all, // [8]
    const float* __restrict__ wm_all, // [8]: 2*mu*w for <6, 0 for 6,7
    const float* __restrict__ gsf,    // [6 * NG * N_STR]: d0p, Rpp, Rmp, d0m, Rpm, Rmm
    float* R, float* T, float* E,     // outputs [D*D], [D*D], [D]
    float* W1, float* W2, float* W3, float* W4, float* W5 // scratch [D*D] each
) {
    const int tid = threadIdx.x, bdim = blockDim.x;
    const int D = N_STR * ns, D2 = D * D, NG_D = NG * ns;

    float f_tr = af_orig * chi_aer[NG];
    float tau = tau_orig * (1.0f - ssa_orig * f_tr);
    float ssa = (tau > 1e-30f) ? (ssa_orig * (1.0f - f_tr) / fmaxf(1e-7f, 1.0f - ssa_orig * f_tr)) : 0.0f;
    float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);

    if (tid < D) E[tid] = expf(-fminf(80.0f, tau / fmaxf(1e-4f, mu_all[tid / ns])));
    if (ssa <= 1e-8f || tau <= 1e-9f) {
        for (int idx = tid; idx < D2; idx += bdim) { R[idx] = 0.0f; T[idx] = 0.0f; }
        __syncthreads();
        return;
    }

    __shared__ int sh_nd;
    __shared__ float sh_b0;
    if (tid == 0) {
        int nd = 0; float b = tau;
        while (ssa * b > 2.5e-3f && nd < 22) { b *= 0.5f; ++nd; }
        sh_nd = nd; sh_b0 = b;
    }
    __syncthreads();
    int nd = sh_nd;
    float b0 = sh_b0;

    // 1. Assemble raw 3x3 real Fourier phase matrices Zp (W4) and Zm (W5)
    const int ch_s = NG * N_STR;
    const float *d0p = gsf + 0 * ch_s, *Rpp = gsf + 1 * ch_s, *Rmp = gsf + 2 * ch_s;
    const float *d0m = gsf + 3 * ch_s, *Rpm = gsf + 4 * ch_s, *Rmm = gsf + 5 * ch_s;
    const float rf = 1.0f - af_orig;
    const float ray_wt = (f_tr > 0.0f) ? (rf * inv_1mf) : rf;
    const float aer_wt = (f_tr > 0.0f) ? (af_orig * inv_1mf) : af_orig;

    for (int ij = tid; ij < N_STR * N_STR; ij += bdim) {
        int i = ij / N_STR, j = ij % N_STR;
        float zp[9] = {0}, zm[9] = {0};
        #pragma unroll
        for (int l = m; l < NG; ++l) {
            float chi_r = (l == 0) ? 1.0f : ((l == 2) ? (0.2f * ray_b2) : 0.0f);
            float chi_m = rf * chi_r + af_orig * chi_aer[l];
            float a1 = (float)(2 * l + 1) * ((f_tr > 0.0f) ? ((chi_m - f_tr) * inv_1mf) : chi_m);

            float a2 = 0.0f, a3 = 0.0f, b1 = 0.0f;
            if (l == 2) {
                a2 += ray_wt * (6.0f * ray_b2);
                b1 += ray_wt * (-2.44948974f * ray_b2);
            }
            if (af_orig > 1e-8f && l >= 2) {
                // Wiscombe delta-M truncation on Mueller GSF moments:
                // Subtract forward-peak f_tr*(2l+1) from a2, a3 (since forward peak is identity diag(1,1,1)!)
                float f_sub = (float)(2 * l + 1) * chi_aer[NG];
                float a2_tr = (a2_aer[l] - f_sub) * aer_wt;
                float a3_tr = (a3_aer[l] - f_sub) * aer_wt;
                float b1_tr = b1_aer[l] * aer_wt;
                float lim = (float)(2 * l + 1) * af_orig;
                a2 += fminf(lim, fmaxf(-lim, a2_tr));
                a3 += fminf(lim, fmaxf(-lim, a3_tr));
                b1 += fminf(lim, fmaxf(-lim, b1_tr));
            }

            float d0pi = d0p[l * N_STR + i], d0pj = d0p[l * N_STR + j];
            float Rppi = Rpp[l * N_STR + i], Rppj = Rpp[l * N_STR + j];
            float Rmpi = Rmp[l * N_STR + i], Rmpj = Rmp[l * N_STR + j];
            float d0mi = d0m[l * N_STR + i], Rpmi = Rpm[l * N_STR + i], Rmmi = Rmm[l * N_STR + i];

            zp[0] = fmaf(a1, d0pi * d0pj, zp[0]);
            zp[1] = fmaf(b1, d0pi * Rppj, zp[1]);
            zp[3] = fmaf(b1, Rppi * d0pj, zp[3]);
            zp[4] = fmaf(a2, Rppi * Rppj, fmaf(a3, Rmpi * Rmpj, zp[4]));

            zm[0] = fmaf(a1, d0mi * d0pj, zm[0]);
            zm[1] = fmaf(b1, d0mi * Rppj, zm[1]);
            zm[3] = fmaf(b1, Rpmi * d0pj, zm[3]);
            zm[4] = fmaf(a2, Rpmi * Rppj, fmaf(a3, Rmmi * Rmpj, zm[4]));
            if (ns == 3) {
                zp[2] = fmaf(-b1, d0pi * Rmpj, zp[2]);
                zp[5] = fmaf(-a2, Rppi * Rmpj, fmaf(-a3, Rmpi * Rppj, zp[5]));
                zp[6] = fmaf(-b1, Rmpi * d0pj, zp[6]);
                zp[7] = fmaf(-a2, Rmpi * Rppj, fmaf(-a3, Rppi * Rmpj, zp[7]));
                zp[8] = fmaf( a2, Rmpi * Rmpj, fmaf( a3, Rppi * Rppj, zp[8]));

                zm[2] = fmaf(-b1, d0mi * Rmpj, zm[2]);
                zm[5] = fmaf(-a2, Rpmi * Rmpj, fmaf(-a3, Rmmi * Rppj, zm[5]));
                zm[6] = fmaf(-b1, Rmmi * d0pj, zm[6]);
                zm[7] = fmaf(-a2, Rmmi * Rppj, fmaf(-a3, Rpmi * Rmpj, zm[7]));
                zm[8] = fmaf( a2, Rmmi * Rmpj, fmaf( a3, Rpmi * Rppj, zm[8]));
            }
        }
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b) {
                W4[(i * ns + a) * D + (j * ns + b)] = zp[a * 3 + b];
                W5[(i * ns + a) * D + (j * ns + b)] = zm[a * 3 + b];
            }
    }
    __syncthreads();

    // 2. Thin-layer initialization (exact 1st-order single scattering for b0)
    __shared__ float e_cur[N_STR * 3];
    if (tid < D) e_cur[tid] = expf(-fminf(80.0f, b0 / mu_all[tid / ns]));
    __syncthreads();

    for (int ij = tid; ij < N_STR * N_STR; ij += bdim) {
        int i = ij / N_STR, j = ij % N_STR;
        float mi = mu_all[i], mj = mu_all[j];
        float r_fac = 0.25f * ssa * rt_core::one_minus_exp_neg(b0 * (1.0f / mi + 1.0f / mj)) / (mi + mj);
        float dmu = mi - mj;
        float t_fac;
        if (fabsf(dmu) > 1e-4f) {
            t_fac = 0.25f * ssa * (e_cur[i * ns] - e_cur[j * ns]) / dmu;
        } else {
            float mm = 0.5f * (mi + mj);
            t_fac = 0.25f * ssa * (b0 / (mm * mm)) * expf(-fminf(80.0f, b0 / mm));
        }
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b) {
                int idx = (i * ns + a) * D + (j * ns + b);
                R[idx] = W5[idx] * r_fac;
                T[idx] = W4[idx] * t_fac;
            }
    }
    __syncthreads();

    // 3. Homogeneous doubling loop with exact D3 = diag(1, 1, -1) symmetry for m > 0
    for (int d = 0; d < nd; ++d) {
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
            float s = 0.0f;
            for (int k = 0; k < NG_D; ++k) {
                float dk = (ns == 3 && (k % 3 == 2)) ? -1.0f : 1.0f;
                float wk = wm_all[k / ns];
                s = fmaf((dr * dk * R[r * D + k]) * wk, R[k * D + c], s);
            }
            float wc = wm_all[c / ns];
            W1[idx] = s * wc;
            W2[idx] = T[idx] + s * e_cur[c];
        }
        __syncthreads();
        solve_neumann_vec3<2>(D, NG_D, W1, W2, W3, W4);

        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float s = R[idx] * e_cur[c];
            for (int k = 0; k < NG_D; ++k) s = fmaf(R[r * D + k] * wm_all[k / ns], W4[k * D + c], s);
            W2[idx] = s;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
            float sr = R[idx] + e_cur[r] * W2[idx];
            float st = e_cur[r] * W4[idx] + T[idx] * e_cur[c];
            for (int k = 0; k < NG_D; ++k) {
                float dk = (ns == 3 && (k % 3 == 2)) ? -1.0f : 1.0f;
                float wk = wm_all[k / ns];
                sr = fmaf((dr * dk * T[r * D + k]) * wk, W2[k * D + c], sr);
                st = fmaf(T[r * D + k] * wk, W4[k * D + c], st);
            }
            W3[idx] = sr; W5[idx] = st;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) { R[idx] = W3[idx]; T[idx] = W5[idx]; }
        if (tid < D) e_cur[tid] *= e_cur[tid];
        __syncthreads();
    }
}

// Inhomogeneous 3-Stokes adding of lower homogeneous layer (Rl, Tl, El) below upper stack (Rt, Rb, Td, Tu, Et)
__device__ void add_layer_below_vec3(
    int ns, bool need_bottom,
    const float* __restrict__ wm_all,
    float* Rt, float* Rb, float* Td, float* Tu, float* Et,
    const float* Rl, const float* Tl, const float* El,
    float* W1, float* W2, float* W3, float* W4
) {
    const int tid = threadIdx.x, bdim = blockDim.x;
    const int D = N_STR * ns, D2 = D * D, NG_D = NG * ns;

    // 1. Top illumination (Rt, Td)
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = 0.0f;
        for (int k = 0; k < NG_D; ++k) s = fmaf(Rb[r * D + k] * wm_all[k / ns], Rl[k * D + c], s);
        W1[idx] = s * wm_all[c / ns];
        W2[idx] = Td[idx] + s * Et[c];
    }
    __syncthreads();
    solve_neumann_vec3<2>(D, NG_D, W1, W2, W3, W4);

    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = Rl[idx] * Et[c];
        for (int k = 0; k < NG_D; ++k) s = fmaf(Rl[r * D + k] * wm_all[k / ns], W4[k * D + c], s);
        W2[idx] = s;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float sr = Rt[idx] + Et[r] * W2[idx];
        float st = El[r] * W4[idx] + Tl[idx] * Et[c];
        for (int k = 0; k < NG_D; ++k) {
            float wk = wm_all[k / ns];
            sr = fmaf(Tu[r * D + k] * wk, W2[k * D + c], sr);
            st = fmaf(Tl[r * D + k] * wk, W4[k * D + c], st);
        }
        W1[idx] = sr; W3[idx] = st;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) { Rt[idx] = W1[idx]; Td[idx] = W3[idx]; }
    __syncthreads();

    if (!need_bottom) return;

    // 2. Bottom illumination (Rb, Tu) using D3 symmetry for homogeneous bottom layer (R_bot = D3*Rl*D3, T_up = D3*Tl*D3)
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
        float dc = (ns == 3 && (c % 3 == 2)) ? -1.0f : 1.0f;
        float s = 0.0f;
        for (int k = 0; k < NG_D; ++k) {
            float dk = (ns == 3 && (k % 3 == 2)) ? -1.0f : 1.0f;
            s = fmaf((dr * dk * Rl[r * D + k]) * wm_all[k / ns], Rb[k * D + c], s);
        }
        W1[idx] = s * wm_all[c / ns];
        W2[idx] = (dr * dc * Tl[idx]) + s * El[c];
    }
    __syncthreads();
    solve_neumann_vec3<2>(D, NG_D, W1, W2, W3, W4);

    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = Rb[idx] * El[c];
        for (int k = 0; k < NG_D; ++k) s = fmaf(Rb[r * D + k] * wm_all[k / ns], W4[k * D + c], s);
        W2[idx] = s;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
        float dc = (ns == 3 && (c % 3 == 2)) ? -1.0f : 1.0f;
        float sr = (dr * dc * Rl[idx]) + El[r] * W2[idx];
        float st = Et[r] * W4[idx] + Tu[idx] * El[c];
        for (int k = 0; k < NG_D; ++k) {
            float dk = (ns == 3 && (k % 3 == 2)) ? -1.0f : 1.0f;
            float wk = wm_all[k / ns];
            sr = fmaf((dr * dk * Tl[r * D + k]) * wk, W2[k * D + c], sr);
            st = fmaf(Tu[r * D + k] * wk, W4[k * D + c], st);
        }
        W1[idx] = sr; W3[idx] = st;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) { Rb[idx] = W1[idx]; Tu[idx] = W3[idx]; }
    if (tid < D) Et[tid] *= El[tid];
    __syncthreads();
}

// Solve exact 12-layer 6-stream 3-Stokes Vector Adding-Doubling for ONE (pixel, anchor)!
// Launch with blockDim.x = 128 threads! Shared memory: ~26 KB per block.
__device__ void solve_12lay_ad_anchor_vec3(
    const float* __restrict__ tau_gas,
    const float* __restrict__ tau_ray,
    const float* __restrict__ tau_aer,
    float ssa_aer,
    const float* __restrict__ chi_aer,
    const float* __restrict__ a2_aer, const float* __restrict__ a3_aer, const float* __restrict__ b1_aer,
    float ray_b2,
    float mu0, float muv, float raa_rad,
    AnchorRT& out,
    int max_modes = 3
) {
    const int tid = threadIdx.x, bdim = blockDim.x;
    constexpr int MAXD = N_STR * 3; // 24
    constexpr int MAXD2 = MAXD * MAXD; // 576

    __shared__ float mu_all[N_STR], wm_all[N_STR], gsf[6 * NG * N_STR];
    __shared__ float Rt[MAXD2], Rb[MAXD2], Td[MAXD2], Tu[MAXD2], Et[MAXD];
    __shared__ float Rl[MAXD2], Tl[MAXD2], El[MAXD];
    __shared__ float W1[MAXD2], W2[MAXD2], W3[MAXD2], W4[MAXD2], W5[MAXD2];

    if (tid < NG) {
        mu_all[tid] = rt_core::c_gl_mu[tid];
        wm_all[tid] = 2.0f * rt_core::c_gl_mu[tid] * rt_core::c_gl_w[tid];
    } else if (tid == NG) {
        mu_all[NG] = mu0; wm_all[NG] = 0.0f;
    } else if (tid == NG + 1) {
        mu_all[NG + 1] = muv; wm_all[NG + 1] = 0.0f;
    }
    __syncthreads();

    float R_ad_tot = 0.0f, R_ss_trunc = 0.0f;
    float T_down_ad = 0.0f, T_up_ad = 0.0f, s_bar = 0.0f;
    float tau_tot_orig = 0.0f;
    if (tid == 0) {
        for (int l = 0; l < N_LAY; ++l) tau_tot_orig += tau_gas[l] + tau_ray[l] + tau_aer[l];
    }

    for (int m = 0; m < max_modes; ++m) {
        const int ns = (m == 0) ? 2 : 3;
        const int D = N_STR * ns, D2 = D * D;
        const int ch_s = NG * N_STR;

        if (tid < N_STR) {
            float u = mu_all[tid];
            float d0p[NG], dpp[NG], dmp[NG], d0m[NG], dpm[NG], dmm[NG];
            eval_wigner_d(m,  0,  u, d0p);
            eval_wigner_d(m,  2,  u, dpp);
            eval_wigner_d(m, -2,  u, dmp);
            eval_wigner_d(m,  0, -u, d0m);
            eval_wigner_d(m,  2, -u, dpm);
            eval_wigner_d(m, -2, -u, dmm);
            for (int l = 0; l < NG; ++l) {
                gsf[0 * ch_s + l * N_STR + tid] = d0p[l];
                gsf[1 * ch_s + l * N_STR + tid] = 0.5f * (dpp[l] + dmp[l]);
                gsf[2 * ch_s + l * N_STR + tid] = 0.5f * (dpp[l] - dmp[l]);
                gsf[3 * ch_s + l * N_STR + tid] = d0m[l];
                gsf[4 * ch_s + l * N_STR + tid] = 0.5f * (dpm[l] + dmm[l]);
                gsf[5 * ch_s + l * N_STR + tid] = 0.5f * (dpm[l] - dmm[l]);
            }
        }
        for (int idx = tid; idx < D2; idx += bdim) { Rt[idx] = Rb[idx] = Td[idx] = Tu[idx] = 0.0f; }
        if (tid < D) Et[tid] = 1.0f;
        __syncthreads();

        bool has_scat = false;
        float ss_m = 0.0f, tau_ab_tr = 0.0f;
        float M_geom = 1.0f / mu0 + 1.0f / muv;

        for (int l = 0; l < N_LAY; ++l) {
            float tg = tau_gas[l], tr = tau_ray[l], ta = tau_aer[l];
            float tt = tg + tr + ta;
            float ts = tr + ssa_aer * ta;
            float ssa_o = (tt > 1e-20f) ? (ts / tt) : 0.0f;
            float af_o = (ts > 1e-20f) ? ((ssa_aer * ta) / ts) : 0.0f;

            if (ts < 5.0e-5f) {
                if (tid < D) El[tid] = expf(-fminf(80.0f, tt / fmaxf(1e-4f, mu_all[tid / ns])));
                __syncthreads();
                if (has_scat) {
                    for (int idx = tid; idx < D2; idx += bdim) {
                        int ri = idx / D, cj = idx % D;
                        Td[idx] *= El[ri];
                        Tu[idx] *= El[cj];
                        Rb[idx] *= El[ri] * El[cj];
                    }
                }
                if (tid < D) Et[tid] *= El[tid];
                if (tid == 0) tau_ab_tr += tt;
                __syncthreads();
                continue;
            }

            // Exact mode-m scalar truncated single scattering (I <- I, unpolarized sunlight -> scalar!)
            if (tid == 0) {
                float f_tr = af_o * chi_aer[NG];
                float tau_tr = tt * (1.0f - ssa_o * f_tr);
                float ssa_tr = (tau_tr > 1e-20f) ? (ssa_o * (1.0f - f_tr) / fmaxf(1e-7f, 1.0f - ssa_o * f_tr)) : 0.0f;
                float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);
                float zm00 = 0.0f;
                for (int l2 = m; l2 < NG; ++l2) {
                    float chi_r = (l2 == 0) ? 1.0f : ((l2 == 2) ? (0.2f * ray_b2) : 0.0f);
                    float chi = (1.0f - af_o) * chi_r + af_o * chi_aer[l2];
                    float a1 = (float)(2 * l2 + 1) * ((f_tr > 0.0f) ? ((chi - f_tr) * inv_1mf) : chi);
                    // d0m(muv) * d0p(mu0) matches Zm[0,0] for (I <- I)!
                    zm00 += a1 * gsf[3 * ch_s + l2 * N_STR + (NG + 1)] * gsf[0 * ch_s + l2 * N_STR + NG];
                }
                ss_m += 0.25f * ssa_tr * zm00 / (mu0 + muv) * rt_core::one_minus_exp_neg(tau_tr * M_geom) * expf(-fminf(80.0f, tau_ab_tr * M_geom));
                tau_ab_tr += tau_tr;
            }

            build_homog_layer_vec3(m, ns, tt, ssa_o, af_o, chi_aer, a2_aer, a3_aer, b1_aer, ray_b2,
                                   mu_all, wm_all, gsf, Rl, Tl, El, W1, W2, W3, W4, W5);
            if (!has_scat) {
                for (int idx = tid; idx < D2; idx += bdim) {
                    int r = idx / D, c = idx % D;
                    float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
                    float dc = (ns == 3 && (c % 3 == 2)) ? -1.0f : 1.0f;
                    Rt[idx] = Et[r] * Rl[idx] * Et[c];
                    Rb[idx] = dr * dc * Rl[idx];
                    Td[idx] = Tl[idx] * Et[c];
                    Tu[idx] = Et[r] * (dr * dc * Tl[idx]);
                }
                __syncthreads();
                if (tid < D) Et[tid] *= El[tid];
                has_scat = true;
                __syncthreads();
            } else {
                bool need_bot = (m == 0) || (l < N_LAY - 1);
                add_layer_below_vec3(ns, need_bot, wm_all, Rt, Rb, Td, Tu, Et, Rl, Tl, El, W1, W2, W3, W4);
            }
        }

        if (tid == 0) {
            float az_w = (m == 0) ? 1.0f : (2.0f * __cosf((float)m * raa_rad));
            // (I <- I) reflectance from solar stream (NG) to view stream (NG+1)
            R_ad_tot   += az_w * Rt[((NG + 1) * ns) * D + (NG * ns)];
            R_ss_trunc += az_w * ss_m;

            if (m == 0) {
                float td_sum = 0.0f;
                for (int i = 0; i < NG; ++i) td_sum += wm_all[i] * Td[(i * ns) * D + (NG * ns)];
                T_down_ad = Et[NG * ns] + td_sum;

                float tu_sum = 0.0f;
                for (int j = 0; j < NG; ++j) tu_sum += wm_all[j] * Tu[((NG + 1) * ns) * D + (j * ns)];
                T_up_ad = Et[(NG + 1) * ns] + tu_sum;

                float sb = 0.0f;
                for (int i = 0; i < NG; ++i) {
                    float rs = 0.0f;
                    for (int j = 0; j < NG; ++j) rs += wm_all[j] * Rb[(i * ns) * D + (j * ns)];
                    sb += wm_all[i] * rs;
                }
                s_bar = fminf(0.95f, fmaxf(0.0f, sb));
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out.R_ms     = R_ad_tot - R_ss_trunc;
        out.T_d_diff = T_down_ad - expf(-fminf(80.0f, tau_tot_orig / mu0));
        out.T_u_diff = T_up_ad   - expf(-fminf(80.0f, tau_tot_orig / muv));
        out.s_bar    = s_bar;
    }
    __syncthreads();
}

} // namespace rt_vec3
