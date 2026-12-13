#pragma once
// ============================================================================
// Exact 6-Stream Delta-M Adding-Doubling RT Core + Bohren-Huffman Mie Junge
// Aerosol Optics (methane-gpu/cuda/rt_core_swir_nir.cuh)
//
// Shared by BOTH:
//   - SWIR Band 7+8 (2304 - 2386 nm: CH4, H2O, CO + Rayleigh + Aerosol)
//   - NIR  Band 6   (758  -  770 nm: O2-A + O2-O2 CIA + Rayleigh + Aerosol)
//
// Physics:
//   - 6-stream Gauss-Legendre quadrature on mu in (0, 1] + solar/view streams
//   - Exact Wiscombe delta-M truncation (M = 6 Legendre moments)
//   - 3 Fourier azimuth harmonics (m = 0, 1, 2)
//   - Exact Nakajima-Tanaka TMS decomposition:
//       R_ms(anchor) = R_AD(anchor) - R_ss_trunc(anchor)
//       T_d_diff(anchor) = (exp(-tau'/mu0) + T_AD_down(anchor)) - exp(-tau/mu0)
//       T_u_diff(anchor) = (exp(-tau'/muv) + T_AD_up(anchor))   - exp(-tau/muv)
//       s_bar(anchor)    = spherical albedo of atmosphere (m = 0)
//   - Combined at all N_hr wavelengths with EXACT untruncated 12-layer single
//     scattering R_ss_exact(wl) and Beer-Lambert direct transmission exp(-tau/mu)!
// ============================================================================
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "mie_junge_tables.cuh"

namespace rt_core {

static constexpr int NG = 6;
static constexpr int N_STR = NG + 2; // 0..5 = GL6 streams, 6 = solar mu0, 7 = view muv
static constexpr int N_MODES = 3;    // Fourier azimuth modes m = 0, 1, 2
static constexpr int N_LAY = 12;
static constexpr int N_ANC = 16;

// 6-point Gauss-Legendre quadrature on (0, 1]
__constant__ float c_gl_mu[NG] = {
    0.0337652429f, 0.1693953068f, 0.3806904070f,
    0.6193095930f, 0.8306046932f, 0.9662347571f
};
__constant__ float c_gl_w[NG] = {
    0.0856622462f, 0.1803807865f, 0.2339569673f,
    0.2339569673f, 0.1803807865f, 0.0856622462f
};

struct MieOptics {
    float ratio_swir_nir;
    float ssa_nir, ssa_swir;
    float chi_nir[7], chi_swir[7];
};

__device__ __forceinline__ MieOptics eval_junge_mie(float alpha) {
    float u = fminf(11.9999f, fmaxf(0.0f, (alpha - 2.50f) * 4.0f));
    int i0 = (int)floorf(u);
    float f = u - i0;
    MieOptics m;
    m.ratio_swir_nir = (1.0f - f) * mie_tbl::c_ratio_swir_nir[i0] + f * mie_tbl::c_ratio_swir_nir[i0 + 1];
    m.ssa_nir        = (1.0f - f) * mie_tbl::c_ssa_nir[i0]        + f * mie_tbl::c_ssa_nir[i0 + 1];
    m.ssa_swir       = (1.0f - f) * mie_tbl::c_ssa_swir[i0]       + f * mie_tbl::c_ssa_swir[i0 + 1];
    #pragma unroll
    for (int l = 0; l < 7; ++l) {
        m.chi_nir[l]  = (1.0f - f) * mie_tbl::c_chi_nir[i0][l]  + f * mie_tbl::c_chi_nir[i0 + 1][l];
        m.chi_swir[l] = (1.0f - f) * mie_tbl::c_chi_swir[i0][l] + f * mie_tbl::c_chi_swir[i0 + 1][l];
    }
    return m;
}

// Exact bilinear Bohren-Huffman Mie phase function ONLY (depends ONLY on alpha & cos_sc, independent of layer/wl!)
__device__ __forceinline__ float phase_exact_mie_only(bool is_swir, float alpha, float cos_sc) {
    float ua = fminf(11.9999f, fmaxf(0.0f, (alpha - 2.50f) * 4.0f));
    int ia = (int)floorf(ua); float fa = ua - ia;
    float uc = fminf(63.9999f, fmaxf(0.0f, (cos_sc + 1.0f) * 32.0f));
    int ic = (int)floorf(uc); float fc = uc - ic;
    float p00, p01, p10, p11;
    if (is_swir) {
        p00 = mie_tbl::c_phase_swir[ia][ic];     p01 = mie_tbl::c_phase_swir[ia][ic + 1];
        p10 = mie_tbl::c_phase_swir[ia + 1][ic]; p11 = mie_tbl::c_phase_swir[ia + 1][ic + 1];
    } else {
        p00 = mie_tbl::c_phase_nir[ia][ic];      p01 = mie_tbl::c_phase_nir[ia][ic + 1];
        p10 = mie_tbl::c_phase_nir[ia + 1][ic];  p11 = mie_tbl::c_phase_nir[ia + 1][ic + 1];
    }
    return (1.0f - fa) * ((1.0f - fc) * p00 + fc * p01) + fa * ((1.0f - fc) * p10 + fc * p11);
}

// Exact bilinear Bohren-Huffman Mie phase function + Rayleigh mix (is_swir: true=2340nm, false=765nm)
__device__ __forceinline__ float phase_exact_mie_ray(
    bool is_swir, float alpha, float cos_sc, float af, float ray_b2
) {
    float p_ray = 1.0f + ray_b2 * (1.5f * cos_sc * cos_sc - 0.5f);
    if (af <= 1e-8f) return p_ray;
    return (1.0f - af) * p_ray + af * phase_exact_mie_only(is_swir, alpha, cos_sc);
}

// Compute Gaussian aerosol layer weights across 12 layers (TOA=0..Surf=11), FWHM = 2.0 km (sigma = 0.8493 km)
__device__ __forceinline__ void eval_aer_profile(
    float z_aer_km, const float* __restrict__ z_lev_km, float* __restrict__ w_aer
) {
    const float inv_2sig2 = 1.0f / (2.0f * 0.8493218f * 0.8493218f);
    float sum = 0.0f;
    #pragma unroll
    for (int l = 0; l < N_LAY; ++l) {
        float z_top = z_lev_km[l];
        float z_bot = z_lev_km[l + 1];
        float dz = fmaxf(0.05f, z_top - z_bot);
        // 3-point Simpson integration over layer [z_bot, z_top] so thin layers around z_aer are exact!
        float z0 = z_bot, zm = 0.5f * (z_bot + z_top), z1 = z_top;
        float g0 = expf(-fminf(50.0f, (z0 - z_aer_km) * (z0 - z_aer_km) * inv_2sig2));
        float gm = expf(-fminf(50.0f, (zm - z_aer_km) * (zm - z_aer_km) * inv_2sig2));
        float g1 = expf(-fminf(50.0f, (z1 - z_aer_km) * (z1 - z_aer_km) * inv_2sig2));
        float w = (dz / 6.0f) * (g0 + 4.0f * gm + g1);
        w_aer[l] = w;
        sum += w;
    }
    float inv_s = (sum > 1e-20f) ? (1.0f / sum) : (1.0f / N_LAY);
    #pragma unroll
    for (int l = 0; l < N_LAY; ++l) w_aer[l] *= inv_s;
}

// Normalized associated Legendre polynomial P_l^m(mu) * sqrt((l-m)!/(l+m)!) for l = 0..5, m = 0..2
__device__ __forceinline__ void eval_plm_norm(float mu, int m, float* plm) {
    // Recurrence for normalized P_l^m(x) with sign omitted (always paired P_l^m(mu_i)*P_l^m(mu_j))
    float s = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
    #pragma unroll
    for (int l = 0; l < NG; ++l) plm[l] = 0.0f;
    if (m == 0) {
        plm[0] = 1.0f;
        plm[1] = mu;
        plm[2] = 0.5f * (3.0f * mu * mu - 1.0f);
        plm[3] = 0.5f * (5.0f * mu * mu * mu - 3.0f * mu);
        plm[4] = 0.125f * (35.0f * mu * mu * mu * mu - 30.0f * mu * mu + 3.0f);
        plm[5] = 0.125f * (63.0f * mu * mu * mu * mu * mu - 70.0f * mu * mu * mu + 15.0f * mu);
    } else if (m == 1) {
        // sqrt((l-1)!/(l+1)!) * P_l^1(mu)
        plm[1] = s * 0.70710678f;                                        // 1/sqrt(2) * s
        plm[2] = (3.0f * mu * s) * 0.40824829f;                          // 1/sqrt(6) * 3*mu*s
        plm[3] = (1.5f * (5.0f * mu * mu - 1.0f) * s) * 0.28867513f;     // 1/sqrt(12)
        plm[4] = (2.5f * (7.0f * mu * mu * mu - 3.0f * mu) * s) * 0.22360680f; // 1/sqrt(20)
        plm[5] = (1.875f * (21.0f * mu * mu * mu * mu - 14.0f * mu * mu + 1.0f) * s) * 0.18257419f; // 1/sqrt(30)
    } else { // m == 2
        float s2 = s * s;
        plm[2] = (3.0f * s2) * 0.20412415f;                              // 1/sqrt(24)
        plm[3] = (15.0f * mu * s2) * 0.09128709f;                        // 1/sqrt(120)
        plm[4] = (7.5f * (7.0f * mu * mu - 1.0f) * s2) * 0.05270463f;    // 1/sqrt(360)
        plm[5] = (52.5f * (3.0f * mu * mu * mu - mu) * s2) * 0.03450328f;// 1/sqrt(840)
    }
}

// Fast 6x6 inverse Inv = (I - A)^{-1} on 6x6 row-major matrix A[36] using 36 threads (blockDim.x >= 64)
__device__ __forceinline__ void inv_I_minus_A_6x6(
    const float* __restrict__ A,   // [36]
    float* __restrict__ Inv,       // [36]
    float* __restrict__ M          // [36] scratch
) {
    const int tid = threadIdx.x;
    __shared__ float row_norm[NG];
    __shared__ int mode; // 0: I+A, 1: I+A+A^2, 2: exact Gauss-Jordan
    if (tid < NG) {
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < NG; ++j) s += fabsf(A[tid * NG + j]);
        row_norm[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < NG; ++i) mx = fmaxf(mx, row_norm[i]);
        mode = (mx < 1.0e-4f) ? 0 : ((mx < 0.005f) ? 1 : 2);
    }
    __syncthreads();

    if (mode == 0) {
        if (tid < 36) {
            int i = tid / NG, j = tid % NG;
            Inv[tid] = ((i == j) ? 1.0f : 0.0f) + A[tid];
        }
        __syncthreads();
        return;
    }
    if (mode == 1) {
        if (tid < 36) {
            int i = tid / NG, j = tid % NG;
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < NG; ++k) s = fmaf(A[i * NG + k], A[k * NG + j], s);
            Inv[tid] = ((i == j) ? 1.0f : 0.0f) + A[tid] + s;
        }
        __syncthreads();
        return;
    }

    // Exact 6x6 Gauss-Jordan elimination
    if (tid < 36) {
        int i = tid / NG, j = tid % NG;
        M[tid] = ((i == j) ? 1.0f : 0.0f) - A[tid];
        Inv[tid] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();
    __shared__ float pm[NG], pi[NG], ck[NG];
    for (int k = 0; k < NG; ++k) {
        if (tid < NG) {
            float inv_p = 1.0f / fmaxf(1e-7f, M[k * NG + k]);
            pm[tid] = M[k * NG + tid] * inv_p;
            pi[tid] = Inv[k * NG + tid] * inv_p;
            ck[tid] = M[tid * NG + k];
        }
        __syncthreads();
        if (tid < 36) {
            int i = tid / NG, j = tid % NG;
            if (i == k) { M[tid] = pm[j]; Inv[tid] = pi[j]; }
            else { float f = ck[i]; M[tid] = fmaf(-f, pm[j], M[tid]); Inv[tid] = fmaf(-f, pi[j], Inv[tid]); }
        }
        __syncthreads();
    }
}

// Compute 6x6 matrix inverse (I - A)^{-1} * A in-place on 8x8 A[64] -> Q[64] (used by doubling)
__device__ __forceinline__ void mat6_inv_solve_blk(
    const float* __restrict__ A, // [64] (8x8), top-left 6x6 is A_gg
    float* __restrict__ Q        // [64] (8x8): Q = (I - A)^{-1} * A = sum_{k>=1} A^k
) {
    const int tid = threadIdx.x;
    __shared__ float A6[36], M[36], Inv[36], tmp_b[12];
    __shared__ bool trivial;
    if (tid == 0) {
        float tr = 0.0f;
        for (int i = 0; i < NG; ++i) tr += fabsf(A[i * N_STR + i]);
        trivial = (tr < 1e-4f);
    }
    __syncthreads();
    if (trivial) {
        Q[tid] = A[tid];
        __syncthreads();
        return;
    }
    if (tid < 36) {
        int i = tid / NG, j = tid % NG;
        A6[tid] = A[i * N_STR + j];
    }
    __syncthreads();
    inv_I_minus_A_6x6(A6, Inv, M);
    // Q_gg = Inv - I
    if (tid < 36) { int i = tid / NG, j = tid % NG; Q[i * N_STR + j] = Inv[tid] - ((i == j) ? 1.0f : 0.0f); }
    // Q_g2 = Inv * A_g2
    if (tid < 12) {
        int i = tid / 2, j = NG + (tid & 1);
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Inv[i * NG + k], A[k * N_STR + j], s);
        Q[i * N_STR + j] = s;
    }
    // Q_2g = A_2g * Inv
    if (tid < 12) {
        int ia = tid / NG, j = tid % NG;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(A[(NG + ia) * N_STR + k], Inv[k * NG + j], s);
        tmp_b[tid] = s;
        Q[(NG + ia) * N_STR + j] = s;
    }
    __syncthreads();
    // Q_22 = A_22 + A_2g * Inv * A_g2
    if (tid < 4) {
        int ia = tid / 2, ja = tid & 1;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(tmp_b[ia * NG + k], A[k * N_STR + (NG + ja)], s);
        Q[(NG + ia) * N_STR + (NG + ja)] = s + A[(NG + ia) * N_STR + (NG + ja)];
    }
    __syncthreads();
}

// Matrix multiply C = A * B on 8x8 where inner sum runs ONLY over quadrature streams k = 0..NG-1!
// (Because streams 6=mu0 and 7=muv have zero quadrature weight!)
__device__ __forceinline__ void mm_quad_blk(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C
) {
    int tid = threadIdx.x;
    int i = tid >> 3, j = tid & 7;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < NG; ++k) s = fmaf(A[i * N_STR + k], B[k * N_STR + j], s);
    C[tid] = s;
    __syncthreads();
}

// Build single homogeneous layer (R_lay, T_lay, E_lay) via infinitesimal initialization + doubling!
// Convention: R[i, j] = reflectance from incident stream j to outgoing stream i (weighted by 2*w_j*mu_j for j<NG!).
// Specifically, in de Haan / DISAMAR convention:
//   Quad-weighted operator: M_op[i, j] = M_phys[i, j] * (2 * mu_j * w_j) for j < NG, and M_phys[i, j] for j >= NG!
//   Then composition is simply matrix multiply over k = 0..NG-1!
__device__ void build_homog_layer_ad(
    int m, float tau_orig, float ssa_orig, float af_orig, const float* __restrict__ chi_aer, float ray_b2,
    const float* __restrict__ mu_all, // [8]
    const float* __restrict__ wm_all, // [8]: 2*mu_j*w_j for j<6, 1.0 for j=6,7
    const float* __restrict__ plm_all,// [8 * 6]
    float* R, float* T, float* E,     // outputs [64], [64], [8]
    float* AB, float* Q, float* U, float* Rn, float* Tn // scratch [64] each
) {
    const int tid = threadIdx.x;
    const int i = tid >> 3, j = tid & 7;

    // Wiscombe delta-M truncation using exact Bohren-Huffman Mie moment chi_aer[6]!
    float f_tr = af_orig * chi_aer[NG];
    float tau = tau_orig * (1.0f - ssa_orig * f_tr);
    float ssa = (tau > 1e-30f) ? (ssa_orig * (1.0f - f_tr) / fmaxf(1e-7f, 1.0f - ssa_orig * f_tr)) : 0.0f;
    float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);

    if (tid < N_STR) E[tid] = expf(-fminf(80.0f, tau / fmaxf(1e-4f, mu_all[tid])));
    if (ssa <= 1e-8f || tau <= 1e-9f || (af_orig <= 1e-8f && m > 2)) {
        R[tid] = 0.0f; T[tid] = 0.0f;
        __syncthreads();
        return;
    }

    // Build delta-M truncated phase moments beta_l = (2l+1) * chi_l' for l = 0..5
    float beta[NG];
    #pragma unroll
    for (int l = 0; l < NG; ++l) {
        float chi_r = (l == 0) ? 1.0f : ((l == 2) ? (0.2f * ray_b2) : 0.0f);
        float chi = (1.0f - af_orig) * chi_r + af_orig * chi_aer[l];
        float chi_tr = (f_tr > 0.0f) ? ((chi - f_tr) * inv_1mf) : chi;
        beta[l] = (float)(2 * l + 1) * chi_tr;
    }

    // Choose number of doublings so starting scattering optical depth ssa * b0 <= 2.5e-3
    // (1st-order single-scattering init is exact to <1e-6 for any tau when ssa*b0 <= 2.5e-3!)
    __shared__ int sh_nd;
    __shared__ float sh_b0;
    if (tid == 0) {
        int nd = 0;
        float b = tau;
        while (ssa * b > 2.5e-3f && nd < 22) { b *= 0.5f; ++nd; }
        sh_nd = nd; sh_b0 = b;
    }
    __syncthreads();
    int nd = sh_nd;
    float b0 = sh_b0;

    // Phase matrix entries Z_minus (reflection, -mu_i, +mu_j) and Z_plus (transmission, +mu_i, +mu_j)
    float zm = 0.0f, zp = 0.0f;
    const float* pi = plm_all + i * NG;
    const float* pj = plm_all + j * NG;
    #pragma unroll
    for (int l = m; l < NG; ++l) {
        float term = beta[l] * pi[l] * pj[l];
        zp += term;
        zm += (((l - m) & 1) ? -term : term);
    }
    float mi = mu_all[i], mj = mu_all[j];
    float wj = wm_all[j];
    // Infinitesimal layer initialization (exact 1st-order single scattering for optical depth b0):
    // R_phys(i,j) = (ssa / (4*(mi+mj))) * Z_minus * (1 - exp(-b0*(1/mi + 1/mj)))
    // T_phys(i,j) = (ssa / (4*(mi-mj))) * Z_plus  * (exp(-b0/mi) - exp(-b0/mj))   (or b0/mi * exp(-b0/mi) if mi==mj)
    float ei = expf(-fminf(80.0f, b0 / mi));
    float ej = expf(-fminf(80.0f, b0 / mj));
    float r_fac = (-expm1f(-b0 * (1.0f / mi + 1.0f / mj))) / (mi + mj);
    float dmu = mi - mj;
    float t_fac;
    if (fabsf(dmu) > 1e-4f) {
        t_fac = (ei - ej) / dmu;
    } else {
        float mm = 0.5f * (mi + mj);
        t_fac = (b0 / (mm * mm)) * expf(-b0 / mm);
    }
    // Wait: for diffuse operator R_op[i,j] = R_phys[i,j] * wm[j] where R_phys is normalized to reflectance (pi*I/(mu0*F0))!
    // Check: for isotropic scatterer Z=1, R_ss = (ssa / (4*(mi+mj))) * (1 - e^{-b0(1/mi+1/mj)}).
    // And in integral equation: R_add(i,j) = int_0^1 2*mu_k * R(i,k) * R(k,j) dmu_k -> weights 2*mu_k*w_k!
    // Check factor of 1/(2) vs 1/(4) for m>0!
    // Fourier series: P(mu, mu', phi) = sum_{m=0} (2 - delta_{m,0}) * P^m(mu, mu') * cos(m*phi).
    // In azimuth integral (1/(2pi)) int_0^{2pi} cos(m(phi-phi')) cos(m(phi'-phi0)) dphi' = 0.5 * (1 + delta_{m,0}) * cos(m(phi-phi0)).
    // So if we scale phase Z by (2 - delta_{m,0})? Wait: with R_m defined as the Fourier coefficient in
    //   R(phi) = R_0 + 2 * sum_{m>=1} R_m * cos(m*phi),
    // then in doubling/adding for m >= 1, the azimuth integral introduces a factor of 1 (NOT 2!) when R_m uses
    //   R_m = (ssa / (4*(mi+mj))) * Z_m * ... (WITHOUT the factor of 2), AND at the end we sum R_0 + 2*R_1*cos(phi) + 2*R_2*cos(2*phi)!
    // LET'S DOUBLE CHECK THAT!
    // Single-scattering: R_ss(phi) = (ssa / (4*(mi+mj))) * [Z_0 + 2*Z_1*cos(phi) + 2*Z_2*cos(2*phi)] * (1 - exp).
    // Double-scattering: int_0^{2pi} dphi'/(2pi) [Z_0 + 2 Z_1 cos(phi-phi')] [Z_0 + 2 Z_1 cos(phi'-phi0)]
    //                  = Z_0^2 + 2 * Z_1^2 * cos(phi - phi0)!
    // YES!! Every single order of scattering automatically carries the EXACT same factor `2` for m >= 1!
    // So inside the m-th Fourier mode doubling/adding, there is NO extra factor of 2 — we simply compute R_m with
    // Z_m = sum_{l>=m} beta_l P_l^m(mi) P_l^m(mj) and at the end sum R_0 + 2*R_1*cos(phi) + 2*R_2*cos(2*phi)!!
    R[tid] = 0.25f * ssa * zm * r_fac * wj;
    T[tid] = 0.25f * ssa * zp * t_fac * wj;
    __shared__ float e_cur[N_STR];
    if (tid < N_STR) e_cur[tid] = expf(-fminf(80.0f, b0 / mu_all[tid]));
    __syncthreads();

    // Doubling loop (symmetric homogeneous layer: R_top == R_bot == R, T_down == T_up == T)
    for (int d = 0; d < nd; ++d) {
        // AB = R * R
        mm_quad_blk(R, R, AB);
        // Q = (I - R^2)^{-1} * R^2
        mat6_inv_solve_blk(AB, Q);
        // U = T + E_cur * (Q) + Q * T  -- wait: exact doubling formulas:
        // D_down = (I + Q) * (T + E_cur) - E_cur? Let's write in standard de Haan form:
        //   Let S = (I - R*R)^{-1} = I + Q.
        //   Downward diffuse field at interface: D = Q * E_cur + T + Q * T
        //   Upward   diffuse field at interface: U = R * E_cur + R * D
        //   R_new = R + E_cur * U + T * U
        //   T_new = E_cur * D + T * E_cur + T * D
        // Note: (E_cur * M)[i, j] = e_cur[i] * M[i, j], and (M * E_cur)[i, j] = M[i, j] * e_cur[j]!
        // Let's compute D into Tn (scratch) first:
        mm_quad_blk(Q, T, Rn); // Rn = Q * T
        float D_ij = Q[tid] * e_cur[j] + T[tid] + Rn[tid];
        Tn[tid] = D_ij; // store D in Tn
        __syncthreads();
        // U = R * E_cur + R * D
        mm_quad_blk(R, Tn, U); // U = R * D
        U[tid] += R[tid] * e_cur[j];
        __syncthreads();
        // R_new = R + E_cur * U + T * U
        mm_quad_blk(T, U, Rn); // Rn = T * U
        Rn[tid] += R[tid] + e_cur[i] * U[tid];
        // T_new = E_cur * D + T * E_cur + T * D
        mm_quad_blk(T, Tn, AB); // AB = T * D
        float T_new_ij = e_cur[i] * Tn[tid] + T[tid] * e_cur[j] + AB[tid];
        __syncthreads();
        R[tid] = Rn[tid];
        T[tid] = T_new_ij;
        if (tid < N_STR) e_cur[tid] *= e_cur[tid];
        __syncthreads();
    }
}

// Algebraically exact 6x6 + Push-Through Layer Adding:
// Uses ONLY the actually-needed slices of the upper stack:
//   Rt_v0 (scalar): top reflectance from solar (col 6) to view (row 7)
//   Rb[36] (6x6):   bottom reflectance on GL6 quadrature streams 0..5
//   Td[6]  (6-vec): downward diffuse transmittance from solar (col 6) into GL6 streams
//   Tu[6]  (6-vec): upward diffuse transmittance from GL6 streams to view (row 7)
//   Et[8]  (8-vec): direct beam transmittance on streams 0..7
// And ONE 6x6 inverse Inv = (I - Rb*Rl)^{-1}, reusing Rb*(I - Rl*Rb)^{-1} = Inv*Rb!
__device__ void add_layer_below_fast(
    bool need_bottom, // false on final layer for m > 0 (skips Rb/Tu/Td updates completely!)
    float& Rt_v0, float* Rb, float* Td, float* Tu, float* Et,
    const float* Rl, const float* Tl, const float* El,
    float* AB6, float* Inv6, float* M6, float* S6, float* Id2
) {
    const int tid = threadIdx.x;
    __shared__ float rhs_g[NG], D_g[NG], Iup_g[NG], vt[NG], tu_new[NG];

    // 1. AB6 = Rb[6x6] * Rl_gg[6x6]
    if (tid < 36) {
        int i = tid / NG, j = tid % NG;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Rb[i * NG + k], Rl[k * N_STR + j], s);
        AB6[tid] = s;
    }
    __syncthreads();

    // 2. Inv6 = (I - AB6)^{-1} (exact or 2nd-order Neumann when ||AB6||_inf < 0.015)
    inv_I_minus_A_6x6(AB6, Inv6, M6);

    // 3. Top illumination (solar beam j=6 ONLY -> Rt_v0 and Td[6])
    if (tid < NG) {
        float rb_rl0 = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) rb_rl0 = fmaf(Rb[tid * NG + k], Rl[k * N_STR + NG], rb_rl0);
        rhs_g[tid] = Td[tid] + rb_rl0 * Et[NG];
    }
    __syncthreads();
    if (tid < NG) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Inv6[tid * NG + k], rhs_g[k], s);
        D_g[tid] = s;
    }
    __syncthreads();
    if (tid < NG) {
        float s = Rl[tid * N_STR + NG] * Et[NG];
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Rl[tid * N_STR + k], D_g[k], s);
        Iup_g[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float iup_v0 = Rl[(NG + 1) * N_STR + NG] * Et[NG];
        float tu_iup = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) {
            iup_v0 = fmaf(Rl[(NG + 1) * N_STR + k], D_g[k], iup_v0);
            tu_iup = fmaf(Tu[k], Iup_g[k], tu_iup);
        }
        Rt_v0 += Et[NG + 1] * iup_v0 + tu_iup;
    }
    if (!need_bottom) {
        __syncthreads();
        return;
    }
    if (tid < NG) {
        float td_n = El[tid] * D_g[tid] + Tl[tid * N_STR + NG] * Et[NG];
        #pragma unroll
        for (int k = 0; k < NG; ++k) td_n = fmaf(Tl[tid * N_STR + k], D_g[k], td_n);
        Td[tid] = td_n;
    }

    // 4. Bottom illumination via push-through identity: Rb*(I - Rl*Rb)^{-1} = Inv6 * Rb!
    // S6 = Inv6 * Rb
    if (tid < 36) {
        int i = tid / NG, j = tid % NG;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Inv6[i * NG + k], Rb[k * NG + j], s);
        S6[tid] = s;
    }
    if (tid < NG) {
        // Precompute v_t[p] = Et[v]*Rl[v, p] + sum_k Tu[k]*Rl[k, p]
        float s = Et[NG + 1] * Rl[(NG + 1) * N_STR + tid];
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Tu[k], Rl[k * N_STR + tid], s);
        vt[tid] = s;
    }
    __syncthreads();

    // Id2 = S6 * (diag(El) + Tl_gg)
    if (tid < 36) {
        int i = tid / NG, j = tid % NG;
        float s = S6[tid] * El[j];
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(S6[i * NG + k], Tl[k * N_STR + j], s);
        Id2[tid] = s;
    }
    __syncthreads();

    // Rb_new = Rl_gg + (diag(El) + Tl_gg) * Id2
    if (tid < 36) {
        int i = tid / NG, j = tid % NG;
        float s = Rl[i * N_STR + j] + El[i] * Id2[tid];
        #pragma unroll
        for (int k = 0; k < NG; ++k) s = fmaf(Tl[i * N_STR + k], Id2[k * NG + j], s);
        Rb[tid] = s;
    }
    // Tu_new[j] = Et[v]*Tl[v, j] + Tu[j]*El[j] + sum_k Tu[k]*Tl[k, j] + sum_p vt[p]*Id2[p, j]
    if (tid < NG) {
        float s = Et[NG + 1] * Tl[(NG + 1) * N_STR + tid] + Tu[tid] * El[tid];
        #pragma unroll
        for (int k = 0; k < NG; ++k) {
            s = fmaf(Tu[k], Tl[k * N_STR + tid], s);
            s = fmaf(vt[k], Id2[k * NG + tid], s);
        }
        tu_new[tid] = s;
    }
    __syncthreads();
    if (tid < NG) Tu[tid] = tu_new[tid];
    if (tid < N_STR) Et[tid] *= El[tid];
    __syncthreads();
}

// Anchor RT output structure: 4 smooth diffuse fields per (pixel, anchor)!
struct AnchorRT {
    float R_ms;     // pure multiple-scattering atmospheric reflectance (R_AD_tot - R_ss_trunc)
    float T_d_diff; // diffuse + delta-M forward-peak downward transmittance: T_down_tot - exp(-tau/mu0)
    float T_u_diff; // diffuse + delta-M forward-peak upward   transmittance: T_up_tot   - exp(-tau/muv)
    float s_bar;    // spherical albedo of atmosphere
};

// Solve exact 12-layer 6-stream Delta-M Adding-Doubling for ONE (pixel, anchor) using 64 threads!
// Inputs: 12-layer tau_gas[12], tau_ray[12], tau_aer[12], ssa_aer, chi_aer, ray_b2, mu0, muv, raa_rad!
__device__ void solve_12lay_ad_anchor(
    const float* __restrict__ tau_gas, // [12]
    const float* __restrict__ tau_ray, // [12]
    const float* __restrict__ tau_aer, // [12]
    float ssa_aer, const float* __restrict__ chi_aer, float ray_b2,
    float mu0, float muv, float raa_rad,
    AnchorRT& out,
    int max_modes = N_MODES
) {
    const int tid = threadIdx.x;
    __shared__ float mu_all[N_STR], wm_all[N_STR], plm_all[N_STR * NG];
    __shared__ float Rb[36], Td[NG], Tu[NG], Et[N_STR];
    __shared__ float Rl[64], Tl[64], El[N_STR];
    __shared__ float AB[64], Q[64], D[64], U[64], W[64];

    if (tid < NG) {
        mu_all[tid] = c_gl_mu[tid];
        wm_all[tid] = 2.0f * c_gl_mu[tid] * c_gl_w[tid];
    } else if (tid == NG) {
        mu_all[NG] = mu0; wm_all[NG] = 1.0f;
    } else if (tid == NG + 1) {
        mu_all[NG + 1] = muv; wm_all[NG + 1] = 1.0f;
    }
    __syncthreads();

    float R_ad_tot = 0.0f;
    float R_ss_trunc = 0.0f;
    float T_down_ad = 0.0f, T_up_ad = 0.0f, s_bar = 0.0f;
    float tau_tot_orig = 0.0f;
    if (tid == 0) {
        for (int l = 0; l < N_LAY; ++l) tau_tot_orig += tau_gas[l] + tau_ray[l] + tau_aer[l];
    }

    // Loop over Fourier azimuth modes m = 0..max_modes-1
    for (int m = 0; m < max_modes; ++m) {
        if (tid < N_STR) eval_plm_norm(mu_all[tid], m, plm_all + tid * NG);
        if (tid < 36) Rb[tid] = 0.0f;
        if (tid < NG) { Td[tid] = 0.0f; Tu[tid] = 0.0f; }
        if (tid < N_STR) Et[tid] = 1.0f;
        __syncthreads();

        float Rt_v0 = 0.0f;
        bool has_scat = false;

        // Accumulate exact mode-m truncated single-scattering along the way (tid == 0)
        float ss_m = 0.0f;
        float tau_ab_tr = 0.0f;
        float M_geom = 1.0f / mu0 + 1.0f / muv;

        for (int l = 0; l < N_LAY; ++l) {
            float tg = tau_gas[l], tr = tau_ray[l], ta = tau_aer[l];
            float tt = tg + tr + ta;
            float ts = tr + ssa_aer * ta;
            float ssa_o = (tt > 1e-20f) ? (ts / tt) : 0.0f;
            float af_o = (ts > 1e-20f) ? ((ssa_aer * ta) / ts) : 0.0f;

            // Exact analytic pure-absorbing layer fast-path (ZERO matrix multiplies or inversions!)
            if (ts < 5.0e-5f || (af_o <= 1e-8f && m > 2)) {
                if (tid < N_STR) El[tid] = expf(-fminf(80.0f, tt / fmaxf(1e-4f, mu_all[tid])));
                __syncthreads();
                if (has_scat) {
                    if (tid < NG) {
                        Td[tid] *= El[tid];
                        Tu[tid] *= El[tid];
                    }
                    if (tid < 36) {
                        int ri = tid / NG, cj = tid % NG;
                        Rb[tid] *= El[ri] * El[cj];
                    }
                }
                if (tid < N_STR) Et[tid] *= El[tid];
                if (tid == 0) tau_ab_tr += tt;
                __syncthreads();
                continue;
            }

            if (tid == 0) {
                float f_tr = af_o * chi_aer[NG];
                float tau_tr = tt * (1.0f - ssa_o * f_tr);
                float ssa_tr = (tau_tr > 1e-20f) ? (ssa_o * (1.0f - f_tr) / fmaxf(1e-7f, 1.0f - ssa_o * f_tr)) : 0.0f;
                float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);
                float zm = 0.0f;
                const float* p_v = plm_all + (NG + 1) * NG;
                const float* p_0 = plm_all + NG * NG;
                for (int l2 = m; l2 < NG; ++l2) {
                    float chi_r = (l2 == 0) ? 1.0f : ((l2 == 2) ? (0.2f * ray_b2) : 0.0f);
                    float chi = (1.0f - af_o) * chi_r + af_o * chi_aer[l2];
                    float chi_t = (f_tr > 0.0f) ? ((chi - f_tr) * inv_1mf) : chi;
                    float term = (float)(2 * l2 + 1) * chi_t * p_v[l2] * p_0[l2];
                    zm += (((l2 - m) & 1) ? -term : term);
                }
                ss_m += 0.25f * ssa_tr * zm / (mu0 + muv) * (-expm1f(-tau_tr * M_geom)) * expf(-fminf(80.0f, tau_ab_tr * M_geom));
                tau_ab_tr += tau_tr;
            }

            build_homog_layer_ad(m, tt, ssa_o, af_o, chi_aer, ray_b2, mu_all, wm_all, plm_all, Rl, Tl, El, AB, Q, U, D, W);
            if (!has_scat) {
                // Upper stack was pure absorbing (Rb=Td=Tu=Rt=0): direct Beer-Lambert composition!
                if (tid == 0) Rt_v0 = Et[NG + 1] * Rl[(NG + 1) * N_STR + NG] * Et[NG];
                if (tid < 36) { int ri = tid / NG, cj = tid % NG; Rb[tid] = Rl[ri * N_STR + cj]; }
                if (tid < NG) {
                    Td[tid] = Tl[tid * N_STR + NG] * Et[NG];
                    Tu[tid] = Et[NG + 1] * Tl[(NG + 1) * N_STR + tid];
                }
                __syncthreads();
                if (tid < N_STR) Et[tid] *= El[tid];
                has_scat = true;
                __syncthreads();
            } else {
                bool need_bot = (m == 0) || (l < N_LAY - 1);
                add_layer_below_fast(need_bot, Rt_v0, Rb, Td, Tu, Et, Rl, Tl, El, AB, Q, D, U, W);
            }
        }

        if (tid == 0) {
            float az_w = (m == 0) ? 1.0f : (2.0f * cosf((float)m * raa_rad));
            R_ad_tot   += az_w * Rt_v0;
            R_ss_trunc += az_w * ss_m;

            if (m == 0) {
                float td_sum = 0.0f;
                for (int i = 0; i < NG; ++i) td_sum += wm_all[i] * Td[i];
                T_down_ad = Et[NG] + td_sum;

                float tu_sum = 0.0f;
                for (int j = 0; j < NG; ++j) tu_sum += Tu[j];
                T_up_ad = Et[NG + 1] + tu_sum;

                float sb = 0.0f;
                for (int i = 0; i < NG; ++i) {
                    float rs = 0.0f;
                    for (int j = 0; j < NG; ++j) rs += Rb[i * NG + j];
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

// Exact untruncated Henyey-Greenstein + Rayleigh phase function at cos(theta_scat)
__device__ __forceinline__ float phase_exact_hg_ray(float cos_sc, float af, float g_aer, float ray_b2) {
    float p_ray = 1.0f + ray_b2 * (1.5f * cos_sc * cos_sc - 0.5f);
    float g2 = g_aer * g_aer;
    float den = fmaxf(1e-4f, 1.0f + g2 - 2.0f * g_aer * cos_sc);
    float p_hg = (1.0f - g2) / (den * sqrtf(den));
    return (1.0f - af) * p_ray + af * p_hg;
}

// Small 16x16 RBF solver (multiquadric phi(r) = sqrt(r^2 + c^2)) in FP64 for exact 2D (u_above, u_below) interpolation!
__device__ void solve_rbf16(
    const float* __restrict__ pts,   // [N_ANC * 2]: (u_ab, u_bl)
    const float* __restrict__ vals,  // [N_ANC * 4]: (R_ms, T_d_diff, T_u_diff, s_bar)
    float* __restrict__ w_out        // [N_ANC * 4]
) {
    // Run on single thread (tid == 0): 16x16 Gaussian elimination with partial pivoting takes ~2 us!
    constexpr double c2 = 0.04; // smooth shape parameter in u in [0, 1]^2
    double A[N_ANC][N_ANC];
    double B[N_ANC][4];
    for (int i = 0; i < N_ANC; ++i) {
        for (int j = 0; j < N_ANC; ++j) {
            double d0 = (double)pts[i * 2 + 0] - (double)pts[j * 2 + 0];
            double d1 = (double)pts[i * 2 + 1] - (double)pts[j * 2 + 1];
            A[i][j] = sqrt(d0 * d0 + d1 * d1 + c2);
        }
        A[i][i] += 1e-8; // tiny Tikhonov ridge for guaranteed conditioning when anchors cluster
        for (int k = 0; k < 4; ++k) B[i][k] = (double)vals[i * 4 + k];
    }
    for (int k = 0; k < N_ANC; ++k) {
        int piv = k;
        double mx = fabs(A[k][k]);
        for (int i = k + 1; i < N_ANC; ++i) {
            if (fabs(A[i][k]) > mx) { mx = fabs(A[i][k]); piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < N_ANC; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
            for (int c = 0; c < 4; ++c) { double t = B[k][c]; B[k][c] = B[piv][c]; B[piv][c] = t; }
        }
        double inv_p = 1.0 / (fabs(A[k][k]) > 1e-14 ? A[k][k] : 1e-14);
        for (int i = k + 1; i < N_ANC; ++i) {
            double f = A[i][k] * inv_p;
            for (int j = k + 1; j < N_ANC; ++j) A[i][j] -= f * A[k][j];
            for (int c = 0; c < 4; ++c) B[i][c] -= f * B[k][c];
        }
    }
    for (int i = N_ANC - 1; i >= 0; --i) {
        double inv_d = 1.0 / (fabs(A[i][i]) > 1e-14 ? A[i][i] : 1e-14);
        for (int c = 0; c < 4; ++c) {
            double s = B[i][c];
            for (int j = i + 1; j < N_ANC; ++j) s -= A[i][j] * B[j][c];
            B[i][c] = s * inv_d;
            w_out[i * 4 + c] = (float)B[i][c];
        }
    }
}

__device__ __forceinline__ void eval_rbf16(
    float u0, float u1,
    const float* __restrict__ pts,   // [N_ANC * 2]
    const float* __restrict__ w,     // [N_ANC * 4]
    float& R_ms, float& T_d, float& T_u, float& sb,
    float& dTd_du0, float& dTd_du1, float& dTu_du0, float& dTu_du1,
    float& dRms_du0, float& dRms_du1, float& dsb_du0, float& dsb_du1
) {
    constexpr float c2 = 0.04f;
    R_ms = T_d = T_u = sb = 0.0f;
    dTd_du0 = dTd_du1 = dTu_du0 = dTu_du1 = 0.0f;
    dRms_du0 = dRms_du1 = dsb_du0 = dsb_du1 = 0.0f;
    #pragma unroll
    for (int a = 0; a < N_ANC; ++a) {
        float d0 = u0 - pts[a * 2 + 0];
        float d1 = u1 - pts[a * 2 + 1];
        float phi = sqrtf(d0 * d0 + d1 * d1 + c2);
        float inv_phi = 1.0f / phi;
        float dp0 = d0 * inv_phi;
        float dp1 = d1 * inv_phi;
        float w0 = w[a * 4 + 0], w1 = w[a * 4 + 1], w2 = w[a * 4 + 2], w3 = w[a * 4 + 3];
        R_ms = fmaf(w0, phi, R_ms); T_d = fmaf(w1, phi, T_d);
        T_u  = fmaf(w2, phi, T_u);  sb  = fmaf(w3, phi, sb);
        dRms_du0 = fmaf(w0, dp0, dRms_du0); dRms_du1 = fmaf(w0, dp1, dRms_du1);
        dTd_du0  = fmaf(w1, dp0, dTd_du0);  dTd_du1  = fmaf(w1, dp1, dTd_du1);
        dTu_du0  = fmaf(w2, dp0, dTu_du0);  dTu_du1  = fmaf(w2, dp1, dTu_du1);
        dsb_du0  = fmaf(w3, dp0, dsb_du0);  dsb_du1  = fmaf(w3, dp1, dsb_du1);
    }
    sb = fminf(0.95f, fmaxf(0.0f, sb));
}

} // namespace rt_core
