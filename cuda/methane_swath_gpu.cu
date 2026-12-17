// ============================================================================
// methane-swath-gpu: Full-Physics Coupled NIR (Band 6 O2-A) + SWIR (Band 7+8
// CH4 / H2O / CO) GPU Methane Retrieval Engine for Sentinel-5P TROPOMI
// (methane-gpu/cuda/methane_swath_gpu.cu)
//
// Physics & Numerics:
//   - Exact HITRAN2020 Voigt 2D (ln P, ln T) Legendre LUTs (16x8 = 128 modes)
//     for CH4 (18,413 lines), H2O (3,176 lines), CO (271 lines) on N_hr=18,224
//     (2304-2386 nm, dwl=0.0045 nm) evaluated via cuBLAS Sgemm once per batch
//   - Exact HITRAN O2-A 2D Legendre LUT (16x6 = 96 modes) + O2-O2 CIA on
//     N_hr=1,821 (757-771 nm)
//   - Exact 215-row ESA CKD Band-7 + Band-8 ISRF + NASA TSIS-1 HSRS solar I0
//     weighting + 448-row ESA CKD Band-6 ISRF
//   - Exact 12-layer 6-stream Delta-M Adding-Doubling RT + Nakajima-Tanaka
//     exact line-by-line single-scattering + 16-anchor 2D-FPS (u_ab, u_bl) RBF
//     + Bohren-Huffman Mie Junge power-law aerosol optics coupling NIR & SWIR
//   - 12-layer Tikhonov-regularized CH4 profile + H2O + CO + quadratic SWIR
//     albedo + dual-band SWIR shifts + coupled (AOD_NIR, alpha, z_aer) + linear
//     NIR albedo + NIR shift + chlorophyll fluorescence (26-parameter LM OE)
//   - Exact posterior covariance, 1-sigma XCH4 precision, 12-layer column
//     averaging kernel, DFS_CH4, DFS_aerosol
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "df64.cuh"
#include "s5p_swir_hdf5.hpp"
#include "rt_core_swir_nir.cuh"
#include "rt_vector_3stokes.cuh"
#include "nc4_ch4_writer.hpp"

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS err %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while(0)

static constexpr int NX = 31; // 27 physical + 2 SWIR EOFs (27..28) + 2 NIR EOFs (29..30)
static constexpr float S_SCALE = 1.0e-3f; // Scales Jw, rw to O(1) for FP32 cuBLAS; undone by 1e6 in FP64 LM
// State vector layout:
//  0..11 : s_ch4[0..11] (dimensionless scaling of 12-layer ch4_ap_molm2)
//  12    : s_h2o        (scaling of T-dependent H2O profile, total prior = 1000 mol/m^2)
//  13    : s_co         (scaling of tropospheric CO profile, total prior = 0.035 mol/m^2)
//  14..16: A_S0, A_S1, A_S2 (SWIR surface albedo quadratic on u_s = (wl - 2345)/40)
//  17    : dl_S7        (Band-7 wavelength shift, nm)
//  18    : dl_S8        (Band-8 wavelength shift, nm)
//  19    : ln_aod_nir   (ln(AOD at 765 nm))
//  20    : alpha_aer    (Junge aerosol size exponent, [2.55..5.45])
//  21    : z_aer        (Gaussian aerosol mid-altitude, km, [0.3..12.0])
//  22..23: A_N0, A_N1   (NIR surface albedo linear on u_n = (wl - 764)/6)
//  24    : dl_N         (NIR Band-6 wavelength shift, nm)
//  25    : F_s          (NIR chlorophyll fluorescence additive reflectance)
//  26    : A_N2         (NIR surface albedo quadratic curvature on u_n^2)

static constexpr float MOLM2_TO_MOLCM2 = 6.02214076e19f;
static constexpr float DEG2RAD = 0.017453292519943295f;

// Compact per-pixel device input struct
struct DevPixel {
    int32_t gpx;        // SWIR row 0..214
    int32_t bd6_gpx;    // NIR Band-6 row 0..447
    float mu0, muv, cos_sc, raa_rad, M_geom;
    float z_lev_km[N_SWIR_LAY + 1];
    float dry_air[N_SWIR_LAY];   // mol/m^2
    float ch4_ap[N_SWIR_LAY];    // mol/m^2
    float h2o_ap[N_SWIR_LAY];    // mol/m^2 (Clausius-Clapeyron shaped, sum = 1000 mol/m^2)
    float co_ap[N_SWIR_LAY];     // mol/m^2 (tropospheric shaped, sum = 0.035 mol/m^2)
    float P_mid[N_SWIR_LAY];     // hPa
    float T_lay[N_SWIR_LAY];     // K
    float dz_km[N_SWIR_LAY];     // km
    float air_tot;               // sum(dry_air) mol/m^2
    float l2_aod_nir, l2_aer_size, l2_aer_z; // diagnostic / --fix-l2-aer only
};

// Compact per-row SWIR channel table on device
struct DevSwirRow {
    int32_t n_ch;
    int32_t ch_band[N_SWIR_CH_MAX]; // 7 or 8
    float   wl[N_SWIR_CH_MAX];
};

// Compact per-row NIR Band-6 native channel table on device
struct DevNirRow {
    int32_t n_ch;
    float   wl[N_NIR_CH_MAX];
};

// Precomputed per-pixel per-iteration aerosol optics & vertical profiles (hoisted out of 18,224-wl loops!)
struct DevIterAer {
    float aod_swir[4];     // pm = 0, 1, 2, 3
    float aod_nir[4];      // pm = 0, 1, 2, 3
    float ssa_swir[4];     // pm = 0, 1, 2, 3
    float ssa_nir[4];      // pm = 0, 1, 2, 3
    float p_mie_swir[4];   // exact Bohren-Huffman Mie phase at (alpha_pm, cos_sc)
    float p_mie_nir[4];
    float w_aer0[N_SWIR_LAY];   // Gaussian vertical weights at z_aer (pm = 0, 1, 2)
    float w_aer_pz[N_SWIR_LAY]; // Gaussian vertical weights at z_aer + dp_za (pm = 3)
    int32_t swir_modes;    // adaptive Fourier azimuth modes (identical for all 4 pm -> zero FD jump!)
    int32_t nir_modes;
};

__global__ void k_prep_iter_aer(
    int B, bool final_pass, float dp_aod, float dp_alp, float dp_za,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const float* __restrict__ x_cur,
    DevIterAer* __restrict__ aer_out
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const float* x = x_cur + p * NX;
    DevIterAer& A = aer_out[p];

    float ln_aod0 = x[19];
    float alp0 = fminf(5.48f, fmaxf(2.52f, x[20]));
    float alp2 = fminf(5.48f, fmaxf(2.52f, x[20] + dp_alp));
    float za0  = fminf(12.5f, fmaxf(0.2f,  x[21]));
    float za3  = fminf(12.5f, fmaxf(0.2f,  x[21] + dp_za));

    rt_core::MieOptics m0 = rt_core::eval_junge_mie(alp0);
    rt_core::MieOptics m2 = rt_core::eval_junge_mie(alp2);
    float pms0 = rt_core::phase_exact_mie_only(true,  alp0, P.cos_sc);
    float pms2 = rt_core::phase_exact_mie_only(true,  alp2, P.cos_sc);
    float pmn0 = rt_core::phase_exact_mie_only(false, alp0, P.cos_sc);
    float pmn2 = rt_core::phase_exact_mie_only(false, alp2, P.cos_sc);

    float aod_n0 = expf(ln_aod0);
    float aod_n1 = expf(ln_aod0 + dp_aod);
    A.aod_nir[0]  = aod_n0; A.aod_nir[1]  = aod_n1; A.aod_nir[2]  = aod_n0; A.aod_nir[3]  = aod_n0;
    A.aod_swir[0] = aod_n0 * m0.ratio_swir_nir;
    A.aod_swir[1] = aod_n1 * m0.ratio_swir_nir;
    A.aod_swir[2] = aod_n0 * m2.ratio_swir_nir;
    A.aod_swir[3] = aod_n0 * m0.ratio_swir_nir;

    A.ssa_swir[0] = m0.ssa_swir; A.ssa_swir[1] = m0.ssa_swir; A.ssa_swir[2] = m2.ssa_swir; A.ssa_swir[3] = m0.ssa_swir;
    A.ssa_nir[0]  = m0.ssa_nir;  A.ssa_nir[1]  = m0.ssa_nir;  A.ssa_nir[2]  = m2.ssa_nir;  A.ssa_nir[3]  = m0.ssa_nir;
    A.p_mie_swir[0] = pms0; A.p_mie_swir[1] = pms0; A.p_mie_swir[2] = pms2; A.p_mie_swir[3] = pms0;
    A.p_mie_nir[0]  = pmn0; A.p_mie_nir[1]  = pmn0; A.p_mie_nir[2]  = pmn2; A.p_mie_nir[3]  = pmn0;

    rt_core::eval_aer_profile(za0, P.z_lev_km, A.w_aer0);
    rt_core::eval_aer_profile(za3, P.z_lev_km, A.w_aer_pz);

    // Multiple-scattering azimuth modes (exact single-scattering already has ALL m=0..inf!):
    // Based ONLY on nominal AOD so pm=0..3 ALWAYS use identical mode count (zero FD discontinuity!)
    A.swir_modes = (A.aod_swir[0] < 0.08f) ? 1 : ((A.aod_swir[0] < 0.45f) ? 2 : 3);
    A.nir_modes  = (A.aod_nir[0]  < 0.06f) ? 1 : ((A.aod_nir[0]  < 0.45f) ? 2 : 3);
}

// ----------------------------------------------------------------------------
// 1. Build 2D Legendre basis matrices for SWIR (16x8=128) and NIR (16x6=96)
//    with 8-point Gauss-Legendre Curtis-Godson sub-layer pressure integration!
//    Because sigma(P, T, wl) = sum_k B_k(P, T) * C_k(wl) is linear in B_k,
//    averaging B_k over 8 GL pressure sub-layers per equal-pressure layer gives
//    EXACT 96-sublayer Curtis-Godson integration at ZERO extra VRAM or Sgemm cost!
// ----------------------------------------------------------------------------
__constant__ float c_gl8_x[8] = {
    0.0198550718f, 0.1016667613f, 0.2372337950f, 0.4082826788f,
    0.5917173212f, 0.7627662050f, 0.8983332387f, 0.9801449282f
};
__constant__ float c_gl8_w[8] = {
    0.0506142681f, 0.1111905172f, 0.1568533229f, 0.1813418917f,
    0.1813418917f, 0.1568533229f, 0.1111905172f, 0.0506142681f
};

__global__ void k_legendre_basis_2d(
    int B, int nc_p, int nc_T,
    float lnP_min, float lnP_max, float lnT_min, float lnT_max,
    const DevPixel* __restrict__ px,
    float* __restrict__ B_out // [B * 12, K_lut]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N_SWIR_LAY) return;
    int p = idx / N_SWIR_LAY;
    int l = idx % N_SWIR_LAY;
    int K = nc_p * nc_T;

    const DevPixel& P = px[p];
    // Equal-pressure layer bounds [P_top, P_bot] derived from P_mid[11] = Ps * (11.5/12)
    float dp = P.P_mid[11] / 11.5f;
    float p_top = (float)l * dp;
    float p_bot = (float)(l + 1) * dp;

    float* row = B_out + (size_t)idx * K;
    for (int k = 0; k < K; ++k) row[k] = 0.0f;

    float Pp[20], PT[12];
    for (int q = 0; q < 8; ++q) {
        float pq = fmaxf(0.25f, p_top + c_gl8_x[q] * (p_bot - p_top));
        float wq = c_gl8_w[q];
        // Interpolate temperature T(pq) smoothly across layer midpoints in ln(P)
        float Tq = P.T_lay[l];
        if (pq < P.P_mid[l] && l > 0) {
            float t = (logf(P.P_mid[l]) - logf(pq)) / fmaxf(1e-4f, logf(P.P_mid[l]) - logf(P.P_mid[l - 1]));
            Tq = P.T_lay[l] + fminf(1.0f, fmaxf(0.0f, t)) * (P.T_lay[l - 1] - P.T_lay[l]);
        } else if (pq > P.P_mid[l] && l < N_SWIR_LAY - 1) {
            float t = (logf(pq) - logf(P.P_mid[l])) / fmaxf(1e-4f, logf(P.P_mid[l + 1]) - logf(P.P_mid[l]));
            Tq = P.T_lay[l] + fminf(1.0f, fmaxf(0.0f, t)) * (P.T_lay[l + 1] - P.T_lay[l]);
        }
        float lnP = logf(fmaxf(0.2f, pq));
        float lnT = logf(fmaxf(175.0f, fminf(325.0f, Tq)));
        float up = fminf(1.0f, fmaxf(-1.0f, 2.0f * (lnP - lnP_min) / (lnP_max - lnP_min) - 1.0f));
        float uT = fminf(1.0f, fmaxf(-1.0f, 2.0f * (lnT - lnT_min) / (lnT_max - lnT_min) - 1.0f));

        Pp[0] = 1.0f; Pp[1] = up;
        for (int k = 2; k < nc_p; ++k) Pp[k] = ((2 * k - 1) * up * Pp[k - 1] - (k - 1) * Pp[k - 2]) / k;
        PT[0] = 1.0f; PT[1] = uT;
        for (int k = 2; k < nc_T; ++k) PT[k] = ((2 * k - 1) * uT * PT[k - 1] - (k - 1) * PT[k - 2]) / k;

        for (int kT = 0; kT < nc_T; ++kT) {
            float wt = wq * PT[kT];
            for (int kp = 0; kp < nc_p; ++kp) {
                row[kT * nc_p + kp] += wt * Pp[kp];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Initialize state vector x[B, NX] & x_prior[B, NX] from measured spectra
// ----------------------------------------------------------------------------
__global__ void k_init_state(
    int B, int N_swir, int N_nir, bool full_physics, bool fix_l2_aer,
    const DevPixel* __restrict__ px,
    const DevSwirRow* __restrict__ row_tbl,
    const float* __restrict__ R_swir, const float* __restrict__ sig_swir,
    const float* __restrict__ R_nir,  const float* __restrict__ sig_nir,
    float* __restrict__ x_cur, float* __restrict__ x_pri,
    float* __restrict__ x_best, float* __restrict__ cost_best,
    float* __restrict__ lm_lam, int* __restrict__ conv_flag, int* __restrict__ n_iter_out
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= B) return;

    float* x = x_cur + p * NX;
    float* xp = x_pri + p * NX;

    // Estimate SWIR continuum albedo from top 90th-percentile reflectance in 3 sub-bands
    const float* Rs = R_swir + (size_t)p * N_swir;
    const float* Ss = sig_swir + (size_t)p * N_swir;
    const DevSwirRow& rg = row_tbl[px[p].gpx];
    float r_lo = 0.0f, r_mid = 0.0f, r_hi = 0.0f;
    for (int c = 0; c < rg.n_ch; ++c) {
        if (Ss[c] <= 0.0f) continue;
        float w = rg.wl[c], r = Rs[c];
        if (w >= 2308.0f && w <= 2318.0f) r_lo  = fmaxf(r_lo, r);
        if (w >= 2340.0f && w <= 2352.0f) r_mid = fmaxf(r_mid, r);
        if (w >= 2374.0f && w <= 2383.0f) r_hi  = fmaxf(r_hi, r);
    }
    float a_s0 = fminf(0.80f, fmaxf(0.01f, (r_mid > 0.005f) ? (0.95f * r_mid) : 0.12f));
    float a_s1 = (r_lo > 0.005f && r_hi > 0.005f) ? fminf(0.25f, fmaxf(-0.25f, 0.5f * (r_hi - r_lo))) : 0.0f;

    // Estimate NIR continuum albedo from 758-759.5 nm (clean O2-A blue continuum)
    float a_n0 = 0.22f, a_n1 = 0.0f;
    if (full_physics && R_nir) {
        const float* Rn = R_nir + (size_t)p * N_nir;
        const float* Sn = sig_nir + (size_t)p * N_nir;
        float s_lo = 0.0f, s_hi = 0.0f; int c_lo = 0, c_hi = 0;
        for (int m = 0; m < N_nir; ++m) {
            if (Sn[m] <= 0.0f) continue;
            if (m < 14) { s_lo += Rn[m]; c_lo++; }
            if (m > N_nir - 16) { s_hi += Rn[m]; c_hi++; }
        }
        if (c_lo > 0) a_n0 = fminf(0.90f, fmaxf(0.01f, (s_lo / c_lo) - 0.015f));
        if (c_lo > 0 && c_hi > 0) a_n1 = fminf(0.30f, fmaxf(-0.30f, 0.5f * ((s_hi / c_hi) - (s_lo / c_lo))));
    }

    for (int l = 0; l < N_SWIR_LAY; ++l) { x[l] = 1.0f; xp[l] = 1.0f; }
    x[12] = 1.0f; xp[12] = 1.0f;  // H2O scale (1000 mol/m^2)
    x[13] = 1.0f; xp[13] = 1.0f;  // CO scale  (0.035 mol/m^2)
    x[14] = a_s0; xp[14] = a_s0;
    x[15] = a_s1; xp[15] = 0.0f;
    x[16] = 0.0f; xp[16] = 0.0f;
    x[17] = 0.0f; xp[17] = 0.0f;  // dl_S7
    x[18] = 0.0f; xp[18] = 0.0f;  // dl_S8
    if (fix_l2_aer) {
        float aod0 = fminf(1.8f, fmaxf(0.005f, px[p].l2_aod_nir));
        float alp0 = fminf(5.40f, fmaxf(2.60f, px[p].l2_aer_size));
        float za0  = fminf(11.0f, fmaxf(0.40f, px[p].l2_aer_z));
        x[19] = logf(aod0); xp[19] = logf(aod0);
        x[20] = alp0;       xp[20] = alp0;
        x[21] = za0;        xp[21] = za0;
        x[22] = a_n0;       xp[22] = a_n0;
        x[23] = a_n1;       xp[23] = 0.0f;
        x[24] = 0.0f;       xp[24] = 0.0f;
        x[25] = 0.0f;       xp[25] = 0.0f;
        x[26] = 0.0f;       xp[26] = 0.0f;
    } else if (full_physics) {
        x[19] = logf(0.10f); xp[19] = logf(0.10f); // AOD_NIR = 0.10
        x[20] = 3.50f;       xp[20] = 3.50f;       // Junge alpha = 3.50
        x[21] = 3.00f;       xp[21] = 3.00f;       // z_aer = 3.0 km
        x[22] = a_n0;        xp[22] = a_n0;
        x[23] = a_n1;        xp[23] = 0.0f;
        x[24] = 0.0f;        xp[24] = 0.0f;
        x[25] = 0.0f;        xp[25] = 0.0f;
        x[26] = 0.0f;        xp[26] = 0.0f;
    } else {
        // SWIR-only mode: fix minimal background aerosol (AOD_NIR=0.02 -> AOD_SWIR=0.01)
        x[19] = logf(0.02f); xp[19] = logf(0.02f);
        x[20] = 3.50f;       xp[20] = 3.50f;
        x[21] = 2.00f;       xp[21] = 2.00f;
        x[22] = 0.20f;       xp[22] = 0.20f;
        x[23] = 0.0f;        xp[23] = 0.0f;
        x[24] = 0.0f;        xp[24] = 0.0f;
        x[25] = 0.0f;        xp[25] = 0.0f;
        x[26] = 0.0f;        xp[26] = 0.0f;
    }
    for (int k = 27; k < NX; ++k) { x[k] = 0.0f; xp[k] = 0.0f; }
    for (int k = 0; k < NX; ++k) x_best[p * NX + k] = x[k];
    cost_best[p] = 1.0e30f;
    lm_lam[p] = 0.50f;
    conv_flag[p] = 0;
    n_iter_out[p] = 0;
}

// ----------------------------------------------------------------------------
// 3. SWIR: Select 16 2D-FPS anchors in (u_above, u_below) & solve 16 AD anchors
// ----------------------------------------------------------------------------
// Compute 2D feature (u_ab, u_bl) for every (pixel, wl) in SWIR!
__global__ void k_swir_features(
    int B, int N_hr,
    const DevPixel* __restrict__ px,
    const float* __restrict__ x_cur,
    const float* __restrict__ sig_ch4,
    const float* __restrict__ sig_h2o,
    const float* __restrict__ sig_co,
    float* __restrict__ u2_out // [B, N_hr, 2]
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * N_hr) return;
    int p = (int)(idx / N_hr);
    int w = (int)(idx % N_hr);

    const DevPixel& P = px[p];
    const float* x = x_cur + p * NX;
    float s_h2o = x[12], s_co = x[13];
    float half_M = 0.5f * P.M_geom;

    float tau_ab = 0.0f, tau_bl = 0.0f;
    #pragma unroll
    for (int l = 0; l < N_SWIR_LAY; ++l) {
        size_t o = ((size_t)p * N_SWIR_LAY + l) * N_hr + w;
        float sc = fmaxf(0.0f, sig_ch4[o]);
        float sh = fmaxf(0.0f, sig_h2o[o]);
        float so = fmaxf(0.0f, sig_co[o]);
        float tg = (x[l] * P.ch4_ap[l] * sc + s_h2o * P.h2o_ap[l] * sh + s_co * P.co_ap[l] * so) * MOLM2_TO_MOLCM2;
        if (l < 6) tau_ab += tg; else tau_bl += tg;
    }
    u2_out[idx * 2 + 0] = expf(-fminf(50.0f, half_M * tau_ab));
    u2_out[idx * 2 + 1] = expf(-fminf(50.0f, half_M * tau_bl));
}

// Fast N_A-anchor Farthest-Point Sampling in 2D (u_ab, u_bl) — 1 block (256 threads) per pixel!
template <int N_A>
__global__ void k_select_fps16(
    int B, int N_hr,
    const float* __restrict__ u2, // [B, N_hr, 2]
    int* __restrict__ anc_wl,     // [B, N_A]
    float* __restrict__ anc_pts   // [B, N_A, 2]
) {
    int p = blockIdx.x;
    if (p >= B) return;
    int tid = threadIdx.x;
    const float* f = u2 + (size_t)p * N_hr * 2;
    int stride = (N_hr > 2048) ? ((N_hr + 2047) / 2048) : 1;
    int ns = (N_hr + stride - 1) / stride;

    __shared__ float min_d2[2048];
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    __shared__ float cur_u[2];
    __shared__ int   chosen;

    float bv = -1.0f; int bi = 0;
    for (int i = tid; i < ns; i += blockDim.x) {
        int w = i * stride;
        float v = f[w * 2 + 0] + f[w * 2 + 1];
        if (v > bv) { bv = v; bi = w; }
        min_d2[i] = 1e30f;
    }
    s_val[tid] = bv; s_idx[tid] = bi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        chosen = s_idx[0];
        anc_wl[p * N_A + 0] = chosen;
        cur_u[0] = f[chosen * 2 + 0]; cur_u[1] = f[chosen * 2 + 1];
        anc_pts[(p * N_A + 0) * 2 + 0] = cur_u[0];
        anc_pts[(p * N_A + 0) * 2 + 1] = cur_u[1];
    }
    __syncthreads();

    for (int k = 1; k < N_A; ++k) {
        float c0 = cur_u[0], c1 = cur_u[1];
        float mv = -1.0f; int mi = 0;
        for (int i = tid; i < ns; i += blockDim.x) {
            int w = i * stride;
            float d0 = f[w * 2 + 0] - c0;
            float d1 = f[w * 2 + 1] - c1;
            float md = fminf(min_d2[i], d0 * d0 + d1 * d1);
            min_d2[i] = md;
            if (md > mv) { mv = md; mi = w; }
        }
        s_val[tid] = mv; s_idx[tid] = mi; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            chosen = s_idx[0];
            anc_wl[p * N_A + k] = chosen;
            cur_u[0] = f[chosen * 2 + 0]; cur_u[1] = f[chosen * 2 + 1];
            anc_pts[(p * N_A + k) * 2 + 0] = cur_u[0];
            anc_pts[(p * N_A + k) * 2 + 1] = cur_u[1];
        }
        __syncthreads();
    }
}

// Solve 16 6-stream Delta-M Adding-Doubling anchors for SWIR (grid: (N_ANC, B, n_modes), block: 64)!
// blockIdx.z = pert_mode: 0=nominal, 1=+dp_aod, 2=+dp_alp, 3=+dp_za
__global__ void k_swir_ad_anchors_4x(
    int B, int N_hr, bool final_pass, float dp_aod, float dp_alp, float dp_za,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const DevIterAer* __restrict__ iter_aer,
    const float* __restrict__ x_cur,
    const int* __restrict__ anc_wl,
    const float* __restrict__ ray_sig, const float* __restrict__ ray_b2,
    const float* __restrict__ sig_ch4, const float* __restrict__ sig_h2o, const float* __restrict__ sig_co,
    float* __restrict__ anc_pts,      // [B, 16, 2] updated on pm==0
    float* __restrict__ anc_vals_all  // [n_modes, B, 16, 4]
) {
    int a = blockIdx.x;
    int p = blockIdx.y;
    int pm = blockIdx.z;
    if (a >= rt_core::N_ANC || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const DevIterAer& IA = iter_aer[p];
    const float* x = x_cur + p * NX;
    int w = anc_wl[p * rt_core::N_ANC + a];

    float alpha  = fminf(5.48f, fmaxf(2.52f, x[20] + ((pm == 2) ? dp_alp : 0.0f)));
    rt_core::MieOptics mie = rt_core::eval_junge_mie(alpha);
    float aod_swir = IA.aod_swir[pm];
    const float* w_aer = (pm == 3) ? IA.w_aer_pz : IA.w_aer0;

    __shared__ float tg[N_SWIR_LAY], tr[N_SWIR_LAY], ta[N_SWIR_LAY];
    if (threadIdx.x == 0) {
        float rs = ray_sig[w];
        float s_h2o = x[12], s_co = x[13];
        float tab = 0.0f, tbl = 0.0f;
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            size_t o = ((size_t)p * N_SWIR_LAY + l) * N_hr + w;
            tg[l] = (x[l] * P.ch4_ap[l] * fmaxf(0.0f, sig_ch4[o])
                   + s_h2o * P.h2o_ap[l] * fmaxf(0.0f, sig_h2o[o])
                   + s_co  * P.co_ap[l]  * fmaxf(0.0f, sig_co[o])) * MOLM2_TO_MOLCM2;
            tr[l] = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
            ta[l] = aod_swir * w_aer[l];
            if (l < 6) tab += tg[l]; else tbl += tg[l];
        }
        if (pm == 0 && anc_pts) {
            float half_M = 0.5f * P.M_geom;
            anc_pts[(p * rt_core::N_ANC + a) * 2 + 0] = expf(-fminf(50.0f, half_M * tab));
            anc_pts[(p * rt_core::N_ANC + a) * 2 + 1] = expf(-fminf(50.0f, half_M * tbl));
        }
    }
    __syncthreads();

    rt_core::AnchorRT res;
    rt_core::solve_12lay_ad_anchor(tg, tr, ta, mie.ssa_swir, mie.chi_swir, ray_b2[w],
                                   P.mu0, P.muv, P.raa_rad, res, IA.swir_modes);
    if (threadIdx.x == 0) {
        float* dst = anc_vals_all + (((size_t)pm * B + p) * rt_core::N_ANC + a) * 4;
        dst[0] = res.R_ms; dst[1] = res.T_d_diff; dst[2] = res.T_u_diff; dst[3] = res.s_bar;
    }
}

// 3-Stokes Vector [I, Q, U] Adding-Doubling anchors for SWIR (grid: (N_ANC, B, n_modes), block: 128)
__global__ void k_swir_ad_anchors_4x_vec3(
    int B, int N_hr, bool final_pass, float dp_aod, float dp_alp, float dp_za,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const DevIterAer* __restrict__ iter_aer,
    const float* __restrict__ x_cur,
    const int* __restrict__ anc_wl,
    const float* __restrict__ ray_sig, const float* __restrict__ ray_b2,
    const float* __restrict__ sig_ch4, const float* __restrict__ sig_h2o, const float* __restrict__ sig_co,
    float* __restrict__ anc_pts,
    float* __restrict__ anc_vals_all
) {
    int a = blockIdx.x, p = blockIdx.y, pm = blockIdx.z;
    if (a >= rt_core::N_ANC || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const DevIterAer& IA = iter_aer[p];
    const float* x = x_cur + p * NX;
    int w = anc_wl[p * rt_core::N_ANC + a];

    float alpha = fminf(5.48f, fmaxf(2.52f, x[20] + ((pm == 2) ? dp_alp : 0.0f)));
    rt_vec3::MieOpticsVec3 mie = rt_vec3::eval_junge_mie_vec3(alpha);
    float aod_swir = IA.aod_swir[pm];
    const float* w_aer = (pm == 3) ? IA.w_aer_pz : IA.w_aer0;

    __shared__ float tg[N_SWIR_LAY], tr[N_SWIR_LAY], ta[N_SWIR_LAY];
    if (threadIdx.x == 0) {
        float rs = ray_sig[w], s_h2o = x[12], s_co = x[13];
        float tab = 0.0f, tbl = 0.0f;
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            size_t o = ((size_t)p * N_SWIR_LAY + l) * N_hr + w;
            tg[l] = (x[l] * P.ch4_ap[l] * fmaxf(0.0f, sig_ch4[o])
                   + s_h2o * P.h2o_ap[l] * fmaxf(0.0f, sig_h2o[o])
                   + s_co  * P.co_ap[l]  * fmaxf(0.0f, sig_co[o])) * MOLM2_TO_MOLCM2;
            tr[l] = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
            ta[l] = aod_swir * w_aer[l];
            if (l < 6) tab += tg[l]; else tbl += tg[l];
        }
        if (pm == 0 && anc_pts) {
            float half_M = 0.5f * P.M_geom;
            anc_pts[(p * rt_core::N_ANC + a) * 2 + 0] = expf(-fminf(50.0f, half_M * tab));
            anc_pts[(p * rt_core::N_ANC + a) * 2 + 1] = expf(-fminf(50.0f, half_M * tbl));
        }
    }
    __syncthreads();

    rt_core::AnchorRT res;
    rt_vec3::solve_12lay_ad_anchor_vec3(tg, tr, ta, mie.ssa_swir, mie.chi_swir,
                                        mie.a2_swir, mie.a3_swir, mie.b1_swir, ray_b2[w],
                                        P.mu0, P.muv, P.raa_rad, res, IA.swir_modes);
    if (threadIdx.x == 0) {
        float* dst = anc_vals_all + (((size_t)pm * B + p) * rt_core::N_ANC + a) * 4;
        dst[0] = res.R_ms; dst[1] = res.T_d_diff; dst[2] = res.T_u_diff; dst[3] = res.s_bar;
    }
}

// Cooperative N_A-thread df64 (ZERO FP64 SASS!) N_AxN_A RBF solver across all (pixel, mode) blocks!
template <int N_A>
__global__ void k_solve_rbf16_batch_4x(
    int B, bool final_pass, const int* __restrict__ conv_flag,
    const float* __restrict__ anc_pts,       // [B, N_A, 2]
    const float* __restrict__ anc_vals_all,  // [n_modes, B, N_A, 4]
    float* __restrict__ rbf_w_all            // [n_modes, B, N_A, 4]
) {
    int p = blockIdx.x;
    int pm = blockIdx.y;
    if (p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    const int tid = threadIdx.x; // 0..N_A-1 (owns row tid)
    constexpr int N = N_A;
    constexpr unsigned mask = (1u << N) - 1u;
    const df64 c2(0.04f);

    __shared__ df64 A[N][N];
    __shared__ df64 Bm[N][4];
    __shared__ int sh_piv;

    const float* pts  = anc_pts + (size_t)p * N * 2;
    const float* vals = anc_vals_all + ((size_t)pm * B + p) * N * 4;
    float* w_out      = rbf_w_all    + ((size_t)pm * B + p) * N * 4;

    df64 pi0(pts[tid * 2 + 0]);
    df64 pi1(pts[tid * 2 + 1]);
    #pragma unroll 1
    for (int j = 0; j < N; ++j) {
        df64 d0 = df64_sub(pi0, df64(pts[j * 2 + 0]));
        df64 d1 = df64_sub(pi1, df64(pts[j * 2 + 1]));
        A[tid][j] = df64_sqrt(df64_add(df64_add(df64_mul(d0, d0), df64_mul(d1, d1)), c2));
    }
    A[tid][tid] = df64_add(A[tid][tid], df64(1e-8f));
    #pragma unroll 1
    for (int c = 0; c < 4; ++c) Bm[tid][c] = df64(vals[tid * 4 + c]);
    __syncwarp(mask);

    #pragma unroll 1
    for (int k = 0; k < N; ++k) {
        if (tid == 0) {
            int piv = k;
            float mx = fabsf(A[k][k].hi);
            #pragma unroll 1
            for (int i = k + 1; i < N; ++i) {
                float v = fabsf(A[i][k].hi);
                if (v > mx) { mx = v; piv = i; }
            }
            sh_piv = piv;
        }
        __syncwarp(mask);
        int piv = sh_piv;
        if (piv != k) {
            df64 t = A[k][tid]; A[k][tid] = A[piv][tid]; A[piv][tid] = t;
            if (tid < 4) { df64 tb = Bm[k][tid]; Bm[k][tid] = Bm[piv][tid]; Bm[piv][tid] = tb; }
        }
        __syncwarp(mask);
        if (tid > k) {
            df64 pv = A[k][k];
            df64 f = df64_div(A[tid][k], (fabsf(pv.hi) > 1e-14f) ? pv : df64(1e-14f));
            #pragma unroll 1
            for (int j = k + 1; j < N; ++j) A[tid][j] = df64_sub(A[tid][j], df64_mul(f, A[k][j]));
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) Bm[tid][c] = df64_sub(Bm[tid][c], df64_mul(f, Bm[k][c]));
        }
        __syncwarp(mask);
    }
    // 4-way parallel back-substitution (1 thread per RHS column c = 0..3)
    if (tid < 4) {
        int c = tid;
        df64 sol[N];
        #pragma unroll 1
        for (int i = N - 1; i >= 0; --i) {
            df64 s = Bm[i][c];
            #pragma unroll 1
            for (int j = i + 1; j < N; ++j) s = df64_sub(s, df64_mul(A[i][j], sol[j]));
            df64 dv = A[i][i];
            sol[i] = df64_div(s, (fabsf(dv.hi) > 1e-14f) ? dv : df64(1e-14f));
            w_out[i * 4 + c] = df64_to_f32(sol[i]);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. FUSED SWIR High-Res Forward + Gas Jacobians + 3 Aerosol Perturbations!
//    Reads sig_ch4/h2o/co ONCE per iteration, computes RBF phi[16] ONCE,
//    pre-reduces dR/d(s_h2o), dR/d(s_co), dR/d(s_ch4[l]) so convolution never
//    touches sig_* again!
// ----------------------------------------------------------------------------
__global__ void k_swir_hr_eval_fused(
    int B, int N_hr, bool full_physics, bool final_pass,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const DevIterAer* __restrict__ iter_aer,
    const float* __restrict__ x_cur,
    const float* __restrict__ wl_hr,
    const float* __restrict__ ray_sig, const float* __restrict__ ray_b2,
    const float* __restrict__ sig_ch4, const float* __restrict__ sig_h2o, const float* __restrict__ sig_co,
    const float* __restrict__ anc_pts,
    const float* __restrict__ rbf_w_all, // [n_modes, B, 16, 4]
    float* __restrict__ R_hr_out,        // [B, N_hr]
    float* __restrict__ dR_dA_out,       // [B, N_hr]
    float* __restrict__ dR_dch4_out,     // [B, 12, N_hr]
    float* __restrict__ dR_dh2o_out,     // [B, N_hr]
    float* __restrict__ dR_dco_out,      // [B, N_hr]
    float* __restrict__ R_p0_out,        // [B, N_hr] (if full_physics)
    float* __restrict__ R_p1_out,        // [B, N_hr]
    float* __restrict__ R_p2_out         // [B, N_hr]
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * N_hr) return;
    int p = (int)(idx / N_hr);
    int w = (int)(idx % N_hr);
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const DevIterAer& IA = iter_aer[p];
    const float* x = x_cur + p * NX;

    float aod0  = IA.aod_swir[0];
    float ssa0  = IA.ssa_swir[0];
    float pmie0 = IA.p_mie_swir[0];
    float rs = ray_sig[w];
    float p_ray = 1.0f + ray_b2[w] * (1.5f * P.cos_sc * P.cos_sc - 0.5f);
    float s_h2o = x[12], s_co = x[13];
    float M = P.M_geom, half_M = 0.5f * M;
    float pref = 0.25f / (P.mu0 + P.muv);

    float tg_arr[N_SWIR_LAY];
    float c_ss[N_SWIR_LAY], dc_self[N_SWIR_LAY];
    float tau_ab_gas = 0.0f, tau_bl_gas = 0.0f, tau_tot = 0.0f;
    float R_ss = 0.0f;

    #pragma unroll
    for (int l = 0; l < N_SWIR_LAY; ++l) {
        size_t o = ((size_t)p * N_SWIR_LAY + l) * N_hr + w;
        float tg = (x[l] * P.ch4_ap[l] * fmaxf(0.0f, sig_ch4[o])
                  + s_h2o * P.h2o_ap[l] * fmaxf(0.0f, sig_h2o[o])
                  + s_co  * P.co_ap[l]  * fmaxf(0.0f, sig_co[o])) * MOLM2_TO_MOLCM2;
        tg_arr[l] = tg;

        float tr = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
        float ta = aod0 * IA.w_aer0[l];
        float tt = tg + tr + ta;
        // Exact algebraic identity: t_sca * ((1-af)*p_ray + af*p_mie) = tr*p_ray + ssa*ta*p_mie!
        float t_sca_ph = tr * p_ray + (ssa0 * ta) * pmie0;

        float mdt = M * tt;
        float e_ab = expf(-fminf(80.0f, M * tau_tot));
        float g_val, g_der;
        if (mdt > 1e-3f) {
            float em = expf(-fminf(80.0f, mdt));
            g_val = (1.0f - em) / mdt;
            g_der = (em * (1.0f + mdt) - 1.0f) / (mdt * mdt);
        } else {
            g_val = 1.0f - 0.5f * mdt + (1.0f / 6.0f) * mdt * mdt;
            g_der = -0.5f + (1.0f / 3.0f) * mdt;
        }
        float fac = pref * t_sca_ph * e_ab * M;
        c_ss[l] = fac * g_val;
        dc_self[l] = fac * M * g_der;
        R_ss += c_ss[l];

        if (l < 6) tau_ab_gas += tg; else tau_bl_gas += tg;
        tau_tot += tt;
    }

    float u0 = expf(-fminf(50.0f, half_M * tau_ab_gas));
    float u1 = expf(-fminf(50.0f, half_M * tau_bl_gas));

    // Precompute RBF basis phi[16] ONCE and share across nominal + 3 aerosol perturbations!
    const float* pts = anc_pts + (size_t)p * rt_core::N_ANC * 2;
    const float* w_nom = rbf_w_all + (size_t)p * rt_core::N_ANC * 4;
    float phi_arr[rt_core::N_ANC];
    float R_ms = 0.0f, T_d = 0.0f, T_u = 0.0f, sb = 0.0f;
    float dRm0 = 0.0f, dRm1 = 0.0f, dTd0 = 0.0f, dTd1 = 0.0f;
    float dTu0 = 0.0f, dTu1 = 0.0f, dsb0 = 0.0f, dsb1 = 0.0f;

    #pragma unroll
    for (int a = 0; a < rt_core::N_ANC; ++a) {
        float d0 = u0 - pts[a * 2 + 0];
        float d1 = u1 - pts[a * 2 + 1];
        float phi = sqrtf(d0 * d0 + d1 * d1 + 0.04f);
        phi_arr[a] = phi;
        float inv_phi = 1.0f / phi;
        float dp0 = d0 * inv_phi, dp1 = d1 * inv_phi;
        float w0 = w_nom[a * 4 + 0], w1 = w_nom[a * 4 + 1], w2 = w_nom[a * 4 + 2], w3 = w_nom[a * 4 + 3];
        R_ms = fmaf(w0, phi, R_ms); T_d = fmaf(w1, phi, T_d);
        T_u  = fmaf(w2, phi, T_u);  sb  = fmaf(w3, phi, sb);
        dRm0 = fmaf(w0, dp0, dRm0); dRm1 = fmaf(w0, dp1, dRm1);
        dTd0 = fmaf(w1, dp0, dTd0); dTd1 = fmaf(w1, dp1, dTd1);
        dTu0 = fmaf(w2, dp0, dTu0); dTu1 = fmaf(w2, dp1, dTu1);
        dsb0 = fmaf(w3, dp0, dsb0); dsb1 = fmaf(w3, dp1, dsb1);
    }
    sb = fminf(0.95f, fmaxf(0.0f, sb));

    float us = (wl_hr[w] - 2345.0f) * 0.025f;
    float A = fminf(0.98f, fmaxf(0.001f, x[14] + us * (x[15] + us * x[16])));
    float e0 = expf(-fminf(80.0f, tau_tot / P.mu0));
    float ev = expf(-fminf(80.0f, tau_tot / P.muv));
    float T0 = fmaxf(0.0f, e0 + T_d);
    float Tv = fmaxf(0.0f, ev + T_u);
    float inv_D = 1.0f / fmaxf(0.05f, 1.0f - A * sb);
    R_hr_out[idx]  = fmaxf(0.0f, R_ss + R_ms + A * T0 * Tv * inv_D);
    dR_dA_out[idx] = T0 * Tv * inv_D * inv_D;

    float dRs_dir = A * inv_D * ((-e0 / P.mu0) * Tv + T0 * (-ev / P.muv));
    float dR_du0 = dRm0 + A * inv_D * (dTd0 * Tv + T0 * dTu0 + A * T0 * Tv * inv_D * dsb0);
    float dR_du1 = dRm1 + A * inv_D * (dTd1 * Tv + T0 * dTu1 + A * T0 * Tv * inv_D * dsb1);
    float dR_rbf_ab = dR_du0 * (-half_M * u0);
    float dR_rbf_bl = dR_du1 * (-half_M * u1);

    float ss_below = 0.0f, sum_h2o = 0.0f, sum_co = 0.0f;
    #pragma unroll
    for (int l = N_SWIR_LAY - 1; l >= 0; --l) {
        size_t o = ((size_t)p * N_SWIR_LAY + l) * N_hr + w;
        float drt = (dRs_dir + ((l < 6) ? dR_rbf_ab : dR_rbf_bl) + (dc_self[l] - M * ss_below)) * MOLM2_TO_MOLCM2;
        dR_dch4_out[o] = drt * P.ch4_ap[l] * fmaxf(0.0f, sig_ch4[o]);
        sum_h2o = fmaf(drt, P.h2o_ap[l] * fmaxf(0.0f, sig_h2o[o]), sum_h2o);
        sum_co  = fmaf(drt, P.co_ap[l]  * fmaxf(0.0f, sig_co[o]),  sum_co);
        ss_below += c_ss[l];
    }
    dR_dh2o_out[idx] = sum_h2o;
    dR_dco_out[idx]  = sum_co;

    if (full_physics) {
        float* rps[3] = {R_p0_out, R_p1_out, R_p2_out};
        for (int pm = 1; pm <= 3; ++pm) {
            float aod_p  = IA.aod_swir[pm];
            float ssa_p  = IA.ssa_swir[pm];
            float pmie_p = IA.p_mie_swir[pm];
            const float* wa = (pm == 3) ? IA.w_aer_pz : IA.w_aer0;

            float tt_tot = 0.0f, r_ss_p = 0.0f;
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                float tr = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
                float ta = aod_p * wa[l];
                float tt = tg_arr[l] + tr + ta;
                float t_sca_ph = tr * p_ray + (ssa_p * ta) * pmie_p;
                float mdt = M * tt;
                float g_val = (mdt > 1e-3f) ? (-expm1f(-mdt) / mdt) : (1.0f - 0.5f * mdt + (1.0f / 6.0f) * mdt * mdt);
                r_ss_p += pref * t_sca_ph * expf(-fminf(80.0f, M * tt_tot)) * M * g_val;
                tt_tot += tt;
            }
            const float* wp = rbf_w_all + ((size_t)pm * B + p) * rt_core::N_ANC * 4;
            float rms_p = 0.0f, td_p = 0.0f, tu_p = 0.0f, sb_p = 0.0f;
            for (int a = 0; a < rt_core::N_ANC; ++a) {
                float ph_a = phi_arr[a];
                rms_p = fmaf(wp[a * 4 + 0], ph_a, rms_p);
                td_p  = fmaf(wp[a * 4 + 1], ph_a, td_p);
                tu_p  = fmaf(wp[a * 4 + 2], ph_a, tu_p);
                sb_p  = fmaf(wp[a * 4 + 3], ph_a, sb_p);
            }
            sb_p = fminf(0.95f, fmaxf(0.0f, sb_p));
            float t0_p = fmaxf(0.0f, expf(-fminf(80.0f, tt_tot / P.mu0)) + td_p);
            float tv_p = fmaxf(0.0f, expf(-fminf(80.0f, tt_tot / P.muv)) + tu_p);
            float inv_dp = 1.0f / fmaxf(0.05f, 1.0f - A * sb_p);
            rps[pm - 1][idx] = fmaxf(0.0f, r_ss_p + rms_p + A * t0_p * tv_p * inv_dp);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. FUSED Warp-Level SWIR 215-Row Band-7/8 ESA CKD ISRF Convolution + Scaled Jw
//    Reads pre-reduced dR_dch4/dR_dh2o/dR_dco + R_p0/1/2 (zero sig_* reads!),
//    writes F_swir + cuBLAS-ready scaled Jw[p, 0..N_swir-1, 0..NX-1] & rw[p, 0..N_swir-1]!
// ----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_swir_convolve_fj_fused(
    int B, int N_swir, int N_tot, int N_hr, bool full_physics, bool final_pass,
    int n_cwl7, int n_cwl8, int n_dwl,
    float dwl_min, float dwl_max, float dwl_step, float wl_min, float dwl_hr,
    float dp_aod, float dp_alp, float dp_za, float swir_err_floor,
    const int* __restrict__ conv_flag,
    const float* __restrict__ b7_cwl, const float* __restrict__ b8_cwl,
    const float* __restrict__ sol_hr_dw,
    const float* __restrict__ b7_pk, const uint16_t* __restrict__ b7_u16,
    const float* __restrict__ b8_pk, const uint16_t* __restrict__ b8_u16,
    const DevPixel* __restrict__ px,
    const DevSwirRow* __restrict__ row_tbl,
    const float* __restrict__ x_cur,
    const float* __restrict__ wl_hr,
    const float* __restrict__ R_hr, const float* __restrict__ dR_dA,
    const float* __restrict__ dR_dch4, const float* __restrict__ dR_dh2o, const float* __restrict__ dR_dco,
    const float* __restrict__ R_p0, const float* __restrict__ R_p1, const float* __restrict__ R_p2,
    const float* __restrict__ R_swir, const float* __restrict__ sig_swir,
    const float* __restrict__ eof_swir, // [215, 2, N_swir] or nullptr
    float* __restrict__ F_swir_out,  // [B, N_swir]
    float* __restrict__ Jw_out,      // [B, N_tot, NX] (column-major [NX, N_tot] per pixel!)
    float* __restrict__ rw_out       // [B, N_tot]
) {
    int c = blockIdx.x;
    int p = blockIdx.y;
    if (c >= N_swir || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    int lane = threadIdx.x; // 0..31
    size_t pc = (size_t)p * N_swir + c;
    size_t pc_tot = (size_t)p * N_tot + c;
    float sg = sig_swir[pc];
    const DevPixel& P = px[p];
    int gx = P.gpx;
    const DevSwirRow& rg = row_tbl[gx];
    if (sg <= 0.0f || c >= rg.n_ch) {
        if (lane == 0) { F_swir_out[pc] = 0.0f; rw_out[pc_tot] = 0.0f; }
        if (lane < NX) Jw_out[pc_tot * NX + lane] = 0.0f;
        return;
    }

    int band = rg.ch_band[c];
    const float* x = x_cur + p * NX;
    float dl = (band == 7) ? x[17] : x[18];
    float w0 = rg.wl[c] + dl;

    const float* cwl = (band == 7) ? b7_cwl : b8_cwl;
    int nc = (band == 7) ? n_cwl7 : n_cwl8;
    const float* pk_arr = (band == 7) ? b7_pk : b8_pk;
    const uint16_t* u16_arr = (band == 7) ? b7_u16 : b8_u16;

    int ic = 0;
    while (ic + 1 < nc - 1 && cwl[ic + 1] < w0) ++ic;
    float tc = fminf(1.0f, fmaxf(0.0f, (w0 - cwl[ic]) / fmaxf(1e-6f, cwl[ic + 1] - cwl[ic])));
    float pk0 = pk_arr[gx * nc + ic] * (1.0f / 65535.0f);
    float pk1 = pk_arr[gx * nc + ic + 1] * (1.0f / 65535.0f);
    const uint16_t* r0 = u16_arr + ((size_t)gx * nc + ic) * n_dwl;
    const uint16_t* r1 = u16_arr + ((size_t)gx * nc + ic + 1) * n_dwl;

    int i_lo = max(0, (int)floorf((w0 + dwl_min - wl_min) / dwl_hr));
    int i_hi = min(N_hr - 1, (int)ceilf((w0 + dwl_max - wl_min) / dwl_hr));

    const float* Rp  = R_hr    + (size_t)p * N_hr;
    const float* dAp = dR_dA   + (size_t)p * N_hr;
    const float* dHp = dR_dh2o + (size_t)p * N_hr;
    const float* dOp = dR_dco  + (size_t)p * N_hr;
    const float* P0  = full_physics ? (R_p0 + (size_t)p * N_hr) : nullptr;
    const float* P1  = full_physics ? (R_p1 + (size_t)p * N_hr) : nullptr;
    const float* P2  = full_physics ? (R_p2 + (size_t)p * N_hr) : nullptr;
    float inv_step = 1.0f / dwl_step;

    float acc_den = 0.0f, acc_den_d = 0.0f;
    float acc_R = 0.0f, acc_R_d = 0.0f;
    float acc_ch4[N_SWIR_LAY] = {0};
    float acc_h2o = 0.0f, acc_co = 0.0f;
    float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f;
    float acc_p0 = 0.0f, acc_p1 = 0.0f, acc_p2 = 0.0f;

    for (int i = i_lo + lane; i <= i_hi; i += 32) {
        float dw = wl_hr[i] - w0;
        if (dw < dwl_min || dw > dwl_max) continue;
        float u = (dw - dwl_min) * inv_step;
        int j0 = max(0, min(n_dwl - 2, (int)floorf(u)));
        float fu = u - j0;

        float v00 = r0[j0] * pk0, v01 = r0[j0 + 1] * pk0;
        float v10 = r1[j0] * pk1, v11 = r1[j0 + 1] * pk1;
        float ker = (1.0f - tc) * ((1.0f - fu) * v00 + fu * v01)
                  + tc * ((1.0f - fu) * v10 + fu * v11);
        float dker_dw0 = -inv_step * ((1.0f - tc) * (v01 - v00) + tc * (v11 - v10));

        float sw = sol_hr_dw[i];
        float wt = ker * sw;
        float wt_d = dker_dw0 * sw;
        float rv = Rp[i];

        acc_den   += wt;
        acc_den_d += wt_d;
        acc_R     += wt * rv;
        acc_R_d   += wt_d * rv;

        float da = wt * dAp[i];
        float us = (wl_hr[i] - 2345.0f) * 0.025f;
        acc_a0 += da;
        acc_a1 += da * us;
        acc_a2 += da * us * us;
        acc_h2o += wt * dHp[i];
        acc_co  += wt * dOp[i];

        #pragma unroll
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            acc_ch4[l] = fmaf(wt, dR_dch4[((size_t)p * N_SWIR_LAY + l) * N_hr + i], acc_ch4[l]);
        }
        if (full_physics) {
            acc_p0 = fmaf(wt, P0[i], acc_p0);
            acc_p1 = fmaf(wt, P1[i], acc_p1);
            acc_p2 = fmaf(wt, P2[i], acc_p2);
        }
    }

    float den    = warp_sum(acc_den);
    float den_d  = warp_sum(acc_den_d);
    float num_R  = warp_sum(acc_R);
    float num_Rd = warp_sum(acc_R_d);
    float j_ch4[N_SWIR_LAY];
    #pragma unroll
    for (int l = 0; l < N_SWIR_LAY; ++l) j_ch4[l] = warp_sum(acc_ch4[l]);
    float j_h2o = warp_sum(acc_h2o);
    float j_co  = warp_sum(acc_co);
    float j_a0  = warp_sum(acc_a0);
    float j_a1  = warp_sum(acc_a1);
    float j_a2  = warp_sum(acc_a2);
    float s0 = full_physics ? warp_sum(acc_p0) : 0.0f;
    float s1 = full_physics ? warp_sum(acc_p1) : 0.0f;
    float s2 = full_physics ? warp_sum(acc_p2) : 0.0f;

    if (lane == 0) {
        float inv_den = (den > 1e-30f) ? (1.0f / den) : 0.0f;
        float Fv_rt = num_R * inv_den;
        float e0 = 0.0f, e1 = 0.0f;
        float Fv = Fv_rt;
        float a_s0 = fmaxf(0.02f, x[14]);
        if (eof_swir) {
            e0 = eof_swir[((size_t)gx * K_EOF_CH4 + 0) * N_swir + c];
            e1 = eof_swir[((size_t)gx * K_EOF_CH4 + 1) * N_swir + c];
            Fv += a_s0 * (x[27] * e0 + x[28] * e1);
        }
        F_swir_out[pc] = Fv;

        float yv = R_swir[pc];
        float s_eff = sqrtf(sg * sg + (swir_err_floor * yv) * (swir_err_floor * yv));
        float w_s = S_SCALE / fmaxf(1e-12f, s_eff);
        float w_d = w_s * inv_den;
        rw_out[pc_tot] = (yv - Fv) * w_s;

        float* Jw = Jw_out + pc_tot * NX;
        #pragma unroll
        for (int l = 0; l < N_SWIR_LAY; ++l) Jw[l] = j_ch4[l] * w_d;
        Jw[12] = j_h2o * w_d;
        Jw[13] = j_co  * w_d;
        Jw[14] = j_a0  * w_d;
        Jw[15] = j_a1  * w_d;
        Jw[16] = j_a2  * w_d;
        float dF_dl = (num_Rd - Fv_rt * den_d) * w_d;
        Jw[17] = (band == 7) ? dF_dl : 0.0f;
        Jw[18] = (band == 8) ? dF_dl : 0.0f;
        if (full_physics) {
            Jw[19] = ((s0 * inv_den - Fv_rt) / dp_aod) * w_s;
            Jw[20] = ((s1 * inv_den - Fv_rt) / dp_alp) * w_s;
            Jw[21] = ((s2 * inv_den - Fv_rt) / dp_za)  * w_s;
        } else {
            Jw[19] = 0.0f; Jw[20] = 0.0f; Jw[21] = 0.0f;
        }
        #pragma unroll
        for (int k = 22; k < 27; ++k) Jw[k] = 0.0f;
        Jw[27] = eof_swir ? (a_s0 * e0 * w_s) : 0.0f;
        Jw[28] = eof_swir ? (a_s0 * e1 * w_s) : 0.0f;
        Jw[29] = 0.0f; Jw[30] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 5B. Ultra-Fast Pre-Composed Sparse OSS SWIR Convolution + Jacobian Builder!
//     Uses pre-baked normalized weights W_eff(dl) = W0 + dl*(W1 + dl*W2) over
//     only ~48 contiguous OSS nodes (vs 223 HR points + dynamic u16 ISRF)!
// ----------------------------------------------------------------------------
__global__ void k_swir_convolve_fj_oss(
    int B, int N_swir, int N_tot, int N_oss, bool full_physics, bool final_pass,
    float dp_aod, float dp_alp, float dp_za, float swir_err_floor,
    const int* __restrict__ conv_flag,
    const DevSwirOssCh* __restrict__ oss_ch,
    const float* __restrict__ oss_W0, const float* __restrict__ oss_W1, const float* __restrict__ oss_W2,
    const DevPixel* __restrict__ px,
    const DevSwirRow* __restrict__ row_tbl,
    const float* __restrict__ x_cur,
    const float* __restrict__ wl_oss,
    const float* __restrict__ R_hr, const float* __restrict__ dR_dA,
    const float* __restrict__ dR_dch4, const float* __restrict__ dR_dh2o, const float* __restrict__ dR_dco,
    const float* __restrict__ R_p0, const float* __restrict__ R_p1, const float* __restrict__ R_p2,
    const float* __restrict__ R_swir, const float* __restrict__ sig_swir,
    const float* __restrict__ eof_swir,
    float* __restrict__ F_swir_out,
    float* __restrict__ Jw_out,
    float* __restrict__ rw_out
) {
    int c = blockIdx.x;
    int p = blockIdx.y;
    if (c >= N_swir || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    int lane = threadIdx.x;
    size_t pc = (size_t)p * N_swir + c;
    size_t pc_tot = (size_t)p * N_tot + c;
    float sg = sig_swir[pc];
    const DevPixel& P = px[p];
    int gx = P.gpx;
    const DevSwirRow& rg = row_tbl[gx];
    const DevSwirOssCh ch = oss_ch[(size_t)gx * N_swir + c];
    if (sg <= 0.0f || c >= rg.n_ch || ch.o_cnt == 0) {
        if (lane == 0) { F_swir_out[pc] = 0.0f; rw_out[pc_tot] = 0.0f; }
        if (lane < NX) Jw_out[pc_tot * NX + lane] = 0.0f;
        return;
    }

    int band = rg.ch_band[c];
    const float* x = x_cur + p * NX;
    float dl = (band == 7) ? x[17] : x[18];

    const float* Rp  = R_hr    + (size_t)p * N_oss;
    const float* dAp = dR_dA   + (size_t)p * N_oss;
    const float* dHp = dR_dh2o + (size_t)p * N_oss;
    const float* dOp = dR_dco  + (size_t)p * N_oss;
    const float* P0  = full_physics ? (R_p0 + (size_t)p * N_oss) : nullptr;
    const float* P1  = full_physics ? (R_p1 + (size_t)p * N_oss) : nullptr;
    const float* P2  = full_physics ? (R_p2 + (size_t)p * N_oss) : nullptr;

    const float* w0p = oss_W0 + ch.offset;
    const float* w1p = oss_W1 + ch.offset;
    const float* w2p = oss_W2 + ch.offset;
    int o_lo = (int)ch.o_lo;
    int o_cnt = (int)ch.o_cnt;

    float acc_R = 0.0f, acc_Rd = 0.0f;
    float acc_ch4[N_SWIR_LAY] = {0};
    float acc_h2o = 0.0f, acc_co = 0.0f;
    float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f;
    float acc_p0 = 0.0f, acc_p1 = 0.0f, acc_p2 = 0.0f;

    for (int k = lane; k < o_cnt; k += 32) {
        int o = o_lo + k;
        float w0 = w0p[k], w1 = w1p[k], w2 = w2p[k];
        float wt   = fmaf(dl, fmaf(dl, w2, w1), w0);
        float wt_d = fmaf(2.0f * dl, w2, w1);
        float rv   = Rp[o];

        acc_R  = fmaf(wt, rv, acc_R);
        acc_Rd = fmaf(wt_d, rv, acc_Rd);

        float da = wt * dAp[o];
        float us = (wl_oss[o] - 2345.0f) * 0.025f;
        acc_a0 += da;
        acc_a1 = fmaf(da, us, acc_a1);
        acc_a2 = fmaf(da, us * us, acc_a2);
        acc_h2o = fmaf(wt, dHp[o], acc_h2o);
        acc_co  = fmaf(wt, dOp[o], acc_co);

        #pragma unroll
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            acc_ch4[l] = fmaf(wt, dR_dch4[((size_t)p * N_SWIR_LAY + l) * N_oss + o], acc_ch4[l]);
        }
        if (full_physics) {
            acc_p0 = fmaf(wt, P0[o], acc_p0);
            acc_p1 = fmaf(wt, P1[o], acc_p1);
            acc_p2 = fmaf(wt, P2[o], acc_p2);
        }
    }

    float Fv   = warp_sum(acc_R);
    float dFdl = warp_sum(acc_Rd);
    float j_ch4[N_SWIR_LAY];
    #pragma unroll
    for (int l = 0; l < N_SWIR_LAY; ++l) j_ch4[l] = warp_sum(acc_ch4[l]);
    float j_h2o = warp_sum(acc_h2o);
    float j_co  = warp_sum(acc_co);
    float j_a0  = warp_sum(acc_a0);
    float j_a1  = warp_sum(acc_a1);
    float j_a2  = warp_sum(acc_a2);
    float s0 = full_physics ? warp_sum(acc_p0) : 0.0f;
    float s1 = full_physics ? warp_sum(acc_p1) : 0.0f;
    float s2 = full_physics ? warp_sum(acc_p2) : 0.0f;

    if (lane == 0) {
        float Fv_rt = Fv;
        float e0 = 0.0f, e1 = 0.0f;
        float a_s0 = fmaxf(0.02f, x[14]);
        if (eof_swir) {
            e0 = eof_swir[((size_t)gx * K_EOF_CH4 + 0) * N_swir + c];
            e1 = eof_swir[((size_t)gx * K_EOF_CH4 + 1) * N_swir + c];
            Fv += a_s0 * (x[27] * e0 + x[28] * e1);
        }
        F_swir_out[pc] = Fv;
        float yv = R_swir[pc];
        float s_eff = sqrtf(sg * sg + (swir_err_floor * yv) * (swir_err_floor * yv));
        float w_s = S_SCALE / fmaxf(1e-12f, s_eff);
        rw_out[pc_tot] = (yv - Fv) * w_s;

        float* Jw = Jw_out + pc_tot * NX;
        #pragma unroll
        for (int l = 0; l < N_SWIR_LAY; ++l) Jw[l] = j_ch4[l] * w_s;
        Jw[12] = j_h2o * w_s;
        Jw[13] = j_co  * w_s;
        Jw[14] = j_a0  * w_s;
        Jw[15] = j_a1  * w_s;
        Jw[16] = j_a2  * w_s;
        Jw[17] = (band == 7) ? (dFdl * w_s) : 0.0f;
        Jw[18] = (band == 8) ? (dFdl * w_s) : 0.0f;
        if (full_physics) {
            Jw[19] = ((s0 - Fv_rt) / dp_aod) * w_s;
            Jw[20] = ((s1 - Fv_rt) / dp_alp) * w_s;
            Jw[21] = ((s2 - Fv_rt) / dp_za)  * w_s;
        } else {
            Jw[19] = 0.0f; Jw[20] = 0.0f; Jw[21] = 0.0f;
        }
        #pragma unroll
        for (int k = 22; k < 27; ++k) Jw[k] = 0.0f;
        Jw[27] = eof_swir ? (a_s0 * e0 * w_s) : 0.0f;
        Jw[28] = eof_swir ? (a_s0 * e1 * w_s) : 0.0f;
        Jw[29] = 0.0f; Jw[30] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 6. NIR Band-6 O2-A Forward + Aerosol/Albedo/Shift/SIF Jacobians (1821 HR)
// ----------------------------------------------------------------------------
__global__ void k_nir_tau_and_features(
    int B, int N_hr_nir,
    const DevPixel* __restrict__ px,
    const float* __restrict__ x_cur,
    const float* __restrict__ sig_o2,
    const float* __restrict__ ray_sig, const float* __restrict__ cia_a0,
    const float* __restrict__ cia_a1, const float* __restrict__ cia_a2,
    float* __restrict__ tau_o2_out,  // [B, 12, N_hr_nir]
    float* __restrict__ u2_nir_out   // [B, N_hr_nir, 2]
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * N_hr_nir) return;
    int p = (int)(idx / N_hr_nir);
    int w = (int)(idx % N_hr_nir);

    const DevPixel& P = px[p];
    float half_M = 0.5f * P.M_geom;
    float a0 = cia_a0[w], a1 = cia_a1[w], a2 = cia_a2[w];
    float tau_ab = 0.0f, tau_bl = 0.0f;

    #pragma unroll
    for (int l = 0; l < N_SWIR_LAY; ++l) {
        size_t o = ((size_t)p * N_SWIR_LAY + l) * N_hr_nir + w;
        float no2_col = 0.20946f * P.dry_air[l] * MOLM2_TO_MOLCM2;
        float dz_cm = fmaxf(1e4f, P.dz_km[l] * 1e5f);
        float no2_s = (no2_col / dz_cm) * 1e-20f;
        float tc = P.T_lay[l] - 273.15f;
        float scia = fmaxf(0.0f, a0 + tc * (a1 + tc * a2));
        float tg = no2_col * fmaxf(0.0f, sig_o2[o]) + scia * no2_s * no2_s * dz_cm;
        tau_o2_out[o] = tg;
        if (l < 6) tau_ab += tg; else tau_bl += tg;
    }
    u2_nir_out[idx * 2 + 0] = expf(-fminf(50.0f, half_M * tau_ab));
    u2_nir_out[idx * 2 + 1] = expf(-fminf(50.0f, half_M * tau_bl));
}

__global__ void k_nir_ad_anchors_4x(
    int B, int N_hr_nir, bool final_pass, float dp_aod, float dp_alp, float dp_za,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const DevIterAer* __restrict__ iter_aer,
    const float* __restrict__ x_cur,
    const int* __restrict__ anc_wl,
    const float* __restrict__ ray_sig, const float* __restrict__ ray_b2,
    const float* __restrict__ tau_o2,
    float* __restrict__ anc_vals_all // [4, B, N_ANC_NIR, 4]
) {
    int a = blockIdx.x, p = blockIdx.y, pm = blockIdx.z;
    if (a >= rt_core::N_ANC_NIR || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const DevIterAer& IA = iter_aer[p];
    const float* x = x_cur + p * NX;
    int w = anc_wl[p * rt_core::N_ANC_NIR + a];

    float alpha  = fminf(5.48f, fmaxf(2.52f, x[20] + ((pm == 2) ? dp_alp : 0.0f)));
    rt_core::MieOptics mie = rt_core::eval_junge_mie(alpha);
    float aod_nir = IA.aod_nir[pm];
    const float* w_aer = (pm == 3) ? IA.w_aer_pz : IA.w_aer0;

    __shared__ float tg[N_SWIR_LAY], tr[N_SWIR_LAY], ta[N_SWIR_LAY];
    if (threadIdx.x == 0) {
        float rs = ray_sig[w];
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            tg[l] = tau_o2[((size_t)p * N_SWIR_LAY + l) * N_hr_nir + w];
            tr[l] = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
            ta[l] = aod_nir * w_aer[l];
        }
    }
    __syncthreads();

    rt_core::AnchorRT res;
    rt_core::solve_12lay_ad_anchor(tg, tr, ta, mie.ssa_nir, mie.chi_nir, ray_b2[w],
                                   P.mu0, P.muv, P.raa_rad, res, IA.nir_modes);
    if (threadIdx.x == 0) {
        float* dst = anc_vals_all + (((size_t)pm * B + p) * rt_core::N_ANC_NIR + a) * 4;
        dst[0] = res.R_ms; dst[1] = res.T_d_diff; dst[2] = res.T_u_diff; dst[3] = res.s_bar;
    }
}

// 3-Stokes Vector [I, Q, U] Adding-Doubling anchors for NIR Band-6 O2-A (grid: (N_ANC_NIR, B, 4), block: 128)
__global__ void k_nir_ad_anchors_4x_vec3(
    int B, int N_hr_nir, bool final_pass, float dp_aod, float dp_alp, float dp_za,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const DevIterAer* __restrict__ iter_aer,
    const float* __restrict__ x_cur,
    const int* __restrict__ anc_wl,
    const float* __restrict__ ray_sig, const float* __restrict__ ray_b2,
    const float* __restrict__ tau_o2,
    float* __restrict__ anc_vals_all
) {
    int a = blockIdx.x, p = blockIdx.y, pm = blockIdx.z;
    if (a >= rt_core::N_ANC_NIR || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const DevIterAer& IA = iter_aer[p];
    const float* x = x_cur + p * NX;
    int w = anc_wl[p * rt_core::N_ANC_NIR + a];

    float alpha = fminf(5.48f, fmaxf(2.52f, x[20] + ((pm == 2) ? dp_alp : 0.0f)));
    rt_vec3::MieOpticsVec3 mie = rt_vec3::eval_junge_mie_vec3(alpha);
    float aod_nir = IA.aod_nir[pm];
    const float* w_aer = (pm == 3) ? IA.w_aer_pz : IA.w_aer0;

    __shared__ float tg[N_SWIR_LAY], tr[N_SWIR_LAY], ta[N_SWIR_LAY];
    if (threadIdx.x == 0) {
        float rs = ray_sig[w];
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            tg[l] = tau_o2[((size_t)p * N_SWIR_LAY + l) * N_hr_nir + w];
            tr[l] = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
            ta[l] = aod_nir * w_aer[l];
        }
    }
    __syncthreads();

    rt_core::AnchorRT res;
    rt_vec3::solve_12lay_ad_anchor_vec3(tg, tr, ta, mie.ssa_nir, mie.chi_nir,
                                        mie.a2_nir, mie.a3_nir, mie.b1_nir, ray_b2[w],
                                        P.mu0, P.muv, P.raa_rad, res, IA.nir_modes);
    if (threadIdx.x == 0) {
        float* dst = anc_vals_all + (((size_t)pm * B + p) * rt_core::N_ANC_NIR + a) * 4;
        dst[0] = res.R_ms; dst[1] = res.T_d_diff; dst[2] = res.T_u_diff; dst[3] = res.s_bar;
    }
}

// FUSED 4-Mode NIR High-Res Eval (nominal + 3 aerosol perturbations in ONE kernel, DevIterAer hoisted!)
__global__ void k_nir_hr_eval_fused(
    int B, int N_hr_nir, bool final_pass,
    const int* __restrict__ conv_flag,
    const DevPixel* __restrict__ px,
    const DevIterAer* __restrict__ iter_aer,
    const float* __restrict__ x_cur,
    const float* __restrict__ wl_hr_nir,
    const float* __restrict__ ray_sig, const float* __restrict__ ray_b2,
    const float* __restrict__ tau_o2,
    const float* __restrict__ anc_pts, const float* __restrict__ rbf_w_all, // [4, B, 16, 4]
    float* __restrict__ R_hr_out,
    float* __restrict__ dR_dAF_out, // [B, N_hr_nir, 2]
    float* __restrict__ R_p0_out,
    float* __restrict__ R_p1_out,
    float* __restrict__ R_p2_out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * N_hr_nir) return;
    int p = (int)(idx / N_hr_nir);
    int w = (int)(idx % N_hr_nir);
    if (!final_pass && conv_flag[p]) return;

    const DevPixel& P = px[p];
    const DevIterAer& IA = iter_aer[p];
    const float* x = x_cur + p * NX;

    float aod0  = IA.aod_nir[0];
    float ssa0  = IA.ssa_nir[0];
    float pmie0 = IA.p_mie_nir[0];
    float rs = ray_sig[w];
    float p_ray = 1.0f + ray_b2[w] * (1.5f * P.cos_sc * P.cos_sc - 0.5f);
    float M = P.M_geom, half_M = 0.5f * M;
    float pref = 0.25f / (P.mu0 + P.muv);

    float tg_arr[N_SWIR_LAY];
    float tau_ab_gas = 0.0f, tau_bl_gas = 0.0f, tau_tot = 0.0f, R_ss = 0.0f;
    #pragma unroll
    for (int l = 0; l < N_SWIR_LAY; ++l) {
        float tg = tau_o2[((size_t)p * N_SWIR_LAY + l) * N_hr_nir + w];
        tg_arr[l] = tg;
        float tr = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
        float ta = aod0 * IA.w_aer0[l];
        float tt = tg + tr + ta;
        float t_sca_ph = tr * p_ray + (ssa0 * ta) * pmie0;
        float mdt = M * tt;
        float g_val = (mdt > 1e-3f) ? (-expm1f(-mdt) / mdt) : (1.0f - 0.5f * mdt + (1.0f / 6.0f) * mdt * mdt);
        R_ss += pref * t_sca_ph * expf(-fminf(80.0f, M * tau_tot)) * M * g_val;
        if (l < 6) tau_ab_gas += tg; else tau_bl_gas += tg;
        tau_tot += tt;
    }

    float u0 = expf(-fminf(50.0f, half_M * tau_ab_gas));
    float u1 = expf(-fminf(50.0f, half_M * tau_bl_gas));
    const float* pts = anc_pts + (size_t)p * rt_core::N_ANC_NIR * 2;
    const float* w_nom = rbf_w_all + (size_t)p * rt_core::N_ANC_NIR * 4;
    float phi_arr[rt_core::N_ANC_NIR];
    float R_ms = 0.0f, T_d = 0.0f, T_u = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int a = 0; a < rt_core::N_ANC_NIR; ++a) {
        float d0 = u0 - pts[a * 2 + 0], d1 = u1 - pts[a * 2 + 1];
        float phi = sqrtf(d0 * d0 + d1 * d1 + 0.04f);
        phi_arr[a] = phi;
        R_ms = fmaf(w_nom[a * 4 + 0], phi, R_ms);
        T_d  = fmaf(w_nom[a * 4 + 1], phi, T_d);
        T_u  = fmaf(w_nom[a * 4 + 2], phi, T_u);
        sb   = fmaf(w_nom[a * 4 + 3], phi, sb);
    }
    sb = fminf(0.95f, fmaxf(0.0f, sb));

    float un = (wl_hr_nir[w] - 764.0f) * (1.0f / 6.0f);
    float A = fminf(0.98f, fmaxf(0.001f, x[22] + un * (x[23] + un * x[26])));
    float e0 = expf(-fminf(80.0f, tau_tot / P.mu0));
    float ev = expf(-fminf(80.0f, tau_tot / P.muv));
    float T0 = fmaxf(0.0f, e0 + T_d);
    float Tv = fmaxf(0.0f, ev + T_u);
    float inv_D = 1.0f / fmaxf(0.05f, 1.0f - A * sb);
    float R_fl = x[25] * Tv * inv_D;
    R_hr_out[idx] = fmaxf(0.0f, R_ss + R_ms + A * T0 * Tv * inv_D + R_fl);
    dR_dAF_out[idx * 2 + 0] = T0 * Tv * inv_D * inv_D;
    dR_dAF_out[idx * 2 + 1] = Tv * inv_D;

    float* rps[3] = {R_p0_out, R_p1_out, R_p2_out};
    for (int pm = 1; pm <= 3; ++pm) {
        float aod_p  = IA.aod_nir[pm];
        float ssa_p  = IA.ssa_nir[pm];
        float pmie_p = IA.p_mie_nir[pm];
        const float* wa = (pm == 3) ? IA.w_aer_pz : IA.w_aer0;
        float tt_tot = 0.0f, r_ss_p = 0.0f;
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            float tr = P.dry_air[l] * MOLM2_TO_MOLCM2 * rs;
            float ta = aod_p * wa[l];
            float tt = tg_arr[l] + tr + ta;
            float t_sca_ph = tr * p_ray + (ssa_p * ta) * pmie_p;
            float mdt = M * tt;
            float g_val = (mdt > 1e-3f) ? (-expm1f(-mdt) / mdt) : (1.0f - 0.5f * mdt + (1.0f / 6.0f) * mdt * mdt);
            r_ss_p += pref * t_sca_ph * expf(-fminf(80.0f, M * tt_tot)) * M * g_val;
            tt_tot += tt;
        }
        const float* wp = rbf_w_all + ((size_t)pm * B + p) * rt_core::N_ANC_NIR * 4;
        float rms_p = 0.0f, td_p = 0.0f, tu_p = 0.0f, sb_p = 0.0f;
        for (int a = 0; a < rt_core::N_ANC_NIR; ++a) {
            float ph_a = phi_arr[a];
            rms_p = fmaf(wp[a * 4 + 0], ph_a, rms_p);
            td_p  = fmaf(wp[a * 4 + 1], ph_a, td_p);
            tu_p  = fmaf(wp[a * 4 + 2], ph_a, tu_p);
            sb_p  = fmaf(wp[a * 4 + 3], ph_a, sb_p);
        }
        sb_p = fminf(0.95f, fmaxf(0.0f, sb_p));
        float t0_p = fmaxf(0.0f, expf(-fminf(80.0f, tt_tot / P.mu0)) + td_p);
        float tv_p = fmaxf(0.0f, expf(-fminf(80.0f, tt_tot / P.muv)) + tu_p);
        float inv_dp = 1.0f / fmaxf(0.05f, 1.0f - A * sb_p);
        rps[pm - 1][idx] = fmaxf(0.0f, r_ss_p + rms_p + A * t0_p * tv_p * inv_dp + x[25] * tv_p * inv_dp);
    }
}

// NIR Band-6 448-row ESA CKD ISRF Convolution -> F_nir + cuBLAS-ready Jw[p, N_swir+m, 0..NX-1] & rw!
__global__ void k_nir_convolve_fj(
    int B, int N_swir, int N_nir, int N_tot, int N_hr_nir, bool final_pass,
    int n_cwl, int n_dwl, float dwl_min, float dwl_max, float dwl_step,
    const int* __restrict__ conv_flag,
    const float* __restrict__ cwl, const float* __restrict__ sol_hr_dw,
    const float* __restrict__ pk_arr, const uint16_t* __restrict__ u16_arr,
    const float* __restrict__ wl_hr_nir, const DevNirRow* __restrict__ nir_row_tbl,
    const DevPixel* __restrict__ px, const float* __restrict__ x_cur,
    const float* __restrict__ R_nom, const float* __restrict__ dR_dAF,
    const float* __restrict__ R_p0, const float* __restrict__ R_p1, const float* __restrict__ R_p2,
    float d0, float d1, float d2,
    const float* __restrict__ R_nir, const float* __restrict__ sig_nir,
    const float* __restrict__ eof_nir, // [448, 2, N_nir] or nullptr
    float* __restrict__ F_nir_out,
    float* __restrict__ Jw_out, // [B, N_tot, NX]
    float* __restrict__ rw_out  // [B, N_tot]
) {
    int m = blockIdx.x, p = blockIdx.y;
    if (m >= N_nir || p >= B) return;
    if (!final_pass && conv_flag[p]) return;

    size_t pm = (size_t)p * N_nir + m;
    size_t pc_tot = (size_t)p * N_tot + (N_swir + m);
    int lane = threadIdx.x;
    float sg = sig_nir[pm];
    int gx = max(0, min(446, px[p].bd6_gpx));
    const DevNirRow& nrg = nir_row_tbl[gx];
    if (sg <= 0.0f || m >= nrg.n_ch) {
        if (lane == 0) { F_nir_out[pm] = 0.0f; rw_out[pc_tot] = 0.0f; }
        if (lane < NX) Jw_out[pc_tot * NX + lane] = 0.0f;
        return;
    }

    const float* x = x_cur + p * NX;
    float w0 = 0.5f * (nrg.wl[m] + nir_row_tbl[gx + 1].wl[m]) + x[24];

    int ic = 0;
    while (ic + 1 < n_cwl - 1 && cwl[ic + 1] < w0) ++ic;
    float tc = fminf(1.0f, fmaxf(0.0f, (w0 - cwl[ic]) / fmaxf(1e-6f, cwl[ic + 1] - cwl[ic])));
    float pk0 = pk_arr[gx * n_cwl + ic] * (1.0f / 65535.0f);
    float pk1 = pk_arr[gx * n_cwl + ic + 1] * (1.0f / 65535.0f);
    const uint16_t* r0 = u16_arr + ((size_t)gx * n_cwl + ic) * n_dwl;
    const uint16_t* r1 = u16_arr + ((size_t)gx * n_cwl + ic + 1) * n_dwl;
    float inv_step = 1.0f / dwl_step;

    int lo = 0, hi = N_hr_nir - 1;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (wl_hr_nir[mid] < w0 + dwl_min) lo = mid + 1; else hi = mid; }
    int i_lo = lo;
    lo = i_lo; hi = N_hr_nir - 1;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (wl_hr_nir[mid] > w0 + dwl_max) hi = mid - 1; else lo = mid; }
    int i_hi = hi;

    const float* Rn = R_nom + (size_t)p * N_hr_nir;
    const float* dAF = dR_dAF + (size_t)p * N_hr_nir * 2;
    const float* P0 = R_p0 + (size_t)p * N_hr_nir;
    const float* P1 = R_p1 + (size_t)p * N_hr_nir;
    const float* P2 = R_p2 + (size_t)p * N_hr_nir;

    float den = 0.0f, den_d = 0.0f, sR = 0.0f, sRd = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sfs = 0.0f;

    for (int i = i_lo + lane; i <= i_hi; i += 32) {
        float dw = wl_hr_nir[i] - w0;
        if (dw < dwl_min || dw > dwl_max) continue;
        float u = (dw - dwl_min) * inv_step;
        int j0 = max(0, min(n_dwl - 2, (int)floorf(u)));
        float fu = u - j0;
        float v00 = r0[j0] * pk0, v01 = r0[j0 + 1] * pk0;
        float v10 = r1[j0] * pk1, v11 = r1[j0 + 1] * pk1;
        float ker = (1.0f - tc) * ((1.0f - fu) * v00 + fu * v01) + tc * ((1.0f - fu) * v10 + fu * v11);
        float dker = -inv_step * ((1.0f - tc) * (v01 - v00) + tc * (v11 - v10));
        float sw = sol_hr_dw[i];
        float wt = ker * sw, wtd = dker * sw;
        float rv = Rn[i];
        den += wt; den_d += wtd; sR += wt * rv; sRd += wtd * rv;
        s0 += wt * P0[i]; s1 += wt * P1[i]; s2 += wt * P2[i];
        float un = (wl_hr_nir[i] - 764.0f) * (1.0f / 6.0f);
        float da = wt * dAF[i * 2 + 0];
        sa0 += da; sa1 += da * un; sa2 += da * un * un;
        sfs += wt * dAF[i * 2 + 1];
    }
    den = warp_sum(den); den_d = warp_sum(den_d); sR = warp_sum(sR); sRd = warp_sum(sRd);
    s0 = warp_sum(s0); s1 = warp_sum(s1); s2 = warp_sum(s2);
    sa0 = warp_sum(sa0); sa1 = warp_sum(sa1); sa2 = warp_sum(sa2); sfs = warp_sum(sfs);

    if (lane == 0) {
        float inv_d = (den > 1e-30f) ? (1.0f / den) : 0.0f;
        float Fv_rt = sR * inv_d;
        float e0 = 0.0f, e1 = 0.0f;
        float Fv = Fv_rt;
        float a_n0 = fmaxf(0.02f, x[22]);
        if (eof_nir) {
            e0 = eof_nir[((size_t)gx * K_EOF_CH4 + 0) * N_nir + m];
            e1 = eof_nir[((size_t)gx * K_EOF_CH4 + 1) * N_nir + m];
            Fv += a_n0 * (x[29] * e0 + x[30] * e1);
        }
        F_nir_out[pm] = Fv;

        float w_s = S_SCALE / fmaxf(1e-12f, sg);
        float w_d = w_s * inv_d;
        rw_out[pc_tot] = (R_nir[pm] - Fv) * w_s;

        float* Jw = Jw_out + pc_tot * NX;
        #pragma unroll
        for (int k = 0; k < 19; ++k) Jw[k] = 0.0f;
        Jw[19] = ((s0 * inv_d - Fv_rt) / d0) * w_s;
        Jw[20] = ((s1 * inv_d - Fv_rt) / d1) * w_s;
        Jw[21] = ((s2 * inv_d - Fv_rt) / d2) * w_s;
        Jw[22] = sa0 * w_d;
        Jw[23] = sa1 * w_d;
        Jw[24] = (sRd - Fv_rt * den_d) * w_d;
        Jw[25] = sfs * w_d;
        Jw[26] = sa2 * w_d;
        Jw[27] = 0.0f; Jw[28] = 0.0f;
        Jw[29] = eof_nir ? (a_n0 * e0 * w_s) : 0.0f;
        Jw[30] = eof_nir ? (a_n0 * e1 * w_s) : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 7. Coupled 27x27 Tikhonov-Rodgers LM Normal Equations + df64 Cholesky Step
//    (ZERO FP64 SASS instructions — Dekker-Knuth double-float 48-bit precision!)
//    Reads H_fp32 = Jw*Jw^T & g_fp32 = Jw*rw precomputed by cublasSgemmStridedBatched!
// ----------------------------------------------------------------------------
__global__ void k_lm_step_and_metrics(
    int B, int N_swir, int N_nir, bool full_physics, bool fix_l2_aer, bool has_eof, bool final_pass, int iter_idx,
    float tikhonov_gamma, float swir_err_floor,
    const DevPixel* __restrict__ px,
    const float* __restrict__ R_swir, const float* __restrict__ sig_swir, const float* __restrict__ F_swir,
    const float* __restrict__ R_nir,  const float* __restrict__ sig_nir,  const float* __restrict__ F_nir,
    const float* __restrict__ H_fp32, const float* __restrict__ g_fp32,
    float* __restrict__ x_cur, const float* __restrict__ x_pri,
    float* __restrict__ x_best, float* __restrict__ cost_best,
    float* __restrict__ lm_lam, int* __restrict__ conv_flag, int* __restrict__ n_iter_out,
    float* __restrict__ out_metrics // [B, 28]: xch4_prec, chi2_s, chi2_n, rms_s, rms_n, dfs_ch4, dfs_aer, col_ak[12]
) {
    int p = blockIdx.x;
    if (p >= B) return;
    int tid = threadIdx.x;
    if (!final_pass && conv_flag[p]) return;

    const float* yS = R_swir + (size_t)p * N_swir;
    const float* sS = sig_swir + (size_t)p * N_swir;
    const float* fS = F_swir + (size_t)p * N_swir;
    const float* yN = full_physics ? (R_nir + (size_t)p * N_nir) : nullptr;
    const float* sN = full_physics ? (sig_nir + (size_t)p * N_nir) : nullptr;
    const float* fN = full_physics ? (F_nir + (size_t)p * N_nir) : nullptr;

    // Parallel 128-thread block reduction for SWIR & NIR chi2, cost, RMS, max(y) in df64!
    df64 lc2s(0.0f), lc2se(0.0f), lr2s(0.0f);
    float lrs_max = 1e-4f; int lns = 0;
    #pragma unroll 1
    for (int c = tid; c < N_swir; c += blockDim.x) {
        float sg = sS[c];
        if (sg <= 0.0f) continue;
        float dr = yS[c] - fS[c];
        float dr2 = dr * dr;
        float s2 = sg * sg;
        float fl = swir_err_floor * yS[c];
        float se2 = s2 + fl * fl;
        lc2s  = df64_add(lc2s,  df64(dr2 / s2));
        lc2se = df64_add(lc2se, df64(dr2 / se2));
        lr2s  = df64_add(lr2s,  df64(dr2));
        if (yS[c] > lrs_max) lrs_max = yS[c];
        lns++;
    }
    df64 lc2n(0.0f), lr2n(0.0f);
    float lrn_max = 1e-4f; int lnn = 0;
    if (full_physics) {
        #pragma unroll 1
        for (int m = tid; m < N_nir; m += blockDim.x) {
            float sg = sN[m];
            if (sg <= 0.0f) continue;
            float dr = yN[m] - fN[m];
            float dr2 = dr * dr;
            lc2n = df64_add(lc2n, df64(dr2 / (sg * sg)));
            lr2n = df64_add(lr2n, df64(dr2));
            if (yN[m] > lrn_max) lrn_max = yN[m];
            lnn++;
        }
    }

    __shared__ df64  sh_c2s[128], sh_c2se[128], sh_r2s[128], sh_c2n[128], sh_r2n[128];
    __shared__ float sh_rmx_s[128], sh_rmx_n[128];
    __shared__ int   sh_ns[128], sh_nn[128];
    sh_c2s[tid] = lc2s; sh_c2se[tid] = lc2se; sh_r2s[tid] = lr2s; sh_rmx_s[tid] = lrs_max; sh_ns[tid] = lns;
    sh_c2n[tid] = lc2n; sh_r2n[tid]  = lr2n;  sh_rmx_n[tid] = lrn_max; sh_nn[tid] = lnn;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            sh_c2s[tid]   = df64_add(sh_c2s[tid],  sh_c2s[tid + s]);
            sh_c2se[tid]  = df64_add(sh_c2se[tid], sh_c2se[tid + s]);
            sh_r2s[tid]   = df64_add(sh_r2s[tid],  sh_r2s[tid + s]);
            sh_rmx_s[tid] = fmaxf(sh_rmx_s[tid], sh_rmx_s[tid + s]);
            sh_ns[tid]   += sh_ns[tid + s];
            sh_c2n[tid]   = df64_add(sh_c2n[tid],  sh_c2n[tid + s]);
            sh_r2n[tid]   = df64_add(sh_r2n[tid],  sh_r2n[tid + s]);
            sh_rmx_n[tid] = fmaxf(sh_rmx_n[tid], sh_rmx_n[tid + s]);
            sh_nn[tid]   += sh_nn[tid + s];
        }
        __syncthreads();
    }

    __shared__ df64 H_sh[NX][NX];
    __shared__ df64 A_sh[NX][NX];
    __shared__ df64 S_sh[NX][NX];
    __shared__ df64 rhs_sh[NX];
    __shared__ float sh_met_out[4]; // c2s, c2n, r2s, r2n
    __shared__ bool  sh_skip;
    __shared__ bool  sh_chol_ok;

    // Parallel load of H_fp32 -> H_sh & A_sh (undoing S_SCALE^2 = 1e-6!)
    const float* Hp = H_fp32 + (size_t)p * NX * NX;
    const float* gp = g_fp32 + (size_t)p * NX;
    const df64 inv_s2_scale(1.0f / (S_SCALE * S_SCALE));
    #pragma unroll 1
    for (int ij = tid; ij < NX * NX; ij += blockDim.x) {
        int i = ij / NX, j = ij % NX;
        df64 v = df64_mul(df64(0.5f * (Hp[j * NX + i] + Hp[i * NX + j])), inv_s2_scale);
        H_sh[i][j] = v;
        A_sh[i][j] = v;
    }
    if (tid < NX) rhs_sh[tid] = df64_mul(df64(gp[tid]), inv_s2_scale);
    __syncthreads();

    if (tid == 0) {
        sh_skip = false;
        float c2s = df64_to_f32(sh_c2s[0]);
        float c2s_eff = df64_to_f32(sh_c2se[0]);
        float r2s = df64_to_f32(sh_r2s[0]);
        float rs_max = sh_rmx_s[0]; int ns = sh_ns[0];
        float c2n = df64_to_f32(sh_c2n[0]);
        float r2n = df64_to_f32(sh_r2n[0]);
        float rn_max = sh_rmx_n[0]; int nn = sh_nn[0];
        sh_met_out[0] = (ns > 0) ? (c2s / (float)ns) : 0.0f;
        sh_met_out[1] = (nn > 0) ? (c2n / (float)nn) : 0.0f;
        sh_met_out[2] = (ns > 0) ? (100.0f * sqrtf(r2s / (float)ns) / rs_max) : 0.0f;
        sh_met_out[3] = (nn > 0) ? (100.0f * sqrtf(r2n / (float)nn) / rn_max) : 0.0f;

        float* x = x_cur + p * NX;
        const float* xp = x_pri + p * NX;
        float* xb = x_best + p * NX;

        // 1. First-order Tikhonov smoothness on 12-layer CH4 scaling s[0..11]: gamma * L1^T L1
        df64 gam(tikhonov_gamma);
        df64 j_reg(0.0f);
        #pragma unroll 1
        for (int l = 0; l < N_SWIR_LAY - 1; ++l) {
            df64 ds = df64_sub(df64(x[l + 1] - x[l]), df64(xp[l + 1] - xp[l]));
            j_reg = df64_add(j_reg, df64_mul(gam, df64_mul(ds, ds)));
            A_sh[l][l]         = df64_add(A_sh[l][l], gam);
            A_sh[l + 1][l + 1] = df64_add(A_sh[l + 1][l + 1], gam);
            A_sh[l][l + 1]     = df64_sub(A_sh[l][l + 1], gam);
            A_sh[l + 1][l]     = df64_sub(A_sh[l + 1][l], gam);
            df64 gds = df64_mul(gam, ds);
            rhs_sh[l]     = df64_add(rhs_sh[l], gds);
            rhs_sh[l + 1] = df64_sub(rhs_sh[l + 1], gds);
        }
        #pragma unroll 1
        for (int l = 0; l < N_SWIR_LAY; ++l) {
            df64 p_w(0.25f);
            df64 d(x[l] - xp[l]);
            j_reg = df64_add(j_reg, df64_mul(p_w, df64_mul(d, d)));
            A_sh[l][l] = df64_add(A_sh[l][l], p_w);
            rhs_sh[l]  = df64_sub(rhs_sh[l], df64_mul(p_w, d));
        }

        // 2. Diagonal priors for non-CH4 parameters
        float inv_s2[NX];
        #pragma unroll 1
        for (int k = 0; k < NX; ++k) inv_s2[k] = 0.0f;
        inv_s2[12] = 1.0f / (5.0f * 5.0f);
        inv_s2[13] = 1.0f / (5.0f * 5.0f);
        inv_s2[14] = 1.0f;
        inv_s2[15] = 1.0f / (0.5f * 0.5f);
        inv_s2[16] = 1.0f / (0.25f * 0.25f);
        inv_s2[17] = 1.0f / (0.05f * 0.05f);
        inv_s2[18] = 1.0f / (0.05f * 0.05f);
        if (full_physics) {
            inv_s2[19] = fix_l2_aer ? 1.0e12f : 4.0f;
            inv_s2[20] = fix_l2_aer ? 1.0e12f : 400.0f;
            inv_s2[21] = fix_l2_aer ? 1.0e12f : 2000.0f;
            inv_s2[22] = 1.0f;
            inv_s2[23] = 1.0f / (0.5f * 0.5f);
            inv_s2[24] = 1.0f / (0.04f * 0.04f);
            inv_s2[25] = 1.0f / (0.005f * 0.005f);
            inv_s2[26] = 1.0f / (0.25f * 0.25f);
        } else {
            #pragma unroll 1
            for (int k = 19; k < 27; ++k) inv_s2[k] = 1.0e12f;
        }
        float eof_sw = has_eof ? (1.0f / (4.0f * 4.0f)) : 1.0e12f;
        float eof_nw = (has_eof && full_physics) ? (1.0f / (4.0f * 4.0f)) : 1.0e12f;
        inv_s2[27] = eof_sw; inv_s2[28] = eof_sw;
        inv_s2[29] = eof_nw; inv_s2[30] = eof_nw;
        #pragma unroll 1
        for (int k = 12; k < NX; ++k) {
            df64 d(x[k] - xp[k]);
            df64 w(inv_s2[k]);
            if ((k < 19) || (full_physics && k < 27) || (has_eof && k < 29) || (has_eof && full_physics && k >= 29)) {
                j_reg = df64_add(j_reg, df64_mul(w, df64_mul(d, d)));
            }
            A_sh[k][k] = df64_add(A_sh[k][k], w);
            rhs_sh[k]  = df64_sub(rhs_sh[k], df64_mul(w, d));
        }

        float total_cost = c2s_eff + c2n + df64_to_f32(j_reg);

        // Cost-checked Levenberg-Marquardt acceptance / rejection!
        if (!final_pass && iter_idx > 0 && total_cost > cost_best[p] * 1.0005f) {
            for (int k = 0; k < NX; ++k) x[k] = xb[k];
            lm_lam[p] = fminf(1.0e4f, lm_lam[p] * 6.0f);
            sh_skip = true;
        } else {
            if (!final_pass) {
                cost_best[p] = total_cost;
                for (int k = 0; k < NX; ++k) xb[k] = x[k];
            } else if (total_cost > cost_best[p] * 1.005f) {
                for (int k = 0; k < NX; ++k) x[k] = xb[k];
            }

            if (!final_pass) {
                df64 lam(lm_lam[p]);
                #pragma unroll 1
                for (int i = 0; i < N_SWIR_LAY; ++i) {
                    df64 dH(fabsf(H_sh[i][i].hi) + 1.0f);
                    A_sh[i][i] = df64_add(A_sh[i][i], df64_mul(lam, dH));
                }
                #pragma unroll 1
                for (int i = N_SWIR_LAY; i < NX; ++i) {
                    df64 dA(fabsf(A_sh[i][i].hi) + 1.0f);
                    A_sh[i][i] = df64_add(A_sh[i][i], df64_mul(lam, dA));
                }
            }
            sh_chol_ok = true;
        }
    }
    __syncthreads();
    if (sh_skip) return;

    // Parallel column-wise df64 Cholesky factorization A_sh = L L^T (ZERO FP64!)
    #pragma unroll 1
    for (int j = 0; j < NX; ++j) {
        if (tid == 0) {
            df64 s = A_sh[j][j];
            #pragma unroll 1
            for (int k = 0; k < j; ++k) s = df64_sub(s, df64_mul(A_sh[j][k], A_sh[j][k]));
            if (s.hi <= 1e-18f) { s = df64(1e-12f); sh_chol_ok = false; }
            A_sh[j][j] = df64_sqrt(s);
        }
        __syncthreads();
        if (tid > j && tid < NX) {
            int i = tid;
            df64 s = A_sh[i][j];
            #pragma unroll 1
            for (int k = 0; k < j; ++k) s = df64_sub(s, df64_mul(A_sh[i][k], A_sh[j][k]));
            A_sh[i][j] = df64_div(s, A_sh[j][j]);
        }
        __syncthreads();
    }

    const DevPixel& P = px[p];
    if (!final_pass) {
        if (tid == 0) {
            float* x = x_cur + p * NX;
            df64 yv[NX], dx_df[NX];
            #pragma unroll 1
            for (int i = 0; i < NX; ++i) {
                df64 s = rhs_sh[i];
                #pragma unroll 1
                for (int k = 0; k < i; ++k) s = df64_sub(s, df64_mul(A_sh[i][k], yv[k]));
                yv[i] = df64_div(s, A_sh[i][i]);
            }
            #pragma unroll 1
            for (int i = NX - 1; i >= 0; --i) {
                df64 s = yv[i];
                #pragma unroll 1
                for (int k = i + 1; k < NX; ++k) s = df64_sub(s, df64_mul(A_sh[k][i], dx_df[k]));
                dx_df[i] = df64_div(s, A_sh[i][i]);
            }
            float dx[NX];
            #pragma unroll 1
            for (int i = 0; i < NX; ++i) dx[i] = df64_to_f32(dx_df[i]);

            float max_ch4_step = 0.0f, d_ch4_col = 0.0f;
            #pragma unroll 1
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                float step = fmaxf(-0.25f, fminf(0.25f, dx[l]));
                float x_new = fminf(2.5f, fmaxf(0.15f, x[l] + step));
                float act = x_new - x[l];
                x[l] = x_new;
                max_ch4_step = fmaxf(max_ch4_step, fabsf(act));
                d_ch4_col += act * P.ch4_ap[l];
            }
            float d_xch4_ppb = fabsf(1.0e9f * d_ch4_col / fmaxf(1.0f, P.air_tot));

            x[12] = fminf(8.0f,  fmaxf(0.01f, x[12] + fmaxf(-0.5f, fminf(0.5f, dx[12]))));
            x[13] = fminf(10.0f, fmaxf(0.05f, x[13] + fmaxf(-0.5f, fminf(0.5f, dx[13]))));
            float d_aS0 = fmaxf(-0.15f, fminf(0.15f, dx[14]));
            x[14] = fminf(0.95f, fmaxf(0.005f, x[14] + d_aS0));
            x[15] = fminf(0.40f, fmaxf(-0.40f, x[15] + fmaxf(-0.10f, fminf(0.10f, dx[15]))));
            x[16] = fminf(0.30f, fmaxf(-0.30f, x[16] + fmaxf(-0.10f, fminf(0.10f, dx[16]))));
            x[17] = fminf(0.10f, fmaxf(-0.10f, x[17] + fmaxf(-0.02f, fminf(0.02f, dx[17]))));
            x[18] = fminf(0.10f, fmaxf(-0.10f, x[18] + fmaxf(-0.02f, fminf(0.02f, dx[18]))));

            float d_aod = 0.0f, d_alp = 0.0f, d_za = 0.0f, d_aN0 = 0.0f;
            if (full_physics) {
                d_aod = fmaxf(-0.5f, fminf(0.5f, dx[19]));
                d_alp = fmaxf(-0.3f, fminf(0.3f, dx[20]));
                d_za  = fmaxf(-1.0f, fminf(1.0f, dx[21]));
                d_aN0 = fmaxf(-0.15f, fminf(0.15f, dx[22]));
                x[19] = fminf(0.70f,  fmaxf(-5.50f, x[19] + d_aod));
                x[20] = fminf(5.45f,  fmaxf(2.55f,  x[20] + d_alp));
                x[21] = fminf(11.5f,  fmaxf(0.35f,  x[21] + d_za));
                x[22] = fminf(0.95f,  fmaxf(0.005f, x[22] + d_aN0));
                x[23] = fminf(0.40f,  fmaxf(-0.40f, x[23] + fmaxf(-0.10f, fminf(0.10f, dx[23]))));
                x[24] = fminf(0.08f,  fmaxf(-0.08f, x[24] + fmaxf(-0.02f, fminf(0.02f, dx[24]))));
                x[25] = fminf(0.05f,  fmaxf(0.0f,   x[25] + fmaxf(-0.008f, fminf(0.008f, dx[25]))));
                x[26] = fminf(0.30f,  fmaxf(-0.30f, x[26] + fmaxf(-0.10f, fminf(0.10f, dx[26]))));
            }
            if (has_eof) {
                for (int k = 27; k < 29; ++k) x[k] = fminf(12.0f, fmaxf(-12.0f, x[k] + fmaxf(-3.0f, fminf(3.0f, dx[k]))));
                if (full_physics) {
                    for (int k = 29; k < 31; ++k) x[k] = fminf(12.0f, fmaxf(-12.0f, x[k] + fmaxf(-3.0f, fminf(3.0f, dx[k]))));
                }
            }
            n_iter_out[p] += 1;
            lm_lam[p] = sh_chol_ok ? fmaxf(0.02f, lm_lam[p] * 0.35f) : fminf(100.0f, lm_lam[p] * 4.0f);
            float d_aod_lin = fabsf(d_aod) * expf(x[19]);
            bool aer_conv = (!full_physics) || (d_aod_lin < 0.002f && fabsf(d_alp) < 0.02f && fabsf(d_za) < 0.05f && fabsf(d_aN0) < 5e-4f);
            if (sh_chol_ok && n_iter_out[p] >= 3 && d_xch4_ppb < 0.35f && max_ch4_step < 3.5e-3f && fabsf(d_aS0) < 5e-4f && aer_conv) {
                conv_flag[p] = 1;
            }
        }
    } else {
        // Final pass: 27-way parallel df64 Cholesky back-substitution for S_sh = (L L^T)^{-1}!
        if (tid < NX) {
            int col = tid;
            df64 yv[NX], xv[NX];
            #pragma unroll 1
            for (int i = 0; i < NX; ++i) {
                df64 s((i == col) ? 1.0f : 0.0f);
                #pragma unroll 1
                for (int k = 0; k < i; ++k) s = df64_sub(s, df64_mul(A_sh[i][k], yv[k]));
                yv[i] = df64_div(s, A_sh[i][i]);
            }
            #pragma unroll 1
            for (int i = NX - 1; i >= 0; --i) {
                df64 s = yv[i];
                #pragma unroll 1
                for (int k = i + 1; k < NX; ++k) s = df64_sub(s, df64_mul(A_sh[k][i], xv[k]));
                xv[i] = df64_div(s, A_sh[i][i]);
            }
            #pragma unroll 1
            for (int i = 0; i < NX; ++i) S_sh[i][col] = xv[i];
        }
        __syncthreads();

        if (tid == 0) {
            float h_vec[N_SWIR_LAY];
            float inv_air = 1.0e9f / fmaxf(1.0f, P.air_tot);
            #pragma unroll 1
            for (int l = 0; l < N_SWIR_LAY; ++l) h_vec[l] = P.ch4_ap[l] * inv_air;
            df64 var_xch4(0.0f);
            #pragma unroll 1
            for (int i = 0; i < N_SWIR_LAY; ++i)
                #pragma unroll 1
                for (int j = 0; j < N_SWIR_LAY; ++j)
                    var_xch4 = df64_add(var_xch4, df64_mul(df64(h_vec[i] * h_vec[j]), S_sh[i][j]));
            float prec_ppb = sqrtf(fmaxf(0.0f, df64_to_f32(var_xch4)));

            float dfs_ch4 = 0.0f, dfs_aer = 0.0f;
            float col_ak[N_SWIR_LAY];
            #pragma unroll 1
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                df64 a_ll(0.0f);
                #pragma unroll 1
                for (int k = 0; k < NX; ++k) a_ll = df64_add(a_ll, df64_mul(S_sh[l][k], H_sh[k][l]));
                dfs_ch4 += df64_to_f32(a_ll);

                df64 num(0.0f);
                #pragma unroll 1
                for (int i = 0; i < N_SWIR_LAY; ++i) {
                    df64 a_il(0.0f);
                    #pragma unroll 1
                    for (int k = 0; k < NX; ++k) a_il = df64_add(a_il, df64_mul(S_sh[i][k], H_sh[k][l]));
                    num = df64_add(num, df64_mul(df64(P.ch4_ap[i]), a_il));
                }
                col_ak[l] = df64_to_f32(num) / fmaxf(1e-12f, P.ch4_ap[l]);
            }
            if (full_physics) {
                #pragma unroll 1
                for (int l = 19; l <= 21; ++l) {
                    df64 a_ll(0.0f);
                    #pragma unroll 1
                    for (int k = 0; k < NX; ++k) a_ll = df64_add(a_ll, df64_mul(S_sh[l][k], H_sh[k][l]));
                    dfs_aer += df64_to_f32(a_ll);
                }
            }

            float* om = out_metrics + p * 28;
            om[0] = prec_ppb;
            om[1] = sh_met_out[0];
            om[2] = sh_met_out[1];
            om[3] = sh_met_out[2];
            om[4] = sh_met_out[3];
            om[5] = dfs_ch4;
            om[6] = dfs_aer;
            for (int l = 0; l < N_SWIR_LAY; ++l) om[7 + l] = col_ak[l];
        }
    }
}

// ============================================================================
// Main CLI Driver
// ============================================================================
static void print_usage() {
    printf("Usage: methane-swath-gpu [options]\n"
           "  --bd7 PATH          L1B_RA_BD7 .nc file (required)\n"
           "  --bd8 PATH          L1B_RA_BD8 .nc file (required)\n"
           "  --ir-sir PATH       L1B_IR_SIR .nc file (required)\n"
           "  --bd6 PATH          L1B_RA_BD6 .nc file (enables full-physics NIR+SWIR mode)\n"
           "  --l2 PATH           Optional L2__CH4___ .nc file (validation & RemoTeC a priori)\n"
           "  --met PATH          Optional synoptic ECMWF/IFS .metbin file\n"
           "  --dem PATH          Optional ETOPO1 DEM binary (default: cache/global_dem_0p05deg.bin)\n"
           "  --swir-bundle PATH  Default: cache/swir_static_bundle.bin\n"
           "  --swir-isrf PATH    Default: cache/swir_isrf_215.bin\n"
           "  --o2a-bundle PATH   Default: cache/o2a_static_bundle.bin\n"
           "  --o2a-isrf PATH     Default: cache/band6_isrf_448.bin\n"
           "  --mode STR          full-physics (default if --bd6) | swir-only\n"
           "  --stokes INT        1 = scalar RT (default) | 3 = vector [I, Q, U] RT\n"
           "  --standalone-l1b    Ignore L2 cloud mask/prior/Ps (pure L1B+met; L2 used only for val)\n"
           "  --batch INT         Pixels per GPU batch (default: 64)\n"
           "  --max-iter INT      Max LM iterations (default: 7)\n"
           "  --gamma FLOAT       Tikhonov CH4 smoothness parameter (default: 8e4)\n"
           "  --swir-floor FLOAT  SWIR forward-model relative floor (default: 0.002)\n"
           "  --qa-min FLOAT      Min L2 qa_value (default: 0.5)\n"
           "  --max-pixels INT    Limit pixels for testing (default: 0 = all)\n"
           "  --stride INT        Pixel stride (default: 1)\n"
           "  --lat-min/max FLOAT Latitude box filter\n"
           "  --lon-min/max FLOAT Longitude box filter\n"
           "  --out PATH          Binary .ch4out output path\n"
           "  --out-nc PATH       CF-1.8 NetCDF4 output path\n"
           "  --dump-spec PATH    Dump pixel 0 SWIR+NIR measured vs modeled spectra CSV\n");
}

int main(int argc, char** argv) {
    std::string bd7_path, bd8_path, ir_sir_path, bd6_path, l2_path, met_path;
    std::string dem_path = "cache/global_dem_0p05deg.bin";
    std::string swir_bun_p = "";
    std::string swir_isrf_p = "cache/swir_isrf_215.bin";
    std::string swir_oss_lift_p = "cache/swir_oss_lift.bin";
    std::string o2a_bun_p = "";
    std::string o2a_isrf_p = "cache/band6_isrf_448.bin";
    std::string eof_path = "", dump_res_path = "";
    int eof_mode = -1; // -1 = auto, 0 = off, 1 = on
    std::string mode_str = "auto", out_bin = "out/orbit_ch4.ch4out", out_nc, dump_spec;
    int batch_sz = 0, max_iter = 7, max_pixels = 0, stride = 1, stokes = 1;
    int oss_mode = -1; // -1 = auto, 0 = LBL, 1 = OSS
    bool fix_l2_aer = false, standalone_l1b = false;
    float qa_min = 0.5f, gamma_tik = 4.0e4f, swir_floor = 0.002f;
    float lat_min = -90.0f, lat_max = 90.0f, lon_min = -180.0f, lon_max = 180.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--bd7") bd7_path = nxt();
        else if (a == "--bd8") bd8_path = nxt();
        else if (a == "--ir-sir") ir_sir_path = nxt();
        else if (a == "--bd6") bd6_path = nxt();
        else if (a == "--l2") l2_path = nxt();
        else if (a == "--met") met_path = nxt();
        else if (a == "--dem") dem_path = nxt();
        else if (a == "--swir-bundle") swir_bun_p = nxt();
        else if (a == "--swir-isrf") swir_isrf_p = nxt();
        else if (a == "--o2a-bundle") o2a_bun_p = nxt();
        else if (a == "--o2a-isrf") o2a_isrf_p = nxt();
        else if (a == "--mode") mode_str = nxt();
        else if (a == "--stokes") stokes = atoi(nxt().c_str());
        else if (a == "--batch") batch_sz = atoi(nxt().c_str());
        else if (a == "--max-iter") max_iter = atoi(nxt().c_str());
        else if (a == "--gamma") gamma_tik = (float)atof(nxt().c_str());
        else if (a == "--swir-floor") swir_floor = (float)atof(nxt().c_str());
        else if (a == "--qa-min") qa_min = (float)atof(nxt().c_str());
        else if (a == "--max-pixels") max_pixels = atoi(nxt().c_str());
        else if (a == "--stride") stride = atoi(nxt().c_str());
        else if (a == "--lat-min") lat_min = (float)atof(nxt().c_str());
        else if (a == "--lat-max") lat_max = (float)atof(nxt().c_str());
        else if (a == "--lon-min") lon_min = (float)atof(nxt().c_str());
        else if (a == "--lon-max") lon_max = (float)atof(nxt().c_str());
        else if (a == "--out") out_bin = nxt();
        else if (a == "--out-nc") out_nc = nxt();
        else if (a == "--dump-spec") dump_spec = nxt();
        else if (a == "--fix-l2-aer") fix_l2_aer = true;
        else if (a == "--standalone-l1b") standalone_l1b = true;
        else if (a == "--oss") oss_mode = 1;
        else if (a == "--no-oss") oss_mode = 0;
        else if (a == "--oss-lift") { swir_oss_lift_p = nxt(); oss_mode = 1; }
        else if (a == "--eof") { eof_path = nxt(); eof_mode = 1; }
        else if (a == "--no-eof") { eof_mode = 0; }
        else if (a == "--dump-res") { dump_res_path = nxt(); }
        else { print_usage(); return 1; }
    }
    if (eof_mode == -1) {
        FILE* fe = fopen("cache/ch4_eof_v1.bin", "rb");
        if (fe) { fclose(fe); eof_path = "cache/ch4_eof_v1.bin"; eof_mode = 1; }
        else    { eof_mode = 0; }
    }
    bool full_physics = (mode_str == "full-physics") || (mode_str == "auto" && !bd6_path.empty());
    bool use_oss = false;
    // Auto-enable OSS for SWIR-only (3,650 px/s, -0.12+-0.79 ppb parity);
    // default Full-Physics to exact LBL unless --oss is explicitly passed!
    if (oss_mode == 1 || (oss_mode == -1 && !full_physics)) {
        FILE* f1 = fopen(swir_bun_p.empty() ? "cache/swir_oss_bundle.bin" : swir_bun_p.c_str(), "rb");
        FILE* f2 = fopen(swir_oss_lift_p.c_str(), "rb");
        if (f1 && f2) {
            fclose(f1); fclose(f2);
            use_oss = true;
            if (swir_bun_p.empty()) swir_bun_p = "cache/swir_oss_bundle.bin";
        } else {
            if (f1) fclose(f1); if (f2) fclose(f2);
            if (oss_mode == 1) { fprintf(stderr, "[ERR] --oss requested but missing cache/swir_oss_bundle.bin or %s\n", swir_oss_lift_p.c_str()); return 1; }
        }
    }
    if (swir_bun_p.empty()) swir_bun_p = "cache/swir_static_bundle.bin";
    if (batch_sz <= 0) batch_sz = use_oss ? 128 : 64;
    if (o2a_bun_p.empty()) {
        FILE* ft = fopen("cache/o2a_static_bundle_absco52.bin", "rb");
        if (ft) { fclose(ft); o2a_bun_p = "cache/o2a_static_bundle_absco52.bin"; }
        else    { o2a_bun_p = "cache/o2a_static_bundle.bin"; }
    }
    if (bd7_path.empty() || bd8_path.empty() || ir_sir_path.empty()) {
        print_usage(); return 1;
    }

    if (full_physics && bd6_path.empty()) {
        fprintf(stderr, "[ERR] --mode full-physics requires --bd6\n"); return 1;
    }

    auto t_wall0 = std::chrono::steady_clock::now();

    // 1. Load static bundles
    SwirStaticBundle swir_bun;
    SwirIsrfBundle swir_isrf;
    SwirOssLift swir_oss_lift;
    if (!swir_bun.load(swir_bun_p) || !swir_isrf.load(swir_isrf_p)) return 1;
    if (use_oss) {
        if (!swir_oss_lift.load(swir_oss_lift_p)) return 1;
        printf("[SWIR-OSS] Active: N_oss=%u (vs %u full LBL, %.2fx spectral compression) | batch=%d\n",
               swir_oss_lift.N_oss, swir_oss_lift.N_hr_full,
               (double)swir_oss_lift.N_hr_full / std::max(1u, swir_oss_lift.N_oss), batch_sz);
    }
    O2aStaticBundle o2a_bun;
    O2aIsrfBundle o2a_isrf;
    if (full_physics) {
        if (!o2a_bun.load(o2a_bun_p) || !o2a_isrf.load(o2a_isrf_p)) return 1;
    }
    met_prof::MetGrid met;
    if (!met_path.empty()) {
        met_prof::load_metbin(met_path, met);
    }
    met_prof::DemGrid dem;
    if (!dem_path.empty()) {
        met_prof::load_dembin(dem_path, dem);
    }

    // 2. Stream Sentinel-5P Orbit Data via parallel libhdf5 + zlib
    SwirOrbitData orb;
    if (!s5p_swir::load_swir_orbit(
            bd7_path, bd8_path, ir_sir_path,
            full_physics ? bd6_path : "",
            l2_path, swir_bun, swir_isrf,
            full_physics ? &o2a_bun : nullptr,
            full_physics ? &o2a_isrf : nullptr,
            met.loaded ? &met : nullptr,
            dem.loaded ? &dem : nullptr,
            qa_min, max_pixels, stride, lat_min, lat_max, lon_min, lon_max, orb, standalone_l1b)) {
        return 1;
    }
    size_t P_tot = orb.pixels.size();
    if (P_tot == 0) { fprintf(stderr, "[WARN] No pixels matched filter!\n"); return 0; }
    auto t_io1 = std::chrono::steady_clock::now();
    double io_sec = std::chrono::duration<double>(t_io1 - t_wall0).count();
    printf("[IO] Loaded %zu pixels (%s mode) in %.2f s\n",
           P_tot, full_physics ? "FULL-PHYSICS NIR+SWIR" : "SWIR-ONLY", io_sec);

    // 3. Upload static physics bundles & 215-row grid to GPU
    int N_hr = (int)swir_bun.hdr.N_hr;
    int K_swir = (int)swir_bun.hdr.K_lut;
    int N_swir = orb.N_swir;
    int N_hr_nir = full_physics ? (int)o2a_bun.hdr.N_hr : 1;
    int K_nir = full_physics ? (int)o2a_bun.hdr.K_lut : 1;
    int N_nir = full_physics ? orb.N_nir : 1;

    cublasHandle_t cublas;
    CHECK_CUBLAS(cublasCreate(&cublas));

    float *d_wl_hr, *d_ray_sig, *d_ray_b2, *d_C_ch4, *d_C_h2o, *d_C_co;
    float *d_b7_cwl, *d_b8_cwl, *d_sol_dw, *d_b7_pk, *d_b8_pk;
    uint16_t *d_b7_u16, *d_b8_u16;
    DevSwirRow* d_row_tbl;

    CHECK_CUDA(cudaMalloc(&d_wl_hr, N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_ray_sig, N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_ray_b2, N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_C_ch4, (size_t)K_swir * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_C_h2o, (size_t)K_swir * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_C_co,  (size_t)K_swir * N_hr * 4));
    CHECK_CUDA(cudaMemcpy(d_wl_hr, swir_bun.wl_hr.data(), N_hr * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ray_sig, swir_bun.ray_sig.data(), N_hr * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ray_b2, swir_bun.ray_b2.data(), N_hr * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C_ch4, swir_bun.C_ch4.data(), (size_t)K_swir * N_hr * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C_h2o, swir_bun.C_h2o.data(), (size_t)K_swir * N_hr * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C_co,  swir_bun.C_co.data(),  (size_t)K_swir * N_hr * 4, cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&d_b7_cwl, swir_isrf.b7_cwl.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_b8_cwl, swir_isrf.b8_cwl.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_sol_dw, swir_isrf.sol_hr_dw.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_b7_pk,  swir_isrf.b7_peak.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_b8_pk,  swir_isrf.b8_peak.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_b7_u16, swir_isrf.b7_u16.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_b8_u16, swir_isrf.b8_u16.size() * 2));
    CHECK_CUDA(cudaMemcpy(d_b7_cwl, swir_isrf.b7_cwl.data(), swir_isrf.b7_cwl.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b8_cwl, swir_isrf.b8_cwl.data(), swir_isrf.b8_cwl.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sol_dw, swir_isrf.sol_hr_dw.data(), swir_isrf.sol_hr_dw.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b7_pk,  swir_isrf.b7_peak.data(), swir_isrf.b7_peak.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b8_pk,  swir_isrf.b8_peak.data(), swir_isrf.b8_peak.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b7_u16, swir_isrf.b7_u16.data(), swir_isrf.b7_u16.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b8_u16, swir_isrf.b8_u16.data(), swir_isrf.b8_u16.size() * 2, cudaMemcpyHostToDevice));

    std::vector<DevSwirRow> h_rows(215);
    for (int g = 0; g < 215; ++g) {
        h_rows[g].n_ch = orb.row_grid[g].n_ch;
        memcpy(h_rows[g].ch_band, orb.row_grid[g].ch_band, sizeof(h_rows[g].ch_band));
        memcpy(h_rows[g].wl, orb.row_grid[g].wl, sizeof(h_rows[g].wl));
    }
    CHECK_CUDA(cudaMalloc(&d_row_tbl, 215 * sizeof(DevSwirRow)));
    CHECK_CUDA(cudaMemcpy(d_row_tbl, h_rows.data(), 215 * sizeof(DevSwirRow), cudaMemcpyHostToDevice));

    float *d_eof_swir = nullptr, *d_eof_nir = nullptr;
    bool has_eof = false;
    if (eof_mode == 1 && !eof_path.empty()) {
        s5p_swir::Ch4EofTable eof_tbl;
        if (s5p_swir::load_ch4_eof(eof_path, orb, eof_tbl) && eof_tbl.loaded) {
            has_eof = true;
            CHECK_CUDA(cudaMalloc(&d_eof_swir, eof_tbl.eof_swir.size() * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_eof_swir, eof_tbl.eof_swir.data(), eof_tbl.eof_swir.size() * sizeof(float), cudaMemcpyHostToDevice));
            if (full_physics) {
                CHECK_CUDA(cudaMalloc(&d_eof_nir, eof_tbl.eof_nir.size() * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(d_eof_nir, eof_tbl.eof_nir.data(), eof_tbl.eof_nir.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
    }

    DevSwirOssCh* d_oss_ch = nullptr;
    float *d_oss_W0 = nullptr, *d_oss_W1 = nullptr, *d_oss_W2 = nullptr;
    if (use_oss) {
        SwirOssIsrfTable oss_tbl;
        s5p_swir::build_swir_oss_isrf(orb, swir_isrf, swir_oss_lift, oss_tbl);
        CHECK_CUDA(cudaMalloc(&d_oss_ch, oss_tbl.ch_meta.size() * sizeof(DevSwirOssCh)));
        CHECK_CUDA(cudaMalloc(&d_oss_W0, oss_tbl.W0.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_oss_W1, oss_tbl.W1.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_oss_W2, oss_tbl.W2.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_oss_ch, oss_tbl.ch_meta.data(), oss_tbl.ch_meta.size() * sizeof(DevSwirOssCh), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_oss_W0, oss_tbl.W0.data(), oss_tbl.W0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_oss_W1, oss_tbl.W1.data(), oss_tbl.W1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_oss_W2, oss_tbl.W2.data(), oss_tbl.W2.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Optional NIR O2-A static GPU buffers
    float *d_n_wl_hr = nullptr, *d_n_rsig = nullptr, *d_n_rb2 = nullptr;
    float *d_n_a0 = nullptr, *d_n_a1 = nullptr, *d_n_a2 = nullptr, *d_n_Clut = nullptr;
    float *d_n_cwl = nullptr, *d_n_soldw = nullptr, *d_n_pk = nullptr;
    uint16_t *d_n_u16 = nullptr;
    DevNirRow *d_nir_row_tbl = nullptr;
    if (full_physics) {
        CHECK_CUDA(cudaMalloc(&d_n_wl_hr, N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_rsig, N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_rb2, N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_a0, N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_a1, N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_a2, N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_Clut, (size_t)K_nir * N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_n_cwl, o2a_isrf.cwl.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_n_soldw, o2a_isrf.sol_hr_dw.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_n_pk, o2a_isrf.isrf_peak.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_n_u16, o2a_isrf.isrf_u16.size() * 2));
        CHECK_CUDA(cudaMemcpy(d_n_wl_hr, o2a_bun.wl_hr.data(), N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_rsig, o2a_bun.ray_sig.data(), N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_rb2, o2a_bun.ray_b2.data(), N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_a0, o2a_bun.cia_a0.data(), N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_a1, o2a_bun.cia_a1.data(), N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_a2, o2a_bun.cia_a2.data(), N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_Clut, o2a_bun.C_lut.data(), (size_t)K_nir * N_hr_nir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_cwl, o2a_isrf.cwl.data(), o2a_isrf.cwl.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_soldw, o2a_isrf.sol_hr_dw.data(), o2a_isrf.sol_hr_dw.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_pk, o2a_isrf.isrf_peak.data(), o2a_isrf.isrf_peak.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_n_u16, o2a_isrf.isrf_u16.data(), o2a_isrf.isrf_u16.size() * 2, cudaMemcpyHostToDevice));
        std::vector<DevNirRow> h_nrows(orb.nir_row_grid.size());
        for (size_t g = 0; g < orb.nir_row_grid.size(); ++g) {
            h_nrows[g].n_ch = orb.nir_row_grid[g].n_ch;
            memcpy(h_nrows[g].wl, orb.nir_row_grid[g].wl, sizeof(h_nrows[g].wl));
        }
        CHECK_CUDA(cudaMalloc(&d_nir_row_tbl, h_nrows.size() * sizeof(DevNirRow)));
        CHECK_CUDA(cudaMemcpy(d_nir_row_tbl, h_nrows.data(), h_nrows.size() * sizeof(DevNirRow), cudaMemcpyHostToDevice));
    }

    // 4. Allocate per-batch working GPU buffers
    int Bmax = std::min(batch_sz, (int)P_tot);
    int N_tot = N_swir + (full_physics ? N_nir : 0);
    int n_modes = full_physics ? 4 : 1;

    DevPixel* d_px;
    DevIterAer* d_iter_aer;
    float *d_B_swir, *d_sig_ch4, *d_sig_h2o, *d_sig_co;
    float *d_R_swir, *d_sig_swir, *d_F_swir;
    float *d_Jw, *d_rw, *d_H_fp32, *d_g_fp32;
    float *d_u2_swir, *d_anc_pts, *d_anc_vals, *d_rbf_w;
    int   *d_anc_wl, *d_conv, *d_niter;
    float *d_R_hr, *d_dR_dA, *d_dR_dch4, *d_dR_dh2o, *d_dR_dco;
    float *d_R_p0 = nullptr, *d_R_p1 = nullptr, *d_R_p2 = nullptr;
    float *d_x, *d_xp, *d_xbest, *d_cost_best, *d_lam, *d_metrics;

    CHECK_CUDA(cudaMalloc(&d_px, Bmax * sizeof(DevPixel)));
    CHECK_CUDA(cudaMalloc(&d_iter_aer, Bmax * sizeof(DevIterAer)));
    CHECK_CUDA(cudaMalloc(&d_B_swir, (size_t)Bmax * N_SWIR_LAY * K_swir * 4));
    CHECK_CUDA(cudaMalloc(&d_sig_ch4, (size_t)Bmax * N_SWIR_LAY * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_sig_h2o, (size_t)Bmax * N_SWIR_LAY * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_sig_co,  (size_t)Bmax * N_SWIR_LAY * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_R_swir, (size_t)Bmax * N_swir * 4));
    CHECK_CUDA(cudaMalloc(&d_sig_swir, (size_t)Bmax * N_swir * 4));
    CHECK_CUDA(cudaMalloc(&d_F_swir, (size_t)Bmax * N_swir * 4));
    CHECK_CUDA(cudaMalloc(&d_Jw, (size_t)Bmax * N_tot * NX * 4));
    CHECK_CUDA(cudaMalloc(&d_rw, (size_t)Bmax * N_tot * 4));
    CHECK_CUDA(cudaMalloc(&d_H_fp32, (size_t)Bmax * NX * NX * 4));
    CHECK_CUDA(cudaMalloc(&d_g_fp32, (size_t)Bmax * NX * 4));
    CHECK_CUDA(cudaMalloc(&d_u2_swir, (size_t)Bmax * N_hr * 2 * 4));
    CHECK_CUDA(cudaMalloc(&d_anc_wl, (size_t)Bmax * rt_core::N_ANC * 4));
    CHECK_CUDA(cudaMalloc(&d_anc_pts, (size_t)Bmax * rt_core::N_ANC * 2 * 4));
    CHECK_CUDA(cudaMalloc(&d_anc_vals, (size_t)n_modes * Bmax * rt_core::N_ANC * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_rbf_w,    (size_t)n_modes * Bmax * rt_core::N_ANC * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_R_hr, (size_t)Bmax * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_dR_dA, (size_t)Bmax * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_dR_dch4, (size_t)Bmax * N_SWIR_LAY * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_dR_dh2o, (size_t)Bmax * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_dR_dco,  (size_t)Bmax * N_hr * 4));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t)Bmax * NX * 4));
    CHECK_CUDA(cudaMalloc(&d_xp, (size_t)Bmax * NX * 4));
    CHECK_CUDA(cudaMalloc(&d_xbest, (size_t)Bmax * NX * 4));
    CHECK_CUDA(cudaMalloc(&d_cost_best, Bmax * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lam, Bmax * 4));
    CHECK_CUDA(cudaMalloc(&d_conv, Bmax * 4));
    CHECK_CUDA(cudaMalloc(&d_niter, Bmax * 4));
    CHECK_CUDA(cudaMalloc(&d_metrics, (size_t)Bmax * 28 * 4));

    float *d_B_nir = nullptr, *d_sig_o2 = nullptr, *d_tau_o2 = nullptr, *d_u2_nir = nullptr;
    int   *d_anc_wl_n = nullptr;
    float *d_anc_pts_n = nullptr, *d_anc_vals_n = nullptr, *d_rbf_w_n = nullptr;
    float *d_R_nir = nullptr, *d_sig_nir = nullptr, *d_F_nir = nullptr;
    float *d_Rn_hr = nullptr, *d_dAF_nir = nullptr, *d_Rn_p0 = nullptr, *d_Rn_p1 = nullptr, *d_Rn_p2 = nullptr;

    if (full_physics) {
        CHECK_CUDA(cudaMalloc(&d_R_p0, (size_t)Bmax * N_hr * 4));
        CHECK_CUDA(cudaMalloc(&d_R_p1, (size_t)Bmax * N_hr * 4));
        CHECK_CUDA(cudaMalloc(&d_R_p2, (size_t)Bmax * N_hr * 4));
        CHECK_CUDA(cudaMalloc(&d_B_nir, (size_t)Bmax * N_SWIR_LAY * K_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_sig_o2, (size_t)Bmax * N_SWIR_LAY * N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_tau_o2, (size_t)Bmax * N_SWIR_LAY * N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_u2_nir, (size_t)Bmax * N_hr_nir * 2 * 4));
        CHECK_CUDA(cudaMalloc(&d_anc_wl_n, (size_t)Bmax * rt_core::N_ANC * 4));
        CHECK_CUDA(cudaMalloc(&d_anc_pts_n, (size_t)Bmax * rt_core::N_ANC * 2 * 4));
        CHECK_CUDA(cudaMalloc(&d_anc_vals_n, (size_t)4 * Bmax * rt_core::N_ANC * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_rbf_w_n,    (size_t)4 * Bmax * rt_core::N_ANC * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_R_nir, (size_t)Bmax * N_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_sig_nir, (size_t)Bmax * N_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_F_nir, (size_t)Bmax * N_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_Rn_hr, (size_t)Bmax * N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_dAF_nir, (size_t)Bmax * N_hr_nir * 2 * 4));
        CHECK_CUDA(cudaMalloc(&d_Rn_p0, (size_t)Bmax * N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_Rn_p1, (size_t)Bmax * N_hr_nir * 4));
        CHECK_CUDA(cudaMalloc(&d_Rn_p2, (size_t)Bmax * N_hr_nir * 4));
    }

    // 5. Run batched GPU retrieval across all pixels!
    std::vector<Ch4PixelResult> results(P_tot);
    std::vector<DevPixel> h_px(Bmax);
    std::vector<float> h_x(Bmax * NX), h_met(Bmax * 28);
    std::vector<int> h_conv(Bmax), h_niter(Bmax);
    std::vector<float> h_F_swir0, h_F_nir0;
    std::vector<float> h_res_swir, h_res_nir, h_F_batch_s, h_F_batch_n;
    if (!dump_res_path.empty()) {
        h_res_swir.assign((size_t)P_tot * N_swir, 0.0f);
        if (full_physics) h_res_nir.assign((size_t)P_tot * N_nir, 0.0f);
        h_F_batch_s.resize((size_t)Bmax * N_swir);
        if (full_physics) h_F_batch_n.resize((size_t)Bmax * N_nir);
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    const float f_one = 1.0f, f_zero = 0.0f;
    const float dp_aod = 0.05f, dp_alp = 0.05f, dp_za = 0.15f;

    for (size_t p0 = 0; p0 < P_tot; p0 += (size_t)Bmax) {
        int B = (int)std::min((size_t)Bmax, P_tot - p0);
        // Pack host batch DevPixel (with Clausius-Clapeyron H2O profile & tropospheric CO profile!)
        for (int i = 0; i < B; ++i) {
            const SwirPixel& s = orb.pixels[p0 + i];
            DevPixel& d = h_px[i];
            d.gpx = s.gpx; d.bd6_gpx = s.bd6_gpx;
            d.mu0 = std::max(0.05f, cosf(s.sza * DEG2RAD));
            d.muv = std::max(0.05f, cosf(s.vza * DEG2RAD));
            d.raa_rad = s.raa * DEG2RAD;
            d.cos_sc = -d.mu0 * d.muv + sqrtf(fmaxf(0.0f, 1.0f - d.mu0 * d.mu0))
                                      * sqrtf(fmaxf(0.0f, 1.0f - d.muv * d.muv)) * cosf(d.raa_rad);
            d.M_geom = 1.0f / d.mu0 + 1.0f / d.muv;
            for (int l = 0; l <= N_SWIR_LAY; ++l) d.z_lev_km[l] = s.z_lev_km[l];
            float air_sum = 0.0f, h2o_w_sum = 0.0f, co_w_sum = 0.0f;
            float h2o_w[N_SWIR_LAY], co_w[N_SWIR_LAY];
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                d.dry_air[l] = s.dry_air_molm2[l];
                d.ch4_ap[l]  = s.ch4_ap_molm2[l];
                d.P_mid[l]   = s.P_mid_hpa[l];
                d.T_lay[l]   = s.T_lay[l];
                d.dz_km[l]   = fmaxf(0.1f, s.z_lev_km[l] - s.z_lev_km[l + 1]);
                air_sum += d.dry_air[l];
                // Clausius-Clapeyron saturation mixing ratio profile for realistic H2O vertical distribution
                float tc = fmaxf(-80.0f, fminf(50.0f, d.T_lay[l] - 273.15f));
                float esat = 6.112f * expf(17.67f * tc / (tc + 243.5f));
                float q_sat = esat / fmaxf(10.0f, d.P_mid[l]);
                // Tropopause taper (layer 0 stratospheric dry air)
                float rh = (l == 0) ? 0.05f : (l == 1 ? 0.25f : 0.60f);
                h2o_w[l] = d.dry_air[l] * q_sat * rh;
                h2o_w_sum += h2o_w[l];
                // CO profile: uniform troposphere, depleted stratosphere
                float co_f = (l == 0) ? 0.35f : (l == 1 ? 0.75f : 1.0f);
                co_w[l] = d.dry_air[l] * co_f;
                co_w_sum += co_w[l];
            }
            d.air_tot = air_sum;
            d.l2_aod_nir = s.l2_aod_nir; d.l2_aer_size = s.l2_aer_size; d.l2_aer_z = s.l2_aer_z;
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                d.h2o_ap[l] = 1000.0f * (h2o_w[l] / fmaxf(1e-20f, h2o_w_sum));
                d.co_ap[l]  = 0.035f  * (co_w[l]  / fmaxf(1e-20f, co_w_sum));
            }
        }

        CHECK_CUDA(cudaMemcpy(d_px, h_px.data(), B * sizeof(DevPixel), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_R_swir, orb.R_swir.data() + p0 * N_swir, (size_t)B * N_swir * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sig_swir, orb.sig_swir.data() + p0 * N_swir, (size_t)B * N_swir * 4, cudaMemcpyHostToDevice));
        if (full_physics) {
            CHECK_CUDA(cudaMemcpy(d_R_nir, orb.R_nir.data() + p0 * N_nir, (size_t)B * N_nir * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sig_nir, orb.sig_nir.data() + p0 * N_nir, (size_t)B * N_nir * 4, cudaMemcpyHostToDevice));
        }

        // A. Evaluate ALL cross-sections ONCE per batch via cuBLAS Sgemm!
        k_legendre_basis_2d<<<(B * N_SWIR_LAY + 127) / 128, 128>>>(
            B, swir_bun.hdr.nc_p, swir_bun.hdr.nc_T,
            swir_bun.hdr.lnP_min, swir_bun.hdr.lnP_max, swir_bun.hdr.lnT_min, swir_bun.hdr.lnT_max,
            d_px, d_B_swir);
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr, B * N_SWIR_LAY, K_swir,
                                 &f_one, d_C_ch4, N_hr, d_B_swir, K_swir, &f_zero, d_sig_ch4, N_hr));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr, B * N_SWIR_LAY, K_swir,
                                 &f_one, d_C_h2o, N_hr, d_B_swir, K_swir, &f_zero, d_sig_h2o, N_hr));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr, B * N_SWIR_LAY, K_swir,
                                 &f_one, d_C_co,  N_hr, d_B_swir, K_swir, &f_zero, d_sig_co,  N_hr));

        if (full_physics) {
            k_legendre_basis_2d<<<(B * N_SWIR_LAY + 127) / 128, 128>>>(
                B, o2a_bun.hdr.nc_p, o2a_bun.hdr.nc_T,
                o2a_bun.hdr.lnP_min, o2a_bun.hdr.lnP_max, o2a_bun.hdr.lnT_min, o2a_bun.hdr.lnT_max,
                d_px, d_B_nir);
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr_nir, B * N_SWIR_LAY, K_nir,
                                     &f_one, d_n_Clut, N_hr_nir, d_B_nir, K_nir, &f_zero, d_sig_o2, N_hr_nir));
        }

        // B. Initialize state vector
        k_init_state<<<(B + 63) / 64, 64>>>(
            B, N_swir, N_nir, full_physics, fix_l2_aer, d_px, d_row_tbl,
            d_R_swir, d_sig_swir, d_R_nir, d_sig_nir, d_x, d_xp, d_xbest, d_cost_best, d_lam, d_conv, d_niter);

        // C. Levenberg-Marquardt Optimal Estimation loop (+1 final pass for posterior covariance & AK!)
        int n_swir_hr_blk = (int)(((size_t)B * N_hr + 255) / 256);
        int n_nir_hr_blk  = (int)(((size_t)B * N_hr_nir + 255) / 256);

        for (int it = 0; it <= max_iter; ++it) {
            bool final_pass = (it == max_iter);

            // 0. Precompute per-pixel aerosol optics, Mie phases & Gaussian vertical profiles ONCE per iter (< 3 us!)
            k_prep_iter_aer<<<(B + 63) / 64, 64>>>(B, final_pass, dp_aod, dp_alp, dp_za, d_conv, d_px, d_x, d_iter_aer);

            // 1. SWIR 2D-FPS anchors (refresh on it=0, it=2, final_pass) & fused 4-mode AD + 16-thread RBF + fused HR + fused ISRF!
            if (it == 0 || it == 2 || final_pass) {
                k_swir_features<<<n_swir_hr_blk, 256>>>(B, N_hr, d_px, d_x, d_sig_ch4, d_sig_h2o, d_sig_co, d_u2_swir);
                k_select_fps16<rt_core::N_ANC><<<B, 256>>>(B, N_hr, d_u2_swir, d_anc_wl, d_anc_pts);
            }
            if (stokes == 3) {
                k_swir_ad_anchors_4x_vec3<<<dim3(rt_core::N_ANC, B, n_modes), 128>>>(
                    B, N_hr, final_pass, dp_aod, dp_alp, dp_za, d_conv, d_px, d_iter_aer, d_x, d_anc_wl,
                    d_ray_sig, d_ray_b2, d_sig_ch4, d_sig_h2o, d_sig_co, d_anc_pts, d_anc_vals);
            } else {
                k_swir_ad_anchors_4x<<<dim3(rt_core::N_ANC, B, n_modes), 64>>>(
                    B, N_hr, final_pass, dp_aod, dp_alp, dp_za, d_conv, d_px, d_iter_aer, d_x, d_anc_wl,
                    d_ray_sig, d_ray_b2, d_sig_ch4, d_sig_h2o, d_sig_co, d_anc_pts, d_anc_vals);
            }
            k_solve_rbf16_batch_4x<rt_core::N_ANC><<<dim3(B, n_modes), rt_core::N_ANC>>>(B, final_pass, d_conv, d_anc_pts, d_anc_vals, d_rbf_w);
            k_swir_hr_eval_fused<<<n_swir_hr_blk, 256>>>(
                B, N_hr, full_physics, final_pass, d_conv,
                d_px, d_iter_aer, d_x, d_wl_hr, d_ray_sig, d_ray_b2,
                d_sig_ch4, d_sig_h2o, d_sig_co, d_anc_pts, d_rbf_w,
                d_R_hr, d_dR_dA, d_dR_dch4, d_dR_dh2o, d_dR_dco, d_R_p0, d_R_p1, d_R_p2);
            if (use_oss) {
                k_swir_convolve_fj_oss<<<dim3(N_swir, B), 32>>>(
                    B, N_swir, N_tot, N_hr, full_physics, final_pass,
                    dp_aod, dp_alp, dp_za, swir_floor, d_conv,
                    d_oss_ch, d_oss_W0, d_oss_W1, d_oss_W2,
                    d_px, d_row_tbl, d_x, d_wl_hr,
                    d_R_hr, d_dR_dA, d_dR_dch4, d_dR_dh2o, d_dR_dco, d_R_p0, d_R_p1, d_R_p2,
                    d_R_swir, d_sig_swir, d_eof_swir, d_F_swir, d_Jw, d_rw);
            } else {
                k_swir_convolve_fj_fused<<<dim3(N_swir, B), 32>>>(
                    B, N_swir, N_tot, N_hr, full_physics, final_pass,
                    swir_isrf.hdr.n_cwl7, swir_isrf.hdr.n_cwl8, swir_isrf.hdr.n_dwl,
                    swir_isrf.hdr.dwl_min, swir_isrf.hdr.dwl_max, swir_isrf.hdr.dwl_step,
                    swir_isrf.hdr.wl_min, swir_isrf.hdr.dwl_hr,
                    dp_aod, dp_alp, dp_za, swir_floor, d_conv,
                    d_b7_cwl, d_b8_cwl, d_sol_dw, d_b7_pk, d_b7_u16, d_b8_pk, d_b8_u16,
                    d_px, d_row_tbl, d_x, d_wl_hr,
                    d_R_hr, d_dR_dA, d_dR_dch4, d_dR_dh2o, d_dR_dco, d_R_p0, d_R_p1, d_R_p2,
                    d_R_swir, d_sig_swir, d_eof_swir, d_F_swir, d_Jw, d_rw);
            }

            // 2. Full-Physics Coupled NIR Band-6 O2-A (fused 4-mode AD + df64 RBF + fused HR + ISRF -> Jw/rw)
            if (full_physics) {
                if (it == 0) {
                    k_nir_tau_and_features<<<n_nir_hr_blk, 256>>>(
                        B, N_hr_nir, d_px, d_x, d_sig_o2, d_n_rsig, d_n_a0, d_n_a1, d_n_a2, d_tau_o2, d_u2_nir);
                    k_select_fps16<rt_core::N_ANC_NIR><<<B, 256>>>(B, N_hr_nir, d_u2_nir, d_anc_wl_n, d_anc_pts_n);
                }
                if (stokes == 3) {
                    k_nir_ad_anchors_4x_vec3<<<dim3(rt_core::N_ANC_NIR, B, 4), 128>>>(
                        B, N_hr_nir, final_pass, dp_aod, dp_alp, dp_za, d_conv, d_px, d_iter_aer, d_x, d_anc_wl_n,
                        d_n_rsig, d_n_rb2, d_tau_o2, d_anc_vals_n);
                } else {
                    k_nir_ad_anchors_4x<<<dim3(rt_core::N_ANC_NIR, B, 4), 64>>>(
                        B, N_hr_nir, final_pass, dp_aod, dp_alp, dp_za, d_conv, d_px, d_iter_aer, d_x, d_anc_wl_n,
                        d_n_rsig, d_n_rb2, d_tau_o2, d_anc_vals_n);
                }
                k_solve_rbf16_batch_4x<rt_core::N_ANC_NIR><<<dim3(B, 4), rt_core::N_ANC_NIR>>>(B, final_pass, d_conv, d_anc_pts_n, d_anc_vals_n, d_rbf_w_n);
                k_nir_hr_eval_fused<<<n_nir_hr_blk, 256>>>(
                    B, N_hr_nir, final_pass, d_conv,
                    d_px, d_iter_aer, d_x, d_n_wl_hr, d_n_rsig, d_n_rb2, d_tau_o2,
                    d_anc_pts_n, d_rbf_w_n, d_Rn_hr, d_dAF_nir, d_Rn_p0, d_Rn_p1, d_Rn_p2);
                k_nir_convolve_fj<<<dim3(N_nir, B), 32>>>(
                    B, N_swir, N_nir, N_tot, N_hr_nir, final_pass,
                    o2a_isrf.hdr.n_cwl, o2a_isrf.hdr.n_dwl,
                    o2a_isrf.hdr.dwl_min, o2a_isrf.hdr.dwl_max, o2a_isrf.hdr.dwl_step, d_conv,
                    d_n_cwl, d_n_soldw, d_n_pk, d_n_u16, d_n_wl_hr, d_nir_row_tbl,
                    d_px, d_x, d_Rn_hr, d_dAF_nir, d_Rn_p0, d_Rn_p1, d_Rn_p2, dp_aod, dp_alp, dp_za,
                    d_R_nir, d_sig_nir, d_eof_nir, d_F_nir, d_Jw, d_rw);
            }

            // 3. Batched FP32 cuBLAS Normal Equations: H_p = Jw_p * Jw_p^T and g_p = Jw_p * rw_p!
            CHECK_CUBLAS(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T, NX, NX, N_tot,
                &f_one, d_Jw, NX, (long long)NX * N_tot,
                d_Jw, NX, (long long)NX * N_tot,
                &f_zero, d_H_fp32, NX, (long long)NX * NX, B));
            CHECK_CUBLAS(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, NX, 1, N_tot,
                &f_one, d_Jw, NX, (long long)NX * N_tot,
                d_rw, N_tot, (long long)N_tot,
                &f_zero, d_g_fp32, NX, (long long)NX, B));

            // 4. Coupled 31x31 Tikhonov-Rodgers df64 Cholesky LM step + posterior covariance!
            k_lm_step_and_metrics<<<B, 128>>>(
                B, N_swir, N_nir, full_physics, fix_l2_aer, has_eof, final_pass, it, gamma_tik, swir_floor,
                d_px, d_R_swir, d_sig_swir, d_F_swir,
                d_R_nir, d_sig_nir, d_F_nir, d_H_fp32, d_g_fp32,
                d_x, d_xp, d_xbest, d_cost_best, d_lam, d_conv, d_niter, d_metrics);
        }

        // Optional dump of pixel 0 spectrum for diagnostic inspection
        if (p0 == 0 && !dump_spec.empty()) {
            h_F_swir0.resize(N_swir);
            CHECK_CUDA(cudaMemcpy(h_F_swir0.data(), d_F_swir, N_swir * 4, cudaMemcpyDeviceToHost));
            if (full_physics) {
                h_F_nir0.resize(N_nir);
                CHECK_CUDA(cudaMemcpy(h_F_nir0.data(), d_F_nir, N_nir * 4, cudaMemcpyDeviceToHost));
            }
        }

        // Copy batch results back to host
        CHECK_CUDA(cudaMemcpy(h_x.data(), d_x, (size_t)B * NX * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_met.data(), d_metrics, (size_t)B * 28 * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_conv.data(), d_conv, B * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_niter.data(), d_niter, B * 4, cudaMemcpyDeviceToHost));

        if (!dump_res_path.empty()) {
            CHECK_CUDA(cudaMemcpy(h_F_batch_s.data(), d_F_swir, (size_t)B * N_swir * 4, cudaMemcpyDeviceToHost));
            if (full_physics) CHECK_CUDA(cudaMemcpy(h_F_batch_n.data(), d_F_nir, (size_t)B * N_nir * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < B; ++i) {
                const float* xv = h_x.data() + i * NX;
                float inv_as = 1.0f / std::max(0.02f, xv[14]);
                for (int c = 0; c < N_swir; ++c) {
                    size_t idx = (p0 + i) * N_swir + c;
                    h_res_swir[idx] = (orb.sig_swir[idx] > 0.0f) ? ((orb.R_swir[idx] - h_F_batch_s[(size_t)i * N_swir + c]) * inv_as) : 0.0f;
                }
                if (full_physics) {
                    float inv_an = 1.0f / std::max(0.02f, xv[22]);
                    for (int m = 0; m < N_nir; ++m) {
                        size_t idx = (p0 + i) * N_nir + m;
                        h_res_nir[idx] = (orb.sig_nir[idx] > 0.0f) ? ((orb.R_nir[idx] - h_F_batch_n[(size_t)i * N_nir + m]) * inv_an) : 0.0f;
                    }
                }
            }
        }

        for (int i = 0; i < B; ++i) {
            const SwirPixel& s = orb.pixels[p0 + i];
            const DevPixel& d  = h_px[i];
            const float* xv = h_x.data() + i * NX;
            const float* mv = h_met.data() + i * 28;
            Ch4PixelResult& r = results[p0 + i];
            r.scanline = s.scanline; r.gpx = s.gpx;
            r.lat = s.lat; r.lon = s.lon; r.sza = s.sza; r.vza = s.vza; r.raa = s.raa;
            r.surf_p_hpa = s.surf_p_hpa; r.z_surf_km = s.z_surf_km;

            double ch4_tot = 0.0;
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                r.ch4_prof[l] = xv[l] * d.ch4_ap[l];
                ch4_tot += r.ch4_prof[l];
                r.col_ak[l] = mv[7 + l];
            }
            r.h2o_col   = xv[12] * 1000.0f;
            r.co_col    = xv[13] * 0.035f;
            // In standalone L1B mode, d.air_tot = Ps/(g*M_dry) includes H2O mass; subtract exact (M_h2o/M_dry)*H2O!
            double air_dry = (!orb.has_l2 || standalone_l1b)
                           ? std::max(1.0, (double)d.air_tot - 0.62198 * (double)std::max(0.0f, r.h2o_col))
                           : std::max(1.0, (double)d.air_tot);
            r.xch4_raw  = (float)(1.0e9 * ch4_tot / air_dry);
            r.xch4_prec = mv[0];
            r.aod_nir   = expf(xv[19]);
            // Compute AOD_SWIR from Junge Mie ratio
            float u_a = std::min(11.9999f, std::max(0.0f, (xv[20] - 2.50f) * 4.0f));
            int ia = (int)floorf(u_a); float fa = u_a - ia;
            static const float h_rat[13] = {0.946083f,0.857789f,0.749283f,0.631008f,0.515013f,0.410621f,0.322549f,0.251545f,0.196014f,0.153434f,0.121200f,0.097005f,0.078949f};
            r.aod_swir  = r.aod_nir * ((1.0f - fa) * h_rat[ia] + fa * h_rat[ia + 1]);
            r.aer_size  = xv[20];
            r.aer_z_km  = xv[21];
            r.alb_swir  = xv[14];
            r.alb_nir   = xv[22];
            r.dl_swir7  = xv[17];
            r.dl_swir8  = xv[18];
            r.dl_nir    = xv[24];
            r.fluor_nir = xv[25];
            r.chi2_swir = mv[1];
            r.chi2_nir  = mv[2];
            r.rms_swir_pct = mv[3];
            r.rms_nir_pct  = mv[4];
            r.dfs_ch4   = mv[5];
            r.dfs_aer   = mv[6];
            r.n_iter    = h_niter[i];
            r.converged = h_conv[i];

            r.l2_qa        = s.l2_qa;
            r.l2_xch4_raw  = s.l2_xch4_raw;
            r.l2_xch4_bc   = s.l2_xch4_bc;
            r.l2_xch4_prec = s.l2_xch4_prec;
            r.l2_h2o       = s.l2_h2o;
            r.l2_co        = s.l2_co;
            r.l2_aod_nir   = s.l2_aod_nir;
            r.l2_aod_swir  = s.l2_aod_swir;
            r.l2_aer_size  = s.l2_aer_size;
            r.l2_aer_z     = s.l2_aer_z;
            r.l2_alb_nir   = s.l2_alb_nir;
            r.l2_alb_swir  = s.l2_alb_swir;
            r.l2_chi2_swir = s.l2_chi2_swir;
            r.l2_chi2_nir  = s.l2_chi2_nir;
        }
        if (((p0 / Bmax) % 20 == 0) || (p0 + B == P_tot)) {
            printf("  [GPU] %zu / %zu pixels (%.1f%%)\r", p0 + B, P_tot, 100.0 * (p0 + B) / P_tot);
            fflush(stdout);
        }
    }
    printf("\n");

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, ev0, ev1);
    double gpu_s = gpu_ms * 1e-3;
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    double tput = P_tot / std::max(1e-6, gpu_s);

    printf("[DONE] %zu pixels | GPU = %.2f s (%.2f ms/px, %.1f px/s) | Wall = %.2f s\n",
           P_tot, gpu_s, 1000.0 * gpu_s / P_tot, tput, wall_s);

    // Quick summary stats vs official SRON L2__CH4___
    if (orb.has_l2) {
        std::vector<double> dx_raw, dx_bc, rms_s, c2s, dfs_v, x_gpu, x_l2r, x_l2b, h2o_g, h2o_l, co_g, co_l;
        for (const auto& r : results) {
            if (!std::isfinite(r.xch4_raw) || r.xch4_raw < 1000.0f || r.xch4_raw > 3000.0f) continue;
            if (!std::isfinite(r.l2_xch4_raw) || r.l2_xch4_raw < 1000.0f || r.l2_xch4_raw > 3000.0f) continue;
            if (r.rms_swir_pct > 3.0f || (full_physics && r.rms_nir_pct > 3.0f)) continue;
            dx_raw.push_back(r.xch4_raw - r.l2_xch4_raw);
            dx_bc.push_back(r.xch4_raw - r.l2_xch4_bc);
            rms_s.push_back(r.rms_swir_pct);
            c2s.push_back(r.chi2_swir);
            dfs_v.push_back(r.dfs_ch4);
            x_gpu.push_back(r.xch4_raw);
            x_l2r.push_back(r.l2_xch4_raw);
            x_l2b.push_back(r.l2_xch4_bc);
            h2o_g.push_back(r.h2o_col); h2o_l.push_back(r.l2_h2o);
            co_g.push_back(r.co_col);   co_l.push_back(r.l2_co);
        }
        auto med = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        auto corr = [](const std::vector<double>& a, const std::vector<double>& b) {
            size_t n = a.size(); if (n < 2) return 0.0;
            double ma = 0, mb = 0; for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
            ma /= n; mb /= n;
            double sab = 0, saa = 0, sbb = 0;
            for (size_t i = 0; i < n; ++i) {
                double da = a[i] - ma, db = b[i] - mb;
                sab += da * db; saa += da * da; sbb += db * db;
            }
            return (saa > 0 && sbb > 0) ? (sab / sqrt(saa * sbb)) : 0.0;
        };
        auto stdev = [](const std::vector<double>& v) {
            if (v.size() < 2) return 0.0;
            double m = 0; for (double x : v) m += x; m /= v.size();
            double s = 0; for (double x : v) s += (x - m) * (x - m);
            return sqrt(s / v.size());
        };
        printf("[VAL vs SRON L2] N=%zu | vs raw: r=%.4f bias=%+.2f ppb sd=%.2f ppb | vs bc: r=%.4f bias=%+.2f ppb sd=%.2f ppb\n",
               x_gpu.size(),
               corr(x_gpu, x_l2r), med(dx_raw), stdev(dx_raw),
               corr(x_gpu, x_l2b), med(dx_bc),  stdev(dx_bc));
        printf("[VAL Aux]        H2O r=%.4f (med %.1f vs %.1f) | CO r=%.4f (med %.4f vs %.4f) | SWIR RMS=%.3f%% | DFS_CH4=%.2f\n",
               corr(h2o_g, h2o_l), med(h2o_g), med(h2o_l),
               corr(co_g, co_l), med(co_g), med(co_l),
               med(rms_s), med(dfs_v));
        if (!results.empty()) {
            const auto& r0 = results[0];
            printf("[Pixel 0] (scan=%d, gpx=%d, %.2fN %.2fE) XCH4=%.1f (L2 raw=%.1f bc=%.1f) prec=%.1f ppb | H2O=%.1f (L2=%.1f) CO=%.4f (L2=%.4f)\n",
                   r0.scanline, r0.gpx, r0.lat, r0.lon, r0.xch4_raw, r0.l2_xch4_raw, r0.l2_xch4_bc, r0.xch4_prec,
                   r0.h2o_col, r0.l2_h2o, r0.co_col, r0.l2_co);
            printf("          AOD_NIR=%.3f (L2=%.3f) alpha=%.2f (L2=%.2f) z_aer=%.2f (L2=%.2f) | RMS_S=%.3f%% RMS_N=%.3f%% | AK=[%.2f..%.2f]\n",
                   r0.aod_nir, r0.l2_aod_nir, r0.aer_size, r0.l2_aer_size, r0.aer_z_km, r0.l2_aer_z,
                   r0.rms_swir_pct, r0.rms_nir_pct, r0.col_ak[0], r0.col_ak[11]);
        }
    }

    if (!dump_spec.empty() && !h_F_swir0.empty()) {
        FILE* f = fopen(dump_spec.c_str(), "w");
        if (f) {
            fprintf(f, "band,wl_nm,R_meas,R_mod,sig\n");
            const auto& rg = orb.row_grid[orb.pixels[0].gpx];
            for (int c = 0; c < rg.n_ch; ++c) {
                fprintf(f, "%d,%.5f,%.6e,%.6e,%.6e\n", rg.ch_band[c], rg.wl[c],
                        orb.R_swir[c], h_F_swir0[c], orb.sig_swir[c]);
            }
            if (full_physics && !h_F_nir0.empty()) {
                const auto& nrg = orb.nir_row_grid[std::max(0, std::min(447, orb.pixels[0].bd6_gpx))];
                for (int m = 0; m < nrg.n_ch; ++m) {
                    fprintf(f, "6,%.5f,%.6e,%.6e,%.6e\n", nrg.wl[m],
                            orb.R_nir[m], h_F_nir0[m], orb.sig_nir[m]);
                }
            }
            fclose(f);
            printf("[SPEC] Dumped pixel 0 spectrum to %s\n", dump_spec.c_str());
        }
    }

    Ch4OutHeader hdr{};
    hdr.magic = MCH4_MAGIC; hdr.version = 1;
    hdr.P_total = (uint32_t)P_tot; hdr.n_scan = (uint32_t)orb.n_scan;
    hdr.n_gpx = (uint32_t)orb.n_gpx; hdr.n_lay = N_SWIR_LAY;
    hdr.mode_id = full_physics ? 1u : 0u; hdr.has_l2 = orb.has_l2 ? 1u : 0u;
    hdr.elapsed_gpu_s = (float)gpu_s; hdr.elapsed_wall_s = (float)wall_s;
    hdr.throughput_px_s = (float)tput;

    if (!out_bin.empty()) write_ch4out_binary(out_bin, hdr, results);
    if (!out_nc.empty())  nc4_ch4::write_cf18_netcdf4(out_nc, hdr, results);
    if (!dump_res_path.empty()) {
        FILE* fr = fopen(dump_res_path.c_str(), "wb");
        if (fr) {
            uint32_t ng_s = 215, ng_n = full_physics ? (uint32_t)std::min<size_t>(448, orb.nir_row_grid.size()) : 1u;
            uint32_t rh[8] = {CH4R_MAGIC, 1u, (uint32_t)P_tot, (uint32_t)N_swir, (uint32_t)N_nir, ng_s, ng_n, 0u};
            fwrite(rh, 4, 8, fr);
            std::vector<float> wls(ng_s * N_swir, 0.0f), wln(ng_n * N_nir, 0.0f);
            for (uint32_t g = 0; g < ng_s; ++g)
                for (int c = 0; c < orb.row_grid[g].n_ch; ++c) wls[g * N_swir + c] = orb.row_grid[g].wl[c];
            if (full_physics) {
                for (uint32_t g = 0; g < ng_n; ++g)
                    for (int m = 0; m < orb.nir_row_grid[g].n_ch; ++m) wln[g * N_nir + m] = orb.nir_row_grid[g].wl[m];
            }
            fwrite(wls.data(), 4, wls.size(), fr);
            fwrite(wln.data(), 4, wln.size(), fr);
            std::vector<int32_t> gs(P_tot), gn(P_tot);
            for (size_t i = 0; i < P_tot; ++i) { gs[i] = orb.pixels[i].gpx; gn[i] = std::max(0, std::min((int)ng_n - 1, orb.pixels[i].bd6_gpx)); }
            fwrite(gs.data(), 4, P_tot, fr);
            fwrite(gn.data(), 4, P_tot, fr);
            fwrite(h_res_swir.data(), 4, h_res_swir.size(), fr);
            if (full_physics) fwrite(h_res_nir.data(), 4, h_res_nir.size(), fr);
            else { std::vector<float> z(P_tot * N_nir, 0.0f); fwrite(z.data(), 4, z.size(), fr); }
            fclose(fr);
            printf("[RES-DUMP] Wrote %zu normalized residuals to %s\n", P_tot, dump_res_path.c_str());
        }
    }

    // Cleanup GPU resources cleanly
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cublasDestroy(cublas);
    cudaFree(d_wl_hr); cudaFree(d_ray_sig); cudaFree(d_ray_b2);
    cudaFree(d_C_ch4); cudaFree(d_C_h2o); cudaFree(d_C_co);
    cudaFree(d_b7_cwl); cudaFree(d_b8_cwl); cudaFree(d_sol_dw);
    cudaFree(d_b7_pk); cudaFree(d_b8_pk); cudaFree(d_b7_u16); cudaFree(d_b8_u16);
    cudaFree(d_row_tbl); cudaFree(d_px); cudaFree(d_iter_aer); cudaFree(d_B_swir);
    cudaFree(d_sig_ch4); cudaFree(d_sig_h2o); cudaFree(d_sig_co);
    cudaFree(d_R_swir); cudaFree(d_sig_swir); cudaFree(d_F_swir);
    cudaFree(d_Jw); cudaFree(d_rw); cudaFree(d_H_fp32); cudaFree(d_g_fp32);
    cudaFree(d_u2_swir); cudaFree(d_anc_wl); cudaFree(d_anc_pts); cudaFree(d_anc_vals); cudaFree(d_rbf_w);
    cudaFree(d_R_hr); cudaFree(d_dR_dA); cudaFree(d_dR_dch4); cudaFree(d_dR_dh2o); cudaFree(d_dR_dco);
    cudaFree(d_x); cudaFree(d_xp); cudaFree(d_xbest); cudaFree(d_cost_best); cudaFree(d_lam); cudaFree(d_conv); cudaFree(d_niter); cudaFree(d_metrics);
    if (use_oss) { cudaFree(d_oss_ch); cudaFree(d_oss_W0); cudaFree(d_oss_W1); cudaFree(d_oss_W2); }
    if (d_eof_swir) cudaFree(d_eof_swir);
    if (d_eof_nir)  cudaFree(d_eof_nir);
    if (full_physics) {
        cudaFree(d_R_p0); cudaFree(d_R_p1); cudaFree(d_R_p2);
        cudaFree(d_n_wl_hr); cudaFree(d_nir_row_tbl); cudaFree(d_n_rsig); cudaFree(d_n_rb2);
        cudaFree(d_n_a0); cudaFree(d_n_a1); cudaFree(d_n_a2); cudaFree(d_n_Clut);
        cudaFree(d_n_cwl); cudaFree(d_n_soldw); cudaFree(d_n_pk); cudaFree(d_n_u16);
        cudaFree(d_B_nir); cudaFree(d_sig_o2); cudaFree(d_tau_o2); cudaFree(d_u2_nir);
        cudaFree(d_anc_wl_n); cudaFree(d_anc_pts_n); cudaFree(d_anc_vals_n); cudaFree(d_rbf_w_n);
        cudaFree(d_R_nir); cudaFree(d_sig_nir); cudaFree(d_F_nir);
        cudaFree(d_Rn_hr); cudaFree(d_dAF_nir); cudaFree(d_Rn_p0); cudaFree(d_Rn_p1); cudaFree(d_Rn_p2);
    }
    return 0;
}
