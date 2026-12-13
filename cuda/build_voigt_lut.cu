// Exact FP64 HITRAN2020 Voigt cross-section evaluator on GPU for building
// 2D (ln P, ln T) Legendre LUTs for CH4, H2O, CO in SWIR (2304-2386 nm).
// Uses Weideman (1994) N=32 rational Faddeeva approximation (accurate to ~1e-13).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

struct HitranLine {
    double nu0;      // cm^-1
    double S0;       // cm^-1 / (mol cm^-2) at 296 K
    double g_air;    // cm^-1 / atm
    double g_self;   // cm^-1 / atm
    double E_low;    // cm^-1
    double n_air;
    double delta;    // cm^-1 / atm
    double inv_sqrt_M; // 1 / sqrt(M_amu)
    int    iso_idx;  // 0..n_iso-1
    int    pad;
};

// Weideman (1994) N=32 Faddeeva Re(w(z)) for Im(z) >= 0 (L = sqrt(32 / sqrt(2)) = 4.756828460010884)
// Precomputed polynomial coefficients a_0..a_31 passed in constant memory!
__constant__ double d_weideman_a[32];
__constant__ double d_weideman_L;

__device__ __forceinline__ double voigt_re_w(double x, double y) {
    // Weideman rational approximation:
    // Z = (L + i*z) / (L - i*z), where z = x + i*y -> i*z = -y + i*x
    // num = (L - y) + i*x,  den = (L + y) - i*x
    double L = d_weideman_L;
    double nr = L - y, ni = x;
    double dr = L + y, di = -x;
    double inv_d2 = 1.0 / (dr * dr + di * di);
    double Zr = (nr * dr + ni * di) * inv_d2;
    double Zi = (ni * dr - nr * di) * inv_d2;

    // Horner evaluation of P(Z) = sum_{n=0}^{31} a[n] * Z^(31-n) (coefficients stored highest-degree first)
    double pr = d_weideman_a[0];
    double pi = 0.0;
    #pragma unroll 8
    for (int n = 1; n < 32; ++n) {
        double tr = pr * Zr - pi * Zi + d_weideman_a[n];
        double ti = pr * Zi + pi * Zr;
        pr = tr; pi = ti;
    }
    // w(z) = (2 * P(Z) / (L - i*z)^2) + (1 / (sqrt(pi) * (L - i*z)))
    // Wait: exact Weideman eq (38): w(z) = 2*P(Z)/(L - i*z)^2 + 1/(sqrt(pi)*(L - i*z))
    // where 1/(L - i*z) = (dr - i*di) * inv_d2 = (L+y + i*x) * inv_d2
    double inv1_r = dr * inv_d2;
    double inv1_i = -di * inv_d2; // = x * inv_d2
    double inv2_r = inv1_r * inv1_r - inv1_i * inv1_i;
    double inv2_i = 2.0 * inv1_r * inv1_i;
    double re_w = 2.0 * (pr * inv2_r - pi * inv2_i) + 0.56418958354775628695 * inv1_r;
    return re_w;
}

__global__ void k_eval_voigt_grid(
    int N_nu, const double* __restrict__ nu_grid,
    int N_lines, const HitranLine* __restrict__ lines,
    int N_pt, const double* __restrict__ P_hpa, const double* __restrict__ T_k,
    int n_iso, const double* __restrict__ q_ratio, // [N_pt, n_iso] = Q(296)/Q(T)
    double vmr_self, double wing_cm1,
    double* __restrict__ out_sigma // [N_pt, N_nu]
) {
    int i_nu = blockIdx.x * blockDim.x + threadIdx.x;
    int i_pt = blockIdx.y;
    if (i_nu >= N_nu || i_pt >= N_pt) return;

    double nu = nu_grid[i_nu];
    double P_atm = P_hpa[i_pt] / 1013.25;
    double T = T_k[i_pt];
    const double T_ref = 296.0;
    const double c2 = 1.4387769;
    double invT_diff = 1.0 / T - 1.0 / T_ref;
    double T_ratio = T_ref / T;
    double sqrt_T = sqrt(T);
    const double sqrt_ln2 = 0.83255461115769775635;
    const double inv_sqrt_pi = 0.56418958354775628695;

    const double* qr = q_ratio + i_pt * n_iso;

    // Binary search for first line with nu0 >= nu - wing_cm1 (lines sorted by nu0!)
    double lo_nu = nu - wing_cm1;
    double hi_nu = nu + wing_cm1;
    int lo = 0, hi = N_lines;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (lines[mid].nu0 < lo_nu) lo = mid + 1;
        else hi = mid;
    }

    double sum = 0.0;
    for (int l = lo; l < N_lines; ++l) {
        HitranLine L = lines[l];
        if (L.nu0 > hi_nu) break;

        double nu_s = L.nu0 + L.delta * P_atm;
        double dnu = nu - nu_s;
        if (fabs(dnu) > wing_cm1) continue;

        double boltz = exp(-c2 * L.E_low * invT_diff);
        double stim = (1.0 - exp(-c2 * L.nu0 / T)) / (1.0 - exp(-c2 * L.nu0 / T_ref));
        double S_T = L.S0 * qr[L.iso_idx] * boltz * stim;

        double gamma_L = pow(T_ratio, L.n_air) * (L.g_air * (1.0 - vmr_self) + L.g_self * vmr_self) * P_atm;
        double alpha_D = 3.581163e-7 * nu_s * sqrt_T * L.inv_sqrt_M;
        double inv_aD = sqrt_ln2 / alpha_D;
        double x = dnu * inv_aD;
        double y = gamma_L * inv_aD;

        double V = voigt_re_w(x, y);
        sum += S_T * inv_aD * inv_sqrt_pi * V;
    }
    out_sigma[(size_t)i_pt * N_nu + i_nu] = (sum > 0.0) ? sum : 0.0;
}

extern "C" void gpu_eval_voigt_grid(
    int N_nu, const double* h_nu,
    int N_lines, const HitranLine* h_lines,
    int N_pt, const double* h_P, const double* h_T,
    int n_iso, const double* h_q_ratio,
    double vmr_self, double wing_cm1,
    const double* h_weideman_a, double weideman_L,
    double* h_out_sigma
) {
    CHECK_CUDA(cudaMemcpyToSymbol(d_weideman_a, h_weideman_a, 32 * sizeof(double)));
    CHECK_CUDA(cudaMemcpyToSymbol(d_weideman_L, &weideman_L, sizeof(double)));

    double *d_nu, *d_P, *d_T, *d_qr, *d_out;
    HitranLine* d_lines;
    CHECK_CUDA(cudaMalloc(&d_nu, N_nu * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_lines, N_lines * sizeof(HitranLine)));
    CHECK_CUDA(cudaMalloc(&d_P, N_pt * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_T, N_pt * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_qr, N_pt * n_iso * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)N_pt * N_nu * sizeof(double)));

    CHECK_CUDA(cudaMemcpy(d_nu, h_nu, N_nu * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lines, h_lines, N_lines * sizeof(HitranLine), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_P, h_P, N_pt * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_T, h_T, N_pt * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qr, h_q_ratio, N_pt * n_iso * sizeof(double), cudaMemcpyHostToDevice));

    dim3 blk(128, 1);
    dim3 grd((N_nu + 127) / 128, N_pt);
    k_eval_voigt_grid<<<grd, blk>>>(N_nu, d_nu, N_lines, d_lines, N_pt, d_P, d_T, n_iso, d_qr, vmr_self, wing_cm1, d_out);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpy(h_out_sigma, d_out, (size_t)N_pt * N_nu * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_nu); cudaFree(d_lines); cudaFree(d_P); cudaFree(d_T); cudaFree(d_qr); cudaFree(d_out);
}
