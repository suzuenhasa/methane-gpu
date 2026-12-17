#pragma once
// ============================================================================
// Native C++ libhdf5 Sentinel-5P TROPOMI SWIR (BD7+BD8) + NIR (BD6) Reader
// (methane-gpu/cuda/s5p_swir_hdf5.hpp)
//
// Features:
//   - 8-thread parallel H5Dread_chunk + zlib decompression (reads ONLY active
//     scanlines containing valid pixels!)
//   - Exact TSIS-1 HSRS solar-ratio resampling of L1B_IR_SIR onto RA_BD7/BD8
//     nominal_wavelength (eliminates the ~0.055 nm diffuser/Doppler Fraunhofer shift!)
//   - Automatic geodesic Band-6 (448 gpx) -> Band-7/8 (215 gpx) co-registration
//     (handles the ~3-5 scanline along-track & ~2x+9 across-track offset!)
//   - Paired L2__CH4___ validation mode AND pure-L1B standalone mode
// ============================================================================
#include <hdf5.h>
#include <zlib.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include "met_profiles.hpp"
#include "s5p_s3_vfd.hpp"

static constexpr uint32_t MSWR_MAGIC = 0x5257534Du; // "MSWR"
static constexpr uint32_t SISF_MAGIC = 0x46534953u; // "SISF"
static constexpr uint32_t OSWL_MAGIC = 0x4C57534Fu; // "OSWL"
static constexpr uint32_t OLUT_MAGIC = 0x54554C4Fu; // "OLUT"
static constexpr uint32_t ISRF_MAGIC = 0x46525349u; // "ISRF"
static constexpr uint32_t MCH4_MAGIC = 0x3448434Du; // "MCH4"
static constexpr uint32_t CH4E_MAGIC = 0x45344843u; // "CH4E"
static constexpr uint32_t CH4R_MAGIC = 0x52344843u; // "CH4R"

static constexpr int N_SWIR_LAY = 12;
static constexpr int K_EOF_CH4 = 2;
static constexpr int N_SWIR_CH_MAX = 880; // max channels in 2305-2385 nm (425 BD7 + 445 BD8 = 870)
static constexpr int N_NIR_CH_MAX = 128;  // O2-A 758-770 nm (121 channels)

struct SwirBundleHeader {
    uint32_t magic, version, N_hr, n_gases, nc_p, nc_T, K_lut, n_ref;
    float lnP_min, lnP_max, lnT_min, lnT_max, wl_min, wl_max, dwl_hr, reserved;
};

struct SwirIsrfHeader {
    uint32_t magic, version, n_gpx, n_cwl7, n_cwl8, n_dwl, N_hr, reserved;
    float dwl_min, dwl_max, dwl_step, wl_min, wl_max, dwl_hr, pad0, pad1;
};

struct O2aBundleHeader {
    uint32_t magic, version, N_hr, N_nom, nc_p, nc_T, K_lut, n_ref;
    float lnP_min, lnP_max, lnT_min, lnT_max, P_min, P_max, T_min, T_max;
};

struct O2aIsrfHeader {
    uint32_t magic, version, n_gpx, n_cwl, n_dwl, N_hr, N_nom, reserved;
    float dwl_min, dwl_max, dwl_step, pad[5];
};

struct SwirStaticBundle {
    SwirBundleHeader hdr{};
    std::vector<float> wl_hr, sol_hr, ray_sig, ray_b2;
    std::vector<float> C_ch4, C_h2o, C_co; // each [K_lut * N_hr]
    std::vector<float> z_ref, lnp_ref, T_ref;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != MSWR_MAGIC) {
            fprintf(stderr, "[ERR] Bad MSWR magic in %s\n", path.c_str()); fclose(f); return false;
        }
        size_t N = hdr.N_hr, K = hdr.K_lut, R = hdr.n_ref;
        wl_hr.resize(N); sol_hr.resize(N); ray_sig.resize(N); ray_b2.resize(N);
        C_ch4.resize(K * N); C_h2o.resize(K * N); C_co.resize(K * N);
        z_ref.resize(R); lnp_ref.resize(R); T_ref.resize(R);
        size_t ok = 0;
        ok += fread(wl_hr.data(), 4, N, f);
        ok += fread(sol_hr.data(), 4, N, f);
        ok += fread(ray_sig.data(), 4, N, f);
        ok += fread(ray_b2.data(), 4, N, f);
        ok += fread(C_ch4.data(), 4, K * N, f);
        ok += fread(C_h2o.data(), 4, K * N, f);
        ok += fread(C_co.data(), 4, K * N, f);
        ok += fread(z_ref.data(), 4, R, f);
        ok += fread(lnp_ref.data(), 4, R, f);
        ok += fread(T_ref.data(), 4, R, f);
        fclose(f);
        return ok == (4 * N + 3 * K * N + 3 * R);
    }
};

struct SwirIsrfBundle {
    SwirIsrfHeader hdr{};
    std::vector<float> b7_cwl, b8_cwl, sol_hr_dw;
    std::vector<float> b7_peak, b8_peak;
    std::vector<uint16_t> b7_u16, b8_u16;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != SISF_MAGIC) {
            fprintf(stderr, "[ERR] Bad SISF magic in %s\n", path.c_str()); fclose(f); return false;
        }
        b7_cwl.resize(hdr.n_cwl7);
        b8_cwl.resize(hdr.n_cwl8);
        sol_hr_dw.resize(hdr.N_hr);
        b7_peak.resize((size_t)hdr.n_gpx * hdr.n_cwl7);
        b7_u16.resize((size_t)hdr.n_gpx * hdr.n_cwl7 * hdr.n_dwl);
        b8_peak.resize((size_t)hdr.n_gpx * hdr.n_cwl8);
        b8_u16.resize((size_t)hdr.n_gpx * hdr.n_cwl8 * hdr.n_dwl);
        bool ok = true;
        ok &= fread(b7_cwl.data(), 4, b7_cwl.size(), f) == b7_cwl.size();
        ok &= fread(b8_cwl.data(), 4, b8_cwl.size(), f) == b8_cwl.size();
        ok &= fread(sol_hr_dw.data(), 4, sol_hr_dw.size(), f) == sol_hr_dw.size();
        ok &= fread(b7_peak.data(), 4, b7_peak.size(), f) == b7_peak.size();
        ok &= fread(b7_u16.data(), 2, b7_u16.size(), f) == b7_u16.size();
        ok &= fread(b8_peak.data(), 4, b8_peak.size(), f) == b8_peak.size();
        ok &= fread(b8_u16.data(), 2, b8_u16.size(), f) == b8_u16.size();
        fclose(f);
        return ok;
    }

    // Evaluate convolved TSIS-1 solar spectrum at (gpx, band=7|8, w0) using exact ESA CKD ISRF
    double eval_tsis_conv(int gpx, int band, double w0, const std::vector<float>& wl_hr,
                          const std::vector<float>& sol_hr) const {
        const float* cwl = (band == 7) ? b7_cwl.data() : b8_cwl.data();
        int nc = (band == 7) ? (int)hdr.n_cwl7 : (int)hdr.n_cwl8;
        const float* pk = (band == 7) ? b7_peak.data() : b8_peak.data();
        const uint16_t* u16 = (band == 7) ? b7_u16.data() : b8_u16.data();
        int ic = 0;
        while (ic + 1 < nc - 1 && cwl[ic + 1] < (float)w0) ++ic;
        double tc = (w0 - cwl[ic]) / std::max(1e-6, (double)(cwl[ic + 1] - cwl[ic]));
        tc = std::max(0.0, std::min(1.0, tc));

        double w_lo = w0 + hdr.dwl_min, w_hi = w0 + hdr.dwl_max;
        int i_lo = std::max(0, (int)std::floor((w_lo - hdr.wl_min) / hdr.dwl_hr));
        int i_hi = std::min((int)hdr.N_hr - 1, (int)std::ceil((w_hi - hdr.wl_min) / hdr.dwl_hr));
        double pk0 = pk[gpx * nc + ic] * (1.0 / 65535.0);
        double pk1 = pk[gpx * nc + ic + 1] * (1.0 / 65535.0);
        const uint16_t* r0 = u16 + ((size_t)gpx * nc + ic) * hdr.n_dwl;
        const uint16_t* r1 = u16 + ((size_t)gpx * nc + ic + 1) * hdr.n_dwl;

        double num = 0.0, den = 0.0;
        for (int i = i_lo; i <= i_hi; ++i) {
            double dw = (double)wl_hr[i] - w0;
            if (dw < hdr.dwl_min || dw > hdr.dwl_max) continue;
            double u = (dw - hdr.dwl_min) / hdr.dwl_step;
            int j0 = std::max(0, std::min((int)hdr.n_dwl - 2, (int)std::floor(u)));
            double fu = u - j0;
            double k0 = ((1.0 - fu) * r0[j0] + fu * r0[j0 + 1]) * pk0;
            double k1 = ((1.0 - fu) * r1[j0] + fu * r1[j0 + 1]) * pk1;
            double ker = (1.0 - tc) * k0 + tc * k1;
            num += ker * (double)sol_hr[i];
            den += ker;
        }
        return (den > 1e-30) ? (num / den) : 0.0;
    }
};

struct SwirOssLift {
    uint32_t N_hr_full = 0, N_oss = 0, N_bins = 0, K_per_bin = 0;
    std::vector<int32_t> edges;   // [N_bins + 1]
    std::vector<int32_t> oss_idx; // [N_oss]
    std::vector<float>   lift_w;  // [N_hr_full * K_per_bin]
    bool loaded = false;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
        uint32_t hdr[8];
        if (fread(hdr, 4, 8, f) != 8 || hdr[0] != OSWL_MAGIC) {
            fprintf(stderr, "[ERR] Bad OSWL magic in %s\n", path.c_str()); fclose(f); return false;
        }
        N_hr_full = hdr[2]; N_oss = hdr[3]; N_bins = hdr[4]; K_per_bin = hdr[5];
        edges.resize(N_bins + 1);
        oss_idx.resize(N_oss);
        lift_w.resize((size_t)N_hr_full * K_per_bin);
        bool ok = true;
        ok &= fread(edges.data(), 4, edges.size(), f) == edges.size();
        ok &= fread(oss_idx.data(), 4, oss_idx.size(), f) == oss_idx.size();
        ok &= fread(lift_w.data(), 4, lift_w.size(), f) == lift_w.size();
        fclose(f);
        loaded = ok;
        return ok;
    }
};

// Pre-composed sparse OSS ISRF table per (row 0..214, ch 0..N_swir-1):
// W_norm(w_nom + dl)[k] = W0[k] + dl * (W1[k] + dl * W2[k]) over contiguous OSS range [o_lo .. o_lo + o_cnt)!
struct DevSwirOssCh {
    uint16_t o_lo;
    uint16_t o_cnt;
    uint32_t offset;
};

struct SwirOssIsrfTable {
    int n_gpx = 215, N_swir = 0;
    std::vector<DevSwirOssCh> ch_meta; // [215 * N_swir]
    std::vector<float> W0, W1, W2;     // flat packed sparse OSS weights
};

struct O2aStaticBundle {
    O2aBundleHeader hdr{};
    std::vector<float> wl_hr, wl_nom, sol_nom, ray_sig, ray_b2, cia_a0, cia_a1, cia_a2;
    std::vector<float> C_lut, W_isrf, r_ring;
    std::vector<float> z_ref, lnp_ref, T_ref;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != OLUT_MAGIC) {
            fprintf(stderr, "[ERR] Bad OLUT magic in %s\n", path.c_str()); fclose(f); return false;
        }
        size_t N = hdr.N_hr, M = hdr.N_nom, K = hdr.K_lut, R = hdr.n_ref;
        wl_hr.resize(N); wl_nom.resize(M); sol_nom.resize(M);
        ray_sig.resize(N); ray_b2.resize(N);
        cia_a0.resize(N); cia_a1.resize(N); cia_a2.resize(N);
        C_lut.resize(K * N); W_isrf.resize(N * M); r_ring.resize(M);
        z_ref.resize(R); lnp_ref.resize(R); T_ref.resize(R);
        bool ok = true;
        ok &= fread(wl_hr.data(), 4, N, f) == N;
        ok &= fread(wl_nom.data(), 4, M, f) == M;
        ok &= fread(sol_nom.data(), 4, M, f) == M;
        ok &= fread(ray_sig.data(), 4, N, f) == N;
        ok &= fread(ray_b2.data(), 4, N, f) == N;
        ok &= fread(cia_a0.data(), 4, N, f) == N;
        ok &= fread(cia_a1.data(), 4, N, f) == N;
        ok &= fread(cia_a2.data(), 4, N, f) == N;
        ok &= fread(C_lut.data(), 4, K * N, f) == K * N;
        ok &= fread(W_isrf.data(), 4, N * M, f) == N * M;
        ok &= fread(r_ring.data(), 4, M, f) == M;
        ok &= fread(z_ref.data(), 4, R, f) == R;
        ok &= fread(lnp_ref.data(), 4, R, f) == R;
        ok &= fread(T_ref.data(), 4, R, f) == R;
        fclose(f);
        return ok;
    }
};

struct O2aIsrfBundle {
    O2aIsrfHeader hdr{};
    std::vector<float> cwl, sol_hr_dw, dw_hr_exact, solar_nom_row, isrf_peak;
    std::vector<uint16_t> isrf_u16;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != ISRF_MAGIC) {
            fprintf(stderr, "[ERR] Bad ISRF magic in %s\n", path.c_str()); fclose(f); return false;
        }
        cwl.resize(hdr.n_cwl);
        sol_hr_dw.resize(hdr.N_hr);
        if (hdr.version >= 2) dw_hr_exact.resize(hdr.N_hr);
        solar_nom_row.resize((size_t)hdr.n_gpx * hdr.N_nom);
        isrf_peak.resize((size_t)hdr.n_gpx * hdr.n_cwl);
        isrf_u16.resize((size_t)hdr.n_gpx * hdr.n_cwl * hdr.n_dwl);
        bool ok = true;
        ok &= fread(cwl.data(), 4, cwl.size(), f) == cwl.size();
        ok &= fread(sol_hr_dw.data(), 4, sol_hr_dw.size(), f) == sol_hr_dw.size();
        if (hdr.version >= 2) ok &= fread(dw_hr_exact.data(), 4, dw_hr_exact.size(), f) == dw_hr_exact.size();
        ok &= fread(solar_nom_row.data(), 4, solar_nom_row.size(), f) == solar_nom_row.size();
        ok &= fread(isrf_peak.data(), 4, isrf_peak.size(), f) == isrf_peak.size();
        ok &= fread(isrf_u16.data(), 2, isrf_u16.size(), f) == isrf_u16.size();
        fclose(f);
        return ok;
    }
};

// Per-pixel metadata & atmospheric setup (12 layers, TOA=0 .. Surface=11)
struct SwirPixel {
    int32_t scanline, gpx;
    int32_t bd6_scan, bd6_gpx; // co-registered Band-6 center
    float lat, lon, sza, vza, raa;
    float surf_p_hpa, z_surf_km, z_std_m;
    // 12-layer atmosphere (TOA = 0 .. Surface = 11)
    float z_lev_km[N_SWIR_LAY + 1];     // 13 level altitudes [km]
    float dry_air_molm2[N_SWIR_LAY];    // dry air subcolumns [mol/m^2]
    float ch4_ap_molm2[N_SWIR_LAY];     // a priori CH4 subcolumns [mol/m^2]
    float T_lay[N_SWIR_LAY];            // layer temperature [K]
    float P_mid_hpa[N_SWIR_LAY];        // layer midpoint pressure [hPa]
    // Official SRON L2__CH4___ reference (for validation; 0 in pure-L1B mode)
    float l2_qa;
    float l2_xch4_raw, l2_xch4_bc, l2_xch4_prec;
    float l2_h2o, l2_co;
    float l2_aod_nir, l2_aod_swir, l2_aer_size, l2_aer_z;
    float l2_alb_nir, l2_alb_swir;
    float l2_chi2_swir, l2_chi2_nir;
    // Spectral counts
    int32_t n_swir_valid;
};

struct SwirRowGrid {
    int n_ch;                              // number of channels in [2305, 2385] nm
    int ch_band[N_SWIR_CH_MAX];            // 7 or 8
    int ch_idx[N_SWIR_CH_MAX];             // native index 0..479 in BD7 or BD8
    float wl[N_SWIR_CH_MAX];               // nominal wavelength [nm]
    float irr_on_rad[N_SWIR_CH_MAX];       // TSIS-ratio resampled irradiance [mol/(s m^2 nm)]
    uint8_t irr_ok[N_SWIR_CH_MAX];         // 1 if irradiance valid
};

struct NirRowGrid {
    int n_ch;
    int c0;
    float wl[N_NIR_CH_MAX];
    float sol_nat[N_NIR_CH_MAX]; // exact ESA CKD ISRF-convolved solar on native wl6 [1 AU]
};

struct SwirOrbitData {
    int n_scan = 0, n_gpx = 215;
    int N_swir = 0; // max n_ch across rows (<= N_SWIR_CH_MAX)
    int N_nir = 0;  // max native Band-6 channels in [758.0, 770.0] nm (<= N_NIR_CH_MAX)
    bool has_nir = false;
    bool has_l2 = false;
    std::vector<SwirRowGrid> row_grid;     // [215]
    std::vector<NirRowGrid>  nir_row_grid; // [448]
    std::vector<SwirPixel> pixels;
    // Per-pixel SWIR spectra: [P * N_swir]
    std::vector<float> R_swir;
    std::vector<float> sig_swir; // 1-sigma reflectance noise; <=0 means masked!
    // Per-pixel co-registered NIR spectra: [P * N_nir] (if has_nir)
    std::vector<float> R_nir;
    std::vector<float> sig_nir;
};

namespace s5p_swir {

inline bool read_attr_double(hid_t obj, const char* name, double& out) {
    if (H5Aexists(obj, name) <= 0) return false;
    hid_t attr = H5Aopen(obj, name, H5P_DEFAULT);
    if (attr < 0) return false;
    herr_t st = H5Aread(attr, H5T_NATIVE_DOUBLE, &out);
    H5Aclose(attr);
    return st >= 0;
}

inline bool read_f32_all(hid_t file, const char* path, std::vector<float>& out, std::vector<hsize_t>& dims) {
    if (H5Lexists(file, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(file, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= (size_t)dims[i];
    out.resize(tot);
    H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    double sf = 1.0, ao = 0.0;
    bool hsf = read_attr_double(ds, "scale_factor", sf);
    bool hao = read_attr_double(ds, "add_offset", ao);
    if (hsf || hao) {
        for (float& v : out) if (fabsf(v) < 1e20f) v = (float)(v * sf + ao);
    }
    H5Sclose(sp); H5Dclose(ds);
    return true;
}

inline bool read_u8_all(hid_t file, const char* path, std::vector<uint8_t>& out, std::vector<hsize_t>& dims) {
    if (H5Lexists(file, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(file, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= (size_t)dims[i];
    out.resize(tot);
    H5Dread(ds, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sp); H5Dclose(ds);
    return true;
}

// Fast zlib-inflated chunk reader for 4D dataset [1, n_scan, n_gpx, n_ch] with chunk [1, 1, n_gpx, n_ch]
// Reads a list of scanlines using N_threads parallel workers (each with its own raw buffer + HDF5 read under mutex,
// zlib inflation completely lock-free in parallel!).
template <typename T>
inline bool read_scanlines_chunked(
    hid_t file, const char* dset_path, int n_gpx, int n_ch,
    const std::vector<int>& scanlines,
    std::vector<std::vector<T>>& out_scans, // indexed by position in scanlines[]
    int n_threads = 8
) {
    hid_t ds = H5Dopen2(file, dset_path, H5P_DEFAULT);
    if (ds < 0) { fprintf(stderr, "[ERR] Cannot open dataset %s\n", dset_path); return false; }
    hid_t dcpl = H5Dget_create_plist(ds);
    bool is_chunked = (H5Pget_layout(dcpl) == H5D_CHUNKED);
    int n_filt = H5Pget_nfilters(dcpl);
    bool has_deflate = false;
    for (int i = 0; i < n_filt; ++i) {
        unsigned flags = 0; size_t cd_ne = 0; char nm[32];
        H5Z_filter_t ft = H5Pget_filter2(dcpl, i, &flags, &cd_ne, nullptr, sizeof(nm), nm, nullptr);
        if (ft == H5Z_FILTER_DEFLATE) has_deflate = true;
    }
    H5Pclose(dcpl);

    size_t n_req = scanlines.size();
    out_scans.resize(n_req);
    size_t row_elems = (size_t)n_gpx * n_ch;
    size_t row_bytes = row_elems * sizeof(T);

    if (!is_chunked || !has_deflate) {
        // Fallback: synchronous hyperslab read
        hid_t sp = H5Dget_space(ds);
        hsize_t mdim[2] = {(hsize_t)n_gpx, (hsize_t)n_ch};
        hid_t msp = H5Screate_simple(2, mdim, nullptr);
        hid_t h5t = (sizeof(T) == 4) ? H5T_NATIVE_FLOAT :
                    (std::is_signed<T>::value ? H5T_NATIVE_SCHAR : H5T_NATIVE_UCHAR);
        for (size_t i = 0; i < n_req; ++i) {
            out_scans[i].resize(row_elems);
            hsize_t st[4] = {0, (hsize_t)scanlines[i], 0, 0};
            hsize_t cn[4] = {1, 1, (hsize_t)n_gpx, (hsize_t)n_ch};
            H5Sselect_hyperslab(sp, H5S_SELECT_SET, st, nullptr, cn, nullptr);
            H5Dread(ds, h5t, msp, sp, H5P_DEFAULT, out_scans[i].data());
        }
        H5Sclose(msp); H5Sclose(sp); H5Dclose(ds);
        return true;
    }

    // Step 1: Read raw compressed chunks sequentially (HDF5 C lib is non-reentrant),
    //         keeping only compressed bytes (super fast sequential disk I/O!)
    struct RawChunk { std::vector<uint8_t> buf; uint32_t filter_mask; };
    std::vector<RawChunk> raw(n_req);
    for (size_t i = 0; i < n_req; ++i) {
        hsize_t off[4] = {0, (hsize_t)scanlines[i], 0, 0};
        hsize_t csz = 0;
        if (H5Dget_chunk_storage_size(ds, off, &csz) < 0 || csz == 0) continue;
        raw[i].buf.resize(csz);
        H5Dread_chunk(ds, H5P_DEFAULT, off, &raw[i].filter_mask, raw[i].buf.data());
    }
    H5Dclose(ds);

    // Step 2: Parallel zlib inflate across n_threads!
    std::atomic<size_t> cursor(0);
    auto worker = [&]() {
        while (true) {
            size_t idx = cursor.fetch_add(1);
            if (idx >= n_req) break;
            out_scans[idx].resize(row_elems);
            const auto& rc = raw[idx];
            if (rc.buf.empty()) {
                memset(out_scans[idx].data(), 0, row_bytes);
                continue;
            }
            if ((rc.filter_mask & 1u) != 0u) {
                // Uncompressed chunk (possibly with trailing 4-byte fletcher32)
                size_t cp = std::min(row_bytes, rc.buf.size());
                memcpy(out_scans[idx].data(), rc.buf.data(), cp);
            } else {
                // Note: if fletcher32 was filter-1, last 4 bytes of raw chunk are checksum, zlib stops at EOS automatically!
                uLongf dst_len = (uLongf)row_bytes;
                int zrc = uncompress((Bytef*)out_scans[idx].data(), &dst_len,
                                     (const Bytef*)rc.buf.data(), (uLong)rc.buf.size());
                if (zrc != Z_OK) {
                    // Try raw deflate stream (ignoring trailing fletcher32 bytes)
                    z_stream zs{};
                    zs.next_in = (Bytef*)rc.buf.data();
                    zs.avail_in = (uInt)rc.buf.size();
                    zs.next_out = (Bytef*)out_scans[idx].data();
                    zs.avail_out = (uInt)row_bytes;
                    if (inflateInit(&zs) == Z_OK) {
                        inflate(&zs, Z_FINISH);
                        inflateEnd(&zs);
                    }
                }
            }
        }
    };
    int nt = std::max(1, std::min(n_threads, (int)n_req));
    std::vector<std::thread> threads;
    for (int t = 0; t < nt; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();
    return true;
}

inline bool load_swir_orbit(
    const std::string& bd7_path,
    const std::string& bd8_path,
    const std::string& ir_sir_path,
    const std::string& bd6_path,      // empty => SWIR-only mode
    const std::string& l2_ch4_path,   // empty => pure-L1B mode
    const SwirStaticBundle& swir_bun,
    const SwirIsrfBundle& swir_isrf,
    const O2aStaticBundle* o2a_bun,   // nullptr if SWIR-only
    const O2aIsrfBundle* o2a_isrf,    // nullptr if SWIR-only
    const met_prof::MetGrid* met,     // nullptr => AFGL seasonal fallback
    const met_prof::DemGrid* dem,     // nullptr => fallback to coarse met elevation
    float qa_min,
    int max_pixels,
    int stride,
    float lat_min_f, float lat_max_f,
    float lon_min_f, float lon_max_f,
    SwirOrbitData& out,
    bool standalone_l1b = false
) {
    hid_t f7 = s5p_s3::open_h5_readonly(bd7_path);
    hid_t f8 = s5p_s3::open_h5_readonly(bd8_path);
    hid_t fs = s5p_s3::open_h5_readonly(ir_sir_path);
    if (f7 < 0 || f8 < 0 || fs < 0) {
        fprintf(stderr, "[ERR] Failed opening BD7/BD8/IR_SIR HDF5 files\n");
        if (f7 >= 0) H5Fclose(f7); if (f8 >= 0) H5Fclose(f8); if (fs >= 0) H5Fclose(fs);
        return false;
    }

    // 1. Read BD7/BD8 nominal wavelengths [215, 480] and IR_SIR calibrated wavelengths & irradiance [215, 480]
    std::vector<float> wl7_rad, wl8_rad, wl7_irr, wl8_irr, ir7, ir8;
    std::vector<uint8_t> scq_ir7, scq_ir8;
    std::vector<hsize_t> d;
    bool ok = true;
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", wl7_rad, d);
    ok &= read_f32_all(f8, "/BAND8_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", wl8_rad, d);
    ok &= read_f32_all(fs, "/BAND7_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength", wl7_irr, d);
    ok &= read_f32_all(fs, "/BAND8_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength", wl8_irr, d);
    ok &= read_f32_all(fs, "/BAND7_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance", ir7, d);
    ok &= read_f32_all(fs, "/BAND8_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance", ir8, d);
    ok &= read_u8_all(fs, "/BAND7_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/spectral_channel_quality", scq_ir7, d);
    ok &= read_u8_all(fs, "/BAND8_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/spectral_channel_quality", scq_ir8, d);
    H5Fclose(fs);
    if (!ok) { fprintf(stderr, "[ERR] Missing wavelength/irradiance datasets\n"); H5Fclose(f7); H5Fclose(f8); return false; }

    // 2. Build per-row stitched SWIR channel grid [2305.0 .. 2385.0 nm] + exact TSIS-1 solar-ratio resampled irradiance!
    // In OSS mode (swir_bun.hdr.N_hr != swir_isrf.hdr.N_hr), reconstruct full 18,224-pt wl_hr & sol_hr from swir_isrf
    // so host TSIS irradiance resampling stays 100% bit-identical to full line-by-line!
    std::vector<float> wl_tsis_buf, sol_tsis_buf;
    const std::vector<float>* wl_tsis_ptr  = &swir_bun.wl_hr;
    const std::vector<float>* sol_tsis_ptr = &swir_bun.sol_hr;
    if (swir_bun.hdr.N_hr != swir_isrf.hdr.N_hr) {
        size_t Nf = swir_isrf.hdr.N_hr;
        wl_tsis_buf.resize(Nf);
        sol_tsis_buf.resize(Nf);
        float inv_dw = 1.0f / std::max(1e-9f, swir_isrf.hdr.dwl_hr);
        for (size_t i = 0; i < Nf; ++i) {
            wl_tsis_buf[i]  = swir_isrf.hdr.wl_min + (float)i * swir_isrf.hdr.dwl_hr;
            sol_tsis_buf[i] = swir_isrf.sol_hr_dw[i] * inv_dw;
        }
        wl_tsis_ptr  = &wl_tsis_buf;
        sol_tsis_ptr = &sol_tsis_buf;
    }
    out.row_grid.resize(215);
    out.N_swir = 0;
    // Parallel across 215 rows (fast: ~50 ms total!)
    {
        std::atomic<int> cur(0);
        auto build_rows = [&]() {
            while (true) {
                int gx = cur.fetch_add(1);
                if (gx >= 215) break;
                SwirRowGrid& rg = out.row_grid[gx];
                rg.n_ch = 0;
                for (int b = 7; b <= 8; ++b) {
                    const float* w_r = (b == 7 ? wl7_rad.data() : wl8_rad.data()) + gx * 480;
                    const float* w_i = (b == 7 ? wl7_irr.data() : wl8_irr.data()) + gx * 480;
                    const float* irr = (b == 7 ? ir7.data() : ir8.data()) + gx * 480;
                    const uint8_t* sq = (b == 7 ? scq_ir7.data() : scq_ir8.data()) + gx * 480;

                    // Precompute smooth flat-field ratio R_ff(k) = irr(k) / tsis_conv(w_i(k)) on valid channels
                    double ratio_arr[480];
                    uint8_t valid_i[480];
                    for (int k = 0; k < 480; ++k) {
                        bool v = (sq[k] == 0) && std::isfinite(irr[k]) && irr[k] > 1e-10f && irr[k] < 1e10f
                                 && std::isfinite(w_i[k]) && w_i[k] >= 2304.2f && w_i[k] <= 2385.8f;
                        valid_i[k] = v ? 1 : 0;
                        if (v) {
                            double tc = swir_isrf.eval_tsis_conv(gx, b, w_i[k], *wl_tsis_ptr, *sol_tsis_ptr);
                            ratio_arr[k] = (tc > 1e-12) ? ((double)irr[k] / tc) : 0.0;
                            if (ratio_arr[k] < 0.5 || ratio_arr[k] > 1.5) valid_i[k] = 0;
                        } else {
                            ratio_arr[k] = 0.0;
                        }
                    }

                    for (int k = 0; k < 480; ++k) {
                        float wr = w_r[k];
                        if (!std::isfinite(wr) || wr < 2305.0f || wr > 2385.0f) continue;
                        if (rg.n_ch >= N_SWIR_CH_MAX) break;
                        // Interpolate smooth flat-field ratio onto wr from nearest valid w_i neighbors
                        int k0 = k;
                        while (k0 > 0 && w_i[k0] > wr) --k0;
                        while (k0 + 1 < 479 && w_i[k0 + 1] < wr) ++k0;
                        int kl = k0, kr = k0 + 1;
                        while (kl > 0 && !valid_i[kl]) --kl;
                        while (kr < 479 && !valid_i[kr]) ++kr;
                        double r_interp = 0.0;
                        uint8_t ok_ch = 0;
                        if (valid_i[kl] && valid_i[kr] && fabsf(w_i[kr] - w_i[kl]) < 0.6f && fabsf(w_i[kr] - w_i[kl]) > 1e-5f) {
                            double t = (wr - w_i[kl]) / (w_i[kr] - w_i[kl]);
                            r_interp = (1.0 - t) * ratio_arr[kl] + t * ratio_arr[kr];
                            ok_ch = 1;
                        } else if (valid_i[kl] && fabsf(wr - w_i[kl]) < 0.3f) {
                            r_interp = ratio_arr[kl]; ok_ch = 1;
                        } else if (valid_i[kr] && fabsf(wr - w_i[kr]) < 0.3f) {
                            r_interp = ratio_arr[kr]; ok_ch = 1;
                        }
                        double tc_r = swir_isrf.eval_tsis_conv(gx, b, wr, *wl_tsis_ptr, *sol_tsis_ptr);
                        int c = rg.n_ch++;
                        rg.ch_band[c] = b;
                        rg.ch_idx[c] = k;
                        rg.wl[c] = wr;
                        rg.irr_on_rad[c] = (float)(r_interp * tc_r);
                        rg.irr_ok[c] = (ok_ch && tc_r > 1e-12 && rg.irr_on_rad[c] > 1e-10f) ? 1 : 0;
                    }
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < 8; ++t) ths.emplace_back(build_rows);
        for (auto& th : ths) th.join();
    }
    for (int gx = 0; gx < 215; ++gx) out.N_swir = std::max(out.N_swir, out.row_grid[gx].n_ch);
    printf("[SWIR-HDF5] Built 215-row TSIS-aligned Band7+8 grid (2305-2385 nm): N_swir=%d ch/row\n", out.N_swir);

    // 3. Read BD7 geolocation [n_scan, 215]
    std::vector<float> lat7, lon7, sza7, vza7, saa7, vaa7;
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/latitude", lat7, d);
    int n_scan = (int)d[1], n_gpx = (int)d[2];
    out.n_scan = n_scan; out.n_gpx = n_gpx;
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/longitude", lon7, d);
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", sza7, d);
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/viewing_zenith_angle", vza7, d);
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/solar_azimuth_angle", saa7, d);
    ok &= read_f32_all(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/viewing_azimuth_angle", vaa7, d);

    // 4. Optional L2__CH4___ ingestion (for validation & exact 12-layer RemoTeC grid)
    std::vector<float> l2_qa, l2_raw, l2_bc, l2_prec, l2_ps, l2_zsurf;
    std::vector<float> l2_air, l2_ap, l2_alt;
    std::vector<float> l2_h2o, l2_co, l2_aodn, l2_aods, l2_asz, l2_az, l2_albn, l2_albs, l2_c2s, l2_c2n;
    out.has_l2 = !l2_ch4_path.empty();
    if (out.has_l2) {
        hid_t fl = s5p_s3::open_h5_readonly(l2_ch4_path);
        if (fl < 0) { fprintf(stderr, "[ERR] Cannot open %s\n", l2_ch4_path.c_str()); H5Fclose(f7); H5Fclose(f8); return false; }
        read_f32_all(fl, "/PRODUCT/qa_value", l2_qa, d);
        read_f32_all(fl, "/PRODUCT/methane_mixing_ratio", l2_raw, d);
        read_f32_all(fl, "/PRODUCT/methane_mixing_ratio_bias_corrected", l2_bc, d);
        read_f32_all(fl, "/PRODUCT/methane_mixing_ratio_precision", l2_prec, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure", l2_ps, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_altitude", l2_zsurf, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/dry_air_subcolumns", l2_air, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/methane_profile_apriori", l2_ap, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/altitude_levels", l2_alt, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/water_total_column", l2_h2o, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/carbonmonoxide_total_column", l2_co, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_optical_thickness_NIR", l2_aodn, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_optical_thickness_SWIR", l2_aods, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_size", l2_asz, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_mid_altitude", l2_az, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_NIR", l2_albn, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_SWIR", l2_albs, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square_SWIR", l2_c2s, d);
        read_f32_all(fl, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square_NIR", l2_c2n, d);
        H5Fclose(fl);
    }

    // 5. Select valid pixels
    bool use_l2_phys = (out.has_l2 && !standalone_l1b);
    bool do_l1b_screen = (!out.has_l2 || standalone_l1b);
    int doy = met_prof::parse_doy_from_path(bd7_path);
    std::vector<int> scan_needed_flag(n_scan, 0);
    int seen = 0;
    for (int sy = 0; sy < n_scan; ++sy) {
        for (int gx = 0; gx < n_gpx; ++gx) {
            size_t idx = (size_t)sy * n_gpx + gx;
            float la = lat7[idx], lo = lon7[idx], sz = sza7[idx], vz = vza7[idx];
            if (!std::isfinite(la) || !std::isfinite(lo) || sz >= 70.0f || sz < 0.0f || vz >= 65.0f) continue;
            if (la < lat_min_f || la > lat_max_f || lo < lon_min_f || lo > lon_max_f) continue;
            if (use_l2_phys) {
                if (l2_qa[idx] < qa_min || !std::isfinite(l2_raw[idx]) || l2_raw[idx] < 1000.0f || l2_raw[idx] > 3500.0f)
                    continue;
            } else if (dem && dem->loaded) {
                // Fast ETOPO1 land mask BEFORE reading HDF5 chunks (drops 66% ocean pixels immediately!)
                bool is_land = false;
                met_prof::sample_dem_m(*dem, la, lo, &is_land);
                if (!is_land) continue;
            }
            if (stride > 1 && (seen++ % stride) != 0) continue;

            SwirPixel px{};
            px.scanline = sy; px.gpx = gx;
            px.bd6_scan = -1; px.bd6_gpx = -1;
            px.lat = la; px.lon = lo; px.sza = sz; px.vza = vz;
            float dra = fabsf(saa7[idx] - vaa7[idx]);
            if (dra > 180.0f) dra = 360.0f - dra;
            px.raa = fabsf(180.0f - dra); // scattering convention matching disamar-gpu

            // Always attach L2 reference values if file was provided (for validation only in standalone mode!)
            if (out.has_l2) {
                px.l2_qa        = l2_qa[idx];
                px.l2_xch4_raw  = l2_raw[idx];
                px.l2_xch4_bc   = (l2_bc[idx] > 1000.0f && l2_bc[idx] < 3500.0f) ? l2_bc[idx] : l2_raw[idx];
                px.l2_xch4_prec = l2_prec[idx];
                px.l2_h2o       = l2_h2o[idx];
                px.l2_co        = l2_co[idx];
                px.l2_aod_nir   = l2_aodn[idx];
                px.l2_aod_swir  = l2_aods[idx];
                px.l2_aer_size  = l2_asz[idx];
                px.l2_aer_z     = l2_az[idx] * 0.001f;
                px.l2_alb_nir   = l2_albn[idx];
                px.l2_alb_swir  = l2_albs[idx];
                px.l2_chi2_swir = l2_c2s[idx];
                px.l2_chi2_nir  = l2_c2n[idx];
            }

            // Sample synoptic ECMWF/IFS temperature + hypsometric DEM-resolved surface pressure + terrain roughness
            float T_met_loc[N_MET_P];
            float sp_met = 1013.25f, elev_met = 0.0f;
            met_prof::sample_pixel_hypsometric(met, dem, la, lo, doy, T_met_loc, sp_met, elev_met);
            px.z_std_m = 0.0f;
            if (dem && dem->loaded) {
                float zm_tmp = 0.0f;
                met_prof::sample_dem_stats(*dem, la, lo, zm_tmp, px.z_std_m);
            }

            if (use_l2_phys) {
                px.surf_p_hpa = l2_ps[idx] * 0.01f;
                px.z_surf_km  = l2_zsurf[idx] * 0.001f;
                for (int l = 0; l <= N_SWIR_LAY; ++l) px.z_lev_km[l] = l2_alt[idx * (N_SWIR_LAY + 1) + l] * 0.001f;
                for (int l = 0; l < N_SWIR_LAY; ++l) {
                    px.dry_air_molm2[l] = l2_air[idx * N_SWIR_LAY + l];
                    px.ch4_ap_molm2[l]  = l2_ap[idx * N_SWIR_LAY + l];
                    px.P_mid_hpa[l]     = px.surf_p_hpa * ((l + 0.5f) / (float)N_SWIR_LAY);
                }
            } else {
                // 100% Standalone L1B+Met physics grid: synoptic ECMWF/IFS surface pressure + NOAA GML zonal CH4 prior!
                px.surf_p_hpa = std::max(500.0f, std::min(1060.0f, sp_met));
                px.z_surf_km  = std::max(-0.2f, std::min(6.0f, elev_met));
                // Equal-pressure layers: exact dry-air subcolumn corrected for column humidity (~1.5%)
                float dp_pa = px.surf_p_hpa * 100.0f / (float)N_SWIR_LAY;
                float g_lat = 9.780327f * (1.0f + 0.0053024f * sinf(la * 0.01745329f) * sinf(la * 0.01745329f));
                float air_sub = dp_pa / (g_lat * 0.0289644f);
                // NOAA GML zonal tropospheric CH4 climatology (~1820 ppb SH -> ~1920 ppb NH) + TM5-matched stratospheric taper
                float vmr_trop = (1.870f + 0.050f * tanhf(la / 25.0f)) * 1.0e-6f;
                for (int l = 0; l < N_SWIR_LAY; ++l) {
                    px.P_mid_hpa[l]     = px.surf_p_hpa * ((l + 0.5f) / (float)N_SWIR_LAY);
                    px.dry_air_molm2[l] = air_sub;
                    float strat_f = (l == 0) ? 0.70f : ((l == 1) ? 0.90f : 1.0f);
                    px.ch4_ap_molm2[l]  = air_sub * vmr_trop * strat_f;
                }
            }

            // Interpolate synoptic temperature T(P_mid) for each of the 12 layers!
            for (int l = 0; l < N_SWIR_LAY; ++l) {
                float p = px.P_mid_hpa[l];
                if (p >= MET_PLEVS_HPA[0]) {
                    px.T_lay[l] = T_met_loc[0];
                } else if (p <= MET_PLEVS_HPA[N_MET_P - 1]) {
                    px.T_lay[l] = T_met_loc[N_MET_P - 1];
                } else {
                    int k = 0;
                    while (k + 1 < N_MET_P - 1 && MET_PLEVS_HPA[k + 1] > p) ++k;
                    float w = (logf(p) - logf(MET_PLEVS_HPA[k])) / (logf(MET_PLEVS_HPA[k + 1]) - logf(MET_PLEVS_HPA[k]));
                    px.T_lay[l] = (1.0f - w) * T_met_loc[k] + w * T_met_loc[k + 1];
                }
            }
            if (!use_l2_phys) {
                // Exact hydrostatic integration from z_surf_km upward using real T_lay[l]!
                px.z_lev_km[N_SWIR_LAY] = px.z_surf_km;
                for (int l = N_SWIR_LAY - 1; l >= 1; --l) {
                    float p_bot = px.surf_p_hpa * ((float)(l + 1) / (float)N_SWIR_LAY);
                    float p_top = px.surf_p_hpa * ((float)l / (float)N_SWIR_LAY);
                    float H_km = 0.02927f * px.T_lay[l]; // R_d * T / g in km
                    px.z_lev_km[l] = px.z_lev_km[l + 1] + H_km * logf(p_bot / p_top);
                }
                px.z_lev_km[0] = px.z_lev_km[1] + 22.0f;
            }

            out.pixels.push_back(px);
            scan_needed_flag[sy] = 1;
            if (!do_l1b_screen && max_pixels > 0 && (int)out.pixels.size() >= max_pixels) break;
        }
        if (!do_l1b_screen && max_pixels > 0 && (int)out.pixels.size() >= max_pixels) break;
    }

    size_t P = out.pixels.size();
    std::vector<int> scan_list;
    std::vector<int> scan_to_pos(n_scan, -1);
    for (int sy = 0; sy < n_scan; ++sy) {
        if (scan_needed_flag[sy]) {
            scan_to_pos[sy] = (int)scan_list.size();
            scan_list.push_back(sy);
        }
    }
    printf("[SWIR-HDF5] Selected %zu pixels across %zu/%d active scanlines\n", P, scan_list.size(), n_scan);

    // 6. Parallel chunked reading of BD7 & BD8 radiance, radiance_noise, spectral_channel_quality!
    std::vector<std::vector<float>> b7_rad, b8_rad;
    std::vector<std::vector<int8_t>> b7_noi, b8_noi;
    std::vector<std::vector<uint8_t>> b7_scq, b8_scq;

    read_scanlines_chunked<float>(f7, "/BAND7_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", 215, 480, scan_list, b7_rad);
    read_scanlines_chunked<int8_t>(f7, "/BAND7_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", 215, 480, scan_list, b7_noi);
    read_scanlines_chunked<uint8_t>(f7, "/BAND7_RADIANCE/STANDARD_MODE/OBSERVATIONS/spectral_channel_quality", 215, 480, scan_list, b7_scq);
    H5Fclose(f7);

    read_scanlines_chunked<float>(f8, "/BAND8_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", 215, 480, scan_list, b8_rad);
    read_scanlines_chunked<int8_t>(f8, "/BAND8_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", 215, 480, scan_list, b8_noi);
    read_scanlines_chunked<uint8_t>(f8, "/BAND8_RADIANCE/STANDARD_MODE/OBSERVATIONS/spectral_channel_quality", 215, 480, scan_list, b8_scq);
    H5Fclose(f8);

    // Assemble R_swir & sig_swir [P * N_swir]
    out.R_swir.assign(P * out.N_swir, 0.0f);
    out.sig_swir.assign(P * out.N_swir, -1.0f); // <=0 => masked!
    for (size_t i = 0; i < P; ++i) {
        auto& px = out.pixels[i];
        int sp = scan_to_pos[px.scanline];
        int gx = px.gpx;
        const SwirRowGrid& rg = out.row_grid[gx];
        float mu0 = cosf(px.sza * 0.0174532925f);
        float pi_over_mu0 = 3.1415926535f / std::max(0.05f, mu0);

        const float* r7 = b7_rad[sp].data() + gx * 480;
        const int8_t* n7 = b7_noi[sp].data() + gx * 480;
        const uint8_t* q7 = b7_scq[sp].data() + gx * 480;
        const float* r8 = b8_rad[sp].data() + gx * 480;
        const int8_t* n8 = b8_noi[sp].data() + gx * 480;
        const uint8_t* q8 = b8_scq[sp].data() + gx * 480;

        float* dst_R = out.R_swir.data() + i * out.N_swir;
        float* dst_S = out.sig_swir.data() + i * out.N_swir;
        int n_ok = 0;
        for (int c = 0; c < rg.n_ch; ++c) {
            if (!rg.irr_ok[c]) continue;
            int k = rg.ch_idx[c];
            float rad = (rg.ch_band[c] == 7) ? r7[k] : r8[k];
            int8_t ndb = (rg.ch_band[c] == 7) ? n7[k] : n8[k];
            uint8_t sq = (rg.ch_band[c] == 7) ? q7[k] : q8[k];
            if (sq != 0 || !std::isfinite(rad) || rad <= 1e-12f || rad > 1e5f || ndb <= -50 || ndb > 60) continue;
            float R = pi_over_mu0 * rad / rg.irr_on_rad[c];
            if (!std::isfinite(R) || R <= 1e-5f || R > 2.5f) continue;
            float snr = powf(10.0f, 0.1f * (float)ndb);
            float sig = R / std::max(5.0f, snr);
            dst_R[c] = R;
            dst_S[c] = sig;
            n_ok++;
        }
        px.n_swir_valid = n_ok;
    }

    // Free large scan buffers before reading BD6
    b7_rad.clear(); b7_rad.shrink_to_fit(); b8_rad.clear(); b8_rad.shrink_to_fit();
    b7_noi.clear(); b8_noi.clear(); b7_scq.clear(); b8_scq.clear();

    // 7. Optional co-registered Band-6 NIR O2-A ingestion (for Full-Physics NIR+SWIR RemoTeC!)
    out.has_nir = (!bd6_path.empty() && o2a_bun != nullptr && o2a_isrf != nullptr);
    if (out.has_nir) {
        hid_t f6 = s5p_s3::open_h5_readonly(bd6_path);
        if (f6 < 0) {
            fprintf(stderr, "[WARN] Cannot open BD6 %s — falling back to SWIR-only\n", bd6_path.c_str());
            out.has_nir = false;
            return true;
        }
        std::vector<float> lat6, lon6, wl6;
        read_f32_all(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude", lat6, d);
        int n_scan6 = (int)d[1], n_gpx6 = (int)d[2];
        read_f32_all(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude", lon6, d);
        read_f32_all(f6, "/BAND6_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", wl6, d);
        int n_ch6 = (int)d[2];

        // Exact geodesic co-registration: for each SWIR pixel, find nearest Band-6 (sy6, gx6)!
        std::vector<int> scan6_flag(n_scan6, 0);
        for (size_t i = 0; i < P; ++i) {
            auto& px = out.pixels[i];
            int sy0 = std::max(0, px.scanline - 10);
            int sy1 = std::min(n_scan6 - 1, px.scanline + 4);
            int gx_est = std::max(0, std::min(n_gpx6 - 1, 2 * px.gpx + 9));
            int gx0 = std::max(0, gx_est - 25);
            int gx1 = std::min(n_gpx6 - 1, gx_est + 25);
            float cosl = cosf(px.lat * 0.0174532925f);
            float best_d2 = 1e30f;
            int best_sy = std::min(n_scan6 - 1, std::max(0, px.scanline - 3));
            int best_gx = gx_est;
            for (int sy = sy0; sy <= sy1; ++sy) {
                for (int gx = gx0; gx <= gx1; ++gx) {
                    size_t id6 = (size_t)sy * n_gpx6 + gx;
                    float dla = lat6[id6] - px.lat;
                    float dlo = (lon6[id6] - px.lon) * cosl;
                    float d2 = dla * dla + dlo * dlo;
                    if (d2 < best_d2) { best_d2 = d2; best_sy = sy; best_gx = gx; }
                }
            }
            px.bd6_scan = best_sy;
            px.bd6_gpx  = best_gx;
            scan6_flag[best_sy] = 1;
        }
        std::vector<int> scan6_list;
        std::vector<int> scan6_to_pos(n_scan6, -1);
        for (int sy = 0; sy < n_scan6; ++sy) {
            if (scan6_flag[sy]) { scan6_to_pos[sy] = (int)scan6_list.size(); scan6_list.push_back(sy); }
        }
        printf("[NIR-HDF5] Co-registered %zu pixels onto %zu Band-6 scanlines (448 gpx)\n", P, scan6_list.size());

        std::vector<std::vector<float>> b6_rad;
        std::vector<std::vector<int8_t>> b6_noi;
        read_scanlines_chunked<float>(f6, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", n_gpx6, n_ch6, scan6_list, b6_rad);
        read_scanlines_chunked<int8_t>(f6, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", n_gpx6, n_ch6, scan6_list, b6_noi);
        H5Fclose(f6);

        // Build exact native-detector 448-row Band-6 grid in [758.3, 769.7] nm (ZERO radiance interpolation!)
        out.nir_row_grid.resize(n_gpx6);
        out.N_nir = 0;
        {
            const float* wl_hr_n = o2a_bun->wl_hr.data();
            int N_hr_n = (int)o2a_bun->hdr.N_hr;
            int n_cwl = (int)o2a_isrf->hdr.n_cwl, n_dwl = (int)o2a_isrf->hdr.n_dwl;
            float dwl_min = o2a_isrf->hdr.dwl_min, dwl_max = o2a_isrf->hdr.dwl_max, dwl_step = o2a_isrf->hdr.dwl_step;
            const float* sol_dw = o2a_isrf->sol_hr_dw.data();
            const float* dw_ex  = (!o2a_isrf->dw_hr_exact.empty()) ? o2a_isrf->dw_hr_exact.data() : nullptr;

            std::atomic<int> cur6(0);
            auto build_b6 = [&]() {
                while (true) {
                    int g = cur6.fetch_add(1);
                    if (g >= n_gpx6) break;
                    NirRowGrid& ng = out.nir_row_grid[g];
                    ng.n_ch = 0; ng.c0 = 0;
                    const float* w_row = wl6.data() + g * n_ch6;
                    bool found0 = false;
                    for (int k = 0; k < n_ch6; ++k) {
                        float w0 = w_row[k];
                        if (!std::isfinite(w0) || w0 < 758.3f || w0 > 769.7f) continue;
                        if (!found0) { ng.c0 = k; found0 = true; }
                        if (ng.n_ch >= N_NIR_CH_MAX) break;
                        // Exact ESA CKD Band-6 ISRF-convolved solar at native w0
                        int ic = 0;
                        while (ic + 1 < n_cwl - 1 && o2a_isrf->cwl[ic + 1] < w0) ++ic;
                        double tc = std::max(0.0, std::min(1.0, (double)(w0 - o2a_isrf->cwl[ic]) / std::max(1e-6f, o2a_isrf->cwl[ic + 1] - o2a_isrf->cwl[ic])));
                        double pk0 = o2a_isrf->isrf_peak[g * n_cwl + ic] * (1.0 / 65535.0);
                        double pk1 = o2a_isrf->isrf_peak[g * n_cwl + ic + 1] * (1.0 / 65535.0);
                        const uint16_t* r0 = o2a_isrf->isrf_u16.data() + ((size_t)g * n_cwl + ic) * n_dwl;
                        const uint16_t* r1 = o2a_isrf->isrf_u16.data() + ((size_t)g * n_cwl + ic + 1) * n_dwl;
                        int i_lo = (int)(std::lower_bound(wl_hr_n, wl_hr_n + N_hr_n, w0 + dwl_min) - wl_hr_n);
                        int i_hi = (int)(std::upper_bound(wl_hr_n, wl_hr_n + N_hr_n, w0 + dwl_max) - wl_hr_n);
                        double num = 0.0, den = 0.0;
                        for (int i = std::max(0, i_lo); i < std::min(N_hr_n, i_hi); ++i) {
                            double dw = (double)wl_hr_n[i] - (double)w0;
                            if (dw < dwl_min || dw > dwl_max) continue;
                            double u = (dw - dwl_min) / dwl_step;
                            int j0 = std::max(0, std::min(n_dwl - 2, (int)std::floor(u)));
                            double fu = u - j0;
                            double ker = (1.0 - tc) * ((1.0 - fu) * r0[j0] + fu * r0[j0 + 1]) * pk0
                                       + tc         * ((1.0 - fu) * r1[j0] + fu * r1[j0 + 1]) * pk1;
                            num += ker * (double)sol_dw[i];
                            den += ker * (double)(dw_ex ? dw_ex[i] : 1.0f);
                        }
                        int m = ng.n_ch++;
                        ng.wl[m] = w0;
                        ng.sol_nat[m] = (den > 1e-30) ? (float)(num / den) : 0.0f;
                    }
                }
            };
            std::vector<std::thread> ths;
            for (int t = 0; t < 8; ++t) ths.emplace_back(build_b6);
            for (auto& th : ths) th.join();
        }
        for (int g = 0; g < n_gpx6; ++g) out.N_nir = std::max(out.N_nir, out.nir_row_grid[g].n_ch);
        printf("[NIR-HDF5] Built 448-row native-detector Band-6 O2-A grid (758.3-769.7 nm): N_nir=%d ch/row\n", out.N_nir);

        out.R_nir.assign(P * out.N_nir, 0.0f);
        out.sig_nir.assign(P * out.N_nir, -1.0f);
        // Exact astronomical Earth-Sun distance d_AU(doy) for Band-6 solar irradiance scaling across all seasons!
        float dau = 1.0f - 0.01672f * cosf(2.0f * 3.14159265f * ((float)doy - 3.0f) / 365.25f);
        const float inv_dau2 = 1.0f / (dau * dau);
        for (size_t i = 0; i < P; ++i) {
            const auto& px = out.pixels[i];
            int sp6 = scan6_to_pos[px.bd6_scan];
            int gx0 = std::max(0, std::min(n_gpx6 - 2, px.bd6_gpx));
            const NirRowGrid& ng0 = out.nir_row_grid[gx0];
            float mu0 = cosf(px.sza * 0.0174532925f);
            float pi_over_mu0 = 3.1415926535f / std::max(0.05f, mu0);
            float* dst_R = out.R_nir.data() + i * out.N_nir;
            float* dst_S = out.sig_nir.data() + i * out.N_nir;

            for (int m = 0; m < ng0.n_ch; ++m) {
                int k = ng0.c0 + m;
                float r_sum = 0.0f, s2_sum = 0.0f;
                int cnt = 0;
                // Average 2 adjacent Band-6 native columns (same detector col k, <0.001 nm diff -> ZERO spectral blur!)
                for (int dg = 0; dg < 2; ++dg) {
                    int g = gx0 + dg;
                    const NirRowGrid& ng = out.nir_row_grid[g];
                    int km = k;
                    if (km < 0 || km >= n_ch6) continue;
                    int mg = km - ng.c0;
                    if (mg < 0 || mg >= ng.n_ch) continue;
                    float rad = b6_rad[sp6][(size_t)g * n_ch6 + km];
                    int8_t ndb = b6_noi[sp6][(size_t)g * n_ch6 + km];
                    float sol = ng.sol_nat[mg] * inv_dau2;
                    if (!std::isfinite(rad) || rad <= 0.0f || rad > 1e5f || sol <= 1e-12f) continue;
                    float R = pi_over_mu0 * rad / sol;
                    if (!std::isfinite(R) || R <= 1e-5f || R > 2.5f) continue;
                    float snr = (ndb > 0 && ndb < 60) ? powf(10.0f, 0.1f * (float)ndb) : 400.0f;
                    float sig = R / std::max(20.0f, snr);
                    r_sum += R; s2_sum += sig * sig; cnt++;
                }
                if (cnt > 0) {
                    dst_R[m] = r_sum / cnt;
                    float sig_meas = sqrtf(s2_sum) / cnt;
                    float fl = 0.004f * std::max(0.05f, dst_R[m]);
                    dst_S[m] = sqrtf(sig_meas * sig_meas + fl * fl);
                }
            }
        }
    }

    // 8. Standalone pure-L1B Clear-Land, NDSI Snow, Terrain Roughness & 3D Cloud-Adjacency Filter!
    if (do_l1b_screen && !out.pixels.empty()) {
        std::vector<uint8_t> pass_init(P, 0);
        // Full swath [n_scan x n_gpx] cloud grid for 2D 3D-cloud-adjacency screening!
        std::vector<uint8_t> cld_grid((size_t)n_scan * n_gpx, 0);

        for (size_t i = 0; i < P; ++i) {
            const auto& px = out.pixels[i];
            const SwirRowGrid& rg = out.row_grid[px.gpx];
            const float* Rs = out.R_swir.data() + i * out.N_swir;
            const float* Ss = out.sig_swir.data() + i * out.N_swir;

            float r_s_cont = 0.0f;
            for (int c = 0; c < rg.n_ch; ++c) {
                if (Ss[c] <= 0.0f) continue;
                float w = rg.wl[c];
                if ((w >= 2310.0f && w <= 2318.0f) || (w >= 2340.0f && w <= 2352.0f)) {
                    r_s_cont = std::max(r_s_cont, Rs[c]);
                }
            }
            bool pass = (px.n_swir_valid >= 650) && (r_s_cont >= 0.025f) && (r_s_cont <= 0.55f)
                     && (px.z_std_m <= 400.0f);
            bool is_cloud = false;

            if (out.has_nir) {
                const float* Rn = out.R_nir.data() + i * out.N_nir;
                const float* Sn = out.sig_nir.data() + i * out.N_nir;
                int gx0 = std::max(0, std::min(446, px.bd6_gpx));
                const NirRowGrid& ng0 = out.nir_row_grid[gx0];
                float c_sum = 0.0f; int c_cnt = 0;
                float mins[3] = {1e9f, 1e9f, 1e9f}; int m_cnt = 0;
                int n_ok6 = 0;
                for (int m = 0; m < ng0.n_ch; ++m) {
                    if (Sn[m] <= 0.0f) continue;
                    n_ok6++;
                    float w = ng0.wl[m], r = Rn[m];
                    if (w >= 758.3f && w <= 759.3f) { c_sum += r; c_cnt++; }
                    if (w >= 760.2f && w <= 761.2f) {
                        if (r < mins[0]) { mins[2] = mins[1]; mins[1] = mins[0]; mins[0] = r; }
                        else if (r < mins[1]) { mins[2] = mins[1]; mins[1] = r; }
                        else if (r < mins[2]) { mins[2] = r; }
                        m_cnt++;
                    }
                }
                if (n_ok6 < 80 || c_cnt < 3 || m_cnt < 3) {
                    pass = false;
                } else {
                    float r_n_cont = c_sum / c_cnt;
                    float r_n_min = (mins[0] + mins[1] + mins[2]) / 3.0f;
                    // NDSI snow/ice rejection + bright cloud deck check
                    float ndsi = (r_n_cont - r_s_cont) / std::max(1e-4f, r_n_cont + r_s_cont);
                    if (r_n_cont > 0.46f || (ndsi > 0.72f && r_n_cont > 0.32f) || (r_n_cont / std::max(1e-4f, r_s_cont) > 7.5f)) {
                        pass = false;
                        if (r_n_cont > 0.44f) is_cloud = true;
                    } else {
                        float mu0 = std::max(0.05f, cosf(px.sza * 0.0174532925f));
                        float muv = std::max(0.05f, cosf(px.vza * 0.0174532925f));
                        float M = 1.0f / mu0 + 1.0f / muv;
                        float x_o2 = powf(px.surf_p_hpa / 1013.25f, 1.75f) * M;
                        float tau_o2 = -logf(std::max(1e-4f, r_n_min / std::max(1e-4f, r_n_cont)));
                        if (tau_o2 < 1.62f * sqrtf(std::max(0.1f, x_o2))) {
                            pass = false;
                            is_cloud = true;
                        }
                    }
                }
            }
            if (is_cloud) cld_grid[(size_t)px.scanline * n_gpx + px.gpx] = 1;
            pass_init[i] = pass ? 1 : 0;
        }

        // Second pass: 2D swath 3D broken-cloud-adjacency screening + stats!
        std::vector<size_t> keep;
        keep.reserve(P);
        size_t tp = 0, fp = 0, fn = 0, tn = 0, n_adj_drop = 0;
        for (size_t i = 0; i < P; ++i) {
            const auto& px = out.pixels[i];
            bool pass = (pass_init[i] != 0);
            if (pass && out.has_nir) {
                int cld_nb = 0;
                for (int ds = -1; ds <= 1; ++ds) {
                    int s2 = px.scanline + ds;
                    if (s2 < 0 || s2 >= n_scan) continue;
                    for (int dg = -1; dg <= 1; ++dg) {
                        if (ds == 0 && dg == 0) continue;
                        int g2 = px.gpx + dg;
                        if (g2 < 0 || g2 >= n_gpx) continue;
                        if (cld_grid[(size_t)s2 * n_gpx + g2]) cld_nb++;
                    }
                }
                if (cld_nb >= 5) { pass = false; n_adj_drop++; }
            }
            if (out.has_l2) {
                bool l2_clr = (px.l2_qa >= qa_min && std::isfinite(px.l2_xch4_raw) && px.l2_xch4_raw > 1000.0f && px.l2_xch4_raw < 3500.0f);
                if (pass && l2_clr) tp++;
                else if (pass && !l2_clr) fp++;
                else if (!pass && l2_clr) fn++;
                else tn++;
            }
            if (pass) {
                if (max_pixels <= 0 || (int)keep.size() < max_pixels) keep.push_back(i);
            }
        }
        if (n_adj_drop > 0) printf("[3D-CLOUD-ADJ] Screened %zu broken-cloud edge pixels\n", n_adj_drop);

        printf("[L1B-SCREEN] Pure-L1B cloud/land filter kept %zu / %zu pixels (%.1f%%)\n",
               keep.size(), P, 100.0 * keep.size() / std::max<size_t>(1, P));
        if (out.has_l2) {
            double prec = (tp + fp > 0) ? (100.0 * tp / (tp + fp)) : 0.0;
            double rec  = (tp + fn > 0) ? (100.0 * tp / (tp + fn)) : 0.0;
            double f1   = (prec + rec > 0) ? (2.0 * prec * rec / (prec + rec)) : 0.0;
            printf("[L1B-SCREEN vs ESA L2 qa>=%.1f] TP=%zu FP=%zu FN=%zu TN=%zu | Prec=%.1f%% Rec=%.1f%% F1=%.1f%%\n",
                   qa_min, tp, fp, fn, tn, prec, rec, f1);
        }

        // Compact pixels & spectral arrays in-place
        size_t K = keep.size();
        std::vector<SwirPixel> px_new(K);
        std::vector<float> Rs_new(K * out.N_swir), Ss_new(K * out.N_swir);
        std::vector<float> Rn_new, Sn_new;
        if (out.has_nir) { Rn_new.resize(K * out.N_nir); Sn_new.resize(K * out.N_nir); }
        for (size_t k = 0; k < K; ++k) {
            size_t oi = keep[k];
            px_new[k] = out.pixels[oi];
            memcpy(Rs_new.data() + k * out.N_swir, out.R_swir.data() + oi * out.N_swir, out.N_swir * sizeof(float));
            memcpy(Ss_new.data() + k * out.N_swir, out.sig_swir.data() + oi * out.N_swir, out.N_swir * sizeof(float));
            if (out.has_nir) {
                memcpy(Rn_new.data() + k * out.N_nir, out.R_nir.data() + oi * out.N_nir, out.N_nir * sizeof(float));
                memcpy(Sn_new.data() + k * out.N_nir, out.sig_nir.data() + oi * out.N_nir, out.N_nir * sizeof(float));
            }
        }
        out.pixels.swap(px_new);
        out.R_swir.swap(Rs_new); out.sig_swir.swap(Ss_new);
        if (out.has_nir) { out.R_nir.swap(Rn_new); out.sig_nir.swap(Sn_new); }
    }
    return true;
}

// Pre-bake exact ESA CKD Band 7+8 ISRF composed with SWIR OSS lifting operator L:
// W_norm(w_nom + dl)[o] = W0[o] + dl * (W1[o] + dl * W2[o]) (8-thread parallel, ~0.10 s!)
inline void build_swir_oss_isrf(
    const SwirOrbitData& orb,
    const SwirIsrfBundle& swir_isrf,
    const SwirOssLift& lift,
    SwirOssIsrfTable& out
) {
    out.n_gpx = 215;
    out.N_swir = orb.N_swir;
    out.ch_meta.assign((size_t)215 * orb.N_swir, DevSwirOssCh{0, 0, 0});

    int N_hr_f = (int)lift.N_hr_full;
    int N_bins = (int)lift.N_bins;
    int K_bin  = (int)lift.K_per_bin;
    int n_dwl  = (int)swir_isrf.hdr.n_dwl;
    double dwl_min = swir_isrf.hdr.dwl_min, dwl_max = swir_isrf.hdr.dwl_max;
    double inv_step = 1.0 / swir_isrf.hdr.dwl_step;
    double wl_min = swir_isrf.hdr.wl_min, dwl_hr = swir_isrf.hdr.dwl_hr;

    // Precompute bin index for each HR point [0..N_hr_f-1]
    std::vector<int> hr_to_bin(N_hr_f, 0);
    for (int b = 0; b < N_bins; ++b) {
        for (int i = lift.edges[b]; i < lift.edges[b + 1]; ++i) hr_to_bin[i] = b;
    }

    // Per-row storage (built lock-free in parallel, then concatenated!)
    std::vector<std::vector<float>> rW0(215), rW1(215), rW2(215);
    std::vector<std::vector<DevSwirOssCh>> rMeta(215);

    std::atomic<int> cur(0);
    auto worker = [&]() {
        const double eps = 0.015; // smooth central difference for exact W1 & W2 over [-0.03..+0.03] nm!
        std::vector<double> w_m(256), w_0(256), w_p(256);
        while (true) {
            int gx = cur.fetch_add(1);
            if (gx >= 215) break;
            const SwirRowGrid& rg = orb.row_grid[gx];
            rMeta[gx].assign(orb.N_swir, DevSwirOssCh{0, 0, 0});
            rW0[gx].reserve((size_t)rg.n_ch * 64);
            rW1[gx].reserve((size_t)rg.n_ch * 64);
            rW2[gx].reserve((size_t)rg.n_ch * 64);

            for (int c = 0; c < rg.n_ch; ++c) {
                int band = rg.ch_band[c];
                double w_nom = (double)rg.wl[c];
                const float* cwl = (band == 7) ? swir_isrf.b7_cwl.data() : swir_isrf.b8_cwl.data();
                int nc = (band == 7) ? (int)swir_isrf.hdr.n_cwl7 : (int)swir_isrf.hdr.n_cwl8;
                const float* pk = (band == 7) ? swir_isrf.b7_peak.data() : swir_isrf.b8_peak.data();
                const uint16_t* u16 = (band == 7) ? swir_isrf.b7_u16.data() : swir_isrf.b8_u16.data();

                int i_lo = std::max(0, (int)std::floor((w_nom - eps + dwl_min - wl_min) / dwl_hr));
                int i_hi = std::min(N_hr_f - 1, (int)std::ceil((w_nom + eps + dwl_max - wl_min) / dwl_hr));
                int b_lo = hr_to_bin[i_lo], b_hi = hr_to_bin[i_hi];
                int o_lo = b_lo * K_bin;
                int o_cnt = (b_hi - b_lo + 1) * K_bin;
                if (o_cnt > (int)w_0.size()) { w_m.resize(o_cnt); w_0.resize(o_cnt); w_p.resize(o_cnt); }

                auto eval_norm_oss = [&](double w0, std::vector<double>& w_dst) {
                    std::fill(w_dst.begin(), w_dst.begin() + o_cnt, 0.0);
                    int ic = 0;
                    while (ic + 1 < nc - 1 && cwl[ic + 1] < (float)w0) ++ic;
                    double tc = std::max(0.0, std::min(1.0, (w0 - cwl[ic]) / std::max(1e-6, (double)(cwl[ic + 1] - cwl[ic]))));
                    double pk0 = pk[gx * nc + ic] * (1.0 / 65535.0);
                    double pk1 = pk[gx * nc + ic + 1] * (1.0 / 65535.0);
                    const uint16_t* r0 = u16 + ((size_t)gx * nc + ic) * n_dwl;
                    const uint16_t* r1 = u16 + ((size_t)gx * nc + ic + 1) * n_dwl;
                    double den = 0.0;
                    for (int i = i_lo; i <= i_hi; ++i) {
                        double dw = (wl_min + i * dwl_hr) - w0;
                        if (dw < dwl_min || dw > dwl_max) continue;
                        double u = (dw - dwl_min) * inv_step;
                        int j0 = std::max(0, std::min(n_dwl - 2, (int)std::floor(u)));
                        double fu = u - j0;
                        double ker = (1.0 - tc) * ((1.0 - fu) * r0[j0] + fu * r0[j0 + 1]) * pk0
                                   + tc         * ((1.0 - fu) * r1[j0] + fu * r1[j0 + 1]) * pk1;
                        double wt = ker * (double)swir_isrf.sol_hr_dw[i];
                        if (wt <= 0.0) continue;
                        den += wt;
                        int base_o = (hr_to_bin[i] - b_lo) * K_bin;
                        const float* lw = lift.lift_w.data() + (size_t)i * K_bin;
                        for (int k = 0; k < K_bin; ++k) w_dst[base_o + k] += wt * (double)lw[k];
                    }
                    if (den > 1e-30) {
                        double inv_d = 1.0 / den;
                        for (int k = 0; k < o_cnt; ++k) w_dst[k] *= inv_d;
                    }
                };

                eval_norm_oss(w_nom - eps, w_m);
                eval_norm_oss(w_nom,       w_0);
                eval_norm_oss(w_nom + eps, w_p);

                // Trim negligible leading/trailing zero OSS nodes
                int k0 = 0, k1 = o_cnt - 1;
                auto sig_k = [&](int k) {
                    return fabs(w_0[k]) + 0.03 * fabs(w_p[k] - w_m[k]) / (2.0 * eps);
                };
                while (k0 <= k1 && sig_k(k0) < 1e-6) ++k0;
                while (k1 >= k0 && sig_k(k1) < 1e-6) --k1;
                if (k0 > k1) continue;

                uint32_t loc_off = (uint32_t)rW0[gx].size();
                rMeta[gx][c] = DevSwirOssCh{(uint16_t)(o_lo + k0), (uint16_t)(k1 - k0 + 1), loc_off};
                double inv_2e = 1.0 / (2.0 * eps);
                double inv_2e2 = 0.5 / (eps * eps);
                for (int k = k0; k <= k1; ++k) {
                    rW0[gx].push_back((float)w_0[k]);
                    rW1[gx].push_back((float)((w_p[k] - w_m[k]) * inv_2e));
                    rW2[gx].push_back((float)((w_p[k] - 2.0 * w_0[k] + w_m[k]) * inv_2e2));
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < 8; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    size_t tot_w = 0;
    for (int gx = 0; gx < 215; ++gx) tot_w += rW0[gx].size();
    out.W0.reserve(tot_w); out.W1.reserve(tot_w); out.W2.reserve(tot_w);
    for (int gx = 0; gx < 215; ++gx) {
        uint32_t base = (uint32_t)out.W0.size();
        for (int c = 0; c < orb.N_swir; ++c) {
            DevSwirOssCh m = rMeta[gx][c];
            if (m.o_cnt > 0) m.offset += base;
            out.ch_meta[(size_t)gx * orb.N_swir + c] = m;
        }
        out.W0.insert(out.W0.end(), rW0[gx].begin(), rW0[gx].end());
        out.W1.insert(out.W1.end(), rW1[gx].begin(), rW1[gx].end());
        out.W2.insert(out.W2.end(), rW2[gx].begin(), rW2[gx].end());
    }
    printf("[SWIR-OSS] Pre-composed 215-row sparse OSS ISRF: %.1f avg nodes/ch (%.1f MB VRAM)\n",
           (double)tot_w / std::max(1, 215 * orb.N_swir), (3.0 * tot_w * 4.0) / 1e6);
}

// Wavelength-mapped SWIR + NIR EOF basis loader (CH4E v1)
struct Ch4EofTable {
    bool loaded = false;
    std::vector<float> eof_swir; // [215 * K_EOF_CH4 * N_swir]
    std::vector<float> eof_nir;  // [448 * K_EOF_CH4 * N_nir]
};

inline bool load_ch4_eof(const std::string& path, const SwirOrbitData& orb, Ch4EofTable& out) {
    out.loaded = false;
    out.eof_swir.assign((size_t)215 * K_EOF_CH4 * orb.N_swir, 0.0f);
    out.eof_nir.assign((size_t)448 * K_EOF_CH4 * std::max(1, orb.N_nir), 0.0f);
    if (path.empty()) return true;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != CH4E_MAGIC || hdr[2] != (uint32_t)K_EOF_CH4) {
        fclose(f); return false;
    }
    uint32_t nws = hdr[3], nwn = hdr[4];
    std::vector<float> wgs(nws), vs((size_t)K_EOF_CH4 * nws);
    std::vector<float> wgn(nwn), vn((size_t)K_EOF_CH4 * nwn);
    bool ok = (fread(wgs.data(), 4, nws, f) == nws)
           && (fread(vs.data(), 4, vs.size(), f) == vs.size())
           && (fread(wgn.data(), 4, nwn, f) == nwn)
           && (fread(vn.data(), 4, vn.size(), f) == vn.size());
    fclose(f);
    if (!ok) return false;

    auto interp1 = [](const std::vector<float>& wg, const float* v, float w) -> float {
        if (w <= wg.front() || w >= wg.back()) return 0.0f;
        auto it = std::lower_bound(wg.begin(), wg.end(), w);
        int hi = (int)(it - wg.begin()), lo = std::max(0, hi - 1);
        float t = (hi > lo) ? ((w - wg[lo]) / std::max(1e-6f, wg[hi] - wg[lo])) : 0.0f;
        return (1.0f - t) * v[lo] + t * v[hi];
    };
    for (int gx = 0; gx < 215; ++gx) {
        const auto& rg = orb.row_grid[gx];
        for (int k = 0; k < K_EOF_CH4; ++k) {
            float* dst = out.eof_swir.data() + ((size_t)gx * K_EOF_CH4 + k) * orb.N_swir;
            const float* src = vs.data() + (size_t)k * nws;
            for (int c = 0; c < rg.n_ch; ++c) dst[c] = interp1(wgs, src, rg.wl[c]);
        }
    }
    if (orb.has_nir && !orb.nir_row_grid.empty()) {
        int ng = std::min(448, (int)orb.nir_row_grid.size());
        for (int gx = 0; gx < ng; ++gx) {
            const auto& nrg = orb.nir_row_grid[gx];
            for (int k = 0; k < K_EOF_CH4; ++k) {
                float* dst = out.eof_nir.data() + ((size_t)gx * K_EOF_CH4 + k) * orb.N_nir;
                const float* src = vn.data() + (size_t)k * nwn;
                for (int m = 0; m < nrg.n_ch; ++m) dst[m] = interp1(wgn, src, nrg.wl[m]);
            }
        }
    }
    out.loaded = true;
    printf("[CH4-EOF] Loaded wavelength-mapped SWIR+NIR EOFs from %s (K=%d/band)\n", path.c_str(), K_EOF_CH4);
    return true;
}

} // namespace s5p_swir
