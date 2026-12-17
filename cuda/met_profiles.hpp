#pragma once
// ============================================================================
// Per-Pixel Meteorology (Real ECMWF/IFS .metbin + Built-In AFGL Climatology)
// (swath_v2/cuda/met_profiles.hpp)
//
// Supplies per-pixel 11-level pressure-temperature profiles T(P) on
// P = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 100, 50] hPa, plus
// synoptic surface_pressure & terrain elevation for pure-L1B mode.
// ============================================================================
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

static constexpr int N_MET_P = 11;
static constexpr uint32_t SMET_MAGIC = 0x54454D53u; // "SMET"

// Fixed 11 standard pressure levels (hPa)
static constexpr float MET_PLEVS_HPA[N_MET_P] = {
    1000.0f, 925.0f, 850.0f, 700.0f, 500.0f, 400.0f, 300.0f, 250.0f, 200.0f, 100.0f, 50.0f
};

namespace met_prof {

// AFGL (1986) 5-atmosphere standard temperature profiles (K) interpolated to MET_PLEVS_HPA:
//   0: Tropical (0..15 deg)
//   1: Mid-Latitude Summer (45 deg summer)
//   2: Mid-Latitude Winter (45 deg winter)
//   3: Sub-Arctic Summer (60..90 deg summer)
//   4: Sub-Arctic Winter (60..90 deg winter)
static constexpr float AFGL_T[5][N_MET_P] = {
    // 1000    925     850     700     500     400     300     250     200     100      50  hPa
    { 299.1f, 295.0f, 290.6f, 281.0f, 265.5f, 255.0f, 239.0f, 229.0f, 217.0f, 195.0f, 208.5f }, // TRP
    { 293.8f, 290.2f, 286.2f, 276.5f, 260.8f, 249.8f, 234.0f, 225.5f, 217.5f, 216.0f, 220.5f }, // MLS
    { 272.0f, 269.6f, 266.8f, 258.8f, 244.2f, 234.2f, 222.8f, 219.8f, 219.0f, 219.0f, 217.5f }, // MLW
    { 286.6f, 282.5f, 278.0f, 268.2f, 252.8f, 242.0f, 227.5f, 225.2f, 225.2f, 225.2f, 227.5f }, // SAS
    { 257.2f, 258.5f, 258.0f, 250.5f, 236.5f, 227.8f, 218.8f, 217.2f, 217.2f, 217.2f, 215.5f }, // SAW
};

struct MetGrid {
    bool loaded = false;
    int n_lat = 0, n_lon = 0, n_p = N_MET_P;
    float lat0 = -60.0f, dlat = 5.0f, lon0 = -140.0f, dlon = 5.0f;
    std::vector<float> plevs;  // [n_p]
    std::vector<float> T;      // [n_lat * n_lon * n_p] (K)
    std::vector<float> sp;     // [n_lat * n_lon] (hPa)
    std::vector<float> elev;   // [n_lat * n_lon] (km)
};

inline bool load_metbin(const std::string& path, MetGrid& g) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[MET] Failed to open %s\n", path.c_str()); return false; }
    uint32_t hdr_u[5];
    float hdr_f[4];
    if (fread(hdr_u, sizeof(uint32_t), 5, f) != 5 || fread(hdr_f, sizeof(float), 4, f) != 4) {
        fclose(f); return false;
    }
    if (hdr_u[0] != SMET_MAGIC || hdr_u[1] != 1 || hdr_u[4] != (uint32_t)N_MET_P) {
        fprintf(stderr, "[MET] Bad header in %s\n", path.c_str()); fclose(f); return false;
    }
    g.n_lat = (int)hdr_u[2]; g.n_lon = (int)hdr_u[3]; g.n_p = (int)hdr_u[4];
    g.lat0 = hdr_f[0]; g.dlat = hdr_f[1]; g.lon0 = hdr_f[2]; g.dlon = hdr_f[3];
    size_t n2 = (size_t)g.n_lat * g.n_lon;
    g.plevs.resize(g.n_p);
    g.T.resize(n2 * g.n_p);
    g.sp.resize(n2);
    g.elev.resize(n2);
    bool ok = (fread(g.plevs.data(), sizeof(float), g.n_p, f) == (size_t)g.n_p) &&
              (fread(g.T.data(), sizeof(float), n2 * g.n_p, f) == n2 * g.n_p) &&
              (fread(g.sp.data(), sizeof(float), n2, f) == n2) &&
              (fread(g.elev.data(), sizeof(float), n2, f) == n2);
    fclose(f);
    g.loaded = ok;
    if (ok) {
        printf("[MET] Loaded real synoptic met grid %s: %dx%d (%d p-levels, lat [%.0f..%.0f], lon [%.0f..%.0f])\n",
               path.c_str(), g.n_lat, g.n_lon, g.n_p,
               g.lat0, g.lat0 + (g.n_lat - 1) * g.dlat, g.lon0, g.lon0 + (g.n_lon - 1) * g.dlon);
    }
    return ok;
}

// Parse day-of-year (1..365) from Sentinel-5P filename YYYYMMDDT..., default 154 (June 3)
inline int parse_doy_from_path(const std::string& path) {
    size_t pos = path.find("_20");
    while (pos != std::string::npos && pos + 10 <= path.size()) {
        bool digits = true;
        for (int k = 1; k <= 8; ++k) if (path[pos + k] < '0' || path[pos + k] > '9') digits = false;
        if (digits && path[pos + 9] == 'T') {
            int mm = (path[pos + 5] - '0') * 10 + (path[pos + 6] - '0');
            int dd = (path[pos + 7] - '0') * 10 + (path[pos + 8] - '0');
            static const int mdays[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
            if (mm >= 1 && mm <= 12 && dd >= 1 && dd <= 31) return mdays[mm - 1] + dd;
        }
        pos = path.find("_20", pos + 1);
    }
    return 154;
}

// Smooth seasonal AFGL T(P) climatology for any (lat, day_of_year)
inline void eval_afgl_T(float lat, int doy, float T_out[N_MET_P]) {
    // Seasonal phase s in [0, 1]: 1 = local summer solstice, 0 = local winter solstice
    float nh_summer = 0.5f * (1.0f + cosf(2.0f * 3.14159265f * ((float)doy - 172.0f) / 365.0f));
    float s_loc = (lat >= 0.0f) ? nh_summer : (1.0f - nh_summer);
    float alat = fabsf(lat);
    float T_ml[N_MET_P], T_sa[N_MET_P];
    for (int k = 0; k < N_MET_P; ++k) {
        T_ml[k] = s_loc * AFGL_T[1][k] + (1.0f - s_loc) * AFGL_T[2][k];
        T_sa[k] = s_loc * AFGL_T[3][k] + (1.0f - s_loc) * AFGL_T[4][k];
    }
    if (alat <= 15.0f) {
        for (int k = 0; k < N_MET_P; ++k) T_out[k] = AFGL_T[0][k];
    } else if (alat <= 45.0f) {
        float w = (alat - 15.0f) / 30.0f;
        for (int k = 0; k < N_MET_P; ++k) T_out[k] = (1.0f - w) * AFGL_T[0][k] + w * T_ml[k];
    } else if (alat <= 65.0f) {
        float w = (alat - 45.0f) / 20.0f;
        for (int k = 0; k < N_MET_P; ++k) T_out[k] = (1.0f - w) * T_ml[k] + w * T_sa[k];
    } else {
        for (int k = 0; k < N_MET_P; ++k) T_out[k] = T_sa[k];
    }
}

// Sample per-pixel T[N_MET_P] (and optional sp_out/elev_out if needed for pure-L1B mode)
inline void sample_pixel_met(
    const MetGrid& g, float lat, float lon, int doy,
    float T_out[N_MET_P], float* sp_opt = nullptr, float* elev_opt = nullptr)
{
    if (g.loaded) {
        float fi = (lat - g.lat0) / g.dlat;
        float fj = (lon - g.lon0) / g.dlon;
        if (fi >= -0.5f && fi <= (float)(g.n_lat - 1) + 0.5f &&
            fj >= -0.5f && fj <= (float)(g.n_lon - 1) + 0.5f) {
            fi = std::max(0.0f, std::min((float)(g.n_lat - 1) - 1e-5f, fi));
            fj = std::max(0.0f, std::min((float)(g.n_lon - 1) - 1e-5f, fj));
            int i0 = (int)fi, j0 = (int)fj;
            int i1 = std::min(g.n_lat - 1, i0 + 1), j1 = std::min(g.n_lon - 1, j0 + 1);
            float wi = fi - i0, wj = fj - j0;
            float w00 = (1.0f - wi) * (1.0f - wj), w01 = (1.0f - wi) * wj;
            float w10 = wi * (1.0f - wj),          w11 = wi * wj;
            size_t id00 = (size_t)i0 * g.n_lon + j0, id01 = (size_t)i0 * g.n_lon + j1;
            size_t id10 = (size_t)i1 * g.n_lon + j0, id11 = (size_t)i1 * g.n_lon + j1;
            for (int k = 0; k < N_MET_P; ++k) {
                T_out[k] = w00 * g.T[id00 * N_MET_P + k] + w01 * g.T[id01 * N_MET_P + k] +
                           w10 * g.T[id10 * N_MET_P + k] + w11 * g.T[id11 * N_MET_P + k];
            }
            if (sp_opt)   *sp_opt   = w00 * g.sp[id00]   + w01 * g.sp[id01]   + w10 * g.sp[id10]   + w11 * g.sp[id11];
            if (elev_opt) *elev_opt = w00 * g.elev[id00] + w01 * g.elev[id01] + w10 * g.elev[id10] + w11 * g.elev[id11];
            return;
        }
    }
    eval_afgl_T(lat, doy, T_out);
    if (sp_opt)   *sp_opt   = 1013.25f;
    if (elev_opt) *elev_opt = 0.0f;
}

// High-resolution global ETOPO1 DEM + land mask ("DEM1" binary from fetch_dem.py)
static constexpr uint32_t DEM_MAGIC = 0x314D4544u; // "DEM1"
struct DemGrid {
    bool loaded = false;
    int n_lat = 0, n_lon = 0;
    float lat0 = -90.0f, dlat = 0.05f, lon0 = -180.0f, dlon = 0.05f;
    std::vector<int16_t> elev_m; // [n_lat * n_lon] meters (>0 => land)
};

inline bool load_dembin(const std::string& path, DemGrid& d) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hu[4]; float hf[4];
    if (fread(hu, sizeof(uint32_t), 4, f) != 4 || fread(hf, sizeof(float), 4, f) != 4) {
        fclose(f); return false;
    }
    if (hu[0] != DEM_MAGIC || hu[1] != 1) { fclose(f); return false; }
    d.n_lat = (int)hu[2]; d.n_lon = (int)hu[3];
    d.lat0 = hf[0]; d.dlat = hf[1]; d.lon0 = hf[2]; d.dlon = hf[3];
    size_t n2 = (size_t)d.n_lat * d.n_lon;
    d.elev_m.resize(n2);
    bool ok = (fread(d.elev_m.data(), sizeof(int16_t), n2, f) == n2);
    fclose(f);
    d.loaded = ok;
    if (ok) {
        printf("[DEM] Loaded %s: %dx%d (%.3f deg resolution)\n", path.c_str(), d.n_lat, d.n_lon, d.dlat);
    }
    return ok;
}

inline float sample_dem_m(const DemGrid& d, float lat, float lon, bool* is_land_opt = nullptr) {
    float fi = std::max(0.0f, std::min((float)(d.n_lat - 1) - 1e-5f, (lat - d.lat0) / d.dlat));
    float fj = std::max(0.0f, std::min((float)(d.n_lon - 1) - 1e-5f, (lon - d.lon0) / d.dlon));
    int i0 = (int)fi, j0 = (int)fj;
    int i1 = std::min(d.n_lat - 1, i0 + 1), j1 = std::min(d.n_lon - 1, j0 + 1);
    float wi = fi - i0, wj = fj - j0;
    float e00 = (float)d.elev_m[(size_t)i0 * d.n_lon + j0];
    float e01 = (float)d.elev_m[(size_t)i0 * d.n_lon + j1];
    float e10 = (float)d.elev_m[(size_t)i1 * d.n_lon + j0];
    float e11 = (float)d.elev_m[(size_t)i1 * d.n_lon + j1];
    if (is_land_opt) {
        int ic = (wi >= 0.5f) ? i1 : i0;
        int jc = (wj >= 0.5f) ? j1 : j0;
        *is_land_opt = (d.elev_m[(size_t)ic * d.n_lon + jc] > 0);
    }
    return (1.0f - wi) * ((1.0f - wj) * e00 + wj * e01) + wi * ((1.0f - wj) * e10 + wj * e11);
}

// Local 3x3 DEM elevation + topographic roughness sigma_z [m] (screens steep mountain relief / shadow!)
inline void sample_dem_stats(const DemGrid& d, float lat, float lon, float& z_m, float& z_std_m, bool* is_land_opt = nullptr) {
    z_m = sample_dem_m(d, lat, lon, is_land_opt);
    int ic = std::max(0, std::min(d.n_lat - 1, (int)lroundf((lat - d.lat0) / d.dlat)));
    int jc = std::max(0, std::min(d.n_lon - 1, (int)lroundf((lon - d.lon0) / d.dlon)));
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int di = -1; di <= 1; ++di) {
        int ii = std::max(0, std::min(d.n_lat - 1, ic + di));
        for (int dj = -1; dj <= 1; ++dj) {
            int jj = (jc + dj + d.n_lon) % d.n_lon;
            float e = std::max(0.0f, (float)d.elev_m[(size_t)ii * d.n_lon + jj]);
            sum += e; sum2 += e * e; cnt++;
        }
    }
    float mean = sum / std::max(1, cnt);
    z_std_m = sqrtf(std::max(0.0f, sum2 / std::max(1, cnt) - mean * mean));
}

// Convert coarse synoptic met (sp, elev) -> smooth MSLP -> exact hypsometric Ps at high-res DEM elevation!
inline void sample_pixel_hypsometric(
    const MetGrid* g, const DemGrid* dem, float lat, float lon, int doy,
    float T_out[N_MET_P], float& ps_hpa_out, float& z_km_out
) {
    float mslp = 1013.25f;
    float sp_fb = 1013.25f, el_fb = 0.0f;
    if (g && g->loaded) {
        float fi = (lat - g->lat0) / g->dlat;
        float fj = (lon - g->lon0) / g->dlon;
        if (fi >= -0.5f && fi <= (float)(g->n_lat - 1) + 0.5f &&
            fj >= -0.5f && fj <= (float)(g->n_lon - 1) + 0.5f) {
            fi = std::max(0.0f, std::min((float)(g->n_lat - 1) - 1e-5f, fi));
            fj = std::max(0.0f, std::min((float)(g->n_lon - 1) - 1e-5f, fj));
            int i0 = (int)fi, j0 = (int)fj;
            int i1 = std::min(g->n_lat - 1, i0 + 1), j1 = std::min(g->n_lon - 1, j0 + 1);
            float wi = fi - i0, wj = fj - j0;
            float w[4] = {(1.0f - wi) * (1.0f - wj), (1.0f - wi) * wj, wi * (1.0f - wj), wi * wj};
            size_t ids[4] = {(size_t)i0 * g->n_lon + j0, (size_t)i0 * g->n_lon + j1,
                             (size_t)i1 * g->n_lon + j0, (size_t)i1 * g->n_lon + j1};
            for (int k = 0; k < N_MET_P; ++k) {
                T_out[k] = w[0] * g->T[ids[0] * N_MET_P + k] + w[1] * g->T[ids[1] * N_MET_P + k] +
                           w[2] * g->T[ids[2] * N_MET_P + k] + w[3] * g->T[ids[3] * N_MET_P + k];
            }
            // Reduce each corner's surface_pressure to smooth MSLP using its own terrain height & T_surf!
            mslp = 0.0f; sp_fb = 0.0f; el_fb = 0.0f;
            for (int c = 0; c < 4; ++c) {
                float Tc = std::max(220.0f, std::min(325.0f, g->T[ids[c] * N_MET_P + 0]));
                float zc = std::max(-0.5f, g->elev[ids[c]]);
                // Standard lapse-adjusted column-mean temperature between z=0 and z=zc
                float Tbar = std::max(210.0f, Tc - 0.5f * 6.5f * zc);
                float mslp_c = g->sp[ids[c]] * expf(zc / (0.02927f * Tbar));
                mslp  += w[c] * mslp_c;
                sp_fb += w[c] * g->sp[ids[c]];
                el_fb += w[c] * zc;
            }
        } else {
            eval_afgl_T(lat, doy, T_out);
        }
    } else {
        eval_afgl_T(lat, doy, T_out);
    }

    if (dem && dem->loaded) {
        float zm = sample_dem_m(*dem, lat, lon);
        z_km_out = std::max(0.0f, zm * 1e-3f);
        float T0 = std::max(220.0f, std::min(325.0f, T_out[0]));
        float Tbar = T0 - 0.5f * 6.5f * z_km_out; // sea-level T0 reduced to mean column T
        // Wait: T_out[0] is T at 1000 hPa (~sea level), so Tbar = T_out[0] - 0.5*6.5*z_km!
        ps_hpa_out = std::max(450.0f, std::min(1060.0f, mslp * expf(-z_km_out / (0.02927f * std::max(210.0f, Tbar)))));
    } else {
        z_km_out = std::max(0.0f, el_fb);
        ps_hpa_out = std::max(450.0f, std::min(1060.0f, sp_fb));
    }
}

} // namespace met_prof
