#pragma once
// ============================================================================
// Binary (.ch4out) & CF-1.8 NetCDF4/HDF5 L2 Methane Output Writer
// (methane-gpu/cuda/nc4_ch4_writer.hpp)
// ============================================================================
#include <hdf5.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "s5p_swir_hdf5.hpp"
#include "bias_correction.cuh"

struct Ch4OutHeader {
    uint32_t magic;       // MCH4_MAGIC = 0x3448434D ("MCH4")
    uint32_t version;     // 1
    uint32_t P_total;     // number of retrieved pixels
    uint32_t n_scan;      // 4172
    uint32_t n_gpx;       // 215
    uint32_t n_lay;       // 12
    uint32_t mode_id;     // 0 = swir-only, 1 = full-physics (NIR+SWIR)
    uint32_t has_l2;      // 1 if paired L2__CH4___ reference included
    float elapsed_gpu_s;
    float elapsed_wall_s;
    float throughput_px_s;
    float reserved[5];
};

struct Ch4PixelResult {
    int32_t scanline, gpx;
    float lat, lon, sza, vza, raa, surf_p_hpa, z_surf_km;
    // Retrieved full-physics quantities
    float xch4_raw;          // ppb (uncorrected retrieved XCH4)
    float xch4_prec;         // ppb (1-sigma posterior precision)
    float h2o_col;           // mol/m^2
    float co_col;            // mol/m^2
    float aod_nir;           // 765 nm
    float aod_swir;          // 2340 nm
    float aer_size;          // Junge alpha
    float aer_z_km;          // km
    float alb_swir;          // A_S0 at 2345 nm
    float alb_nir;           // A_N0 at 764 nm
    float dl_swir7;          // nm
    float dl_swir8;          // nm
    float dl_nir;            // nm
    float fluor_nir;         // additive NIR fluorescence
    float chi2_swir;         // reduced chi^2_SWIR (chi^2 / n_ch_swir)
    float chi2_nir;          // reduced chi^2_NIR  (chi^2 / n_ch_nir)
    float rms_swir_pct;      // % continuum RMS residual in SWIR
    float rms_nir_pct;       // % continuum RMS residual in NIR
    float dfs_ch4;           // degrees of freedom for signal (CH4)
    float dfs_aer;           // degrees of freedom for signal (aerosol)
    int32_t n_iter;
    int32_t converged;
    float col_ak[N_SWIR_LAY];    // 12-layer column averaging kernel
    float ch4_prof[N_SWIR_LAY];  // 12-layer retrieved CH4 subcolumns [mol/m^2]
    // Official SRON L2__CH4___ reference (for validation)
    float l2_qa;
    float l2_xch4_raw, l2_xch4_bc, l2_xch4_prec;
    float l2_h2o, l2_co, l2_aod_nir, l2_aod_swir, l2_aer_size, l2_aer_z;
    float l2_alb_nir, l2_alb_swir, l2_chi2_swir, l2_chi2_nir;
};

inline bool write_ch4out_binary(
    const std::string& path,
    const Ch4OutHeader& hdr,
    const std::vector<Ch4PixelResult>& res
) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[ERR] Cannot write %s\n", path.c_str()); return false; }
    fwrite(&hdr, sizeof(hdr), 1, f);
    if (!res.empty()) fwrite(res.data(), sizeof(Ch4PixelResult), res.size(), f);
    fclose(f);
    printf("[OUT] Wrote %s (%zu pixels, %.2f MB)\n",
           path.c_str(), res.size(), (sizeof(hdr) + res.size() * sizeof(Ch4PixelResult)) / 1e6);
    return true;
}

namespace nc4_ch4 {

inline void write_str_attr(hid_t obj, const char* name, const char* val) {
    hid_t st = H5Tcopy(H5T_C_S1);
    H5Tset_size(st, strlen(val));
    H5Tset_strpad(st, H5T_STR_NULLTERM);
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t at = H5Acreate2(obj, name, st, sp, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(at, st, val);
    H5Aclose(at); H5Sclose(sp); H5Tclose(st);
}

inline void write_f32_2d(hid_t grp, const char* name, int n_scan, int n_gpx,
                         const std::vector<float>& data, const char* units, const char* long_name) {
    hsize_t dims[2] = {(hsize_t)n_scan, (hsize_t)n_gpx};
    hsize_t cdims[2] = {(hsize_t)std::min(n_scan, 256), (hsize_t)n_gpx};
    hid_t sp = H5Screate_simple(2, dims, nullptr);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 2, cdims);
    H5Pset_deflate(dcpl, 4);
    float fv = 9.969209968386869e36f;
    H5Pset_fill_value(dcpl, H5T_NATIVE_FLOAT, &fv);
    hid_t ds = H5Dcreate2(grp, name, H5T_NATIVE_FLOAT, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
    write_str_attr(ds, "units", units);
    write_str_attr(ds, "long_name", long_name);
    H5Dclose(ds); H5Pclose(dcpl); H5Sclose(sp);
}

inline bool write_cf18_netcdf4(
    const std::string& path,
    const Ch4OutHeader& hdr,
    const std::vector<Ch4PixelResult>& res
) {
    hid_t f = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (f < 0) { fprintf(stderr, "[ERR] Cannot create NetCDF4 %s\n", path.c_str()); return false; }

    write_str_attr(f, "Conventions", "CF-1.8");
    write_str_attr(f, "title", "Sentinel-5P TROPOMI GPU Full-Physics XCH4 Retrieval (methane-gpu)");
    write_str_attr(f, "source", hdr.mode_id == 1 ? "Coupled NIR (Band 6 O2-A) + SWIR (Band 7+8 CH4/H2O/CO) 6-stream AD + Tikhonov OE"
                                                 : "SWIR-only (Band 7+8 CH4/H2O/CO) + Tikhonov OE");

    hid_t grp = H5Gcreate2(f, "/PRODUCT", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    int ns = (int)hdr.n_scan, ng = (int)hdr.n_gpx;
    size_t tot = (size_t)ns * ng;
    const float FV = 9.969209968386869e36f;

    std::vector<float> lat(tot, FV), lon(tot, FV), xch4(tot, FV), xch4_bc(tot, FV), prec(tot, FV);
    std::vector<float> h2o(tot, FV), co(tot, FV), aodn(tot, FV), aods(tot, FV), asz(tot, FV), az(tot, FV);
    std::vector<float> albs(tot, FV), albn(tot, FV), c2s(tot, FV), c2n(tot, FV), dfs(tot, FV);

    for (const auto& r : res) {
        if (r.scanline < 0 || r.scanline >= ns || r.gpx < 0 || r.gpx >= ng) continue;
        size_t idx = (size_t)r.scanline * ng + r.gpx;
        lat[idx] = r.lat; lon[idx] = r.lon;
        xch4[idx] = r.xch4_raw;
        xch4_bc[idx] = ch4_bc::apply_bias_correction(r.xch4_raw, r.alb_swir);
        prec[idx] = r.xch4_prec;
        h2o[idx] = r.h2o_col; co[idx] = r.co_col;
        aodn[idx] = r.aod_nir; aods[idx] = r.aod_swir;
        asz[idx] = r.aer_size; az[idx] = r.aer_z_km;
        albs[idx] = r.alb_swir; albn[idx] = r.alb_nir;
        c2s[idx] = r.chi2_swir; c2n[idx] = r.chi2_nir;
        dfs[idx] = r.dfs_ch4;
    }

    write_f32_2d(grp, "latitude", ns, ng, lat, "degrees_north", "pixel center latitude");
    write_f32_2d(grp, "longitude", ns, ng, lon, "degrees_east", "pixel center longitude");
    write_f32_2d(grp, "methane_mixing_ratio", ns, ng, xch4, "1e-9", "column-averaged dry-air mole fraction of CH4 (ppb, raw physics)");
    write_f32_2d(grp, "methane_mixing_ratio_bias_corrected", ns, ng, xch4_bc, "1e-9", "small-area albedo bias-corrected column-averaged dry-air mole fraction of CH4 (ppb)");
    write_f32_2d(grp, "methane_mixing_ratio_precision", ns, ng, prec, "1e-9", "1-sigma posterior precision of XCH4 (ppb)");
    write_f32_2d(grp, "water_total_column", ns, ng, h2o, "mol m-2", "retrieved H2O total column");
    write_f32_2d(grp, "carbonmonoxide_total_column", ns, ng, co, "mol m-2", "retrieved CO total column");
    write_f32_2d(grp, "aerosol_optical_thickness_NIR", ns, ng, aodn, "1", "retrieved aerosol optical depth at 765 nm");
    write_f32_2d(grp, "aerosol_optical_thickness_SWIR", ns, ng, aods, "1", "retrieved aerosol optical depth at 2340 nm");
    write_f32_2d(grp, "aerosol_size", ns, ng, asz, "1", "retrieved Junge power-law aerosol size exponent");
    write_f32_2d(grp, "aerosol_mid_altitude", ns, ng, az, "km", "retrieved Gaussian aerosol mid-altitude");
    write_f32_2d(grp, "surface_albedo_SWIR", ns, ng, albs, "1", "retrieved SWIR surface albedo at 2345 nm");
    write_f32_2d(grp, "surface_albedo_NIR", ns, ng, albn, "1", "retrieved NIR surface albedo at 764 nm");
    write_f32_2d(grp, "chi_square_SWIR_reduced", ns, ng, c2s, "1", "reduced chi-square in SWIR (2305-2385 nm)");
    write_f32_2d(grp, "chi_square_NIR_reduced", ns, ng, c2n, "1", "reduced chi-square in NIR (758-770 nm)");
    write_f32_2d(grp, "degrees_of_freedom_methane", ns, ng, dfs, "1", "degrees of freedom for signal of CH4 profile");

    H5Gclose(grp);
    H5Fclose(f);
    printf("[NC4] Wrote CF-1.8 NetCDF4 %s\n", path.c_str());
    return true;
}

} // namespace nc4_ch4
