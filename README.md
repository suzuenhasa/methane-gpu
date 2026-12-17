> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# methane-gpu

A standalone C++/CUDA full-physics methane (XCH₄) retrieval engine for Sentinel-5P TROPOMI (`FP64_OPS = 0` on Turing/consumer GPUs via Dekker–Knuth `df64`, zero-disk `s3://`/`https://` HDF5 VFD streaming, and official NASA ABSCO v5.2 O₂-A spectroscopy). It jointly inverts co-registered **NIR Band 6 (O₂-A, 758.3–769.7 nm)** and **SWIR Band 7+8 (CH₄/H₂O/CO, 2305–2385 nm)** Level-1B spectra on a single consumer GPU, retrieving a 12-layer Tikhonov-regularized CH₄ profile, H₂O and CO columns, aerosol optical depth, Junge size exponent, aerosol layer altitude, surface albedo polynomials, wavelength shifts, NIR chlorophyll fluorescence, and strictly out-of-sample wavelength-mapped SWIR/NIR EOFs (31-parameter coupled optimal estimation).

## Physics & Architecture

- **Line-by-Line Spectroscopy (`cache/swir_static_bundle.bin`, `cache/o2a_static_bundle_absco52.bin`):** HITRAN2020 Voigt cross-sections for CH₄ (18,413 lines), H₂O (3,176 lines), and CO (271 lines) on `N_hr = 18,224` (`2304–2386 nm`, `0.0045 nm`), compressed into a 128-mode 2D `(ln P, ln T)` Legendre LUT evaluated at runtime in FP32 via `cublasSgemm` with 96-sublayer Curtis–Godson pressure integration. O₂-A spectroscopy uses official **NASA ABSCO v5.2 (`o2_v52.hdf`) Speed-Dependent Voigt + line-mixing + embedded O₂-air CIA** (`build_o2a_absco_bundle.py`, cutting Band-6 spectral RMS `1.38% → 0.21–0.31%` and bringing retrieved `AOD_NIR` in line with SRON L2), with open HITRAN Voigt fallback.
- **Zero-FP64 Turing Compute + SWIR Moncet OSS (`cuda/df64.cuh`, `build_oss_swir.py`):** All normal-equation reductions, 16-anchor RBF solves, and parallel `31×31` Levenberg–Marquardt Cholesky factorizations use pure-FP32 Dekker–Knuth double-float (`df64`) arithmetic (`FP64_OPS = 0` verified via `cuobjdump --dump-sass`). Optional Moncet Optimal Spectral Sampling (`--oss`, auto-enabled in `--mode swir-only`) runs SWIR-only retrievals at **`3,650 px/s`** (`-0.12 ± 0.79 ppb` parity vs. exact LBL).
- **Scalar & Vector 3-Stokes Radiative Transfer (`cuda/rt_core_swir_nir.cuh`, `cuda/rt_vector_3stokes.cuh`, `cuda/mie_junge_tables.cuh`):** 12-layer, 6-stream Wiscombe delta-M Adding–Doubling with Nakajima–Tanaka exact untruncated single scattering, Bohren–Huffman Mie lookup tables for a Junge power-law aerosol (`r ∈ [0.10, 10.0] μm`, `m = 1.40 + 0.003i`, `α ∈ [2.5, 5.5]`) coupling 765 nm and 2340 nm with full Mueller GSF moments `(a₁, a₂, a₃, b₁)`, selectable scalar (`--stokes 1`, default) or vector `[I, Q, U]` (`--stokes 3`) RT, and 16-anchor SWIR / 12-anchor NIR 2D farthest-point sampling RBF interpolation in `(u_above, u_below)`.
- **Zero-Disk `s3://` Streaming, Surface Awareness & Standalone L1B Mode (`cuda/s5p_s3_vfd.hpp`, `cuda/s5p_swir_hdf5.hpp`, `cuda/met_profiles.hpp`, `fetch_surface_context.py`):** Direct multi-threaded `libhdf5` chunk decompression supporting both local `.nc` files and zero-disk `s3://` / `https://` HTTP-Range streaming (`CDSE_S3_KEY`/`CDSE_S3_SECRET` AWS SigV4), 215-row ESA CKD Band-7/8 and 448-row Band-6 ISRFs, NASA TSIS-1 HSRS solar-ratio diffuser resampling, and `--standalone-l1b` mode with ETOPO1 DEM `3×3` terrain roughness screening (`z_std_m`), NDSI snow/ice rejection, and 2D swath 3D broken-cloud-adjacency screening. Includes a zero-login pure-Python HTTP-Range COG streamer (`fetch_surface_context.py`) for AWS **Copernicus DEM GLO-30 (30m)** and **ESA WorldCover 10m v200**.
- **Optimal Estimation, Out-of-Sample EOFs & Transparent Bias Correction (`cuda/methane_swath_gpu.cu`, `build_eof_ch4.py`, `cuda/bias_correction.cuh`, `cuda/nc4_ch4_writer.hpp`):** 31-parameter coupled Tikhonov–Rodgers Levenberg–Marquardt solver (`K_EOF = 2` wavelength-mapped SWIR + NIR EOFs trained strictly on Orbit `36506` and applied strictly out-of-sample to all other orbits/continents/seasons), writing CF-1.8 NetCDF4 output containing both untouched raw physics (`methane_mixing_ratio`) and small-area uniform-background SWIR-albedo bias-corrected `XCH₄` (`methane_mixing_ratio_bias_corrected`), alongside 1-σ precision, 12-layer column averaging kernels, and `DFS_CH4`/`DFS_aer`.

## Multi-Orbit Benchmarks & Global Validation (RTX 2070, v2)

Evaluated via the single-command reproducible benchmark [`run_all_6_orbits.sh`](run_all_6_orbits.sh) across **6 full Sentinel-5P TROPOMI orbits** spanning all 4 seasons, both hemispheres, and 5 continents (**`250,307`** RMS-screened pixels in **`346.2 s` total GPU time**, **`743–817 px/s`** Full-Physics exact LBL and **`3,650 px/s`** SWIR-only OSS on a single NVIDIA RTX 2070, 8 GB VRAM, `FP64_OPS = 0`, `compute-sanitizer --tool memcheck` = `0` errors):

| Orbit | Date (UTC) | Season / Region | Valid Pixels | GPU Time | Throughput | vs. SRON L2 bc — Raw (`r` / bias / SD) | vs. SRON L2 bc — Small-Area BC (`r` / bias / SD / MAD) |
|---|---|---|---:|---:|---:|---|---|
| `36340` | 2024-10-17 | Autumn NH (Americas, *OOS*) | 21,616 | 31.0 s | 767.9 px/s | `0.9309` / `-5.59` / `12.23 ppb` | `0.9037` / `-6.33` / `14.18` / `11.77 ppb` |
| `36506` | 2024-10-29 | Autumn EU (Europe & Sahara, *EOF train*) | 91,328 | 119.2 s | **817.1 px/s** | `0.9363` / `+6.56` / `17.99 ppb` | `0.9550` / `-3.74` / `14.35` / `13.47 ppb` |
| `37716` | 2025-01-22 | Winter NH (Americas & Ant., *OOS*) | 31,163 | 43.6 s | 755.2 px/s | `0.9674` / `-3.11` / `19.87 ppb` | `0.9672` / `-0.88` / `17.01` / `15.12 ppb` |
| `38700` | 2025-04-02 | Autumn SH (Australia & E. Asia, *OOS*) | 11,645 | 16.2 s | 773.6 px/s | `0.9332` / `-11.15` / `15.79 ppb` | `0.9441` / `-4.75` / `14.96` / `13.63 ppb` |
| `39560` | 2025-06-01 | Summer NH (Americas, *OOS*) | 43,475 | 64.2 s | 742.7 px/s | `0.8157` / `-4.42` / `12.94 ppb` | `0.8120` / `-2.01` / `13.01` / `12.35 ppb` |
| `39725` | 2025-06-13 | Summer Arctic (Arctic & Europe, *OOS*) | 51,080 | 72.0 s | 759.8 px/s | `0.8397` / `+8.67` / `20.91 ppb` | `0.8781` / `-2.86` / `14.98` / `13.45 ppb` |
| **Combined** | **4 Seasons** | **Global (NH + SH)** | **250,307** | **346.2 s** | **765 px/s** | **`0.9166` / `+1.21` / `18.89 ppb`** | **`0.9419` / `-3.20` / `14.65` / `13.55 ppb`** |

*The small-area SWIR-albedo bias correction (`cuda/bias_correction.cuh`) is fitted strictly within `1,353` snow-free `1.5° × 1.5°` uniform-background boxes (`N = 218,777` pixels, within-box residual `SD = 8.24 ppb`, anchored to `f_alb(0.20) = 0`) using **zero TCCON data and zero SRON L2 inputs**. Wavelength-mapped EOFs (`cache/ch4_eof_v1.bin`) are trained strictly on Orbit `36506` and applied out-of-sample to the other 5 orbits. Scalar (`--stokes 1`), vector (`--stokes 3`), standalone L1B (`--standalone-l1b`), and SWIR-only OSS (`--mode swir-only --oss`) modes all pass `compute-sanitizer --tool memcheck` with `0` errors and `FP64_OPS = 0`.*

### Independent Ground-Truth TCCON GGG2020 Validation

Direct collocation (`≤ 100 km`, `±2 h`, Rodgers averaging-kernel smoothed) against 5 active ground-based TCCON Fourier-transform spectrometers across 7 overpasses and all 4 seasons:

| TCCON Station & Overpass | TCCON Obs (`n_T`) | Sat Pixels (`n_S`) | TCCON (AK-sm) [ppb] | `methane-gpu` Raw (`Δ`) | `methane-gpu` Small-Area BC (`Δ` / spatial SD) | ESA/SRON L2 bc (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|
| Lamont, OK (Oct 2024, Orbit 36340) | 104 | 380 | 1946.1 | 1932.8 (`-13.3`) | 1929.6 (`-16.5` / `5.5`) | 1941.5 (`-4.5`) |
| Karlsruhe, DE (Oct 2024, Orbit 36506) | 54 | 113 | 1927.6 | 1920.2 (`-7.3`) | 1923.3 (`-4.3` / `13.2`) | 1915.8 (`-11.8`) |
| Lamont, OK (Jan 2025, Orbit 37716) | 105 | 606 | 1916.4 | 1909.5 (`-6.9`) | 1909.7 (`-6.7` / `6.4`) | 1913.1 (`-3.3`) |
| Wollongong, AU (Apr 2025, Orbit 38700) | 87 | 222 | 1864.8 | 1836.0 (`-28.8`) | 1844.5 (`-20.4` / `11.7`) | 1846.6 (`-18.2`) |
| Lamont, OK (Jun 2025, Orbit 39560) | 106 | 292 | 1911.9 | 1901.2 (`-10.7`) | 1905.2 (`-6.7` / `5.5`) | 1909.7 (`-2.2`) |
| Park Falls, WI (Jun 2025, Orbit 39560) | 93 | 190 | 1904.4 | 1901.7 (`-2.6`) | 1910.7 (`+6.3` / `8.1`) | 1901.1 (`-3.3`) |
| Sodankylä, FI (Jun 2025, Orbit 39725) | 66 | 207 | 1891.5 | 1861.6 (`-29.9`) | 1873.8 (`-17.7` / `7.8`) | 1878.0 (`-13.6`) |
| **Summary (7 Overpasses, 5 Stations)** | **615** | **2,010** | — | **mean `-14.2`, SD `10.1`, `r = 0.970`** | **mean `-9.4`, SD `8.65`, `r = 0.955`** | **mean `-8.1`, SD `5.85`, `r = 0.987`** |

### Standalone L1B Mode, SWIR OSS Turbo & Single-Orbit Ablations (Orbit 39560)

- **Standalone L1B + ETOPO1 DEM (`--standalone-l1b`, zero `--l2` cloud mask, prior, or surface pressure):** Screens sunlit land pixels using pure Band-6/7/8 ratios + NDSI snow/ice rejection + `3×3` DEM roughness + 2D cloud-adjacency screening, matching SRON L2 bc over `N = 40,565` overlapping `qa >= 0.5` pixels with **`r = 0.8047`, bias `+4.00 ppb`, `SD = 13.40 ppb`** (`H₂O r = 0.993`, `CO r = 0.988`). Hypsometric MSLP-to-ETOPO1 surface pressure agrees with L2 ECMWF `Ps` to `SD = 1.43 hPa` (`z` DEM `SD = 8.4 m`).
- **SWIR-Only OSS Turbo vs. Full-Physics Exact LBL:** SWIR-only with Moncet OSS (`--mode swir-only --oss`) runs at **`3,650.2 px/s`** (`-0.12 ± 0.79 ppb` parity vs. exact LBL SWIR-only), whereas coupled NIR+SWIR full-physics (`o2_v52` + exact LBL + out-of-sample EOFs) runs at **`743–817 px/s`** (`FP64_OPS = 0`) and cuts scatter by more than half (`SD = 12.94–13.01 ppb` on Orbit 39560, `14.65 ppb` across all 250,307 global pixels).
- **1-Command Reproducibility:** Run `bash run_all_6_orbits.sh` to reproduce all 6 orbits, small-area bias correction, 5-station TCCON GGG2020 collocation, and validation plots end-to-end. Zero-disk `s3://eodata/...` URLs are accepted directly on `--bd6/--bd7/--bd8/--ir-sir/--l2` when `CDSE_S3_KEY` and `CDSE_S3_SECRET` are set.

![Multi-Season Global TCCON Validation, Small-Area Bias Correction & Standalone L1B Mode](assets/multi_orbit_tccon_and_bc.png)

![Full-Orbit Swath Validation](assets/orbit39560_swath_validation.png)

![South-Central US Methane Field and Spectral Diagnostics](assets/orbit39560_permian_and_spectra.png)

## Quick Start

### 1. Build

Requires CUDA (`nvcc`, `cublas`), `libhdf5`, `zlib`, and Python 3 (`numpy`, `matplotlib`, `scipy`) for bundle generation and plotting. Adjust `CUDA_DIR`, `ARCH`, and `HDF5_DIR` in [`Makefile`](Makefile) if needed:

```bash
make
```

### 2. Fetch Sentinel-5P Orbit Data, DEM & Synoptic Meteorology

Download a co-located Sentinel-5P orbit (`RA_BD6`, `RA_BD7`, `RA_BD8`, `IR_SIR`, and optional `L2__CH4___` for validation) from the [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/) via `fetch_orbit.py`, synoptic ECMWF/IFS profiles via `fetch_met.py`, and the global `0.05°` ETOPO1 DEM via `fetch_dem.py`:

```bash
export CDSE_S3_KEY="..."
export CDSE_S3_SECRET="..."
python3 fetch_orbit.py --orbit 39560 --ir-date 2025-05-31
python3 fetch_met.py --date 2025-06-01 --hour 18 --out data/orbit39560_met_20250601T18Z.metbin
python3 fetch_dem.py
```

### 3. Build Static Spectroscopy & ISRF Bundles (One-Time)

Download HITRAN2020 `.par` line lists (`ch4_swir.par`, `h2o_swir.par`, `co_swir.par`) and NASA TSIS-1 HSRS solar irradiance into `data/hitran/`, plus the ESA TROPOMI ISRF CKD files, then build the compact GPU LUT bundles (and optionally regenerate Mie tables with `build_mie_tables.py`):

```bash
python3 build_swir_bundle.py
```

### 4. Run Full-Orbit Retrievals & Validation

**Full-Physics Coupled NIR + SWIR (`--l2` for QA/validation):**

```bash
./bin/methane-swath-gpu \
  --bd7 data/orbits/*RA_BD7*39560*.nc \
  --bd8 data/orbits/*RA_BD8*39560*.nc \
  --ir-sir data/orbits/*IR_SIR*39538*.nc \
  --bd6 data/orbits/*RA_BD6*39560*.nc \
  --l2 data/orbits/*L2__CH4*39560*.nc \
  --met data/orbit39560_met_20250601T18Z.metbin \
  --batch 256 --max-iter 7 \
  --out out/orbit39560_fp.ch4out \
  --out-nc out/orbit39560_ch4_fullphysics.nc \
  --dump-spec out/orbit39560_px0_spec.csv
```

**Standalone L1B + ETOPO1 DEM Mode (zero `--l2` dependency):**

```bash
./bin/methane-swath-gpu \
  --bd7 data/orbits/*RA_BD7*39560*.nc \
  --bd8 data/orbits/*RA_BD8*39560*.nc \
  --ir-sir data/orbits/*IR_SIR*39538*.nc \
  --bd6 data/orbits/*RA_BD6*39560*.nc \
  --standalone-l1b --dem cache/global_dem_0p05deg.bin \
  --met data/orbit39560_met_20250601T18Z.metbin \
  --batch 256 --max-iter 7 \
  --out out/orbit39560_standalone.ch4out
```

Add `--stokes 3` for full 3-Stokes `[I, Q, U]` vector RT, or `--mode swir-only` for the fast SWIR-only baseline.

**Reproduce Validation Metrics & Figures:**

```bash
python3 validate_and_plot.py \
  --fp out/orbit39560_fp.ch4out \
  --swir out/orbit39560_swir.ch4out \
  --spec out/orbit39560_px0_spec.csv \
  --out-dir assets

python3 validate_tccon_and_bc.py --fit-bc --plot
```

## Known Limitations & Scope

- **O₂-A spectroscopy & aerosol optical depth:** With NASA ABSCO v5.2 (`o2_v52.hdf`) Speed-Dependent Voigt + line-mixing + embedded O₂-air CIA, Band-6 O₂-A spectral RMS drops from `1.38%` to `0.21–0.31%` and retrieved `AOD_NIR` aligns closely with SRON L2 (`~0.10–0.12`). Aerosol microphysics still uses a single refractive index (`m = 1.40 + 0.003i`) Junge power-law with fixed 2 km Gaussian vertical width rather than multi-species dust/smoke mixtures.
- **Empirical albedo bias correction & dark/snow regimes:** The small-area bias correction (`cuda/bias_correction.cuh`) is calibrated on 6 snow-free orbits (`A_SWIR ≥ 0.04`) without TCCON or L2 input. While it lowers global multi-orbit scatter vs. SRON L2 (`SD = 18.89 → 14.65 ppb`, `r = 0.9419`) and tightens within-overpass TCCON spatial SD (`5.5–13.2 ppb`, `station SD = 8.65 ppb`, `r = 0.955`), high-latitude / dark boreal scenes still show larger inter-station bias spread than official SRON L2 (`station SD = 5.85 ppb`). Raw uncorrected physics (`methane_mixing_ratio`) is always preserved alongside `methane_mixing_ratio_bias_corrected`.
- **Standalone L1B cloud screening:** Pure Band-6/7/8 L1B screening achieves `96.6%` pre-filter recall (`85.7%` post-QA) against ESA's VIIRS-assisted `qa >= 0.5` mask with `SD = 13.40 ppb` on clear overlapping scenes, but without collocated thermal-IR/VIIRS sub-pixel cloud imagery it retains more partly cloudy/lake-edge false positives (~`34%` pre-filter precision) that require post-retrieval `AOD_NIR` and spectral RMS filtering.
- **TCCON validation sample size:** Ground-truth validation currently covers 7 overpasses across 5 TCCON stations (`Lamont`, `Park Falls`, `Karlsruhe`, `Wollongong`, `Sodankylä`) spanning all 4 seasons and both hemispheres; multi-year global TCCON benchmarking across the full 25+ station network remains future work.

## License

MIT License — see [`LICENSE`](LICENSE). Third-party spectroscopy, solar irradiance, ground-truth TCCON, DEM, instrument calibration, and map data attributions are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
