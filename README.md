# methane-gpu

A standalone C++/CUDA full-physics methane (XCH₄) retrieval engine for Sentinel-5P TROPOMI. It jointly inverts co-registered **NIR Band 6 (O₂-A, 758.3–769.7 nm)** and **SWIR Band 7+8 (CH₄/H₂O/CO, 2305–2385 nm)** Level-1B spectra on a single consumer GPU, retrieving a 12-layer Tikhonov-regularized CH₄ profile, H₂O and CO columns, aerosol optical depth, Junge size exponent, aerosol layer altitude, surface albedo polynomials, wavelength shifts, and NIR chlorophyll fluorescence (27-parameter coupled optimal estimation).

## Physics & Architecture

- **Line-by-Line Spectroscopy (`cache/swir_static_bundle.bin`):** HITRAN2020 Voigt cross-sections for CH₄ (18,413 lines), H₂O (3,176 lines), and CO (271 lines) on `N_hr = 18,224` (`2304–2386 nm`, `0.0045 nm`), precomputed in FP64 (Weideman `N=32`, `< 3.1×10⁻¹⁴` error vs. `wofz`) and compressed into a 128-mode 2D `(ln P, ln T)` Legendre lookup table evaluated at runtime in FP32 via `cublasSgemm` with 96-sublayer (8-point Gauss–Legendre) Curtis–Godson pressure integration. O₂-A spectroscopy uses a 96-mode 2D Legendre LUT plus O₂–O₂ collision-induced absorption.
- **Radiative Transfer (`cuda/rt_core_swir_nir.cuh`, `cuda/mie_junge_tables.cuh`):** 12-layer, 6-stream Wiscombe delta-M Adding–Doubling with Nakajima–Tanaka exact untruncated single scattering, Bohren–Huffman Mie lookup tables for a Junge power-law aerosol (`m = 1.40 + 0.003i`, `α ∈ [2.5, 5.5]`) coupling 765 nm and 2340 nm, and 16-anchor 2D farthest-point sampling RBF interpolation in `(u_above, u_below)`.
- **Instrument Model & Co-Registration (`cuda/s5p_swir_hdf5.hpp`):** Direct multi-threaded `libhdf5` chunk decompression (`H5Dread_chunk` + `zlib`), 215-row ESA CKD Band-7/8 and 448-row Band-6 ISRFs, NASA TSIS-1 HSRS solar-ratio diffuser resampling (`IR_SIR` onto Band-7/8 nominal wavelengths), and geodesic Band-6 native-detector co-registration without radiance interpolation.
- **Optimal Estimation (`cuda/methane_swath_gpu.cu`):** 27-parameter coupled Tikhonov–Rodgers Levenberg–Marquardt solver (`cublasSgemmStridedBatched` FP32 normal equations + FP64 Cholesky solve in shared memory), producing exact posterior covariance, 1-σ XCH₄ precision, 12-layer column averaging kernels, and degrees of freedom for signal (`DFS_CH4`, `DFS_aer`), written to CF-1.8 NetCDF4.

## Orbit 39560 Benchmarks & Validation (RTX 2070)

Tested on full Sentinel-5P TROPOMI **Orbit 39560** (`2025-06-01`, **47,663 valid L2 pixels** across South and North America) on a single NVIDIA RTX 2070 (8 GB VRAM, CUDA 11.8):

| Configuration | GPU Time | GPU Throughput | Wall Time (incl. HDF5 I/O) | vs. SRON L2 bc (`r` / bias / SD / MAD) | H₂O `r` | CO `r` |
|---|---:|---:|---:|---|---:|---:|
| Full-Physics NIR+SWIR (baseline, 9 iter) | 392.65 s | 121.4 px/s (`8.24 ms/px`) | 439.23 s | `0.7799` / `-3.55` / `15.60` / `14.40 ppb` | `0.9949` | `0.9821` |
| **Full-Physics NIR+SWIR (optimized, 7 iter)** | **74.93 s** | **636.1 px/s (`1.57 ms/px`)** | **112.86 s** | **`0.8072` / `-1.74` / `13.74` / `12.54 ppb`** | **`0.9952`** | **`0.9854`** |
| SWIR-Only Baseline (baseline, 7 iter) | 131.05 s | 363.7 px/s (`2.75 ms/px`) | 137.04 s | `0.5827` / `-12.37` / `30.02` / `25.0 ppb` | `0.9829` | `0.9773` |
| **SWIR-Only Baseline (optimized, 7 iter)** | **27.95 s** | **1,705.0 px/s (`0.59 ms/px`)** | **33.81 s** | **`0.5828` / `-12.27` / `30.06` / `25.02 ppb`** | **`0.9829`** | **`0.9773`** |

*Validation metrics are computed over the `N = 43,424` RMS-screened pixels (`SWIR RMS < 3%` and `NIR RMS < 3%`; median `SWIR RMS = 0.802%`, median `NIR RMS = 0.772%`, median `DFS_CH4 = 1.27`, `DFS_aer = 1.07`) with **no empirical albedo post-correction**. Against un-bias-corrected SRON L2 raw XCH₄: `r = 0.7716`, median bias `+4.03 ppb`, `SD = 15.58 ppb`. Regional checks: Permian Basin (`N = 74`, `r = 0.8103`, `SD = 8.5 ppb`, p95 `1945.9` vs. `1943.6 ppb`), South-Central US (`N = 3,858`, `r = 0.749`, `SD = 12.2 ppb`), Lamont OK (`N = 387`, `SD = 9.2 ppb`). Both full-physics and SWIR-only modes pass `compute-sanitizer --tool memcheck` with `0` errors.*

![Full-Orbit Swath Validation](assets/orbit39560_swath_validation.png)

![South-Central US Methane Field and Spectral Diagnostics](assets/orbit39560_permian_and_spectra.png)

## Quick Start

### 1. Build

Requires CUDA (`nvcc`, `cublas`), `libhdf5`, `zlib`, and Python 3 (`numpy`, `matplotlib`, `scipy`, `requests`) for bundle generation and plotting. Adjust `CUDA_DIR`, `ARCH`, and `HDF5_DIR` in [`Makefile`](Makefile) if needed:

```bash
make
```

### 2. Fetch Sentinel-5P Orbit Data & Synoptic Meteorology

Download a co-located Sentinel-5P orbit (`RA_BD6`, `RA_BD7`, `RA_BD8`, `IR_SIR`, and optional `L2__CH4___` for cloud screening/validation) from the [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/) using CDSE S3 credentials or `fetch_orbit.py`, plus synoptic ECMWF/IFS temperature and surface-pressure profiles via `fetch_met.py`:

```bash
python3 fetch_orbit.py --orbit 39560 --out-dir data/orbits
python3 fetch_met.py --date 2025-06-01 --hour 18 --out data/orbit39560_met_20250601T18Z.metbin
```

### 3. Build Static Spectroscopy & ISRF Bundles (One-Time)

Download HITRAN2020 `.par` line lists (`ch4_swir.par`, `h2o_swir.par`, `co_swir.par`) and NASA TSIS-1 HSRS solar irradiance into `data/hitran/`, plus the ESA TROPOMI ISRF CKD files, then build the compact GPU LUT bundles:

```bash
python3 build_swir_bundle.py
```

### 4. Run Full-Orbit Retrievals & Validation Plots

**Full-Physics Coupled NIR + SWIR (`~75 s` GPU / `~113 s` wall on RTX 2070):**

```bash
./bin/methane-swath-gpu \
  --bd7 data/orbits/*RA_BD7*.nc \
  --bd8 data/orbits/*RA_BD8*.nc \
  --ir-sir data/orbits/*IR_SIR*.nc \
  --bd6 data/orbits/*RA_BD6*.nc \
  --l2 data/orbits/*L2__CH4*.nc \
  --met data/orbit39560_met_20250601T18Z.metbin \
  --batch 256 --max-iter 7 \
  --out out/orbit39560_fp.ch4out \
  --out-nc out/orbit39560_ch4_fullphysics.nc \
  --dump-spec out/orbit39560_px0_spec.csv
```

**SWIR-Only Baseline (`~28 s` GPU / `~34 s` wall on RTX 2070):**

```bash
./bin/methane-swath-gpu \
  --bd7 data/orbits/*RA_BD7*.nc \
  --bd8 data/orbits/*RA_BD8*.nc \
  --ir-sir data/orbits/*IR_SIR*.nc \
  --l2 data/orbits/*L2__CH4*.nc \
  --met data/orbit39560_met_20250601T18Z.metbin \
  --mode swir-only --batch 256 --max-iter 7 \
  --out out/orbit39560_swir.ch4out
```

**Reproduce Validation Metrics & Figures:**

```bash
python3 validate_and_plot.py \
  --fp out/orbit39560_fp.ch4out \
  --swir out/orbit39560_swir.ch4out \
  --spec out/orbit39560_px0_spec.csv \
  --out-dir assets
```

## Known Limitations & Scope

- **Single-orbit validation:** Quantitative validation so far covers Sentinel-5P Orbit 39560 (`2025-06-01`, `47,663` pixels) against official ESA/SRON `S5P_OFFL_L2__CH4___`. Direct validation against ground-based TCCON Fourier-transform spectrometers across multiple seasons and viewing geometries has not yet been performed.
- **Scalar 6-stream RT & aerosol optics:** The Adding–Doubling solver is scalar (`I` only; no Stokes polarization) and uses a single refractive index (`m = 1.40 + 0.003i`) Junge power-law Mie model with fixed 2 km Gaussian vertical width. While the NIR+SWIR aerosol coupling removes the ~80 ppb dark-to-bright SWIR albedo bias (`SD = 13.74 ppb` vs. `30.06 ppb` SWIR-only), retrieved median `AOD_NIR` (`0.253`) is higher than SRON L2 (`0.110`), reflecting differences in aerosol refractive index, polarization, and surface-albedo regularization.
- **No empirical post-hoc bias correction:** Reported XCH₄ values are direct physics outputs (`xch4_raw`); no albedo-dependent or cross-track empirical bias correction is applied. A residual negative bias (`~-14 ppb`) remains over very dark surfaces (`A_SWIR < 0.05`).
- **Cloud screening & a priori:** In validation runs using `--l2`, cloud/QA filtering (`qa_value >= 0.5`) and prior CH₄/surface-pressure profiles are taken from the paired L2 file (or synoptic ECMWF/IFS meteorology via `--met`). Standalone cloud-free pixel screening from L1B/VIIRS without L2 input is outside the current scope.

## License

MIT License — see [`LICENSE`](LICENSE). Third-party spectroscopy, solar irradiance, instrument calibration, and map data attributions are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
