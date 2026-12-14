> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# methane-gpu

A standalone C++/CUDA full-physics methane (XCH₄) retrieval engine for Sentinel-5P TROPOMI. It jointly inverts co-registered **NIR Band 6 (O₂-A, 758.3–769.7 nm)** and **SWIR Band 7+8 (CH₄/H₂O/CO, 2305–2385 nm)** Level-1B spectra on a single consumer GPU, retrieving a 12-layer Tikhonov-regularized CH₄ profile, H₂O and CO columns, aerosol optical depth, Junge size exponent, aerosol layer altitude, surface albedo polynomials, wavelength shifts, and NIR chlorophyll fluorescence (27-parameter coupled optimal estimation).

## Physics & Architecture

- **Line-by-Line Spectroscopy (`cache/swir_static_bundle.bin`):** HITRAN2020 Voigt cross-sections for CH₄ (18,413 lines), H₂O (3,176 lines), and CO (271 lines) on `N_hr = 18,224` (`2304–2386 nm`, `0.0045 nm`), precomputed in FP64 (Weideman `N=32`, `< 3.1×10⁻¹⁴` error vs. `wofz`) and compressed into a 128-mode 2D `(ln P, ln T)` Legendre lookup table evaluated at runtime in FP32 via `cublasSgemm` with 96-sublayer (8-point Gauss–Legendre) Curtis–Godson pressure integration. O₂-A spectroscopy uses a 96-mode 2D Legendre LUT plus O₂–O₂ collision-induced absorption.
- **Scalar & Vector 3-Stokes Radiative Transfer (`cuda/rt_core_swir_nir.cuh`, `cuda/rt_vector_3stokes.cuh`, `cuda/mie_junge_tables.cuh`):** 12-layer, 6-stream Wiscombe delta-M Adding–Doubling with Nakajima–Tanaka exact untruncated single scattering, Bohren–Huffman Mie lookup tables for a Junge power-law aerosol (`r ∈ [0.10, 10.0] μm`, `m = 1.40 + 0.003i`, `α ∈ [2.5, 5.5]`) coupling 765 nm and 2340 nm with full Mueller GSF moments `(a₁, a₂, a₃, b₁)`, selectable scalar (`--stokes 1`, default) or vector `[I, Q, U]` (`--stokes 3`) RT, and 16-anchor 2D farthest-point sampling RBF interpolation in `(u_above, u_below)`.
- **Instrument Model, DEM & Standalone L1B Mode (`cuda/s5p_swir_hdf5.hpp`, `cuda/met_profiles.hpp`):** Direct multi-threaded `libhdf5` chunk decompression (`H5Dread_chunk` + `zlib`), 215-row ESA CKD Band-7/8 and 448-row Band-6 ISRFs, NASA TSIS-1 HSRS solar-ratio diffuser resampling (`IR_SIR` onto Band-7/8 nominal wavelengths) with day-of-year Earth–Sun distance scaling, geodesic Band-6 native-detector co-registration, and optional `--standalone-l1b` mode using a global `0.05°` ETOPO1 DEM (`cache/global_dem_0p05deg.bin`), hypsometric MSLP-to-DEM surface pressure, NOAA GML zonal/stratospheric CH₄ priors, and pure-L1B Band-6/7/8 cloud screening with zero `--l2` dependency.
- **Optimal Estimation & Transparent Bias Correction (`cuda/methane_swath_gpu.cu`, `cuda/bias_correction.cuh`, `cuda/nc4_ch4_writer.hpp`):** 27-parameter coupled Tikhonov–Rodgers Levenberg–Marquardt solver (`cublasSgemmStridedBatched` FP32 normal equations + FP64 Cholesky solve in shared memory), writing CF-1.8 NetCDF4 output containing both untouched raw physics (`methane_mixing_ratio`) and an optional small-area uniform-background SWIR-albedo bias-corrected field (`methane_mixing_ratio_bias_corrected`), alongside 1-σ precision, 12-layer column averaging kernels, and `DFS_CH4`/`DFS_aer`.

## Multi-Orbit Benchmarks & Global Validation (RTX 2070)

Evaluated across **6 full Sentinel-5P TROPOMI orbits** spanning all 4 seasons, both hemispheres, and 5 continents (**`249,983`** RMS-screened pixels in **`415.8 s` total GPU time**, `~600–706 px/s` on a single NVIDIA RTX 2070, 8 GB VRAM, CUDA 11.8):

| Orbit | Date (UTC) | Season / Region | Valid Pixels | GPU Time | Throughput | vs. SRON L2 bc — Raw (`r` / bias / SD) | vs. SRON L2 bc — Small-Area BC (`r` / bias / SD / MAD) |
|---|---|---|---:|---:|---:|---|---|
| `36340` | 2024-10-17 | Autumn NH (Americas) | 21,578 | 40.2 s | 591.4 px/s | `0.9158` / `-3.07` / `15.20 ppb` | `0.8939` / `-4.11` / `16.57` / `13.21 ppb` |
| `36506` | 2024-10-29 | Autumn EU (Europe & Sahara) | 91,178 | 138.0 s | 706.2 px/s | `0.9488` / `+5.10` / `16.76 ppb` | `0.9559` / `-1.35` / `14.90` / `14.64 ppb` |
| `37716` | 2025-01-22 | Winter NH (Americas & Ant.) | 31,139 | 49.7 s | 663.3 px/s | `0.9623` / `-3.39` / `20.34 ppb` | `0.9596` / `-2.15` / `18.09` / `16.05 ppb` |
| `38700` | 2025-04-02 | Autumn SH (Australia & E. Asia) | 11,621 | 18.5 s | 676.7 px/s | `0.9083` / `-9.15` / `18.28 ppb` | `0.9094` / `-3.95` / `18.78` / `16.36 ppb` |
| `39560` | 2025-06-01 | Summer NH (Americas) | 43,423 | 85.1 s | 560.3 px/s | `0.8023` / `-1.89` / `13.91 ppb` | `0.7972` / `-0.21` / `14.11` / `13.16 ppb` |
| `39725` | 2025-06-13 | Summer Arctic (Arctic & Europe) | 51,044 | 84.4 s | 648.6 px/s | `0.8643` / `+0.91` / `17.77 ppb` | `0.8643` / `-4.40` / `15.63` / `14.36 ppb` |
| **Combined** | **4 Seasons** | **Global (NH + SH)** | **249,983** | **415.8 s** | **635 px/s** | **`0.9305` / `+0.55` / `17.59 ppb`** | **`0.9368` / `-2.21` / `15.80` / `14.49 ppb`** |

*The small-area SWIR-albedo bias correction (`cuda/bias_correction.cuh`) is fitted strictly within `1,349` snow-free `1.5° × 1.5°` uniform-background boxes (`N = 217,493` pixels, anchored to `f_alb(0.20) = 0`) using **zero TCCON data and zero SRON L2 inputs**. Scalar (`--stokes 1`), vector (`--stokes 3`), standalone L1B (`--standalone-l1b`), and SWIR-only modes all pass `compute-sanitizer --tool memcheck` with `0` errors.*

### Independent Ground-Truth TCCON GGG2020 Validation

Direct collocation (`≤ 100 km`, `±2 h`, Rodgers averaging-kernel smoothed) against 5 active ground-based TCCON Fourier-transform spectrometers across 7 overpasses and all 4 seasons:

| TCCON Station & Overpass | TCCON Obs (`n_T`) | Sat Pixels (`n_S`) | TCCON (AK-sm) [ppb] | `methane-gpu` Raw (`Δ`) | `methane-gpu` Small-Area BC (`Δ` / spatial SD) | ESA/SRON L2 bc (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|
| Lamont, OK (Oct 2024, Orbit 36340) | 104 | 380 | 1946.1 | 1936.2 (`-9.9`) | 1933.9 (`-12.2` / `8.2`) | 1941.5 (`-4.5`) |
| Karlsruhe, DE (Oct 2024, Orbit 36506) | 54 | 113 | 1927.6 | 1915.0 (`-12.6`) | 1915.7 (`-11.8` / `11.2`) | 1915.8 (`-11.8`) |
| Lamont, OK (Jan 2025, Orbit 37716) | 105 | 606 | 1916.4 | 1908.6 (`-7.9`) | 1908.4 (`-8.0` / `7.5`) | 1913.1 (`-3.3`) |
| Wollongong, AU (Apr 2025, Orbit 38700) | 87 | 217 | 1864.8 | 1842.6 (`-22.3`) | 1849.4 (`-15.5` / `11.6`) | 1847.4 (`-17.4`) |
| Lamont, OK (Jun 2025, Orbit 39560) | 106 | 292 | 1911.9 | 1907.6 (`-4.4`) | 1909.4 (`-2.5` / `6.1`) | 1909.7 (`-2.2`) |
| Park Falls, WI (Jun 2025, Orbit 39560) | 93 | 190 | 1904.4 | 1907.9 (`+3.6`) | 1915.5 (`+11.1` / `11.1`) | 1901.1 (`-3.3`) |
| Sodankylä, FI (Jun 2025, Orbit 39725) | 66 | 207 | 1891.5 | 1864.6 (`-26.9`) | 1875.7 (`-15.9` / `8.4`) | 1878.0 (`-13.6`) |
| **Summary (7 Overpasses, 5 Stations)** | **615** | **2,005** | — | **mean `-11.5`, SD `9.6`, `r = 0.959`** | **mean `-7.8`, SD `8.8`, `r = 0.944`** | **mean `-8.0`, SD `5.6`, `r = 0.988`** |

### Standalone L1B Mode, Vector Stokes & Single-Orbit Ablations (Orbit 39560)

- **Standalone L1B + ETOPO1 DEM (`--standalone-l1b`, zero `--l2` cloud mask, prior, or surface pressure):** Screens `270,089` sunlit land pixels to `130,487` clear candidates in `44.0 s` I/O (`96.6%` recall against ESA VIIRS-assisted `qa >= 0.5`), retrieves all `130,487` pixels in `243.3 s` GPU (`536.4 px/s`), and matches SRON L2 bc over `N = 40,565` overlapping `qa >= 0.5` pixels with **`r = 0.8047`, bias `+4.00 ppb`, `SD = 13.40 ppb`, `MAD = 12.93 ppb`** (`H₂O r = 0.9930`, `CO r = 0.9880`; Lamont TCCON `1910.9` vs. `1912.0 ppb`, `Δ = -1.2 ppb`). Hypsometric MSLP-to-ETOPO1 surface pressure agrees with L2 ECMWF `Ps` to `SD = 1.43 hPa` (`z` DEM `SD = 8.4 m`).
- **Vector 3-Stokes RT (`--stokes 3`):** Verified against Coulson–Dave–Sekera pure-Rayleigh benchmarks; on a 512-pixel Orbit 39560 A/B test, enabling `[I, Q, U]` shifts XCH₄ SD by ~`0.2 ppb` (`14.30 → 14.10 ppb`, `r: 0.7810 → 0.7859`) at ~`10×` compute cost, confirming scalar RT is accurate to ~`0.2 ppb` for SWIR/NIR XCH₄ while the remaining `AOD_NIR` offset (`0.26` vs. `0.11`) stems primarily from O₂-A Voigt vs. line-mixing spectroscopy.
- **SWIR-Only Baseline vs. Full-Physics (Orbit 39560):** SWIR-only runs in `27.95 s` GPU (`1,705 px/s`) but shows strong albedo-dependent scatter (`r = 0.5828`, `SD = 30.06 ppb` vs. SRON L2 bc), whereas coupled NIR+SWIR full-physics runs in `85.06 s` GPU (`560 px/s`, `97.95 s` wall) and cuts scatter by more than half (`SD = 13.91 ppb`; Permian Basin `N = 74`: `r = 0.8295`, `SD = 8.1 ppb`).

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

- **O₂-A line mixing & aerosol optical depth:** Both scalar (`--stokes 1`) and vector (`--stokes 3`) retrievals use Voigt O₂-A cross-sections plus O₂–O₂ CIA rather than full Tran–Hartmann first-order O₂-A line mixing, and a single refractive index (`m = 1.40 + 0.003i`) Junge power-law aerosol with fixed 2 km Gaussian width. While NIR+SWIR coupling removes the ~80 ppb SWIR-only albedo error, retrieved median `AOD_NIR` (`0.260` on Orbit 39560) remains higher than SRON L2 (`0.110`).
- **Empirical albedo bias correction & dark/snow regimes:** The small-area bias correction (`cuda/bias_correction.cuh`) is calibrated on 6 snow-free orbits (`A_SWIR ≥ 0.04`) without TCCON or L2 input. While it lowers multi-orbit scatter vs. SRON L2 (`SD = 17.59 → 15.80 ppb`) and improves overall TCCON mean bias (`-11.5 → -7.8 ppb`, station `SD = 9.6 → 8.8 ppb`), dark boreal scenes (`A_SWIR ≈ 0.05–0.07`, e.g., Park Falls) and snow/ice-covered high latitudes (`A_SWIR < 0.04`) still exhibit larger residual variance than official SRON L2 (`station SD = 5.6 ppb` over the 7 overpasses). Raw uncorrected physics (`methane_mixing_ratio`) is always preserved alongside `methane_mixing_ratio_bias_corrected`.
- **Standalone L1B cloud screening:** Pure Band-6/7/8 L1B screening achieves `96.6%` pre-filter recall (`85.7%` post-QA) against ESA's VIIRS-assisted `qa >= 0.5` mask with `SD = 13.40 ppb` on clear overlapping scenes, but without collocated thermal-IR/VIIRS sub-pixel cloud imagery it retains more partly cloudy/lake-edge false positives (~`34%` pre-filter precision) that require post-retrieval `AOD_NIR` and spectral RMS filtering.
- **TCCON validation sample size:** Ground-truth validation currently covers 7 overpasses across 5 TCCON stations (`Lamont`, `Park Falls`, `Karlsruhe`, `Wollongong`, `Sodankylä`) spanning all 4 seasons and both hemispheres; multi-year global TCCON benchmarking across the full 25+ station network remains future work.

## License

MIT License — see [`LICENSE`](LICENSE). Third-party spectroscopy, solar irradiance, ground-truth TCCON, DEM, instrument calibration, and map data attributions are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
