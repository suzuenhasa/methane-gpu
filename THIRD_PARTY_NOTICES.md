# Third-Party Data & Notices

This repository contains original C++/CUDA and Python code licensed under the MIT License (`LICENSE`).
It does not redistribute third-party satellite data, spectroscopic databases, or GIS files; users fetch them directly from their upstream providers under their respective licenses:

1. **Sentinel-5P TROPOMI Level-1B & Level-2 Products** (`L1B_RA_BD6`, `L1B_RA_BD7`, `L1B_RA_BD8`, `L1B_IR_SIR`, `L2__CH4___`, `AUX_ISRF`):
   - Source: Copernicus Data Space Ecosystem (ESA / European Union / SRON / KNMI).
   - License: Free, full and open access under the Copernicus Data Policy.
   - Attribution: Contains modified Copernicus Sentinel data (2025).

2. **HITRAN2020 Molecular Spectroscopic Database & TIPS Partition Functions** (`CH4`, `H2O`, `CO`, `O2`):
   - Source: Center for Astrophysics | Harvard & Smithsonian (`https://hitran.org/`).
   - Reference: Gordon, I. E., et al. (2022), *The HITRAN2020 molecular spectroscopic database*, JQSRT 277, 107949.

3. **NASA TSIS-1 Hybrid Solar Reference Spectrum (HSRS)**:
   - Source: LASP Interactive Solar Irradiance Data Center (LISIRD), University of Colorado Boulder (`https://lasp.colorado.edu/lisird/`).
   - Reference: Coddington, O. M., et al. (2021), *The TSIS-1 Hybrid Solar Reference Spectrum*, Geophys. Res. Lett. 48, e2020GL091709.

4. **Synoptic Meteorology**:
   - Source: Open-Meteo ECMWF/IFS archive API (`https://open-meteo.com/`), CC-BY-4.0.

5. **Natural Earth 1:50m Coastlines & Borders** (used for figure rendering):
   - Source: Natural Earth (`https://www.naturalearthdata.com/`), Public Domain.

6. **TCCON GGG2020 Ground-Truth Validation Data** (Lamont, Park Falls, Karlsruhe, Sodankylä, Wollongong):
   - Source: Total Carbon Column Observing Network (TCCON) Data Archive, hosted by CaltechDATA (`https://tccondata.org/`), CC-BY-4.0.
   - Reference: Wunch, D., et al. (2011), *The Total Carbon Column Observing Network*, Phil. Trans. R. Soc. A 369, 2087–2112.

7. **NOAA ETOPO1 Global Relief Model** (`0.05°` resampled DEM used in `--standalone-l1b` mode):
   - Source: NOAA National Centers for Environmental Information via CoastWatch ERDDAP, Public Domain (US Government work).

8. **Scientific Methodology References**:
   - Butz, A., et al. (2012), *Remote sensing of atmospheric CH4 and CO2 using RemoTeC*, Atmos. Meas. Tech. 5, 1989–2008.
   - Hu, H., et al. (2016), *The operational methane retrieval algorithm for TROPOMI*, Atmos. Meas. Tech. 9, 5423–5440.
   - Lorente, A., et al. (2021), *Methane retrieved from TROPOMI: improvement of the data product and validation of the first 2 years of measurements*, Atmos. Meas. Tech. 14, 665–684.
   - Nakajima, T., & Tanaka, M. (1988), *Algorithms for radiative intensity calculations in moderately thick atmospheres using a truncation approximation*, JQSRT 40, 51–69.
   - Weideman, J. A. C. (1994), *Computation of the complex error function*, SIAM J. Numer. Anal. 31, 1497–1518.
