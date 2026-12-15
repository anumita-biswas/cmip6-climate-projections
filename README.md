# CMIP6 Regional Climate Projections (`1985–2100`)

Downscaled **CMIP6** (*Coupled Model Intercomparison Project Phase 6*) near-surface air temperature (`tas`, °C) and precipitation (`pr`, mm/day and % change) projections from `1985–2100` for **United States (CONUS)**, **North America**, **Europe**, **Asia**, **India**, **Australia**, **South America**, and **Africa** using **`NASA/GDDP-CMIP6`** (`0.25°` daily downscaled projections) via Google Earth Engine.

## Interactive Report (GitHub Pages)
The clean static website lives in [`docs/`](docs/) (`docs/index.html`, all regional spatial maps, combined summary charts, and downloadable CSVs). To publish via **GitHub Pages**, configure **Settings → Pages → Deploy from a branch → `main` / `/docs`**.

## Scenarios & 5-Model Ensemble
- **Historical Baseline:** `historical` (`1985–2014`)
- **Projections (`2015–2100`):**
  - **`SSP2-4.5`** (*Shared Socioeconomic Pathway 2 — "Middle of the Road"*): Moderate mitigation, stabilizing radiative forcing near `4.5 W/m²` by 2100.
  - **`SSP5-8.5`** (*Shared Socioeconomic Pathway 5 — "Fossil-Fueled Development"*): High fossil-fuel emissions with minimal mitigation, reaching `8.5 W/m²` by 2100.
- **Equal-Weighted 5-Model CMIP6 Ensemble:** `ACCESS-CM2` (CSIRO–ARCCSS), `CESM2` (NCAR), `EC-Earth3` (EC-Earth Consortium), `MIROC6` (JAMSTEC/AORI/NIES/R-CCS), `MPI-ESM1-2-HR` (Max Planck Institute).
- **Regions (`USDOS/LSIB_SIMPLE/2017`):**
  - `united_states` — Continental United States (CONUS)
  - `north_america` — North America & Central America
  - `europe` — Europe (including European Russia up to `45°E`)
  - `asia` — Asia (all Asian `wld_rgn` sub-regions + Asian Russia)
  - `india` — India
  - `australia` — Australia (Southern Hemisphere representation)
  - `south_america` — South America
  - `africa` — Africa

## Reproducing & Adding New Regions
```bash
# 1. Fetch one or more regions from Google Earth Engine (5-worker parallel download, cached under outputs/cache/)
python3 cmip6_projections.py --project <YOUR_GCP_PROJECT_ID> --region australia --workers 5

# 2. Rebuild combined multi-region CSVs & PNG charts from cache without hitting Earth Engine
python3 cmip6_projections.py --plot-cached-only --skip-maps

# 3. Rebuild the interactive HTML report, dryness/latitude CSV, and sync the docs/ GitHub Pages folder
python3 build_html_report.py
```

## Public Assets (`docs/`)
- `index.html` — Interactive climate projections report (zero external CDN dependencies; works offline or on GitHub Pages).
- `01_regional_temp_and_precip_trajectories.png` — 8-region `1985–2100` temperature anomaly (°C) and precipitation (% change) trajectories with 5-model min–max spread.
- `02_mid_and_end_century_comparison.png` — Mid-century (`2041–2070`) and End-of-century (`2071–2100`) comparison across all 8 regions and scenarios.
- `03_spatial_projections_<region>.png` — End-of-century (`2071–2100` vs. `1985–2014`) spatial $\Delta T$ (°C) and $\Delta P$ (%) maps for each region (`SSP2-4.5` & `SSP5-8.5`).
- `cmip6_regional_projections_timeseries.csv` — Full annual regional timeseries per model & scenario.
- `cmip6_regional_summary_2041_2100.csv` — Mid- and end-of-century ensemble mean & min–max summary table.
- `cmip6_regional_dryness_and_latitude_stats.csv` — Area-weighted (`cos(lat)`) land drying shares, latitude-band averages, and sub-regional drying/wetting hotspots.
