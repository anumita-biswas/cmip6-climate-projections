"""Future temperature and precipitation projections (CMIP6) for the United States,
North America, Europe, Asia, and India via Google Earth Engine (NASA/GDDP-CMIP6).

Dataset: NASA/GDDP-CMIP6 (0.25° downscaled daily CMIP6 projections, 1950-2100)
Scenarios:
  - historical (1985-2014 baseline)
  - ssp245     (2015-2100 moderate emissions)
  - ssp585     (2015-2100 high emissions)

Variables:
  - tas : Near-surface air temperature (converted from K to °C)
  - pr  : Precipitation rate (converted from kg/m^2/s to mm/day and % change vs 1985-2014)

Outputs in future_climate_projections/outputs/:
  - 01_regional_temp_and_precip_trajectories.png
  - 02_mid_and_end_century_comparison.png
  - 03_spatial_projections_<region>.png  (for each region)
  - cmip6_regional_projections_timeseries.csv
  - cmip6_regional_summary_2041_2100.csv

Usage:
    python3 future_climate_projections/cmip6_projections.py --project earthengineexpt96826
    python3 future_climate_projections/cmip6_projections.py --project earthengineexpt96826 --region india united_states
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import ssl
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

if ssl.get_default_verify_paths().cafile is None:
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except ImportError:
        pass

import ee
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E6E6E6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFAFA",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
CACHE_DIR = OUT_DIR / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODELS = [
    "ACCESS-CM2",
    "CESM2",
    "EC-Earth3",
    "MIROC6",
    "MPI-ESM1-2-HR",
]

BASE_START, BASE_END = 1985, 2014
PROJ_START, PROJ_END = 2015, 2100

REGIONS = {
    "united_states": {
        "title": "United States (CONUS)",
        "bbox": (-125.0, 24.0, -66.5, 49.8),
        "center_lat": 38.0,
        "reduce_scale_m": 75_000,
        "map_ddeg": 0.25,
        "mode": "country",
        "country_na": "United States",
    },
    "north_america": {
        "title": "North America",
        "bbox": (-168.0, 14.0, -52.0, 75.0),
        "center_lat": 48.0,
        "reduce_scale_m": 150_000,
        "map_ddeg": 0.5,
        "mode": "wld_rgn",
        "wld_rgns": ["North America", "Central America"],
    },
    "europe": {
        "title": "Europe",
        "bbox": (-12.0, 34.5, 45.0, 71.5),
        "center_lat": 52.0,
        "reduce_scale_m": 75_000,
        "map_ddeg": 0.5,
        "mode": "wld_rgn_plus_russia",
        "wld_rgns": ["Europe"],
    },
    "asia": {
        "title": "Asia",
        "bbox": (25.0, -10.0, 179.5, 78.0),
        "center_lat": 36.0,
        "reduce_scale_m": 150_000,
        "map_ddeg": 0.5,
        "mode": "asia_dynamic",
    },
    "india": {
        "title": "India",
        "bbox": (67.0, 6.5, 98.0, 37.5),
        "center_lat": 22.0,
        "reduce_scale_m": 50_000,
        "map_ddeg": 0.25,
        "mode": "country",
        "country_na": "India",
    },
    "australia": {
        "title": "Australia",
        "bbox": (112.0, -44.5, 155.0, -9.5),
        "center_lat": -26.0,
        "reduce_scale_m": 75_000,
        "map_ddeg": 0.25,
        "mode": "country",
        "country_na": "Australia",
    },
    "south_america": {
        "title": "South America",
        "bbox": (-82.5, -56.5, -34.0, 13.5),
        "center_lat": -18.0,
        "reduce_scale_m": 100_000,
        "map_ddeg": 0.5,
        "mode": "wld_rgn",
        "wld_rgns": ["South America"],
    },
    "africa": {
        "title": "Africa",
        "bbox": (-18.5, -35.5, 52.0, 38.0),
        "center_lat": 2.0,
        "reduce_scale_m": 125_000,
        "map_ddeg": 0.5,
        "mode": "wld_rgn",
        "wld_rgns": ["Africa"],
    },
}

SCENARIO_COLORS = {
    "historical": "#2D3142",
    "ssp245": "#E09F3E",
    "ssp585": "#C84B31",
}
SCENARIO_LABELS = {
    "historical": "Historical (1985–2014)",
    "ssp245": "SSP2-4.5 (Moderate)",
    "ssp585": "SSP5-8.5 (High Emissions)",
}


def init_ee(project: str) -> None:
    proj = project or os.environ.get("EE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    try:
        ee.data.get_persistent_credentials()
    except Exception:
        ee.Authenticate()
    if not proj:
        raise SystemExit("Pass --project YOUR_LOWERCASE_GCP_PROJECT_ID (or set EE_PROJECT).")
    ee.Initialize(project=proj)


def get_region_geometry(region_key: str, all_wld_rgns: list = None) -> ee.Geometry:
    """Build clean land geometry for each region from USDOS/LSIB_SIMPLE/2017."""
    cfg = REGIONS[region_key]
    bbox = ee.Geometry.Rectangle(list(cfg["bbox"]))
    lsib = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")

    if cfg["mode"] == "country":
        fc = lsib.filter(ee.Filter.eq("country_na", cfg["country_na"]))
    elif cfg["mode"] == "wld_rgn":
        fc = lsib.filter(ee.Filter.inList("wld_rgn", cfg["wld_rgns"]))
    elif cfg["mode"] == "wld_rgn_plus_russia":
        fc = lsib.filter(
            ee.Filter.Or(
                ee.Filter.inList("wld_rgn", cfg["wld_rgns"]),
                ee.Filter.eq("country_na", "Russia"),
            )
        )
    elif cfg["mode"] == "asia_dynamic":
        asia_rgns = [r for r in (all_wld_rgns or []) if "asia" in r.lower()]
        if not asia_rgns:
            asia_rgns = ["Asia", "South Asia", "East Asia", "Central Asia", "SE Asia", "SW Asia"]
        fc = lsib.filter(
            ee.Filter.Or(
                ee.Filter.inList("wld_rgn", asia_rgns),
                ee.Filter.eq("country_na", "Russia"),
            )
        )
    else:
        raise ValueError(f"Unknown mode for {region_key}")

    # Simplify multipolygons so Earth Engine reduceRegion runs fast on coarse 0.25° (~28 km) CMIP6 grids.
    geom = fc.geometry().intersection(bbox, ee.ErrorMargin(5000))
    geom = geom.simplify(10_000 if cfg["mode"] == "country" else 15_000)
    return geom


def _query_years_with_backoff(
    region_key: str,
    geom: ee.Geometry,
    col: ee.ImageCollection,
    model: str,
    scenario: str,
    y_start: int,
    y_end: int,
    scale_m: int,
    tile_scale: int = 4,
) -> list:
    """Query annual tas/pr over [y_start, y_end], splitting into smaller year blocks on EE memory errors."""
    years = ee.List.sequence(y_start, y_end)

    def per_year(y):
        y = ee.Number(y)
        ann = col.filter(ee.Filter.calendarRange(y, y, "year")).mean()
        tas_c = ann.select("tas").subtract(273.15).rename("tas_c")
        pr_mm = ann.select("pr").multiply(86400.0).rename("pr_mm_day")
        stats_dict = tas_c.addBands(pr_mm).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geom,
            scale=scale_m,
            maxPixels=1e9,
            bestEffort=True,
            tileScale=tile_scale,
        )
        return ee.Feature(None, {
            "year": y,
            "tas_c": stats_dict.get("tas_c"),
            "pr_mm_day": stats_dict.get("pr_mm_day"),
        })

    for attempt in range(1, 4):
        try:
            feats = ee.FeatureCollection(years.map(per_year)).getInfo()["features"]
            rows = []
            for f in feats:
                p = f["properties"]
                rows.append({
                    "region": region_key,
                    "model": model,
                    "scenario": scenario,
                    "year": int(p["year"]),
                    "tas_c": float(p["tas_c"]) if p.get("tas_c") is not None else np.nan,
                    "pr_mm_day": float(p["pr_mm_day"]) if p.get("pr_mm_day") is not None else np.nan,
                })
            return rows
        except ee.EEException as exc:
            msg = str(exc).lower()
            span = y_end - y_start + 1
            if span > 3 and ("memory" in msg or "timed out" in msg):
                mid = (y_start + y_end) // 2
                print(
                    f"    -> Splitting {model} {scenario} {y_start}-{y_end} into [{y_start}-{mid}] & [{mid+1}-{y_end}] due to EE memory limit...",
                    flush=True,
                )
                return (
                    _query_years_with_backoff(region_key, geom, col, model, scenario, y_start, mid, scale_m, min(tile_scale * 2, 16))
                    + _query_years_with_backoff(region_key, geom, col, model, scenario, mid + 1, y_end, scale_m, min(tile_scale * 2, 16))
                )
            if attempt < 3 and any(k in msg for k in ("too many", "rate", "quota", "429", "503", "500", "internal", "connection")):
                wait_s = 3 * attempt
                print(f"    -> Transient EE error for {model} {scenario} {y_start}-{y_end}; retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise


def _fetch_model_scenario_chunk(
    region_key: str,
    geom: ee.Geometry,
    model: str,
    scenario: str,
    y_start: int,
    y_end: int,
    scale_m: int,
) -> list:
    """Fetch annual mean tas (°C) and pr (mm/day) for one (region, model, scenario, year-chunk)."""
    cache_file = CACHE_DIR / f"ts_{region_key}_{model}_{scenario}_{y_start}_{y_end}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    col = (
        ee.ImageCollection("NASA/GDDP-CMIP6")
        .filter(ee.Filter.eq("model", model))
        .filter(ee.Filter.eq("scenario", scenario))
        .select(["tas", "pr"])
    )

    # Query in <=10-year blocks so large continents (North America, Asia) stay well under EE memory caps
    rows = []
    block = 10
    for b0 in range(y_start, y_end + 1, block):
        b1 = min(b0 + block - 1, y_end)
        rows.extend(_query_years_with_backoff(region_key, geom, col, model, scenario, b0, b1, scale_m))

    tmp_file = cache_file.with_suffix(".json.tmp")
    tmp_file.write_text(json.dumps(rows))
    tmp_file.replace(cache_file)
    return rows


def fetch_regional_timeseries(region_key: str, geom: ee.Geometry, models: list, workers: int = 5) -> pd.DataFrame:
    """Fetch 1985-2100 annual tas and pr across models & scenarios for one region in parallel."""
    scale_m = REGIONS[region_key]["reduce_scale_m"]
    chunks = [
        ("historical", BASE_START, BASE_END),
        ("ssp245", PROJ_START, 2057),
        ("ssp245", 2058, PROJ_END),
        ("ssp585", PROJ_START, 2057),
        ("ssp585", 2058, PROJ_END),
    ]
    tasks = [(model, scen, y0, y1) for model in models for (scen, y0, y1) in chunks]
    cached_n = sum(
        1 for (m, sc, y0, y1) in tasks
        if (CACHE_DIR / f"ts_{region_key}_{m}_{sc}_{y0}_{y1}.json").exists()
    )
    print(f"  -> Fetching {len(tasks)} timeseries chunks ({cached_n} cached, {len(tasks) - cached_n} remaining) with {workers} workers...", flush=True)

    all_rows = []
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(_fetch_model_scenario_chunk, region_key, geom, m, sc, y0, y1, scale_m): (m, sc, y0, y1)
            for (m, sc, y0, y1) in tasks
        }
        for fut in as_completed(future_map):
            m, sc, y0, y1 = future_map[fut]
            rows = fut.result()
            all_rows.extend(rows)
            completed += 1
            print(f"     [{completed:02d}/{len(tasks)}] {m} {sc} {y0}-{y1} done", flush=True)

    df = pd.DataFrame(all_rows).sort_values(["region", "model", "scenario", "year"]).reset_index(drop=True)
    # Compute anomalies relative to each model's own 1985-2014 baseline
    base = (
        df[df["scenario"] == "historical"]
        .groupby(["region", "model"], as_index=False)[["tas_c", "pr_mm_day"]]
        .mean()
        .rename(columns={"tas_c": "base_tas_c", "pr_mm_day": "base_pr_mm_day"})
    )
    df = df.merge(base, on=["region", "model"], how="left")
    df["tas_anom_c"] = df["tas_c"] - df["base_tas_c"]
    df["pr_pct_chg"] = (df["pr_mm_day"] - df["base_pr_mm_day"]) / df["base_pr_mm_day"] * 100.0
    return df


def _download_single_period_grid(
    region_key: str,
    geom: ee.Geometry,
    model: str,
    scenario: str,
    y_start: int,
    y_end: int,
) -> dict:
    """Download and cache one (model, scenario, period) 2-band tas/pr spatial grid."""
    cache_part = CACHE_DIR / f"spatial_part_{region_key}_{model}_{scenario}_{y_start}_{y_end}.npz"
    if cache_part.exists():
        return dict(np.load(cache_part))

    cfg = REGIONS[region_key]
    west, south, east, north = cfg["bbox"]
    ddeg = cfg["map_ddeg"]
    nx = int(round((east - west) / ddeg))
    ny = int(round((north - south) / ddeg))
    crs_transform = [ddeg, 0.0, west, 0.0, -ddeg, north]

    period_mean = (
        ee.ImageCollection("NASA/GDDP-CMIP6")
        .select(["tas", "pr"])
        .filter(ee.Filter.eq("model", model))
        .filter(ee.Filter.eq("scenario", scenario))
        .filterDate(f"{y_start}-01-01", f"{y_end}-12-31")
        .mean()
    )
    valid = ee.Image(1.0).clip(geom).unmask(0.0).rename("valid")
    stacked = period_mean.select(["tas", "pr"]).unmask(-9999.0).addBands(valid)
    bands = ["tas", "pr", "valid"]

    last_err = None
    for attempt in range(1, 3):
        try:
            url = stacked.select(bands).toFloat().getDownloadURL({
                "format": "NPY",
                "bands": bands,
                "crs": "EPSG:4326",
                "crs_transform": crs_transform,
                "dimensions": [nx, ny],
            })
            resp = requests.get(url, timeout=360)
            resp.raise_for_status()
            arr = np.load(io.BytesIO(resp.content))
            out = {
                "tas": arr["tas"].astype(np.float64),
                "pr": arr["pr"].astype(np.float64),
                "valid": arr["valid"].astype(np.float64),
            }
            tmp_part = cache_part.with_name(cache_part.stem + ".tmp.npz")
            np.savez_compressed(tmp_part, **out)
            tmp_part.replace(cache_part)
            return out
        except Exception as exc:
            last_err = exc
            print(f"    Retry {attempt}/2 for {model} {scenario} ({exc})...", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading spatial grid for {region_key} {model} {scenario}") from last_err


def fetch_spatial_projection_maps(region_key: str, geom: ee.Geometry, models: list, workers: int = 5) -> dict:
    """Download 0.25°/0.5° ensemble spatial maps of 2071-2100 minus 1985-2014 deltas in parallel."""
    cache_npz = CACHE_DIR / f"spatial_{region_key}_{len(models)}m.npz"
    if cache_npz.exists():
        return dict(np.load(cache_npz))

    cfg = REGIONS[region_key]
    west, south, east, north = cfg["bbox"]
    ddeg = cfg["map_ddeg"]
    nx = int(round((east - west) / ddeg))
    ny = int(round((north - south) / ddeg))

    grid_tasks = []
    for m in models:
        grid_tasks.append((m, "historical", BASE_START, BASE_END))
        grid_tasks.append((m, "ssp245", 2071, 2100))
        grid_tasks.append((m, "ssp585", 2071, 2100))

    print(f"  -> Downloading {len(grid_tasks)} spatial grids with {workers} workers...", flush=True)
    results = {}
    done_n = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(_download_single_period_grid, region_key, geom, m, sc, y0, y1): (m, sc)
            for (m, sc, y0, y1) in grid_tasks
        }
        for fut in as_completed(future_map):
            key = future_map[fut]
            results[key] = fut.result()
            done_n += 1
            print(f"     [{done_n:02d}/{len(grid_tasks)}] spatial {key[0]} {key[1]} done", flush=True)

    hist_tas = [results[(m, "historical")]["tas"] for m in models]
    hist_pr = [results[(m, "historical")]["pr"] for m in models]
    s245_tas = [results[(m, "ssp245")]["tas"] for m in models]
    s245_pr = [results[(m, "ssp245")]["pr"] for m in models]
    s585_tas = [results[(m, "ssp585")]["tas"] for m in models]
    s585_pr = [results[(m, "ssp585")]["pr"] for m in models]
    valid = results[(models[0], "historical")]["valid"]

    h_t = np.mean(hist_tas, axis=0)
    h_p = np.mean(hist_pr, axis=0)
    t2 = np.mean(s245_tas, axis=0)
    p2 = np.mean(s245_pr, axis=0)
    t5 = np.mean(s585_tas, axis=0)
    p5 = np.mean(s585_pr, axis=0)

    mask = valid > 0.5
    safe_hp = np.where(mask & (h_p > 1e-9), h_p, np.nan)
    out = {
        "lons": west + (np.arange(nx) + 0.5) * ddeg,
        "lats": north - (np.arange(ny) + 0.5) * ddeg,
        "valid": valid,
        "dt_245": np.where(mask & (h_t > -900) & (t2 > -900), t2 - h_t, np.nan),
        "dt_585": np.where(mask & (h_t > -900) & (t5 > -900), t5 - h_t, np.nan),
        "dp_245": np.where(mask & np.isfinite(safe_hp) & (p2 > -900), (p2 - safe_hp) / safe_hp * 100.0, np.nan),
        "dp_585": np.where(mask & np.isfinite(safe_hp) & (p5 > -900), (p5 - safe_hp) / safe_hp * 100.0, np.nan),
    }

    np.savez_compressed(cache_npz, **out)
    return out


def plot_trajectories(df: pd.DataFrame, region_keys: list, models: list) -> Path:
    """Figure 1: Multi-region 1985-2100 temperature & precipitation projection trajectories."""
    n_reg = len(region_keys)
    fig, axes = plt.subplots(n_reg, 2, figsize=(15.5, 3.1 * n_reg + 1.2), sharex=True)
    if n_reg == 1:
        axes = axes[None, :]

    for r_idx, rk in enumerate(region_keys):
        sub_r = df[df["region"] == rk]
        title = REGIONS[rk]["title"]

        for c_idx, (col_name, ylabel, col_title) in enumerate([
            ("tas_anom_c", "ΔTemp (°C)", "Temperature Projection (°C vs. 1985–2014)"),
            ("pr_pct_chg", "ΔPrecip (%)", "Precipitation Projection (% vs. 1985–2014)"),
        ]):
            ax = axes[r_idx, c_idx]
            ax.axhline(0.0, color="#666666", lw=0.8)
            ax.axvline(2014.5, color="#888888", ls=":", lw=1.0)

            for scen in ["historical", "ssp245", "ssp585"]:
                s_df = sub_r[sub_r["scenario"] == scen]
                grp = s_df.groupby("year")[col_name]
                yrs = grp.mean().index.to_numpy()
                mean_v = grp.mean().to_numpy()
                lo_v = grp.min().to_numpy()
                hi_v = grp.max().to_numpy()

                col = SCENARIO_COLORS[scen]
                ax.fill_between(yrs, lo_v, hi_v, color=col, alpha=0.16)
                ax.plot(yrs, mean_v, color=col, lw=2.1, label=SCENARIO_LABELS[scen] if (r_idx == 0 and c_idx == 0) else None)

            # Annotate end-of-century (2071-2100) ensemble mean
            eoc_245 = sub_r[(sub_r["scenario"] == "ssp245") & (sub_r["year"] >= 2071)][col_name].mean()
            eoc_585 = sub_r[(sub_r["scenario"] == "ssp585") & (sub_r["year"] >= 2071)][col_name].mean()
            unit = "°C" if col_name == "tas_anom_c" else "%"
            ax.text(
                0.02, 0.92,
                f"{title} — 2071–2100 mean:\nSSP2-4.5: {eoc_245:+.2f}{unit} | SSP5-8.5: {eoc_585:+.2f}{unit}",
                transform=ax.transAxes, va="top", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD", alpha=0.92),
            )
            ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
            ax.set_xlim(1985, 2100)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=11.5, fontweight="bold", pad=8)
            if r_idx == n_reg - 1:
                ax.set_xlabel("Year", fontsize=9.5, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    top_margin = 0.82 if n_reg <= 2 else 0.89
    bot_margin = 0.11 if n_reg <= 2 else 0.055
    legend_y = 0.915 if n_reg <= 2 else 0.952
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, legend_y),
               frameon=True, facecolor="white", fontsize=9.5)
    fig.suptitle(
        f"CMIP6 Future Temperature & Precipitation Projections ({len(models)}-Model Ensemble, 1985–2100)",
        fontsize=14, fontweight="bold", y=0.982,
    )
    fig.text(
        0.5, 0.012,
        f"Source: NASA/GDDP-CMIP6 via Google Earth Engine. Models: {', '.join(models)}. Shading = min–max inter-model spread.",
        ha="center", fontsize=8.3, color="#555555",
    )
    plt.subplots_adjust(hspace=0.22, wspace=0.18, top=top_margin, bottom=bot_margin)
    out_path = OUT_DIR / "01_regional_temp_and_precip_trajectories.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def summarize_periods(df: pd.DataFrame, region_keys: list) -> pd.DataFrame:
    """Build mid-century (2041-2070) and end-of-century (2071-2100) summary table."""
    periods = [("Mid-Century (2041–2070)", 2041, 2070), ("End-of-Century (2071–2100)", 2071, 2100)]
    rows = []
    for rk in region_keys:
        for scen in ["ssp245", "ssp585"]:
            for p_lbl, y0, y1 in periods:
                sub = df[(df["region"] == rk) & (df["scenario"] == scen) & (df["year"] >= y0) & (df["year"] <= y1)]
                per_model = sub.groupby("model")[["tas_anom_c", "pr_pct_chg", "tas_c", "pr_mm_day"]].mean()
                rows.append({
                    "region_id": rk,
                    "region_name": REGIONS[rk]["title"],
                    "scenario": scen,
                    "period": p_lbl,
                    "tas_anom_mean_C": round(float(per_model["tas_anom_c"].mean()), 3),
                    "tas_anom_min_C": round(float(per_model["tas_anom_c"].min()), 3),
                    "tas_anom_max_C": round(float(per_model["tas_anom_c"].max()), 3),
                    "pr_pct_mean": round(float(per_model["pr_pct_chg"].mean()), 3),
                    "pr_pct_min": round(float(per_model["pr_pct_chg"].min()), 3),
                    "pr_pct_max": round(float(per_model["pr_pct_chg"].max()), 3),
                    "abs_tas_mean_C": round(float(per_model["tas_c"].mean()), 3),
                    "abs_pr_mm_day": round(float(per_model["pr_mm_day"].mean()), 3),
                })
    return pd.DataFrame(rows)


def plot_period_comparison(summary_df: pd.DataFrame, region_keys: list) -> Path:
    """Figure 2: Side-by-side comparison across regions for mid- and end-of-century."""
    fig = plt.figure(figsize=(16.0, 9.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.35, wspace=0.22)

    names = [REGIONS[rk]["title"] for rk in region_keys]
    x = np.arange(len(region_keys))
    w = 0.20

    # Panel A: Temperature change
    ax1 = fig.add_subplot(gs[0, 0])
    combos = [
        ("ssp245", "Mid-Century (2041–2070)", "#F3C677", "SSP2-4.5 Mid (2041–70)"),
        ("ssp245", "End-of-Century (2071–2100)", "#E09F3E", "SSP2-4.5 End (2071–2100)"),
        ("ssp585", "Mid-Century (2041–2070)", "#E57A61", "SSP5-8.5 Mid (2041–70)"),
        ("ssp585", "End-of-Century (2071–2100)", "#C84B31", "SSP5-8.5 End (2071–2100)"),
    ]
    for i, (scen, per, col, lbl) in enumerate(combos):
        sub = summary_df[(summary_df["scenario"] == scen) & (summary_df["period"] == per)].set_index("region_id").loc[region_keys]
        vals = sub["tas_anom_mean_C"].to_numpy()
        yerr = np.vstack([vals - sub["tas_anom_min_C"].to_numpy(), sub["tas_anom_max_C"].to_numpy() - vals])
        ax1.bar(x + (i - 1.5) * w, vals, w, yerr=yerr, capsize=2.5, color=col, label=lbl,
                error_kw=dict(ecolor="#333333", lw=0.8))
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Projected Warming (°C vs. 1985–2014)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Projected Warming by Region & Scenario", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    # Panel B: Precipitation change
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(0, color="#666666", lw=0.9)
    p_cols = ["#9CC6D9", "#1F6E8C", "#A084CA", "#5B3E96"]
    for i, ((scen, per, _, lbl), col) in enumerate(zip(combos, p_cols)):
        sub = summary_df[(summary_df["scenario"] == scen) & (summary_df["period"] == per)].set_index("region_id").loc[region_keys]
        vals = sub["pr_pct_mean"].to_numpy()
        yerr = np.vstack([vals - sub["pr_pct_min"].to_numpy(), sub["pr_pct_max"].to_numpy() - vals])
        ax2.bar(x + (i - 1.5) * w, vals, w, yerr=yerr, capsize=2.5, color=col, label=lbl,
                error_kw=dict(ecolor="#333333", lw=0.8))
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Projected Precip Change (% vs. 1985–2014)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Projected Precipitation Change by Region & Scenario", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    # Panel C: End-of-Century Temperature vs Precipitation Scatter
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axhline(0, color="#777777", lw=0.9, ls="--")
    reg_markers = ["o", "s", "^", "D", "P", "X", "v", "*"]
    eoc = summary_df[summary_df["period"] == "End-of-Century (2071–2100)"]
    for idx, rk in enumerate(region_keys):
        r_eoc = eoc[eoc["region_id"] == rk]
        r245 = r_eoc[r_eoc["scenario"] == "ssp245"].iloc[0]
        r585 = r_eoc[r_eoc["scenario"] == "ssp585"].iloc[0]
        mk = reg_markers[idx % len(reg_markers)]
        ax3.plot([r245["tas_anom_mean_C"], r585["tas_anom_mean_C"]],
                 [r245["pr_pct_mean"], r585["pr_pct_mean"]], color="#999999", lw=1.6, zorder=2)
        ax3.scatter([r245["tas_anom_mean_C"]], [r245["pr_pct_mean"]], s=120, marker=mk,
                    color=SCENARIO_COLORS["ssp245"], edgecolors="#111111", linewidths=1.0, zorder=4,
                    label="SSP2-4.5 (2071–2100)" if idx == 0 else "")
        ax3.scatter([r585["tas_anom_mean_C"]], [r585["pr_pct_mean"]], s=130, marker=mk,
                    color=SCENARIO_COLORS["ssp585"], edgecolors="#111111", linewidths=1.0, zorder=5,
                    label="SSP5-8.5 (2071–2100)" if idx == 0 else "")
        ax3.text(r585["tas_anom_mean_C"] + 0.06, r585["pr_pct_mean"] + 0.3, REGIONS[rk]["title"],
                 fontsize=9.2, fontweight="bold", color="#222222")

    ax3.set_xlabel("End-of-Century Warming (2071–2100 ΔT °C vs. 1985–2014)", fontsize=10, fontweight="bold")
    ax3.set_ylabel("End-of-Century Precipitation Change (ΔP %)", fontsize=10, fontweight="bold")
    ax3.set_title("C. End-of-Century Regional Climate Trajectory: SSP2-4.5 → SSP5-8.5", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)

    fig.suptitle(
        f"CMIP6 Regional Projections Summary: {', '.join(names)}",
        fontsize=14, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.005,
        "Error bars in Panels A–B show min–max across the 5-model CMIP6 ensemble. Arrows in Panel C connect SSP2-4.5 to SSP5-8.5.",
        ha="center", fontsize=8.5, color="#555555",
    )
    out_path = OUT_DIR / "02_mid_and_end_century_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_spatial_region(region_key: str, grid: dict) -> Path:
    """Figure 3+: 2x2 spatial projections (Delta T & Delta P% for SSP2-4.5 & SSP5-8.5)."""
    cfg = REGIONS[region_key]
    lons, lats, valid = grid["lons"], grid["lats"], grid["valid"]
    west, south, east, north = cfg["bbox"]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2))
    tmax = max(2.5, float(np.nanpercentile(np.abs(grid["dt_585"]), 98)) if np.isfinite(grid["dt_585"]).any() else 5.0)
    pmax = max(10.0, float(np.nanpercentile(np.abs(grid["dp_585"]), 97)) if np.isfinite(grid["dp_585"]).any() else 25.0)

    panels = [
        (axes[0, 0], grid["dt_245"], "YlOrRd", 0.0, tmax, "ΔT (°C)", "A. Warming (2071–2100) — SSP2-4.5"),
        (axes[0, 1], grid["dt_585"], "YlOrRd", 0.0, tmax, "ΔT (°C)", "B. Warming (2071–2100) — SSP5-8.5"),
        (axes[1, 0], grid["dp_245"], "BrBG", -pmax, pmax, "ΔPrecip (%)", "C. Precip Change (2071–2100) — SSP2-4.5"),
        (axes[1, 1], grid["dp_585"], "BrBG", -pmax, pmax, "ΔPrecip (%)", "D. Precip Change (2071–2100) — SSP5-8.5"),
    ]

    for idx, (ax, field, cmap, vmin, vmax, cblabel, title) in enumerate(panels):
        if idx >= 2:
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
            im = ax.pcolormesh(lons, lats, field, cmap=cmap, norm=norm, shading="nearest")
        else:
            im = ax.pcolormesh(lons, lats, field, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
        ax.contour(lons, lats, valid, levels=[0.5], colors="#222222", linewidths=0.85, zorder=4)
        ax.set_aspect(1.0 / np.cos(np.deg2rad(cfg["center_lat"])))
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_xlabel("Longitude (°E)", fontsize=9)
        if idx in (0, 2):
            ax.set_ylabel("Latitude (°)" if south < 0 else "Latitude (°N)", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, extend="both")
        cb.set_label(cblabel, fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=8)

    fig.suptitle(
        f"{cfg['title']}: End-of-Century (2071–2100 vs. 1985–2014) CMIP6 Temperature & Precipitation Maps",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.008,
        "Source: NASA/GDDP-CMIP6 5-model ensemble mean via Google Earth Engine.",
        ha="center", fontsize=8.5, color="#555555",
    )
    plt.subplots_adjust(hspace=0.25, wspace=0.24, top=0.91, bottom=0.06)
    out_path = OUT_DIR / f"03_spatial_projections_{region_key}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build CMIP6 temperature & precipitation projections for US, North America, Europe, Asia, and India."
    )
    parser.add_argument("--project", type=str, default="earthengineexpt96826",
                        help="Lowercase Google Cloud Project ID for Earth Engine.")
    parser.add_argument(
        "--region", nargs="+", choices=list(REGIONS.keys()) + ["all"], default=["all"],
        help="Regions to analyze. Default: all (united_states, north_america, europe, asia, india).",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="CMIP6 GCM models in NASA/GDDP-CMIP6 to ensemble.")
    parser.add_argument("--workers", type=int, default=5,
                        help="Parallel worker threads for Earth Engine queries (default: 5).")
    parser.add_argument("--skip-maps", action="store_true",
                        help="Skip spatial maps and only compute/plot regional timeseries.")
    parser.add_argument("--plot-cached-only", action="store_true",
                        help="Plot trajectories, summary, and any cached spatial maps directly from cache/ without calling Earth Engine.")
    return parser.parse_args()


def _load_cached_timeseries(region_key: str, models: list) -> pd.DataFrame:
    """Load all cached timeseries chunks for a region without touching Earth Engine."""
    chunks = [
        ("historical", BASE_START, BASE_END),
        ("ssp245", PROJ_START, 2057),
        ("ssp245", 2058, PROJ_END),
        ("ssp585", PROJ_START, 2057),
        ("ssp585", 2058, PROJ_END),
    ]
    rows = []
    for m in models:
        for scen, y0, y1 in chunks:
            cf = CACHE_DIR / f"ts_{region_key}_{m}_{scen}_{y0}_{y1}.json"
            if not cf.exists():
                raise FileNotFoundError(f"Missing cache file: {cf}")
            rows.extend(json.loads(cf.read_text()))
    df = pd.DataFrame(rows)
    base = (
        df[df["scenario"] == "historical"]
        .groupby(["region", "model"], as_index=False)[["tas_c", "pr_mm_day"]]
        .mean()
        .rename(columns={"tas_c": "base_tas_c", "pr_mm_day": "base_pr_mm_day"})
    )
    df = df.merge(base, on=["region", "model"], how="left")
    df["tas_anom_c"] = df["tas_c"] - df["base_tas_c"]
    df["pr_pct_chg"] = (df["pr_mm_day"] - df["base_pr_mm_day"]) / df["base_pr_mm_day"] * 100.0
    return df


def main() -> None:
    args = parse_args()
    target_regions = list(REGIONS.keys()) if "all" in args.region else list(dict.fromkeys(args.region))

    if args.plot_cached_only:
        ts_frames = []
        loaded_regions = []
        all_requested = "all" in args.region
        for rk in target_regions:
            try:
                ts_frames.append(_load_cached_timeseries(rk, args.models))
            except FileNotFoundError:
                if all_requested:
                    print(f"Skipping uncached region: {REGIONS[rk]['title']} (not downloaded yet)")
                    continue
                raise
            loaded_regions.append(rk)
            cache_npz = CACHE_DIR / f"spatial_{rk}_{len(args.models)}m.npz"
            if cache_npz.exists() and not args.skip_maps:
                p_map = plot_spatial_region(rk, dict(np.load(cache_npz)))
                print(f"Replotted cached spatial map: {p_map}")
        target_regions = loaded_regions
    else:
        init_ee(args.project)
        all_wld_rgns = list(
            ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").aggregate_histogram("wld_rgn").keys().getInfo()
        )
        ts_frames = []
        for rk in target_regions:
            print(f"\n=== Processing {REGIONS[rk]['title']} ===", flush=True)
            geom = get_region_geometry(rk, all_wld_rgns)
            df_r = fetch_regional_timeseries(rk, geom, args.models, workers=args.workers)
            ts_frames.append(df_r)

            if not args.skip_maps:
                print(f"  -> Downloading spatial projection maps ({REGIONS[rk]['map_ddeg']}°)...", flush=True)
                grid = fetch_spatial_projection_maps(rk, geom, args.models, workers=args.workers)
                p_map = plot_spatial_region(rk, grid)
                print(f"  -> Saved spatial map: {p_map}", flush=True)

    ts_all = pd.concat(ts_frames, ignore_index=True)
    ts_csv = OUT_DIR / "cmip6_regional_projections_timeseries.csv"
    ts_all.to_csv(ts_csv, index=False)

    summary_df = summarize_periods(ts_all, target_regions)
    sum_csv = OUT_DIR / "cmip6_regional_summary_2041_2100.csv"
    summary_df.to_csv(sum_csv, index=False)

    p_traj = plot_trajectories(ts_all, target_regions, args.models)
    p_comp = plot_period_comparison(summary_df, target_regions)

    print("\nGenerated projection outputs:")
    print(f"  - {ts_csv}")
    print(f"  - {sum_csv}")
    print(f"  - {p_traj}")
    print(f"  - {p_comp}")


if __name__ == "__main__":
    main()
