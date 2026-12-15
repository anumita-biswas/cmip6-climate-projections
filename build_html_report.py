"""Build dryness/latitude stats CSV and an interactive HTML report for CMIP6 climate projections.

Reads the 8-region outputs under future_climate_projections/outputs/ and cached
spatial grids under future_climate_projections/outputs/cache/ to produce:
  - future_climate_projections/outputs/cmip6_regional_dryness_and_latitude_stats.csv
  - future_climate_projections/outputs/climate_projections_report.html

Usage:
    python3 future_climate_projections/build_html_report.py
"""

import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
CACHE_DIR = OUT_DIR / "cache"
DOCS_DIR = HERE / "docs"

REGION_ORDER = [
    "united_states",
    "north_america",
    "europe",
    "asia",
    "india",
    "australia",
    "south_america",
    "africa",
]
REGION_META = {
    "united_states": {
        "name": "United States (CONUS)",
        "short": "United States",
        "hemisphere": "N",
        "color": "#2563EB",
        "map_file": "03_spatial_projections_united_states.png",
        "regime": "Broad warming; drying Plains vs. wetter North & East",
        "takeaways": [
            "Warming reaches +3.2°C (SSP2-4.5) to +5.5°C (SSP5-8.5) by 2071–2100, with the northern interior warming fastest (+6.0°C in Midwest/Northeast under SSP5-8.5).",
            "Despite a modest +6.7% national rainfall average under SSP5-8.5, 23.3% of CONUS land dries—concentrated in the Central & Southern Plains (78.8% of cells drying).",
            "The Pacific Northwest (+13.4%) and Midwest/Northeast (+7.9%) get noticeably wetter, sharpening the East–West and North–South hydrological contrast.",
        ],
    },
    "north_america": {
        "name": "North America",
        "short": "North America",
        "hemisphere": "N",
        "color": "#7C3AED",
        "map_file": "03_spatial_projections_north_america.png",
        "regime": "Extreme Arctic warming & wetting; southern drying",
        "takeaways": [
            "Shows the strongest continental warming of all 8 regions: +3.9°C (SSP2-4.5) to +6.9°C (SSP5-8.5) overall, surging to +8.0°C across Arctic North America (≥60°N).",
            "Precipitation increases across 88% of land under SSP5-8.5 (+16.4% regional mean), driven by a massive +39.4% surge in the Arctic (100% of grid cells wetting).",
            "At the southern end, Mexico & Central America (<30°N) experience drying across 64% of land alongside +4.4°C of warming—heightening drought stress.",
        ],
    },
    "europe": {
        "name": "Europe",
        "short": "Europe",
        "hemisphere": "N",
        "color": "#059669",
        "map_file": "03_spatial_projections_europe.png",
        "regime": "Sharpest north–south split: Mediterranean drought vs. wet North",
        "takeaways": [
            "Europe's modest +3.7% average precipitation change under SSP5-8.5 masks one of the starkest north–south drying splits in the dataset: 47.4% of European land gets drier.",
            "100% of Mediterranean/Southern Europe (<45°N) dries—averaging -9.5% under SSP2-4.5 and -18.9% under SSP5-8.5—while warming +5.1°C.",
            "In sharp contrast, 100% of Northern Europe (≥58°N) gets wetter (+19.0% under SSP5-8.5) alongside +5.9°C of warming.",
        ],
    },
    "asia": {
        "name": "Asia",
        "short": "Asia",
        "hemisphere": "N",
        "color": "#D97706",
        "map_file": "03_spatial_projections_asia.png",
        "regime": "Dual surge: Siberian Arctic amplification & monsoon intensification",
        "takeaways": [
            "Second-fastest warming continent (+3.5°C SSP2-4.5 to +6.3°C SSP5-8.5), with Siberia (≥60°N) warming +7.9°C and wetting +35.9% under SSP5-8.5.",
            "Precipitation rises strongly across 93.5% of Asian land (+17.8% regional mean under SSP5-8.5), propelled by both Arctic moisture transport and intensified Asian monsoons.",
            "The primary drying belt lies in the far west: Turkey, the Levant, and adjacent West Asia (25–46°E, 30–43°N) dry across 93.6% of land (-11.8% under SSP5-8.5), continuing the Mediterranean drought zone.",
        ],
    },
    "india": {
        "name": "India",
        "short": "India",
        "hemisphere": "N",
        "color": "#DC2626",
        "map_file": "03_spatial_projections_india.png",
        "regime": "Hotter baseline + intense monsoon rainfall surge",
        "takeaways": [
            "Warming in absolute °C is smaller than high-latitude continents (+2.4°C SSP2-4.5 to +4.2°C SSP5-8.5), but starts from an already-hot 24.2°C baseline—pushing annual mean temperatures to 28.5°C under SSP5-8.5.",
            "Records the largest regional precipitation jump of all 8 regions: +12.2% (SSP2-4.5) to +28.1% (SSP5-8.5), with 99.7% of land wetting and 90.2% increasing by more than +15%.",
            "Inter-model rainfall spread is wide (-14.6% to +24.6% under SSP2-4.5; +1.3% to +47.0% under SSP5-8.5), underscoring high flood and monsoon-variability risk.",
        ],
    },
    "australia": {
        "name": "Australia",
        "short": "Australia",
        "hemisphere": "S",
        "color": "#0D9488",
        "map_file": "03_spatial_projections_australia.png",
        "regime": "Southern Hemisphere mirror: SW/Southern drying + high model rainfall split",
        "takeaways": [
            "Warming reaches +2.4°C (SSP2-4.5) to +4.3°C (SSP5-8.5) on top of a hot 22.4°C baseline—pushing continental averages to 26.7°C (and 28.0°C in Australia's own ACCESS-CM2 model).",
            "Southwest Australia (<123°E, <−24°S) mirrors Mediterranean Europe's drying: 60.6% of land dries under SSP5-8.5 (5th percentile −29.2%), alongside drying across Victoria, South Australia, and Tasmania.",
            "Click Australia ↗ for a striking model contrast: both ACCESS-CM2 (+5.49°C, −11.3%) and CESM2 (+5.46°C, −14.6%) project severe continental drying, while EC-Earth3 (+67.9%) pulls the ensemble rainfall mean positive (+9.7%).",
        ],
    },
    "south_america": {
        "name": "South America",
        "short": "South America",
        "hemisphere": "S",
        "color": "#DB2777",
        "map_file": "03_spatial_projections_south_america.png",
        "regime": "Only continent drying overall: Amazon & Chile drought vs. wet Pampas",
        "takeaways": [
            "Warming reaches +2.3°C (SSP2-4.5) to +4.3°C (SSP5-8.5) on a warm 22.2°C baseline—peaking inside the Amazon Basin (+4.8°C under SSP5-8.5) while ocean-buffered southern latitudes warm less (+2.8°C at 45–60°S).",
            "Unique among all 8 regions, continental average rainfall declines (−0.2% under SSP2-4.5; −5.5% under SSP5-8.5), with all 5 CMIP6 models agreeing on drying (−7.4% to −2.6%) and 66.9% of land getting drier.",
            "Strong internal contrast: 94.9% of the Amazon Basin (−9.6%) and 85.6% of Central & Southern Chile (−17.0%) dry under SSP5-8.5, whereas 100% of Southeastern South America / Pampas gets wetter (+14.6%).",
        ],
    },
    "africa": {
        "name": "Africa",
        "short": "Africa",
        "hemisphere": "N/S",
        "color": "#65A30D",
        "map_file": "03_spatial_projections_africa.png",
        "regime": "Hottest baseline; Maghreb & Southern drying vs. wetter Sahel & East",
        "takeaways": [
            "Starts from the hottest baseline of all 8 regions (24.7°C) and warms +2.7°C (SSP2-4.5) to +4.7°C (SSP5-8.5)—pushing continental annual averages to 29.4°C (and 30.7°C in ACCESS-CM2), with the Sahara and Southern Africa exceeding +5°C.",
            "Continental rainfall rises +5.7% (SSP2-4.5) to +15.0% (SSP5-8.5), propelled by wetting across East Africa & the Horn (+47.7%) and large relative gains over arid Sahara/Sahel cells—yet 35.7% of African land still dries.",
            "Sharp poleward drying belts at both ends of the continent: 97.5% of Mediterranean North Africa / Maghreb (−28.3% under SSP5-8.5) and 90.3% of Southern Africa (−9.2%) dry alongside ~5°C of warming.",
        ],
    },
}

LAT_BANDS = [
    ("0–25°", 0, 25),
    ("25–45°", 25, 45),
    ("45–60°", 45, 60),
    ("60–80°", 60, 80),
]


def wavg(vals: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(vals * weights) / np.sum(weights))


def wshare(cond: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights[cond]) / np.sum(weights) * 100.0)


def compute_spatial_metrics() -> tuple[dict, pd.DataFrame]:
    """Compute area-weighted dryness shares, percentiles, latitude bands, and hotspots."""
    spatial_summary = {}
    csv_rows = []

    for rk in REGION_ORDER:
        npz_path = CACHE_DIR / f"spatial_{rk}_5m.npz"
        g = np.load(npz_path)
        lats2d = np.broadcast_to(g["lats"][:, None], g["dt_585"].shape)
        lons2d = np.broadcast_to(g["lons"][None, :], g["dt_585"].shape)
        w_all = np.cos(np.deg2rad(lats2d))
        valid = (
            np.isfinite(g["dt_245"])
            & np.isfinite(g["dt_585"])
            & np.isfinite(g["dp_245"])
            & np.isfinite(g["dp_585"])
        )
        w_v = w_all[valid]

        reg_obj = {"scenarios": {}, "lat_bands": {}}
        for sc, dt_k, dp_k in [("ssp245", "dt_245", "dp_245"), ("ssp585", "dt_585", "dp_585")]:
            dt = g[dt_k][valid]
            dp = g[dp_k][valid]
            entry = {
                "area_dt_mean": round(wavg(dt, w_v), 2),
                "area_dp_mean": round(wavg(dp, w_v), 1),
                "dt_p05": round(float(np.percentile(dt, 5)), 2),
                "dt_p50": round(float(np.percentile(dt, 50)), 2),
                "dt_p95": round(float(np.percentile(dt, 95)), 2),
                "dp_p05": round(float(np.percentile(dp, 5)), 1),
                "dp_p50": round(float(np.percentile(dp, 50)), 1),
                "dp_p95": round(float(np.percentile(dp, 95)), 1),
                "pct_dry_strong": round(wshare(dp < -5.0, w_v), 1),
                "pct_dry_mild": round(wshare((dp >= -5.0) & (dp < 0.0), w_v), 1),
                "pct_dry_total": round(wshare(dp < 0.0, w_v), 1),
                "pct_wet_mod": round(wshare((dp >= 0.0) & (dp <= 15.0), w_v), 1),
                "pct_wet_strong": round(wshare(dp > 15.0, w_v), 1),
                "pct_wet_total": round(wshare(dp >= 0.0, w_v), 1),
            }
            reg_obj["scenarios"][sc] = entry
            csv_rows.append({
                "region_id": rk,
                "region_name": REGION_META[rk]["name"],
                "scope": "full_region",
                "band_or_zone": "All Land",
                "scenario": sc,
                "dt_mean_C": entry["area_dt_mean"],
                "dp_mean_pct": entry["area_dp_mean"],
                "pct_land_drying_lt0": entry["pct_dry_total"],
                "pct_land_drying_lt_neg5": entry["pct_dry_strong"],
                "pct_land_wetting_gt15": entry["pct_wet_strong"],
                "dp_p05_pct": entry["dp_p05"],
                "dp_p95_pct": entry["dp_p95"],
            })

            # Latitude bands (distance from equator so both N and S hemispheres compare cleanly)
            abs_lats = np.abs(lats2d)
            bands_list = []
            for label, lo, hi in LAT_BANDS:
                m = valid & (abs_lats >= lo) & (abs_lats < hi)
                if int(m.sum()) >= 25:
                    wm = w_all[m]
                    dtm = g[dt_k][m]
                    dpm = g[dp_k][m]
                    band_lats = lats2d[m]
                    n_share = float((band_lats >= 0).mean())
                    if n_share >= 0.95:
                        band_hemi = "N"
                    elif n_share <= 0.05:
                        band_hemi = "S"
                    else:
                        band_hemi = "N/S"
                    b_obj = {
                        "band": label,
                        "hemi_band": f"{label}{band_hemi}",
                        "dt_mean": round(wavg(dtm, wm), 2),
                        "dp_mean": round(wavg(dpm, wm), 1),
                        "pct_drying": round(wshare(dpm < 0.0, wm), 1),
                        "pct_wetting": round(wshare(dpm >= 0.0, wm), 1),
                    }
                    bands_list.append(b_obj)
                    csv_rows.append({
                        "region_id": rk,
                        "region_name": REGION_META[rk]["name"],
                        "scope": "latitude_band",
                        "band_or_zone": b_obj["hemi_band"],
                        "scenario": sc,
                        "dt_mean_C": b_obj["dt_mean"],
                        "dp_mean_pct": b_obj["dp_mean"],
                        "pct_land_drying_lt0": b_obj["pct_drying"],
                        "pct_land_drying_lt_neg5": round(wshare(dpm < -5.0, wm), 1),
                        "pct_land_wetting_gt15": round(wshare(dpm > 15.0, wm), 1),
                        "dp_p05_pct": round(float(np.percentile(dpm, 5)), 1),
                        "dp_p95_pct": round(float(np.percentile(dpm, 95)), 1),
                    })
            reg_obj["lat_bands"][sc] = bands_list

        # Region-specific contrasting hotspots (dry vs wet)
        hotspot_defs = {
            "europe": [
                ("Mediterranean / S. Europe (<45°N)", "dry", lambda lo, la: la < 45),
                ("Northern Europe (≥58°N)", "wet", lambda lo, la: la >= 58),
            ],
            "united_states": [
                ("Central & Southern Plains", "dry", lambda lo, la: (lo >= -105) & (lo <= -93) & (la >= 30) & (la <= 42)),
                ("Pacific Northwest", "wet", lambda lo, la: (lo < -115) & (la > 42)),
            ],
            "north_america": [
                ("Mexico & Central America (<30°N)", "dry", lambda lo, la: la < 30),
                ("Arctic North America (≥60°N)", "wet", lambda lo, la: la >= 60),
            ],
            "asia": [
                ("Turkey, Levant & W. Asia", "dry", lambda lo, la: (lo >= 25) & (lo <= 46) & (la >= 30) & (la <= 43)),
                ("Siberia & Arctic Asia (≥60°N)", "wet", lambda lo, la: la >= 60),
            ],
            "india": [
                ("Peninsular & Central India (<25°N)", "wet", lambda lo, la: la < 25),
                ("Northern India & Himalayan Belt (≥25°N)", "wet", lambda lo, la: la >= 25),
            ],
            "australia": [
                ("Southwest Australia (<123°E, <24°S)", "dry", lambda lo, la: (lo < 123) & (la < -24)),
                ("Central & Inland Outback", "wet", lambda lo, la: (lo >= 125) & (lo <= 147) & (la >= -31) & (la <= -18)),
            ],
            "south_america": [
                ("Amazon Basin (15°S–5°N)", "dry", lambda lo, la: (la >= -15) & (la <= 5) & (lo >= -75) & (lo <= -48)),
                ("SE South America & Pampas", "wet", lambda lo, la: (lo >= -66) & (lo <= -48) & (la >= -42) & (la <= -22)),
            ],
            "africa": [
                ("Mediterranean N. Africa / Maghreb (≥28°N)", "dry", lambda lo, la: la >= 28),
                ("East Africa & Horn (≥28°E, 12°S–15°N)", "wet", lambda lo, la: (lo >= 28) & (la >= -12) & (la <= 15)),
            ],
        }
        hotspots = {"ssp245": [], "ssp585": []}
        for zname, kind, fn in hotspot_defs[rk]:
            m = valid & fn(lons2d, lats2d)
            if int(m.sum()) > 10:
                wm = w_all[m]
                for sc, dt_k, dp_k in [("ssp245", "dt_245", "dp_245"), ("ssp585", "dt_585", "dp_585")]:
                    dtm, dpm = g[dt_k][m], g[dp_k][m]
                    h_obj = {
                        "zone": zname,
                        "kind": kind,
                        "dt_mean": round(wavg(dtm, wm), 2),
                        "dp_mean": round(wavg(dpm, wm), 1),
                        "pct_drying": round(wshare(dpm < 0.0, wm), 1),
                        "pct_wetting": round(wshare(dpm >= 0.0, wm), 1),
                    }
                    hotspots[sc].append(h_obj)
                    csv_rows.append({
                        "region_id": rk,
                        "region_name": REGION_META[rk]["name"],
                        "scope": "subregion_hotspot",
                        "band_or_zone": zname,
                        "scenario": sc,
                        "dt_mean_C": h_obj["dt_mean"],
                        "dp_mean_pct": h_obj["dp_mean"],
                        "pct_land_drying_lt0": h_obj["pct_drying"],
                        "pct_land_drying_lt_neg5": round(wshare(dpm < -5.0, wm), 1),
                        "pct_land_wetting_gt15": round(wshare(dpm > 15.0, wm), 1),
                        "dp_p05_pct": round(float(np.percentile(dpm, 5)), 1),
                        "dp_p95_pct": round(float(np.percentile(dpm, 95)), 1),
                    })
        reg_obj["hotspots"] = hotspots
        spatial_summary[rk] = reg_obj

    return spatial_summary, pd.DataFrame(csv_rows)


def build_payload(ts_df: pd.DataFrame, sum_df: pd.DataFrame, spatial_summary: dict) -> dict:
    """Assemble compact JSON payload for the interactive HTML report."""
    # Annual ensemble timeseries per region & scenario
    ts_data = {}
    baselines = {}
    for rk in REGION_ORDER:
        sub = ts_df[ts_df["region"] == rk]
        hist_sub = sub[sub["scenario"] == "historical"]
        baselines[rk] = {
            "tas_c": round(float(hist_sub["tas_c"].mean()), 2),
            "pr_mm_day": round(float(hist_sub["pr_mm_day"].mean()), 2),
        }
        reg_ts = {}
        for sc in ["historical", "ssp245", "ssp585"]:
            sc_df = sub[sub["scenario"] == sc]
            grp_t = sc_df.groupby("year")["tas_anom_c"]
            grp_p = sc_df.groupby("year")["pr_pct_chg"]
            years = [int(y) for y in grp_t.mean().index.tolist()]
            reg_ts[sc] = {
                "y": years,
                "tm": [round(float(v), 2) for v in grp_t.mean().tolist()],
                "tlo": [round(float(v), 2) for v in grp_t.min().tolist()],
                "thi": [round(float(v), 2) for v in grp_t.max().tolist()],
                "pm": [round(float(v), 1) for v in grp_p.mean().tolist()],
                "plo": [round(float(v), 1) for v in grp_p.min().tolist()],
                "phi": [round(float(v), 1) for v in grp_p.max().tolist()],
            }
        ts_data[rk] = reg_ts

    # Period summaries keyed by region -> period -> scenario
    period_map = {
        "Mid-Century (2041–2070)": "mid",
        "End-of-Century (2071–2100)": "end",
    }
    summaries = {rk: {"mid": {}, "end": {}} for rk in REGION_ORDER}
    for _, row in sum_df.iterrows():
        rk = row["region_id"]
        if rk not in summaries:
            continue
        pk = period_map[row["period"]]
        sc = row["scenario"]
        summaries[rk][pk][sc] = {
            "tas_mean": round(float(row["tas_anom_mean_C"]), 2),
            "tas_min": round(float(row["tas_anom_min_C"]), 2),
            "tas_max": round(float(row["tas_anom_max_C"]), 2),
            "pr_mean": round(float(row["pr_pct_mean"]), 1),
            "pr_min": round(float(row["pr_pct_min"]), 1),
            "pr_max": round(float(row["pr_pct_max"]), 1),
            "abs_tas": round(float(row["abs_tas_mean_C"]), 2),
            "abs_pr": round(float(row["abs_pr_mm_day"]), 2),
        }

    # Per-model 30-year period breakdown keyed by region -> period -> scenario -> list[model rows]
    model_insts = {
        "ACCESS-CM2": "CSIRO–ARCCSS (Australia)",
        "CESM2": "NCAR (United States)",
        "EC-Earth3": "EC-Earth Consortium (Europe)",
        "MIROC6": "JAMSTEC / AORI / NIES / R-CCS (Japan)",
        "MPI-ESM1-2-HR": "Max Planck Inst. (Germany)",
    }
    per_model = {rk: {"mid": {}, "end": {}} for rk in REGION_ORDER}
    for rk in REGION_ORDER:
        sub_r = ts_df[ts_df["region"] == rk]
        hist_m = sub_r[sub_r["scenario"] == "historical"].groupby("model")[["tas_c", "pr_mm_day"]].mean()
        for pk, (y0, y1) in [("mid", (2041, 2070)), ("end", (2071, 2100))]:
            for sc in ["ssp245", "ssp585"]:
                sub_p = (
                    sub_r[(sub_r["scenario"] == sc) & (sub_r["year"] >= y0) & (sub_r["year"] <= y1)]
                    .groupby("model")[["tas_c", "tas_anom_c", "pr_mm_day", "pr_pct_chg"]]
                    .mean()
                )
                rows_m = []
                for m_name in ["ACCESS-CM2", "CESM2", "EC-Earth3", "MIROC6", "MPI-ESM1-2-HR"]:
                    if m_name in sub_p.index:
                        rows_m.append({
                            "model": m_name,
                            "inst": model_insts[m_name],
                            "base_tas": round(float(hist_m.loc[m_name, "tas_c"]), 2),
                            "abs_tas": round(float(sub_p.loc[m_name, "tas_c"]), 2),
                            "tas_anom": round(float(sub_p.loc[m_name, "tas_anom_c"]), 2),
                            "base_pr": round(float(hist_m.loc[m_name, "pr_mm_day"]), 2),
                            "abs_pr": round(float(sub_p.loc[m_name, "pr_mm_day"]), 2),
                            "pr_pct": round(float(sub_p.loc[m_name, "pr_pct_chg"]), 1),
                        })
                per_model[rk][pk][sc] = rows_m

    return {
        "generated": date.today().isoformat(),
        "models": ["ACCESS-CM2", "CESM2", "EC-Earth3", "MIROC6", "MPI-ESM1-2-HR"],
        "region_order": REGION_ORDER,
        "regions": REGION_META,
        "baselines": baselines,
        "summaries": summaries,
        "per_model": per_model,
        "timeseries": ts_data,
        "spatial": spatial_summary,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CMIP6 Climate Projections Report: Warming, Precipitation &amp; Dryness (1985–2100)</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --subtle: #64748b;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --hist: #334155;
    --ssp245: #d97706;
    --ssp245-soft: rgba(217, 119, 6, 0.14);
    --ssp585: #c84b31;
    --ssp585-soft: rgba(200, 75, 49, 0.14);
    --dry-strong: #9a3412;
    --dry-mild: #f59e0b;
    --wet-mod: #38bdf8;
    --wet-strong: #0369a1;
    --accent: #0f766e;
    --radius: 14px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 6px 20px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }

  /* Header & Sticky Controls */
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 52%, #134e4a 100%);
    color: #f8fafc;
    padding: 44px 24px 38px;
  }
  .hero-inner, .container {
    max-width: 1200px;
    margin: 0 auto;
  }
  .eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #5eead4;
    background: rgba(94, 234, 212, 0.12);
    border: 1px solid rgba(94, 234, 212, 0.28);
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 14px;
  }
  .hero h1 {
    margin: 0 0 12px;
    font-size: clamp(1.75rem, 3.2vw, 2.55rem);
    line-height: 1.15;
    letter-spacing: -0.02em;
    font-weight: 800;
  }
  .hero p.lead {
    margin: 0 0 14px;
    max-width: 860px;
    font-size: 1.03rem;
    color: #cbd5e1;
  }
  .hero-subtext {
    max-width: 880px;
    margin: 0 0 20px;
    padding: 12px 15px;
    background: rgba(15, 23, 42, 0.42);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    font-size: 0.86rem;
    line-height: 1.5;
    color: #cbd5e1;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .hero-subtext strong { color: #f8fafc; }
  .hero-subtext .ssp2-lbl { color: #fbbf24; font-weight: 700; }
  .hero-subtext .ssp5-lbl { color: #fca5a5; font-weight: 700; }
  .hero-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 22px;
    font-size: 0.85rem;
    color: #94a3b8;
  }
  .hero-meta strong { color: #e2e8f0; font-weight: 600; }

  .sticky-bar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 10px 24px;
  }
  .sticky-inner {
    max-width: 1200px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .nav-links {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .nav-links a {
    text-decoration: none;
    color: var(--muted);
    font-size: 0.85rem;
    font-weight: 600;
    padding: 6px 10px;
    border-radius: 8px;
    transition: background 0.15s, color 0.15s;
  }
  .nav-links a:hover {
    background: #f1f5f9;
    color: var(--ink);
  }
  .global-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .seg-group {
    display: inline-flex;
    background: #f1f5f9;
    padding: 3px;
    border-radius: 10px;
    border: 1px solid var(--border);
  }
  .seg-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 0.8rem;
    font-weight: 700;
    padding: 6px 12px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
  }
  .seg-btn.active {
    background: #ffffff;
    color: var(--ink);
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
  }
  .seg-btn.active.scen-245 { color: #b45309; }
  .seg-btn.active.scen-585 { color: #b91c1c; }

  /* Layout & Sections */
  main { padding: 28px 24px 64px; }
  section { margin-bottom: 44px; scroll-margin-top: 76px; }
  .section-head {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 18px;
  }
  .section-head h2 {
    margin: 0 0 4px;
    font-size: 1.45rem;
    letter-spacing: -0.015em;
    font-weight: 800;
  }
  .section-head p {
    margin: 0;
    color: var(--muted);
    font-size: 0.94rem;
    max-width: 780px;
  }
  .badge-state {
    font-size: 0.78rem;
    font-weight: 700;
    padding: 5px 11px;
    border-radius: 999px;
    background: #f1f5f9;
    color: var(--ink);
    border: 1px solid var(--border-strong);
    white-space: nowrap;
  }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 22px;
  }

  /* Takeaway Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 16px;
    margin-bottom: 20px;
  }
  .kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
    border-top: 4px solid var(--accent);
  }
  .kpi-card.warm { border-top-color: var(--ssp585); }
  .kpi-card.dry { border-top-color: var(--dry-strong); }
  .kpi-card.wet { border-top-color: var(--wet-strong); }
  .kpi-card.amber { border-top-color: var(--ssp245); }
  .kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--subtle);
    margin-bottom: 6px;
  }
  .kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-bottom: 6px;
    line-height: 1.1;
  }
  .kpi-desc {
    font-size: 0.87rem;
    color: var(--muted);
    margin: 0;
  }

  /* Regional Comparison Bars */
  .compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 20px;
  }
  .bar-list { display: flex; flex-direction: column; gap: 14px; margin-top: 12px; }
  .bar-row { display: grid; grid-template-columns: 148px 1fr 102px; align-items: center; gap: 12px; }
  .bar-name { font-weight: 700; font-size: 0.9rem; color: var(--ink); }
  .bar-sub { display: block; font-size: 0.74rem; font-weight: 500; color: var(--subtle); }
  .bar-track {
    position: relative;
    height: 16px;
    background: #f1f5f9;
    border-radius: 999px;
    overflow: visible;
  }
  .bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease, background 0.25s ease;
  }
  .bar-whisker {
    position: absolute;
    top: 50%;
    height: 2px;
    background: #0f172a;
    transform: translateY(-50%);
    opacity: 0.72;
  }
  .bar-whisker::before, .bar-whisker::after {
    content: "";
    position: absolute;
    top: -4px;
    width: 2px;
    height: 10px;
    background: #0f172a;
  }
  .bar-whisker::before { left: 0; }
  .bar-whisker::after { right: 0; }
  .bar-val {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-weight: 800;
    font-size: 0.92rem;
  }
  .bar-range {
    display: block;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--subtle);
  }

  /* Filter Pills */
  .pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }
  .pill {
    border: 1px solid var(--border-strong);
    background: #ffffff;
    color: var(--muted);
    font-size: 0.84rem;
    font-weight: 700;
    padding: 7px 14px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.15s;
  }
  .pill:hover { border-color: var(--ink); color: var(--ink); }
  .pill.active {
    background: var(--ink);
    color: #ffffff;
    border-color: var(--ink);
  }

  /* Charts */
  .charts-2col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px;
  }
  .chart-box {
    position: relative;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 16px 12px;
  }
  .chart-title {
    font-size: 0.96rem;
    font-weight: 800;
    margin: 0 0 2px;
  }
  .chart-subtitle {
    font-size: 0.8rem;
    color: var(--subtle);
    margin: 0 0 10px;
  }
  .chart-svg { width: 100%; height: auto; display: block; overflow: visible; }
  .legend-inline {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 8px;
    align-items: center;
  }
  .swatch {
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 3px;
    vertical-align: -2px;
    margin-right: 5px;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    z-index: 100;
    background: rgba(15, 23, 42, 0.96);
    color: #f8fafc;
    padding: 10px 13px;
    border-radius: 10px;
    font-size: 0.8rem;
    line-height: 1.45;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.3);
    opacity: 0;
    transition: opacity 0.1s;
    max-width: 280px;
  }
  .tooltip strong { color: #ffffff; }
  .tooltip .tt-head { font-weight: 800; margin-bottom: 4px; border-bottom: 1px solid rgba(255,255,255,0.16); padding-bottom: 3px; }

  /* Stacked Dryness Bars */
  .stack-list { display: flex; flex-direction: column; gap: 16px; margin-top: 12px; }
  .stack-row { display: grid; grid-template-columns: 160px 1fr 140px; gap: 14px; align-items: center; }
  .stack-bar {
    display: flex;
    height: 28px;
    border-radius: 8px;
    overflow: hidden;
    background: #e2e8f0;
  }
  .stack-seg {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 0.73rem;
    font-weight: 800;
    transition: width 0.35s ease;
    white-space: nowrap;
    overflow: hidden;
  }
  .seg-dry-strong { background: var(--dry-strong); }
  .seg-dry-mild { background: var(--dry-mild); color: #1e293b; }
  .seg-wet-mod { background: var(--wet-mod); color: #0f172a; }
  .seg-wet-strong { background: var(--wet-strong); }
  .stack-stat {
    font-size: 0.82rem;
    text-align: right;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .stack-stat strong { color: var(--ink); font-size: 0.9rem; }

  /* Hotspot Contrast Cards */
  .hotspot-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
    margin-top: 20px;
  }
  .hotspot-card {
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 16px;
    background: #fcfcfd;
  }
  .hotspot-card h4 { margin: 0 0 10px; font-size: 0.94rem; font-weight: 800; }
  .contrast-pair { display: flex; flex-direction: column; gap: 8px; }
  .zone-chip {
    border-radius: 9px;
    padding: 9px 11px;
    font-size: 0.82rem;
  }
  .zone-chip.dry { background: #fff7ed; border: 1px solid #fed7aa; }
  .zone-chip.wet { background: #f0f9ff; border: 1px solid #bae6fd; }
  .zone-title { font-weight: 700; display: block; margin-bottom: 2px; color: var(--ink); }
  .zone-nums { font-variant-numeric: tabular-nums; color: var(--muted); }
  .zone-nums .dry-em { color: #9a3412; font-weight: 800; }
  .zone-nums .wet-em { color: #0369a1; font-weight: 800; }

  /* Explainer Banner */
  .callout-box {
    margin-top: 18px;
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    border-radius: 10px;
    padding: 14px 16px;
    font-size: 0.88rem;
    color: #451a03;
  }
  .callout-box strong { color: #78350f; }

  /* Spatial Maps Explorer */
  .map-layout {
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 20px;
    align-items: start;
  }
  .map-frame {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px;
  }
  .map-frame img {
    width: 100%;
    height: auto;
    border-radius: 8px;
    display: block;
  }
  .map-caption {
    margin-top: 8px;
    font-size: 0.78rem;
    color: var(--subtle);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
  }
  .map-sidebar h3 { margin: 0 0 6px; font-size: 1.15rem; font-weight: 800; }
  .regime-pill {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 700;
    color: #0f766e;
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 14px;
  }
  .mini-stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 14px;
  }
  .mini-stat {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .mini-stat span { display: block; font-size: 0.74rem; color: var(--subtle); font-weight: 600; }
  .mini-stat strong { font-size: 1.05rem; font-weight: 800; color: var(--ink); font-variant-numeric: tabular-nums; }
  .takeaway-list {
    margin: 0;
    padding-left: 18px;
    color: var(--muted);
    font-size: 0.88rem;
  }
  .takeaway-list li { margin-bottom: 8px; }

  /* Static figures accordion */
  details.static-figs {
    margin-top: 18px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
  }
  details.static-figs summary {
    cursor: pointer;
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--ink);
  }
  .static-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 16px;
    margin-top: 14px;
  }
  .static-grid img {
    width: 100%;
    height: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }

  /* Data Table */
  .table-wrap { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    font-variant-numeric: tabular-nums;
  }
  thead th {
    text-align: left;
    padding: 10px 12px;
    background: #f8fafc;
    color: var(--subtle);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-bottom: 2px solid var(--border);
    white-space: nowrap;
  }
  tbody td {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  tbody tr:hover { background: #f8fafc; }
  .tag-scen {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .tag-245 { background: #fef3c7; color: #92400e; }
  .tag-585 { background: #fee2e2; color: #991b1b; }

  /* References */
  .ref-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .ref-item {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    background: #fcfcfd;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .ref-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .ref-badge {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .ref-badge.ssp { background: #fef3c7; color: #92400e; }
  .ref-badge.model { background: #e0e7ff; color: #3730a3; }
  .ref-badge.data { background: #ccfbf1; color: #115e59; }
  .ref-label {
    font-weight: 800;
    font-size: 0.92rem;
    color: var(--ink);
  }
  .ref-inst {
    font-size: 0.8rem;
    color: var(--subtle);
    font-weight: 600;
  }
  .ref-cite {
    font-size: 0.87rem;
    color: var(--muted);
    margin: 0;
  }
  .ref-cite em { color: var(--ink); }
  .ref-link {
    color: #0369a1;
    text-decoration: none;
    font-weight: 600;
    word-break: break-all;
  }
  .ref-link:hover { text-decoration: underline; }
  .cmip6-callout {
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    border-left: 4px solid #0f766e;
    border-radius: 10px;
    padding: 13px 16px;
    margin-bottom: 16px;
    font-size: 0.89rem;
    color: #134e4a;
  }
  .cmip6-callout strong { color: #0f172a; }

  /* Clickable Region Hyperlinks & Per-Model Modal */
  a.region-link {
    color: #0369a1;
    text-decoration: none;
    border-bottom: 1px dashed rgba(3, 105, 161, 0.55);
    cursor: pointer;
    transition: color 0.15s, border-color 0.15s;
  }
  a.region-link:hover {
    color: #0c4a6e;
    border-bottom-style: solid;
    border-bottom-color: #0c4a6e;
  }
  a.region-link .link-hint {
    font-size: 0.72em;
    opacity: 0.75;
    margin-left: 3px;
  }
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 120;
    background: rgba(15, 23, 42, 0.58);
    backdrop-filter: blur(4px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-card {
    background: #ffffff;
    border-radius: 16px;
    max-width: 820px;
    width: 100%;
    max-height: 90vh;
    overflow-y: auto;
    box-shadow: 0 24px 60px rgba(15, 23, 42, 0.35);
    border: 1px solid var(--border);
    padding: 24px 26px;
  }
  .modal-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 14px;
    margin-bottom: 14px;
  }
  .modal-head h3 {
    margin: 0 0 3px;
    font-size: 1.3rem;
    font-weight: 800;
  }
  .modal-head p {
    margin: 0;
    font-size: 0.86rem;
    color: var(--muted);
  }
  .modal-close {
    border: 1px solid var(--border-strong);
    background: #f8fafc;
    color: var(--ink);
    width: 34px;
    height: 34px;
    border-radius: 10px;
    font-size: 1.2rem;
    line-height: 1;
    cursor: pointer;
    flex-shrink: 0;
  }
  .modal-close:hover { background: #e2e8f0; }
  .modal-controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 16px;
    align-items: center;
    justify-content: space-between;
  }
  .whisker-tag {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 800;
    padding: 1px 6px;
    border-radius: 999px;
    margin-left: 5px;
    vertical-align: 1px;
  }
  .whisker-min { background: #e0f2fe; color: #075985; }
  .whisker-max { background: #fee2e2; color: #991b1b; }
  .modal-summary-row {
    background: #f1f5f9;
    font-weight: 800;
  }
  .modal-footer {
    margin-top: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    color: var(--subtle);
  }
  .modal-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .btn-soft {
    border: 1px solid var(--border-strong);
    background: #ffffff;
    color: var(--ink);
    font-size: 0.8rem;
    font-weight: 700;
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
  }
  .btn-soft:hover { background: #f1f5f9; }

  footer {
    max-width: 1200px;
    margin: 0 auto;
    padding: 0 24px 44px;
    color: var(--subtle);
    font-size: 0.83rem;
  }
  .method-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 16px;
    margin-bottom: 14px;
  }
  .method-item h4 { margin: 0 0 4px; color: var(--ink); font-size: 0.9rem; }
  .method-item p { margin: 0; }

  @media (max-width: 900px) {
    .map-layout { grid-template-columns: 1fr; }
    .charts-2col { grid-template-columns: 1fr; }
    .bar-row { grid-template-columns: 120px 1fr 86px; }
    .stack-row { grid-template-columns: 126px 1fr 110px; }
  }
</style>
</head>
<body>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">NASA/GDDP-CMIP6 &middot; 5-Model Downscaled Ensemble &middot; 1985–2100</div>
    <h1>Regional Warming, Precipitation &amp; Dryness Projections</h1>
    <p class="lead">
      Projected 21st-century climate shifts across the
      <strong>United States (CONUS)</strong>, <strong>North America</strong>, <strong>Europe</strong>,
      <strong>Asia</strong>, <strong>India</strong>, <strong>Australia</strong>, <strong>South America</strong>, and <strong>Africa</strong>—comparing moderate emissions (<strong>SSP2-4.5</strong>)
      against high fossil-fuel emissions (<strong>SSP5-8.5</strong>) relative to the 1985–2014 baseline.
    </p>
    <div class="hero-subtext">
      <div><span class="ssp2-lbl">SSP2 (Shared Socioeconomic Pathway 2 &middot; "Middle of the Road", SSP2-4.5):</span> Socioeconomic development follows historical patterns with moderate climate mitigation, stabilizing radiative forcing near 4.5 W/m² by 2100.</div>
      <div><span class="ssp5-lbl">SSP5 (Shared Socioeconomic Pathway 5 &middot; "Fossil-Fueled Development", SSP5-8.5):</span> Rapid, energy-intensive economic growth reliant on continued fossil-fuel expansion with minimal mitigation, reaching 8.5 W/m² of radiative forcing by 2100.</div>
    </div>
    <div class="hero-meta">
      <span><strong>Models:</strong> ACCESS-CM2, CESM2, EC-Earth3, MIROC6, MPI-ESM1-2-HR</span>
      <span><strong>Resolution:</strong> 0.25°–0.5° land grids</span>
      <span><strong>Generated:</strong> <span id="meta-date"></span></span>
    </div>
  </div>
</header>

<nav class="sticky-bar" aria-label="Report navigation and controls">
  <div class="sticky-inner">
    <div class="nav-links">
      <a href="#overview">Overview</a>
      <a href="#trajectories">1985–2100 Trends</a>
      <a href="#latitude">Poleward Gradient</a>
      <a href="#dryness">Dryness &amp; Wetting</a>
      <a href="#maps">Spatial Maps</a>
      <a href="#table">Full Data</a>
      <a href="#references">References</a>
    </div>
    <div class="global-controls">
      <div class="seg-group" role="group" aria-label="Scenario selector">
        <button class="seg-btn scen-245" data-scenario="ssp245">SSP2-4.5 Moderate</button>
        <button class="seg-btn scen-585 active" data-scenario="ssp585">SSP5-8.5 High</button>
      </div>
      <div class="seg-group" role="group" aria-label="Period selector">
        <button class="seg-btn" data-period="mid">Mid-Century (2041–2070)</button>
        <button class="seg-btn active" data-period="end">End-of-Century (2071–2100)</button>
      </div>
    </div>
  </div>
</nav>

<main class="container">

  <!-- SECTION 1: OVERVIEW -->
  <section id="overview">
    <div class="section-head">
      <div>
        <h2>1. Big-Picture Conclusions</h2>
        <p>Toggle the scenario and time horizon above to see how warming, rainfall, and drying intensify across all eight regions spanning six inhabited continents.</p>
      </div>
      <span class="badge-state" id="overview-badge">SSP5-8.5 &middot; End-of-Century (2071–2100)</span>
    </div>

    <div class="kpi-grid" id="kpi-grid"></div>

    <div class="compare-grid">
      <div class="card">
        <h3 class="chart-title">Projected Warming by Region (°C vs. 1985–2014)</h3>
        <p class="chart-subtitle">Bars = 5-model mean; black brackets = min–max model range. <strong>Click any region name</strong> for its per-model 30-year breakdown.</p>
        <div class="bar-list" id="temp-bars"></div>
      </div>
      <div class="card">
        <h3 class="chart-title">Projected Precipitation Change (% vs. 1985–2014)</h3>
        <p class="chart-subtitle">Regional averages can mask sharp internal drying (see Section 4). <strong>Click any region name</strong> to inspect all 5 models.</p>
        <div class="bar-list" id="precip-bars"></div>
      </div>
    </div>
  </section>

  <!-- SECTION 2: TRAJECTORIES -->
  <section id="trajectories">
    <div class="section-head">
      <div>
        <h2>2. Annual Trajectories (1985–2100)</h2>
        <p>
          Full annual timeseries from the historical baseline (1985–2014) through 2100. Notice how
          <strong>SSP2-4.5</strong> and <strong>SSP5-8.5</strong> stay fairly close through ~2040 before diverging sharply in the second half of the century.
          Hover over either chart to inspect exact year-by-year values.
        </p>
      </div>
    </div>

    <div class="card">
      <div class="pill-row" id="ts-region-pills"></div>
      <div class="charts-2col">
        <div class="chart-box">
          <h3 class="chart-title" id="ts-temp-title">Temperature Anomaly (°C vs. 1985–2014)</h3>
          <p class="chart-subtitle">Solid lines = 5-model mean; shaded bands = inter-model min–max spread.</p>
          <svg id="svg-ts-temp" class="chart-svg" viewBox="0 0 540 310"></svg>
          <div class="legend-inline" id="ts-legend-temp"></div>
        </div>
        <div class="chart-box">
          <h3 class="chart-title" id="ts-precip-title">Precipitation Change (% vs. 1985–2014)</h3>
          <p class="chart-subtitle">Higher year-to-year variability and wider inter-model spread than temperature.</p>
          <svg id="svg-ts-precip" class="chart-svg" viewBox="0 0 540 310"></svg>
          <div class="legend-inline" id="ts-legend-precip"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 3: POLEWARD GRADIENT -->
  <section id="latitude">
    <div class="section-head">
      <div>
        <h2>3. Poleward Amplification: How Climate Shifts Increase Away from the Equator</h2>
        <p>
          Area-weighted end-of-century (2071–2100) changes grouped by latitude band confirm that
          <strong>warming rises steeply toward the Arctic</strong> across Northern Hemisphere continents (whereas ocean-buffered southern South America warms less at 45–60°S than the Amazon), while
          <strong>subtropical mid-latitudes (25–45°) experience broad drying</strong> across Southern Europe, North/Southern Africa, and Southwest Australia.
        </p>
      </div>
      <span class="badge-state" id="lat-badge">End-of-Century (2071–2100) &middot; SSP5-8.5</span>
    </div>

    <div class="charts-2col">
      <div class="chart-box">
        <h3 class="chart-title">Warming by Distance from Equator (°C, 2071–2100)</h3>
        <p class="chart-subtitle">Northern Arctic bands (60–80°N) warm ~1.8–2.3× faster than low latitudes; ocean-buffered S. America reverses the slope (+4.6°C at 0–25° vs. +2.8°C at 45–60°S).</p>
        <svg id="svg-lat-temp" class="chart-svg" viewBox="0 0 540 315"></svg>
        <div class="legend-inline" id="lat-legend"></div>
      </div>
      <div class="chart-box">
        <h3 class="chart-title">Precipitation Change by Distance from Equator (%, 2071–2100)</h3>
        <p class="chart-subtitle">100% of cells above 60°N wet and arid Sahara/Sahel cells lift Africa 0–25°; subtropical belts (S. Europe, Africa 25–45°, S. America 0–25° &amp; 45–60°S) dry.</p>
        <svg id="svg-lat-precip" class="chart-svg" viewBox="0 0 540 315"></svg>
        <div class="legend-inline">
          <span><i class="swatch" style="background:#0369a1"></i>Above 0% = wetter on average</span>
          <span><i class="swatch" style="background:#9a3412"></i>Below 0% = drier on average</span>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 4: DRYNESS & WETTING -->
  <section id="dryness">
    <div class="section-head">
      <div>
        <h2>4. Dryness &amp; Wetting Footprint: Where Averages Hide Drought Risk</h2>
        <p>
          Regional average rainfall rises in seven of the eight regions (only South America declines overall), yet large swaths of land across nearly every continent still get drier.
          Below is the <strong>area-weighted share of land</strong> projected to dry or wet by 2071–2100, paired with each continent's sharpest drying vs. wetting sub-regions.
        </p>
      </div>
      <span class="badge-state" id="dry-badge">End-of-Century (2071–2100) &middot; SSP5-8.5</span>
    </div>

    <div class="card">
      <h3 class="chart-title">Share of Land Area Drying vs. Wetting (2071–2100 vs. 1985–2014)</h3>
      <p class="chart-subtitle">Cosine-latitude area-weighted breakdown of the 5-model ensemble spatial grids.</p>
      <div class="legend-inline" style="margin-bottom: 10px;">
        <span><i class="swatch" style="background:var(--dry-strong)"></i>Strong Drying (&lt; &minus;5%)</span>
        <span><i class="swatch" style="background:var(--dry-mild)"></i>Mild Drying (&minus;5% to 0%)</span>
        <span><i class="swatch" style="background:var(--wet-mod)"></i>Moderate Wetting (0% to +15%)</span>
        <span><i class="swatch" style="background:var(--wet-strong)"></i>Strong Wetting (&gt; +15%)</span>
      </div>
      <div class="stack-list" id="dryness-stacks"></div>

      <div class="hotspot-grid" id="hotspot-grid"></div>

      <div class="callout-box">
        <strong>Why dryness risk is even broader than rainfall maps alone suggest:</strong>
        Warmer air exponentially increases atmospheric evaporative demand (~7% more moisture-holding capacity per °C).
        In regions where precipitation drops (Amazon Basin, Central &amp; Southern Chile, Mediterranean Europe &amp; North Africa, Southern Africa, Southwest &amp; Southern Australia, Turkey/Levant, Mexico/Central America, U.S. Central &amp; Southern Plains),
        <strong>compound heat + drying</strong> sharply intensifies drought and wildfire risk. Even where annual precipitation stays near 0% or rises modestly (+1% to +5%),
        +3°C to +5.5°C of warming can still dry out soils during summer growing seasons.
      </div>
    </div>
  </section>

  <!-- SECTION 5: SPATIAL MAPS -->
  <section id="maps">
    <div class="section-head">
      <div>
        <h2>5. Regional Spatial Maps Explorer (2071–2100 vs. 1985–2014)</h2>
        <p>Select any region to inspect its 2×2 spatial warming (ΔT °C) and precipitation (ΔP %) maps for both SSP2-4.5 and SSP5-8.5 alongside key metrics.</p>
      </div>
    </div>

    <div class="card">
      <div class="pill-row" id="map-region-pills"></div>
      <div class="map-layout">
        <div class="map-frame">
          <img id="map-img" src="03_spatial_projections_united_states.png" alt="Spatial climate projections map">
          <div class="map-caption">
            <span id="map-caption-left">End-of-century (2071–2100) minus historical (1985–2014) 5-model ensemble mean.</span>
            <a id="map-open-link" href="03_spatial_projections_united_states.png" target="_blank" style="color:#0369a1; font-weight:700; text-decoration:none;">Open full-resolution PNG &rarr;</a>
          </div>
        </div>
        <div class="map-sidebar" id="map-sidebar"></div>
      </div>
    </div>

    <details class="static-figs">
      <summary>View Combined Multi-Region Publication Figures (PNG)</summary>
      <div class="static-grid">
        <div>
          <p class="chart-subtitle" style="margin-bottom:6px;"><strong>Figure 1:</strong> All-8-Region 1985–2100 Trajectories (<a href="01_regional_temp_and_precip_trajectories.png" target="_blank">open PNG</a>)</p>
          <img src="01_regional_temp_and_precip_trajectories.png" alt="Multi-region trajectories">
        </div>
        <div>
          <p class="chart-subtitle" style="margin-bottom:6px;"><strong>Figure 2:</strong> Mid- &amp; End-of-Century Regional Comparison (<a href="02_mid_and_end_century_comparison.png" target="_blank">open PNG</a>)</p>
          <img src="02_mid_and_end_century_comparison.png" alt="Mid and end century comparison">
        </div>
      </div>
    </details>
  </section>

  <!-- SECTION 6: FULL TABLE -->
  <section id="table">
    <div class="section-head">
      <div>
        <h2>6. Complete 8-Region Statistics Table</h2>
        <p>Ensemble means and 5-model min–max ranges for mid-century (2041–2070) and end-of-century (2071–2100), plus 2071–2100 area-weighted drying land share.</p>
      </div>
    </div>
    <div class="card">
      <div class="table-wrap">
        <table id="full-table">
          <thead>
            <tr>
              <th>Region</th>
              <th>Scenario</th>
              <th>Period</th>
              <th>ΔTemp (°C)</th>
              <th>Model Range (°C)</th>
              <th>Abs. Temp (°C)</th>
              <th>ΔPrecip (%)</th>
              <th>Model Range (%)</th>
              <th>Abs. Precip (mm/d)</th>
              <th>Land Drying (2071–2100)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- SECTION 7: REFERENCES -->
  <section id="references">
    <div class="section-head">
      <div>
        <h2>7. References &amp; Citations</h2>
        <p>Background on CMIP6 and primary peer-reviewed citations for the Shared Socioeconomic Pathways (SSP2-4.5 &amp; SSP5-8.5), the NASA NEX-GDDP-CMIP6 downscaled dataset, and all five CMIP6 global climate models in this ensemble.</p>
      </div>
    </div>
    <div class="card">
      <div class="cmip6-callout">
        <strong>What is CMIP6?</strong> <strong>CMIP6</strong> stands for <strong>Coupled Model Intercomparison Project Phase 6</strong>—the international coordination effort (led by the World Climate Research Programme, WCRP) where climate modeling centers around the world run standardized Earth system simulations that underpin the <strong>IPCC Sixth Assessment Report (AR6)</strong>.
      </div>
      <div class="pill-row" id="ref-filter-pills">
        <button class="pill active" data-refcat="all">All References (14)</button>
        <button class="pill" data-refcat="ssp">CMIP6 &amp; SSP Scenarios (6)</button>
        <button class="pill" data-refcat="model">CMIP6 Models (5)</button>
        <button class="pill" data-refcat="data">Dataset &amp; Boundaries (3)</button>
      </div>
      <div class="ref-list" id="ref-list">

        <!-- CMIP6 & SSP SCENARIOS -->
        <div class="ref-item" data-cat="ssp">
          <div class="ref-top">
            <span class="ref-badge ssp">CMIP6 Framework</span>
            <span class="ref-label">Coupled Model Intercomparison Project Phase 6 (CMIP6) Overview</span>
          </div>
          <p class="ref-cite">
            Eyring, V., Bony, S., Meehl, G. A., Senior, C. A., Stevens, B., Stouffer, R. J., &amp; Taylor, K. E. (2016).
            <em>Overview of the Coupled Model Intercomparison Project Phase 6 (CMIP6) experimental design and organization.</em>
            Geoscientific Model Development, 9(5), 1937–1958.
            <a class="ref-link" href="https://doi.org/10.5194/gmd-9-1937-2016" target="_blank" rel="noopener">https://doi.org/10.5194/gmd-9-1937-2016</a>
          </p>
        </div>

        <div class="ref-item" data-cat="ssp">
          <div class="ref-top">
            <span class="ref-badge ssp">SSP Framework</span>
            <span class="ref-label">Shared Socioeconomic Pathways Overview</span>
          </div>
          <p class="ref-cite">
            Riahi, K., van Vuuren, D. P., Kriegler, E., Edmonds, J., O'Neill, B. C., Fujimori, S., et al. (2017).
            <em>The Shared Socioeconomic Pathways and their energy, land use, and greenhouse gas emissions implications: An overview.</em>
            Global Environmental Change, 42, 153–168.
            <a class="ref-link" href="https://doi.org/10.1016/j.gloenvcha.2016.05.009" target="_blank" rel="noopener">https://doi.org/10.1016/j.gloenvcha.2016.05.009</a>
          </p>
        </div>

        <div class="ref-item" data-cat="ssp">
          <div class="ref-top">
            <span class="ref-badge ssp">SSP2-4.5 &amp; SSP5-8.5</span>
            <span class="ref-label">ScenarioMIP for CMIP6 (Radiative Forcing Pathways)</span>
          </div>
          <p class="ref-cite">
            O'Neill, B. C., Tebaldi, C., van Vuuren, D. P., Eyring, V., Friedlingstein, P., Hurtt, G., et al. (2016).
            <em>The Scenario Model Intercomparison Project (ScenarioMIP) for CMIP6.</em>
            Geoscientific Model Development, 9(9), 3461–3482.
            <a class="ref-link" href="https://doi.org/10.5194/gmd-9-3461-2016" target="_blank" rel="noopener">https://doi.org/10.5194/gmd-9-3461-2016</a>
          </p>
        </div>

        <div class="ref-item" data-cat="ssp">
          <div class="ref-top">
            <span class="ref-badge ssp">SSP2 Definition</span>
            <span class="ref-label">SSP2 — "Middle of the Road"</span>
          </div>
          <p class="ref-cite">
            Fricko, O., Havlik, P., Rogelj, J., Klimont, Z., Gusti, M., Johnson, N., et al. (2017).
            <em>The marker quantification of the Shared Socioeconomic Pathway 2: A middle-of-the-road scenario for the 21st century.</em>
            Global Environmental Change, 42, 251–267.
            <a class="ref-link" href="https://doi.org/10.1016/j.gloenvcha.2016.06.004" target="_blank" rel="noopener">https://doi.org/10.1016/j.gloenvcha.2016.06.004</a>
          </p>
        </div>

        <div class="ref-item" data-cat="ssp">
          <div class="ref-top">
            <span class="ref-badge ssp">SSP5 Definition</span>
            <span class="ref-label">SSP5 — "Fossil-Fueled Development"</span>
          </div>
          <p class="ref-cite">
            Kriegler, E., Bauer, N., Popp, A., Humpenöder, F., Leimbach, M., Strefler, J., et al. (2017).
            <em>Fossil-fueled development (SSP5): An energy and resource intensive scenario for the 21st century.</em>
            Global Environmental Change, 42, 297–315.
            <a class="ref-link" href="https://doi.org/10.1016/j.gloenvcha.2016.05.015" target="_blank" rel="noopener">https://doi.org/10.1016/j.gloenvcha.2016.05.015</a>
          </p>
        </div>

        <div class="ref-item" data-cat="ssp">
          <div class="ref-top">
            <span class="ref-badge ssp">IPCC AR6</span>
            <span class="ref-label">AR6 Illustrative Emissions Scenarios (Box SPM.1)</span>
          </div>
          <p class="ref-cite">
            IPCC (2021).
            <em>Climate Change 2021: The Physical Science Basis. Contribution of Working Group I to the Sixth Assessment Report of the Intergovernmental Panel on Climate Change.</em>
            Cambridge University Press.
            <a class="ref-link" href="https://www.ipcc.ch/report/ar6/wg1/" target="_blank" rel="noopener">https://www.ipcc.ch/report/ar6/wg1/</a>
          </p>
        </div>

        <!-- 5 CMIP6 MODELS -->
        <div class="ref-item" data-cat="model">
          <div class="ref-top">
            <span class="ref-badge model">CMIP6 Model</span>
            <span class="ref-label">ACCESS-CM2</span>
            <span class="ref-inst">CSIRO–ARCCSS (Australia)</span>
          </div>
          <p class="ref-cite">
            Bi, D., Dix, M., Marsland, S., O'Farrell, S., Sullivan, A., Bodman, R., et al. (2020).
            <em>Configuration and spin-up of ACCESS-CM2, the new generation Australian Community Climate and Earth System Simulator Coupled Model.</em>
            Journal of Southern Hemisphere Earth Systems Science, 70(1), 225–251.
            <a class="ref-link" href="https://doi.org/10.1071/ES19040" target="_blank" rel="noopener">https://doi.org/10.1071/ES19040</a>
          </p>
        </div>

        <div class="ref-item" data-cat="model">
          <div class="ref-top">
            <span class="ref-badge model">CMIP6 Model</span>
            <span class="ref-label">CESM2</span>
            <span class="ref-inst">National Center for Atmospheric Research — NCAR (United States)</span>
          </div>
          <p class="ref-cite">
            Danabasoglu, G., Lamarque, J.-F., Bacmeister, J., Bailey, D. A., DuVivier, A. K., Edwards, J., et al. (2020).
            <em>The Community Earth System Model Version 2 (CESM2).</em>
            Journal of Advances in Modeling Earth Systems (JAMES), 12(2), e2019MS001916.
            <a class="ref-link" href="https://doi.org/10.1029/2019MS001916" target="_blank" rel="noopener">https://doi.org/10.1029/2019MS001916</a>
          </p>
        </div>

        <div class="ref-item" data-cat="model">
          <div class="ref-top">
            <span class="ref-badge model">CMIP6 Model</span>
            <span class="ref-label">EC-Earth3</span>
            <span class="ref-inst">EC-Earth Consortium (Europe)</span>
          </div>
          <p class="ref-cite">
            Döscher, R., Acosta, M., Alessandri, A., Anthoni, P., Arsouze, T., Bergman, T., et al. (2022).
            <em>The EC-Earth3 Earth system model for the Coupled Model Intercomparison Project 6.</em>
            Geoscientific Model Development, 15(7), 2973–3020.
            <a class="ref-link" href="https://doi.org/10.5194/gmd-15-2973-2022" target="_blank" rel="noopener">https://doi.org/10.5194/gmd-15-2973-2022</a>
          </p>
        </div>

        <div class="ref-item" data-cat="model">
          <div class="ref-top">
            <span class="ref-badge model">CMIP6 Model</span>
            <span class="ref-label">MIROC6</span>
            <span class="ref-inst">JAMSTEC / AORI / NIES / R-CCS (Japan)</span>
          </div>
          <p class="ref-cite">
            Tatebe, H., Ogura, T., Nitta, T., Komuro, Y., Ogochi, K., Takemura, T., et al. (2019).
            <em>Description and basic evaluation of simulated mean state, internal variability, and climate sensitivity in MIROC6.</em>
            Geoscientific Model Development, 12(7), 2727–2765.
            <a class="ref-link" href="https://doi.org/10.5194/gmd-12-2727-2019" target="_blank" rel="noopener">https://doi.org/10.5194/gmd-12-2727-2019</a>
          </p>
        </div>

        <div class="ref-item" data-cat="model">
          <div class="ref-top">
            <span class="ref-badge model">CMIP6 Model</span>
            <span class="ref-label">MPI-ESM1-2-HR</span>
            <span class="ref-inst">Max Planck Institute for Meteorology / DWD / DKRZ (Germany)</span>
          </div>
          <p class="ref-cite">
            Müller, W. A., Jungclaus, J. H., Mauritsen, T., Baehr, J., Bittner, M., Budich, R., et al. (2018).
            <em>A higher-resolution version of the Max Planck Institute Earth System Model (MPI-ESM1.2-HR).</em>
            Journal of Advances in Modeling Earth Systems (JAMES), 10(7), 1383–1413.
            <a class="ref-link" href="https://doi.org/10.1029/2017MS001217" target="_blank" rel="noopener">https://doi.org/10.1029/2017MS001217</a>
          </p>
        </div>

        <!-- DATASET & BOUNDARIES -->
        <div class="ref-item" data-cat="data">
          <div class="ref-top">
            <span class="ref-badge data">Downscaled Dataset</span>
            <span class="ref-label">NASA NEX-GDDP-CMIP6 (0.25° Daily)</span>
          </div>
          <p class="ref-cite">
            Thrasher, B., Wang, W., Michaelis, A., Melton, F., Lee, T., &amp; Nemani, R. (2022).
            <em>NASA Global Daily Downscaled Projections, CMIP6.</em>
            Scientific Data, 9, 262.
            <a class="ref-link" href="https://doi.org/10.1038/s41597-022-01393-4" target="_blank" rel="noopener">https://doi.org/10.1038/s41597-022-01393-4</a>
          </p>
        </div>

        <div class="ref-item" data-cat="data">
          <div class="ref-top">
            <span class="ref-badge data">Data Platform</span>
            <span class="ref-label">Google Earth Engine — NASA/GDDP-CMIP6 Catalog</span>
          </div>
          <p class="ref-cite">
            Google Earth Engine Data Catalog (NASA Earth Exchange Global Daily Downscaled Projections, <code>NASA/GDDP-CMIP6</code>, variables <code>tas</code> and <code>pr</code>).
            <a class="ref-link" href="https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6" target="_blank" rel="noopener">https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6</a>
          </p>
        </div>

        <div class="ref-item" data-cat="data">
          <div class="ref-top">
            <span class="ref-badge data">Regional Boundaries</span>
            <span class="ref-label">U.S. Department of State LSIB Polygons (USDOS/LSIB_SIMPLE/2017)</span>
          </div>
          <p class="ref-cite">
            United States Department of State, Office of the Geographer (2017).
            <em>Large Scale International Boundary Polygons, Simplified (LSIB 2017)</em> via Google Earth Engine, used for regional land masks.
            <a class="ref-link" href="https://developers.google.com/earth-engine/datasets/catalog/USDOS_LSIB_SIMPLE_2017" target="_blank" rel="noopener">https://developers.google.com/earth-engine/datasets/catalog/USDOS_LSIB_SIMPLE_2017</a>
          </p>
        </div>

      </div>
    </div>
  </section>

</main>

<footer>
  <div class="card" style="padding:18px 22px;">
    <div class="method-grid">
      <div class="method-item">
        <h4>Dataset &amp; Ensemble</h4>
        <p><strong>NASA/GDDP-CMIP6</strong> (0.25° daily bias-corrected downscaled CMIP6 projections via Google Earth Engine), equal-weighted across 5 GCMs: ACCESS-CM2, CESM2, EC-Earth3, MIROC6, and MPI-ESM1-2-HR.</p>
      </div>
      <div class="method-item">
        <h4>Baseline &amp; Scenarios</h4>
        <p>All anomalies are measured relative to each model's own 30-year <strong>1985–2014</strong> historical baseline. <strong>SSP2-4.5</strong> reflects moderate mitigation; <strong>SSP5-8.5</strong> reflects a high fossil-fuel pathway.</p>
      </div>
      <div class="method-item">
        <h4>Reading Regional vs. Spatial Stats</h4>
        <p>Regional timeseries averages reflect total-region mean rainfall change, whereas dryness shares and latitude-band averages use cosine-latitude area-weighted pixel changes on 0.25°–0.5° land grids. Annual means smooth out seasonal extremes.</p>
      </div>
    </div>
    <div>
      Downloadable data files:
      <a class="ref-link" href="cmip6_regional_projections_timeseries.csv" download><code>cmip6_regional_projections_timeseries.csv</code></a>,
      <a class="ref-link" href="cmip6_regional_summary_2041_2100.csv" download><code>cmip6_regional_summary_2041_2100.csv</code></a>, and
      <a class="ref-link" href="cmip6_regional_dryness_and_latitude_stats.csv" download><code>cmip6_regional_dryness_and_latitude_stats.csv</code></a>.
    </div>
  </div>
</footer>

<div class="modal-backdrop" id="model-modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">
  <div class="modal-card">
    <div class="modal-head">
      <div>
        <h3 id="modal-title">Per-Model Breakdown</h3>
        <p id="modal-subtitle">30-year average temperature &amp; precipitation projections by individual CMIP6 model.</p>
      </div>
      <button class="modal-close" id="modal-close" aria-label="Close modal">&times;</button>
    </div>
    <div class="modal-controls">
      <div class="seg-group" id="modal-scen-group">
        <button class="seg-btn scen-245" data-m-scenario="ssp245">SSP2-4.5 Moderate</button>
        <button class="seg-btn scen-585" data-m-scenario="ssp585">SSP5-8.5 High</button>
      </div>
      <div class="seg-group" id="modal-period-group">
        <button class="seg-btn" data-m-period="mid">Mid-Century (2041–2070)</button>
        <button class="seg-btn" data-m-period="end">End-of-Century (2071–2100)</button>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>CMIP6 Model</th>
            <th>1985–2014 Base (°C)</th>
            <th>Projected Abs (°C)</th>
            <th>30-Yr Warming (ΔT)</th>
            <th>Base Precip (mm/d)</th>
            <th>30-Yr Precip (ΔP %)</th>
          </tr>
        </thead>
        <tbody id="modal-tbody"></tbody>
      </table>
    </div>
    <div class="modal-footer">
      <span id="modal-note">Models sorted from lowest to highest warming. Min/Max badges mark the exact ensemble whiskers.</span>
      <div class="modal-actions">
        <button class="btn-soft" id="modal-jump-ts">View 1985–2100 Trend</button>
        <button class="btn-soft" id="modal-jump-map">View Spatial Map</button>
      </div>
    </div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __PAYLOAD_JSON__;

const state = {
  scenario: "ssp585",
  period: "end",
  tsRegion: "all",
  mapRegion: "united_states",
};

const fmtSigned = (v, d = 1, unit = "") => `${v >= 0 ? "+" : ""}${v.toFixed(d)}${unit}`;
const scenLabel = (s) => s === "ssp245" ? "SSP2-4.5 Moderate" : "SSP5-8.5 High Emissions";
const periodLabel = (p) => p === "mid" ? "Mid-Century (2041–2070)" : "End-of-Century (2071–2100)";

document.getElementById("meta-date").textContent = DATA.generated;

/* ---------- Tooltip ---------- */
const tooltip = document.getElementById("tooltip");
function showTooltip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.opacity = "1";
  const pad = 14;
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  const rect = tooltip.getBoundingClientRect();
  if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}
function hideTooltip() { tooltip.style.opacity = "0"; }

/* ---------- Global Controls ---------- */
document.querySelectorAll("[data-scenario]").forEach(btn => {
  btn.addEventListener("click", () => {
    state.scenario = btn.dataset.scenario;
    document.querySelectorAll("[data-scenario]").forEach(b => b.classList.toggle("active", b === btn));
    renderAllReactive();
  });
});
document.querySelectorAll("[data-period]").forEach(btn => {
  btn.addEventListener("click", () => {
    state.period = btn.dataset.period;
    document.querySelectorAll("[data-period]").forEach(b => b.classList.toggle("active", b === btn));
    renderAllReactive();
  });
});

/* ---------- Section 1: KPIs & Regional Bars ---------- */
function renderOverview() {
  const sc = state.scenario;
  const pk = state.period;
  document.getElementById("overview-badge").textContent = `${scenLabel(sc)} · ${periodLabel(pk)}`;

  const regs = DATA.region_order.map(rk => ({
    rk,
    name: DATA.regions[rk].name,
    short: DATA.regions[rk].short,
    s: DATA.summaries[rk][pk][sc],
    sp: DATA.spatial[rk].scenarios[sc],
  }));

  const hottest = [...regs].sort((a, b) => b.s.tas_mean - a.s.tas_mean)[0];
  const wettest = [...regs].sort((a, b) => b.s.pr_mean - a.s.pr_mean)[0];
  const driest = [...regs].sort((a, b) => b.sp.pct_dry_total - a.sp.pct_dry_total)[0];

  // Compare SSP5-8.5 vs SSP2-4.5 ratio for current period
  const avg245 = DATA.region_order.reduce((acc, rk) => acc + DATA.summaries[rk][pk].ssp245.tas_mean, 0) / DATA.region_order.length;
  const avg585 = DATA.region_order.reduce((acc, rk) => acc + DATA.summaries[rk][pk].ssp585.tas_mean, 0) / DATA.region_order.length;
  const ratio = (avg585 / avg245).toFixed(2);

  const arcticNA = DATA.spatial.north_america.hotspots[sc].find(h => h.zone.includes("Arctic"));
  const driestHotspot = DATA.spatial[driest.rk].hotspots[sc].find(h => h.kind === "dry") || DATA.spatial[driest.rk].hotspots[sc][0];

  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-card warm">
      <div class="kpi-label">Fastest-Warming Region</div>
      <div class="kpi-value" style="color:var(--ssp585)">${fmtSigned(hottest.s.tas_mean, 2, "°C")}</div>
      <p class="kpi-desc"><strong>${hottest.short}</strong> leads in ${periodLabel(pk).toLowerCase()} under ${sc.toUpperCase()} (Arctic ≥60°N reaches <strong>${fmtSigned(arcticNA.dt_mean, 1, "°C")}</strong> by 2071–2100).</p>
    </div>
    <div class="kpi-card dry">
      <div class="kpi-label">Largest Drying Footprint (2071–2100)</div>
      <div class="kpi-value" style="color:var(--dry-strong)">${driest.sp.pct_dry_total.toFixed(1)}% of land</div>
      <p class="kpi-desc"><strong>${driest.short}</strong> sees the widest drying under ${sc.toUpperCase()}, including ${driestHotspot.zone} at <strong>${fmtSigned(driestHotspot.dp_mean, 1, "%")}</strong> (${driestHotspot.pct_drying.toFixed(0)}% drying).</p>
    </div>
    <div class="kpi-card wet">
      <div class="kpi-label">Largest Rainfall Surge</div>
      <div class="kpi-value" style="color:var(--wet-strong)">${fmtSigned(wettest.s.pr_mean, 1, "%")}</div>
      <p class="kpi-desc"><strong>${wettest.short}</strong> experiences the sharpest regional precipitation rise (plus Arctic North America at <strong>${fmtSigned(arcticNA.dp_mean, 1, "%")}</strong> by end of century).</p>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-label">Emissions Choice Multiplier</div>
      <div class="kpi-value" style="color:#b45309">${ratio}× hotter</div>
      <p class="kpi-desc">Across all ${DATA.region_order.length} regions in ${periodLabel(pk).toLowerCase()}, SSP5-8.5 averages <strong>${fmtSigned(avg585, 2, "°C")}</strong> vs. <strong>${fmtSigned(avg245, 2, "°C")}</strong> under SSP2-4.5.</p>
    </div>
  `;

  // Temp bars (scale 0..8°C)
  const maxT = 8.2;
  const barColT = sc === "ssp245" ? "var(--ssp245)" : "var(--ssp585)";
  document.getElementById("temp-bars").innerHTML = regs.map(r => {
    const wPct = Math.min(100, (r.s.tas_mean / maxT) * 100);
    const loPct = Math.max(0, (r.s.tas_min / maxT) * 100);
    const hiPct = Math.min(100, (r.s.tas_max / maxT) * 100);
    return `
      <div class="bar-row">
        <div class="bar-name">
          <a href="#per-model" class="region-link" data-modal-region="${r.rk}" title="Click for per-model 30-year breakdown">${r.short}<span class="link-hint">↗</span></a>
          <span class="bar-sub">Abs: ${r.s.abs_tas.toFixed(1)}°C</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${wPct}%; background:${barColT};"></div>
          <div class="bar-whisker" style="left:${loPct}%; width:${Math.max(1, hiPct - loPct)}%;"></div>
        </div>
        <div class="bar-val" style="color:${barColT}">${fmtSigned(r.s.tas_mean, 2, "°C")}<span class="bar-range">${fmtSigned(r.s.tas_min, 1)} to ${fmtSigned(r.s.tas_max, 1)}</span></div>
      </div>
    `;
  }).join("");

  // Precip bars (dynamic upper bound so Australia/India upper whiskers fit cleanly)
  const minP = -18;
  const maxP = Math.max(48, Math.ceil(Math.max(...regs.map(r => r.s.pr_max)) / 10) * 10);
  const spanP = maxP - minP;
  const zeroPct = ((0 - minP) / spanP) * 100;
  document.getElementById("precip-bars").innerHTML = regs.map(r => {
    const vPct = ((r.s.pr_mean - minP) / spanP) * 100;
    const left = Math.min(zeroPct, vPct);
    const width = Math.abs(vPct - zeroPct);
    const loPct = Math.max(0, ((r.s.pr_min - minP) / spanP) * 100);
    const hiPct = Math.min(100, ((r.s.pr_max - minP) / spanP) * 100);
    const col = r.s.pr_mean >= 0 ? (sc === "ssp245" ? "#0284c7" : "#0369a1") : "#b45309";
    return `
      <div class="bar-row">
        <div class="bar-name">
          <a href="#per-model" class="region-link" data-modal-region="${r.rk}" title="Click for per-model 30-year breakdown">${r.short}<span class="link-hint">↗</span></a>
          <span class="bar-sub">${r.s.abs_pr.toFixed(2)} mm/day</span>
        </div>
        <div class="bar-track">
          <div style="position:absolute; left:${zeroPct}%; top:-2px; bottom:-2px; width:1.5px; background:#64748b;"></div>
          <div class="bar-fill" style="position:absolute; left:${left}%; width:${width}%; background:${col};"></div>
          <div class="bar-whisker" style="left:${loPct}%; width:${Math.max(1, hiPct - loPct)}%;"></div>
        </div>
        <div class="bar-val" style="color:${col}">${fmtSigned(r.s.pr_mean, 1, "%")}<span class="bar-range">${fmtSigned(r.s.pr_min, 1)} to ${fmtSigned(r.s.pr_max, 1)}</span></div>
      </div>
    `;
  }).join("");
}

/* ---------- Section 2: Interactive 1985-2100 Trajectories ---------- */
function initTsPills() {
  const row = document.getElementById("ts-region-pills");
  const items = [{ id: "all", label: `Compare All ${DATA.region_order.length} Regions` }].concat(
    DATA.region_order.map(rk => ({ id: rk, label: DATA.regions[rk].short }))
  );
  row.innerHTML = items.map(it =>
    `<button class="pill ${it.id === state.tsRegion ? "active" : ""}" data-tsreg="${it.id}">${it.label}</button>`
  ).join("");
  row.querySelectorAll(".pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.tsRegion = btn.dataset.tsreg;
      row.querySelectorAll(".pill").forEach(b => b.classList.toggle("active", b === btn));
      renderTrajectories();
    });
  });
}

function drawTsChart(svgId, metric) {
  const svg = document.getElementById(svgId);
  const W = 540, H = 310;
  const pad = { l: 48, r: 16, t: 16, b: 34 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xScale = y => pad.l + ((y - 1985) / (2100 - 1985)) * pw;

  const isTemp = metric === "temp";
  const allMode = state.tsRegion === "all";
  const sc = state.scenario;

  // Determine y bounds
  let yMin = 0, yMax = 0;
  if (allMode) {
    DATA.region_order.forEach(rk => {
      ["historical", sc].forEach(s => {
        const arr = DATA.timeseries[rk][s][isTemp ? "tm" : "pm"];
        yMin = Math.min(yMin, ...arr);
        yMax = Math.max(yMax, ...arr);
      });
    });
  } else {
    const rk = state.tsRegion;
    ["historical", "ssp245", "ssp585"].forEach(s => {
      const lo = DATA.timeseries[rk][s][isTemp ? "tlo" : "plo"];
      const hi = DATA.timeseries[rk][s][isTemp ? "thi" : "phi"];
      yMin = Math.min(yMin, ...lo);
      yMax = Math.max(yMax, ...hi);
    });
  }
  const margin = (yMax - yMin) * 0.1 || 1;
  yMin = Math.floor((yMin - margin) * (isTemp ? 2 : 0.2)) / (isTemp ? 2 : 0.2);
  yMax = Math.ceil((yMax + margin) * (isTemp ? 2 : 0.2)) / (isTemp ? 2 : 0.2);
  const yScale = v => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

  // Ticks
  const yTicks = [];
  const step = isTemp ? (yMax - yMin > 7 ? 2 : 1) : (yMax - yMin > 40 ? 15 : 10);
  for (let v = Math.ceil(yMin / step) * step; v <= yMax; v += step) yTicks.push(v);
  const xTicks = [1985, 2000, 2015, 2030, 2045, 2060, 2075, 2090, 2100];

  let html = "";
  // Shaded period windows (Mid 2041-2070, End 2071-2100)
  html += `<rect x="${xScale(2041)}" y="${pad.t}" width="${xScale(2070)-xScale(2041)}" height="${ph}" fill="#f1f5f9" opacity="0.65"/>`;
  html += `<rect x="${xScale(2071)}" y="${pad.t}" width="${xScale(2100)-xScale(2071)}" height="${ph}" fill="#e2e8f0" opacity="0.55"/>`;
  html += `<text x="${(xScale(2041)+xScale(2070))/2}" y="${pad.t+11}" text-anchor="middle" font-size="9.5" fill="#64748b" font-weight="700">Mid-Century</text>`;
  html += `<text x="${(xScale(2071)+xScale(2100))/2}" y="${pad.t+11}" text-anchor="middle" font-size="9.5" fill="#475569" font-weight="700">End-of-Century</text>`;

  // Grid lines
  yTicks.forEach(v => {
    const y = yScale(v);
    const isZero = Math.abs(v) < 1e-6;
    html += `<line x1="${pad.l}" x2="${W-pad.r}" y1="${y}" y2="${y}" stroke="${isZero ? "#64748b" : "#e2e8f0"}" stroke-width="${isZero ? 1.2 : 1}" stroke-dasharray="${isZero ? "" : "3,3"}"/>`;
    html += `<text x="${pad.l-7}" y="${y+3.5}" text-anchor="end" font-size="10.5" fill="#475569">${v > 0 ? "+"+v : v}${isTemp ? "°" : "%"}</text>`;
  });
  xTicks.forEach(yr => {
    const x = xScale(yr);
    html += `<text x="${x}" y="${H-10}" text-anchor="middle" font-size="10.5" fill="#475569">${yr}</text>`;
  });

  // 2014.5 divider
  const xSplit = xScale(2014.5);
  html += `<line x1="${xSplit}" x2="${xSplit}" y1="${pad.t}" y2="${pad.t+ph}" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.2"/>`;

  const pathOf = (ys, vs) => ys.map((y, i) => `${i===0?"M":"L"}${xScale(y).toFixed(1)},${yScale(vs[i]).toFixed(1)}`).join(" ");
  const bandOf = (ys, lo, hi) => {
    const top = ys.map((y, i) => `${i===0?"M":"L"}${xScale(y).toFixed(1)},${yScale(hi[i]).toFixed(1)}`).join(" ");
    const bot = [...ys].reverse().map((y, i) => `L${xScale(y).toFixed(1)},${yScale(lo[lo.length-1-i]).toFixed(1)}`).join(" ");
    return `${top} ${bot} Z`;
  };

  if (allMode) {
    DATA.region_order.forEach(rk => {
      const col = DATA.regions[rk].color;
      const h = DATA.timeseries[rk].historical;
      const f = DATA.timeseries[rk][sc];
      const ys = h.y.concat(f.y);
      const vs = h[isTemp ? "tm" : "pm"].concat(f[isTemp ? "tm" : "pm"]);
      html += `<path d="${pathOf(ys, vs)}" fill="none" stroke="${col}" stroke-width="2.1" opacity="0.92"/>`;
    });
  } else {
    const rk = state.tsRegion;
    const scList = [
      ["historical", "#334155", "rgba(51,65,85,0.14)"],
      ["ssp245", "#d97706", "rgba(217,119,6,0.16)"],
      ["ssp585", "#c84b31", "rgba(200,75,49,0.16)"],
    ];
    scList.forEach(([s, col, fill]) => {
      const d = DATA.timeseries[rk][s];
      html += `<path d="${bandOf(d.y, d[isTemp?"tlo":"plo"], d[isTemp?"thi":"phi"])}" fill="${fill}"/>`;
    });
    scList.forEach(([s, col]) => {
      const d = DATA.timeseries[rk][s];
      html += `<path d="${pathOf(d.y, d[isTemp?"tm":"pm"])}" fill="none" stroke="${col}" stroke-width="2.3"/>`;
    });
  }

  // Hover vertical guide & overlay
  html += `<line id="${svgId}-guide" x1="-10" x2="-10" y1="${pad.t}" y2="${pad.t+ph}" stroke="#0f172a" stroke-width="1" stroke-dasharray="3,2" opacity="0"/>`;
  html += `<rect id="${svgId}-hit" x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair"/>`;
  svg.innerHTML = html;

  const guide = document.getElementById(`${svgId}-guide`);
  const hit = document.getElementById(`${svgId}-hit`);
  hit.addEventListener("mousemove", evt => {
    const rect = svg.getBoundingClientRect();
    const svgX = ((evt.clientX - rect.left) / rect.width) * W;
    const yr = Math.max(1985, Math.min(2100, Math.round(1985 + ((svgX - pad.l) / pw) * (2100 - 1985))));
    const gx = xScale(yr);
    guide.setAttribute("x1", gx);
    guide.setAttribute("x2", gx);
    guide.setAttribute("opacity", "0.7");

    const unit = isTemp ? "°C" : "%";
    const dec = isTemp ? 2 : 1;
    let body = `<div class="tt-head">Year ${yr} (${yr <= 2014 ? "Historical" : allMode ? scenLabel(sc) : DATA.regions[state.tsRegion].short})</div>`;
    if (allMode) {
      DATA.region_order.forEach(rk => {
        const sKey = yr <= 2014 ? "historical" : sc;
        const d = DATA.timeseries[rk][sKey];
        const idx = d.y.indexOf(yr);
        if (idx >= 0) {
          const val = d[isTemp ? "tm" : "pm"][idx];
          body += `<div><span class="swatch" style="background:${DATA.regions[rk].color}"></span>${DATA.regions[rk].short}: <strong>${fmtSigned(val, dec, unit)}</strong></div>`;
        }
      });
    } else {
      const rk = state.tsRegion;
      const keys = yr <= 2014 ? [["historical", "Historical", "#94a3b8"]] : [["ssp245", "SSP2-4.5", "#fbbf24"], ["ssp585", "SSP5-8.5", "#f87171"]];
      keys.forEach(([sKey, lbl, col]) => {
        const d = DATA.timeseries[rk][sKey];
        const idx = d.y.indexOf(yr);
        if (idx >= 0) {
          const m = d[isTemp ? "tm" : "pm"][idx];
          const lo = d[isTemp ? "tlo" : "plo"][idx];
          const hi = d[isTemp ? "thi" : "phi"][idx];
          body += `<div><span class="swatch" style="background:${col}"></span>${lbl}: <strong>${fmtSigned(m, dec, unit)}</strong> <span style="color:#cbd5e1">(${fmtSigned(lo, dec)} to ${fmtSigned(hi, dec)})</span></div>`;
        }
      });
    }
    showTooltip(evt, body);
  });
  hit.addEventListener("mouseleave", () => {
    guide.setAttribute("opacity", "0");
    hideTooltip();
  });
}

function renderTrajectories() {
  const allMode = state.tsRegion === "all";
  const sc = state.scenario;
  document.getElementById("ts-temp-title").textContent = allMode
    ? `Temperature Anomaly — All ${DATA.region_order.length} Regions (${scenLabel(sc)})`
    : `Temperature Anomaly — ${DATA.regions[state.tsRegion].name}`;
  document.getElementById("ts-precip-title").textContent = allMode
    ? `Precipitation Change — All ${DATA.region_order.length} Regions (${scenLabel(sc)})`
    : `Precipitation Change — ${DATA.regions[state.tsRegion].name}`;

  drawTsChart("svg-ts-temp", "temp");
  drawTsChart("svg-ts-precip", "precip");

  const legHtml = allMode
    ? DATA.region_order.map(rk => `<span><i class="swatch" style="background:${DATA.regions[rk].color}"></i>${DATA.regions[rk].short}</span>`).join("")
    : `<span><i class="swatch" style="background:#334155"></i>Historical (1985–2014)</span>
       <span><i class="swatch" style="background:#d97706"></i>SSP2-4.5 (Moderate)</span>
       <span><i class="swatch" style="background:#c84b31"></i>SSP5-8.5 (High Emissions)</span>`;
  document.getElementById("ts-legend-temp").innerHTML = legHtml;
  document.getElementById("ts-legend-precip").innerHTML = legHtml;
}

/* ---------- Section 3: Latitude Gradient ---------- */
function renderLatitudeCharts() {
  const sc = state.scenario;
  document.getElementById("lat-badge").textContent = `End-of-Century (2071–2100) · ${scenLabel(sc)}`;
  const bands = ["0–25°", "25–45°", "45–60°", "60–80°"];

  function drawLatSvg(svgId, metric) {
    const svg = document.getElementById(svgId);
    const W = 540, H = 315;
    const pad = { l: 48, r: 16, t: 18, b: 40 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const isTemp = metric === "temp";

    const allVals = [];
    DATA.region_order.forEach(rk => {
      DATA.spatial[rk].lat_bands[sc].forEach(x => allVals.push(isTemp ? x.dt_mean : x.dp_mean));
    });
    const yMin = isTemp ? 0 : Math.min(-24, Math.floor(Math.min(...allVals) / 10) * 10 - 4);
    const yMax = isTemp ? Math.max(9, Math.ceil(Math.max(...allVals)) + 1) : Math.max(46, Math.ceil(Math.max(...allVals) / 10) * 10 + 4);
    const yScale = v => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;
    const yTicks = [];
    if (isTemp) {
      for (let v = 0; v <= yMax; v += 2) yTicks.push(v);
    } else {
      const pStep = (yMax - yMin) > 75 ? 20 : 10;
      for (let v = Math.ceil(yMin / pStep) * pStep; v <= yMax; v += pStep) yTicks.push(v);
    }

    let html = "";
    yTicks.forEach(v => {
      const y = yScale(v);
      const isZero = v === 0;
      html += `<line x1="${pad.l}" x2="${W-pad.r}" y1="${y}" y2="${y}" stroke="${isZero ? "#475569" : "#e2e8f0"}" stroke-width="${isZero ? 1.3 : 1}" stroke-dasharray="${isZero ? "" : "3,3"}"/>`;
      html += `<text x="${pad.l-7}" y="${y+3.5}" text-anchor="end" font-size="10.5" fill="#475569">${v > 0 ? "+"+v : v}${isTemp ? "°" : "%"}</text>`;
    });

    const grpW = pw / bands.length;
    bands.forEach((bLbl, bi) => {
      const gx = pad.l + bi * grpW;
      const present = DATA.region_order
        .map(rk => {
          const item = DATA.spatial[rk].lat_bands[sc].find(x => x.band === bLbl);
          return item ? { rk, item } : null;
        })
        .filter(Boolean);

      const gap = present.length > 6 ? 2 : 3;
      const barW = Math.min(20, (grpW - 14 - gap * Math.max(0, present.length - 1)) / Math.max(1, present.length));
      const totalW = barW * present.length + Math.max(0, present.length - 1) * gap;
      const startX = gx + (grpW - totalW) / 2;

      present.forEach((p, idx) => {
        const val = isTemp ? p.item.dt_mean : p.item.dp_mean;
        const x = startX + idx * (barW + gap);
        const y0 = yScale(0);
        const yv = yScale(val);
        const yTop = Math.min(y0, yv);
        const h = Math.max(1.5, Math.abs(yv - y0));
        const col = DATA.regions[p.rk].color;
        html += `<rect class="lat-bar" data-rk="${p.rk}" data-band="${p.item.hemi_band}" data-dt="${p.item.dt_mean}" data-dp="${p.item.dp_mean}" data-dry="${p.item.pct_drying}" x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${col}" opacity="0.9" style="cursor:pointer"/>`;
      });

      html += `<text x="${gx + grpW/2}" y="${H-14}" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">${bLbl}</text>`;
    });

    svg.innerHTML = html;
    svg.querySelectorAll(".lat-bar").forEach(el => {
      el.addEventListener("mousemove", evt => {
        const rk = el.dataset.rk;
        showTooltip(evt, `
          <div class="tt-head">${DATA.regions[rk].name} &middot; ${el.dataset.band}</div>
          <div>Warming (${sc.toUpperCase()}): <strong>${fmtSigned(parseFloat(el.dataset.dt), 2, "°C")}</strong></div>
          <div>Precip change: <strong>${fmtSigned(parseFloat(el.dataset.dp), 1, "%")}</strong></div>
          <div>Land area drying: <strong>${parseFloat(el.dataset.dry).toFixed(1)}%</strong></div>
        `);
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  drawLatSvg("svg-lat-temp", "temp");
  drawLatSvg("svg-lat-precip", "precip");
  document.getElementById("lat-legend").innerHTML = DATA.region_order
    .map(rk => `<span><i class="swatch" style="background:${DATA.regions[rk].color}"></i>${DATA.regions[rk].short}</span>`)
    .join("");
}

/* ---------- Section 4: Dryness & Wetting ---------- */
function renderDryness() {
  const sc = state.scenario;
  document.getElementById("dry-badge").textContent = `End-of-Century (2071–2100) · ${scenLabel(sc)}`;

  const orderByDry = [...DATA.region_order].sort(
    (a, b) => DATA.spatial[b].scenarios[sc].pct_dry_total - DATA.spatial[a].scenarios[sc].pct_dry_total
  );

  document.getElementById("dryness-stacks").innerHTML = orderByDry.map(rk => {
    const s = DATA.spatial[rk].scenarios[sc];
    const lbl = v => v >= 9 ? `${v.toFixed(0)}%` : "";
    return `
      <div class="stack-row">
        <div class="bar-name">${DATA.regions[rk].short}<span class="bar-sub">p05–p95: ${fmtSigned(s.dp_p05,0)}% to ${fmtSigned(s.dp_p95,0)}%</span></div>
        <div class="stack-bar" title="${DATA.regions[rk].name}: ${s.pct_dry_strong}% strong drying, ${s.pct_dry_mild}% mild drying, ${s.pct_wet_mod}% moderate wetting, ${s.pct_wet_strong}% strong wetting">
          <div class="stack-seg seg-dry-strong" style="width:${s.pct_dry_strong}%">${lbl(s.pct_dry_strong)}</div>
          <div class="stack-seg seg-dry-mild" style="width:${s.pct_dry_mild}%">${lbl(s.pct_dry_mild)}</div>
          <div class="stack-seg seg-wet-mod" style="width:${s.pct_wet_mod}%">${lbl(s.pct_wet_mod)}</div>
          <div class="stack-seg seg-wet-strong" style="width:${s.pct_wet_strong}%">${lbl(s.pct_wet_strong)}</div>
        </div>
        <div class="stack-stat">
          <strong>${s.pct_dry_total.toFixed(1)}%</strong> drying<br>
          <span>${s.pct_wet_strong.toFixed(1)}% &gt; +15% wet</span>
        </div>
      </div>
    `;
  }).join("");

  // Hotspot contrast cards (all 7 regions with drying vs. wetting sub-regional contrast)
  document.getElementById("hotspot-grid").innerHTML = ["south_america", "europe", "africa", "australia", "united_states", "north_america", "asia"].map(rk => {
    const hs = DATA.spatial[rk].hotspots[sc];
    return `
      <div class="hotspot-card">
        <h4>${DATA.regions[rk].name}: Internal Contrast</h4>
        <div class="contrast-pair">
          ${hs.map(h => `
            <div class="zone-chip ${h.kind}">
              <span class="zone-title">${h.zone}</span>
              <span class="zone-nums">
                ΔT <strong>${fmtSigned(h.dt_mean, 1, "°C")}</strong> &middot;
                ΔP <span class="${h.dp_mean < 0 ? "dry-em" : "wet-em"}">${fmtSigned(h.dp_mean, 1, "%")}</span> &middot;
                ${h.kind === "dry" ? `${h.pct_drying.toFixed(0)}% drying` : `${h.pct_wetting.toFixed(0)}% wetting`}
              </span>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  }).join("");
}

/* ---------- Section 5: Spatial Map Explorer ---------- */
function initMapPills() {
  const row = document.getElementById("map-region-pills");
  row.innerHTML = DATA.region_order.map(rk =>
    `<button class="pill ${rk === state.mapRegion ? "active" : ""}" data-mapreg="${rk}">${DATA.regions[rk].short}</button>`
  ).join("");
  row.querySelectorAll(".pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.mapRegion = btn.dataset.mapreg;
      row.querySelectorAll(".pill").forEach(b => b.classList.toggle("active", b === btn));
      renderMapExplorer();
    });
  });
}

function renderMapExplorer() {
  const rk = state.mapRegion;
  const meta = DATA.regions[rk];
  const base = DATA.baselines[rk];
  const s245 = DATA.summaries[rk].end.ssp245;
  const s585 = DATA.summaries[rk].end.ssp585;
  const sp5 = DATA.spatial[rk].scenarios.ssp585;

  document.getElementById("map-img").src = meta.map_file;
  document.getElementById("map-img").alt = `${meta.name} CMIP6 spatial projections map`;
  document.getElementById("map-open-link").href = meta.map_file;

  document.getElementById("map-sidebar").innerHTML = `
    <h3>${meta.name}</h3>
    <div class="regime-pill">${meta.regime}</div>
    <div class="mini-stats">
      <div class="mini-stat">
        <span>2071–2100 ΔTemp (SSP2-4.5 / 5-8.5)</span>
        <strong>${fmtSigned(s245.tas_mean, 2, "°C")} / ${fmtSigned(s585.tas_mean, 2, "°C")}</strong>
      </div>
      <div class="mini-stat">
        <span>2071–2100 ΔPrecip (SSP2-4.5 / 5-8.5)</span>
        <strong>${fmtSigned(s245.pr_mean, 1, "%")} / ${fmtSigned(s585.pr_mean, 1, "%")}</strong>
      </div>
      <div class="mini-stat">
        <span>Annual Temp: Baseline → SSP5-8.5</span>
        <strong>${base.tas_c.toFixed(1)}°C → ${s585.abs_tas.toFixed(1)}°C</strong>
      </div>
      <div class="mini-stat">
        <span>Land Drying Share (SSP5-8.5)</span>
        <strong>${sp5.pct_dry_total.toFixed(1)}% (p05: ${fmtSigned(sp5.dp_p05, 1, "%")})</strong>
      </div>
    </div>
    <ul class="takeaway-list">
      ${meta.takeaways.map(t => `<li>${t}</li>`).join("")}
    </ul>
  `;
}

/* ---------- Section 6: Full Data Table ---------- */
function renderFullTable() {
  const tbody = document.querySelector("#full-table tbody");
  const rows = [];
  DATA.region_order.forEach(rk => {
    ["ssp245", "ssp585"].forEach(sc => {
      ["mid", "end"].forEach(pk => {
        const s = DATA.summaries[rk][pk][sc];
        const dry = DATA.spatial[rk].scenarios[sc].pct_dry_total;
        rows.push(`
          <tr>
            <td><a href="#per-model" class="region-link" data-modal-region="${rk}" data-modal-scenario="${sc}" data-modal-period="${pk}" title="Click for per-model 30-year breakdown"><strong>${DATA.regions[rk].name}</strong><span class="link-hint">↗</span></a></td>
            <td><span class="tag-scen ${sc === "ssp245" ? "tag-245" : "tag-585"}">${sc === "ssp245" ? "SSP2-4.5" : "SSP5-8.5"}</span></td>
            <td>${pk === "mid" ? "2041–2070" : "2071–2100"}</td>
            <td><strong>${fmtSigned(s.tas_mean, 2, "°C")}</strong></td>
            <td>${fmtSigned(s.tas_min, 2)} to ${fmtSigned(s.tas_max, 2)}</td>
            <td>${s.abs_tas.toFixed(2)}°C</td>
            <td><strong>${fmtSigned(s.pr_mean, 1, "%")}</strong></td>
            <td>${fmtSigned(s.pr_min, 1)} to ${fmtSigned(s.pr_max, 1)}</td>
            <td>${s.abs_pr.toFixed(2)}</td>
            <td>${pk === "end" ? `<strong>${dry.toFixed(1)}%</strong>` : "—"}</td>
          </tr>
        `);
      });
    });
  });
  tbody.innerHTML = rows.join("");
}

/* ---------- Per-Model Breakdown Modal ---------- */
const modalState = { region: "united_states", scenario: "ssp585", period: "end" };
const modalEl = document.getElementById("model-modal");

function renderModal() {
  const rk = modalState.region;
  const sc = modalState.scenario;
  const pk = modalState.period;
  const meta = DATA.regions[rk];
  const rows = [...DATA.per_model[rk][pk][sc]].sort((a, b) => a.tas_anom - b.tas_anom);
  const sum = DATA.summaries[rk][pk][sc];
  const base = DATA.baselines[rk];

  document.getElementById("modal-title").textContent = `${meta.name} — Per-Model Breakdown`;
  document.getElementById("modal-subtitle").textContent =
    `30-year average (${periodLabel(pk)}) under ${scenLabel(sc)} vs. each model's 1985–2014 baseline.`;

  document.querySelectorAll("[data-m-scenario]").forEach(b => b.classList.toggle("active", b.dataset.mScenario === sc));
  document.querySelectorAll("[data-m-period]").forEach(b => b.classList.toggle("active", b.dataset.mPeriod === pk));

  const minT = Math.min(...rows.map(r => r.tas_anom));
  const maxT = Math.max(...rows.map(r => r.tas_anom));
  const minP = Math.min(...rows.map(r => r.pr_pct));
  const maxP = Math.max(...rows.map(r => r.pr_pct));

  const bodyRows = rows.map(r => {
    const tBadge = r.tas_anom === minT ? `<span class="whisker-tag whisker-min">Min</span>`
      : r.tas_anom === maxT ? `<span class="whisker-tag whisker-max">Max</span>` : "";
    const pBadge = r.pr_pct === minP ? `<span class="whisker-tag whisker-min">Min</span>`
      : r.pr_pct === maxP ? `<span class="whisker-tag whisker-max">Max</span>` : "";
    const pCol = r.pr_pct < 0 ? "#9a3412" : "#0369a1";
    return `
      <tr>
        <td><strong>${r.model}</strong><span class="bar-sub">${r.inst}</span></td>
        <td>${r.base_tas.toFixed(2)}°C</td>
        <td>${r.abs_tas.toFixed(2)}°C</td>
        <td><strong style="color:${sc === "ssp245" ? "#b45309" : "#b91c1c"}">${fmtSigned(r.tas_anom, 2, "°C")}</strong>${tBadge}</td>
        <td>${r.base_pr.toFixed(2)}</td>
        <td><strong style="color:${pCol}">${fmtSigned(r.pr_pct, 1, "%")}</strong>${pBadge}</td>
      </tr>
    `;
  }).join("");

  const meanRow = `
    <tr class="modal-summary-row">
      <td>5-Model Ensemble Mean</td>
      <td>${base.tas_c.toFixed(2)}°C</td>
      <td>${sum.abs_tas.toFixed(2)}°C</td>
      <td>${fmtSigned(sum.tas_mean, 2, "°C")}</td>
      <td>${base.pr_mm_day.toFixed(2)}</td>
      <td>${fmtSigned(sum.pr_mean, 1, "%")}</td>
    </tr>
  `;
  document.getElementById("modal-tbody").innerHTML = bodyRows + meanRow;
}

function openModelModal(rk, sc, pk) {
  modalState.region = rk;
  modalState.scenario = sc || state.scenario;
  modalState.period = pk || state.period;
  renderModal();
  modalEl.classList.add("open");
}

function closeModelModal() {
  modalEl.classList.remove("open");
}

document.addEventListener("click", evt => {
  const link = evt.target.closest("a.region-link");
  if (link) {
    evt.preventDefault();
    openModelModal(link.dataset.modalRegion, link.dataset.modalScenario, link.dataset.modalPeriod);
  }
});
document.getElementById("modal-close").addEventListener("click", closeModelModal);
modalEl.addEventListener("click", evt => { if (evt.target === modalEl) closeModelModal(); });
document.addEventListener("keydown", evt => { if (evt.key === "Escape") closeModelModal(); });

document.querySelectorAll("[data-m-scenario]").forEach(btn => {
  btn.addEventListener("click", () => { modalState.scenario = btn.dataset.mScenario; renderModal(); });
});
document.querySelectorAll("[data-m-period]").forEach(btn => {
  btn.addEventListener("click", () => { modalState.period = btn.dataset.mPeriod; renderModal(); });
});
document.getElementById("modal-jump-ts").addEventListener("click", () => {
  state.tsRegion = modalState.region;
  document.querySelectorAll("#ts-region-pills .pill").forEach(b => b.classList.toggle("active", b.dataset.tsreg === state.tsRegion));
  renderTrajectories();
  closeModelModal();
  document.getElementById("trajectories").scrollIntoView({ behavior: "smooth" });
});
document.getElementById("modal-jump-map").addEventListener("click", () => {
  state.mapRegion = modalState.region;
  document.querySelectorAll("#map-region-pills .pill").forEach(b => b.classList.toggle("active", b.dataset.mapreg === state.mapRegion));
  renderMapExplorer();
  closeModelModal();
  document.getElementById("maps").scrollIntoView({ behavior: "smooth" });
});

function initRefFilters() {
  const row = document.getElementById("ref-filter-pills");
  const items = document.querySelectorAll("#ref-list .ref-item");
  row.querySelectorAll(".pill").forEach(btn => {
    btn.addEventListener("click", () => {
      const cat = btn.dataset.refcat;
      row.querySelectorAll(".pill").forEach(b => b.classList.toggle("active", b === btn));
      items.forEach(el => {
        el.style.display = (cat === "all" || el.dataset.cat === cat) ? "flex" : "none";
      });
    });
  });
}

function renderAllReactive() {
  renderOverview();
  renderTrajectories();
  renderLatitudeCharts();
  renderDryness();
}

initTsPills();
initMapPills();
initRefFilters();
renderMapExplorer();
renderFullTable();
renderAllReactive();
</script>
</body>
</html>
"""


def sync_docs_dir(html: str) -> None:
    """Export a clean, self-contained GitHub Pages folder under future_climate_projections/docs/."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    asset_names = [
        "01_regional_temp_and_precip_trajectories.png",
        "02_mid_and_end_century_comparison.png",
        "cmip6_regional_projections_timeseries.csv",
        "cmip6_regional_summary_2041_2100.csv",
        "cmip6_regional_dryness_and_latitude_stats.csv",
    ] + [REGION_META[rk]["map_file"] for rk in REGION_ORDER]

    for name in asset_names:
        src = OUT_DIR / name
        if src.exists():
            shutil.copy2(src, DOCS_DIR / name)
        else:
            raise FileNotFoundError(f"Expected output asset missing for docs/ export: {src}")


def main() -> None:
    ts_df = pd.read_csv(OUT_DIR / "cmip6_regional_projections_timeseries.csv")
    sum_df = pd.read_csv(OUT_DIR / "cmip6_regional_summary_2041_2100.csv")

    spatial_summary, dry_lat_df = compute_spatial_metrics()
    dry_csv = OUT_DIR / "cmip6_regional_dryness_and_latitude_stats.csv"
    dry_lat_df.to_csv(dry_csv, index=False)

    payload = build_payload(ts_df, sum_df, spatial_summary)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")))

    report_path = OUT_DIR / "climate_projections_report.html"
    report_path.write_text(html, encoding="utf-8")
    sync_docs_dir(html)

    print(f"Wrote dryness & latitude CSV: {dry_csv} ({len(dry_lat_df)} rows)")
    print(f"Wrote interactive HTML report: {report_path} ({report_path.stat().st_size:,} bytes)")
    print(f"Synced GitHub Pages folder: {DOCS_DIR} ({len(list(DOCS_DIR.iterdir()))} files)")


if __name__ == "__main__":
    main()
