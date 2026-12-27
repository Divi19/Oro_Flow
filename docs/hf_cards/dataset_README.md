---
license: cc-by-4.0
task_categories:
  - image-to-image
tags:
  - weather
  - weather-forecasting
  - climate
  - meteorology
  - downscaling
  - super-resolution
  - era5
  - hrrr
  - noaa
  - corrdiff
  - geospatial
  - earth-observation
  - physics-ml
size_categories:
  - 10K<n<100K
configs:
  - config_name: preview_2025
    default: true
    data_files:
      - split: test
        path: preview/samples.parquet
---

# OroFlow-ERA5-HRRR-3km: 5-Year Paired Weather Downscaling Dataset (2021–2025)

A clean, pre-aligned, local-SSD-ready 5-year benchmark dataset pairing **25 km ARCO-ERA5** global reanalysis inputs with **3 km NOAA HRRRv4** ground truth and **3 km terrain/topography** across 4 distinct US weather regimes.

Built for fast, reproducible training and zero-shot terrain evaluation of weather downscaling models — including **[OroFlow-3km (`Divi19/oroflow-3km`)](https://huggingface.co/Divi19/oroflow-3km)** and its **[Live ZeroGPU Demo Space](https://huggingface.co/spaces/Divi19/OroFlow-3km)**.

---

## Dataset Summary

- **Time Span:** 5 full years (`2021–2025`, 6-hourly synoptic timestamps: 00/06/12/18 UTC).
- **Completeness:** **60 / 60 monthly `.npz` shards** (**99.82%** coverage; only 13 NOAA HRRR archive outage hours skipped out of 7,304 timestamps).
- **Strict Temporal Split:**
  - `train/` — **2021–2023** (36 monthly shards, 13,113 training tiles across 3 train regimes)
  - `val/` — **2024** (12 monthly shards)
  - `test/` — **2025** (12 monthly shards — strictly unseen future weather)
- **4 US Regions (`256×256` HRRR 3 km grid = `768 km × 768 km` each):**
  - `rockies` *(train + eval)* — steep alpine orography & mountain-valley temperature inversions
  - `gulf_coast` *(train + eval)* — coastline, sea-breeze convergence, and tropical/convective moisture
  - `midwest` *(train + eval)* — severe convective storms, squall lines, and synoptic fronts
  - `cascades` *(**held-out zero-shot eval ONLY**)* — unseen Pacific Northwest coastal-to-alpine mountain range never used during training

---

## Files & Tensor Schema

| File / Folder | Contents |
|---|---|
| `train/train_YYYY_MM.npz`, `val/val_YYYY_MM.npz`, `test/test_YYYY_MM.npz` | `timestamps_unix` `(T,)`, `{region}_era5` `(T, 13, 256, 256)` FP16, `{region}_hrrr` `(T, 4, 256, 256)` FP16 |
| `static_terrain.npz` | Per-region 3 km topography `(6, 256, 256)` `[elevation, delta_z, grad_x, grad_y, ruggedness, land_mask]` + `lats` / `lons` |
| `norm_stats.json` | Train-split-only (2021–2023) per-channel normalization statistics (`log1p` applied to radar `REFC`) |
| `manifest.json` | Shard inventory, timestamp counts, and SHA/metadata |
| `benchmark_2025/` | Verified 2025 benchmark JSONs (`nvidia_corrdiff_678m_2025.json`, `benchmark_2025_full_year.json`) + side-by-side 6-panel weather maps |

### Channels
- **ERA5 Inputs (`13` channels, upsampled to 3 km grid):** 2m temperature, 2m dewpoint, 10m U/V wind, surface pressure, MSLP, total column water vapor, plus upper-air temperature, geopotential, and winds.
- **HRRR Targets (`4` channels at 3 km):**
  - `0`: `T2m` — 2-meter temperature (K)
  - `1`: `U10` — 10-meter zonal wind (m/s)
  - `2`: `V10` — 10-meter meridional wind (m/s)
  - `3`: `REFC` — Composite radar reflectivity (dBZ)

---

## Visual Benchmark Maps (Unseen 2025 Weather)

Side-by-side 6-panel comparisons from `benchmark_2025/` showing coarse 25 km ERA5 vs. Stage-1 Mean vs. 35-step Diffusion vs. OroFlow Rectified Flow vs. 3 km HRRR Ground Truth:

![Rockies 2m Temperature (Unseen 2025)](benchmark_2025/map_rockies_t2m.png)
![Zero-Shot Unseen Cascades 2m Temperature (Unseen 2025)](benchmark_2025/map_cascades_t2m_zeroshot.png)
![Severe Storm #1 Radar Reflectivity (Unseen 2025)](benchmark_2025/map_storm1_refc.png)
![Severe Storm #2 Radar Reflectivity (Unseen 2025)](benchmark_2025/map_storm2_refc.png)

---

## Licensing & Attribution

- **Dataset Curation & Scripts:** CC-BY-4.0 (derived from ARCO-ERA5 and NOAA HRRRv4).
- **ARCO-ERA5:** Generated using Copernicus Climate Change Service information (ECMWF / Google Cloud ARCO-ERA5, CC-BY-4.0).
- **NOAA HRRRv4:** U.S. National Oceanic and Atmospheric Administration High-Resolution Rapid Refresh archive (Public Domain).
