# OroFlow

**Terrain-Aware Residual Rectified Flow for 25 km → 3 km Weather Downscaling**

OroFlow is a lightweight (~100M parameter), pure-PyTorch, Apache-2.0 generative weather downscaler that maps coarse 25 km global weather fields (ERA5 / ECMWF IFS) + 3 km topography (elevation, terrain gradients, land-sea mask) to sharp 3 km local weather (`T2m`, `U10`, `V10`, `REFC`) in **4–8 ODE steps**.

## Highlights
- **Fast Generative Sampling:** Two-stage Reynolds decomposition (ConvNeXt-UNet mean predictor + Magnitude-Preserving Rectified Flow residual generator) delivering 16-member probabilistic ensembles in 7–8 NFE.
- **Zero-Shot Terrain Generalization:** Strictly location-blind physical conditioning (sub-grid elevation anomaly, slopes, ruggedness, land-sea mask, local solar zenith angle) evaluated on a held-out mountainous region (Pacific Northwest / Cascades).
- **Standardized Benchmarks:** Evaluated on identical 2025 HRRRv4 test splits against ERA5 Bilinear, Deterministic UNet, Matched-Budget CorrDiff-EDM Diffusion, and NVIDIA's published `nvidia/corrdiff-era5-hrrr` checkpoint using `weatherbenchX` and `pysteps` metrics.

## License
Apache-2.0 (model & code). Underlying datasets: ARCO-ERA5 (CC-BY-4.0), NOAA HRRRv4 (Public Domain).
