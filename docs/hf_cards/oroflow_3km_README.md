---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-to-image
datasets:
  - Divi19/oroflow-era5-hrrr-3km
tags:
  - weather
  - weather-forecasting
  - forecasting
  - climate
  - meteorology
  - downscaling
  - super-resolution
  - corrdiff
  - rectified-flow
  - diffusion
  - physics-ml
  - earth-observation
  - earth2
  - geospatial
  - noaa
  - hrrr
  - era5
---

# OroFlow-3km (`73.3M`)

**Lightweight Pure-PyTorch CorrDiff Alternative — Terrain-Aware Residual Rectified Flow for 25 km ERA5 → 3 km HRRR Weather Downscaling**

[![Live ZeroGPU Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-ZeroGPU%20Space-blue)](https://huggingface.co/spaces/Divi19/OroFlow-3km)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Divi19/Oro_Flow/blob/main/notebooks/oroflow_3km_quickstart.ipynb)
[![PyPI](https://img.shields.io/pypi/v/oroflow?color=blue)](https://pypi.org/project/oroflow/)
[![5-Year Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-oroflow--era5--hrrr--3km-yellow)](https://huggingface.co/datasets/Divi19/oroflow-era5-hrrr-3km)
[![Code: GitHub](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/Divi19/Oro_Flow)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](https://github.com/Divi19/Oro_Flow/blob/main/LICENSE)

**OroFlow-3km** is a lightweight (**73.3M total parameters**), Apache-2.0 generative weather downscaling pipeline that turns blurry **25 km global weather forecasts** (ERA5 / ECMWF IFS) + a **3 km mountain & coastline map** into sharp **3 km local weather** (`T2m`, `U10`, `V10`, and composite storm radar `REFC`) — plus calibrated 16-scenario uncertainty ensembles — in **4 to 8 ODE steps**.

This repository bundles the complete two-stage pipeline in one place:
- `stage1/` — `Stage1CNextUNet` (`28.4M` params): fast 1-step terrain-aware conditional mean predictor
- `stage2/` — `Stage2EDM2RFUNet` (`44.9M` params): 4–8 step Residual Rectified Flow detail & scenario generator
- `residual_stats.json` — exact Stage-1 → Stage-2 residual normalization statistics

---

## Why OroFlow-3km Exists

Global weather models (ERA5, ECMWF IFS, GraphCast, GenCast, AIFS) run at ~25 km resolution, smoothing mountains, coastlines, and thunderstorm cells into coarse averages.

Until now, open-weight **25 km ERA5 → 3 km US HRRR** downscaling on Hugging Face has effectively been a single-option space dominated by enterprise-scale foundation models (`nvidia/corrdiff-era5-hrrr`, 678M parameters) that predict 99 full-US atmospheric levels simultaneously, require **10+ GB VRAM**, depend on custom `natten` CUDA builds, and take **~2.6 seconds per 256×256 tile** on an A100.

**OroFlow-3km fills that practical gap for researchers, weather apps, and consumer/edge GPUs:**
- **9.2× smaller (`73.3M` vs. `678M`)** and **~5× lower VRAM (`~2 GB` vs. `10.4 GB`)** — runs on a free Colab T4 or consumer RTX GPU.
- **33×–64× faster per 256×256 tile** than 678M CorrDiff on the same A100 (`41–80 ms` vs. `2,609 ms`), and **4.3×–8.5× faster** than matched-budget 35-step diffusion (`CorrDiff-EDM`).
- **100% pure PyTorch** — zero custom CUDA extensions, Apache-2.0 licensed.
- **Zero-shot terrain generalization** — trained on 3 US regimes (Rockies, Gulf Coast, Midwest) and validated on an unseen mountain range (**Cascades**), cutting temperature error by **31%** with **0.99** spread-skill calibration. Supports seamless full-CONUS tiled inference via built-in MultiDiffusion.

---

## Visual Examples (Unseen 2025 Weather)

Side-by-side comparisons on brand-new 2025 weather (including the unseen Cascades mountains and severe convective storms):

![Rockies 2m Temperature (Unseen 2025)](assets/map_rockies_t2m.png)
![Zero-Shot Unseen Cascades 2m Temperature (Unseen 2025)](assets/map_cascades_t2m_zeroshot.png)
![Severe Storm #1 Radar Reflectivity (Unseen 2025)](assets/map_storm1_refc.png)
![Severe Storm #2 Radar Reflectivity (Unseen 2025)](assets/map_storm2_refc.png)

---

## Benchmark Results (Unseen 2025 NOAA HRRRv4)

Evaluated on strictly unseen 2025 NOAA HRRRv4 ground truth (`256×256` tiles at 3 km = 768 km × 768 km, `M=16` ensemble scenarios).

### Unified 5-Model Comparison

| Model | Params | VRAM | Speed / Tile (**Lower = Better**) | In-Domain T2m RMSE (**Lower = Better**) | In-Domain T2m CRPS (**Lower = Better**) | Unseen Cascades T2m RMSE (**Lower = Better**) | Unseen Cascades T2m CRPS (**Lower = Better**) | Calibration / SSR (**1.00 = Ideal**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ERA5 Bilinear (25 km input)** | 0M | — | 0.5 ms (A100) | 1.72 °C | 1.31 °C | 2.41 °C | 1.84 °C | — |
| **NVIDIA `corrdiff-era5-hrrr`** *(99 vars)*¹ | 678M | 10.4 GB | 2,609 ms (A100) | 2.49 °C | 1.31 °C | 3.03 °C | 1.89 °C | — |
| **CorrDiff-EDM (7 steps, fast)**² | 73.3M | ~2 GB | 493 ms (T4) | 2.01 °C *(collapses)* | 1.07 °C | 2.33 °C | 1.22 °C | 1.72 |
| **CorrDiff-EDM (35 steps, std)**² | 73.3M | ~2 GB | 2,729 ms (T4) | 1.52 °C | 0.82 °C | 1.76 °C | 1.00 °C | 0.77 |
| **OroFlow Stage-1** *(1-step mean)* | **28.4M** | **<1 GB** | **16–29 ms (A100)** | **1.27 °C** | 0.98 °C | 1.75 °C | 1.35 °C | — |
| **OroFlow-3km (4 steps, Euler)** | **73.3M** | **~2 GB** | **41 ms (A100)** / ~320 ms (T4) | **1.30 °C** | **0.72 °C** | **1.66 °C** *(−31%)* | **0.94 °C** | 0.78 |
| **OroFlow-3km (8 steps, Midpoint)** | **73.3M** | **~2 GB** | **80 ms (A100)** / ~630 ms (T4) | **1.31 °C** | **0.71 °C** | **1.68 °C** | **0.91 °C** | **0.99–1.05** |

*Benchmark notes:*
- *¹ `nvidia/corrdiff-era5-hrrr` (distilled BF16, 256×256 regional view, `M=4`) was benchmarked on the same A100 across 12 seasonal 2025 timestamps. On those exact 12 timestamps, OroFlow-3km (4 steps) achieves **1.34 °C RMSE / 0.76 °C CRPS** and **1.28 m/s (2.87 mph) U10 RMSE** in **40.4 ms** (**64× faster**). NVIDIA's model predicts 99 full-CONUS variables simultaneously.*
- *² `CorrDiff-EDM` is our controlled matched-budget diffusion baseline trained on the exact same 73.3M backbone and dataset; standard diffusion collapses at 7 steps while Rectified Flow stays sharp and calibrated in 4–8 steps.*

### Top 24 Severe Storms (Unseen 2025)

| Model | Speed (A100) | T2m RMSE (**↓**) | T2m CRPS (**↓**) | Calibration (**~1.00**) | Radar Spectral Blur LSD (**↓**) | Neighborhood Storm Skill FSS@20dBZ (**↑**) |
|---|---:|---:|---:|---:|---:|---:|
| ERA5 Bilinear (25 km) | 0.8 ms | 1.60 °C | 1.25 °C | — | 132.3 | 0.0% |
| OroFlow Stage-1 (1 step) | 50.2 ms | **1.49 °C** | 1.15 °C | — | 28.3 *(blurry)* | **61.4%** |
| **OroFlow-3km (4 steps)** | **41.1 ms** | 1.50 °C | 0.86 °C | 0.68 | **2.24** *(12× sharper)* | 59.1% |
| **OroFlow-3km (8 steps)** | **79.7 ms** | 1.50 °C | **0.83 °C** | **0.90** | **3.34** | **61.0%** |

---

## Inputs, Outputs & Training Details

| Tensor | Shape | Channels |
|---|---|---|
| `era5` *(input)* | `(B, 13, 256, 256)` | Bilinearly upsampled 25 km ERA5: `T2m`, `Td2m`, `U10`, `V10`, surface pressure, MSLP, total column water vapor, plus upper-air temperature, geopotential, and winds |
| `static_hr` *(input)* | `(B, 9, 256, 256)` | Location-blind 3 km physics: elevation, sub-grid elevation anomaly (`Δz`), X/Y terrain gradients, ruggedness, land-sea mask, and 3 local solar geometry channels |
| `output` *(prediction)* | `(M, 4, 256, 256)` | 3 km surface weather: **`T2m`** (K), **`U10`** (m/s), **`V10`** (m/s), and composite storm radar **`REFC`** (dBZ, `log1p`-normalized during training) |

- **Strict Temporal Split:** Trained on `2021–2023` (36 monthly shards, 13,113 tiles across Rockies, Gulf Coast, and Midwest), validated on `2024`, and strictly tested on unseen `2025` weather + unseen Cascades mountains.
- **Training Recipe:** Pure-PyTorch BF16 training on NVIDIA A100 (`B=32` effective batch size), storm-stratified sampling (top-10% storm tiles oversampled to 28%), EDM2 adaptive log-variance weighting, 95th-percentile extreme-tail weighting, `t²`-weighted high-frequency rFFT spectral loss, and post-hoc power-function EMA (`sigma_rel = 0.05`).

---

## Quickstart (Single Repo, Pure PyTorch)

```bash
pip install oroflow
```

```python
import json
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from oroflow.data.normalization import ChannelNormalizer
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.models.sampler import sample_rectified_flow
from oroflow.training.stage2_trainer import ResidualNormalizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_dir = Path(snapshot_download("Divi19/oroflow-3km", allow_patterns=["config.json", "stage1/*", "stage2/*", "residual_stats.json"]))
stage1 = Stage1CNextUNet.from_pretrained(model_dir / "stage1").to(device).eval()
stage2 = Stage2EDM2RFUNet.from_pretrained(model_dir / "stage2").to(device).eval()
res_norm = ResidualNormalizer.from_json(model_dir / "residual_stats.json")

# Load dataset target normalizer to convert back to physical K, m/s, and dBZ
stats_path = hf_hub_download("Divi19/oroflow-era5-hrrr-3km", "norm_stats.json", repo_type="dataset")
target_norm = ChannelNormalizer.from_dict(json.loads(Path(stats_path).read_text())["target"])

# era5: (1, 13, 256, 256) normalized ERA5; static_hr: (1, 9, 256, 256) terrain + solar
M = 16
with torch.inference_mode():
    mu_hat = stage1(era5, static_hr)
    r_unit = sample_rectified_flow(
        stage2,
        mu_hat.expand(M, -1, -1, -1),
        era5.expand(M, -1, -1, -1),
        static_hr.expand(M, -1, -1, -1),
        num_steps=4,        # "euler" = 4 NFE (41 ms) | "midpoint" = 8 NFE (80 ms, best calibrated)
        method="midpoint",
    )
    ensemble_norm = mu_hat + res_norm.denormalize(r_unit)  # (16, 4, 256, 256)

# Physical units: [T2m (K), U10 (m/s), V10 (m/s), REFC (dBZ)]
ensemble_phys = target_norm.inverse_transform(ensemble_norm.cpu().numpy())
t2m_celsius = ensemble_phys[:, 0] - 273.15
```

---

## Interactive Demo, Dataset & Code

- **Live ZeroGPU Demo Space:** [`Divi19/OroFlow-3km`](https://huggingface.co/spaces/Divi19/OroFlow-3km) *(run live 25 km → 3 km inference on unseen 2025 weather in your browser)*
- **Paired 5-Year Dataset (2021–2025):** [`Divi19/oroflow-era5-hrrr-3km`](https://huggingface.co/datasets/Divi19/oroflow-era5-hrrr-3km)
- **Source Code:** [github.com/Divi19/Oro_Flow](https://github.com/Divi19/Oro_Flow)

## Limitations & Responsible Use

- Predicts 4 surface variables (`T2m`, `U10`, `V10`, `REFC`) rather than full 3D upper-atmosphere profiles.
- On severe storms, neighborhood placement (`FSS@20dBZ = 61.0%`) and radar texture (`LSD = 2.24`) are strong, while pixel-exact 30 dBZ core overlap (`CSI@30dBZ = 17.0%`) reflects the physical unpredictability of exact 3 km thunderstorm cell locations from coarse 25 km inputs.
- Not a replacement for official NOAA / NWS life-safety weather warnings.

## Citation

```bibtex
@misc{ranjan2026oroflow,
  author       = {Divieleisch Ranjan},
  title        = {OroFlow-3km: Terrain-Aware Residual Rectified Flow for 25 km to 3 km Weather Downscaling},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Divi19/oroflow-3km}}
}
```

## License

Apache-2.0.
