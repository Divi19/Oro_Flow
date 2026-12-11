---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-to-image
datasets:
  - Divi19/oroflow-era5-hrrr-3km
tags:
  - weather
  - climate
  - downscaling
  - super-resolution
  - rectified-flow
  - physics-ml
  - earth-observation
  - hrrr
  - era5
---

# OroFlow Stage-2: Terrain-Aware Residual Rectified Flow (`44.9M` / `73.3M` total)

**Fast, Pure-PyTorch 25 km → 3 km Generative Weather Downscaling in 4–8 ODE Steps**

`Divi19/oroflow-stage2-rf` is the generative residual Rectified Flow network of **OroFlow**, paired with the Stage-1 conditional mean predictor [`Divi19/oroflow-stage1-cnext`](https://huggingface.co/Divi19/oroflow-stage1-cnext) (`28.4M` params, **`73.3M` total**).

Given a coarse **25 km global weather field** (ERA5 / ECMWF IFS) and a **3 km local terrain & solar map**, OroFlow generates sharp **3 km surface weather fields** (`T2m`, `U10`, `V10`, and composite storm radar `REFC`) plus **calibrated 16-member probabilistic ensembles** in **41–80 ms per member on an A100** (~320–630 ms on a free T4) using **~2 GB VRAM**.

---

## Why OroFlow Exists

Open-weight **25 km ERA5 → 3 km US HRRR** weather downscaling has until now been limited to enterprise-scale foundation models (`nvidia/corrdiff-era5-hrrr`, 678M parameters) that predict 99 full-CONUS atmospheric levels simultaneously, require **10+ GB VRAM**, rely on custom `natten` CUDA builds, and take **~2.6 seconds per 256×256 tile** even on an A100.

OroFlow fills the practical gap for researchers, weather applications, and consumer/edge GPUs:
- **9.2× smaller (`73.3M` vs. `678M`)** and **~5× lower VRAM (`~2 GB` vs. `10.4 GB`)**.
- **33×–64× faster per 256×256 tile** than 678M CorrDiff on the same A100 (`41–80 ms` vs. `2,609 ms`), and **4.3×–8.5× faster** than matched-budget 35-step diffusion (`CorrDiff-EDM`).
- **100% pure PyTorch** — zero custom CUDA extensions, Apache-2.0 licensed.
- **Location-blind terrain physics** — trained on 3 US regimes (Rockies, Gulf Coast, Midwest) and validated zero-shot on an unseen mountain range (**Cascades**), cutting temperature error by **31%** with **0.99** spread-skill calibration. Supports seamless full-CONUS tiled inference via built-in MultiDiffusion.

---

## Benchmark Results (Unseen 2025 NOAA HRRRv4)

Evaluated on brand-new 2025 weather (`256×256` tiles at 3 km = 768 km × 768 km, `M=16` ensemble members).

### Unified 5-Model Comparison

| Model | Params | VRAM | Speed / Tile (**Lower = Better**) | In-Domain T2m RMSE (**Lower = Better**) | In-Domain T2m CRPS (**Lower = Better**) | Unseen Cascades T2m RMSE (**Lower = Better**) | Unseen Cascades T2m CRPS (**Lower = Better**) | Calibration / SSR (**1.00 = Ideal**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ERA5 Bilinear (25 km input)** | 0M | — | 0.5 ms (A100) | 1.72 °C | 1.31 °C | 2.41 °C | 1.84 °C | — |
| **NVIDIA `corrdiff-era5-hrrr`** *(99 vars)*¹ | 678M | 10.4 GB | 2,609 ms (A100) | 2.49 °C | 1.31 °C | 3.03 °C | 1.89 °C | — |
| **CorrDiff-EDM (7 steps, fast)**² | 73.3M | ~2 GB | 493 ms (T4) | 2.01 °C *(collapses)* | 1.07 °C | 2.33 °C | 1.22 °C | 1.72 |
| **CorrDiff-EDM (35 steps, std)**² | 73.3M | ~2 GB | 2,729 ms (T4) | 1.52 °C | 0.82 °C | 1.76 °C | 1.00 °C | 0.77 |
| **OroFlow Stage-1 v2** *(1-step mean)* | **28.4M** | **<1 GB** | **16–29 ms (A100)** | **1.27 °C** | 0.98 °C | 1.75 °C | 1.35 °C | — |
| **OroFlow RF v2 (4 steps, Euler)** | **73.3M** | **~2 GB** | **41 ms (A100)** / ~320 ms (T4) | **1.30 °C** | **0.72 °C** | **1.66 °C** *(−31%)* | **0.94 °C** | 0.78 |
| **OroFlow RF v2 (8 steps, Midpoint)** | **73.3M** | **~2 GB** | **80 ms (A100)** / ~630 ms (T4) | **1.31 °C** | **0.71 °C** | **1.68 °C** | **0.91 °C** | **0.99–1.05** |

*Benchmark notes:*
- *¹ `nvidia/corrdiff-era5-hrrr` (distilled BF16, 256×256 regional view, `M=4`) was evaluated on the same A100 across 12 seasonal 2025 timestamps. On those exact 12 timestamps, OroFlow RF v2 (4 steps) achieves **1.34 °C RMSE / 0.76 °C CRPS** and **1.28 m/s (2.87 mph) U10 RMSE** in **40.4 ms** (**64× faster**). NVIDIA's model predicts 99 full-CONUS variables simultaneously.*
- *² `CorrDiff-EDM` (`Divi19/oroflow-stage2-edm`) is a controlled matched-budget diffusion baseline trained on the exact same 73.3M architecture and dataset; standard diffusion collapses at 7 steps while Rectified Flow maintains sharpness and calibration in 4–8 steps.*

### Top 24 Severe Storms (Unseen 2025)

| Model | Speed (A100) | T2m RMSE (**↓**) | T2m CRPS (**↓**) | Calibration (**~1.00**) | Radar Spectral Blur LSD (**↓**) | Neighborhood Storm Skill FSS@20dBZ (**↑**) |
|---|---:|---:|---:|---:|---:|---:|
| ERA5 Bilinear (25 km) | 0.8 ms | 1.60 °C | 1.25 °C | — | 132.3 | 0.0% |
| OroFlow Stage-1 v2 (1 step) | 50.2 ms | **1.49 °C** | 1.15 °C | — | 28.3 *(blurry)* | **61.4%** |
| **OroFlow RF v2 (4 steps)** | **41.1 ms** | 1.50 °C | 0.86 °C | 0.68 | **2.24** *(12× sharper)* | 59.1% |
| **OroFlow RF v2 (8 steps)** | **79.7 ms** | 1.50 °C | **0.83 °C** | **0.90** | **3.34** | **61.0%** |

---

## Model Details & Training

- **Architecture:** `Stage2EDM2RFUNet` (`44.9M` params) — Magnitude-preserving EDM2-style UNet with Fourier timestep embeddings, bottleneck self-attention, and FiLM conditioning on 3 km terrain + local solar geometry.
- **Objective:** Unit-variance normalized residual Rectified Flow (`r = (target - μ_hat - mean_r) / std_r`), shifted logit-normal timestep sampling, EDM2 adaptive log-variance weighting, 95th-percentile extreme-tail weighting, and `t²`-weighted high-frequency rFFT spectral loss.
- **Training Data:** `Divi19/oroflow-era5-hrrr-3km` (`2021–2023`, 36 monthly shards, storm-stratified sampling over Rockies, Gulf Coast, and Midwest). Strictly evaluated on unseen `2025` weather + unseen Cascades terrain.
- **EMA:** Post-hoc power-function EMA (`sigma_rel = 0.05`) promoted directly to `model.safetensors`.

---

## Usage (Pure PyTorch)

```bash
pip install git+https://github.com/Divi19/Oro_Flow.git
```

```python
import torch
from huggingface_hub import hf_hub_download
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.models.sampler import sample_rectified_flow
from oroflow.training.stage2_trainer import ResidualNormalizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

stage1 = Stage1CNextUNet.from_pretrained("Divi19/oroflow-stage1-cnext").to(device).eval()
stage2 = Stage2EDM2RFUNet.from_pretrained("Divi19/oroflow-stage2-rf").to(device).eval()
res_norm = ResidualNormalizer.from_json(
    hf_hub_download("Divi19/oroflow-stage1-cnext", "residual_stats.json")
)

# 4-step Euler (fastest, ~41 ms A100) or 4-step Midpoint = 8 NFE (best calibrated, ~80 ms A100)
M = 16
with torch.inference_mode():
    mu_hat = stage1(era5, static_hr)
    r_unit = sample_rectified_flow(
        stage2,
        mu_hat.expand(M, -1, -1, -1),
        era5.expand(M, -1, -1, -1),
        static_hr.expand(M, -1, -1, -1),
        num_steps=4,
        method="midpoint",
    )
    pred_norm = mu_hat + res_norm.denormalize(r_unit)
```

---

## Intended Use & Limitations

- **Intended Use:** Fast regional 3 km surface weather downscaling, probabilistic ensemble generation, weather-ML research, and educational/interactive visualization.
- **Limitations:**
  - Predicts 4 surface variables (`T2m`, `U10`, `V10`, `REFC`) rather than full 3D upper-atmosphere profiles.
  - On severe convective storms, neighborhood placement (`FSS@20dBZ = 61.0%`) and radar sharpness (`LSD = 2.24`) are strong, while pixel-exact 30 dBZ core overlap (`CSI@30dBZ = 17.0%`) reflects the physical chaos of predicting exact 3 km thunderstorm cells from 25 km inputs.
  - Not a substitute for official NOAA / NWS life-safety weather warnings.

## License

Apache-2.0. Code repository: [github.com/Divi19/Oro_Flow](https://github.com/Divi19/Oro_Flow).
