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
  - convnext
  - physics-ml
  - earth-observation
  - hrrr
  - era5
---

# OroFlow Stage-1: Terrain-Aware ConvNeXt-UNet Mean Predictor (`28.4M`)

**Single-Pass 25 km → 3 km Deterministic Surface Weather Downscaling in ~16–29 ms**

`Divi19/oroflow-stage1-cnext` is the fast Stage-1 conditional mean predictor of **OroFlow**. It maps coarse **25 km global ERA5 fields** + **3 km local terrain & solar features** directly to 3 km surface weather (`T2m`, `U10`, `V10`, `REFC`) in a single forward pass (`<1 GB VRAM`, pure PyTorch), and serves as the physics-grounded base for the generative Stage-2 Rectified Flow model [`Divi19/oroflow-stage2-rf`](https://huggingface.co/Divi19/oroflow-stage2-rf).

This repository also hosts `residual_stats.json`, the exact training-set residual normalization statistics required when pairing Stage-1 with Stage-2.

---

## Performance on Unseen 2025 Weather (NOAA HRRRv4)

| Test Split (Unseen 2025) | Model | Speed / Tile (A100) | T2m RMSE (**Lower = Better**) | U10 Wind RMSE (**Lower = Better**) | Improvement vs. ERA5 |
|---|---|---:|---:|---:|---:|
| **All-Year In-Domain** *(60 tiles)* | ERA5 Bilinear (25 km) | 0.5 ms | 1.72 °C | 1.61 m/s (3.61 mph) | — |
| | **OroFlow Stage-1 v2** | **29.4 ms** | **1.27 °C** | **1.20 m/s (2.68 mph)** | **−25.9% T2m / −25.7% Wind** |
| **Zero-Shot Unseen Cascades** *(24 tiles)* | ERA5 Bilinear (25 km) | 0.6 ms | 2.41 °C | 2.22 m/s (4.96 mph) | — |
| | **OroFlow Stage-1 v2** | **17.7 ms** | **1.75 °C** | **2.02 m/s (4.52 mph)** | **−27.2% T2m** |
| **NVIDIA-12 Exact Match** *(12 seasonal timestamps)* | NVIDIA `corrdiff-era5-hrrr` (678M) | 2,609 ms | 2.49 °C | 1.92 m/s (4.29 mph) | — |
| | **OroFlow Stage-1 v2** | **16.2 ms** | **1.33 °C** | **1.26 m/s (2.82 mph)** | **161× faster** |

> **When to use Stage-1 alone vs. full OroFlow (Stage-1 + Stage-2):**
> - Use **Stage-1 alone** when you want the fastest possible deterministic temperature and wind estimate (`<30 ms`, `<1 GB VRAM`).
> - Pair with **[`Divi19/oroflow-stage2-rf`](https://huggingface.co/Divi19/oroflow-stage2-rf)** when you want sharp 3 km storm radar structure (12× less spectral blur) and calibrated 16-member uncertainty ensembles (`T2m CRPS 0.71 °C`, `SSR = 0.99–1.05`).

---

## Architecture & Inputs

- **Model:** `Stage1CNextUNet` (`28.4M` parameters), ConvNeXt encoder-decoder with FiLM conditioning on 3 km terrain + solar features and a zero-initialized ERA5 residual skip connection for `T2m`, `U10`, and `V10`.
- **Inputs:**
  - `era5`: `(B, 13, 256, 256)` bilinearly upsampled 25 km ERA5 fields (surface + upper-level predictors).
  - `static_hr`: `(B, 9, 256, 256)` strictly location-blind 3 km physical features (elevation, sub-grid elevation anomaly, X/Y terrain gradients, ruggedness, land-sea mask, local solar zenith/azimuth).
- **Outputs:** `(B, 4, 256, 256)` normalized `[T2m, U10, V10, log1p-REFC]`.

---

## Quickstart

```python
import torch
from oroflow.models.stage1 import Stage1CNextUNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
stage1 = Stage1CNextUNet.from_pretrained("Divi19/oroflow-stage1-cnext").to(device).eval()

with torch.inference_mode():
    mu_hat = stage1(era5, static_hr)  # (B, 4, 256, 256)
```

## License

Apache-2.0. Code repository: [github.com/Divi19/Oro_Flow](https://github.com/Divi19/Oro_Flow).
