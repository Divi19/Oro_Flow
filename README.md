# OroFlow

**Terrain-Aware Residual Rectified Flow for Fast 25 km → 3 km Weather Downscaling**

[![Live ZeroGPU Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-ZeroGPU%20Space-blue)](https://huggingface.co/spaces/Divi19/OroFlow-3km)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Divi19/Oro_Flow/blob/main/notebooks/oroflow_3km_quickstart.ipynb)
[![PyPI](https://img.shields.io/pypi/v/oroflow?color=blue)](https://pypi.org/project/oroflow/)
[![Model: Divi19/oroflow-3km](https://img.shields.io/badge/%F0%9F%A4%97%20Model-oroflow--3km-yellow)](https://huggingface.co/Divi19/oroflow-3km)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Params: 73.3M](https://img.shields.io/badge/Total%20Params-73.3M-brightgreen.svg)]()
[![Inference: 41ms A100](https://img.shields.io/badge/Inference-41ms%20(A100)%20%7C%20320ms%20(T4)-orange.svg)]()
[![VRAM: ~2 GB](https://img.shields.io/badge/VRAM-~2%20GB%20Pure%20PyTorch-informational.svg)]()

OroFlow is a lightweight (**73.3M parameters**), pure-PyTorch, Apache-2.0 generative weather downscaling system that turns blurry **25 km global weather fields** (ERA5 / ECMWF IFS) plus a **3 km terrain & solar map** into sharp **3 km local weather maps** (`T2m`, `U10`, `V10`, and composite storm radar `REFC`) — along with calibrated 16-member probabilistic ensembles — in **4 to 8 ODE steps**.

---

## Why OroFlow Exists

Global weather models (ERA5, ECMWF IFS, GraphCast, GenCast, AIFS) operate at ~25 km grid spacing. At 25 km, mountain peaks, valleys, coastlines, and convective storm cells are smoothed into a single coarse block.

Until now, open-weight **25 km ERA5 → 3 km US HRRR** downscaling on Hugging Face has effectively been a single-option landscape dominated by enterprise-scale foundation models (`nvidia/corrdiff-era5-hrrr`, 678M parameters) that predict 99 full-CONUS atmospheric levels at once, require **10+ GB VRAM**, depend on custom `natten` CUDA builds, and take **~2.6 seconds per 256×256 tile** even on an A100.

**OroFlow is built specifically to fill that gap for researchers, developers, and real-time surface weather applications:**
- **9.2× smaller (73.3M vs. 678M)** and **~5× lower VRAM (~2 GB vs. 10.4 GB)** — runs comfortably on a free Colab T4, consumer RTX GPU, or HF ZeroGPU.
- **Zero exotic dependencies** — 100% pure PyTorch (`pip install torch`), no custom CUDA extensions.
- **33×–64× faster per tile than 678M CorrDiff** on the same A100 (`41–80 ms` vs. `2,609 ms`), and **4.3×–8.5× faster than matched-budget 35-step diffusion** (`CorrDiff-EDM`).
- **Strictly location-blind terrain physics** — trained on 3 US regimes (Rockies, Gulf Coast, Midwest) and validated zero-shot on an unseen mountain range (Pacific Northwest Cascades), cutting temperature error by **31%** with **0.99** spread-skill calibration.

---

## Architecture

OroFlow uses a two-stage Reynolds decomposition (`y = μ_hat + r`):

1. **Stage-1 Mean Predictor (`stage1/` in `Divi19/oroflow-3km`, `28.4M` params, 1 forward pass):**
   ConvNeXt-UNet with FiLM terrain/solar conditioning and a zero-initialized ERA5 residual skip connection. Predicts the conditional local mean in **16–29 ms** on an A100.
2. **Stage-2 Residual Rectified Flow (`stage2/` in `Divi19/oroflow-3km`, `44.9M` params, 4–8 ODE steps):**
   Magnitude-preserving EDM2-style UNet trained with unit-variance normalized residuals (`residual_stats.json`), EDM2 adaptive log-variance weighting, 95th-percentile extreme-storm tail weighting, and high-frequency `t²`-weighted rFFT spectral loss. Generates sharp, calibrated 16-member weather ensembles in **4–8 NFE** (Euler / Midpoint) and supports seamless full-CONUS tiled inference via built-in MultiDiffusion (`src/oroflow/models/sampler.py`).

---

## Benchmark Results (Unseen 2025 Weather)

All models are evaluated on **unseen 2025 NOAA HRRRv4 ground truth** (`256×256` tiles at 3 km = 768 km × 768 km each, `M=16` ensemble members for OroFlow and matched-budget EDM).

### Unified 5-Model Comparison

| Model | Params | VRAM | Speed / Tile (**Lower = Better**) | In-Domain T2m RMSE (**Lower = Better**) | In-Domain T2m CRPS (**Lower = Better**) | Unseen Cascades T2m RMSE (**Lower = Better**) | Unseen Cascades T2m CRPS (**Lower = Better**) | Spread/Skill Calibration (**1.00 = Ideal**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ERA5 Bilinear (25 km input)** | 0M | — | 0.5 ms (A100) | 1.72 °C | 1.31 °C | 2.41 °C | 1.84 °C | — |
| **NVIDIA `corrdiff-era5-hrrr`** *(99 vars)*¹ | 678M | 10.4 GB | 2,609 ms (A100) | 2.49 °C | 1.31 °C | 3.03 °C | 1.89 °C | — |
| **CorrDiff-EDM (7 steps, fast)**² | 73.3M | ~2 GB | 493 ms (T4) | 2.01 °C *(collapses)* | 1.07 °C | 2.33 °C | 1.22 °C | 1.72 |
| **CorrDiff-EDM (35 steps, std)**² | 73.3M | ~2 GB | 2,729 ms (T4) | 1.52 °C | 0.82 °C | 1.76 °C | 1.00 °C | 0.77 |
| **OroFlow Stage-1 v2** *(1-step mean)* | **28.4M** | **<1 GB** | **16–29 ms (A100)** | **1.27 °C** | 0.98 °C | 1.75 °C | 1.35 °C | — |
| **OroFlow RF v2 (4 steps, Euler)** | **73.3M** | **~2 GB** | **41 ms (A100)** / ~320 ms (T4) | **1.30 °C** | **0.72 °C** | **1.66 °C** *(−31%)* | **0.94 °C** | 0.78 |
| **OroFlow RF v2 (8 steps, Midpoint)** | **73.3M** | **~2 GB** | **80 ms (A100)** / ~630 ms (T4) | **1.31 °C** | **0.71 °C** | **1.68 °C** | **0.91 °C** | **0.99–1.05** |

*Notes on benchmark fairness & transparency:*
- *¹ `nvidia/corrdiff-era5-hrrr` (distilled BF16, 256×256 regional view, `M=4`) was run on the same A100 across 12 seasonal 2025 timestamps (Jan/Apr/Jul/Oct). On those exact 12 timestamps, OroFlow RF v2 (4 steps) achieves **1.34 °C RMSE / 0.76 °C CRPS** and **1.28 m/s (2.87 mph) U10 RMSE** in **40.4 ms** (**64× faster**). NVIDIA's model predicts 99 full-CONUS variables simultaneously and uses its own internal HRRR grid crop.*
- *² `CorrDiff-EDM` is our controlled matched-budget diffusion baseline (identical 73.3M backbone, identical 3-year training set, identical 10k-step budget as OroFlow v1). Standard diffusion collapses at 7 steps (`2.01 °C`), while OroFlow RF beats 35-step diffusion at 4.3×–8.5× faster speed; OroFlow v2 further improved CRPS from `0.80 °C → 0.71 °C`.*

### Top 24 Severe Storms (Unseen 2025)

| Model | Speed (A100) | T2m RMSE (**↓**) | T2m CRPS (**↓**) | Spread/Skill (**~1.00**) | Radar Spectral Blur LSD (**↓**) | Storm Neighborhood FSS@20dBZ (**↑**) |
|---|---:|---:|---:|---:|---:|---:|
| ERA5 Bilinear (25 km) | 0.8 ms | 1.60 °C | 1.25 °C | — | 132.3 | 0.0% |
| OroFlow Stage-1 v2 (1 step) | 50.2 ms | **1.49 °C** | 1.15 °C | — | 28.3 *(blurry)* | **61.4%** |
| **OroFlow RF v2 (4 steps)** | **41.1 ms** | 1.50 °C | 0.86 °C | 0.68 | **2.24** *(12× sharper)* | 59.1% |
| **OroFlow RF v2 (8 steps)** | **79.7 ms** | 1.50 °C | **0.83 °C** | **0.90** | **3.34** | **61.0%** |

> **Honest limitation on convective cores:** Neighborhood storm placement within 27 km (`FSS@20dBZ`) reaches **61.0%** with 12× sharper radar texture (`LSD 2.24` vs. `28.3`), while pixel-exact 30 dBZ thunderstorm-core overlap (`CSI@30dBZ`) is **17.0%** — reflecting the inherent physical unpredictability of exact 3 km convective cell locations from coarse 25 km inputs, which is why probabilistic multi-member ensembles are essential.

---

## Hugging Face Artifacts

| Artifact | Repo | Description |
|---|---|---|
| **OroFlow-3km (Unified Model)** | [`Divi19/oroflow-3km`](https://huggingface.co/Divi19/oroflow-3km) | Complete `73.3M` pipeline (`stage1/` + `stage2/` + `residual_stats.json` + 2025 visual maps) |
| **Live ZeroGPU Demo Space** | [`Divi19/OroFlow-3km`](https://huggingface.co/spaces/Divi19/OroFlow-3km) | Interactive Gradio Space running live 25 km → 3 km inference on unseen 2025 weather |
| **5-Year Paired Dataset (2021–2025)** | [`Divi19/oroflow-era5-hrrr-3km`](https://huggingface.co/datasets/Divi19/oroflow-era5-hrrr-3km) | 60 monthly shards (99.82% coverage) + 3 km terrain + benchmark maps |

---

## Quickstart

```bash
pip install oroflow
```

```python
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.models.sampler import sample_rectified_flow
from oroflow.training.stage2_trainer import ResidualNormalizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_dir = Path(snapshot_download("Divi19/oroflow-3km", allow_patterns=["config.json", "stage1/*", "stage2/*", "residual_stats.json"]))
stage1 = Stage1CNextUNet.from_pretrained(model_dir / "stage1").to(device).eval()
stage2 = Stage2EDM2RFUNet.from_pretrained(model_dir / "stage2").to(device).eval()
res_norm = ResidualNormalizer.from_json(model_dir / "residual_stats.json")

# era5: (1, 13, 256, 256) normalized ERA5; static_hr: (1, 9, 256, 256) terrain + solar
M = 16  # 16 ensemble weather scenarios
with torch.inference_mode():
    mu_hat = stage1(era5, static_hr)
    r_unit = sample_rectified_flow(
        stage2,
        mu_hat.expand(M, -1, -1, -1),
        era5.expand(M, -1, -1, -1),
        static_hr.expand(M, -1, -1, -1),
        num_steps=4,        # 4 Euler = 4 NFE (fastest) | 4 Midpoint = 8 NFE (best calibrated)
        method="midpoint",
    )
    ensemble_norm = mu_hat + res_norm.denormalize(r_unit)  # (16, 4, 256, 256)
```

---

## Earth2Studio Drop-In Wrapper

OroFlow also ships an `earth2studio`-compatible diagnostic wrapper (`oroflow.earth2studio.OroFlow3kmDx`) matching `CorrDiffEra5Hrrr`'s `input_coords` / `output_coords` / `load_model` conventions in pure PyTorch:

```python
from oroflow.earth2studio import OroFlow3kmDx

model = OroFlow3kmDx.load_model(region="cascades", number_of_samples=8, num_steps=4, method="midpoint", device="cuda")
# x: (B, 13, H, W) physical ERA5 ordered as model.input_coords()["variable"]
y, out_coords = model(x, coords)  # (8, B, 4, 256, 256) -> ("t2m", "u10m", "v10m", "refc")
```

---

## Running the Interactive Demo Locally

```bash
pip install gradio matplotlib
python app/app.py
```

---

## Repository Structure

```text
src/oroflow/
  config.py                 # Region bounds, variables, model hyperparameters
  data/                     # Dataset loader, solar geometry, skew-safe normalization
  models/                   # Stage1CNextUNet, Stage2EDM2RFUNet, RF/EDM samplers, MultiDiffusion
  training/                 # Stage-1 & Stage-2 trainers, EDM2 logvar + rFFT losses
  eval/                     # WeatherBench-X / pysteps metrics (RMSE, Fair CRPS, SSR, RAPSD, LSD, CSI, FSS)
app/                        # ZeroGPU Gradio Space
docs/hf_cards/              # Hugging Face Model Cards & Dataset Card
tests/                      # Unit tests (pytest)
```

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

- **Code & Model Weights:** Apache-2.0 (`LICENSE`).
- **Underlying Data:** ARCO-ERA5 (CC-BY-4.0, ECMWF / Google Cloud) and NOAA HRRRv4 (Public Domain).
