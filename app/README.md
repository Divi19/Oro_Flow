---
title: OroFlow 3km
short_description: 73M pure-PyTorch 25 km ERA5 to 3 km HRRR weather downscaling
emoji: ⛈️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
suggested_hardware: zero-a10g
license: apache-2.0
tags:
  - weather
  - weather-forecasting
  - climate
  - meteorology
  - downscaling
  - super-resolution
  - corrdiff
  - rectified-flow
  - era5
  - hrrr
  - geospatial
  - zerogpu
models:
  - Divi19/oroflow-3km
datasets:
  - Divi19/oroflow-era5-hrrr-3km
---

# OroFlow 3km — Live ZeroGPU Demo

Interactive ZeroGPU Space for **[Divi19/oroflow-3km](https://huggingface.co/Divi19/oroflow-3km)**, a lightweight `73.3M` pure-PyTorch terrain-aware Residual Rectified Flow model for **25 km → 3 km** weather downscaling on unseen 2025 US weather.
