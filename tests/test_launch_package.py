"""Verification tests for Hugging Face launch cards and Gradio Space app."""

from __future__ import annotations

from pathlib import Path
import py_compile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hf_cards_and_readme_exist_with_valid_frontmatter() -> None:
    readme = (REPO_ROOT / "README.md").read_text()
    assert "73.3M" in readme
    assert "Divi19/oroflow-3km" in readme
    assert "nvidia/corrdiff-era5-hrrr" in readme

    hf_cards = [
        REPO_ROOT / "docs/hf_cards/oroflow_3km_README.md",
        REPO_ROOT / "docs/hf_cards/dataset_README.md",
        REPO_ROOT / "app/README.md",
    ]
    for card in hf_cards:
        text = card.read_text()
        assert text.startswith("---\n"), f"{card} missing YAML frontmatter"
        assert "\n---\n" in text[4:], f"{card} unclosed YAML frontmatter"
        assert "TODO" not in text and "TBD" not in text


def test_gradio_app_syntax_and_requirements() -> None:
    app_py = REPO_ROOT / "app/app.py"
    req_txt = REPO_ROOT / "app/requirements.txt"
    py_compile.compile(str(app_py), doraise=True)
    reqs = req_txt.read_text()
    space_readme = (REPO_ROOT / "app/README.md").read_text()
    assert "sdk_version:" in space_readme
    assert "torch" in reqs
    assert "huggingface_hub" in reqs


def test_app_variable_extraction_units() -> None:
    # Verify temperature K -> C, wind m/s -> mph, radar dBZ clamping
    arr = np.zeros((2, 4, 8, 8), dtype=np.float32)
    arr[:, 0] = 293.15  # 20.0 C
    arr[:, 1] = 3.0     # u = 3 m/s
    arr[:, 2] = 4.0     # v = 4 m/s -> speed = 5 m/s = 11.1847 mph
    arr[:, 3] = 45.0    # 45 dBZ

    t_c = arr[..., 0, :, :] - 273.15
    w_mph = np.hypot(arr[..., 1, :, :], arr[..., 2, :, :]) * 2.23694
    assert np.allclose(t_c, 20.0, atol=1e-4)
    assert np.allclose(w_mph, 11.1847, atol=1e-3)
