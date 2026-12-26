"""Paths and constants shared by every step."""
from __future__ import annotations

import os


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "outputs")

SEEDS = (42, 43, 44)                  # main study
RESEARCH_SEEDS = (42, 43, 44, 45, 46)  # seed and significance tests
N_BOOT = 500

TRAIN_LAST_STEP = 29  # Elliptic: steps 1-29 train, 30-34 validation, 35-49 test
VAL_LAST_STEP = 34


def output_dir(*parts: str) -> str:
    path = os.path.join(OUTPUT_DIR, *parts)
    os.makedirs(path, exist_ok=True)
    return path
