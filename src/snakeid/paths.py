"""Project paths.

Set the SNAKEID_DATA environment variable to keep data somewhere else (for example on Kaggle,
where the project folder is read-only and data lives under /kaggle).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SNAKEID_DATA", PROJECT_ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"  # downloaded CSVs and archives, as published
IMAGES_DIR = DATA_DIR / "images"  # extracted photos, one folder per size variant (small, medium)
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned metadata, species table, country priors
CACHE_DIR = DATA_DIR / "cache"  # answers from the GBIF and iNaturalist APIs
MODELS_DIR = Path(os.environ.get("SNAKEID_MODELS", PROJECT_ROOT / "models"))  # downloaded and trained weights
