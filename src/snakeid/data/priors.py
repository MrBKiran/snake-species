"""Country priors: how often each species was observed in each country.

Counts come from the training split only and are per observation, so a snake photographed five
times counts once. The app turns them into p(species | country) with country_prior() when the
user picks a country; with "Unknown" no country adjustment is made.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _training_observations(meta: pd.DataFrame) -> pd.DataFrame:
    return meta[meta["split"] == "train"].drop_duplicates("obs_key")


def country_counts(meta: pd.DataFrame, n_classes: int) -> tuple[list[str], np.ndarray]:
    """Return the country codes and a (countries x species) matrix of training observation counts."""
    observations = _training_observations(meta)
    located = observations[observations["code"] != "unknown"]
    codes = sorted(located["code"].unique())
    row = {code: i for i, code in enumerate(codes)}
    counts = np.zeros((len(codes), n_classes), dtype=np.int32)
    np.add.at(counts, (located["code"].map(row).to_numpy(), located["class_id"].to_numpy()), 1)
    return codes, counts


def class_counts(meta: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Training observations per species (the training prior)."""
    return np.bincount(_training_observations(meta)["class_id"], minlength=n_classes).astype(np.int64)


def country_prior(counts: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """p(species | country) with additive smoothing; each row sums to 1.

    alpha > 0 keeps species never recorded in a country possible: data are sparse and snakes cross borders.
    Tune alpha on the validation split.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    smoothed = counts.astype(np.float64) + alpha
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def save_priors(path: Path, codes: list[str], counts: np.ndarray, train_class_counts: np.ndarray) -> None:
    np.savez_compressed(path, codes=np.array(codes, dtype=str), counts=counts, class_counts=train_class_counts)


def load_priors(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {"codes": data["codes"].tolist(), "counts": data["counts"], "class_counts": data["class_counts"]}
