"""Scores over observations (one snake each): accuracy, macro-F1 and the venom mistakes."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def _share(flags: np.ndarray) -> float | None:
    return float(flags.mean()) if len(flags) else None


def scores(ranked: np.ndarray, truth: np.ndarray, venomous: np.ndarray, warned: np.ndarray, k: int = 5) -> dict:
    """ranked: (observations, species) probabilities; truth: species index; venomous: per species; warned: per
    observation, whether the venom warning fired.

    macro_f1 averages over the species present in truth, so each counts once however many photos it has.
    """
    order = np.argsort(-ranked, axis=1, kind="stable")[:, :k]
    best, deadly = order[:, 0], venomous[truth]
    return {
        "observations": int(len(truth)),
        "species": int(len(np.unique(truth))),
        "top1": float((best == truth).mean()),
        f"top{k}": float((order == truth[:, None]).any(axis=1).mean()),
        "macro_f1": float(f1_score(truth, best, labels=np.unique(truth), average="macro", zero_division=0)),
        "venomous_top1_harmless": _share(~venomous[best[deadly]]),  # a venomous snake named as a harmless species
        "venomous_not_warned": _share(~warned[deadly]),
        "harmless_warned": _share(warned[~deadly]),
    }
