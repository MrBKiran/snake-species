"""Turn photos of one snake into species probabilities and a venom warning.

The baseline is zero-shot: a species' weight vector is the mean text embedding of its prompts (labels.prompts), and
a photo scores it by cosine similarity. A trained linear head (snakeid.baseline linear) takes the text vectors'
place when its file is present. The scores are not calibrated: read them as a ranking, not as odds.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from snakeid.data.priors import country_prior, load_priors
from snakeid.labels import ClassTable, prompts

# A missed venomous snake costs far more than a false alarm, so warn early: well below the 2/7 that the SnakeCLEF
# costs would give. On the fresh test set, country given, 5 % misses 0.5 % of venomous snakes and warns for 22 % of
# harmless ones (2/7 missed 2.9 % and warned for 9 %).
VENOM_THRESHOLD = 0.05
UNSURE_BELOW = 0.5  # provisional: below this the app says it is not sure
PRIOR_ALPHA = 0.1  # smoothing of the country counts


@dataclass(frozen=True)
class Prediction:
    top: list[tuple[int, float]]  # (index into ClassTable.species, probability), best first
    p_venomous: float
    warn: bool
    unsure: bool


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def text_embeddings(encoder, table: ClassTable, cache_path: Path) -> np.ndarray:
    """One unit vector per species, the mean of its prompts' embeddings. Cached until the prompts or model change."""
    texts = [prompts(species) for species in table.species]
    key = hashlib.sha1(json.dumps([getattr(encoder, "name", ""), texts]).encode()).hexdigest()
    path = Path(cache_path)
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["key"]) == key:
                return cached["vectors"]
    flat = encoder.encode_texts([text for group in texts for text in group])
    starts = np.cumsum([0] + [len(group) for group in texts[:-1]])
    vectors = np.add.reduceat(flat, starts, axis=0)
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, key=np.array(key), vectors=vectors)
    return vectors


class Predictor:
    def __init__(
        self,
        table: ClassTable,
        weights: np.ndarray,  # (species, dimensions)
        scale: float,
        encoder=None,
        priors: dict | None = None,  # data.priors.load_priors: counts per country and SnakeCLEF class
        bias: np.ndarray | None = None,
        venom_threshold: float = VENOM_THRESHOLD,
        unsure_below: float = UNSURE_BELOW,
        alpha: float = PRIOR_ALPHA,
    ):
        if len(weights) != len(table):
            raise ValueError(f"{len(weights)} weight vectors for {len(table)} species")
        self.table, self.weights, self.scale, self.encoder = table, np.asarray(weights, np.float32), scale, encoder
        self.bias = None if bias is None else np.asarray(bias, np.float32)
        self.venom_threshold, self.unsure_below = venom_threshold, unsure_below
        self.log_priors: dict[str, np.ndarray] = {}
        if priors:
            rows = country_prior(table.merge_counts(priors["counts"]), alpha)
            self.log_priors = {code: np.log(row) for code, row in zip(priors["codes"], rows)}

    def photo_probabilities(self, embeddings: np.ndarray) -> np.ndarray:
        """(photos, species) probabilities from unit image embeddings, before any country prior."""
        logits = self.scale * (np.asarray(embeddings, np.float32) @ self.weights.T)
        return softmax(logits if self.bias is None else logits + self.bias)

    def apply_country(self, probs: np.ndarray, country: str | None) -> np.ndarray:
        """Multiply by p(species | country) and renormalise. A country without data changes nothing."""
        log_prior = self.log_priors.get(country or "")
        if log_prior is None:
            return probs
        return softmax(np.log(np.clip(probs, 1e-30, None)) + log_prior)

    def venom_probability(self, probs: np.ndarray, ranked: np.ndarray) -> np.ndarray:
        """P(venomous): the larger of with and without the country prior.

        So choosing a country can add a warning but never remove one: the records of where a species lives are
        patchy, and a missed venomous snake is the costly mistake.
        """
        venomous = self.table.venomous
        return np.maximum(probs[..., venomous].sum(axis=-1), ranked[..., venomous].sum(axis=-1))

    def decide(self, probs: np.ndarray, country: str | None = None, k: int = 5) -> Prediction:
        """probs: one snake's species probabilities before the country prior."""
        ranked = self.apply_country(probs, country)
        order = np.argsort(-ranked, kind="stable")[:k]
        p_venomous = float(self.venom_probability(probs, ranked))
        return Prediction(
            top=[(int(i), float(ranked[i])) for i in order],
            p_venomous=p_venomous,
            warn=p_venomous > self.venom_threshold,
            unsure=float(ranked[order[0]]) < self.unsure_below,
        )

    def predict(self, images: list, country: str | None = None, k: int = 5) -> Prediction:
        """images: one or more photos of the same snake; their probabilities are averaged."""
        if not images:
            raise ValueError("no photo given")
        probs = self.photo_probabilities(self.encoder.encode_images(images)).mean(axis=0)
        return self.decide(probs, country, k)


def load_predictor(processed_dir: Path, model_dir: Path, device: str = "cpu", head_path: Path | None = None) -> Predictor:
    """BioCLIP 2 from model_dir, scoring zero-shot, or with the trained head at head_path if that file exists."""
    from snakeid.bioclip import BioClip

    table = ClassTable.load(Path(processed_dir) / "species_info.csv")
    priors = load_priors(Path(processed_dir) / "country_priors.npz")
    encoder = BioClip(model_dir, device)
    if head_path and Path(head_path).is_file():
        with np.load(head_path, allow_pickle=False) as head:
            weights, bias = head["weights"], head["bias"]
        scale = 1.0
    else:
        weights, bias = text_embeddings(encoder, table, Path(model_dir) / "text_embeddings.npz"), None
        scale = encoder.logit_scale
    return Predictor(table, weights, scale, encoder, priors, bias)
