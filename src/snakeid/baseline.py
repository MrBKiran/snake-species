"""The M2 baselines, from embeddings made by snakeid.embed: zero-shot scores and a linear probe.

  python -m snakeid.baseline evaluate --embeddings <folder> --manifest <parquet> [--split val] [--head head.npz]
  python -m snakeid.baseline train-head --embeddings A --manifest a.parquet [--embeddings B --manifest b.parquet]
      --out models/linear_head.npz

evaluate scores each observation (its photos' probabilities averaged), with and without the country prior.
train-head fits a linear layer on the train rows, starting from the zero-shot text vectors, with logit-adjusted
cross-entropy so rare species are not swamped by common ones. The app uses models/linear_head.npz when present.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from snakeid.embed import load_embeddings
from snakeid.metrics import scores
from snakeid.paths import MODELS_DIR, PROCESSED_DIR
from snakeid.predictor import Predictor, load_predictor

CHUNK = 4096


def observation_means(probs: np.ndarray, keys: list) -> tuple[np.ndarray, list]:
    """Average the rows that share a key. Keys keep their order of first appearance."""
    codes, unique = pd.factorize(pd.Series(keys))
    sums = np.zeros((len(unique), probs.shape[1]), dtype=np.float64)
    np.add.at(sums, codes, probs)
    return sums / np.bincount(codes)[:, None], list(unique)


def evaluate_manifest(predictor: Predictor, files: list[str], vectors: np.ndarray, manifest: pd.DataFrame) -> dict:
    """manifest: file, class_id, obs_key, code. Only its rows that have an embedding are scored."""
    position = {name: i for i, name in enumerate(files)}
    rows = manifest[manifest["file"].isin(position)].drop_duplicates("file")
    if rows.empty:
        raise ValueError("none of the manifest's files has an embedding")
    codes, keys = pd.factorize(rows["obs_key"])
    index = rows["file"].map(position).to_numpy()
    sums = np.zeros((len(keys), len(predictor.table)), dtype=np.float32)
    for start in range(0, len(rows), CHUNK):
        chunk = slice(start, start + CHUNK)
        np.add.at(sums, codes[chunk], predictor.photo_probabilities(vectors[index[chunk]]))
    probs = sums / np.bincount(codes)[:, None].astype(np.float32)

    first = rows.drop_duplicates("obs_key")  # same order as keys
    truth = predictor.table.group_of_class[first["class_id"].to_numpy()]
    ranked = np.stack([predictor.apply_country(p, c) for p, c in zip(probs, first["code"])])
    venomous, threshold = predictor.table.venomous, predictor.venom_threshold
    report = {"photos": int(len(rows))}
    for label, chosen in (("without_country", probs), ("with_country", ranked)):
        warned = predictor.venom_probability(probs, chosen) > threshold
        report[label] = scores(chosen, truth, venomous, warned)
    return report


def train_linear_head(
    vectors: np.ndarray,
    labels: np.ndarray,
    start: np.ndarray,  # (classes, dimensions): the zero-shot text vectors
    scale: float,
    tau: float = 1.0,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Weights and bias with logits = vectors @ weights.T + bias.

    Logit adjustment (Menon et al., 2021): tau * log(class share) is added to the logits while training only, so
    at prediction time a rare species is not penalised for being rare.
    """
    import torch

    torch.manual_seed(0)
    x = torch.from_numpy(np.asarray(vectors, np.float32))
    y = torch.from_numpy(np.asarray(labels, np.int64))
    counts = torch.bincount(y, minlength=len(start)).clamp(min=1).float()
    log_share = (counts / counts.sum()).log().to(device)
    weights = torch.tensor(np.asarray(start, np.float32), device=device, requires_grad=True)
    bias = torch.zeros(len(start), device=device, requires_grad=True)
    optimiser = torch.optim.AdamW([weights, bias], lr=lr, weight_decay=weight_decay)
    steps = epochs * ((len(y) + batch_size - 1) // batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(y)).split(batch_size):
            logits = scale * (x[batch].to(device) @ weights.T) + bias + tau * log_share
            loss = torch.nn.functional.cross_entropy(logits, y[batch].to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss.detach()) * len(batch)
        print(f"epoch {epoch + 1}/{epochs}: loss {total / len(y):.3f}", flush=True)
    return (scale * weights).detach().cpu().numpy(), bias.detach().cpu().numpy()


def _training_set(predictor: Predictor, pairs: list[tuple[Path, Path]]) -> tuple[np.ndarray, np.ndarray]:
    parts, labels = [], []
    for folder, manifest_path in pairs:
        files, vectors = load_embeddings(folder)
        manifest = pd.read_parquet(manifest_path)
        position = {name: i for i, name in enumerate(files)}
        rows = manifest[(manifest["split"] == "train") & manifest["file"].isin(position)].drop_duplicates("file")
        parts.append(vectors[rows["file"].map(position).to_numpy()])
        labels.append(predictor.table.group_of_class[rows["class_id"].to_numpy()])
        print(f"{manifest_path.name}: {len(rows)} training photos with embeddings", flush=True)
    return np.concatenate(parts), np.concatenate(labels)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["evaluate", "train-head"])
    parser.add_argument("--embeddings", type=Path, action="append", required=True, help="folder from snakeid.embed")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "bioclip-2")
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR, help="species table and country priors")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", help="evaluate: only the manifest rows of this split, e.g. val")
    parser.add_argument("--head", type=Path, help="evaluate: score a trained head instead of zero-shot")
    parser.add_argument("--report", type=Path, help="evaluate: also write the scores to this JSON file")
    parser.add_argument("--out", type=Path, default=MODELS_DIR / "linear_head.npz", help="train-head: where to save")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args(argv)
    if len(args.embeddings) != len(args.manifest):
        parser.error("give one --manifest for each --embeddings")

    if args.command == "train-head":
        predictor = load_predictor(args.processed, args.model, args.device)
        vectors, labels = _training_set(predictor, list(zip(args.embeddings, args.manifest)))
        weights, bias = train_linear_head(
            vectors, labels, predictor.weights, predictor.scale, epochs=args.epochs, device=args.device
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, weights=weights, bias=bias)
        print(f"saved {args.out}")
        return

    if args.head and not args.head.is_file():
        parser.error(f"no head at {args.head}")
    predictor = load_predictor(args.processed, args.model, args.device, args.head)
    files, vectors = load_embeddings(args.embeddings[0])
    manifest = pd.read_parquet(args.manifest[0])
    if args.split:
        manifest = manifest[manifest["split"] == args.split]
    report = {"model": "linear head" if args.head else "zero-shot"} | evaluate_manifest(
        predictor, files, vectors, manifest
    )
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
