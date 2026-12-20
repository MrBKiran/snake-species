"""Embed the photos of a manifest with BioCLIP 2, in resumable shards.

  python -m snakeid.embed --manifest data/processed/metadata.parquet --images <photo root> --out <folder>

Each shard_NNNNN.npz holds `files` (the manifest's file column) and `vectors` (unit embeddings, fp16). A rerun
embeds only what is not in a shard yet. Photos that are missing or unreadable are counted and left out.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from snakeid.data.download import safe_join
from snakeid.paths import MODELS_DIR

SHARD_SIZE = 1024


def _open(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as image:
            image.load()
            return image.copy()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None


def _shards(out_dir: Path) -> list[Path]:
    return sorted(Path(out_dir).glob("shard_*.npz"))


def load_embeddings(out_dir: Path) -> tuple[list[str], np.ndarray]:
    files, vectors = [], []
    for shard in _shards(out_dir):
        with np.load(shard, allow_pickle=False) as data:
            files += data["files"].tolist()
            vectors.append(data["vectors"])
    if not files:
        raise FileNotFoundError(f"no embeddings in {out_dir}")
    return files, np.concatenate(vectors).astype(np.float32)


def embed_manifest(
    manifest: pd.DataFrame, images_dir: Path, encoder, out_dir: Path, shard_size: int = SHARD_SIZE, workers: int = 4
) -> dict:
    files = manifest["file"].drop_duplicates().tolist()
    paths = {name: safe_join(Path(images_dir), name) for name in files}  # refuses paths that leave images_dir
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for shard in _shards(out_dir):
        with np.load(shard, allow_pickle=False) as data:
            done.update(data["files"].tolist())
    todo = [name for name in files if name not in done]
    number = len(_shards(out_dir))
    embedded = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(todo), shard_size):
            names = todo[start : start + shard_size]
            opened = [(name, image) for name, image in zip(names, pool.map(_open, (paths[n] for n in names))) if image]
            failed += len(names) - len(opened)
            if not opened:
                continue
            vectors = encoder.encode_images([image for _, image in opened])
            target = out_dir / f"shard_{number:05d}.npz"
            part = target.with_name(target.name + ".part")
            with open(part, "wb") as handle:
                np.savez(handle, files=np.array([name for name, _ in opened]), vectors=vectors.astype(np.float16))
            part.replace(target)
            number += 1
            embedded += len(opened)
            print(f"embedded {embedded}/{len(todo)} ({failed} unreadable)", flush=True)
    return {"listed": len(files), "already_there": len(done.intersection(files)), "embedded": embedded, "failed": failed}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="a .parquet with a file column")
    parser.add_argument("--images", type=Path, required=True, help="the folder the file column is relative to")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "bioclip-2")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=8, help="use 64 or more on a GPU")
    parser.add_argument("--workers", type=int, default=4, help="threads reading photos; more on a network disk")
    args = parser.parse_args(argv)

    from snakeid.bioclip import BioClip

    encoder = BioClip(args.model, args.device)
    encoder.batch_size = args.batch_size
    print(embed_manifest(pd.read_parquet(args.manifest), args.images, encoder, args.out, workers=args.workers))


if __name__ == "__main__":
    main()
