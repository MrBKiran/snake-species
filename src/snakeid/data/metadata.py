"""Load, check and clean the SnakeCLEF 2023 metadata.

Splits are made per observation, so all photos of one snake stay together:

  train  official training data (iNaturalist, plus HerpMapper when present)
  val    the official validation set when present, else 10 % of each species' training observations
  calib  a small share of training observations, held out to calibrate confidence scores

Given an images folder, each row gets the path of its image there, and rows whose image is missing (or
unreadable, with verify=True) are dropped and counted in the report. Without one only the metadata is
cleaned: the photos then stay on Kaggle and are matched to the rows when training.
"""
from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from snakeid.data.sources import METADATA_COLUMNS, METADATA_FILES, REQUIRED_METADATA

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"})
TRUE_VALUES = frozenset({"true", "1", "yes", "y", "t"})
UNKNOWN_CODES = frozenset({"", "unknown", "nan", "none"})
OUTPUT_COLUMNS = [
    "file", "split", "source", "obs_key", "observation_id",
    "class_id", "binomial_name", "code", "endemic", "image_path",
]
VAL_FRACTION, VAL_MIN_OBS = 0.10, 5  # used only when there is no official validation set
CALIB_FRACTION, CALIB_MIN_OBS = 0.03, 10


@dataclass
class CleanResult:
    table: pd.DataFrame
    report: dict


# ----------------------------------------------------------------------------------------- loading


def find_file(root: Path, name: str) -> Path | None:
    """Locate a file by name anywhere under root; mirrors sometimes nest files in folders."""
    direct = root / name
    if direct.is_file():
        return direct
    matches = sorted(p for p in root.rglob(name) if p.is_file())
    return matches[0] if matches else None


def read_metadata_csv(path: Path) -> pd.DataFrame:
    # keep_default_na=False matters: otherwise pandas turns Namibia's country code "NA" into a missing value.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in METADATA_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} lacks columns {missing}; it has {list(frame.columns)}")
    return frame


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["binomial_name"] = out["binomial_name"].str.strip()
    out["class_id"] = pd.to_numeric(out["class_id"], errors="raise").astype(int)
    out["observation_id"] = out["observation_id"].str.strip()
    code = out["code"].str.strip()
    out["code"] = code.where(~code.str.lower().isin(UNKNOWN_CODES), "unknown")
    known = out["code"] != "unknown"
    out.loc[known, "code"] = out.loc[known, "code"].str.upper()
    out["endemic"] = out["endemic"].str.strip().str.lower().isin(TRUE_VALUES)
    out["image_path"] = out["image_path"].str.strip().str.replace("\\", "/", regex=False).str.lstrip("/")
    # Observation ids come from different platforms, so they are only unique within one source.
    out["obs_key"] = out["source"] + ":" + out["observation_id"]
    out["split"] = (out["source"] == "val").map({True: "val", False: "train"})
    return out


def load_metadata(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for source, name in METADATA_FILES.items():
        path = find_file(raw_dir, name)
        if path is None:
            if source in REQUIRED_METADATA:
                raise FileNotFoundError(f"{name} not found under {raw_dir}")
            print(f"[info] {name} not found; continuing without it")
            continue
        frame = read_metadata_csv(path)
        frame["source"] = source
        frames.append(frame)
    return normalise(pd.concat(frames, ignore_index=True))


def label_problems(frame: pd.DataFrame) -> dict:
    names_per_class = frame.groupby("class_id")["binomial_name"].nunique()
    classes_per_name = frame.groupby("binomial_name")["class_id"].nunique()
    classes_per_obs = frame.groupby("obs_key")["class_id"].nunique()
    return {
        "classes_with_several_names": sorted(int(c) for c in names_per_class[names_per_class > 1].index),
        "names_with_several_classes": sorted(classes_per_name[classes_per_name > 1].index),
        "observations_with_several_classes": int((classes_per_obs > 1).sum()),
    }


# ----------------------------------------------------------------------------------------- images


def index_images(images_root: Path) -> dict[str, str]:
    """Map the lower-cased relative path of every image under images_root to its real relative path."""
    index: dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(images_root):
        rel_dir = Path(dirpath).relative_to(images_root).as_posix()
        for filename in filenames:
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                rel = filename if rel_dir == "." else f"{rel_dir}/{filename}"
                index[rel.lower()] = rel
    return index


def detect_prefix(paths: list[str], by_name: dict[str, list[str]]) -> str | None:
    """Find the folder the metadata's image paths live under (e.g. 'snakeclef2023-small_size/').

    by_name maps a lower-cased file name to the lower-cased relative paths of the files with that name.
    """
    votes: Counter[str] = Counter()
    for path in paths:
        wanted = path.lower()
        for key in by_name.get(wanted.rsplit("/", 1)[-1], ()):
            if key == wanted or key.endswith("/" + wanted):
                votes[key[: len(key) - len(wanted)]] += 1
    return votes.most_common(1)[0][0] if votes else None


def resolve_images(frame: pd.DataFrame, images_root: Path) -> tuple[pd.Series, dict]:
    """Return each row's image path relative to images_root (NaN when missing) and the prefix used per source."""
    index = index_images(images_root)
    by_name: dict[str, list[str]] = defaultdict(list)
    for key in index:
        by_name[key.rsplit("/", 1)[-1]].append(key)

    resolved = pd.Series(pd.NA, index=frame.index, dtype=object)
    prefixes: dict[str, str | None] = {}
    for source, group in frame.groupby("source"):
        sample = group["image_path"].sample(min(200, len(group)), random_state=0).tolist()
        prefix = detect_prefix(sample, by_name)
        prefixes[source] = prefix
        if prefix is not None:
            resolved.loc[group.index] = (prefix + group["image_path"].str.lower()).map(index)
    return resolved, prefixes


def is_readable(path: Path) -> bool:
    """True when the file is an image that decodes completely."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:  # verify() leaves the image unusable; reopen to decode the pixels
            image.load()
        return True
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return False


def find_unreadable(images_root: Path, files: list[str], workers: int = 8) -> list[str]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        readable = list(pool.map(lambda f: is_readable(images_root / f), files))
    return [f for f, ok in zip(files, readable) if not ok]


# ----------------------------------------------------------------------------------------- splits


def hold_out(frame: pd.DataFrame, split: str, fraction: float, min_train_obs: int, salt: str) -> pd.DataFrame:
    """Move a share of each species' training observations to another split.

    A species with n >= min_train_obs training observations gives max(1, round(n * fraction)) of them;
    rarer species keep all their data. Which ones go is decided by hashing the observation keys, so the
    choice is the same on every run and machine, and all photos of an observation move together.
    """
    out = frame.copy()
    train = out["split"] == "train"
    obs = out.loc[train, ["obs_key", "class_id"]].drop_duplicates("obs_key")
    obs["draw"] = [hashlib.sha1(f"{salt}:{key}".encode()).hexdigest() for key in obs["obs_key"]]
    obs = obs.sort_values(["class_id", "draw"])
    n = obs.groupby("class_id")["obs_key"].transform("size").to_numpy()
    take = np.where(n >= min_train_obs, np.maximum(1, np.rint(n * fraction)), 0)
    chosen = obs["obs_key"].to_numpy()[obs.groupby("class_id").cumcount().to_numpy() < take]
    out.loc[train & out["obs_key"].isin(set(chosen)), "split"] = split
    return out


# ----------------------------------------------------------------------------------------- pipeline


def clean(
    raw_dir: Path,
    images_root: Path | None = None,
    verify: bool = False,
    val_fraction: float = VAL_FRACTION,
    calib_fraction: float = CALIB_FRACTION,
) -> CleanResult:
    """Clean the metadata in raw_dir, and check the images in images_root when one is given."""
    if verify and images_root is None:
        raise ValueError("verify=True needs an images folder")
    frame = load_metadata(raw_dir)
    report: dict = {
        "images_root": str(images_root) if images_root is not None else None,
        "images_checked": images_root is not None,
        "rows_in_metadata": int(len(frame)),
        "rows_by_source": {k: int(v) for k, v in frame["source"].value_counts().items()},
        "label_problems": label_problems(frame),
    }

    duplicated = frame.duplicated(subset=["source", "image_path"])
    report["duplicate_rows"] = int(duplicated.sum())
    frame = frame[~duplicated]

    if images_root is None:
        frame = frame.assign(file=frame["image_path"])
    else:
        resolved, prefixes = resolve_images(frame, images_root)
        frame = frame.assign(file=resolved)
        report["image_prefix_by_source"] = prefixes
        missing = frame["file"].isna()
        report["missing_images"] = int(missing.sum())
        report["missing_by_source"] = {k: int(v) for k, v in frame.loc[missing, "source"].value_counts().items()}
        frame = frame[~missing]
        if frame.empty:
            raise FileNotFoundError(f"No image listed in the metadata was found under {images_root}.")
        if verify:
            unreadable = set(find_unreadable(images_root, frame["file"].tolist()))
            report["unreadable_images"] = len(unreadable)
            frame = frame[~frame["file"].isin(unreadable)]

    if (frame["split"] == "val").any():
        report["val_source"] = "official validation set"
    else:
        frame = hold_out(frame, "val", val_fraction, VAL_MIN_OBS, salt="snakeid-val-v1")
        report["val_source"] = (
            f"held out from training: {val_fraction:.0%} of the observations of each species with at least "
            f"{VAL_MIN_OBS} (the official validation metadata was not available)"
        )
    frame = hold_out(frame, "calib", calib_fraction, CALIB_MIN_OBS, salt="snakeid-calib-v1")

    n_classes = int(frame["class_id"].max()) + 1
    train_classes = set(frame.loc[frame["split"] == "train", "class_id"])
    val_classes = set(frame.loc[frame["split"] == "val", "class_id"])
    report.update(
        {
            "rows_kept": int(len(frame)),
            "rows_by_split": {k: int(v) for k, v in frame["split"].value_counts().items()},
            "observations_by_split": {k: int(v) for k, v in frame.groupby("split")["obs_key"].nunique().items()},
            "n_classes": n_classes,
            "classes_without_any_image": sorted(set(range(n_classes)) - set(frame["class_id"])),
            "classes_without_training_images": sorted(set(range(n_classes)) - train_classes),
            "classes_without_val": len(set(range(n_classes)) - val_classes),
            "val_classes_not_in_train": sorted(int(c) for c in val_classes - train_classes),
        }
    )
    return CleanResult(frame[OUTPUT_COLUMNS].reset_index(drop=True), report)
