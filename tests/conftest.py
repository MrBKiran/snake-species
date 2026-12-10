"""A tiny fake SnakeCLEF dataset on disk, laid out like the real one."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pytest
from PIL import Image

from snakeid.data.sources import METADATA_FILES

HEADER = ["observation_id", "endemic", "binomial_name", "code", "image_path", "class_id", "subset"]

# (observation_id, endemic, binomial_name, code, image_path, class_id)
TRAIN_INAT = [
    ("100", "False", "Bitis arietans", "NA", "2021/Bitis_arietans/1001.jpg", "0"),  # "NA" is Namibia
    ("100", "False", "Bitis arietans", "NA", "2021/Bitis_arietans/1002.jpg", "0"),  # second photo, same snake
    ("101", "False", "Bitis arietans", "ZA", "2021/Bitis_arietans/1011.jpg", "0"),
    ("200", "True", "Natrix natrix", "DE", "2021/Natrix_natrix/2001.jpeg", "1"),
    ("201", "False", "Natrix natrix", "unknown", "2021/Natrix_natrix/2011.jpeg", "1"),
    ("202", "False", "Natrix natrix", "FR", "2021/Natrix_natrix/2021.jpeg", "1"),  # file missing on disk
    ("300", "False", "Python regius", "GH", "2021/Python_regius/3001.png", "2"),
    ("301", "False", "Python regius", "GH", "2021/Python_regius/3011.png", "2"),  # corrupt file
]
TRAIN_HM = [("100", "False", "Bitis arietans", "ZA", "HMP/Bitis_arietans/hm100.jpg", "0")]  # id also used by iNat
VAL = [("100", "False", "Natrix natrix", "DE", "val/Natrix_natrix/9001.jpg", "1")]

# Each source's images sit under a different top folder, as they do in the real archives.
PREFIX = {"train_inat": "SnakeCLEF2023-small_size/", "train_hm": "", "val": "SnakeCLEF2023-val-small_size/"}
MISSING = {"2021/Natrix_natrix/2021.jpeg"}
CORRUPT = {"2021/Python_regius/3011.png"}


@dataclass
class FakeDataset:
    raw: Path
    images: Path


def _write_csv(path: Path, rows: list[tuple], subset: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for row in rows:
            writer.writerow([*row, subset])


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_format = "PNG" if path.suffix.lower() == ".png" else "JPEG"
    Image.new("RGB", (16, 12), (120, 90, 60)).save(path, format=image_format)


@pytest.fixture
def fake_dataset(tmp_path: Path) -> FakeDataset:
    raw = tmp_path / "raw"
    images = tmp_path / "images" / "small"
    raw.mkdir(parents=True)
    tables = {"train_inat": (TRAIN_INAT, "train"), "train_hm": (TRAIN_HM, "train"), "val": (VAL, "val")}
    for source, (rows, subset) in tables.items():
        _write_csv(raw / METADATA_FILES[source], rows, subset)
        for row in rows:
            rel = row[4]
            if rel in MISSING:
                continue
            target = images / (PREFIX[source] + rel)
            if rel in CORRUPT:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"not an image")
            else:
                _write_image(target)
    return FakeDataset(raw=raw, images=images)
