"""The species the model predicts: SnakeCLEF's 1,784 classes with same-species groups merged (1,753).

SnakeCLEF lists some species twice (an old and a new name, two spellings). species_info.csv links each class to the
one carrying iNaturalist's current name (canonical_class_id); those classes are predicted as one species here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LINEAGE = "Animalia Chordata Reptilia Squamata"


@dataclass(frozen=True)
class Species:
    class_id: int  # the group's canonical SnakeCLEF class
    name: str  # iNaturalist's current name, else SnakeCLEF's
    common_name: str | None
    family: str | None
    venomous: bool  # unknown counts as venomous
    inat_id: int | None
    members: tuple[int, ...]  # the SnakeCLEF class ids this species covers
    other_names: tuple[str, ...]  # SnakeCLEF names of those classes that differ from name


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


@dataclass(frozen=True)
class ClassTable:
    species: tuple[Species, ...]
    group_of_class: np.ndarray  # SnakeCLEF class_id -> index into species
    venomous: np.ndarray  # per species

    def __len__(self) -> int:
        return len(self.species)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "ClassTable":
        """Build from species_info: one row per SnakeCLEF class, class ids 0 to n-1."""
        rows = frame.sort_values("class_id").reset_index(drop=True)
        if rows["class_id"].tolist() != list(range(len(rows))):
            raise ValueError("species_info must have one row for every class id from 0 to n-1")
        species, group_of_class = [], np.zeros(len(rows), dtype=np.int64)
        for index, (canonical, members) in enumerate(rows.groupby("canonical_class_id", sort=True)):
            head = rows.iloc[int(canonical)]
            # iNaturalist's name only where it clearly means this class: not for a pair it can't tell apart
            current = _text(head["inat_name"]) if head["inat_canonical"] else None
            name = current or head["binomial_name"]
            ids = tuple(int(i) for i in members["class_id"])
            group_of_class[list(ids)] = index
            flags = [str(flag).strip().lower() for flag in members["venomous"]]
            species.append(
                Species(
                    class_id=int(canonical),
                    name=name,
                    common_name=_text(head["common_name"]),
                    family=_text(head["family"]),
                    venomous=any(flag != "false" for flag in flags),
                    inat_id=None if pd.isna(head["inat_id"]) else int(head["inat_id"]),
                    members=ids,
                    other_names=tuple(sorted({n for n in members["binomial_name"] if n != name})),
                )
            )
        venomous = np.array([s.venomous for s in species], dtype=bool)
        return cls(tuple(species), group_of_class, venomous)

    @classmethod
    def load(cls, species_info_csv: Path) -> "ClassTable":
        return cls.from_frame(pd.read_csv(species_info_csv))

    def merge_counts(self, counts: np.ndarray) -> np.ndarray:
        """Sum counts whose last axis runs over SnakeCLEF classes into counts over species."""
        counts = np.asarray(counts)
        merged = np.zeros((*counts.shape[:-1], len(self)), dtype=np.int64)
        np.add.at(merged, (..., self.group_of_class), counts)
        return merged


def prompts(species: Species) -> list[str]:
    """Texts describing a species, in the form BioCLIP was trained on: its lineage, with and without common name."""
    taxon = " ".join(part for part in (LINEAGE, species.family, species.name) if part)
    texts = [f"a photo of {taxon}."]
    if species.common_name:
        texts.append(f"a photo of {taxon} with common name {species.common_name}.")
    return texts
