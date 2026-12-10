"""Per-species table: names, taxonomy, venomous status, and how much data each species has."""
from __future__ import annotations

import pandas as pd

from snakeid.data.venom import add_venom_status


def _split_counts(meta: pd.DataFrame, split: str) -> pd.DataFrame:
    part = meta[meta["split"] == split]
    counts = part.groupby("class_id").agg(n_obs=("obs_key", "nunique"), n_img=("file", "size"))
    return counts.add_suffix(f"_{split}")


def _top_countries(train: pd.DataFrame, k: int = 5) -> pd.Series:
    """'US:120;MX:40' style summary of where each species was observed (training observations)."""

    def summary(codes: pd.Series) -> str:
        return ";".join(f"{code}:{n}" for code, n in codes.value_counts().head(k).items())

    return train.groupby("class_id")["code"].apply(summary)


def build_species_table(
    meta: pd.DataFrame, taxonomy: pd.DataFrame, official_venom: pd.DataFrame | None = None
) -> pd.DataFrame:
    n_classes = int(meta["class_id"].max()) + 1
    names = meta.groupby("class_id")["binomial_name"].agg(lambda s: s.value_counts().index[0])

    table = pd.DataFrame({"class_id": range(n_classes)})
    table["binomial_name"] = table["class_id"].map(names)
    for split in ("train", "calib", "val"):
        table = table.join(_split_counts(meta, split), on="class_id")
    count_columns = [c for c in table.columns if c.startswith("n_")]
    table[count_columns] = table[count_columns].fillna(0).astype(int)

    located = meta[(meta["split"] == "train") & (meta["code"] != "unknown")].drop_duplicates("obs_key")
    table["n_countries_train"] = table["class_id"].map(located.groupby("class_id")["code"].nunique()).fillna(0).astype(int)
    table["top_countries"] = table["class_id"].map(_top_countries(located)).fillna("")
    table["endemic"] = table["class_id"].map(meta.groupby("class_id")["endemic"].any()).fillna(False).astype(bool)

    table = table.merge(taxonomy, on="binomial_name", how="left")
    table["genus"] = table["genus"].fillna(table["binomial_name"].str.split().str[0])
    return add_inat_groups(add_venom_status(table, official_venom))


def add_inat_groups(table: pd.DataFrame) -> pd.DataFrame:
    """Mark classes that iNaturalist treats as one species.

    SnakeCLEF lists some species twice: under an old and a new name (Chionactis annulata and Sonora annulata), in two
    spellings (Fowlea asperrimus and Fowlea asperrima), or as two species iNaturalist has since merged. Such classes
    share an iNaturalist taxon.

    inat_group_size     how many classes share this class's iNaturalist taxon (1 when it shares none)
    canonical_class_id  the class in the group that carries iNaturalist's current name; the class itself when it
                        shares no taxon, or when no class in its group carries that name
    inat_canonical      True for the class that new iNaturalist photos of its taxon belong to: one that shares no
                        taxon, or the one carrying iNaturalist's name. False for the other names, and for every class
                        of a group where none carries iNaturalist's name, since the photos could belong to any of them
    """
    out = table.copy()
    has_taxon = out["inat_id"].notna()
    size = out.groupby("inat_id")["class_id"].transform("size")
    out["inat_group_size"] = size.where(has_taxon, 1).fillna(1).astype(int)
    named = out[has_taxon & (out["binomial_name"] == out["inat_name"])].drop_duplicates("inat_id")
    canonical = out["inat_id"].map(named.set_index("inat_id")["class_id"])
    alone = out["inat_group_size"] == 1
    out["canonical_class_id"] = canonical.where(~alone).fillna(out["class_id"]).astype(int)
    out["inat_canonical"] = has_taxon & (alone | (canonical == out["class_id"]))
    return out
