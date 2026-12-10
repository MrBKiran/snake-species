"""Venomous status per species.

Preferred source: an official list shipped with the dataset (any CSV under data/raw whose name
contains "venom", with a species column and a venomous flag). Without one, a conservative rule on
family and genus is used, and every row says which basis it came from (`venom_basis`):

  * all front-fanged snakes: Elapidae (cobras, kraits, mambas, coral and sea snakes), Viperidae
    (vipers, pit vipers) and Atractaspididae (stiletto snakes);
  * rear-fanged genera with recorded fatal envenomations: Dispholidus (boomslang), Thelotornis
    (twig snakes), Rhabdophis (keelbacks).

The rule leans towards "venomous". A few small elapids are harmless to people, but in this app a false
alarm costs far less than a missed venomous snake. Mildly venomous rear-fanged colubrids are not flagged.
The rule is provisional: check it against an authoritative source (e.g. WHO) before anyone relies on it.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DANGEROUS_FAMILIES = {
    "Elapidae": "front-fanged: cobras, kraits, mambas, coral snakes, sea snakes",
    "Viperidae": "front-fanged: vipers and pit vipers",
    "Atractaspididae": "front-fanged: stiletto snakes / burrowing asps",
}
DANGEROUS_GENERA = {
    "Atractaspis": "stiletto snakes (front-fanged; some taxonomies place them in Lamprophiidae)",
    "Dispholidus": "boomslang: fatal envenomations recorded",
    "Thelotornis": "twig snakes: fatal envenomations recorded",
    "Rhabdophis": "keelbacks: fatal envenomations recorded",
}
NAME_COLUMNS = ("binomial_name", "species", "binomial", "scientific_name")
FLAG_COLUMNS = ("mivs", "venomous", "is_venomous", "venom", "venomous_status")
TRUE_VALUES = frozenset({"true", "1", "yes", "y", "t", "venomous"})


def rule_based_status(family: str | None, genus: str | None) -> tuple[bool | None, str]:
    if genus in DANGEROUS_GENERA:
        return True, f"rule: genus {genus}"
    if family in DANGEROUS_FAMILIES:
        return True, f"rule: family {family}"
    if not family:
        return None, "unknown: no taxonomy match"
    return False, f"rule: {family} is not a front-fanged family"


def load_official_list(raw_dir: Path) -> pd.DataFrame | None:
    """Return (binomial_name, venomous) from an official list, if one was downloaded."""
    for path in sorted(raw_dir.rglob("*.csv")):
        if "venom" not in path.name.lower():
            continue
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        lower = {column.lower(): column for column in frame.columns}
        name_column = next((lower[c] for c in NAME_COLUMNS if c in lower), None)
        flag_column = next((lower[c] for c in FLAG_COLUMNS if c in lower), None)
        if name_column and flag_column:
            listed = pd.DataFrame(
                {
                    "binomial_name": frame[name_column].str.strip(),
                    "venomous": frame[flag_column].str.strip().str.lower().isin(TRUE_VALUES),
                }
            )
            listed.attrs["source"] = path.name
            return listed
        print(f"[warn] {path.name} looks like a venom list, but its columns were not recognised: {list(frame.columns)}")
    return None


def _text_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def add_venom_status(species: pd.DataFrame, official: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add `venomous` (True / False / <NA>), `venomous_rule` and `venom_basis` to a table with
    binomial_name, family and genus. An official list, when given, overrides the rule."""
    out = species.copy()
    statuses = [
        rule_based_status(_text_or_none(family), _text_or_none(genus))
        for family, genus in zip(out["family"], out["genus"])
    ]
    out["venomous_rule"] = pd.array([status for status, _ in statuses], dtype="boolean")
    out["venomous"] = out["venomous_rule"].copy()
    out["venom_basis"] = [basis for _, basis in statuses]
    if official is not None:
        flags = dict(zip(official["binomial_name"], official["venomous"]))
        listed = out["binomial_name"].isin(list(flags))
        out.loc[listed, "venomous"] = out.loc[listed, "binomial_name"].map(flags).astype("boolean")
        out.loc[listed, "venom_basis"] = f"official list ({official.attrs.get('source', 'csv')})"
    return out
