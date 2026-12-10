"""Look up taxonomy and English common names for species names.

GBIF's species-match API gives the family and genus. Only squamate matches are kept, because genus names
are reused across the animal kingdom: "Mesotes" is also a moth, and one fuzzy match landed on a beetle.
The iNaturalist API gives the English common name and the taxon id used to link to species pages; when
GBIF has no family for a species, its iNaturalist ancestry supplies one. Answers are cached in data/cache,
so a rerun only asks about names that are new or whose lookup failed.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

GBIF_MATCH_URL = "https://api.gbif.org/v1/species/match"
INAT_TAXA_URL = "https://api.inaturalist.org/v1/taxa"
USER_AGENT = "snakeid/0.1 (snake species classifier; taxonomy lookups)"
GBIF_INTERVAL_S = 0.1
INAT_INTERVAL_S = 1.0  # iNaturalist asks API clients to stay near one request per second
SNAKE_CLASS = "Squamata"  # GBIF's backbone files snakes under class Squamata, with no order

TAXONOMY_COLUMNS = (
    "gbif_key", "gbif_match_type", "gbif_status", "gbif_rank", "gbif_species",
    "family", "family_source", "genus", "inat_id", "inat_name", "common_name",
)


class JsonCache:
    """A dict saved as JSON, mapping a looked-up name to the API's answer."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = USER_AGENT
    return session


def parse_gbif(response: dict) -> dict | None:
    """The useful part of a GBIF match; None when there is no match or the match is not a squamate."""
    if response.get("matchType") in (None, "NONE") or response.get("class") != SNAKE_CLASS:
        return None
    return {
        "gbif_key": response.get("usageKey"),
        "gbif_match_type": response.get("matchType"),
        "gbif_status": response.get("status"),
        "gbif_rank": response.get("rank"),
        "gbif_species": response.get("species"),
        "family": response.get("family"),
        "family_source": "gbif" if response.get("family") else None,
        "genus": response.get("genus"),
    }


def family_from_ancestry(answer: dict | None) -> str | None:
    """The family in an iNaturalist ancestry, if the taxon is a snake (has Serpentes among its ancestors)."""
    ancestors = (answer or {}).get("ancestors") or []
    if not any(a.get("name") == "Serpentes" for a in ancestors):
        return None
    return next((a.get("name") for a in ancestors if a.get("rank") == "family"), None)


def parse_inat(query: str, response: dict) -> dict | None:
    """Pick the iNaturalist taxon for query.

    In order: an active taxon with exactly that name; a taxon whose synonym is exactly that name; a taxon
    whose synonym is the nominate subspecies ("Elaphe guttata guttata" for "Elaphe guttata"). Other
    subspecies synonyms are ignored: "Elaphe guttata emoryi" is a different species today.
    """
    wanted = query.strip().lower()
    nominate = f"{wanted} {wanted.split()[-1]}"
    results = response.get("results") or []
    match = next(
        (r for r in results if str(r.get("name", "")).lower() == wanted and r.get("is_active", True)), None
    )
    for synonym in (wanted, nominate):
        if match is None:
            match = next((r for r in results if str(r.get("matched_term", "")).lower() == synonym), None)
    if match is None:
        return None
    return {"inat_id": match.get("id"), "inat_name": match.get("name"), "common_name": match.get("preferred_common_name")}


INAT_FIELDS = ("id", "name", "rank", "matched_term", "is_active", "preferred_common_name")


# The fetchers return (trimmed) raw API answers. Those are what gets cached, and they are parsed when
# read, so a better parser also improves names that were looked up earlier.


def fetch_gbif(session: requests.Session, name: str) -> dict:
    # The higher ranks are hints that steer GBIF towards the squamate among same-named taxa.
    params = {"name": name, "kingdom": "Animalia", "phylum": "Chordata", "class": SNAKE_CLASS}
    response = session.get(GBIF_MATCH_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_inat_ancestry(session: requests.Session, taxon_id: str) -> dict:
    response = session.get(f"{INAT_TAXA_URL}/{int(taxon_id)}", timeout=30)
    response.raise_for_status()
    results = response.json().get("results") or []
    ancestors = (results[0].get("ancestors") or []) if results else []
    return {"ancestors": [{"rank": a.get("rank"), "name": a.get("name")} for a in ancestors]}


def fetch_inat(session: requests.Session, name: str) -> dict:
    response = session.get(INAT_TAXA_URL, params={"q": name, "rank": "species", "per_page": 10}, timeout=30)
    response.raise_for_status()
    results = response.json().get("results") or []
    return {"results": [{field: r.get(field) for field in INAT_FIELDS} for r in results]}


def lookup_all(
    names: Iterable[str], cache: JsonCache, fetch: Callable[[str], dict | None], interval_s: float, label: str
) -> dict[str, dict | None]:
    """Look up every name not yet in the cache, politely spaced. Failed lookups are not cached."""
    names = list(dict.fromkeys(names))
    todo = [n for n in names if n not in cache.data]
    if todo:
        print(f"[{label}] looking up {len(todo)} names ({len(names) - len(todo)} cached)", flush=True)
    failures = 0
    last = 0.0
    for i, name in enumerate(todo, 1):
        pause = interval_s - (time.monotonic() - last)
        if pause > 0:
            time.sleep(pause)
        last = time.monotonic()
        try:
            cache.data[name] = fetch(name)
        except (requests.RequestException, ValueError) as exc:  # ValueError: response was not JSON
            failures += 1
            print(f"[{label}] lookup failed for {name!r}: {exc}")
        if i % 100 == 0:
            cache.save()
            print(f"[{label}] {i}/{len(todo)}", flush=True)
    cache.save()
    if failures:
        print(f"[{label}] {failures} lookups failed; run again to retry them")
    return {n: cache.data.get(n) for n in names}


def build_taxonomy(names: Iterable[str], cache_dir: Path, use_inat: bool = True) -> pd.DataFrame:
    names = sorted(set(names))
    session = make_session()
    gbif_raw = lookup_all(  # new cache file: answers asked without the class hint are not reused
        names, JsonCache(cache_dir / "gbif_match_squamata.json"), lambda n: fetch_gbif(session, n), GBIF_INTERVAL_S, "gbif"
    )
    gbif = {name: parse_gbif(raw) if raw else None for name, raw in gbif_raw.items()}

    inat: dict[str, dict | None] = {}
    if use_inat:
        inat_cache = JsonCache(cache_dir / "inat_taxa_raw.json")
        inat_raw = lookup_all(names, inat_cache, lambda n: fetch_inat(session, n), INAT_INTERVAL_S, "inat")
        inat = {name: parse_inat(name, raw) if raw else None for name, raw in inat_raw.items()}
        # Names iNaturalist does not know may be old synonyms: retry with GBIF's accepted name.
        accepted = {
            name: gbif[name]["gbif_species"]
            for name in names
            if inat[name] is None and gbif[name] and gbif[name].get("gbif_species") not in (None, name)
        }
        if accepted:
            found = lookup_all(accepted.values(), inat_cache, lambda n: fetch_inat(session, n), INAT_INTERVAL_S, "inat")
            for name, accepted_name in accepted.items():
                raw = found.get(accepted_name)
                inat[name] = parse_inat(accepted_name, raw) if raw else None
    rows = []
    for name in names:
        row = {column: None for column in TAXONOMY_COLUMNS}
        row.update(gbif.get(name) or {})
        row.update(inat.get(name) or {})
        row["binomial_name"] = name
        if not row["genus"]:
            row["genus"] = name.split()[0]
        rows.append(row)

    # Families GBIF could not give: take them from the species' iNaturalist ancestry.
    no_family = [row for row in rows if not row["family"] and row["inat_id"]]
    if no_family:
        ancestry = lookup_all(
            [str(row["inat_id"]) for row in no_family],
            JsonCache(cache_dir / "inat_ancestry_raw.json"),
            lambda taxon_id: fetch_inat_ancestry(session, taxon_id),
            INAT_INTERVAL_S,
            "inat-family",
        )
        for row in no_family:
            family = family_from_ancestry(ancestry.get(str(row["inat_id"])))
            if family:
                row["family"], row["family_source"] = family, "inaturalist"
    return pd.DataFrame(rows, columns=["binomial_name", *TAXONOMY_COLUMNS])
