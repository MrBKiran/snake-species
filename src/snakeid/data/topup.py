"""Top up every species with recent iNaturalist photos, and set aside a fresh test set.

SnakeCLEF 2023 stops in 2022, so iNaturalist observations made from 2023 on are new photos, never copies of training
photos. They are found through GBIF, which republishes iNaturalist's research-grade observations with their country,
date and Creative Commons licences. The photos themselves are on iNaturalist's open-data bucket on Amazon S3.

Each species is searched under the name iNaturalist uses today, so the labels are iNaturalist's research-grade
identifications. Observations identified only to a subspecies are not included.

  train  observed 2023-01-01 to 2025-06-30. Up to 300 photos per species: the first photo of as many observations as
         possible, spread over observers, then second photos and so on, at most 4 from one observation.
  test   observed from 2025-07-01, after BioCLIP 2's training data was collected, so the model cannot have seen
         them. Up to 10 observations per species, with up to 3 photos each. Never used for training.

  python -m snakeid.data.topup [--photos-per-species 300] [--test-observations 10] [--workers 3] [--limit N]

GBIF's answers are cached in data/cache/gbif_inat/<window>/, one file per species: an interrupted run resumes, and a
rerun with other limits only chooses again. Delete that folder to search again. Writes to data/processed:
  topup_train.parquet   one row per photo, split "train"
  fresh_test.parquet    one row per photo, split "test"
  topup_report.json     counts, licences and skipped species
The photos are downloaded afterwards with snakeid.data.fetch_photos, on Kaggle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from snakeid.data.taxonomy import SNAKE_CLASS
from snakeid.paths import CACHE_DIR, PROCESSED_DIR

GBIF_OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence/search"
INAT_DATASET_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # "iNaturalist Research-grade Observations" on GBIF
USER_AGENT = "snakeid/0.1 (snake species classifier; iNaturalist top-up)"
# GBIF answered "429 Too Many Requests" to about ten small searches a second; one a second is polite.
GBIF_INTERVAL_S = 1.0
MAX_FAILURES_IN_A_ROW = 10  # then GBIF is refusing requests: stop, and let a later run pick up from the cache
PHOTO_HOST = "inaturalist-open-data.s3.amazonaws.com"
PHOTO_PATH = re.compile(r"/photos/(\d+)/(?:original|large|medium|small)\.([A-Za-z]{3,4})")
PHOTO_EXTENSIONS = ("jpg", "jpeg", "png")
# Creative Commons licences that allow adapting a photo. The NoDerivatives ones are left out.
LICENCES = {"zero": "cc0", "by": "cc-by", "by-sa": "cc-by-sa", "by-nc": "cc-by-nc", "by-nc-sa": "cc-by-nc-sa"}
RECORD_FIELDS = ("catalogNumber", "occurrenceID", "countryCode", "eventDate", "recordedBy", "class")
MEDIA_FIELDS = ("type", "identifier", "license", "rightsHolder", "creator")
MANIFEST_COLUMNS = (
    "file", "split", "source", "obs_key", "observation_id", "class_id", "binomial_name", "code",
    "photo_id", "ext", "position", "licence", "creator", "observed_on",
)

PHOTOS_PER_SPECIES = 300
TEST_OBSERVATIONS = 10
SALT = "snakeid-topup-v1"


@dataclass(frozen=True)
class Window:
    name: str
    event_date: str  # GBIF's eventDate range, both ends included; "*" leaves the end open
    page_size: int  # records asked for per species: the pool the photos are chosen from
    max_photos_per_obs: int


TRAIN = Window("train", "2023-01-01,2025-06-30", 300, 4)
TEST = Window("test", "2025-07-01,*", 30, 3)


# ---------------------------------------------------------------------------------------- GBIF records


def licence_code(url: str | None) -> str | None:
    """'http://creativecommons.org/licenses/by-nc/4.0/' -> 'cc-by-nc'. None for any licence not in LICENCES."""
    if not url:
        return None
    parts = [part for part in urlsplit(url).path.lower().split("/") if part]
    if len(parts) < 2 or parts[0] not in ("licenses", "publicdomain"):
        return None
    return LICENCES.get(parts[1])


def parse_photo(identifier: str | None) -> tuple[int, str] | None:
    """(photo id, extension) of a photo on iNaturalist's open-data bucket; None for any other link."""
    if not identifier:
        return None
    url = urlsplit(identifier)
    match = PHOTO_PATH.fullmatch(url.path)
    if url.scheme not in ("http", "https") or url.netloc != PHOTO_HOST or not match:
        return None
    extension = match.group(2).lower()
    return (int(match.group(1)), extension) if extension in PHOTO_EXTENSIONS else None


def observation_id(record: dict) -> int | None:
    """iNaturalist's observation id: GBIF's catalogNumber, or the end of the observation's link."""
    link = str(record.get("occurrenceID") or "").rstrip("/").rsplit("/", 1)[-1]
    for value in (str(record.get("catalogNumber") or ""), link):
        if value.isdigit():
            return int(value)
    return None


def photo_rows(records: list[dict]) -> list[dict]:
    """One row per usable photo: on the open-data bucket, under an accepted licence, of a squamate record.

    position counts only usable photos, so 0 is an observation's first usable photo.
    """
    rows = []
    for record in records:
        obs = observation_id(record)
        if obs is None or record.get("class") not in (None, SNAKE_CLASS):
            continue
        country = str(record.get("countryCode") or "").upper()
        position = 0
        for media in record.get("media") or []:
            photo = parse_photo(media.get("identifier"))
            licence = licence_code(media.get("license"))
            if media.get("type") not in (None, "StillImage") or photo is None or licence is None:
                continue
            rows.append(
                {
                    "observation_id": obs,
                    "photo_id": photo[0],
                    "ext": photo[1],
                    "position": position,
                    "licence": licence,
                    "creator": media.get("rightsHolder") or media.get("creator") or record.get("recordedBy") or "",
                    "observer": record.get("recordedBy") or "",
                    "code": country if len(country) == 2 and country != "ZZ" else "unknown",
                    "observed_on": str(record.get("eventDate") or "")[:10] or None,
                }
            )
            position += 1
    return rows


# ---------------------------------------------------------------------------------------- choosing photos


def _draw(value: object) -> str:
    return hashlib.sha1(f"{SALT}:{value}".encode()).hexdigest()


def observation_order(photos: pd.DataFrame) -> list[int]:
    """Observation ids in the order to take them.

    Each observer's first observation, then each observer's second, and so on, in a fixed pseudo-random order, so a
    few prolific observers cannot fill a species' quota.
    """
    obs = photos.drop_duplicates("observation_id")[["observation_id", "observer"]].copy()
    obs["draw"] = obs["observation_id"].map(_draw)
    obs["observer_draw"] = obs["observer"].map(_draw)
    obs = obs.sort_values(["observer_draw", "draw"])
    obs["turn"] = obs.groupby("observer", sort=False).cumcount()
    return obs.sort_values(["turn", "observer_draw", "draw"])["observation_id"].tolist()


def select_train(photos: pd.DataFrame, budget: int, max_per_obs: int = TRAIN.max_photos_per_obs) -> pd.DataFrame:
    """Up to budget photos: the first photo of every observation, in observation_order, then second photos, ..."""
    if photos.empty:
        return photos
    rank = {obs: i for i, obs in enumerate(observation_order(photos))}
    pool = photos[photos["position"] < max_per_obs].copy()
    pool["rank"] = pool["observation_id"].map(rank)
    return pool.sort_values(["position", "rank"]).head(budget).drop(columns="rank")


def select_test(photos: pd.DataFrame, n_observations: int, max_per_obs: int = TEST.max_photos_per_obs) -> pd.DataFrame:
    """The first n_observations in observation_order, with up to max_per_obs photos each."""
    if photos.empty:
        return photos
    chosen = set(observation_order(photos)[:n_observations])
    picked = photos[photos["observation_id"].isin(chosen) & (photos["position"] < max_per_obs)]
    return picked.sort_values(["observation_id", "position"])


# ---------------------------------------------------------------------------------------- searching GBIF


def trim(answer: dict) -> dict:
    """The parts of a GBIF answer the manifests use: about 5% of it (300 full records are about 2 MB)."""
    return {
        "count": answer.get("count"),
        "results": [
            {field: record.get(field) for field in RECORD_FIELDS}
            | {"media": [{field: media.get(field) for field in MEDIA_FIELDS} for media in record.get("media") or []]}
            for record in answer.get("results") or []
        ],
    }


def fetch_pool(session: requests.Session, name: str, window: Window) -> dict:
    """iNaturalist's research-grade records of name observed in window, with photos, as GBIF lists them first."""
    params = {
        "datasetKey": INAT_DATASET_KEY,
        "verbatimScientificName": name,
        "mediaType": "StillImage",
        "eventDate": window.event_date,
        "limit": window.page_size,
    }
    response = session.get(GBIF_OCCURRENCE_URL, params=params, timeout=90)
    response.raise_for_status()
    return trim(response.json())


def pool_path(cache_dir: Path, window: Window, inat_id: object) -> Path:
    return Path(cache_dir) / "gbif_inat" / window.name / f"{int(inat_id)}.json"


def make_gbif_session() -> requests.Session:
    """A session that waits out rate limiting: it honours GBIF's Retry-After and backs off for about two minutes."""
    session = requests.Session()
    retry = Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = USER_AGENT
    return session


class Pacer:
    """Lets requests start at most once every interval_s seconds, across all threads."""

    def __init__(self, interval_s: float, clock=time.monotonic, sleep=time.sleep):
        self.interval_s, self.clock, self.sleep = interval_s, clock, sleep
        self.lock = threading.Lock()
        self.next_start = float("-inf")

    def wait(self) -> None:
        with self.lock:
            now = self.clock()
            delay = self.next_start - now
            self.next_start = max(now, self.next_start) + self.interval_s
        if delay > 0:
            self.sleep(delay)


def fetch_pools(
    species: pd.DataFrame,
    window: Window,
    cache_dir: Path,
    workers: int = 3,
    interval_s: float = GBIF_INTERVAL_S,
) -> dict[int, dict]:
    """GBIF's records for each species, keyed by iNaturalist taxon id: from the cache, or searched and cached.

    Searches start at most once every interval_s seconds. Failed searches are reported and not cached, so running
    again retries them. After MAX_FAILURES_IN_A_ROW failures in a row the remaining searches are skipped.
    """
    wanted = [(int(i), str(n)) for i, n in zip(species["inat_id"], species["inat_name"])]
    todo = [(i, n) for i, n in wanted if not pool_path(cache_dir, window, i).exists()]
    if todo:
        print(f"[{window.name}] searching {len(todo)} species ({len(wanted) - len(todo)} cached)", flush=True)
    local = threading.local()
    pacer = Pacer(interval_s)

    def search(inat_id: int, name: str) -> None:
        if not hasattr(local, "session"):
            local.session = make_gbif_session()
        pacer.wait()
        pool = fetch_pool(local.session, name, window) | {"name": name, "searched_on": date.today().isoformat()}
        path = pool_path(cache_dir, window, inat_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
        part.replace(path)

    failures, in_a_row, done = [], 0, 0
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {executor.submit(search, i, n): n for i, n in todo}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
                in_a_row = 0
            except (requests.RequestException, ValueError, OSError) as exc:  # ValueError: the answer was not JSON
                failures.append(futures[future])
                in_a_row += 1
                print(f"[{window.name}] search failed for {futures[future]!r}: {exc}", flush=True)
                if in_a_row >= MAX_FAILURES_IN_A_ROW:
                    print(f"[{window.name}] {in_a_row} failures in a row: GBIF is refusing requests, so the "
                          f"remaining searches are skipped. Run again later to continue.", flush=True)
                    break
            if done % 100 == 0:
                print(f"[{window.name}] {done}/{len(todo)}", flush=True)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    skipped = len(todo) - done
    if failures or skipped:
        print(f"[{window.name}] {len(failures)} searches failed and {skipped} were skipped; "
              f"run again to retry them", flush=True)

    pools = {}
    for inat_id, _ in wanted:
        path = pool_path(cache_dir, window, inat_id)
        if path.exists():
            pools[inat_id] = json.loads(path.read_text(encoding="utf-8"))
    return pools


# ---------------------------------------------------------------------------------------- manifests


def eligible_species(species: pd.DataFrame) -> pd.DataFrame:
    """Species that get iNaturalist photos: those whose iNaturalist taxon's new photos belong to them.

    Left out: species without an iNaturalist taxon, the other names of a species another class carries
    (inat_canonical False; see species.add_inat_groups), and groups where it is unclear which class they belong to.
    """
    return species[species["inat_id"].notna() & species["inat_canonical"].astype(bool)]


def _manifest(parts: list[pd.DataFrame], split: str, source: str) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=list(MANIFEST_COLUMNS))
    frame = pd.concat(parts, ignore_index=True).drop_duplicates("photo_id")
    frame["split"] = split
    frame["source"] = source
    frame["observation_id"] = frame["observation_id"].astype(str)  # a string, as in metadata.parquet
    frame["obs_key"] = source + ":" + frame["observation_id"]
    # fetch_photos always saves JPEG, so every file ends in .jpg whatever iNaturalist's format
    frame["file"] = frame["binomial_name"].str.replace(" ", "_") + "/" + frame["photo_id"].astype(str) + ".jpg"
    return frame[list(MANIFEST_COLUMNS)].reset_index(drop=True)


def build_manifests(
    species: pd.DataFrame,
    train_pools: dict[int, dict],
    test_pools: dict[int, dict],
    photos_per_species: int = PHOTOS_PER_SPECIES,
    test_observations: int = TEST_OBSERVATIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training top-up and the fresh test set, one row per photo."""
    train_parts, test_parts = [], []
    for row in eligible_species(species).itertuples(index=False):
        inat_id = int(row.inat_id)
        label = {"class_id": int(row.class_id), "binomial_name": row.binomial_name}
        if train_pools.get(inat_id):
            photos = pd.DataFrame(photo_rows(train_pools[inat_id]["results"]))
            if not photos.empty:
                train_parts.append(select_train(photos, photos_per_species).assign(**label))
        if test_pools.get(inat_id):
            photos = pd.DataFrame(photo_rows(test_pools[inat_id]["results"]))
            if not photos.empty:
                test_parts.append(select_test(photos, test_observations).assign(**label))
    return _manifest(train_parts, "train", "inat_topup"), _manifest(test_parts, "test", "inat_fresh")


def _below(counts: pd.Series) -> dict:
    return {f"under_{t}": int((counts < t).sum()) for t in (10, 20, 50, 100)} | {"median": float(counts.median())}


def summarize(
    species: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_pools: dict[int, dict],
    photos_per_species: int,
    test_observations: int,
) -> dict:
    before = species.set_index("class_id")["n_obs_train"]
    added = train.groupby("class_id")["obs_key"].nunique().reindex(before.index, fill_value=0)
    after = before + added
    venomous = species.set_index("class_id")["venomous"].astype(str).str.lower() == "true"

    def part(frame: pd.DataFrame) -> dict:
        return {
            "photos": len(frame),
            "observations": int(frame["obs_key"].nunique()),
            "species": int(frame["class_id"].nunique()),
            "countries": int(frame.loc[frame["code"] != "unknown", "code"].nunique()),
            "licences": {k: int(v) for k, v in frame["licence"].value_counts().items()},
        }

    return {
        "made_on": date.today().isoformat(),
        "source": f"GBIF occurrence search, dataset {INAT_DATASET_KEY} (iNaturalist research-grade observations)",
        "observed": {window.name: window.event_date for window in (TRAIN, TEST)},
        "limits": {
            "photos_per_species": photos_per_species,
            "test_observations_per_species": test_observations,
            "records_searched_per_species": {window.name: window.page_size for window in (TRAIN, TEST)},
        },
        "species": {
            "total": len(species),
            "eligible": len(eligible_species(species)),
            "without_inaturalist_taxon": sorted(species.loc[species["inat_id"].isna(), "binomial_name"]),
            "other_names_or_unclear": sorted(
                species.loc[species["inat_id"].notna() & ~species["inat_canonical"].astype(bool), "binomial_name"]
            ),
        },
        "train_records_available": int(sum(pool.get("count") or 0 for pool in train_pools.values())),
        "train": part(train),
        "test": part(test),
        "training_observations_per_species": {"snakeclef": _below(before), "with_topup": _below(after)},
        "venomous_species_under_20_training_observations": {
            "snakeclef": int((before[venomous] < 20).sum()),
            "with_topup": int((after[venomous] < 20).sum()),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos-per-species", type=int, default=PHOTOS_PER_SPECIES)
    parser.add_argument("--test-observations", type=int, default=TEST_OBSERVATIONS)
    parser.add_argument(
        "--workers", type=int, default=3, help="parallel GBIF searches, 1 to 6 (default 3); all share one start a second"
    )
    parser.add_argument("--limit", type=int, help="trial run: only the first N species, and nothing is written")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6")

    species = pd.read_csv(PROCESSED_DIR / "species_info.csv")
    if "inat_canonical" not in species.columns:
        raise SystemExit("species_info.csv is older than this code: run  python -m snakeid.data.build  first")
    chosen = eligible_species(species)
    if args.limit:
        chosen = chosen.head(args.limit)

    print(f"1/3 searching GBIF: {len(chosen)} species observed {TRAIN.event_date}", flush=True)
    train_pools = fetch_pools(chosen, TRAIN, CACHE_DIR, args.workers)
    print(f"2/3 searching GBIF: the same species observed {TEST.event_date}", flush=True)
    test_pools = fetch_pools(chosen, TEST, CACHE_DIR, args.workers)
    print("3/3 choosing photos", flush=True)
    train, test = build_manifests(chosen, train_pools, test_pools, args.photos_per_species, args.test_observations)
    report = summarize(species, train, test, train_pools, args.photos_per_species, args.test_observations)

    if args.limit:
        print(json.dumps({key: report[key] for key in ("train", "test")}, indent=1))
        print("trial run: nothing written")
        return
    train.to_parquet(PROCESSED_DIR / "topup_train.parquet", index=False)
    test.to_parquet(PROCESSED_DIR / "fresh_test.parquet", index=False)
    report_path = PROCESSED_DIR / "topup_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    per_species = report["training_observations_per_species"]
    print(
        f"\ntraining top-up: {report['train']['photos']} photos of {report['train']['observations']} observations, "
        f"{report['train']['species']} species\n"
        f"fresh test set: {report['test']['photos']} photos of {report['test']['observations']} observations, "
        f"{report['test']['species']} species\n"
        f"training observations per species, SnakeCLEF -> with top-up: median {per_species['snakeclef']['median']:.0f}"
        f" -> {per_species['with_topup']['median']:.0f}; species under 20: {per_species['snakeclef']['under_20']}"
        f" -> {per_species['with_topup']['under_20']}\nreport: {report_path}"
    )


if __name__ == "__main__":
    main()
