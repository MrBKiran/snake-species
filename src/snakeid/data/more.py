"""Training photos beyond topup's limits: a higher cap per species, and older observations SnakeCLEF does not have.

  python -m snakeid.data.more

Writes data/processed/topup_extra.parquet, with topup_train.parquet's columns and none of its photos. topup_train
and fresh_test stay as they are, so scores on the test set stay comparable. Run snakeid.data.topup first.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from snakeid.data import topup
from snakeid.paths import CACHE_DIR, PROCESSED_DIR

CAP = 1000  # photos per species, counting those topup_train already has
OLDER = topup.Window("older", "*,2022-12-31", CAP, 4)  # before topup's window: SnakeCLEF has only some of these
DEEP_TRAIN = topup.Window("train_deep", topup.TRAIN.event_date, CAP, 4)
DEEP_RECENT = topup.Window("recent_deep", topup.RECENT.event_date, CAP, 3)


def extra_photos(photos: pd.DataFrame, used_obs: set, used_photos: set, test_obs: set, budget: int) -> pd.DataFrame:
    """Up to budget new photos of one species, from every record found for it.

    Left out: used_obs (SnakeCLEF's, any split), used_photos, and the test observations with any other by the same
    observer on the same day.
    """
    if photos.empty or budget <= 0:
        return photos.iloc[0:0]
    photos = photos.drop_duplicates("photo_id")
    photos = topup.without_test(photos, photos[photos["observation_id"].isin(test_obs)])
    photos = photos[~photos["observation_id"].isin(used_obs) & ~photos["photo_id"].isin(used_photos)]
    return topup.select_train(photos, budget)


def _count(window: topup.Window, inat_id: int) -> int:
    path = topup.pool_path(CACHE_DIR, window, inat_id)
    return (topup.json.loads(path.read_text(encoding="utf-8")).get("count") or 0) if path.exists() else 0


def main() -> None:
    species = topup.eligible_species(pd.read_csv(PROCESSED_DIR / "species_info.csv"))
    subspecies = topup.fetch_subspecies(species, CACHE_DIR / "inat_subspecies.json")
    species = species.assign(
        search_names=[[str(n), *subspecies[int(i)]] for i, n in zip(species["inat_id"], species["inat_name"])]
    )
    chosen = pd.read_parquet(PROCESSED_DIR / "topup_train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "fresh_test.parquet")
    clef = pd.read_parquet(PROCESSED_DIR / "metadata.parquet")  # every SnakeCLEF photo is from iNaturalist
    used_obs = set(clef["observation_id"].astype(int))
    used_photos = {int(Path(p).stem) for p in clef["image_path"] if Path(p).stem.isdigit()}
    used_photos |= set(chosen["photo_id"]) | set(test["photo_id"])
    test_obs = set(test["observation_id"].astype(int))

    counts = {w.name: species["inat_id"].map(lambda i, w=w: _count(w, i)) for w in (topup.TRAIN, topup.RECENT)}
    windows = {
        DEEP_TRAIN: species[counts["train"] > topup.TRAIN.page_size],
        DEEP_RECENT: species[counts["recent"] > topup.RECENT.page_size],
        OLDER: species[counts["train"] + counts["recent"] < CAP],
    }
    pools = {}
    for window, wanted in windows.items():
        pools[window] = topup.complete_pools(wanted, window, CACHE_DIR, workers=2)
        topup.require_complete(wanted, {window.name: pools[window]})
    for window in (topup.TRAIN, topup.RECENT):
        pools[window] = topup.fetch_pools(species, window, CACHE_DIR)  # cached by topup

    have = chosen.groupby("class_id").size()
    parts = []
    for row in species.itertuples(index=False):
        inat_id = int(row.inat_id)
        records = [r for found in pools.values() for r in (found.get(inat_id) or {}).get("results") or []]
        photos = extra_photos(
            pd.DataFrame(topup.photo_rows(records)), used_obs, used_photos, test_obs,
            CAP - int(have.get(row.class_id, 0)),
        )
        if not photos.empty:
            parts.append(photos.assign(class_id=int(row.class_id), binomial_name=row.binomial_name))
    extra = topup._manifest(parts, "train", "inat_topup")
    extra.to_parquet(PROCESSED_DIR / "topup_extra.parquet", index=False)
    older = int((extra["observed_on"].fillna("9999") < "2023").sum())
    print(f"{len(extra)} more photos of {extra['obs_key'].nunique()} observations, {extra['class_id'].nunique()} "
          f"species; {older} of the photos are from before 2023")


if __name__ == "__main__":
    main()
