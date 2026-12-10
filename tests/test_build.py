"""The whole data build on the fake dataset, with the GBIF / iNaturalist lookups replaced (no network)."""
import json

import numpy as np
import pandas as pd
import pytest

from snakeid.data import build
from snakeid.data.taxonomy import TAXONOMY_COLUMNS

FAMILIES = {"Bitis arietans": "Viperidae", "Natrix natrix": "Colubridae", "Python regius": "Pythonidae"}


def _fake_taxonomy(names, cache_dir, use_inat=True):
    rows = []
    for name in sorted(set(names)):
        row = dict.fromkeys(TAXONOMY_COLUMNS)
        row.update(binomial_name=name, gbif_match_type="EXACT", family=FAMILIES[name], genus=name.split()[0])
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def processed(fake_dataset, tmp_path, monkeypatch):
    out = tmp_path / "processed"
    monkeypatch.setattr(build, "RAW_DIR", fake_dataset.raw)
    monkeypatch.setattr(build, "PROCESSED_DIR", out)
    monkeypatch.setattr(build, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(build, "build_taxonomy", _fake_taxonomy)
    return out


def test_build_from_metadata_only(processed):
    build.main(["--no-inat"])
    report = json.loads((processed / "build_report.json").read_text(encoding="utf-8"))
    meta = pd.read_parquet(processed / "metadata.parquet")
    species = pd.read_csv(processed / "species_info.csv")

    assert report["images_checked"] is False and report["rows_kept"] == len(meta) == 10
    assert report["val_source"] == "official validation set"
    assert report["venom"]["counts"] == {"False": 2, "True": 1}  # only the puff adder is venomous
    assert list(species["binomial_name"]) == ["Bitis arietans", "Natrix natrix", "Python regius"]
    assert (processed / "species_info.json").exists()
    with np.load(processed / "country_priors.npz", allow_pickle=False) as priors:
        assert "NA" in set(priors["codes"])  # Namibia survives all the way through


def test_build_with_a_photo_folder_drops_missing_photos(processed, fake_dataset):
    build.main(["--no-inat", "--images", str(fake_dataset.images)])
    report = json.loads((processed / "build_report.json").read_text(encoding="utf-8"))
    assert report["images_checked"] is True
    assert report["missing_images"] == 1 and report["rows_kept"] == 9


def test_verify_without_a_photo_folder_is_refused(processed):
    with pytest.raises(SystemExit):
        build.main(["--verify-images"])
