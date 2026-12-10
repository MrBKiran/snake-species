import pandas as pd
import pytest

from snakeid.data.metadata import clean, hold_out, label_problems, load_metadata
from snakeid.data.sources import METADATA_FILES


def test_namibia_country_code_is_not_read_as_missing(fake_dataset):
    meta = load_metadata(fake_dataset.raw)
    assert "NA" in set(meta["code"])
    assert "unknown" in set(meta["code"])


def test_observation_keys_are_unique_per_source(fake_dataset):
    meta = load_metadata(fake_dataset.raw)
    assert {"train_inat:100", "train_hm:100", "val:100"} <= set(meta["obs_key"])
    assert set(meta.loc[meta["source"] == "val", "split"]) == {"val"}


def test_clean_resolves_each_source_and_drops_missing_images(fake_dataset):
    result = clean(fake_dataset.raw, fake_dataset.images)
    assert result.report["missing_images"] == 1
    assert result.report["image_prefix_by_source"] == {
        "train_hm": "",
        "train_inat": "snakeclef2023-small_size/",
        "val": "snakeclef2023-val-small_size/",
    }
    assert len(result.table) == 9  # 10 rows in the metadata, one image missing
    assert all((fake_dataset.images / f).is_file() for f in result.table["file"])


def test_verify_drops_unreadable_images(fake_dataset):
    result = clean(fake_dataset.raw, fake_dataset.images, verify=True)
    assert result.report["unreadable_images"] == 1
    assert len(result.table) == 8
    assert not result.table["file"].str.endswith("3011.png").any()


def test_clean_without_images_keeps_every_row(fake_dataset):
    result = clean(fake_dataset.raw)
    assert result.report["images_checked"] is False
    assert len(result.table) == 10  # nothing is dropped for being absent from this computer
    assert result.table["file"].equals(result.table["image_path"])
    assert result.report["val_source"] == "official validation set"
    with pytest.raises(ValueError):
        clean(fake_dataset.raw, verify=True)  # decoding photos needs a folder of photos


def test_only_the_inat_training_metadata_is_required(fake_dataset):
    (fake_dataset.raw / METADATA_FILES["train_hm"]).unlink()
    (fake_dataset.raw / METADATA_FILES["val"]).unlink()
    result = clean(fake_dataset.raw)
    assert set(result.table["source"]) == {"train_inat"}
    assert result.report["val_source"].startswith("held out from training")
    # Every fake species has fewer than 5 observations, so none gives any to validation.
    assert "val" not in result.report["rows_by_split"]


def _synthetic_split_frame() -> pd.DataFrame:
    rows = [
        {"obs_key": f"train_inat:{cls}-{i}", "class_id": cls, "split": "train"}
        for cls, n_obs in ((0, 200), (1, 5), (2, 4))
        for i in range(n_obs)
        for _photo in range(2)
    ]
    rows.append({"obs_key": "val:1", "class_id": 0, "split": "val"})
    return pd.DataFrame(rows)


def _observations(frame: pd.DataFrame, split: str) -> pd.Series:
    return frame[frame["split"] == split].groupby("class_id")["obs_key"].nunique()


def test_hold_out_takes_a_fixed_share_per_species_and_spares_rare_ones():
    frame = _synthetic_split_frame()
    first = hold_out(frame, "val", fraction=0.1, min_train_obs=5, salt="test")
    second = hold_out(frame, "val", fraction=0.1, min_train_obs=5, salt="test")

    assert first["split"].equals(second["split"])  # the same on every run
    assert (first.groupby("obs_key")["split"].nunique() == 1).all()  # photos of one snake stay together
    held = _observations(first, "val")
    assert held[0] == 21  # 20 of 200 observations, plus the official val row already there
    assert held[1] == 1  # 5 observations: at least one
    assert 2 not in held  # 4 observations: below the minimum, so all stay in training
    assert first.loc[frame["split"] == "val", "split"].eq("val").all()


def test_calibration_is_taken_from_what_is_left_for_training():
    val = hold_out(_synthetic_split_frame(), "val", fraction=0.1, min_train_obs=5, salt="test")
    both = hold_out(val, "calib", fraction=0.03, min_train_obs=10, salt="calib")
    calib = _observations(both, "calib")
    assert calib.to_dict() == {0: 5}  # 3 % of the 180 left: round(5.4); the rare species give nothing
    assert _observations(both, "val").equals(_observations(val, "val"))


def test_label_problems_flags_inconsistent_names():
    frame = pd.DataFrame(
        {
            "class_id": [0, 0, 1],
            "binomial_name": ["Naja naja", "Naja najja", "Naja naja"],
            "obs_key": ["a", "b", "c"],
        }
    )
    problems = label_problems(frame)
    assert problems["classes_with_several_names"] == [0]
    assert problems["names_with_several_classes"] == ["Naja naja"]
