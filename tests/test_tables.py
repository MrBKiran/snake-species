import numpy as np
import pandas as pd
import pytest
import requests

from snakeid.data.priors import class_counts, country_counts, country_prior, load_priors, save_priors
from snakeid.data.species import add_inat_groups, build_species_table
from snakeid.data.taxonomy import JsonCache, family_from_ancestry, lookup_all, parse_gbif, parse_inat
from snakeid.data.venom import add_venom_status, load_official_list, rule_based_status


def _meta() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "obs_key": ["o1", "o1", "o1", "o2", "o3", "o4", "o5"],
            "class_id": [0, 0, 0, 1, 1, 2, 0],
            "code": ["IN", "IN", "IN", "IN", "unknown", "US", "IN"],
            "split": ["train", "train", "train", "train", "train", "val", "calib"],
            "binomial_name": ["Naja naja"] * 3 + ["Ptyas mucosa"] * 2 + ["Crotalus atrox", "Naja naja"],
            "endemic": [False] * 7,
            "file": [f"f{i}.jpg" for i in range(7)],
        }
    )


# ------------------------------------------------------------------------------------------ priors


def test_country_counts_are_per_training_observation():
    codes, counts = country_counts(_meta(), n_classes=3)
    assert codes == ["IN"]  # unknown country, val and calib rows are left out
    assert counts.tolist() == [[1, 1, 0]]  # o1 has three photos but counts once
    assert class_counts(_meta(), 3).tolist() == [1, 2, 0]


def test_country_prior_rows_sum_to_one_and_keep_unseen_species_possible():
    prior = country_prior(np.array([[5, 0, 1], [0, 0, 0]]), alpha=0.5)
    assert np.allclose(prior.sum(axis=1), 1)
    assert prior[0, 0] > prior[0, 2] > prior[0, 1] > 0
    assert np.allclose(prior[1], 1 / 3)  # a country without data gets a flat prior
    with pytest.raises(ValueError):
        country_prior(np.zeros((1, 3)), alpha=0)


def test_priors_round_trip(tmp_path):
    path = tmp_path / "priors.npz"
    save_priors(path, ["IN", "NA"], np.array([[1, 0], [0, 2]], dtype=np.int32), np.array([1, 2]))
    loaded = load_priors(path)
    assert loaded["codes"] == ["IN", "NA"]
    assert loaded["counts"].tolist() == [[1, 0], [0, 2]]
    assert loaded["class_counts"].tolist() == [1, 2]


# ------------------------------------------------------------------------------------------ venom


@pytest.mark.parametrize(
    ("family", "genus", "expected"),
    [
        ("Elapidae", "Naja", True),
        ("Viperidae", "Bitis", True),
        ("Colubridae", "Dispholidus", True),
        ("Lamprophiidae", "Atractaspis", True),
        ("Colubridae", "Ptyas", False),
        ("Pythonidae", "Python", False),
        (None, "Mysteryus", None),
    ],
)
def test_rule_based_venom_status(family, genus, expected):
    status, basis = rule_based_status(family, genus)
    assert status is expected
    assert basis


def test_official_list_overrides_rule(tmp_path):
    (tmp_path / "venomous_status_list.csv").write_text(
        "binomial_name,MIVS\nNaja naja,1\nToxicocalamus preussi,0\n", encoding="utf-8"
    )
    official = load_official_list(tmp_path)
    species = pd.DataFrame(
        {
            "binomial_name": ["Naja naja", "Toxicocalamus preussi", "Python regius"],
            "family": ["Elapidae", "Elapidae", "Pythonidae"],
            "genus": ["Naja", "Toxicocalamus", "Python"],
        }
    )
    out = add_venom_status(species, official)
    assert out["venomous"].tolist() == [True, False, False]
    assert out["venomous_rule"].tolist() == [True, True, False]
    assert out["venom_basis"].iloc[1] == "official list (venomous_status_list.csv)"
    assert out["venom_basis"].iloc[2].startswith("rule")


def test_species_table_counts_and_venom():
    taxonomy = pd.DataFrame(
        {
            "binomial_name": ["Naja naja", "Ptyas mucosa", "Crotalus atrox"],
            "family": ["Elapidae", "Colubridae", "Viperidae"],
            "genus": ["Naja", "Ptyas", "Crotalus"],
            "common_name": ["Indian Cobra", "Oriental Ratsnake", "Western Diamond-backed Rattlesnake"],
            "inat_id": [27012, 28277, 30764],
            "inat_name": ["Naja naja", "Ptyas mucosa", "Crotalus atrox"],
        }
    )
    table = build_species_table(_meta(), taxonomy)
    assert table["class_id"].tolist() == [0, 1, 2]
    assert table.loc[0, ["n_obs_train", "n_img_train", "n_obs_calib", "n_obs_val"]].tolist() == [1, 3, 1, 0]
    assert table.loc[1, "n_obs_train"] == 2
    assert table.loc[1, "top_countries"] == "IN:1"
    assert table["venomous"].tolist() == [True, False, True]
    assert table["inat_canonical"].tolist() == [True, True, True]


def test_inat_groups_send_new_photos_to_the_class_with_inaturalists_name():
    table = pd.DataFrame(
        {
            "class_id": [0, 1, 2, 3, 4, 5],
            "binomial_name": ["Sonora annulata", "Chionactis annulata", "Elaphe guttata", "Argyrogena fasciolata",
                              "Lycodon anamallensis", "Unknownia snakei"],
            "inat_id": [1424683, 1424683, 36246, 1367260, 1367260, None],
            "inat_name": ["Sonora annulata", "Sonora annulata", "Pantherophis guttatus", "Lycodon fasciolatus",
                          "Lycodon fasciolatus", None],
        }
    )
    out = add_inat_groups(table)
    assert out["inat_group_size"].tolist() == [2, 2, 1, 2, 2, 1]
    # the old name points to the current one; a renamed species alone keeps itself; an unresolved pair stays apart
    assert out["canonical_class_id"].tolist() == [0, 0, 2, 3, 4, 5]
    assert out["inat_canonical"].tolist() == [True, False, True, False, False, False]


# ------------------------------------------------------------------------------------------ taxonomy


def test_parse_gbif():
    sample = {  # GBIF's backbone puts snakes in class Squamata and gives no order
        "usageKey": 2442983, "matchType": "EXACT", "status": "ACCEPTED", "rank": "SPECIES", "species": "Naja naja",
        "kingdom": "Animalia", "phylum": "Chordata", "class": "Squamata", "family": "Elapidae", "genus": "Naja",
    }
    parsed = parse_gbif(sample)
    assert parsed["family"] == "Elapidae" and parsed["family_source"] == "gbif"
    assert parsed["gbif_key"] == 2442983
    assert parse_gbif({"matchType": "NONE"}) is None


@pytest.mark.parametrize(
    "answer",
    [  # real matches from the first build: same-named insects
        {"matchType": "HIGHERRANK", "class": "Insecta", "order": "Lepidoptera", "family": "Tortricidae"},  # Mesotes strigatus
        {"matchType": "FUZZY", "class": "Insecta", "order": "Coleoptera", "family": "Carabidae"},  # Tachymenis ocellata
    ],
)
def test_parse_gbif_rejects_matches_that_are_not_squamates(answer):
    assert parse_gbif(answer) is None


def test_family_from_ancestry_only_for_snakes():
    snake = {"ancestors": [{"rank": "order", "name": "Squamata"}, {"rank": "suborder", "name": "Serpentes"},
                           {"rank": "family", "name": "Colubridae"}, {"rank": "genus", "name": "Dibernardia"}]}
    beetle = {"ancestors": [{"rank": "order", "name": "Coleoptera"}, {"rank": "family", "name": "Carabidae"}]}
    assert family_from_ancestry(snake) == "Colubridae"
    assert family_from_ancestry(beetle) is None
    assert family_from_ancestry(None) is None


def test_parse_inat_prefers_exact_active_name_then_synonym():
    response = {
        "results": [
            {"id": 1, "name": "Naja naja", "is_active": False, "preferred_common_name": "old"},
            {"id": 2, "name": "Naja naja", "is_active": True, "preferred_common_name": "Indian Cobra"},
        ]
    }
    assert parse_inat("Naja naja", response)["inat_id"] == 2
    synonym = {
        "results": [
            {"id": 3, "name": "Pantherophis guttatus", "matched_term": "Elaphe guttata", "preferred_common_name": "Corn Snake"}
        ]
    }
    assert parse_inat("Elaphe guttata", synonym)["inat_name"] == "Pantherophis guttatus"
    assert parse_inat("Nothing here", {"results": []}) is None


def test_parse_inat_accepts_only_the_nominate_subspecies_synonym():
    # Real iNaturalist answer for q="Elaphe guttata": two taxa matched through trinomial synonyms.
    response = {
        "results": [
            {"id": 73884, "name": "Pantherophis emoryi", "matched_term": "Elaphe guttata emoryi"},
            {"id": 73887, "name": "Pantherophis guttatus", "matched_term": "Elaphe guttata guttata"},
        ]
    }
    assert parse_inat("Elaphe guttata", response)["inat_id"] == 73887


def test_lookup_all_uses_the_cache_and_retries_only_failures(tmp_path):
    calls = []

    def fetch(name):
        calls.append(name)
        if name == "bad":
            raise requests.ConnectionError("offline")
        return {"family": "Elapidae"} if name == "Naja naja" else None

    names = ["Naja naja", "Unknownus", "bad"]
    first = lookup_all(names, JsonCache(tmp_path / "cache.json"), fetch, interval_s=0, label="test")
    assert first == {"Naja naja": {"family": "Elapidae"}, "Unknownus": None, "bad": None}

    again = lookup_all(names, JsonCache(tmp_path / "cache.json"), fetch, interval_s=0, label="test")
    assert calls == ["Naja naja", "Unknownus", "bad", "bad"]  # only the failed lookup is repeated
    assert again["Naja naja"] == {"family": "Elapidae"}
