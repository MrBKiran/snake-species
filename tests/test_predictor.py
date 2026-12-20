import numpy as np
import pandas as pd
import pytest

from snakeid.labels import ClassTable, prompts
from snakeid.predictor import VENOM_THRESHOLD, Predictor, text_embeddings

SPECIES = pd.DataFrame(
    {
        "class_id": [0, 1, 2, 3],
        "binomial_name": ["Naja naja", "Chionactis annulata", "Sonora annulata", "Natrix natrix"],
        "inat_name": ["Naja naja", "Sonora annulata", "Sonora annulata", None],
        "common_name": ["Spectacled Cobra", None, "Variable Sandsnake", None],
        "family": ["Elapidae", "Colubridae", "Colubridae", None],
        "venomous": [True, False, False, None],
        "inat_id": [1.0, 2.0, 2.0, None],
        "canonical_class_id": [0, 2, 2, 3],
        "inat_canonical": [True, False, True, True],
    }
)


def _table():
    return ClassTable.from_frame(SPECIES)


def test_same_species_classes_are_merged_under_the_current_name():
    table = _table()
    assert [s.name for s in table.species] == ["Naja naja", "Sonora annulata", "Natrix natrix"]
    assert table.species[1].members == (1, 2) and table.species[1].other_names == ("Chionactis annulata",)
    assert table.group_of_class.tolist() == [0, 1, 1, 2]
    assert table.merge_counts(np.array([[1, 2, 3, 4]])).tolist() == [[1, 5, 4]]
    assert table.venomous.tolist() == [True, False, True]  # unknown counts as venomous


def test_a_class_whose_new_name_is_unclear_keeps_its_own():
    frame = SPECIES.assign(inat_name=["Lycodon fasciolatus", "Sonora annulata", "Sonora annulata", None])
    frame.loc[0, "inat_canonical"] = False  # iNaturalist's name also covers another class
    assert ClassTable.from_frame(frame).species[0].name == "Naja naja"


def test_prompts_spell_out_the_taxonomy_and_common_name():
    table = _table()
    cobra = prompts(table.species[0])
    assert cobra[0] == "a photo of Animalia Chordata Reptilia Squamata Elapidae Naja naja."
    assert cobra[1].endswith("Naja naja with common name Spectacled Cobra.")
    assert prompts(table.species[2]) == ["a photo of Animalia Chordata Reptilia Squamata Natrix natrix."]


class FakeEncoder:
    """Photos are already embeddings; texts get a fixed vector per species name."""

    logit_scale = 10.0

    def __init__(self):
        self.encoded_texts = 0

    def encode_images(self, images):
        return np.stack([np.asarray(i, dtype=np.float32) / np.linalg.norm(i) for i in images])

    def encode_texts(self, texts):
        self.encoded_texts += len(texts)
        axis = {"Naja naja": 0, "Sonora annulata": 1, "Natrix natrix": 2}
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row, next(i for name, i in axis.items() if name in text)] = 1
        return out


def _predictor(priors=None, **kwargs):
    encoder = FakeEncoder()
    return Predictor(_table(), np.eye(3, dtype=np.float32), encoder.logit_scale, encoder, priors, **kwargs)


# per SnakeCLEF class: India has many cobras, no sand snakes; Mexico the reverse
PRIORS = {"codes": ["IN", "MX"], "counts": np.array([[100, 0, 0, 1], [0, 50, 50, 1]])}


def test_several_photos_are_averaged():
    result = _predictor().predict([[1, 0, 0], [0, 1, 0]])
    probs = dict(result.top)
    assert probs[0] == pytest.approx(probs[1]) and probs[0] > 0.4


def test_country_prior_moves_an_ambiguous_photo():
    photo = [[1, 1, 0]]  # between cobra and sand snake
    assert _predictor(PRIORS).predict(photo, country="IN").top[0][0] == 0
    assert _predictor(PRIORS).predict(photo, country="MX").top[0][0] == 1
    unknown = dict(_predictor(PRIORS).predict(photo, country="ZZ").top)
    assert unknown[0] == pytest.approx(unknown[1])  # a country without data changes nothing


def test_country_prior_never_switches_off_the_venom_warning():
    photo = [[1.0, 0.9, 0]]
    without = _predictor(PRIORS).predict(photo)
    in_mexico = _predictor(PRIORS).predict(photo, country="MX")  # no cobras recorded there
    assert without.p_venomous > VENOM_THRESHOLD
    assert in_mexico.top[0][0] == 1  # the ranking follows the prior
    assert in_mexico.p_venomous == pytest.approx(without.p_venomous) and in_mexico.warn


def test_harmless_photo_does_not_warn_and_a_flat_one_is_unsure():
    assert not _predictor().predict([[0, 1, 0]]).warn
    assert not _predictor().predict([[0, 1, 0]]).unsure
    assert _predictor().predict([[1, 1, 1]]).unsure


def test_predict_needs_a_photo():
    with pytest.raises(ValueError):
        _predictor().predict([])


def test_text_embeddings_are_computed_once_and_cached(tmp_path):
    encoder, cache = FakeEncoder(), tmp_path / "text.npz"
    first = text_embeddings(encoder, _table(), cache)
    assert first.shape == (3, 3) and np.allclose(np.linalg.norm(first, axis=1), 1)
    computed = encoder.encoded_texts
    assert np.allclose(text_embeddings(encoder, _table(), cache), first)
    assert encoder.encoded_texts == computed
