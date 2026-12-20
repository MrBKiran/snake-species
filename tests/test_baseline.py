import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import snakeid.bioclip
from snakeid.baseline import evaluate_manifest, main, observation_means, train_linear_head
from snakeid.embed import embed_manifest, load_embeddings
from snakeid.metrics import scores
from test_predictor import SPECIES, FakeEncoder, _predictor


class CountingEncoder:
    """An image's embedding is its mean colour, so the answers are easy to read."""

    def __init__(self):
        self.seen = 0

    def encode_images(self, images):
        self.seen += len(images)
        means = np.array([np.asarray(i, dtype=np.float32).mean(axis=(0, 1)) for i in images])
        return means / np.linalg.norm(means, axis=1, keepdims=True)


def _photo(path, colour):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), colour).save(path)


def test_embed_manifest_writes_shards_resumes_and_counts_missing(tmp_path):
    images, out = tmp_path / "images", tmp_path / "out"
    _photo(images / "a" / "1.jpg", (255, 0, 0))
    _photo(images / "a" / "2.jpg", (0, 255, 0))
    _photo(images / "b" / "3.jpg", (0, 0, 255))
    manifest = pd.DataFrame({"file": ["a/1.jpg", "a/2.jpg", "b/3.jpg", "b/missing.jpg", "a/1.jpg"]})
    encoder = CountingEncoder()
    summary = embed_manifest(manifest, images, encoder, out, shard_size=2)
    assert summary == {"listed": 4, "already_there": 0, "embedded": 3, "failed": 1}
    files, vectors = load_embeddings(out)
    assert sorted(files) == ["a/1.jpg", "a/2.jpg", "b/3.jpg"] and vectors.shape == (3, 3)
    assert np.argmax(vectors[files.index("a/1.jpg")]) == 0
    again = embed_manifest(manifest, images, encoder, out, shard_size=2)
    assert again == {"listed": 4, "already_there": 3, "embedded": 0, "failed": 1} and encoder.seen == 3


def test_embed_manifest_refuses_paths_outside_the_folder(tmp_path):
    with pytest.raises(ValueError):
        embed_manifest(pd.DataFrame({"file": ["../x.jpg"]}), tmp_path, CountingEncoder(), tmp_path / "out")


def test_observation_means_average_the_photos_of_one_snake():
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    means, keys = observation_means(probs, ["o1", "o1", "o2"])
    assert keys == ["o1", "o2"] and means.tolist() == [[0.5, 0.5], [0.0, 1.0]]


def test_scores_report_venomous_misses_separately():
    venomous = np.array([True, False, False])
    truth = np.array([0, 0, 1, 2])
    ranked = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.5, 0.3, 0.2]])
    warned = np.array([True, False, False, True])
    out = scores(ranked, truth, venomous, warned, k=2)
    assert out["observations"] == 4 and out["species"] == 3
    assert out["top1"] == 0.5 and out["top2"] == 0.75
    assert out["venomous_top1_harmless"] == 0.5  # one of the two venomous snakes was named a harmless species
    assert out["venomous_not_warned"] == 0.5
    assert out["harmless_warned"] == 0.5
    assert 0 < out["macro_f1"] < 1


def test_evaluate_manifest_scores_per_observation_with_and_without_country():
    predictor = _predictor({"codes": ["IN"], "counts": np.array([[100, 0, 0, 1]])})
    manifest = pd.DataFrame(
        {
            "file": ["1.jpg", "2.jpg", "3.jpg"],
            "class_id": [0, 0, 1],  # class 1 is merged into the sand snake species
            "obs_key": ["a", "a", "b"],
            "code": ["IN", "IN", "unknown"],
        }
    )
    vectors = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    report = evaluate_manifest(predictor, ["1.jpg", "2.jpg", "3.jpg"], vectors, manifest)
    assert report["photos"] == 3
    assert report["without_country"]["observations"] == 2
    assert report["without_country"]["top1"] == 1.0 and report["with_country"]["top1"] == 1.0


def test_commands_train_a_head_and_score_with_it(tmp_path, monkeypatch, capsys):
    """The commands the Kaggle notebook runs, on made-up files; only BioCLIP itself is replaced."""
    processed, embeddings = tmp_path / "processed", tmp_path / "emb"
    processed.mkdir()
    embeddings.mkdir()
    SPECIES.to_csv(processed / "species_info.csv", index=False)
    np.savez(
        processed / "country_priors.npz",
        codes=np.array(["IN"]),
        counts=np.array([[100, 0, 0, 1]]),
        class_counts=np.array([100, 0, 0, 1]),
    )
    files = [f"{i}.jpg" for i in range(6)]
    np.savez(embeddings / "shard_00000.npz", files=np.array(files), vectors=np.tile(np.eye(3), (2, 1)))
    manifest = pd.DataFrame(
        {
            "file": files,
            "class_id": [0, 1, 3] * 2,
            "obs_key": list("abcdef"),
            "code": ["IN"] * 6,
            "split": ["train"] * 3 + ["val"] * 3,
        }
    )
    manifest.to_parquet(tmp_path / "manifest.parquet")
    monkeypatch.setattr(snakeid.bioclip, "BioClip", lambda model_dir, device: FakeEncoder())
    common = [
        "--embeddings", str(embeddings), "--manifest", str(tmp_path / "manifest.parquet"),
        "--processed", str(processed), "--model", str(tmp_path / "model"),
    ]
    head = tmp_path / "linear_head.npz"

    main(["train-head", *common, "--out", str(head), "--epochs", "2"])
    main(["evaluate", *common, "--split", "val", "--head", str(head), "--report", str(tmp_path / "report.json")])

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["model"] == "linear head" and report["photos"] == 3
    assert report["without_country"]["top1"] == 1.0
    assert "3 training photos" in capsys.readouterr().out


def test_train_linear_head_learns_separable_species_despite_imbalance():
    rng = np.random.default_rng(0)
    centres = np.eye(8, dtype=np.float32)[:3]

    def sample(counts):
        labels = np.repeat(np.arange(3), counts)
        vectors = centres[labels] + 0.1 * rng.standard_normal((len(labels), 8)).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True), labels

    vectors, labels = sample([200, 20, 4])
    start = np.zeros_like(centres)  # learnt from the data alone
    weights, bias = train_linear_head(vectors, labels, start, scale=10.0, epochs=30, batch_size=32, lr=0.01)
    held_out, truth = sample([30, 30, 30])
    assert ((held_out @ weights.T + bias).argmax(axis=1) == truth).mean() > 0.95
