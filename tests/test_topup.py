import io

import pandas as pd
import pytest
import requests
from PIL import Image

from snakeid.data import more, topup
from snakeid.data.fetch_photos import fetch_all, photo_url, save_photo
from snakeid.data.topup import (
    TRAIN,
    build_manifests,
    fetch_pools,
    licence_code,
    observation_id,
    observation_order,
    parse_photo,
    photo_rows,
    pool_path,
    select_test,
    select_train,
)

OPEN = "https://inaturalist-open-data.s3.amazonaws.com/photos"
BY_NC = "http://creativecommons.org/licenses/by-nc/4.0/"


def _media(photo_id, licence=BY_NC, host=OPEN, ext="jpg"):
    return {
        "type": "StillImage",
        "identifier": f"{host}/{photo_id}/original.{ext}",
        "license": licence,
        "rightsHolder": "someone",
        "creator": "someone",
    }


def _record(obs, *media, observer="ann", country="US", date="2024-05-01T10:00:00", cls="Squamata"):
    return {
        "catalogNumber": str(obs),
        "occurrenceID": f"https://www.inaturalist.org/observations/{obs}",
        "countryCode": country,
        "eventDate": date,
        "recordedBy": observer,
        "class": cls,
        "media": list(media),
    }


# ------------------------------------------------------------------------------------------ GBIF records


@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://creativecommons.org/licenses/by-nc/4.0/", "cc-by-nc"),
        ("http://creativecommons.org/licenses/by-nc/4.0/legalcode", "cc-by-nc"),
        ("https://creativecommons.org/licenses/by/4.0/", "cc-by"),
        ("http://creativecommons.org/publicdomain/zero/1.0/", "cc0"),
        ("http://creativecommons.org/licenses/by-nc-sa/4.0/", "cc-by-nc-sa"),
        ("http://creativecommons.org/licenses/by-nd/4.0/", None),
        ("http://creativecommons.org/licenses/by-nc-nd/4.0/", None),
        ("All rights reserved", None),
        (None, None),
    ],
)
def test_licence_code(url, expected):
    assert licence_code(url) == expected


@pytest.mark.parametrize(
    "identifier, expected",
    [
        (f"{OPEN}/461728144/original.jpg", (461728144, "jpg")),
        (f"{OPEN}/463209733/original.JPEG", (463209733, "jpeg")),
        ("http://inaturalist-open-data.s3.amazonaws.com/photos/5/medium.png", (5, "png")),
        ("https://static.inaturalist.org/photos/1/original.jpg", None),  # not on the open-data bucket
        ("https://example.com/photos/1/original.jpg", None),
        (f"{OPEN}/1/original.gif", None),
        (f"{OPEN}/../1/original.jpg", None),
        (f"{OPEN}/abc/original.jpg", None),
        (None, None),
    ],
)
def test_parse_photo(identifier, expected):
    assert parse_photo(identifier) == expected


def test_observation_id_from_catalog_number_or_link():
    assert observation_id({"catalogNumber": "257396843"}) == 257396843
    assert observation_id({"occurrenceID": "https://www.inaturalist.org/observations/42"}) == 42
    assert observation_id({"catalogNumber": "x", "occurrenceID": "nope"}) is None


def test_photo_rows_keep_only_open_photos_under_accepted_licences():
    records = [
        _record(
            1,
            _media(10),
            _media(11, licence="http://creativecommons.org/licenses/by-nd/4.0/"),
            _media(12, host="https://static.inaturalist.org/photos"),
            _media(13),
            country=None,
        ),
        _record(2, _media(20), cls="Insecta"),  # a same-named insect is dropped
        {"catalogNumber": None, "occurrenceID": None, "media": [_media(30)]},  # no observation id
    ]
    rows = pd.DataFrame(photo_rows(records))
    assert rows["photo_id"].tolist() == [10, 13]
    assert rows["position"].tolist() == [0, 1]  # positions count usable photos only
    assert rows["code"].tolist() == ["unknown", "unknown"]
    assert rows.loc[0, "licence"] == "cc-by-nc"
    assert rows.loc[0, "observed_on"] == "2024-05-01"


# ------------------------------------------------------------------------------------------ choosing photos


def _photos(spec):
    """{observer: [photos of each observation]} -> one row per photo."""
    rows, obs = [], 100
    for observer, observations in spec.items():
        for n in observations:
            obs += 1
            rows += [
                {"observation_id": obs, "observer": observer, "position": p, "photo_id": obs * 10 + p} for p in range(n)
            ]
    return pd.DataFrame(rows)


def test_select_train_takes_first_photos_from_every_observer_before_second_photos():
    photos = _photos({"ann": [2, 2, 2, 2, 2], "bob": [3], "cy": [1]})
    observer = photos.set_index("photo_id")["observer"]
    four = select_train(photos, budget=4)
    assert (four["position"] == 0).all()
    assert set(observer[four["photo_id"]]) == {"ann", "bob", "cy"}
    nine = select_train(photos, budget=9)
    assert len(nine) == 9 and (nine["position"] == 0).sum() == 7
    assert (select_train(photos, budget=100, max_per_obs=2)["position"] < 2).all()


def test_observation_order_does_not_depend_on_row_order():
    photos = _photos({"ann": [1, 1, 1], "bob": [1, 1]})
    assert observation_order(photos) == observation_order(photos.iloc[::-1])


def test_select_test_takes_whole_observations():
    photos = _photos({"ann": [4, 1], "bob": [2]})
    picked = select_test(photos, n_observations=2, max_per_obs=3)
    assert picked["observation_id"].nunique() == 2
    assert picked.groupby("observation_id").size().max() <= 3


# ------------------------------------------------------------------------------------------ searching and manifests


def test_fetch_pools_caches_answers_and_retries_only_failures(tmp_path, monkeypatch):
    species = pd.DataFrame({"inat_id": [1.0, 2.0], "inat_name": ["Naja naja", "Bad name"]})
    calls = []

    def fake_fetch_pool(session, names, window):
        calls.append(names)
        if names[0] == "Bad name":
            raise requests.ConnectionError("down")
        return {"count": 1, "results": [_record(5, _media(50))]}

    monkeypatch.setattr(topup, "fetch_pool", fake_fetch_pool)
    pools = fetch_pools(species, TRAIN, tmp_path, workers=2, interval_s=0)
    assert list(pools) == [1]
    assert pool_path(tmp_path, TRAIN, 1).exists() and not pool_path(tmp_path, TRAIN, 2).exists()
    calls.clear()
    fetch_pools(species, TRAIN, tmp_path, workers=1, interval_s=0)
    assert calls == [["Bad name"]]

    # a species that gained subspecies names is searched again; an unchanged answer is reused
    calls.clear()
    named = species.head(1).assign(search_names=[["Naja naja", "Naja naja naja"]])
    fetch_pools(named, TRAIN, tmp_path, workers=1, interval_s=0)
    fetch_pools(named, TRAIN, tmp_path, workers=1, interval_s=0)
    assert calls == [["Naja naja", "Naja naja naja"]]


class FakeTaxa:
    """Stands in for a session asking iNaturalist about taxa."""

    def __init__(self):
        self.urls = []

    def get(self, url, params=None, timeout=None):
        self.urls.append(url)
        ids = [int(i) for i in url.rsplit("/", 1)[-1].split(",")]
        children = [
            {"name": "B c", "rank": "subspecies", "is_active": True},
            {"name": "B a", "rank": "subspecies", "is_active": True},
            {"name": "B old", "rank": "subspecies", "is_active": False},
            {"name": "B var", "rank": "variety", "is_active": True},
        ]
        results = [{"id": i, "children": children if i == 1 else []} for i in ids if i != 3]

        class Answer:
            def raise_for_status(self):
                pass

            def json(self):
                return {"results": results}

        return Answer()


def test_fetch_subspecies_keeps_active_subspecies_and_caches(tmp_path):
    species = pd.DataFrame({"inat_id": [float(i) for i in range(1, 41)]})
    session, cache = FakeTaxa(), tmp_path / "subspecies.json"
    found = topup.fetch_subspecies(species, cache, session=session, interval_s=0)
    assert found[1] == ["B a", "B c"] and found[2] == [] and found[3] == []  # taxon 3 was not returned
    assert len(session.urls) == 2  # 40 taxa, 30 per request
    assert topup.fetch_subspecies(species, cache, session=session, interval_s=0) == found
    assert len(session.urls) == 2  # everything came from the cache


def test_fetch_pools_stops_when_gbif_keeps_refusing(tmp_path, monkeypatch):
    species = pd.DataFrame({"inat_id": [float(i) for i in range(1, 41)], "inat_name": [f"Name {i}" for i in range(40)]})
    calls = []

    def refused(session, names, window):
        calls.append(names)
        raise requests.HTTPError("429 Too Many Requests")

    monkeypatch.setattr(topup, "fetch_pool", refused)
    # a short pace keeps the worker from racing ahead of the loop that counts the failures
    assert fetch_pools(species, TRAIN, tmp_path, workers=1, interval_s=0.02) == {}
    assert topup.MAX_FAILURES_IN_A_ROW <= len(calls) <= topup.MAX_FAILURES_IN_A_ROW + 3  # the rest are skipped


def test_complete_pools_retries_only_what_is_missing(tmp_path, monkeypatch):
    species = pd.DataFrame({"inat_id": [1.0, 2.0], "inat_name": ["Good name", "Flaky name"]})
    calls, pauses = [], []

    def flaky(session, names, window):
        name = names[0]
        calls.append(name)
        if name == "Flaky name" and calls.count(name) == 1:
            raise requests.HTTPError("429 Too Many Requests")
        return {"count": 0, "results": []}

    monkeypatch.setattr(topup, "fetch_pool", flaky)
    pools = topup.complete_pools(species, TRAIN, tmp_path, workers=1, passes=3, pause_s=5, interval_s=0,
                                 sleep=pauses.append)
    assert sorted(pools) == [1, 2]
    assert calls.count("Good name") == 1 and calls.count("Flaky name") == 2
    assert pauses == [5]  # one pause before the second pass, none once everything is there


def test_complete_pools_gives_up_and_nothing_is_written_with_gaps(tmp_path, monkeypatch):
    species = pd.DataFrame({"inat_id": [1.0], "inat_name": ["Bad name"]})
    calls = []

    def refused(session, names, window):
        calls.append(names)
        raise requests.HTTPError("429 Too Many Requests")

    monkeypatch.setattr(topup, "fetch_pool", refused)
    pools = topup.complete_pools(species, TRAIN, tmp_path, workers=1, passes=3, pause_s=0, interval_s=0,
                                 sleep=lambda s: None)
    assert pools == {} and len(calls) == 3
    with pytest.raises(SystemExit, match="1 species in the train window.*Bad name"):
        topup.require_complete(species, {"train": pools})
    topup.require_complete(species, {"train": {1: {}}})  # complete: no error


def test_pacer_spaces_out_request_starts():
    clock, sleeps = [100.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    pacer = topup.Pacer(1.0, clock=lambda: clock[0], sleep=sleep)
    for _ in range(3):
        pacer.wait()
    assert sleeps == [1.0, 1.0]  # the first start is immediate, the next two wait a second each
    clock[0] += 5
    pacer.wait()
    assert sleeps == [1.0, 1.0]  # after a pause longer than the interval, no wait


def test_build_manifests_labels_photos_and_skips_other_names():
    species = pd.DataFrame(
        {
            "class_id": [0, 1, 2],
            "binomial_name": ["Sonora annulata", "Chionactis annulata", "Naja naja"],
            "inat_id": [7.0, 7.0, 8.0],
            "inat_canonical": [True, False, True],
        }
    )
    train_pools = {
        7: {"results": [_record(1, _media(10), _media(11)), _record(2, _media(20), observer="bob")]},
        8: {"results": []},
    }
    recent_pools = {
        7: {"results": [_record(o, _media(o * 10), observer=f"c{o}", date="2025-08-01") for o in (3, 4, 5, 6)]}
    }
    train, test = build_manifests(species, train_pools, recent_pools, photos_per_species=5, test_observations=5)
    assert list(train.columns) == list(topup.MANIFEST_COLUMNS)
    assert set(train["class_id"]) == {0}  # the old name (class 1) gets nothing
    assert len(test) == 1 and set(test["split"]) == {"test"}
    # the five other observations give their first photo; no second photo (11) is needed
    assert set(train["photo_id"]) == {10, 20, 30, 40, 50, 60} - set(test["photo_id"])
    assert train["file"].str.match(r"^Sonora_annulata/\d+\.jpg$").all()
    assert set(train["split"]) == {"train"} and train["obs_key"].str.startswith("inat_topup:").all()


def test_the_test_set_takes_at_most_a_quarter_of_recent_observations():
    species = pd.DataFrame(
        {
            "class_id": [0, 1],
            "binomial_name": ["Naja naja", "Naja kaouthia"],
            "inat_id": [8.0, 9.0],
            "inat_canonical": [True, True],
        }
    )

    def recent(first, how_many):
        ids = range(first, first + how_many)
        return {"results": [_record(o, _media(o * 10), observer=f"p{o}", date="2025-08-01") for o in ids]}

    pools = {8: recent(1, 8), 9: recent(100, 3)}
    train, test = build_manifests(species, {}, pools, photos_per_species=50, test_observations=10)
    assert test.groupby("class_id")["observation_id"].nunique().to_dict() == {0: 2}  # a quarter of 8, none of 3
    assert train.groupby("class_id")["observation_id"].nunique().to_dict() == {0: 6, 1: 3}


def test_recent_observations_not_in_the_test_set_are_trained_on():
    species = pd.DataFrame(
        {"class_id": [0], "binomial_name": ["Naja naja"], "inat_id": [8.0], "inat_canonical": [True]}
    )
    train_pools = {8: {"results": [_record(1, _media(10))]}}
    recent_pools = {
        8: {
            "results": [
                _record(3, _media(30), observer="cat", date="2025-08-01"),
                _record(4, _media(40), observer="cat", date="2025-08-01"),
                _record(5, _media(50), observer="dee", date="2025-09-01"),
                _record(6, _media(60), observer="dee", date="2025-09-01"),
            ]
        }
    }
    train, test = build_manifests(species, train_pools, recent_pools, photos_per_species=10, test_observations=1)
    held = int(test["observation_id"].iloc[0])
    same_day = {3: 4, 4: 3, 5: 6, 6: 5}[held]
    trained = set(train["observation_id"].astype(int))
    assert test["observation_id"].nunique() == 1
    assert held not in trained and same_day not in trained  # the same observer's same-day record is left out too
    assert trained == {1, 3, 4, 5, 6} - {held, same_day}


# ------------------------------------------------------------------------------------------ fetching photos


def _jpeg(width=800, height=600) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 160, 90)).save(buffer, "JPEG")
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, body, content_type="image/jpeg", status=200):
        self.body, self.status_code = body, status
        self.headers = {"Content-Type": content_type}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, size):
        for start in range(0, len(self.body), size):
            yield self.body[start : start + size]

    def close(self):
        pass


class FakeSession:
    def __init__(self, routes):
        self.routes, self.urls = routes, []

    def get(self, url, timeout=None, stream=False):
        self.urls.append(url)
        return self.routes[url]


def test_extra_photos_leaves_out_what_is_already_used_or_tested():
    def row(obs, photo, observer, day):
        return {"observation_id": obs, "photo_id": photo, "observer": observer, "observed_on": day, "position": 0}

    photos = pd.DataFrame(
        [
            row(1, 10, "ann", "2026-01-01"),  # a test observation
            row(2, 20, "ann", "2026-01-01"),  # same observer and day as the test observation
            row(3, 30, "bo", "2020-01-01"),  # SnakeCLEF has it
            row(4, 40, "cy", "2020-01-01"),  # already chosen
            row(5, 50, "di", "2020-01-01"),  # new
        ]
    )
    new = more.extra_photos(photos, used_obs={3}, used_photos={40}, test_obs={1}, budget=10)
    assert new["photo_id"].tolist() == [50]
    assert more.extra_photos(photos, set(), set(), set(), budget=0).empty


def test_fetch_pool_reads_past_one_page(monkeypatch):
    monkeypatch.setattr(topup.time, "sleep", lambda s: None)
    asked = []

    class Paged:
        def get(self, url, params=None, timeout=None):
            asked.append((params["offset"], params["limit"]))
            answer = {"count": 500, "results": [{}] * min(params["limit"], 500 - params["offset"]),
                      "endOfRecords": params["offset"] + params["limit"] >= 500}
            return type("Response", (), {"raise_for_status": lambda self: None, "json": lambda self: answer})()

    assert len(topup.fetch_pool(Paged(), ["A b"], topup.Window("x", "*", 1000, 4))["results"]) == 500
    assert asked == [(0, 300), (300, 300)]
    asked.clear()
    assert len(topup.fetch_pool(Paged(), ["A b"], topup.Window("x", "*", 400, 4))["results"]) == 400
    assert asked == [(0, 300), (300, 100)]


def test_photo_url_only_builds_open_data_links():
    assert photo_url(5, "JPG") == "https://inaturalist-open-data.s3.amazonaws.com/photos/5/medium.jpg"
    for photo_id, ext in [(0, "jpg"), (5, "exe"), ("5/../6", "jpg")]:
        with pytest.raises(ValueError):
            photo_url(photo_id, ext)


def test_save_photo_shrinks_and_never_enlarges(tmp_path):
    target = tmp_path / "a" / "1.jpg"
    assert save_photo(_jpeg(800, 600), target, max_side=384) == (384, 288)
    with Image.open(target) as image:
        assert image.format == "JPEG" and image.size == (384, 288)
    assert save_photo(_jpeg(300, 200), tmp_path / "2.jpg", max_side=384) == (300, 200)


def test_fetch_all_saves_photos_lists_failures_and_skips_what_is_there(tmp_path):
    manifest = pd.DataFrame(
        {"file": ["Naja_naja/1.jpg", "Naja_naja/2.jpg"], "photo_id": [1, 2], "ext": ["jpg", "jpeg"]}
    )
    session = FakeSession(
        {
            photo_url(1, "jpg"): FakeResponse(_jpeg()),
            photo_url(2, "jpeg"): FakeResponse(b"<html>", content_type="text/html"),
        }
    )
    summary = fetch_all(manifest, tmp_path, workers=2, session_factory=lambda: session)
    assert summary == {"listed": 2, "already_there": 0, "fetched": 1, "failed": 1}
    assert (tmp_path / "Naja_naja" / "1.jpg").exists() and not (tmp_path / "Naja_naja" / "2.jpg").exists()
    failed = pd.read_csv(tmp_path / "failed.csv")
    assert failed["file"].tolist() == ["Naja_naja/2.jpg"] and "not an image" in failed.loc[0, "error"]

    session.urls.clear()
    again = fetch_all(manifest, tmp_path, workers=1, session_factory=lambda: session)
    assert again["already_there"] == 1 and session.urls == [photo_url(2, "jpeg")]


def test_fetch_all_refuses_paths_outside_the_folder(tmp_path):
    manifest = pd.DataFrame({"file": ["../evil.jpg"], "photo_id": [1], "ext": ["jpg"]})
    with pytest.raises(ValueError):
        fetch_all(manifest, tmp_path, workers=1, session_factory=lambda: FakeSession({}))
