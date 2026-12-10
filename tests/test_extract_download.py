import io
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from snakeid.data import download
from snakeid.data.download import (
    _unzip_single,
    kaggle_download,
    official_files,
    parse_kaggle_file_list,
    safe_join,
    sample_image_paths,
)
from snakeid.data.extract import safe_extract


def _make_tar(path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_safe_extract_writes_files_once(tmp_path):
    archive = tmp_path / "images.tar.gz"
    _make_tar(archive, {"top/2021/a.jpg": b"x", "top/2021/b.jpg": b"y"})
    dest = tmp_path / "out"
    assert safe_extract(archive, dest) == 2
    assert (dest / "top" / "2021" / "a.jpg").read_bytes() == b"x"
    assert safe_extract(archive, dest) == 0  # marker file: already extracted


def test_safe_extract_refuses_path_traversal(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    _make_tar(archive, {"../escaped.txt": b"gotcha"})
    with pytest.raises(tarfile.FilterError):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists()


def test_parse_kaggle_file_list_skips_warnings_and_reads_page_token():
    output = (
        "Warning: Looks like you're using an outdated API Version\n"
        "Next Page Token = abc123\n"
        "name,size,creationDate\n"
        "SnakeCLEF2023-ValMetadata.csv,1MB,2023-03-20\n"
        "SnakeCLEF2023-train-small_size.tar.gz,4GB,2023-03-20\n"
    )
    files, token = parse_kaggle_file_list(output)
    assert token == "abc123"
    assert [name for name, _ in files] == ["SnakeCLEF2023-ValMetadata.csv", "SnakeCLEF2023-train-small_size.tar.gz"]


def test_official_files_by_group():
    names = official_files(["metadata", "small"])
    assert "SnakeCLEF2023-ValMetadata.csv" in names
    assert "SnakeCLEF2023-train-small_size.tar.gz" in names
    with pytest.raises(SystemExit):
        official_files(["huge"])


def _zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def test_unzip_single_unpacks_and_removes_the_zip(tmp_path):
    _zip(tmp_path / "meta.csv.zip", {"meta.csv": b"a,b\n1,2\n"})
    _unzip_single(tmp_path, "meta.csv")  # failed on Windows when the zip was deleted while still open
    assert (tmp_path / "meta.csv").read_bytes() == b"a,b\n1,2\n"
    assert not (tmp_path / "meta.csv.zip").exists()


def test_unzip_single_leaves_unexpected_zips_alone(tmp_path):
    _zip(tmp_path / "meta.csv.zip", {"meta.csv": b"x", "extra.txt": b"y"})
    _unzip_single(tmp_path, "meta.csv")
    assert not (tmp_path / "meta.csv").exists()
    assert (tmp_path / "meta.csv.zip").exists()


@pytest.mark.parametrize("bad", ["../x.jpg", "a/../../x.jpg", "/etc/x.jpg", "C:/x.jpg", "a\\..\\..\\x.jpg", ""])
def test_safe_join_refuses_paths_that_leave_the_folder(tmp_path, bad):
    with pytest.raises(ValueError):
        safe_join(tmp_path, bad)


def test_safe_join_accepts_metadata_paths(tmp_path):
    assert safe_join(tmp_path, "2021/Naja_naja/1.jpg") == tmp_path / "2021" / "Naja_naja" / "1.jpg"


def test_sample_spreads_over_species_and_is_stable():
    frame = pd.DataFrame(
        {"image_path": [f"2021/s{c}/{i}.jpg" for c in range(3) for i in range(4)], "class_id": [c for c in range(3) for _ in range(4)]}
    )
    three = sample_image_paths(frame, 3)
    assert len({path.split("/")[1] for path in three}) == 3  # one photo of each species first
    five = sample_image_paths(frame, 5)
    assert five[:3] == three and len(set(five)) == 5
    assert sample_image_paths(frame, 5) == five


def _fake_kaggle(zipped: bool):
    """Stands in for the kaggle command: writes the requested file under its folders, as kaggle does."""

    def run(*args):
        path, staging = args[args.index("-f") + 1], Path(args[args.index("-p") + 1])
        target = staging.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        if zipped:
            _zip(target.with_name(target.name + ".zip"), {target.name: b"payload"})
        else:
            target.write_bytes(b"payload")
        return ""

    return run


@pytest.mark.parametrize("zipped", [False, True])
def test_kaggle_download_moves_the_file_into_place(tmp_path, monkeypatch, zipped):
    monkeypatch.setattr(download, "run_kaggle", _fake_kaggle(zipped))
    target = tmp_path / "images" / "2021" / "Naja_naja" / "1.jpg"
    kaggle_download("root/sub/2021/Naja_naja/1.jpg", target)
    assert target.read_bytes() == b"payload"
    assert [p.name for p in target.parent.iterdir()] == ["1.jpg"]  # the staging folder is gone
