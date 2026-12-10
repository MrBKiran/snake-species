"""Download SnakeCLEF 2023 files.

Sources:
  kaggle    the community mirror on Kaggle; no sign-in needed. It stores loose files, fetched one at a
            time: the training metadata, and photos on request. Training runs on Kaggle, where the whole
            mirror is attached to the notebook, so only a sample of photos comes to this computer.
  official  the organisers' server: the metadata and the image archives, with resumable downloads.
            It was unreachable in December 2026.

Examples:
  python -m snakeid.data.download kaggle --get metadata
  python -m snakeid.data.download kaggle --sample 200        # one 240 px photo of each of 200 species
  python -m snakeid.data.download kaggle --list              # the first 200 file names on the mirror
  python -m snakeid.data.download official --get metadata small
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pandas as pd

from snakeid.data.metadata import read_metadata_csv
from snakeid.data.sources import (
    ARCHIVES,
    KAGGLE_IMAGE_ROOTS,
    KAGGLE_METADATA_FILES,
    KAGGLE_MIRROR,
    METADATA_FILES,
    OFFICIAL_BASE_URL,
)
from snakeid.paths import IMAGES_DIR, RAW_DIR

CHUNK = 1 << 20  # 1 MiB
NETWORK_ERRORS = (OSError, http.client.HTTPException)  # URLError and socket timeouts are OSErrors
SIGN_IN_HELP = (
    "This Kaggle call needs you to sign in once: run  .venv\\Scripts\\kaggle auth login  (it opens your "
    "browser), or create a token at https://www.kaggle.com/settings/api and save it in "
    "%USERPROFILE%\\.kaggle\\access_token"
)


class KaggleError(RuntimeError):
    """A kaggle command failed."""


def safe_join(root: Path, relative: str) -> Path:
    """root / relative, refusing paths that could leave root: absolute, with '..', or with a drive letter.

    The relative paths come from downloaded metadata, so they are not trusted.
    """
    text = relative.replace("\\", "/")
    parts = PurePosixPath(text).parts
    if not parts or text.startswith("/") or any(part == ".." or ":" in part for part in parts):
        raise ValueError(f"unsafe path in the metadata: {relative!r}")
    return root.joinpath(*parts)


# --------------------------------------------------------------------------------------- official server


def official_files(groups: list[str]) -> list[str]:
    names: list[str] = []
    for group in groups:
        if group == "metadata":
            names.extend(METADATA_FILES.values())
        elif group in ARCHIVES:
            names.extend(ARCHIVES[group])
        else:
            raise SystemExit(f"unknown group {group!r}; choose from metadata, {', '.join(ARCHIVES)}")
    return names


def remote_size(url: str, timeout: float = 30) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length else None


def download_resumable(url: str, dest: Path, retries: int = 20, timeout: float = 60) -> Path:
    """Download url to dest. A partial file (dest + '.part') is resumed with HTTP Range requests."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url, timeout)
    if dest.exists() and (total is None or dest.stat().st_size == total):
        print(f"[skip] {dest.name} is already complete")
        return dest

    part = dest.with_name(dest.name + ".part")
    complete = False
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have > total:  # stale partial file of a different version
            part.unlink()
            have = 0
        if total is not None and have == total:
            complete = True
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                resumed = have > 0 and response.status == 206
                done = have if resumed else 0
                with open(part, "ab" if resumed else "wb") as out:
                    last_report = time.monotonic()
                    while chunk := response.read(CHUNK):
                        out.write(chunk)
                        done += len(chunk)
                        if time.monotonic() - last_report > 15:
                            share = f" ({100 * done / total:.1f} %)" if total else ""
                            print(f"  {dest.name}: {done / 1e9:.2f} GB{share}", flush=True)
                            last_report = time.monotonic()
            if total is None or part.stat().st_size == total:
                complete = True
                break
        except NETWORK_ERRORS as exc:
            wait = min(60, 2**attempt)
            print(f"  {dest.name}: attempt {attempt} failed ({exc}); retrying in {wait} s", flush=True)
            time.sleep(wait)

    if not complete:
        have = part.stat().st_size if part.exists() else 0
        raise RuntimeError(f"{dest.name}: have {have} of {total} bytes after {retries} attempts")
    part.replace(dest)
    print(f"[done] {dest.name}")
    return dest


def official_download(groups: list[str], dest: Path) -> None:
    probe = OFFICIAL_BASE_URL + METADATA_FILES["val"]
    try:
        remote_size(probe, timeout=20)
    except NETWORK_ERRORS as exc:
        raise SystemExit(
            f"The official server is unreachable ({exc}).\n"
            "Use the Kaggle mirror instead: python -m snakeid.data.download kaggle --get metadata"
        ) from exc
    for name in official_files(groups):
        download_resumable(OFFICIAL_BASE_URL + name, dest / name)


# --------------------------------------------------------------------------------------- Kaggle mirror


def kaggle_command() -> str:
    found = shutil.which("kaggle")
    if found:
        return found
    beside_python = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    if beside_python.exists():
        return str(beside_python)
    raise SystemExit("The kaggle command was not found. Install it with: pip install kaggle")


def run_kaggle(*args: str) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # its progress bars are not ASCII
    result = subprocess.run(
        [kaggle_command(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        lowered = message.lower()
        if any(word in lowered for word in ("401", "403", "authenticat", "credential", "sign in")):
            message += "\n\n" + SIGN_IN_HELP
        raise KaggleError(f"kaggle {' '.join(args)} failed:\n{message}")
    return result.stdout


def parse_kaggle_file_list(output: str) -> tuple[list[tuple[str, str]], str | None]:
    """Parse `kaggle datasets files --csv` output into (name, size) pairs and the next page token, if any."""
    next_token = None
    lines = []
    for line in output.splitlines():
        if line.lower().startswith("next page token"):
            next_token = line.split("=", 1)[-1].strip() or None
        else:
            lines.append(line)
    header = next((i for i, line in enumerate(lines) if line.lower().startswith("name,")), None)
    if header is None:
        return [], next_token
    rows = csv.DictReader(io.StringIO("\n".join(lines[header:])))
    files = [(row["name"], row.get("size") or "") for row in rows if row.get("name")]
    return files, next_token


def kaggle_list(dataset: str = KAGGLE_MIRROR, pages: int = 1) -> list[tuple[str, str]]:
    """The first `pages` pages (200 names each) of a dataset's file list; the mirror has 336k files."""
    files: list[tuple[str, str]] = []
    token = None
    for _ in range(pages):
        args = ["datasets", "files", dataset, "--csv", "--page-size", "200"]
        if token:
            args += ["--page-token", token]
        page, token = parse_kaggle_file_list(run_kaggle(*args))
        files.extend(page)
        if not token or not page:
            break
    return files


def _unzip_single(dest: Path, name: str) -> None:
    """Kaggle sometimes delivers a requested file as name.zip; unpack it when it holds just that file."""
    target = dest / Path(name).name
    zipped = target.with_name(target.name + ".zip")
    if not zipped.exists():
        return
    with zipfile.ZipFile(zipped) as archive:
        members = archive.namelist()
        if len(members) != 1 or Path(members[0]).name != target.name:
            return
        # Written under the expected name, so a folder or ".." inside the zip cannot move it elsewhere.
        with archive.open(members[0]) as source, open(target, "wb") as out:
            shutil.copyfileobj(source, out)
    zipped.unlink()  # only once the zip is closed: Windows cannot delete an open file


def kaggle_download(path_in_dataset: str, target: Path, dataset: str = KAGGLE_MIRROR) -> Path:
    """Download one file of a public Kaggle dataset to target; skipped when target already exists.

    The kaggle command recreates the file's folders and zips some files (CSVs), so the file is fetched into
    a private folder next to target and then moved into place.
    """
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".download-", dir=target.parent))
    try:
        run_kaggle("datasets", "download", dataset, "-f", path_in_dataset, "-p", str(staging), "--quiet")
        name = PurePosixPath(path_in_dataset).name
        found = sorted(p for p in staging.rglob("*") if p.is_file() and p.name in (name, name + ".zip"))
        if not found:
            raise KaggleError(f"kaggle finished, but {name} is not among the files it wrote")
        got = found[0]
        if got.name != name:  # delivered zipped
            _unzip_single(got.parent, name)
            got = got.parent / name
            if not got.exists():
                raise KaggleError(f"{name}.zip does not hold just {name}")
        got.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def kaggle_get_metadata(dest: Path) -> None:
    for name in KAGGLE_METADATA_FILES:
        if (dest / name).exists():
            print(f"[skip] {name} is already downloaded")
            continue
        print(f"[get] {name}", flush=True)
        kaggle_download(name, dest / name)
        print(f"[done] {name}")
    absent = [name for name in METADATA_FILES.values() if name not in KAGGLE_METADATA_FILES]
    print(f"Not on the mirror: {', '.join(absent)}. The build holds out its own validation split instead.")


def sample_image_paths(frame: pd.DataFrame, n: int, salt: str = "snakeid-sample-v1") -> list[str]:
    """Pick n image paths spread over as many species as possible, the same on every run.

    First one photo of each of n species (picked by hashing), and a second photo per species only when n
    is larger than the number of species.
    """
    paths = frame["image_path"].str.strip().str.replace("\\", "/", regex=False).str.lstrip("/")
    picks = pd.DataFrame({"path": paths, "class_id": frame["class_id"]}).drop_duplicates("path")
    picks["draw"] = [hashlib.sha1(f"{salt}:{path}".encode()).hexdigest() for path in picks["path"]]
    picks = picks.sort_values("draw")
    picks["round"] = picks.groupby("class_id").cumcount()
    return picks.sort_values(["round", "draw"])["path"].head(n).tolist()


def kaggle_sample(n: int, size: str = "small", raw_dir: Path = RAW_DIR, dest: Path | None = None, workers: int = 4) -> None:
    """Download n training photos, spread over species, to dest/<image_path> (dest: data/images/<size>)."""
    metadata = raw_dir / METADATA_FILES["train_inat"]
    if not metadata.exists():
        raise SystemExit("Get the metadata first: python -m snakeid.data.download kaggle --get metadata")
    dest = dest or IMAGES_DIR / size
    paths = sample_image_paths(read_metadata_csv(metadata), n)
    todo = [path for path in paths if not safe_join(dest, path).exists()]
    print(
        f"[sample] {len(paths)} photos ({size}) into {dest}: {len(paths) - len(todo)} already there, "
        f"{len(todo)} to fetch, {workers} at a time, about 5 s each",
        flush=True,
    )

    def fetch(path: str) -> str | None:
        try:
            kaggle_download(f"{KAGGLE_IMAGE_ROOTS[size]}/{path}", safe_join(dest, path))
        except KaggleError as exc:
            return f"{path}: {str(exc).strip().splitlines()[-1]}"
        return None

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, problem in enumerate(pool.map(fetch, todo), 1):
            if problem:
                failures.append(problem)
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}", flush=True)
    if failures:
        print(f"[warn] {len(failures)} photos failed, for example:\n  " + "\n  ".join(failures[:5]))


# --------------------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["kaggle", "official"])
    parser.add_argument("--get", nargs="+", metavar="GROUP", help="kaggle: metadata. official: metadata small medium hm")
    parser.add_argument("--sample", type=int, metavar="N", help="kaggle: download N training photos")
    parser.add_argument("--size", choices=sorted(KAGGLE_IMAGE_ROOTS), default="small", help="photo size for --sample")
    parser.add_argument("--list", action="store_true", help="list file names (kaggle: the first --pages pages)")
    parser.add_argument("--pages", type=int, default=1, help="kaggle --list: pages of 200 names")
    parser.add_argument("--all", action="store_true", help="kaggle: download the whole 35 GB mirror as one zip")
    parser.add_argument("--dest", type=Path, help="target folder (default: data/raw, or data/images/<size>)")
    args = parser.parse_args(argv)

    try:
        if args.source == "official":
            if args.list:
                print("\n".join(official_files(["metadata", *ARCHIVES])))
            elif args.get:
                official_download(args.get, args.dest or RAW_DIR)
            else:
                parser.error("official: give --list or --get")
        elif args.list:
            for name, size in kaggle_list(pages=args.pages):
                print(f"{size:>14}  {name}")
        elif args.all:
            dest = args.dest or RAW_DIR / "kaggle_mirror"
            dest.mkdir(parents=True, exist_ok=True)
            run_kaggle("datasets", "download", KAGGLE_MIRROR, "-p", str(dest))
        elif args.get:
            if set(args.get) != {"metadata"}:
                parser.error("kaggle: only 'metadata' can be fetched as a group; use --sample N for photos")
            kaggle_get_metadata(args.dest or RAW_DIR)
        elif args.sample:
            kaggle_sample(args.sample, args.size, dest=args.dest)
        else:
            parser.error("kaggle: give --get metadata, --sample N, --list or --all")
    except KaggleError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
