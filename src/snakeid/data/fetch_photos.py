"""Download the photos listed in a top-up manifest from iNaturalist's open-data bucket.

  python -m snakeid.data.fetch_photos MANIFEST OUT_DIR [--workers 32] [--max-side 384] [--limit N]

Meant for a Kaggle notebook with internet on, writing to /kaggle/working so the folder can be saved as a dataset.
Each photo is fetched at iNaturalist's "medium" size (at most 500 px on its longer side), shrunk so that side is at
most --max-side pixels (0 keeps it as it is) and saved as JPEG at OUT_DIR/<file>. Training uses 224 px crops, so
384 px loses nothing the model would see, and it keeps the top-up under Kaggle's 20 GB output limit.

Photos already on disk are skipped, so an interrupted run can be started again. Photos that could not be fetched
or read are listed in OUT_DIR/failed.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from snakeid.data.download import safe_join

PHOTO_URL = "https://inaturalist-open-data.s3.amazonaws.com/photos/{photo_id}/medium.{ext}"
PHOTO_EXTENSIONS = ("jpg", "jpeg", "png")
USER_AGENT = "snakeid/0.1 (snake species classifier; photo download)"
MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 384
JPEG_QUALITY = 90


def photo_url(photo_id: object, ext: object) -> str:
    """The medium-size link for a photo, built from its id and extension only, so no other host can be reached."""
    photo, extension = int(photo_id), str(ext).lower()
    if photo <= 0 or extension not in PHOTO_EXTENSIONS:
        raise ValueError(f"not an iNaturalist photo: id {photo_id!r}, extension {ext!r}")
    return PHOTO_URL.format(photo_id=photo, ext=extension)


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = USER_AGENT
    return session


def save_photo(data: bytes, target: Path, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Decode a photo, shrink it so its longer side is at most max_side, and save it as JPEG. Returns its size.

    Raises if the bytes are not a readable image. The file appears only once it is complete.
    """
    with Image.open(io.BytesIO(data)) as original:
        original.load()
        image = ImageOps.exif_transpose(original).convert("RGB")
    if max_side and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    image.save(part, "JPEG", quality=JPEG_QUALITY)
    part.replace(target)
    return image.size


def fetch_one(session: requests.Session, photo_id: object, ext: object, target: Path, max_side: int = MAX_SIDE) -> None:
    response = session.get(photo_url(photo_id, ext), timeout=60, stream=True)
    try:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("image/"):
            raise ValueError(f"not an image: {content_type!r}")
        data = bytearray()
        for chunk in response.iter_content(1 << 16):
            data += chunk
            if len(data) > MAX_BYTES:
                raise ValueError("larger than 10 MB")
    finally:
        response.close()
    save_photo(bytes(data), target, max_side)


def fetch_all(
    manifest: pd.DataFrame,
    out_dir: Path,
    workers: int = 32,
    max_side: int = MAX_SIDE,
    session_factory: Callable[[], requests.Session] = make_session,
) -> dict:
    """Fetch every photo of the manifest that is not in out_dir yet. Failures go to out_dir/failed.csv."""
    out_dir = Path(out_dir)
    targets = [safe_join(out_dir, file) for file in manifest["file"]]  # refuses paths that would leave out_dir
    todo = [(p, e, t) for p, e, t in zip(manifest["photo_id"], manifest["ext"], targets) if not t.exists()]
    local = threading.local()
    lock = threading.Lock()
    failed: list[tuple[object, str, str]] = []
    done = 0
    start = time.monotonic()

    def work(item: tuple[object, object, Path]) -> None:
        nonlocal done
        photo_id, ext, target = item
        if not hasattr(local, "session"):
            local.session = session_factory()
        try:
            fetch_one(local.session, photo_id, ext, target, max_side)
        except Exception as exc:  # noqa: BLE001 - one bad photo must not stop the rest; each is listed in failed.csv
            with lock:
                failed.append((photo_id, target.relative_to(out_dir).as_posix(), f"{type(exc).__name__}: {exc}"))
        with lock:
            done += 1
            if done % 2000 == 0:
                print(f"{done}/{len(todo)} photos, {done / (time.monotonic() - start):.0f} a second", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(work, todo))
    with open(out_dir / "failed.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["photo_id", "file", "error"])
        writer.writerows(sorted(failed, key=lambda row: str(row[1])))
    return {
        "listed": len(manifest),
        "already_there": len(manifest) - len(todo),
        "fetched": len(todo) - len(failed),
        "failed": len(failed),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path, help="topup_train.parquet or fresh_test.parquet")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--workers", type=int, default=32, help="parallel downloads (default 32)")
    parser.add_argument("--max-side", type=int, default=MAX_SIDE, help="longer side in pixels; 0 keeps 500 px")
    parser.add_argument("--limit", type=int, help="only the first N photos (for a trial run)")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")

    manifest = pd.read_parquet(args.manifest, columns=["file", "photo_id", "ext"])
    if args.limit:
        manifest = manifest.head(args.limit)
    summary = fetch_all(manifest, args.out_dir, args.workers, args.max_side)
    files = [args.out_dir / file for file in manifest["file"]]
    size = sum(path.stat().st_size for path in files if path.exists())
    print(f"{summary}\n{size / 1e9:.2f} GB in {args.out_dir}; failures listed in {args.out_dir / 'failed.csv'}")


if __name__ == "__main__":
    main()
