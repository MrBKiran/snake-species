"""Unpack downloaded image archives into data/images/<variant>.

Archives are treated as untrusted: members with absolute paths, '..' components, or links pointing
outside the destination are refused (tarfile's "data" filter, and an explicit check for zip files).

Examples:
  python -m snakeid.data.extract --variant small             # train + val archives of that size
  python -m snakeid.data.extract --variant small --with-hm   # plus the extra HerpMapper images
"""
from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path

from snakeid.data.sources import ARCHIVES
from snakeid.paths import IMAGES_DIR, RAW_DIR

MARKER_SUFFIX = ".extracted"


def safe_extract(archive: Path, dest: Path) -> int:
    """Extract archive into dest and return the number of files written. Archives already done are skipped."""
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / (archive.name + MARKER_SUFFIX)
    if marker.exists():
        print(f"[skip] {archive.name} was already extracted")
        return 0

    name = archive.name.lower()
    count = 0
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive, mode="r|*") as tar:  # streaming: one pass over the gzip file
            for member in tar:
                tar.extract(member, dest, filter="data")
                if member.isfile():
                    count += 1
                    if count % 20000 == 0:
                        print(f"  {archive.name}: {count} files", flush=True)
    elif name.endswith(".zip"):
        root = dest.resolve()
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                if not (dest / info.filename).resolve().is_relative_to(root):
                    raise ValueError(f"{archive.name}: refusing unsafe member {info.filename!r}")
                zipped.extract(info, dest)
                count += not info.is_dir()
    else:
        raise ValueError(f"unsupported archive type: {archive.name}")

    marker.write_text(f"{count}\n", encoding="utf-8")
    print(f"[done] {archive.name}: {count} files")
    return count


def find_archive(raw_dir: Path, name: str) -> Path | None:
    """Find an archive by name, also as name.zip (how Kaggle sometimes delivers files) or in a subfolder."""
    for candidate in (name, name + ".zip"):
        matches = sorted(raw_dir.rglob(candidate))
        if matches:
            return matches[0]
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=["small", "medium"], default="small")
    parser.add_argument("--with-hm", action="store_true", help="also extract the extra HerpMapper archive")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    args = parser.parse_args(argv)

    names = list(ARCHIVES[args.variant]) + (list(ARCHIVES["hm"]) if args.with_hm else [])
    dest = IMAGES_DIR / args.variant
    for name in names:
        archive = find_archive(args.raw, name)
        if archive is None:
            print(f"[missing] {name} is not in {args.raw}; download it first")
            continue
        safe_extract(archive, dest)


if __name__ == "__main__":
    main()
