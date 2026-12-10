"""Build the processed data from the metadata in data/raw.

  python -m snakeid.data.build [--no-inat]
  python -m snakeid.data.build --images DIR [--verify-images]

Without --images only the metadata is used: the photos stay on Kaggle and are matched to the rows when
training. With --images, rows whose photo is not in DIR (a folder of one image size, such as the official
archives extracted to data/images/medium) are dropped, and the file column gives each photo's path there.

Writes to data/processed:
  metadata.parquet           one row per image, with its split (and its file under DIR, with --images)
  species_info.csv / .json   one row per species: names, family, venomous status, data counts
  country_priors.npz         training observations per (country, species)
  build_report.json          rows dropped and why, how the splits were made, taxonomy matches, venom sources
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from snakeid.data.metadata import CALIB_FRACTION, VAL_FRACTION, clean
from snakeid.data.priors import class_counts, country_counts, save_priors
from snakeid.data.species import build_species_table
from snakeid.data.taxonomy import build_taxonomy
from snakeid.data.venom import load_official_list
from snakeid.paths import CACHE_DIR, PROCESSED_DIR, RAW_DIR


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, metavar="DIR", help="check the photos in this folder")
    parser.add_argument("--verify-images", action="store_true", help="with --images: decode every photo (slow)")
    parser.add_argument("--no-inat", action="store_true", help="skip iNaturalist common names (~30 min the first time)")
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION, help="if there is no official val set")
    parser.add_argument("--calib-fraction", type=float, default=CALIB_FRACTION)
    args = parser.parse_args(argv)
    if args.verify_images and args.images is None:
        parser.error("--verify-images needs --images DIR")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("1/4 cleaning the metadata" + (f" and checking photos in {args.images}" if args.images else ""), flush=True)
    result = clean(
        RAW_DIR,
        args.images,
        verify=args.verify_images,
        val_fraction=args.val_fraction,
        calib_fraction=args.calib_fraction,
    )
    meta = result.table
    meta.to_parquet(PROCESSED_DIR / "metadata.parquet", index=False)

    print("2/4 looking up taxonomy and common names", flush=True)
    taxonomy = build_taxonomy(meta["binomial_name"].unique(), CACHE_DIR, use_inat=not args.no_inat)

    print("3/4 building the species table", flush=True)
    official = load_official_list(RAW_DIR)
    species = build_species_table(meta, taxonomy, official)
    species.to_csv(PROCESSED_DIR / "species_info.csv", index=False)
    species.to_json(PROCESSED_DIR / "species_info.json", orient="records", indent=1, force_ascii=False)

    print("4/4 computing country priors", flush=True)
    n_classes = len(species)
    codes, counts = country_counts(meta, n_classes)
    save_priors(PROCESSED_DIR / "country_priors.npz", codes, counts, class_counts(meta, n_classes))

    grouped = species[species["inat_group_size"] > 1]
    unresolved = grouped.groupby("inat_id")["inat_canonical"].transform("any") == False  # noqa: E712
    venom_counts = species["venomous"].astype("object").where(species["venomous"].notna(), "unknown")
    rule_says_venomous = species["venomous_rule"].fillna(False).astype(bool)
    final_says_harmless = ~species["venomous"].fillna(True).astype(bool)
    disagreements = species[rule_says_venomous & final_says_harmless]
    report = result.report | {
        "taxonomy": {
            "gbif_match_types": species["gbif_match_type"].fillna("NONE").value_counts().to_dict(),
            "family_source": species["family_source"].fillna("none").value_counts().to_dict(),
            "species_without_family": sorted(species.loc[species["family"].isna(), "binomial_name"].dropna()),
            "species_without_common_name": int(species["common_name"].isna().sum()),
            "same_inat_taxon": {  # classes iNaturalist treats as one species (see species.add_inat_groups)
                "classes": int(len(grouped)),
                "groups": int(grouped["inat_id"].nunique()),
                "groups_without_inat_name": sorted(grouped.loc[unresolved, "binomial_name"]),
            },
        },
        "venom": {
            "source": official.attrs.get("source") if official is not None else "family/genus rule (provisional)",
            "counts": venom_counts.astype(str).value_counts().to_dict(),
            "by_basis": species["venom_basis"].value_counts().to_dict(),
            "rule_says_venomous_but_list_says_not": sorted(disagreements["binomial_name"]),
        },
        "countries_with_prior": len(codes),
    }
    report_path = PROCESSED_DIR / "build_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")

    missing = f" ({report['missing_images']} without a photo on disk)" if report["images_checked"] else ""
    print(
        f"\nkept {report['rows_kept']} of {report['rows_in_metadata']} images{missing}; {n_classes} species\n"
        f"observations per split: {report['observations_by_split']}\n"
        f"venomous: {report['venom']['counts']}\nreport: {report_path}"
    )


if __name__ == "__main__":
    main()
