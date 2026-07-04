"""Command line interface for PrepStreet dataset management."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .inventory import build_manifest, summarize_dataset, validate_dataset, write_csv, write_json
from .visualize import create_sample_grid


def add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", required=True, help="Path to the Bi-temporal_hurricane dataset root.")
    parser.add_argument("--metadata-csv", default=None, help="Metadata CSV path. Defaults to <data-root>/Location.csv.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prepstreet", description="Manage PrepStreet local datasets.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    profile = subparsers.add_parser("profile", help="Write a JSON dataset profile.")
    add_dataset_args(profile)
    profile.add_argument("--out", required=True, help="Output JSON path.")
    profile.add_argument("--image-sample-limit", type=int, default=200, help="Number of images to inspect for dimensions.")

    manifest = subparsers.add_parser("build-manifest", help="Build a CSV manifest from local images and metadata.")
    add_dataset_args(manifest)
    manifest.add_argument("--out", required=True, help="Output CSV path.")
    manifest.add_argument("--absolute-paths", action="store_true", help="Write absolute image paths instead of relative paths.")
    manifest.add_argument("--pre-year", default=2023)
    manifest.add_argument("--post-year", default=2024)

    validate = subparsers.add_parser("validate", help="Validate local image pairs and metadata joins.")
    add_dataset_args(validate)
    validate.add_argument("--out", default=None, help="Optional output JSON path.")
    validate.add_argument("--pre-year", default=2023)
    validate.add_argument("--post-year", default=2024)

    sample_grid = subparsers.add_parser("sample-grid", help="Create a small visual QA contact sheet.")
    add_dataset_args(sample_grid)
    sample_grid.add_argument("--out", required=True, help="Output image path.")
    sample_grid.add_argument("--samples-per-label", type=int, default=3)
    sample_grid.add_argument("--labels", default=None, help="Comma-separated labels to include. Defaults to all folder labels.")
    sample_grid.add_argument("--seed", type=int, default=13)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
        payload = summarize_dataset(args.data_root, args.metadata_csv, image_sample_limit=args.image_sample_limit)
        write_json(payload, args.out)
        print(f"Wrote dataset profile to {Path(args.out)}")
        return 0

    if args.command == "build-manifest":
        frame = build_manifest(
            args.data_root,
            metadata_csv=args.metadata_csv,
            absolute_paths=args.absolute_paths,
            pre_year=args.pre_year,
            post_year=args.post_year,
        )
        write_csv(frame, args.out)
        print(f"Wrote {len(frame)} manifest rows to {Path(args.out)}")
        return 0

    if args.command == "validate":
        payload = validate_dataset(
            args.data_root,
            metadata_csv=args.metadata_csv,
            pre_year=args.pre_year,
            post_year=args.post_year,
        )
        if args.out:
            write_json(payload, args.out)
            print(f"Wrote validation report to {Path(args.out)}")
        if payload["valid"]:
            print("Dataset validation passed.")
            return 0
        print("Dataset validation failed:")
        for issue in payload["issues"]:
            print(f"- {issue}")
        return 1

    if args.command == "sample-grid":
        labels = [item.strip() for item in args.labels.split(",")] if args.labels else None
        output = create_sample_grid(
            args.data_root,
            args.out,
            metadata_csv=args.metadata_csv,
            samples_per_label=args.samples_per_label,
            labels=labels,
            seed=args.seed,
        )
        print(f"Wrote sample grid to {output}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
