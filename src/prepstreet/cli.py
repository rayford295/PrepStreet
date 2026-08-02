"""Command line interface for PrepStreet dataset management."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .context import build_spatial_context
from .environmental import build_environmental_context
from .hazard_features import build_hazard_features
from .inventory import build_manifest, summarize_dataset, validate_dataset, write_csv, write_json
from .label_audit import build_label_audit
from .experiments import run_baseline_experiments
from .classifier_probe import run_classifier_probe
from .experiments_v2 import run_v2_experiments
from .generation import (
    evaluate_generation,
    generate_scenarios,
    run_controllability_test,
    train_generation_model,
)
from .retrieval_baseline import run_retrieval_baseline
from .semantic_labels import build_semantic_labels
from .surge import build_surge_features
from .nhc import (
    DEFAULT_WSP_CYCLE_END,
    DEFAULT_WSP_CYCLE_START,
    SUPPORTED_INUNDATION_MODES,
    SUPPORTED_PRODUCTS,
    export_nhc_shapefiles,
    fetch_extended_nhc_products,
    fetch_nhc_products,
    prepare_nhc_products,
)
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

    nhc_fetch = subparsers.add_parser("nhc-fetch", help="Download official NHC GIS products for a storm.")
    nhc_fetch.add_argument("--storm-id", default="AL142024", help="NHC storm id, for example AL142024 for Milton.")
    nhc_fetch.add_argument("--year", default=2024, type=int)
    nhc_fetch.add_argument("--out", default="data/external/nhc/AL142024", help="Raw output directory.")
    nhc_fetch.add_argument("--products", nargs="+", choices=SUPPORTED_PRODUCTS, default=list(SUPPORTED_PRODUCTS))
    nhc_fetch.add_argument("--no-unzip", action="store_true", help="Download zip files without extracting shapefiles.")

    nhc_export = subparsers.add_parser("nhc-export", help="Export downloaded NHC shapefiles to CSV and GeoJSON.")
    nhc_export.add_argument("--input", default="data/external/nhc/AL142024", help="Downloaded NHC raw directory.")
    nhc_export.add_argument("--out", default="data/processed/nhc/AL142024", help="Processed output directory.")

    nhc_prepare = subparsers.add_parser("nhc-prepare", help="Download and export NHC GIS products in one step.")
    nhc_prepare.add_argument("--storm-id", default="AL142024", help="NHC storm id, for example AL142024 for Milton.")
    nhc_prepare.add_argument("--year", default=2024, type=int)
    nhc_prepare.add_argument("--raw-dir", default="data/external/nhc/AL142024")
    nhc_prepare.add_argument("--processed-dir", default="data/processed/nhc/AL142024")
    nhc_prepare.add_argument("--products", nargs="+", choices=SUPPORTED_PRODUCTS, default=list(SUPPORTED_PRODUCTS))
    nhc_prepare.add_argument("--storm-name", default="MILTON")
    nhc_prepare.add_argument("--metadata-out", default="metadata/nhc_al142024_profile.json")

    nhc_extended = subparsers.add_parser(
        "nhc-extended-prepare",
        help="Download extended NHC WSP, arrival-time, inundation, and peak-surge products.",
    )
    nhc_extended.add_argument("--storm-id", default="AL142024", help="NHC storm id, for example AL142024 for Milton.")
    nhc_extended.add_argument("--year", default=2024, type=int)
    nhc_extended.add_argument("--out", default="data/reference/nhc/AL142024/extended")
    nhc_extended.add_argument("--processed-dir", default=None)
    nhc_extended.add_argument("--cycle-start", default=DEFAULT_WSP_CYCLE_START)
    nhc_extended.add_argument("--cycle-end", default=DEFAULT_WSP_CYCLE_END)
    nhc_extended.add_argument("--inundation-mode", choices=SUPPORTED_INUNDATION_MODES, default="latest")
    nhc_extended.add_argument("--storm-name", default="MILTON")
    nhc_extended.add_argument("--metadata-out", default="metadata/nhc_al142024_extended_profile.json")

    spatial = subparsers.add_parser(
        "build-spatial-context",
        help="Fetch OSM/Census context and generate spatial split and street-risk tables.",
    )
    spatial.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    spatial.add_argument("--out", default="data/reference/spatial_context")
    spatial.add_argument("--buffer-degrees", default=0.01, type=float)
    spatial.add_argument("--building-radius-m", default=50.0, type=float)
    spatial.add_argument("--metadata-out", default="metadata/spatial_context_profile.json")

    environmental = subparsers.add_parser(
        "build-environmental-context",
        help="Fetch NSI structures and sample USGS elevation plus NLCD land-cover features.",
    )
    environmental.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    environmental.add_argument("--out", default="data/reference/spatial_context")
    environmental.add_argument("--buffer-degrees", default=0.01, type=float)
    environmental.add_argument("--nsi-radius-m", default=50.0, type=float)
    environmental.add_argument("--workers", default=8, type=int)
    environmental.add_argument("--skip-elevation", action="store_true")
    environmental.add_argument("--skip-nlcd", action="store_true")
    environmental.add_argument("--metadata-out", default="metadata/environmental_context_profile.json")

    alphaearth = subparsers.add_parser(
        "alphaearth-prepare",
        help="Sample AlphaEarth Foundations annual embeddings (GEE) at every location.",
    )
    alphaearth.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    alphaearth.add_argument("--out", default="data/reference/spatial_context/sample_alphaearth_embeddings.csv")
    alphaearth.add_argument("--year", default=2023, type=int)
    alphaearth.add_argument("--ee-project", default=None)
    alphaearth.add_argument("--chunk-size", default=400, type=int)
    alphaearth.add_argument("--neighborhood-m", default=30, type=int)
    alphaearth.add_argument(
        "--allow-event-year",
        action="store_true",
        help="Override the 2024 leakage guard, only for an explicitly labeled leakage probe.",
    )
    alphaearth.add_argument("--metadata-out", default="metadata/alphaearth_profile.json")

    lgnd_aef = subparsers.add_parser(
        "lgnd-aef-prepare",
        help="Extract LGND-served AlphaEarth (AEF 2022) chip embeddings per sample (API key auth).",
    )
    lgnd_aef.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    lgnd_aef.add_argument("--out", default="data/reference/spatial_context/sample_lgnd_aef_features.csv")
    lgnd_aef.add_argument("--api-key", default=None, help="Defaults to LGND_API_KEY env var.")
    lgnd_aef.add_argument("--metadata-out", default="metadata/lgnd_aef_profile.json")

    label_audit = subparsers.add_parser(
        "audit-labels",
        help="Audit canonical human_damage_perception labels and annotation workbook consistency.",
    )
    label_audit.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    label_audit.add_argument("--annotations-xlsx", default="data/reference/annotations/llm_human_damage_annotations.xlsx")
    label_audit.add_argument("--out", default="data/reference/label_audit")
    label_audit.add_argument("--metadata-out", default="metadata/label_audit_profile.json")

    hazard_features = subparsers.add_parser(
        "build-hazard-features",
        help="Build sample-level NHC hazard feature table for modeling joins.",
    )
    hazard_features.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    hazard_features.add_argument("--nhc-processed-dir", default="data/reference/nhc/AL142024/processed")
    hazard_features.add_argument(
        "--nhc-extended-processed-dir",
        default="data/reference/nhc/AL142024/extended/processed",
    )
    hazard_features.add_argument(
        "--nhc-extended-download-dir",
        default="data/reference/nhc/AL142024/extended/downloads",
    )
    hazard_features.add_argument("--out", default="data/reference/modeling_features")
    hazard_features.add_argument("--metadata-out", default="metadata/sample_hazard_features_profile.json")

    baselines = subparsers.add_parser(
        "run-baselines",
        help="Run automated image, environmental, hazard, and semantic baseline experiments.",
    )
    baselines.add_argument("--data-root", required=True)
    baselines.add_argument("--manifest-csv", default="metadata/manifest.csv")
    baselines.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    baselines.add_argument("--environmental-csv", default="data/reference/spatial_context/sample_environmental_features.csv")
    baselines.add_argument("--hazard-csv", default="data/reference/modeling_features/sample_hazard_features.csv")
    baselines.add_argument("--out", default=None)
    baselines.add_argument("--image-feature-cache", default="outputs/features/pre_image_handcrafted_features.csv")
    baselines.add_argument("--seed", default=13, type=int)
    baselines.add_argument("--force-image-features", action="store_true")
    baselines.add_argument("--max-samples", default=None, type=int)

    semantic = subparsers.add_parser(
        "build-semantic-labels",
        help="Extract seven-category damage semantic weak labels from human and LLM descriptions.",
    )
    semantic.add_argument("--annotations-xlsx", default="data/reference/annotations/llm_human_damage_annotations.xlsx")
    semantic.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    semantic.add_argument("--out", default="data/reference/semantic_labels")
    semantic.add_argument("--metadata-out", default="metadata/semantic_labels_profile.json")

    v2 = subparsers.add_parser(
        "run-experiments-v2",
        help="Run grouped-CV suite: deep embeddings, oracle bound, multi-label, importance, segment utility.",
    )
    v2.add_argument("--data-root", required=True)
    v2.add_argument("--manifest-csv", default="metadata/manifest.csv")
    v2.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    v2.add_argument("--environmental-csv", default="data/reference/spatial_context/sample_environmental_features.csv")
    v2.add_argument("--hazard-csv", default="data/reference/modeling_features/sample_hazard_features.csv")
    v2.add_argument("--semantic-labels-csv", default="data/reference/semantic_labels/damage_semantic_labels.csv")
    v2.add_argument("--alphaearth-csv", default="data/reference/spatial_context/sample_alphaearth_embeddings.csv")
    v2.add_argument("--out", default="outputs/experiments/v2_full")
    v2.add_argument("--backbone", default="dinov2_vitb14")
    v2.add_argument("--n-splits", default=5, type=int)
    v2.add_argument("--seed", default=13, type=int)

    retrieval = subparsers.add_parser(
        "run-retrieval-baseline",
        help="Nearest-neighbor retrieval baseline over pre-disaster embeddings.",
    )
    retrieval.add_argument("--manifest-csv", default="metadata/manifest.csv")
    retrieval.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    retrieval.add_argument("--pre-embedding-cache", default="outputs/features/pre_image_deep_embeddings.csv")
    retrieval.add_argument("--out", default="outputs/experiments/retrieval_baseline")
    retrieval.add_argument("--n-splits", default=5, type=int)
    retrieval.add_argument("--n-neighbors", default=3, type=int)

    gen_train = subparsers.add_parser(
        "train-generation",
        help="Fine-tune the InstructPix2Pix generation model on pre->post pairs (train split).",
    )
    gen_train.add_argument("--data-root", required=True)
    gen_train.add_argument("--manifest-csv", default="metadata/manifest.csv")
    gen_train.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    gen_train.add_argument("--out", default="outputs/generation/ip2p_milton")
    gen_train.add_argument("--max-steps", default=12000, type=int)
    gen_train.add_argument("--batch-size", default=4, type=int)
    gen_train.add_argument("--learning-rate", default=5e-5, type=float)
    gen_train.add_argument("--seed", default=13, type=int)
    gen_train.add_argument("--severity-conditioned", action="store_true")

    gen_sample = subparsers.add_parser(
        "generate-scenarios",
        help="Generate post-disaster scenarios for a held-out split with a trained UNet.",
    )
    gen_sample.add_argument("--data-root", required=True)
    gen_sample.add_argument("--unet-dir", required=True)
    gen_sample.add_argument("--manifest-csv", default="metadata/manifest.csv")
    gen_sample.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    gen_sample.add_argument("--out", default="outputs/generation/ip2p_milton/generated_test")
    gen_sample.add_argument("--split", default="test")
    gen_sample.add_argument("--seed", default=13, type=int)
    gen_sample.add_argument(
        "--prompt-mode", default="constant", choices=["constant", "ground_truth", "predicted", "override"]
    )
    gen_sample.add_argument(
        "--predictions-csv", default="outputs/experiments/v2_full/classification_oof_predictions.csv"
    )
    gen_sample.add_argument(
        "--prediction-model-key",
        default="image_deep_env_hazard/random_forest_balanced",
        help="model_key row selector in predictions-csv, e.g. lgnd_aef_overhead/logistic_balanced.",
    )
    gen_sample.add_argument("--prompt-override", default=None)
    gen_sample.add_argument("--limit", default=None, type=int)

    gen_eval = subparsers.add_parser(
        "evaluate-generation",
        help="Evaluate generated scenarios vs copy-pre and retrieval baselines.",
    )
    gen_eval.add_argument("--data-root", required=True)
    gen_eval.add_argument("--generated-dir", required=True)
    gen_eval.add_argument("--manifest-csv", default="metadata/manifest.csv")
    gen_eval.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    gen_eval.add_argument("--out", default="outputs/generation/ip2p_milton/eval_test")
    gen_eval.add_argument("--split", default="test")

    cnn_probe = subparsers.add_parser(
        "run-cnn-probe",
        help="Fine-tune ResNet-50 on real post-disaster imagery, test on real vs generated test images.",
    )
    cnn_probe.add_argument("--data-root", required=True)
    cnn_probe.add_argument("--generated-dir", default="outputs/generation/ip2p_milton/generated_test")
    cnn_probe.add_argument("--manifest-csv", default="metadata/manifest.csv")
    cnn_probe.add_argument("--splits-csv", default="data/reference/spatial_context/spatial_splits.csv")
    cnn_probe.add_argument("--out", default="outputs/generation/ip2p_milton/cnn_probe")
    cnn_probe.add_argument("--epochs", default=8, type=int)
    cnn_probe.add_argument("--batch-size", default=16, type=int)

    controllability = subparsers.add_parser(
        "run-controllability",
        help="Generate a stratified subset under Cat1/Cat5/mild/severe prompts and probe severity response.",
    )
    controllability.add_argument("--data-root", required=True)
    controllability.add_argument("--unet-dir", required=True)
    controllability.add_argument("--out", default="outputs/generation/controllability")
    controllability.add_argument("--subset-size", default=100, type=int)
    controllability.add_argument("--seed", default=13, type=int)

    surge = subparsers.add_parser(
        "build-surge-features",
        help="Point-sample NHC per-advisory inundation GeoTIFFs at all street-view locations.",
    )
    surge.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    surge.add_argument("--raw-dir", default="data/external/nhc/AL142024/inundation")
    surge.add_argument("--out", default="data/reference/modeling_features/sample_surge_features.csv")
    surge.add_argument("--metadata-out", default="metadata/sample_surge_features_profile.json")

    train_probe = subparsers.add_parser(
        "train-site-probe",
        help="Fit the deployable AlphaEarth-only severity probe and save JSON coefficients.",
    )
    train_probe.add_argument(
        "--embeddings-csv", default="data/reference/spatial_context/sample_alphaearth_embeddings.csv"
    )
    train_probe.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    train_probe.add_argument("--out", default="data/reference/site_model/site_probe_alphaearth.json")

    assess = subparsers.add_parser(
        "assess-address",
        help="Address -> geocode -> AlphaEarth -> severity prior + report (research prototype).",
    )
    assess.add_argument("--address", required=True)
    assess.add_argument("--out", default="outputs/site_assessments/latest")
    assess.add_argument("--probe-json", default="data/reference/site_model/site_probe_alphaearth.json")
    assess.add_argument("--year", default=2023, type=int)
    assess.add_argument("--ee-project", default=None)
    assess.add_argument("--google-maps-api-key", default=None, help="Falls back to GOOGLE_MAPS_API_KEY env var.")
    assess.add_argument("--allow-event-year", action="store_true")

    site_demo = subparsers.add_parser(
        "build-site-demo",
        help="Generate a self-contained offline demo website from local example imagery.",
    )
    site_demo.add_argument(
        "--data-root",
        default="disaster-dataset-Yifan-all/Bi-temporal_hurricane",
    )
    site_demo.add_argument("--out", default="outputs/site_demo")
    site_demo.add_argument(
        "--embeddings-csv", default="data/reference/spatial_context/sample_alphaearth_embeddings.csv"
    )
    site_demo.add_argument("--locations-csv", default="data/reference/bi_temporal_hurricane/Location.csv")
    site_demo.add_argument("--probe-json", default="data/reference/site_model/site_probe_alphaearth.json")
    site_demo.add_argument("--per-class", default=2, type=int)
    site_demo.add_argument("--generated-dir", default="outputs/generation/ip2p_milton/generated_test")
    site_demo.add_argument("--controllability-dir", default="outputs/generation/controllability")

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

    if args.command == "nhc-fetch":
        downloaded = fetch_nhc_products(
            storm_id=args.storm_id,
            year=args.year,
            output_dir=args.out,
            products=args.products,
            unzip=not args.no_unzip,
        )
        print(f"Downloaded {len(downloaded)} NHC product zip files to {Path(args.out)}")
        return 0

    if args.command == "nhc-export":
        payload = export_nhc_shapefiles(input_dir=args.input, output_dir=args.out)
        print(f"Exported {payload['layers']} NHC GIS layers to {Path(args.out)}")
        return 0

    if args.command == "nhc-prepare":
        payload = prepare_nhc_products(
            storm_id=args.storm_id,
            year=args.year,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            products=args.products,
            storm_name=args.storm_name,
            metadata_out=args.metadata_out,
        )
        print(f"Prepared {payload['layers']} NHC GIS layers from {payload['download_count']} downloads.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "nhc-extended-prepare":
        payload = fetch_extended_nhc_products(
            storm_id=args.storm_id,
            year=args.year,
            output_dir=args.out,
            processed_dir=args.processed_dir,
            cycle_start=args.cycle_start,
            cycle_end=args.cycle_end,
            inundation_mode=args.inundation_mode,
            storm_name=args.storm_name,
            metadata_out=args.metadata_out,
        )
        print(f"Prepared {payload['download_count']} extended NHC files.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "build-spatial-context":
        payload = build_spatial_context(
            locations_csv=args.locations_csv,
            output_dir=args.out,
            buffer_degrees=args.buffer_degrees,
            building_radius_m=args.building_radius_m,
            metadata_out=args.metadata_out,
        )
        print(f"Built spatial context for {payload['sample_count']} samples.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "build-environmental-context":
        payload = build_environmental_context(
            locations_csv=args.locations_csv,
            output_dir=args.out,
            buffer_degrees=args.buffer_degrees,
            nsi_radius_m=args.nsi_radius_m,
            workers=args.workers,
            skip_elevation=args.skip_elevation,
            skip_nlcd=args.skip_nlcd,
            metadata_out=args.metadata_out,
        )
        print(f"Built environmental context for {payload['sample_count']} samples.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "alphaearth-prepare":
        from .alphaearth import extract_alphaearth_embeddings

        payload = extract_alphaearth_embeddings(
            locations_csv=args.locations_csv,
            out_csv=args.out,
            metadata_out=args.metadata_out,
            year=args.year,
            ee_project=args.ee_project,
            chunk_size=args.chunk_size,
            neighborhood_m=args.neighborhood_m,
            allow_event_year=args.allow_event_year,
        )
        print(
            f"Extracted AlphaEarth {payload['embedding_year']} embeddings for "
            f"{payload['n_samples']} samples ({payload['n_missing_point_values']} missing)."
        )
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "lgnd-aef-prepare":
        from .lgnd_aef import extract_lgnd_aef_features

        payload = extract_lgnd_aef_features(
            locations_csv=args.locations_csv,
            out_csv=args.out,
            metadata_out=args.metadata_out,
            api_key=args.api_key,
        )
        print(
            f"Extracted LGND AEF features for {payload['n_samples']} samples "
            f"({payload['n_chips_used']} chips, {payload['n_unassigned']} unassigned)."
        )
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "audit-labels":
        payload = build_label_audit(
            locations_csv=args.locations_csv,
            annotations_xlsx=args.annotations_xlsx,
            output_dir=args.out,
            metadata_out=args.metadata_out,
        )
        print(f"Audited {payload['sample_count']} canonical human damage labels.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "build-hazard-features":
        payload = build_hazard_features(
            locations_csv=args.locations_csv,
            nhc_processed_dir=args.nhc_processed_dir,
            nhc_extended_processed_dir=args.nhc_extended_processed_dir,
            nhc_extended_download_dir=args.nhc_extended_download_dir,
            output_dir=args.out,
            metadata_out=args.metadata_out,
        )
        print(f"Built hazard features for {payload['sample_count']} samples.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "run-baselines":
        payload = run_baseline_experiments(
            data_root=args.data_root,
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            environmental_csv=args.environmental_csv,
            hazard_csv=args.hazard_csv,
            output_dir=args.out,
            image_feature_cache=args.image_feature_cache,
            seed=args.seed,
            force_image_features=args.force_image_features,
            max_samples=args.max_samples,
        )
        print(f"Ran baselines for {payload['sample_count']} samples.")
        print(f"Wrote summary to {Path(payload['files']['summary'])}")
        return 0

    if args.command == "build-semantic-labels":
        payload = build_semantic_labels(
            annotations_xlsx=args.annotations_xlsx,
            locations_csv=args.locations_csv,
            output_dir=args.out,
            metadata_out=args.metadata_out,
        )
        print(f"Built semantic labels for {payload['sample_count']} samples.")
        print(f"Wrote profile to {Path(args.metadata_out)}")
        return 0

    if args.command == "run-experiments-v2":
        payload = run_v2_experiments(
            data_root=args.data_root,
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            environmental_csv=args.environmental_csv,
            hazard_csv=args.hazard_csv,
            semantic_labels_csv=args.semantic_labels_csv,
            alphaearth_csv=args.alphaearth_csv,
            output_dir=args.out,
            backbone=args.backbone,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        print(f"Ran v2 experiments for {payload['sample_count']} samples.")
        print(f"Wrote summary to {Path(payload['files']['summary'])}")
        return 0

    if args.command == "run-retrieval-baseline":
        metrics = run_retrieval_baseline(
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            pre_embedding_cache=args.pre_embedding_cache,
            output_dir=args.out,
            n_splits=args.n_splits,
            n_neighbors=args.n_neighbors,
        )
        print(f"Retrieval baseline severity macro-F1: {metrics['severity_macro_f1']}")
        return 0

    if args.command == "train-generation":
        payload = train_generation_model(
            data_root=args.data_root,
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            output_dir=args.out,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            severity_conditioned=args.severity_conditioned,
        )
        print(f"Trained generation model: {payload['unet_dir']}")
        return 0

    if args.command == "generate-scenarios":
        payload = generate_scenarios(
            data_root=args.data_root,
            unet_dir=args.unet_dir,
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            output_dir=args.out,
            split=args.split,
            seed=args.seed,
            prompt_mode=args.prompt_mode,
            predictions_csv=args.predictions_csv,
            prediction_model_key=args.prediction_model_key,
            prompt_override=args.prompt_override,
            limit=args.limit,
        )
        print(f"Generated {payload['count']} scenarios to {payload['output_dir']}")
        return 0

    if args.command == "run-controllability":
        results = run_controllability_test(
            data_root=args.data_root,
            unet_dir=args.unet_dir,
            output_dir=args.out,
            subset_size=args.subset_size,
            seed=args.seed,
        )
        print(json.dumps(results["conditions"], indent=2))
        return 0

    if args.command == "build-surge-features":
        payload = build_surge_features(
            locations_csv=args.locations_csv,
            raw_dir=args.raw_dir,
            output_csv=args.out,
            metadata_out=args.metadata_out,
        )
        print(f"Sampled surge features for {payload['sample_count']} samples.")
        return 0

    if args.command == "train-site-probe":
        from .site_assessment import train_site_probe

        payload = train_site_probe(
            embeddings_csv=args.embeddings_csv,
            locations_csv=args.locations_csv,
            out_json=args.out,
        )
        print(
            f"Trained {payload['feature_set']} probe on {payload['n_train']} samples "
            f"(in-sample macro-F1 {payload['train_macro_f1_in_sample']:.4f}); saved to {args.out}"
        )
        return 0

    if args.command == "assess-address":
        import os

        from .site_assessment import assess_address

        assessment = assess_address(
            address=args.address,
            out_dir=args.out,
            probe_json=args.probe_json,
            year=args.year,
            ee_project=args.ee_project,
            google_maps_api_key=args.google_maps_api_key or os.environ.get("GOOGLE_MAPS_API_KEY"),
            allow_event_year=args.allow_event_year,
        )
        prediction = assessment.get("prediction")
        if prediction:
            probs = ", ".join(
                f"{cls} {prediction['probabilities'][cls]:.1%}" for cls in prediction["probabilities"]
            )
            print(f"Predicted severity: {prediction['predicted_severity']} ({probs})")
        else:
            print(f"Prediction unavailable: {assessment.get('prediction_error')}")
        print(f"Report: {assessment['report_path']}")
        return 0

    if args.command == "build-site-demo":
        from .site_demo import build_site_demo

        payload = build_site_demo(
            data_root=args.data_root,
            out_dir=args.out,
            embeddings_csv=args.embeddings_csv,
            locations_csv=args.locations_csv,
            probe_json=args.probe_json,
            per_class=args.per_class,
            generated_dir=args.generated_dir,
            controllability_dir=args.controllability_dir,
        )
        print(
            f"Wrote {payload['n_examples']}-example demo site "
            f"({payload['n_with_generation']} with generated scenes) to {payload['index_html']}"
        )
        return 0

    if args.command == "evaluate-generation":
        results = evaluate_generation(
            data_root=args.data_root,
            generated_dir=args.generated_dir,
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            output_dir=args.out,
            split=args.split,
        )
        print(json.dumps(results, indent=2))
        return 0

    if args.command == "run-cnn-probe":
        results = run_classifier_probe(
            data_root=args.data_root,
            generated_dir=args.generated_dir,
            manifest_csv=args.manifest_csv,
            splits_csv=args.splits_csv,
            output_dir=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(json.dumps({k: v for k, v in results.items() if not isinstance(v, dict)}, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
