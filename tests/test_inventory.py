from pathlib import Path

from prepstreet.inventory import build_manifest, validate_dataset


HEADER = (
    "degree,score,trees,trash,building,water,image_path,year,root,summary,"
    "contrast,lon,lat,human_damage_perception\n"
)


def write_metadata(root: Path, sample_dir: Path) -> None:
    row = (
        f"Moderate,50,30,40,60,50,123,2024,{sample_dir.as_posix()},"
        "\"[]\",\"contrast\",-83.29,29.44,mild\n"
    )
    (root / "Location.csv").write_text(HEADER + row, encoding="utf-8")


def test_build_manifest_matches_sample_metadata(tmp_path: Path) -> None:
    sample_dir = tmp_path / "folder_0" / "pre_vs_post(1)"
    sample_dir.mkdir(parents=True)
    (sample_dir / "pre_2023.png").write_bytes(b"fake")
    (sample_dir / "post_2024.png").write_bytes(b"fake")
    write_metadata(tmp_path, sample_dir)

    manifest = build_manifest(tmp_path)

    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert row["sample_id"] == "pre_vs_post(1)"
    assert row["folder_label"] == "mild"
    assert row["metadata_match"]
    assert row["pre_image"] == "folder_0/pre_vs_post(1)/pre_2023.png"
    assert row["post_image"] == "folder_0/pre_vs_post(1)/post_2024.png"


def test_validate_flags_missing_post_image(tmp_path: Path) -> None:
    sample_dir = tmp_path / "folder_0" / "pre_vs_post(1)"
    sample_dir.mkdir(parents=True)
    (sample_dir / "pre_2023.png").write_bytes(b"fake")
    write_metadata(tmp_path, sample_dir)

    report = validate_dataset(tmp_path)

    assert report["valid"] is False
    assert report["checks"]["missing_post_image_count"] == 1
    assert report["checks"]["unexpected_png_count"] == 1
