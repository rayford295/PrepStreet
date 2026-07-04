# Local Data Area

This directory is a landing area for local-only data. Raw imagery is ignored by git.

Recommended options:

1. Keep the dataset at its original path and pass `--data-root` to the CLI.
2. Create a local symlink or junction from `data/raw/Bi-temporal_hurricane` to the dataset.
3. Store derived, non-sensitive tables under `metadata/` when they are small enough to review.

Do not commit raw street-view imagery, shapefiles, generated contact sheets, checkpoints, or experiment outputs unless the project license and data review explicitly allow it.

The project now keeps approved non-image reference data under `data/reference/`, including metadata CSV files, boundary GIS files, and NHC hurricane forecast/track products. Raw image directories remain ignored.
