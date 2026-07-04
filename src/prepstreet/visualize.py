"""Small visual QA helpers."""

from __future__ import annotations

from pathlib import Path
import random

from .inventory import build_manifest
from .schema import FOLDER_LABELS


def create_sample_grid(
    data_root: str | Path,
    output_path: str | Path,
    metadata_csv: str | Path | None = None,
    samples_per_label: int = 3,
    labels: list[str] | None = None,
    seed: int = 13,
    tile_width: int = 256,
    tile_height: int = 128,
) -> Path:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Pillow is required to create sample grids.") from exc

    root = Path(data_root)
    manifest = build_manifest(root, metadata_csv=metadata_csv)
    manifest = manifest[(manifest["pre_image"] != "") & (manifest["post_image"] != "")]
    if manifest.empty:
        raise ValueError("No complete image pairs found.")

    available_labels = set(manifest["folder_label"].dropna().unique().tolist())
    ordered_labels = [label for label in FOLDER_LABELS.values() if label in available_labels]
    ordered_labels += sorted(available_labels - set(ordered_labels))
    selected_labels = labels or ordered_labels

    rng = random.Random(seed)
    selected_rows = []
    for label in selected_labels:
        group = manifest[manifest["folder_label"] == label]
        rows = group.to_dict("records")
        rng.shuffle(rows)
        selected_rows.append((label, rows[:samples_per_label]))

    cell_width = tile_width * 2
    cell_height = tile_height + 42
    grid_width = cell_width * samples_per_label
    grid_height = cell_height * len(selected_rows)
    canvas = Image.new("RGB", (grid_width, grid_height), "white")
    draw = ImageDraw.Draw(canvas)

    for row_index, (label, rows) in enumerate(selected_rows):
        for col_index in range(samples_per_label):
            x = col_index * cell_width
            y = row_index * cell_height
            draw.rectangle([x, y, x + cell_width - 1, y + cell_height - 1], outline=(220, 220, 220))
            if col_index >= len(rows):
                continue

            row = rows[col_index]
            pre_path = root / row["pre_image"]
            post_path = root / row["post_image"]
            with Image.open(pre_path).convert("RGB") as pre_image:
                pre_thumb = pre_image.resize((tile_width, tile_height))
            with Image.open(post_path).convert("RGB") as post_image:
                post_thumb = post_image.resize((tile_width, tile_height))

            canvas.paste(pre_thumb, (x, y + 28))
            canvas.paste(post_thumb, (x + tile_width, y + 28))
            title = f"{label} | {row['sample_id'][:36]}"
            draw.text((x + 6, y + 6), title, fill=(20, 20, 20))
            draw.text((x + 6, y + tile_height + 30), "pre 2023", fill=(80, 80, 80))
            draw.text((x + tile_width + 6, y + tile_height + 30), "post 2024", fill=(80, 80, 80))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    return output
