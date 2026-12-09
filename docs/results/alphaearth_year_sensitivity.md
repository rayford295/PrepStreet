# AlphaEarth Embedding-Year Sensitivity (Milton, 2026-12-09)

The 2023 annual composite includes observations made after Hurricane Idalia
(2023-08-30), whose damage the Milton labels partly record. This check repeats the
AlphaEarth-only model with the 2022 composite, which predates Idalia, Helene, and
Milton. Script: `scripts/alphaearth_year_sensitivity.py`.

Embeddings were read from the public Cloud-Optimized GeoTIFF mirror (Source
Cooperative, `tge-labs/aef`). Resampling 2023 from that mirror matches the tracked
Earth Engine features (correlation 0.993 for the point vector and 0.9997 for the
30-m neighborhood mean) and reproduces the main result.

Random forest, five folds grouped by street segment, 2,556 samples, 40 segments:

| Embedding | Macro-F1 (fold mean ± SD) | Segment ρ |
| --- | ---: | ---: |
| 2023, tracked Earth Engine features | 0.590 ± 0.075 | 0.75 |
| 2023, resampled from the mirror | 0.591 ± 0.088 | 0.75 |
| 2022, resampled from the mirror | 0.580 ± 0.091 | 0.80 |

The 2022 embedding performs about as well as the 2023 embedding, so the skill does
not depend on observations made after Idalia.
