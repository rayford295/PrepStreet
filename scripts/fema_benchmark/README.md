# FEMA flood-zone benchmark (RQ3a)

Compares FEMA NFHL flood-hazard zones with observed street-level damage and with
pre-event model rankings on Hurricane Milton (Horseshoe Beach) and Hurricane Ian (CVIAN).

Run from the repository root:

```bash
python scripts/fema_benchmark/fema_milton.py   # join points to NFHL zones, grouped 5-fold CV, segment ranking
python scripts/fema_benchmark/fema_ian.py      # same protocol on the 4,078 Ian samples (166 blocks) + matched subset
python scripts/fema_benchmark/make_fig9.py     # paper figure (FEMA zones vs observed damage vs model rankings)
```

NFHL polygons were retrieved on 2026-10-02 from the FEMA public map service
(`hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28`) and are cached in
`data/reference/fema_benchmark/nfhl_*.geojson`. Outputs: zone joins (`*_fema_zones.csv`),
cross-validation tables (`fema_*_cv.csv`) and ranking tables (`fema_*_ranking.csv`).
Model rows are re-estimated from overhead (AlphaEarth), hazard and context features only
(no DINOv2 image features), so they differ from the main experiment by < 0.01 macro-F1.

`nfhl_ian.geojson` (≈130 MB, 8,811 polygons) exceeds GitHub's file limit and is not committed;
regenerate it with `python scripts/fema_benchmark/download_nfhl_ian.py` before running `fema_ian.py`.
