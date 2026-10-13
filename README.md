# Seeing Hurricane Damage Before It Happens

**Multimodal GeoAI for Street-Level Prediction and Visualization**

[Yifan Yang](https://rayford295.github.io)<sup>1</sup>, Lei Zou<sup>1,\*</sup>

<sup>1</sup> Department of Geography, Texas A&M University · <sup>\*</sup> Corresponding author

[**Extended abstract (2027)**](paper/abstract2027/2026-10-13_abstract2027_extended_abstract_final.pdf) · [**Full manuscript (v7.1, in preparation)**](paper/reports/2026-10-10_manuscript_v7.1.pdf) · [**Live demo**](https://rayford295.github.io/PrepStreet/) · [**Results log**](docs/results/README.md)

---

<p align="center">
  <img src="paper/abstract2027/fig2_framework.png" alt="The predict–generate–integrate framework" width="92%">
</p>

> **TL;DR.** Street-view damage assessment is retrospective: it needs the post-disaster photo. PrepStreet asks how much of that damage is already legible *before* landfall. From pre-disaster street views, 10-m AlphaEarth embeddings, NHC forecasts, and geospatial context, a three-stage framework (A) predicts street-level severity, (B) generates a severity-conditioned post-storm image of the same street, and (C) integrates both into risk maps and inspection rankings. On Hurricanes Milton and Ian the pre-event models recover 86–93 % of a post-disaster image model's skill and rank streets far better than FEMA flood zones, which rank damage in reverse within a single town.

## Abstract

Street-view disaster studies remain retrospective, and preparedness products such as FEMA flood maps cannot separate damage on adjacent streets. We present a three-stage GeoAI framework that uses only pre-event information: street-view imagery, 10-m AlphaEarth embeddings, hurricane forecasts, and geospatial context. Stage A predicts street-level damage severity, Stage B generates a severity-conditioned post-storm image of each street, and Stage C integrates both into risk maps and inspection rankings. On Hurricane Milton (2,556 pre/post street-view pairs), pre-event information recovers 93 % of a post-disaster image model's macro-F1, with AlphaEarth the strongest single source; street-segment rankings reach Spearman ρ = 0.79, whereas FEMA flood zones rank damage in reverse (ρ = −0.27). On Hurricane Ian (4,078 samples), pre-event models recover 86–93 % of the post-disaster benchmark and rank spatial blocks at ρ = 0.83, against 0.47 for flood zones.

## Research questions

- **RQ1** To what extent can street-level hurricane damage be predicted from information available before landfall?
- **RQ2** What complementary information do the pre-event sources provide across viewpoints, damage types, and spatial extents, and does it hold across hurricanes?

## Framework

| Stage | What it does | Method | Validation |
| --- | --- | --- | --- |
| **A · Predict** | Mild / Moderate / Severe probability for every street-view location | Random forest on DINOv2 street-view features, AlphaEarth 10-m embeddings, NHC advisory features frozen before landfall, and NSI / elevation / NLCD / OSM context | Leakage-audited, forecast-only features; 5-fold CV grouped by street segment (Milton) or 0.005° block (Ian); benchmarked against a model that sees the post-disaster image (oracle) |
| **B · Generate** | A post-storm scenario of the *same* street | InstructPix2Pix fine-tuned on Milton pre/post pairs, conditioned on Stage A severity | Place fidelity (SSIM, LPIPS) and severity consistency read by an independent probe |
| **C · Integrate** | Risk map, inspection ranking, and scenario per unit | Expected severity = mean over samples of each segment or block (Eq. 1) | Spearman ρ against observed damage, compared with FEMA NFHL flood zones |

Stage B is evaluated on Milton only; Stages A and C are replicated on Ian.

## Case studies

| | Hurricane Milton (2024) | Hurricane Ian (2022) |
| --- | --- | --- |
| Study area | Horseshoe Beach, FL · 1.4 × 1.0 km | Lee County, FL · ≈ 37 × 34 km |
| Street-view samples | 2,556 co-located pre/post pairs (2023 / 2024) | 4,078 post-event Mapillary; 886 with a pre-landfall image |
| Severity labels | Human, 3-class (657 / 1,196 / 703) | Human, 3-class (1,394 / 1,522 / 1,162) |
| Pre-event inputs | Street view, AlphaEarth 2023, NHC AL142024, context | AlphaEarth 2021, NHC AL092022, context |
| Validation unit | 40 OSM street segments (≥ 5 samples) | 166 grid blocks of 0.005° (≥ 5 samples) |
| Stages | A, B, C | A, C |

## Main results

| | Milton | Ian |
| --- | ---: | ---: |
| Pre-event macro-F1 (best source combination) | 0.599 | 0.535–0.540 |
| Post-disaster image model (oracle) macro-F1 | 0.646 | — |
| Share of oracle skill recovered | 93 % | 86–93 % |
| Unit ranking ρ, pre-event model | **0.79** (0.77 for AlphaEarth + context + hazard) | **0.83** |
| Unit ranking ρ, FEMA flood zones | **−0.27** | 0.47 |
| Adding FEMA zones to the model | Δ macro-F1 < 0.01 | Δ macro-F1 < 0.01 |

- **AlphaEarth is the strongest single pre-event source**, and the overhead and street-level views are complementary: the embedding better anticipates fallen trees and structural damage, the street view retains an advantage for power lines.
- **Flood maps behave like forecasts**: a scale-dependent global condition that is uninformative or inverted within one town (Horseshoe Beach is 99.8 % inside the SFHA, and the VE zone was *less* damaged than AE) and only weakly positive across a county.
- **Generated scenarios preserve the depicted street** (LPIPS 0.37–0.39, SSIM 0.46–0.47) and become more faithful to observed damage as the severity condition improves (probe consistency 0.31 → 0.40 → 0.48 for none / predicted / true severity).

Full tables and per-run notes: [`docs/results/`](docs/results/README.md), in particular the [FEMA benchmark](docs/results/fema_flood_zone_benchmark.md) and the [Ian replication](docs/results/ian_mapillary_matched_cv.md).

## Repository structure

```text
PrepStreet/
├── paper/
│   ├── abstract2027/                 # 2027 extended abstract (canonical storyline) + Fig. 2
│   ├── manuscript_v7.reviewed.md# Full manuscript source (v7.1)
│   ├── reports/                 # Built .docx / .pdf of every manuscript version
│   └── figures/                 # Figure sources by version (abstract2027_v3, manuscript_v7, ...)
├── src/prepstreet/              # Python package: data inventory, NHC/AlphaEarth/context
│                                #   feature builders, experiments, generation, site demo
├── scripts/                     # Paper figures, FEMA benchmark, Ian/Eaton validation, docx builders
│   └── fema_benchmark/          # NFHL download + Milton/Ian flood-zone comparison
├── data/reference/              # Tracked non-image data: labels, NHC products, OSM/NSI/NLCD
│                                #   context, AlphaEarth embeddings, splits, FEMA benchmark tables
├── docs/                        # Design notes, research logs, results/ (one file per run)
├── configs/, metadata/, tests/  # Dataset config templates, small profiles, unit tests
├── DATASET.md                   # Dataset card and data dictionary
└── images/                      # README figures
```

Raw street-view imagery is **not** committed (see [DATASET.md](DATASET.md)); everything derived from it that the paper needs is under `data/reference/`.

## Reproducing the pipeline

```bash
git clone https://github.com/rayford295/PrepStreet.git && cd PrepStreet
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Place the Horseshoe Beach bi-temporal imagery outside the repo (or symlink under `data/raw/`) and point `--data-root` at it. The stages below rebuild the tracked reference data and the experiments; each writes a small JSON profile under `metadata/`.

```bash
# 1. Inventory and validate the image dataset
prepstreet validate --data-root <Bi-temporal_hurricane> --out metadata/validation_report.json
prepstreet build-manifest --data-root <Bi-temporal_hurricane> --out metadata/manifest.csv

# 2. Pre-event hazard and context features (NHC AL142024, OSM, NSI, elevation, NLCD, Census)
prepstreet nhc-prepare          --storm-id AL142024 --year 2024 --raw-dir data/external/nhc/AL142024 \
                                --processed-dir data/processed/nhc/AL142024
prepstreet nhc-extended-prepare --storm-id AL142024 --year 2024 --out data/reference/nhc/AL142024/extended
prepstreet build-spatial-context       --locations-csv data/reference/bi_temporal_hurricane/Location.csv --out data/reference/spatial_context
prepstreet build-environmental-context --locations-csv data/reference/bi_temporal_hurricane/Location.csv --out data/reference/spatial_context
prepstreet build-hazard-features       --locations-csv data/reference/bi_temporal_hurricane/Location.csv --out data/reference/modeling_features

# 3. AlphaEarth embeddings (Google Earth Engine; 2023 annual composite — 2024 is blocked by the leakage guard)
earthengine authenticate
prepstreet alphaearth-prepare --locations-csv data/reference/bi_temporal_hurricane/Location.csv \
                              --out data/reference/spatial_context/sample_alphaearth_embeddings.csv \
                              --year 2023 --ee-project <your-gee-project>

# 4. Stage A experiments (all feature sets, grouped CV, oracle benchmark)
prepstreet run-experiments-v2 --help

# 5. Stage C FEMA benchmark and Ian replication
python scripts/fema_benchmark/fema_milton.py
python scripts/fema_benchmark/download_nfhl_ian.py && python scripts/fema_benchmark/fema_ian.py
python scripts/ian_block_table.py

# 6. Figures and documents
python scripts/make_fig2_abstract2027_v3.py          # framework (script version; the paper uses the author's redraw)
python scripts/make_fig6_abstract2027_v3.py          # Milton segment + Ian block maps vs FEMA
python scripts/build_manuscript_docx_v6.py paper/manuscript_v7.reviewed.md paper/reports/<out>.docx paper/figures/manuscript_v7
prepstreet build-site-demo                      # offline demo site
```

Design notes for the individual components: [AlphaEarth integration](docs/alphaearth_integration.md), [NHC forecast products](docs/nhc_milton_forecast_data.md), [site assessment / demo](docs/site_assessment_design.md), [repository guide](docs/repository_guide.md).

## Data sources

| Source | Role | Reference |
| --- | --- | --- |
| Bi-temporal Horseshoe Beach street views, human severity labels | Milton samples, training targets | Yang et al. (2025) |
| CVIAN Mapillary street views, Lee County | Ian samples | Li et al. (2025, *ISPRS J. Photogramm.*) |
| AlphaEarth Foundations annual embeddings (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) | Overhead 10-m context | Brown et al. (2025) |
| NHC best track, forecast cone, wind radii, wind-speed probabilities, surge | Hazard forecast features | NOAA / NHC |
| OSM, National Structure Inventory, USGS 3DEP, NLCD, Census ACS | Geospatial context | — |
| FEMA National Flood Hazard Layer | Benchmark only (never a model input) | FEMA (2023) |

## Citation

The extended abstract is under review for the AAG 2027 GeoAI for Disaster Resilience II session; the full manuscript is in preparation. Until then, please cite the repository and the dataset paper:

```bibtex
@misc{yang2026prepstreet,
  title   = {Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization},
  author  = {Yang, Yifan and Zou, Lei},
  year    = {2026},
  howpublished = {\url{https://github.com/rayford295/PrepStreet}},
  note    = {Extended abstract, 2027; manuscript in preparation}
}

@article{yang2025hyperlocal,
  title   = {Hyperlocal disaster damage assessment using bi-temporal street-view imagery and pre-trained vision models},
  author  = {Yang, Yifan and Zou, Lei and Zhou, Bing and Li, Daoyang and Lin, Binbin and Abedin, Joynal and Yang, Mingzheng},
  journal = {Computers, Environment and Urban Systems},
  volume  = {121},
  pages   = {102335},
  year    = {2025},
  doi     = {10.1016/j.compenvurbsys.2025.102335}
}
```

## Acknowledgements

Street-view imagery for Hurricane Ian comes from the CVIAN dataset (Li et al., 2025; Mapillary); hazard products from the National Hurricane Center; embeddings from Google Earth Engine (AlphaEarth Foundations). This work was conducted in Lei Zou's research group at the Department of Geography, Texas A&M University ([autogeoai4sci](https://autogeoai4sci.github.io)).

## Contact

Yifan Yang ·  · [rayford295.github.io](https://rayford295.github.io)
