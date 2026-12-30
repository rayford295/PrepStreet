<div align="center">

# PrepStreet

**Seeing Hurricane Damage Before It Happens**<br>
*Multimodal GeoAI for street-level prediction and visualization*

[![arXiv](https://img.shields.io/badge/arXiv-2612.00626-b31b1b)](https://arxiv.org/abs/2612.00626)
[![Demo](https://img.shields.io/badge/demo-project%20page-500000)](https://rayford295.github.io/PrepStreet/)
[![Results](https://img.shields.io/badge/results-run%20log-168a58)](docs/results/README.md)

<img src="paper/arxiv/figures/fig2.png" alt="PrepStreet framework: multimodal pre-event inputs, A Predict, B Generate, C Integrate" width="820">

</div>

> **Paper:** [arXiv:2612.00626](https://arxiv.org/abs/2612.00626) (cs.CV, 2026-12-01).
> Latest version (2026-12-30, revised after co-author review):
> [PDF](paper/arxiv/main.pdf), with the LaTeX source in [paper/arxiv](paper/arxiv/); the arXiv
> listing still shows v1 until the replacement is posted.
> Yifan Yang<sup>a</sup>, Lei Zou<sup>a</sup>, Hao Tian<sup>a</sup>, Wenjing Gong<sup>b</sup>, Bing Zhou<sup>c</sup>, Heng Cai<sup>a</sup>, Zhengzhong Tu<sup>d</sup>, and Andrew Klein<sup>a</sup>.<br>
> <sup>a</sup> Department of Geography, <sup>b</sup> Department of Landscape Architecture and Urban Planning, and <sup>d</sup> Department of Computer Science and Engineering, Texas A&M University; <sup>c</sup> Department of Geography and Sustainability, University of Tennessee, Knoxville.

Street-view damage assessment is retrospective: it needs the post-disaster
photo. PrepStreet asks how much of that damage is already legible **before
landfall**. From pre-disaster street views, 10-m AlphaEarth embeddings,
National Hurricane Center forecasts, and geospatial context, a three-stage
framework **(A) predicts** street-level severity, **(B) generates** a
severity-conditioned post-storm image of the same street, and **(C)
integrates** both into risk maps and inspection rankings, benchmarked against
FEMA flood zones.

> **Data note.** The Horseshoe Beach panoramas date from 2023-08-29 and
> 2024-10-17 (one week after Milton). The town was also struck by Idalia
> (2023-08-30) and Helene (2024-09-26), so "Milton" names the post-event
> observation and does not assign cause. NOAA aerial imagery from 2023-08-31
> and 2024-10-02 (`scripts/noaa_aerial_mosaic.py`) can separate the storms.

## Research questions

1. **Prediction (Stage A).** To what extent can pre-hurricane information
   predict street-level damage?
2. **Sources (Stage A).** How do different pre-hurricane data sources contribute
   to the prediction, and does their contribution hold across hurricanes?
3. **Generation (Stage B).** Can severity-conditioned generation produce
   post-disaster scenarios that preserve the depicted street and convey the
   predicted severity?
4. **Ranking (Stage C).** How well do the resulting street-level rankings
   prioritize streets for inspection, compared with FEMA flood zones and forecast
   products?

Developed on Hurricane Milton (Horseshoe Beach, FL; 2,556 co-located pre/post
panoramas, 40 street segments) and replicated on Hurricane Ian (Lee County,
FL; 4,078 Mapillary samples, 166 spatial blocks). All validation is
leakage-audited and grouped by segment or block.

## Findings

- **Pre-event information recovers 93% of a post-disaster image model's
  macro-F1** on Milton (0.599 vs 0.646) and 86–93% on Ian. The AlphaEarth
  embedding is the strongest single source, and the result holds with forecasts
  issued up to 96 h before landfall
  ([lead time](docs/results/lead_time_and_few_label_transfer.md)).
- **Learned rankings beat flood maps at the street scale.** Segment ranking
  reaches Spearman ρ = 0.79 on Milton while FEMA zones show no positive
  association with damage (ρ = −0.27, 95% CI −0.57 to 0.06); on Ian, blocks rank at ρ = 0.83 against 0.47 for
  flood zones. Adding FEMA zones as features changes macro-F1 by < 0.01.
- **Flood maps behave like forecasts**: a scale-dependent global condition,
  uninformative or inverted within one town (Horseshoe Beach is 99.8% inside
  the SFHA and the VE zone was *less* damaged than AE), weakly positive across
  a county.
- **Rankings transfer across hurricanes; damage classes need a few local
  labels.** A model trained only on Ian ranks Milton's segments at
  ρ = 0.70–0.72 without any Milton label. Labels from five inspected units raise
  macro-F1 from 0.32 to 0.46 on Milton and from 0.18 to 0.44 on Ian
  ([few-label transfer](docs/results/lead_time_and_few_label_transfer.md)). Within one event,
  coordinates alone rank units at ρ ≈ 0.8; when whole units are held out by
  region with a 60-m buffer they fall to 0.14–0.46 while the embedding keeps
  0.61–0.64
  ([robustness notes](docs/results/robustness_spatial_crossevent.md)).
- **Generated scenarios keep the depicted street** (LPIPS 0.37–0.39, SSIM
  0.46–0.47) and grow more faithful to observed damage as the severity
  condition improves (severity consistency 0.31 → 0.40 → 0.48 for none /
  predicted / true severity).

## Results

Unit-level ranking against observed damage (Spearman ρ, grouped
cross-validation).

| Ranking source | Milton · 40 segments | Ian · 166 blocks |
| --- | :---: | :---: |
| FEMA flood-zone tier | −0.27 | 0.42 |
| FEMA SFHA share | −0.23 | 0.47 |
| Hazard forecast features | — | 0.60 |
| AlphaEarth embedding | 0.75 | 0.82 |
| **AlphaEarth + context + hazard** | **0.77** | **0.83** |
| All pre-event sources incl. street view | **0.79** | — |

<table>
  <tr>
    <td width="50%"><img src="paper/arxiv/figures/fig6.png" alt="Observed, model, and FEMA maps for Milton and Ian"></td>
    <td width="50%"><img src="paper/arxiv/figures/fig3.png" alt="Source importance and damage-type anticipatability"></td>
  </tr>
  <tr>
    <td><sub><b>Risk maps.</b> Observed damage, pre-event model, and FEMA flood zones for Milton street segments (top) and Ian blocks (bottom).</sub></td>
    <td><sub><b>What each source sees.</b> Permutation importance of the four pre-event families and anticipatability by damage type.</sub></td>
  </tr>
  <tr>
    <td><img src="paper/arxiv/figures/fig5.png" alt="Severity-conditioned generated post-storm scenes"></td>
    <td><img src="paper/arxiv/figures/fig7.png" alt="FEMA flood zones versus observed damage"></td>
  </tr>
  <tr>
    <td><sub><b>Stage B.</b> Pre-disaster view, generated scenario conditioned on predicted severity, and the observed post-storm view.</sub></td>
    <td><sub><b>FEMA benchmark.</b> Observed severity by flood zone and ranking agreement, model vs flood map, on both hurricanes.</sub></td>
  </tr>
</table>

Per-run notes, full tables, and the FEMA benchmark are in
[`docs/results/`](docs/results/README.md).

## Quick start

```bash
pip install -e ".[dev]" && pytest
prepstreet validate --data-root <Bi-temporal_hurricane>              # image inventory (imagery stays local)
prepstreet build-hazard-features --locations-csv data/reference/bi_temporal_hurricane/Location.csv --out data/reference/modeling_features
prepstreet alphaearth-prepare --locations-csv data/reference/bi_temporal_hurricane/Location.csv --year 2023 --ee-project <gee-project> \
    --out data/reference/spatial_context/sample_alphaearth_embeddings.csv
prepstreet run-experiments-v2 --help                                 # Stage A, all feature sets, grouped CV, oracle
python scripts/fema_benchmark/fema_milton.py && python scripts/fema_benchmark/fema_ian.py   # Stage C benchmark
python scripts/robustness_strict_spatial.py                               # robustness (Table 7)
python scripts/few_label_transfer.py milton                               # few-label transfer (Table 8)
python scripts/forecast_lead_time_sensitivity.py milton                   # forecast lead time (Table A2)
python scripts/make_fig6_abstract2027_v3.py                               # figures
```

Tracked reference data (labels, NHC products, context, embeddings, FEMA
tables) live under `data/reference/`; raw imagery does not. See
[`DATASET.md`](DATASET.md) and [`docs/repository_guide.md`](docs/repository_guide.md).

```text
src/prepstreet/       package: inventory, NHC / AlphaEarth / context features, experiments, generation
scripts/              figures, FEMA benchmark, Ian replication
data/reference/       tracked non-image data
paper/arxiv/          manuscript: LaTeX source, PDF, figures
docs/                 design notes, results/
```

## Citation

```bibtex
@misc{yang2026prepstreet,
  title         = {Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for
                   Street-Level Prediction and Visualization},
  author        = {Yang, Yifan and Zou, Lei and Tian, Hao and Gong, Wenjing and Zhou, Bing and
                   Cai, Heng and Tu, Zhengzhong and Klein, Andrew},
  year          = {2026},
  eprint        = {2612.00626},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.00626},
  url           = {https://arxiv.org/abs/2612.00626}
}
```

The Milton street-view dataset and labels are from
[Yang et al. (2025)](https://doi.org/10.1016/j.compenvurbsys.2025.102335),
*Computers, Environment and Urban Systems*; the Ian samples from the CVIAN
dataset (Li et al., 2025, *ISPRS J. Photogramm.*).
