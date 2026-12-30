# Forecast Lead Time and Few-Label Transfer

Run date: 2026-12-30. Two analyses added for the 2026-12-30 manuscript revision
(Appendix B, Table A2; Section 5.4, Table 8).

```bash
python scripts/forecast_lead_time_sensitivity.py milton
python scripts/forecast_lead_time_sensitivity.py ian --track DIR --wsp DIR            # needs the public NHC archive of AL092022
python scripts/forecast_lead_time_sensitivity.py ian --track DIR --wsp DIR --matched  # 886 Mapillary-matched samples
python scripts/few_label_transfer.py milton
python scripts/few_label_transfer.py ian
```

## 1. Forecast Lead Time

Hazard features are rebuilt from the advisories issued at least L hours before
landfall. The archived hazard features pool every advisory of a storm, including
some issued after landfall. Six rebuilt columns match the archived ones for every
sample when all advisories are used.

| Storm | Advisories used | Count | Features | Model | Macro-F1 | Unit rho |
| --- | --- | ---: | --- | --- | ---: | ---: |
| Milton | full archive | 41 | hazard | RF | 0.311 | -0.20 |
| Milton | full archive | 41 | hazard + AlphaEarth | RF | 0.586 | 0.76 |
| Milton | >= 0 h | 34 | hazard | RF | 0.311 | -0.20 |
| Milton | >= 0 h | 34 | hazard + AlphaEarth | RF | 0.586 | 0.76 |
| Milton | >= 24 h | 26 | hazard | RF | 0.311 | -0.20 |
| Milton | >= 24 h | 26 | hazard + AlphaEarth | RF | 0.586 | 0.76 |
| Milton | >= 48 h | 18 | hazard | RF | 0.311 | -0.20 |
| Milton | >= 48 h | 18 | hazard + AlphaEarth | RF | 0.586 | 0.76 |
| Milton | >= 72 h | 10 | hazard | RF | 0.311 | -0.20 |
| Milton | >= 72 h | 10 | hazard + AlphaEarth | RF | 0.586 | 0.76 |
| Milton | >= 96 h | 2 | hazard | LR | 0.348 | 0.15 |
| Milton | >= 96 h | 2 | hazard + AlphaEarth | RF | 0.585 | 0.75 |
| Milton | none | 0 | AlphaEarth | RF | 0.590 | 0.75 |
| Ian | full archive | 68 | hazard | RF | 0.441 | 0.60 |
| Ian | full archive | 68 | hazard + AlphaEarth | LR | 0.531 | 0.82 |
| Ian | >= 0 h | 44 | hazard | RF | 0.441 | 0.59 |
| Ian | >= 0 h | 44 | hazard + AlphaEarth | RF | 0.541 | 0.83 |
| Ian | >= 24 h | 34 | hazard | LR | 0.435 | 0.54 |
| Ian | >= 24 h | 34 | hazard + AlphaEarth | RF | 0.537 | 0.83 |
| Ian | >= 48 h | 26 | hazard | LR | 0.438 | 0.57 |
| Ian | >= 48 h | 26 | hazard + AlphaEarth | RF | 0.546 | 0.83 |
| Ian | >= 72 h | 18 | hazard | RF | 0.410 | 0.47 |
| Ian | >= 72 h | 18 | hazard + AlphaEarth | LR | 0.541 | 0.82 |
| Ian | >= 96 h | 10 | hazard | RF | 0.403 | 0.45 |
| Ian | >= 96 h | 10 | hazard + AlphaEarth | RF | 0.543 | 0.82 |
| Ian | none | 0 | AlphaEarth | LR | 0.534 | 0.82 |

On the 886 matched samples, hazard + AlphaEarth reaches a macro-F1 of 0.564 with
advisories issued before landfall, 0.559 at 24 h, and 0.561 at 48 h; the reported
value with the full archive is 0.562.

Reading: advisories issued after landfall do not drive the results. Lead time
matters for forecasts used alone at county extent and matters little once the
embedding is included.

## 2. Few-Label Transfer

AlphaEarth features, random forest, 20 random draws of k inspected units; test
units exclude the inspected ones and samples within 60 m. Mean and SD of macro-F1,
and mean unit-level rho.

| Target | k | Use of the labels | Macro-F1 | SD | rho |
| --- | ---: | --- | ---: | ---: | ---: |
| Milton | 2 | source only | 0.324 | 0.008 | 0.73 |
| Milton | 2 | rank + shares | 0.419 | 0.062 | 0.73 |
| Milton | 2 | source + target | 0.350 | 0.096 | 0.46 |
| Milton | 2 | target only | 0.312 | 0.089 | 0.22 |
| Milton | 5 | source only | 0.322 | 0.010 | 0.72 |
| Milton | 5 | rank + shares | 0.460 | 0.045 | 0.72 |
| Milton | 5 | source + target | 0.385 | 0.074 | 0.56 |
| Milton | 5 | target only | 0.350 | 0.072 | 0.44 |
| Milton | 10 | source only | 0.318 | 0.019 | 0.65 |
| Milton | 10 | rank + shares | 0.448 | 0.059 | 0.65 |
| Milton | 10 | source + target | 0.489 | 0.074 | 0.65 |
| Milton | 10 | target only | 0.475 | 0.083 | 0.63 |
| Milton | 20 | source only | 0.289 | 0.050 | 0.56 |
| Milton | 20 | rank + shares | 0.438 | 0.065 | 0.56 |
| Milton | 20 | source + target | 0.563 | 0.079 | 0.71 |
| Milton | 20 | target only | 0.554 | 0.088 | 0.73 |
| Ian | 2 | source only | 0.181 | 0.000 | 0.63 |
| Ian | 2 | rank + shares | 0.386 | 0.058 | 0.63 |
| Ian | 2 | source + target | 0.304 | 0.055 | 0.41 |
| Ian | 2 | target only | 0.283 | 0.063 | 0.23 |
| Ian | 5 | source only | 0.181 | 0.001 | 0.63 |
| Ian | 5 | rank + shares | 0.436 | 0.023 | 0.63 |
| Ian | 5 | source + target | 0.392 | 0.052 | 0.59 |
| Ian | 5 | target only | 0.397 | 0.059 | 0.51 |
| Ian | 10 | source only | 0.181 | 0.001 | 0.63 |
| Ian | 10 | rank + shares | 0.445 | 0.013 | 0.63 |
| Ian | 10 | source + target | 0.425 | 0.055 | 0.66 |
| Ian | 10 | target only | 0.435 | 0.049 | 0.64 |
| Ian | 20 | source only | 0.181 | 0.002 | 0.63 |
| Ian | 20 | rank + shares | 0.450 | 0.008 | 0.63 |
| Ian | 20 | source + target | 0.476 | 0.027 | 0.72 |
| Ian | 20 | target only | 0.480 | 0.024 | 0.71 |

Reading: with five inspected units, the transferred ranking cut at their class
shares beats a model trained on those units alone (18 of 20 draws on Milton, 14 of
20 on Ian). With 10 units the approaches are similar, and with 20 local training
is better.
