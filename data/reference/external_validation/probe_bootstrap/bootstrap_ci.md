# External Probe Bootstrap Confidence Intervals

2000 bootstrap resamples, seed 13. `sample` resamples individual
test samples; `block_cluster` resamples spatial blocks with replacement and is
the defensible scheme for spatially dependent data.

| Event | Probe | Scheme | n | Blocks | Macro-F1 | 95% CI |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ian | alphaearth_overhead (full-set headline) | sample | 415 | 6 | 0.5687 | [0.5203, 0.6142] |
| ian | alphaearth_overhead (full-set headline) | block_cluster | 415 | 6 | 0.5687 | [0.4427, 0.6729] |
| ian | hazard_alphaearth (non-street stack) | sample | 415 | 6 | 0.5840 | [0.5360, 0.6293] |
| ian | hazard_alphaearth (non-street stack) | block_cluster | 415 | 6 | 0.5840 | [0.4366, 0.6628] |
| eaton | alphaearth_overhead (study_development) | sample | 1534 | 28 | 0.4825 | [0.4663, 0.4994] |
| eaton | alphaearth_overhead (study_development) | block_cluster | 1534 | 28 | 0.4825 | [0.4290, 0.5243] |
| eaton | alphaearth_overhead (model_validation) | sample | 1284 | 30 | 0.4497 | [0.4278, 0.4715] |
| eaton | alphaearth_overhead (model_validation) | block_cluster | 1284 | 30 | 0.4497 | [0.3853, 0.4956] |
| eaton | alphaearth_overhead (spatial_confirmation) | sample | 5484 | 159 | 0.4367 | [0.4273, 0.4456] |
| eaton | alphaearth_overhead (spatial_confirmation) | block_cluster | 5484 | 159 | 0.4367 | [0.4047, 0.4669] |
