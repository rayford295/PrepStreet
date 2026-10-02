# FEMA flood-zone benchmark — results summary (2026-10-02)

Scripts: `scripts/fema_benchmark/`. Outputs: `data/reference/fema_benchmark/`. Figure: `paper/figures/fig9_fema_comparison.png`.

## Hurricane Milton (Horseshoe Beach, 2,556 points, 40 segments)
- Zone shares: AE 1,968 (77.0%), VE 583 (22.8%), X 5 (0.2%) → 99.8% inside the SFHA.
- Observed severity by zone: AE mean 1.10 (32.2% Severe); VE mean 0.74 (11.5% Severe). Point-level Spearman(tier, severity) = −0.21; AUC(Severe) = 0.41.
- Structures near VE points: foundation height 5.8 ft vs 3.9 ft (AE); tree canopy 0% vs 3.7%; impervious 60% vs 46%.
- Grouped 5-fold CV macro-F1: FEMA only 0.239 ± 0.065; env+hazard 0.556; +FEMA 0.546; AlphaEarth 0.590; +FEMA 0.588; AlphaEarth+env+hazard 0.603; +FEMA 0.601.
- Segment ranking (Spearman ρ): FEMA SFHA share −0.23, FEMA tier −0.27; AlphaEarth 0.75; AlphaEarth+env+hazard 0.77 (unchanged with FEMA). Top-20% Jaccard 0.78 (model) vs 0.00–0.14 (FEMA).

## Hurricane Ian (CVIAN, 4,078 samples, 166 blocks ≥ 5)
- Zone shares: AE 3,744 (91.8%), VE 44, X-0.2% 114, X-min 132, open water 44.
- Severe share by zone: X-min 1.5%, X-0.2% 5.3%, AE 30.7%, VE 11.4%. Point-level ρ = 0.18; AUC(Severe) = 0.53.
- Grouped 5-fold CV macro-F1: FEMA only 0.251; hazard 0.445; hazard+FEMA 0.446; AlphaEarth 0.534; +FEMA 0.536; hazard+AlphaEarth 0.535; +FEMA 0.540.
- Block ranking ρ: FEMA SFHA share 0.47, tier 0.42; hazard 0.60; AlphaEarth 0.82; hazard+AlphaEarth 0.83 (+FEMA 0.83). Jaccard 0.47–0.50 (model) vs 0.12–0.14 (FEMA).
- Matched Mapillary subset (74 blocks): FEMA 0.35 (SFHA) / 0.27 (tier) vs pre-event models 0.70–0.77 and same-fold oracle 0.78–0.79.

Interpretation: flood maps behave like forecast products — a scale-dependent global condition, uninformative or inverted within one town, weakly positive across a region — and add no information beyond the other pre-event sources.
