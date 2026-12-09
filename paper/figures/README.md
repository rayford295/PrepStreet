# Paper figures

Current (manuscript v5, figures v6, 2026-10-03), produced by `scripts/make_paper_figures_v6.py`:

| File | Manuscript figure |
| --- | --- |
| fig1_study_area | Fig. 1 Study area and Milton best track |
| fig1_framework.drawio | Fig. 2 Framework (concept figure, drawn by hand in draw.io) |
| fig3_importance_semantics | Fig. 3 Permutation importance and damage-type anticipatability |
| fig4_segment_maps | Fig. 4 Street-segment maps (observed, model, elevation heuristic, FEMA tier) |
| fig5_fema_comparison | Fig. 5 FEMA flood zones vs observed damage and model rankings |
| docx_media/image5.png | Fig. 6 Qualitative generation grid (original; needs generated images to redraw) |
| fig7_error_ladder | Fig. 7 Generation error ladder |
| fig8_controllability | Fig. 8 Scenario controllability |
| fig9_crossevent | Fig. 9 Cross-event recovery and Ian matched subset |

`archive_v4/` holds the superseded v4 figures (old numbering); `docx_media/` holds the images extracted from the 2026-09-30 Word draft.

## Manuscript v7 (`manuscript_v7/`, 2026-10-10; updated 2026-10-13 for v7.2)

`fig2_framework.png` is the author's hand-drawn framework; `fig6_unit_maps.png` (copy of `abstract2027_v3/fig6_unit_maps.png`, Milton segments + Ian blocks vs FEMA) replaces `fig6_segment_maps.png` as Fig. 6.


These figures reuse the 2027 figure set one-to-one: `fig1, fig3–fig7` are copies of `abstract2027_v2/`.

## Manuscript v9 (`manuscript_v9/`, 2026-12-09)

Produced by `scripts/make_paper_figures_v9.py` after co-author review. `fig1_study_areas` adds north arrows, a wider overview, and landfall markers. `fig4_ian_replication` keeps one panel, because the former panel (b) repeated Table 4. The other manuscript figures are unchanged from `manuscript_v7/` and `manuscript_v8/`.

## 2027 figure set (`abstract2027/`, 2026-10-06)

Produced by `scripts/make_figures_abstract2027.py` (run from the repo root). These figures follow a stricter style than v6: all text is pure black, with no footnotes, sample-size labels, or colored text, and only three color roles: a warm ramp for damage severity, deep blue (#1f5f99) for our model, and neutral gray (#8f8f8f) for reference products (FEMA flood zones, heuristics). Each figure is drawn at its printed width (6.5 in), so font sizes (8–9 pt, Arial) are true on paper.

| File | Abstract figure | Source in the manuscript |
| --- | --- | --- |
| fig1_study_area | Fig. 1 Study area | Fig. 1 |
| fig2_framework | Fig. 2 Framework (redrawn; adds the AlphaEarth input and the training-only boundary) | Fig. 2 |
| fig3_importance | Fig. 3 Feature importance and damage types by viewpoint | Fig. 3 |
| fig4_segment_maps | Fig. 4 Street-segment risk maps | Fig. 4 |
| fig5_fema | Fig. 5 FEMA flood zones versus observed damage and rankings | Fig. 5 |
| fig6_generation | Fig. 6 Generation grid (panoramas cropped from `docx_media/image5.png`, relabeled) | Fig. 6 |
| fig7_crossevent | Fig. 7 Cross-event recovery | Fig. 9 |

Fig. 5 drops the "+ FEMA zone as feature" rows shown in the manuscript version; the model rows are labeled by their exact feature sets (Milton: AlphaEarth + hazard + context, ρ = 0.77; Ian: AlphaEarth + hazard, ρ = 0.83).

## Manuscript v6 figures (`v7/`, 2026-10-06)

Produced by `scripts/make_paper_figures_v7.py` (run from the repo root); the methodology figure comes from `scripts/make_method_figure.py`. Same style rules as `abstract2027/`. Figures 1, 3, 4 and 6 are identical to the abstract versions; the others are manuscript-specific.

| File | Manuscript figure |
| --- | --- |
| fig1_study_area | Fig. 1 Study area and Milton best track |
| fig2_method | Fig. 2 Methodological framework (new: inputs with feature dimensions, Stage A with segment-grouped validation feeding Stage B and Stage C, training-only supervision, external validation) |
| fig3_importance | Fig. 3 Permutation importance and damage types by viewpoint |
| fig4_segment_maps | Fig. 4 Street-segment maps |
| fig5_fema | Fig. 5 FEMA benchmark, all Ian zones with >= 20 samples and the "+ FEMA as feature" rows |
| fig6_generation | Fig. 6 Qualitative generation grid |
| fig7_error_ladder | Fig. 7 Generation error ladder |
| fig8_controllability | Fig. 8 Scenario controllability |
| fig9_crossevent | Fig. 9 Cross-event recovery; black marks show the share after reweighting |

