# Experiments v2: Grouped Spatial CV, Deep Embeddings, and Semantic Multi-Labels

Run date: 2026-07-04. Local run directory: `outputs/experiments/v2_full` (outputs are
gitignored; this document records the committed summary).

## Protocol Changes vs. Initial Baselines

1. **Data-boundary fix.** All `best_track_eval_only_*` columns are now excluded from
   model inputs (`EXCLUDED_FEATURE_PREFIXES` in `experiments.py`). The initial
   baseline run had let three retrospective best-track columns into the hazard
   feature set; hazard results below are the corrected, forecast-time-only numbers.
2. **Grouped spatial cross-validation.** Single train/val/test splits are replaced by
   5-fold GroupKFold over `spatial_group_id` (street-segment groups). Metrics are
   reported as mean±std over folds plus pooled out-of-fold (OOF) scores, which
   removes the val/test distribution-shift instability observed in the initial run.
3. **Deep image features.** Frozen DINOv2 ViT-B/14 embeddings (CLS + patch-mean,
   1536-d) extracted at 224x448 for all 2,556 pre- and post-disaster panoramas.

## Severity Classification (5-fold grouped CV, canonical `human_damage_perception`)

| Feature set | Best model | macro-F1 (mean±std) | Balanced acc | OOF per-class F1 (mild/Mod/Sev) |
| --- | --- | --- | --- | --- |
| hazard_clean (forecast-time only) | RF | 0.3053±0.0522 | 0.3254 | 0.27 / 0.39 / 0.27 |
| image_handcrafted | RF | 0.5020±0.0899 | 0.5035 | 0.49 / 0.61 / 0.48 |
| retrieval baseline (3-NN, deep pre-embeddings) | - | 0.5626 (OOF) | 0.5516 | 0.53 / 0.62 / 0.54 |
| image_deep_pre (DINOv2) | RF | 0.5635±0.1207 | 0.5544 | 0.54 / 0.68 / 0.56 |
| image_deep_env | RF | 0.5682±0.1159 | 0.5591 | 0.54 / 0.68 / 0.57 |
| **image_deep_env_hazard** | RF | **0.5694±0.1098** | 0.5600 | 0.54 / 0.68 / 0.57 |
| oracle_post_image_deep (upper bound) | RF | 0.6457±0.0949 | 0.6343 | 0.48 / 0.74 / 0.79 |

Key findings:

- **Pre-disaster information recovers ~88% of the post-disaster oracle's macro-F1**
  (0.569 vs 0.646). This is the central quantitative evidence that ground-level
  damage severity is substantially anticipatable before impact.
- **Hazard-only collapses to near-chance (0.31) once retrospective columns are
  removed**, confirming that single-event forecast products act as a global storm
  condition, not a within-community discriminator. The earlier 0.43-0.47 hazard
  numbers were inflated by the best-track leak.
- Deep embeddings beat handcrafted image statistics by ~6 macro-F1 points; adding
  environmental/NSI features on top of deep image features gives a small further gain.
- The 3-NN retrieval baseline (0.563) nearly matches the best trained classifier -
  an important reference bar for the generative track.

## Damage Semantic Multi-Label (human-text reference, grouped CV, logistic probe)

| Category | Prevalence | OOF AUC | OOF AP | Verdict |
| --- | ---: | ---: | ---: | --- |
| fallen_trees | 0.19 | 0.604 | 0.269 | Most predictable |
| structural_damage | 0.38 | 0.556 | 0.449 | Weakly predictable |
| debris | 0.81 | 0.541 | 0.821 | Weak (high base rate) |
| power_infrastructure | 0.45 | 0.507 | 0.458 | Not predictable |
| flooding | 0.01 | 0.484 | 0.012 | Too rare to evaluate |
| road_blockage | 0.004 | 0.539 | 0.005 | Too rare to evaluate |
| accessibility_disruption | 0.001 | - | - | Too rare to evaluate |

This directly instantiates the proposal's expected capability boundary: vegetation
damage is the most anticipatable category, while flooding and access disruption
cannot be evaluated from this event's human descriptions alone.

**Labeling note.** LLM-generated descriptions mention damage vocabulary in >99% of
samples regardless of severity (they were prompted to describe damage), so keyword
weak-labeling saturates on LLM text. Human-written descriptions are the only
discriminative reference; `data/reference/semantic_labels/verification_sample.csv`
is the stratified subset queued for manual audit before paper-grade evaluation.

## Retrieval Baseline Detail

3-NN over frozen DINOv2 pre-disaster embeddings, grouped CV: severity macro-F1
0.5626, balanced accuracy 0.5516; semantic score MAE - trees 10.3, trash 10.8,
building 18.2, water 12.6. The retrieved neighbor's post-disaster image also serves
as a no-learning generation baseline in the generative evaluation harness.

## In Progress (auto-run continues)

- Semantic score regression with deep features, feature-family permutation
  importance, and street-segment decision utility (same v2 run).
- Leak-fixed rerun of the v1 split-protocol baselines for the docs record.
- InstructPix2Pix generation model fine-tuning on the 1,789 train-split pairs
  (12k steps, 512x256), followed by test-split scenario generation and evaluation
  against copy-pre and retrieval-post baselines (SSIM, LPIPS, severity/semantic
  consistency probes).

## Reproduction

```powershell
prepstreet build-semantic-labels
prepstreet run-experiments-v2 --data-root "<Bi-temporal_hurricane>"
prepstreet run-retrieval-baseline
prepstreet train-generation --data-root "<Bi-temporal_hurricane>"
prepstreet generate-scenarios --data-root "<...>" --unet-dir outputs/generation/ip2p_milton/unet_final
prepstreet evaluate-generation --data-root "<...>" --generated-dir outputs/generation/ip2p_milton/generated_test
```
