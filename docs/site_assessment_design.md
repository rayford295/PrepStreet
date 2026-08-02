# Site Assessment Product: Design and Roadmap

Goal: **input a street address, output a pre-event damage assessment** —
predicted severity, contextual evidence, and eventually a generated
post-disaster image of that exact street. This document records the
feasibility verdict, the phased plan, and the honest limits.

## Feasibility verdict

Implementable as a research prototype today, because the paper's own
findings line up with deployability:

1. **AlphaEarth is the strongest single pre-event input** (Table 1:
   0.5972, smallest fold variance) and is extractable for *any* coordinate
   from Google Earth Engine — no street-view coverage required. This makes
   an address-level minimum viable pipeline possible without imagery.
2. **hazard_alphaearth is the best pre-event stack at multi-community
   scale** (Ian: 0.5840) — live NHC forecast conditioning is the natural
   phase-1 upgrade and is already supported by `nhc.py` downloaders.
3. The generation model (fine-tuned InstructPix2Pix) already produces the
   perceptually closest post-disaster scenes on held-out Milton streets.

What it is **not**: a calibrated absolute-risk product. The probe is
trained on one event/town; cross-event evidence validates the *protocol*
(Ian 87.5% recovery), not a universal model. Every output must carry the
caveats block.

## Phase 0 — shipped (this commit)

```text
address ──geocode──> lon/lat ──Earth Engine──> AlphaEarth 2023 (64 pt + 64 nbhd)
                                    │
                     JSON logistic probe (alphaearth_overhead, Milton-trained)
                                    │
                    severity prior + USGS elevation + optional Street View pano
                                    │
                        assessment.json + report.md (with caveats)
```

- Module: `src/prepstreet/site_assessment.py`
- CLI: `prepstreet train-site-probe`, `prepstreet assess-address --address "..."`
- Model artifact: `data/reference/site_model/site_probe_alphaearth.json`
  (plain-JSON scaler + coefficients: reviewable, committable, no pickle).
- Geocoding: US Census (free, no key) with Nominatim fallback.
- Street View: metadata + pano saved when `GOOGLE_MAPS_API_KEY` is set;
  pipeline degrades gracefully without it.
- Verified end-to-end 2026-08-02: Horseshoe Beach (in-distribution) and
  Fort Myers Beach (out-of-town) both produce reports.

## Phase 1 — storm conditioning and richer context

- **Live hazard features**: `prepstreet nhc-prepare --storm-id <active>`
  already fetches forecast track/cone/radii/WSP; generalize
  `hazard_features.py` from dataset locations to a single point, then train
  and serve the `hazard_alphaearth` probe (Ian-validated best stack).
  Output becomes "under advisory N of storm X" instead of "Milton-like".
- **Context enrichment**: NSI nearest-structure attributes, NLCD, Census
  tract profile at the point (all builders exist; need point-wise variants).
- **Street-view deep features**: DINOv2 embedding of the fetched pano,
  feeding the full pre-event stack where coverage exists.
- **Semantic damage priors**: per-category probes (fallen trees most
  anticipatable — AUC 0.604) for a "what kind of damage" section.

## Phase 2 — generated post-disaster image

- Run the fine-tuned InstructPix2Pix checkpoint (local, `outputs/`) on the
  fetched street-view image; report alongside the severity prior.
- Known issues to surface in the UI: domain shift (Google pano vs training
  panoramas), severity regression toward mild (ResNet probe: 139/207
  Moderate rendered as mild), constant-prompt conditioning until phase 1
  hazard features are wired into the generator.

## Phase 3 — web demo

- **Offline demo site — shipped.** `prepstreet build-site-demo` generates a
  self-contained `outputs/site_demo/index.html` from LOCAL example imagery
  and the committed embeddings + probe: per severity class, the two
  highest-confidence correct predictions, each card showing pre-event image
  -> probability bars -> observed post-event ground truth, plus a
  bring-your-own-APIs section and the caveats block. No network, no keys;
  raw imagery stays out of git (the page lives under gitignored `outputs/`).
- Reuse model: the demo is the shareable showcase; anyone wanting live
  address lookups wires their own credentials (`earthengine authenticate`,
  `GOOGLE_MAPS_API_KEY`) and uses `assess-address` — the demo page
  documents exactly this.
- Later interactive version: thin service wrapping `assess_address()`
  (FastAPI backend + single-page frontend, or Gradio); async job per
  address since EE + geocode take seconds. Server holds the EE
  service-account credential and Maps key; clients never see keys. Cache
  embeddings by rounded coordinate.
- **Imagery licensing**: Google Street View tiles may be *displayed* via
  the official API but Google ToS restricts storing/deriving from them —
  for model-input imagery prefer Mapillary (CC-BY-SA) and use Google only
  for display, or obtain appropriate licensing before public deployment.
- Rate limits and cost: Street View Static ~$7/1k requests; EE free tier
  is fine for demo volume.

## Honest limits (must survive into any UI)

1. Single-event training distribution; out-of-town predictions are an
   indicative vulnerability prior, not calibrated risk.
2. Reference skill is grouped-CV macro-F1 0.5972 *on the training event*;
   expect lower elsewhere. Wildfire transfer is much weaker (Eaton 70%).
3. No cross-intensity capability until multi-event training exists: the
   system ranks within-community vulnerability conditional on a storm, it
   does not compare Cat-2 vs Cat-4 outcomes.
