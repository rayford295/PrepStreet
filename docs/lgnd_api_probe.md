# LGND API probe (2026-07-11)

Live probe of the LGND embeddings API (`embeddings.api.lgnd.ai`) with a real
tenant key, assessing fit for PrepStreet and the wider disaster research
line. Key is stored locally outside the repository; never commit it.

## Available collections (this tenant)

| Collection | Model | Chip | Dates | Coverage |
| --- | --- | --- | --- | --- |
| CONUS AEF 2022 | **aef (AlphaEarth Foundations)**, mean reduction | 320 m | 2022 | Continental US (includes Horseshoe Beach) |
| California NAIP 2020-2022 | clay-v1.5 | 320 m | 2020-2022 | California only |
| France Sentinel2 2024-2025 | clay-v1.5 | 2,560 m | 2024-2025 | France only |

No China coverage: the current tenant cannot serve Typhoon-Bavi work.

## Verified facts

- `search-by-location` at Horseshoe Beach (29.4440, -83.2827) resolves to an
  exact AEF chip (score 1.0). **`filter-by-geometry` returns 69 chips over
  the ~2.5 x 2.2 km study-area bbox** - real within-community spatial
  variation at 320 m granularity.
- Search responses return chip ids/geometry/scores but **no raw embedding
  vectors**. Bulk vectors require the `exports` flow into a provisioned S3
  bucket (`lgnd-api-cust-exports-*`, us-east-2) with an AWS principal grant.
- `search-by-vector` accepts **64-dimensional integer vectors** for the AEF
  collection (same dimensionality family as GEE AlphaEarth, quantized).
- Full endpoint surface (OpenAPI): location/text/vector/chip search,
  `filter-by-geometry`, `classify` (few-shot over chips),
  `search-changes-by-chip-pairs` / `-by-text` and
  `change-description-by-chip-pairs` (change detection), exports, thumbnails.
- AEF 2022 is fully pre-Milton: no leakage concern for PrepStreet use.

## Verdicts

1. **PrepStreet per-point features: keep the GEE AlphaEarth plan**
   (`docs/alphaearth_integration.md`). GEE gives per-10 m-pixel year-2023
   vectors; LGND's 320 m mean chips are coarser and vectors are not directly
   readable through the API.
2. **PrepStreet neighborhood context / retrieval: viable via LGND** if the
   S3 export is set up once - 69 chips of AEF-2022 context, API-key auth
   only, no GEE. Also a candidate third witness (`aef_2022_chip`) for the
   feature-family comparison.
3. **Change-detection endpoints are the standout capability** for future
   post-event work (chip-pair change search/description), but they need
   pre/post collections; the tenant currently has 2022 only and appears
   read-mode (`mode: "r"`), so creating post-event collections needs a plan
   upgrade or LGND support.
4. **DisasterPilot: not usable today** (no China coverage), revisit if
   custom-collection creation becomes available.

## Reproduce

```bash
source ../.lgnd.env   # LGND_API_KEY / LGND_TENANT, kept outside the repo
curl -sS "https://embeddings.api.lgnd.ai/v1/tenants/$LGND_TENANT/collections" \
  -H "Authorization: Bearer $LGND_API_KEY"
```
