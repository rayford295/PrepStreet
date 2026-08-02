"""Static demo-site generator for the address-level assessment prototype.

Builds a fully self-contained ``index.html`` from LOCAL example imagery and
the committed AlphaEarth embeddings + JSON probe — no API keys, no network.
Each example card shows the pre-event street view, the probe's severity
probabilities, and the observed post-event image as ground truth.

Raw imagery never enters git: images are read from the local dataset root
and base64-embedded into the generated page, which lives under the
gitignored ``outputs/`` tree. Users who want live address lookups wire
their own keys as documented on the page (``assess-address``).
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import io
import json
from pathlib import Path

import pandas as pd

from .context import read_locations
from .inventory import find_year_image
from .site_assessment import DEFAULT_PROBE_PATH, SEVERITY_CLASSES, predict_severity

SEVERITY_COLORS = {"mild": "#2e7d32", "Moderate": "#ef6c00", "Severe": "#c62828"}


def locate_pair_dir(data_root: Path, sample_id: str) -> Path | None:
    for folder in sorted(data_root.glob("folder_*")):
        candidate = folder / sample_id
        if candidate.is_dir():
            return candidate
    return None


def image_data_uri(path: Path, max_width: int = 560) -> str:
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > max_width:
            height = round(image.height * max_width / image.width)
            image = image.resize((max_width, height))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def select_examples(
    frame: pd.DataFrame, probe: dict, data_root: Path, per_class: int
) -> list[dict]:
    """Per severity class, pick the highest-confidence correct predictions
    that have both local images available."""

    feature_cols = probe["feature_columns"]
    half = len(feature_cols) // 2
    examples: list[dict] = []
    for severity in SEVERITY_CLASSES:
        candidates = frame[frame["human_damage_perception"] == severity]
        scored = []
        for _, row in candidates.iterrows():
            values = [float(row[col]) for col in feature_cols]
            prediction = predict_severity(
                probe, {"point": values[:half], "neighborhood": values[half:]}
            )
            scored.append((prediction["probabilities"][severity], row, prediction))
        scored.sort(key=lambda item: item[0], reverse=True)
        picked = 0
        for confidence, row, prediction in scored:
            if picked >= per_class:
                break
            if prediction["predicted_severity"] != severity:
                continue
            pair_dir = locate_pair_dir(data_root, row["sample_id"])
            if pair_dir is None:
                continue
            pre_image = find_year_image(pair_dir, 2023)
            post_image = find_year_image(pair_dir, 2024)
            if pre_image is None or post_image is None:
                continue
            examples.append(
                {
                    "sample_id": row["sample_id"],
                    "true_severity": severity,
                    "lon": float(row["lon"]),
                    "lat": float(row["lat"]),
                    "prediction": prediction,
                    "pre_image": pre_image,
                    "post_image": post_image,
                }
            )
            picked += 1
    return examples


def probability_bars(prediction: dict) -> str:
    rows = []
    for severity in SEVERITY_CLASSES:
        probability = prediction["probabilities"].get(severity, 0.0)
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{severity}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{probability * 100:.1f}%;'
            f'background:{SEVERITY_COLORS[severity]}"></div></div>'
            f'<span class="bar-value">{probability:.1%}</span></div>'
        )
    return "\n".join(rows)


def example_card(example: dict, index: int) -> str:
    prediction = example["prediction"]
    verdict = prediction["predicted_severity"]
    color = SEVERITY_COLORS[example["true_severity"]]
    return f"""
<div class="card">
  <h3>Example {index}: <span style="color:{color}">{html.escape(example['true_severity'])}</span>
      <small>({example['lat']:.5f}, {example['lon']:.5f})</small></h3>
  <div class="pair">
    <figure>
      <img src="{image_data_uri(example['pre_image'])}" alt="pre-event street view">
      <figcaption>Pre-event street view (2023) — model input context</figcaption>
    </figure>
    <div class="pred">
      <h4>Predicted severity (AlphaEarth-only probe)</h4>
      {probability_bars(prediction)}
      <p class="verdict">Predicted: <strong>{html.escape(verdict)}</strong> ·
         Observed: <strong>{html.escape(example['true_severity'])}</strong></p>
    </div>
    <figure>
      <img src="{image_data_uri(example['post_image'])}" alt="post-event street view">
      <figcaption>Observed post-event street view (2024) — ground truth</figcaption>
    </figure>
  </div>
</div>"""


PAGE_STYLE = """
body { font-family: system-ui, sans-serif; margin: 0; background: #f5f5f2; color: #1d1d1f; }
header { background: #16324f; color: #fff; padding: 32px 24px; }
header h1 { margin: 0 0 8px; } header p { margin: 4px 0; max-width: 62rem; }
main { max-width: 1180px; margin: 0 auto; padding: 24px; }
.card { background: #fff; border-radius: 10px; padding: 18px 22px; margin: 22px 0;
        box-shadow: 0 1px 4px rgba(0,0,0,.12); }
.pair { display: grid; grid-template-columns: 1fr 0.9fr 1fr; gap: 18px; align-items: start; }
figure { margin: 0; } figure img { width: 100%; border-radius: 6px; }
figcaption { font-size: .82rem; color: #555; margin-top: 6px; }
.bar-row { display: grid; grid-template-columns: 82px 1fr 56px; gap: 8px;
           align-items: center; margin: 7px 0; }
.bar-track { background: #eceae5; border-radius: 4px; height: 16px; }
.bar-fill { height: 100%; border-radius: 4px; }
.bar-label { font-size: .88rem; } .bar-value { font-size: .88rem; text-align: right; }
.verdict { margin-top: 12px; font-size: .95rem; }
.note { background: #fff8e6; border-left: 4px solid #ef6c00; padding: 12px 16px;
        border-radius: 6px; font-size: .92rem; }
code { background: #eceae5; padding: 1px 5px; border-radius: 4px; font-size: .88em; }
pre { background: #16324f; color: #e8eef5; padding: 14px; border-radius: 8px; overflow-x: auto; }
@media (max-width: 900px) { .pair { grid-template-columns: 1fr; } }
"""


def render_page(examples: list[dict], probe: dict) -> str:
    cards = "\n".join(example_card(example, i + 1) for i, example in enumerate(examples))
    generated = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PrepStreet — pre-event damage assessment demo</title>
<style>{PAGE_STYLE}</style></head>
<body>
<header>
  <h1>PrepStreet: anticipating street-level hurricane damage before landfall</h1>
  <p>Input a location — get a pre-event damage-severity prior, before the storm hits.
     Pipeline: coordinate → AlphaEarth satellite embedding (10&nbsp;m, pre-event year)
     → severity probe trained on Hurricane Milton bi-temporal street views.</p>
  <p><small>Research prototype · probe: {html.escape(probe['feature_set'])}
     ({html.escape(probe['model'])}, n={probe['n_train']},
     grouped-CV reference macro-F1 {html.escape(str(probe['reference_grouped_cv_macro_f1']))})
     · generated {generated}</small></p>
</header>
<main>
  <p class="note"><strong>Offline demo.</strong> All examples below use local
  Horseshoe Beach imagery and pre-computed embeddings — no API calls were made to
  build this page. Predictions use only pre-event information; the post-event
  image is shown solely as observed ground truth.</p>
  {cards}
  <div class="card">
    <h3>Run it on your own address (bring your own APIs)</h3>
    <p>The live pipeline geocodes any US address and extracts the AlphaEarth
    embedding on the fly. It needs credentials that this demo intentionally
    does not include:</p>
    <pre>
# one-time: authenticate Google Earth Engine
earthengine authenticate

# optional: Street View panorama in the report
$env:GOOGLE_MAPS_API_KEY = "&lt;your key&gt;"

prepstreet assess-address --address "150 Main St, Horseshoe Beach, FL 32648"</pre>
    <p>See <code>docs/site_assessment_design.md</code> for the roadmap
    (live NHC storm conditioning, street-view deep features, generated
    post-disaster imagery).</p>
  </div>
  <div class="card">
    <h3>Caveats</h3>
    <ol>
      <li>The probe is trained on a single event and town (Hurricane Milton 2024,
          Horseshoe Beach FL). The protocol externally validates on Hurricane Ian
          (87.5% oracle recovery), but out-of-town predictions are an indicative
          vulnerability prior, not calibrated absolute risk.</li>
      <li>No storm conditioning yet: outputs mean "relative severity if a
          Milton-like storm struck this site".</li>
      <li>Reference skill on the training event is grouped-CV macro-F1 0.5972;
          wildfire transfer is substantially weaker (Eaton: 70% recovery).</li>
    </ol>
  </div>
</main>
</body></html>"""


def build_site_demo(
    data_root: str | Path,
    out_dir: str | Path = "outputs/site_demo",
    embeddings_csv: str | Path = "data/reference/spatial_context/sample_alphaearth_embeddings.csv",
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    probe_json: str | Path = DEFAULT_PROBE_PATH,
    per_class: int = 2,
) -> dict:
    probe = json.loads(Path(probe_json).read_text(encoding="utf-8"))
    embeddings = pd.read_csv(embeddings_csv)
    locations = read_locations(locations_csv)
    frame = embeddings.merge(
        locations[["sample_id", "human_damage_perception", "lon", "lat"]],
        on="sample_id",
        how="inner",
    ).dropna(subset=probe["feature_columns"])

    examples = select_examples(frame, probe, Path(data_root), per_class)
    if not examples:
        raise ValueError(
            f"No demo examples found: check --data-root {data_root} contains "
            "folder_*/ sample directories with 2023/2024 PNG pairs."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    index_path = out_path / "index.html"
    index_path.write_text(render_page(examples, probe), encoding="utf-8")
    return {
        "index_html": index_path.as_posix(),
        "n_examples": len(examples),
        "classes": sorted({example["true_severity"] for example in examples}),
    }
