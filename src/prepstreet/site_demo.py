"""Static demo-site generator for the address-level assessment prototype.

Builds a fully self-contained ``index.html`` from LOCAL example imagery and
the committed AlphaEarth embeddings + JSON probe — no API keys, no network.
Each example card walks the full story: pre-event street view (model input)
-> predicted severity -> the generative model's imagined post-disaster scene
-> the observed post-event image as ground truth, plus a Cat-1 vs Cat-5
controllability strip where those renders exist locally.

Raw imagery never enters git: images are read from the local dataset root
and gitignored ``outputs/generation`` tree, then base64-embedded into the
generated page, which lives under gitignored ``outputs/``. Users who want
live address lookups wire their own keys as documented on the page
(``assess-address``).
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

SEVERITY_COLORS = {"mild": "#2f7d4f", "Moderate": "#d97e29", "Severe": "#c3372c"}
DEFAULT_GENERATED_DIR = "outputs/generation/ip2p_milton/generated_test"
DEFAULT_CONTROLLABILITY_DIR = "outputs/generation/controllability"


def locate_pair_dir(data_root: Path, sample_id: str) -> Path | None:
    for folder in sorted(data_root.glob("folder_*")):
        candidate = folder / sample_id
        if candidate.is_dir():
            return candidate
    return None


def image_data_uri(path: Path, max_width: int = 640) -> str:
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > max_width:
            height = round(image.height * max_width / image.width)
            image = image.resize((max_width, height))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def optional_png(directory: Path | None, sample_id: str) -> Path | None:
    if directory is None:
        return None
    candidate = directory / f"{sample_id}.png"
    return candidate if candidate.is_file() else None


def select_examples(
    frame: pd.DataFrame,
    probe: dict,
    data_root: Path,
    per_class: int,
    generated_dir: Path | None,
    controllability_dir: Path | None,
) -> list[dict]:
    """Per severity class, pick the highest-confidence correct predictions
    that have both local images; prefer samples with a generated render."""

    feature_cols = probe["feature_columns"]
    half = len(feature_cols) // 2
    cat1_dir = controllability_dir / "cat1" if controllability_dir else None
    cat5_dir = controllability_dir / "cat5" if controllability_dir else None

    examples: list[dict] = []
    for severity in SEVERITY_CLASSES:
        candidates = frame[frame["human_damage_perception"] == severity]
        scored = []
        for _, row in candidates.iterrows():
            values = [float(row[col]) for col in feature_cols]
            prediction = predict_severity(
                probe, {"point": values[:half], "neighborhood": values[half:]}
            )
            generated = optional_png(generated_dir, row["sample_id"])
            scored.append(
                (generated is not None, prediction["probabilities"][severity], row, prediction, generated)
            )
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        picked = 0
        for _, confidence, row, prediction, generated in scored:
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
                    "generated_image": generated,
                    "cat1_image": optional_png(cat1_dir, row["sample_id"]),
                    "cat5_image": optional_png(cat5_dir, row["sample_id"]),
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


def stage_figure(label: str, caption: str, image: Path, tone: str = "") -> str:
    return f"""
    <figure class="stage {tone}">
      <span class="stage-tag">{label}</span>
      <img src="{image_data_uri(image)}" alt="{html.escape(caption)}">
      <figcaption>{caption}</figcaption>
    </figure>"""


def example_card(example: dict, index: int) -> str:
    prediction = example["prediction"]
    severity = example["true_severity"]
    color = SEVERITY_COLORS[severity]
    stages = [
        stage_figure(
            "T&minus;1 · INPUT", "Pre-event street view (2023) — all the model sees", example["pre_image"]
        ),
        f"""
    <div class="stage pred-stage">
      <span class="stage-tag">FORECAST</span>
      <div class="pred-body">
        {probability_bars(prediction)}
        <p class="verdict">predicted <strong style="color:{color}">{html.escape(prediction['predicted_severity'])}</strong>
        · observed <strong style="color:{color}">{html.escape(severity)}</strong></p>
      </div>
    </div>""",
    ]
    if example["generated_image"] is not None:
        stages.append(
            stage_figure(
                "SYNTHESIS",
                "AI-imagined post-storm scene (InstructPix2Pix fine-tune; known bias toward milder rendering)",
                example["generated_image"],
                tone="synth",
            )
        )
    stages.append(
        stage_figure(
            "T+1 · OBSERVED", "Actual post-event street view (2024) — ground truth", example["post_image"]
        )
    )

    controllability = ""
    if example["cat1_image"] is not None and example["cat5_image"] is not None:
        controllability = f"""
  <div class="dial">
    <span class="stage-tag">SCENARIO DIAL — same street, different storm</span>
    <div class="dial-pair">
      <figure><img src="{image_data_uri(example['cat1_image'])}" alt="Category 1 render">
        <figcaption>Rendered under a Category&nbsp;1 prompt</figcaption></figure>
      <figure><img src="{image_data_uri(example['cat5_image'])}" alt="Category 5 render">
        <figcaption>Rendered under a Category&nbsp;5 prompt</figcaption></figure>
    </div>
  </div>"""

    n_stages = len(stages)
    return f"""
<article class="card">
  <header class="card-head">
    <span class="badge" style="background:{color}">{html.escape(severity)}</span>
    <h3>Case {index:02d}</h3>
    <span class="coords">{example['lat']:.5f}, {example['lon']:.5f} · Horseshoe Beach FL</span>
  </header>
  <div class="stages cols-{n_stages}">
    {''.join(stages)}
  </div>
  {controllability}
</article>"""


PAGE_STYLE = """
:root {
  --bg: #e9ecea; --card: #ffffff; --ink: #17232b; --muted: #5b6a70;
  --navy: #0e2a43; --navy-ink: #e8eff6; --hazard: #d97e29;
  --track: #e3e7e4; --line: #d5dbd7; --shadow: rgba(14,42,67,.14);
  --synth: #f4ecff; --synth-edge: #7a4fc0; --code-bg: #e3e7e4;
  --pre-bg: #0e2a43; --pre-ink: #dce8f3;
}
@media (prefers-color-scheme: dark) { :root {
  --bg: #12161a; --card: #1c2229; --ink: #e4e8e6; --muted: #96a4a9;
  --navy: #0a1d2f; --navy-ink: #d5e3ef; --hazard: #e08f42;
  --track: #2c343b; --line: #2c343b; --shadow: rgba(0,0,0,.5);
  --synth: #251b36; --synth-edge: #9a74dd; --code-bg: #2c343b;
  --pre-bg: #0a1d2f; --pre-ink: #c6d6e4;
} }
:root[data-theme="dark"] {
  --bg: #12161a; --card: #1c2229; --ink: #e4e8e6; --muted: #96a4a9;
  --navy: #0a1d2f; --navy-ink: #d5e3ef; --hazard: #e08f42;
  --track: #2c343b; --line: #2c343b; --shadow: rgba(0,0,0,.5);
  --synth: #251b36; --synth-edge: #9a74dd; --code-bg: #2c343b;
  --pre-bg: #0a1d2f; --pre-ink: #c6d6e4;
}
:root[data-theme="light"] {
  --bg: #e9ecea; --card: #ffffff; --ink: #17232b; --muted: #5b6a70;
  --navy: #0e2a43; --navy-ink: #e8eff6; --hazard: #d97e29;
  --track: #e3e7e4; --line: #d5dbd7; --shadow: rgba(14,42,67,.14);
  --synth: #f4ecff; --synth-edge: #7a4fc0; --code-bg: #e3e7e4;
  --pre-bg: #0e2a43; --pre-ink: #dce8f3;
}
* { box-sizing: border-box; }
body { font-family: system-ui, "Segoe UI", sans-serif; margin: 0;
       background: var(--bg); color: var(--ink); }
.mono, .stage-tag, .badge, .coords, .meta, .bar-label, .bar-value, .eyebrow {
  font-family: ui-monospace, Consolas, "Cascadia Mono", monospace; }
header.hero { background: var(--navy); color: var(--navy-ink); padding: 44px 28px 36px;
  border-bottom: 4px solid var(--hazard); }
.hero-inner { max-width: 1240px; margin: 0 auto; }
.eyebrow { text-transform: uppercase; letter-spacing: .18em; font-size: .76rem;
  color: var(--hazard); margin: 0 0 14px; }
header.hero h1 { font-family: Georgia, "Times New Roman", serif; font-weight: 600;
  font-size: clamp(1.7rem, 3.4vw, 2.6rem); line-height: 1.15; margin: 0 0 14px;
  max-width: 30ch; text-wrap: balance; }
header.hero p.lede { margin: 0 0 22px; max-width: 66ch; font-size: 1.02rem;
  line-height: 1.55; opacity: .92; }
.meta { display: flex; flex-wrap: wrap; gap: 10px 26px; font-size: .78rem;
  text-transform: uppercase; letter-spacing: .07em; opacity: .85; }
.meta b { color: var(--hazard); font-weight: 600; }
main { max-width: 1240px; margin: 0 auto; padding: 26px 28px 48px; }
.note { border: 1px solid var(--line); border-left: 4px solid var(--hazard);
  background: var(--card); padding: 13px 18px; border-radius: 6px;
  font-size: .93rem; line-height: 1.5; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 20px 24px 22px; margin: 26px 0; box-shadow: 0 2px 10px var(--shadow); }
.card-head { display: flex; align-items: baseline; gap: 14px; margin-bottom: 16px; }
.card-head h3 { font-family: Georgia, serif; font-weight: 600; margin: 0; font-size: 1.25rem; }
.badge { color: #fff; font-size: .72rem; text-transform: uppercase; letter-spacing: .1em;
  padding: 3px 10px; border-radius: 3px; }
.coords { font-size: .76rem; color: var(--muted); }
.stages { display: grid; gap: 16px; }
.stages.cols-3 { grid-template-columns: 1.1fr 0.9fr 1.1fr; }
.stages.cols-4 { grid-template-columns: 1fr 0.82fr 1fr 1fr; }
.stage { margin: 0; position: relative; display: flex; flex-direction: column; gap: 8px; }
.stage img { width: 100%; border-radius: 6px; border: 1px solid var(--line); }
.stage.synth img { border: 2px solid var(--synth-edge); }
.stage-tag { display: inline-block; align-self: flex-start; font-size: .68rem;
  text-transform: uppercase; letter-spacing: .12em; color: var(--muted);
  border: 1px solid var(--line); border-radius: 3px; padding: 2px 8px; }
.stage.synth .stage-tag { color: var(--synth-edge); border-color: var(--synth-edge);
  background: var(--synth); }
.stage figcaption { font-size: .8rem; color: var(--muted); line-height: 1.45; }
.pred-stage .pred-body { border: 1px dashed var(--line); border-radius: 6px;
  padding: 12px 14px; flex: 1; display: flex; flex-direction: column; justify-content: center; }
.bar-row { display: grid; grid-template-columns: 74px 1fr 52px; gap: 8px;
  align-items: center; margin: 6px 0; }
.bar-track { background: var(--track); border-radius: 3px; height: 14px; }
.bar-fill { height: 100%; border-radius: 3px; }
.bar-label { font-size: .78rem; }
.bar-value { font-size: .78rem; text-align: right; font-variant-numeric: tabular-nums; }
.verdict { margin: 12px 0 0; font-size: .88rem; color: var(--muted); }
.dial { margin-top: 18px; border-top: 1px solid var(--line); padding-top: 14px; }
.dial-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 10px; }
.dial-pair figure { margin: 0; }
.dial-pair img { width: 100%; border-radius: 6px; border: 1px solid var(--line); }
.dial-pair figcaption { font-size: .8rem; color: var(--muted); margin-top: 6px; }
h2 { font-family: Georgia, serif; font-weight: 600; margin: 34px 0 6px; }
code { background: var(--code-bg); padding: 1px 5px; border-radius: 4px; font-size: .88em; }
pre { background: var(--pre-bg); color: var(--pre-ink); padding: 14px 16px;
  border-radius: 8px; overflow-x: auto; font-size: .88rem; }
ol { line-height: 1.55; }
.attribution { font-size: .78rem; color: var(--muted); margin-top: 30px;
  border-top: 1px solid var(--line); padding-top: 14px; }
.attribution a { color: var(--muted); }
@media (max-width: 980px) { .stages.cols-3, .stages.cols-4, .dial-pair {
  grid-template-columns: 1fr; } }
"""


def render_page(examples: list[dict], probe: dict) -> str:
    cards = "\n".join(example_card(example, i + 1) for i, example in enumerate(examples))
    generated = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_synth = sum(1 for example in examples if example["generated_image"] is not None)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PrepStreet — seeing the storm before it lands</title>
<style>{PAGE_STYLE}</style></head>
<body>
<header class="hero"><div class="hero-inner">
  <p class="eyebrow">PrepStreet · research prototype · offline demo</p>
  <h1>Seeing the storm before it lands</h1>
  <p class="lede">Every card below starts from a single pre-event street view and
  its overhead satellite embedding — nothing the storm hasn't happened to yet.
  From that alone, PrepStreet forecasts how badly the street will be hit,
  imagines what it will look like afterward, and is then judged against the
  real post-storm photograph of the same spot.</p>
  <div class="meta">
    <span>EVENT <b>Hurricane Milton · Oct 2024</b></span>
    <span>SITE <b>Horseshoe Beach FL</b></span>
    <span>MODEL <b>{html.escape(probe['feature_set'])} · n={probe['n_train']}</b></span>
    <span>CV PERFORMANCE <b>macro-F1 0.5972</b></span>
    <span>BUILT <b>{generated}</b></span>
  </div>
</div></header>
<main>
  <p class="note"><strong>Fully offline.</strong> All imagery is local
  (bi-temporal Horseshoe Beach street views and locally rendered generations);
  all predictions come from committed embeddings and a committed linear classifier (JSON).
  No API was called to build this page. {n_synth} of {len(examples)} cases
  include the generative model's imagined scene.</p>
  {cards}
  <h2>Run it on your own address</h2>
  <div class="card">
    <p>The live pipeline geocodes any US address and extracts its AlphaEarth
    embedding on the fly. Bring your own credentials — this demo ships none:</p>
    <pre>
# one-time: authenticate Google Earth Engine
earthengine authenticate

# optional: Street View panorama in the report
$env:GOOGLE_MAPS_API_KEY = "&lt;your key&gt;"

prepstreet assess-address --address "150 Main St, Horseshoe Beach, FL 32648"</pre>
    <p>Roadmap — live NHC storm conditioning, street-view deep features,
    generation on fetched imagery: <code>docs/site_assessment_design.md</code>.</p>
  </div>
  <h2>Caveats</h2>
  <div class="card"><ol>
      <li>The classifier is trained on a single event and town (Hurricane Milton 2024,
          Horseshoe Beach FL). The protocol externally validates on Hurricane Ian
          (87.5% oracle recovery), but out-of-town predictions are an indicative
          vulnerability prior, not calibrated absolute risk.</li>
      <li>No storm conditioning yet: outputs mean "relative severity if a
          Milton-like storm struck this site". The Cat-1/Cat-5 dial is a
          generative prompt study, not a validated hazard model.</li>
      <li>The generative model scores best on perceptual similarity (LPIPS/SSIM)
          but systematically under-renders severity (Moderate/Severe scenes often
          drawn mild) — read the imagined scenes as a lower bound.</li>
      <li>Reference performance on the training event is grouped-CV macro-F1 0.5972;
          wildfire transfer is substantially weaker (Eaton: 70% recovery).</li>
  </ol></div>
  <p class="attribution">Street-level imagery &copy; Mapillary contributors,
  <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>
  (downscaled excerpts shown for research demonstration). Generated scenes are
  model outputs, not photographs. Paper:
  <a href="https://arxiv.org/abs/2612.00626">arXiv:2612.00626</a>. Code:
  <a href="https://github.com/rayford295/PrepStreet">github.com/rayford295/PrepStreet</a>.</p>
</main>
</body></html>"""


def build_site_demo(
    data_root: str | Path,
    out_dir: str | Path = "outputs/site_demo",
    embeddings_csv: str | Path = "data/reference/spatial_context/sample_alphaearth_embeddings.csv",
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    probe_json: str | Path = DEFAULT_PROBE_PATH,
    per_class: int = 2,
    generated_dir: str | Path | None = DEFAULT_GENERATED_DIR,
    controllability_dir: str | Path | None = DEFAULT_CONTROLLABILITY_DIR,
) -> dict:
    probe = json.loads(Path(probe_json).read_text(encoding="utf-8"))
    embeddings = pd.read_csv(embeddings_csv)
    locations = read_locations(locations_csv)
    frame = embeddings.merge(
        locations[["sample_id", "human_damage_perception", "lon", "lat"]],
        on="sample_id",
        how="inner",
    ).dropna(subset=probe["feature_columns"])

    generated_path = Path(generated_dir) if generated_dir else None
    if generated_path is not None and not generated_path.is_dir():
        generated_path = None
    controllability_path = Path(controllability_dir) if controllability_dir else None
    if controllability_path is not None and not controllability_path.is_dir():
        controllability_path = None

    examples = select_examples(
        frame, probe, Path(data_root), per_class, generated_path, controllability_path
    )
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
        "n_with_generation": sum(1 for e in examples if e["generated_image"] is not None),
        "classes": sorted({example["true_severity"] for example in examples}),
    }
