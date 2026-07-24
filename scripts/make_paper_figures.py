"""Render the seven manuscript figures from committed data and local run outputs.

Palette: validated reference instance from the dataviz method (categorical slot
order, blue sequential ramp, ordinal floor at step 250 on light surfaces).
Severity is ordinal -> one-hue blue ramp (steps 250/450/650), never three hues.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path("disaster-dataset-Yifan-all/Bi-temporal_hurricane")

# ---- palette (validated reference instance) ----
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
SURFACE = "#ffffff"
SEV_ORDER = ["mild", "Moderate", "Severe"]
SEV_COLOR = {"mild": "#86b6ef", "Moderate": "#2a78d6", "Severe": "#104281"}  # blue 250/450/650
BLUE_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # 100->700
AQUA_SEQ = ["#d7f2e7", "#a8e2cb", "#6cc9a4", "#1baf7a", "#128a5f", "#0c5e42"]
LADDER = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal blue 250/400/550/700
LADDER5 = ["#86b6ef", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal blue, five rungs
CMAP_BLUE = LinearSegmentedColormap.from_list("seq_blue", BLUE_SEQ)
CMAP_AQUA = LinearSegmentedColormap.from_list("seq_aqua", AQUA_SEQ)

plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "font.size": 8.5,
        "text.color": INK,
        "axes.edgecolor": BASE,
        "axes.labelcolor": INK2,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "svg.fonttype": "none",
    }
)


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)
    for side in keep:
        ax.spines[side].set_color(BASE)
        ax.spines[side].set_linewidth(0.8)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"wrote {name}")


def load_img(path, size=(512, 256)):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR))


def manifest_with_splits():
    manifest = pd.read_csv(ROOT / "metadata/manifest.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    splits = pd.read_csv(ROOT / "data/reference/spatial_context/spatial_splits.csv", dtype=str, keep_default_na=False)
    data = manifest.merge(splits[["sample_id", "split", "nearest_street_segment_id"]], on="sample_id", how="inner")
    data["severity"] = data["target_human_damage_perception"].where(
        data["target_human_damage_perception"].ne(""), data["human_damage_perception"]
    )
    return data


# ---------------------------------------------------------------- Fig 1: framework
def fig1_framework():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f4f7fc", ec=BASE, dashed=False, fontsize=8, bold=False, tc=INK):
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                facecolor=fc, edgecolor=ec, linewidth=0.9,
                linestyle=(0, (4, 2)) if dashed else "-",
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
                color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x0, y0, x1, y1, dashed=False):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1,
                                    linestyle=(0, (4, 2)) if dashed else "-"))

    # inference-time inputs
    box(1, 33, 20, 8, "Pre-disaster street view\n(2023 panorama)", fc="#e8f0fb", bold=True)
    box(1, 22, 20, 8, "NHC forecast products\ntrack · radii · WSP · surge")
    box(1, 11, 20, 8, "Spatial context\nNSI · elevation · NLCD")
    # stages
    box(30, 22, 18, 12, "A. Predict\nseverity ·\ndamage semantics", fc="#dcebfa", bold=True)
    box(55, 22, 18, 12, "B. Generate\nseverity-conditioned\ndiffusion (IP2P)", fc="#dcebfa", bold=True)
    box(80, 22, 18, 12, "C. Aggregate\nstreet-segment\nrisk maps", fc="#dcebfa", bold=True)
    # training-only supervision
    box(30, 2, 43, 7, "Training-only supervision: observed post-disaster imagery · severity labels ·"
        "\nhuman / LLM descriptions  (never used at inference)", dashed=True, fc="#fdfdfc", tc=INK2, fontsize=7.5)
    # outputs
    box(80, 36, 18, 8, "Scenario imagery\n+ risk ranking", fc="#e8f0fb", bold=True)

    for y in (37, 26, 15):
        arrow(21.6, y, 29.4, 27 if y != 37 else 30)
    arrow(48.6, 28, 54.4, 28)
    arrow(73.6, 28, 79.4, 28)
    arrow(39, 22 - 0.6, 39, 9.6, dashed=True)
    arrow(64, 22 - 0.6, 64, 9.6, dashed=True)
    arrow(89, 34.6, 89, 35.4)
    ax.text(51.5, 37.2, "predicted severity → scenario prompt", ha="center", fontsize=7, color=INK2)
    save(fig, "fig1_framework")


# ---------------------------------------------------------------- Fig 2: study area
def fig2_study_area():
    data = manifest_with_splits()
    lon = data["lon"].astype(float)
    lat = data["lat"].astype(float)

    roads = json.load(open(ROOT / "data/reference/spatial_context/osm_horseshoe_beach_roads.geojson"))
    water = json.load(open(ROOT / "data/reference/spatial_context/osm_horseshoe_beach_water.geojson"))
    track = pd.read_csv(
        ROOT / "data/reference/nhc/AL142024/processed/csv/best-track_al142024_best_track_AL142024_pts.csv"
    )

    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0], wspace=0.16)
    ax = fig.add_subplot(gs[0, 0])
    for f in water["features"]:
        g = f["geometry"]
        polys = []
        if g["type"] == "Polygon":
            polys = [g["coordinates"][0]]
        elif g["type"] == "MultiPolygon":
            polys = [p[0] for p in g["coordinates"]]
        elif g["type"] == "LineString":
            xs, ys = zip(*g["coordinates"])
            ax.plot(xs, ys, color=AQUA_SEQ[2], lw=0.8, zorder=1)
        for poly in polys:
            xs, ys = zip(*poly)
            ax.fill(xs, ys, color=AQUA_SEQ[0], ec=AQUA_SEQ[2], lw=0.5, zorder=1)
    for f in roads["features"]:
        if f["geometry"]["type"] == "LineString":
            xs, ys = zip(*f["geometry"]["coordinates"])
            ax.plot(xs, ys, color=GRID, lw=1.4, zorder=2, solid_capstyle="round")

    for sev in SEV_ORDER:
        m = data["severity"].eq(sev)
        ax.scatter(lon[m], lat[m], s=5, c=SEV_COLOR[sev], linewidths=0, zorder=3, label=f"{sev} (n={m.sum():,})")

    ax.set_xlim(lon.min() - 0.0022, lon.max() + 0.0022)
    ax.set_ylim(lat.min() - 0.0012, lat.max() + 0.0012)
    ax.set_aspect(1 / np.cos(np.deg2rad(29.44)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("(a) 2,556 pre/post street-view pairs by observed severity", fontsize=9)
    despine(ax)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=7.6, title="Human damage perception", title_fontsize=7.6)
    leg.get_title().set_color(INK2)

    # scale bar: 500 m
    deg = 0.5 / (111.32 * np.cos(np.deg2rad(29.44)))
    x0 = lon.max() - deg - 0.0008
    y0 = lat.min() - 0.0008
    ax.plot([x0, x0 + deg], [y0, y0], color=INK, lw=1.6)
    ax.text(x0 + deg / 2, y0 + 0.0002, "500 m", ha="center", fontsize=7, color=INK2)

    # side panel: best track + study area
    axi = fig.add_subplot(gs[0, 1])
    axi.set_facecolor("#fdfdfc")
    axi.plot(track["LON"], track["LAT"], color=INK2, lw=1.3)
    axi.scatter(track["LON"], track["LAT"], s=6, c=INK2, linewidths=0)
    axi.scatter([-83.2885], [29.4413], marker="*", s=150, c="#e34948", edgecolors="white", linewidths=0.6, zorder=5)
    axi.annotate("Horseshoe\nBeach", (-83.2885, 29.4413), textcoords="offset points", xytext=(4, -16),
                 fontsize=7, color=INK, fontweight="bold")
    axi.set_title("(b) Hurricane Milton best track", fontsize=9)
    axi.set_xlabel("Longitude")
    axi.tick_params(labelsize=6.5)
    despine(axi, keep=("left", "bottom"))
    save(fig, "fig2_study_area")


# ---------------------------------------------------------------- Fig 3: qualitative
def fig3_qualitative():
    data = manifest_with_splits()
    test = data[data["split"].eq("test")].reset_index(drop=True)
    dirs = {
        "Pre-disaster (input)": None,
        "Observed post (truth)": None,
        "Generated: unconditioned": ROOT / "outputs/generation/ip2p_milton/generated_test",
        "Generated: GT-conditioned": ROOT / "outputs/generation/ip2p_milton_sevcond/generated_test_gt",
        "Generated: predicted (deployable)": ROOT / "outputs/generation/ip2p_milton_sevcond/generated_test_pred",
    }
    picks = []
    for sev, k in (("Severe", 2), ("Moderate", 2), ("mild", 1)):
        subset = test[test["severity"].eq(sev)]
        picks.extend(subset.iloc[[len(subset) // 3, 2 * len(subset) // 3][:k]].to_dict("records"))

    fig, axes = plt.subplots(len(dirs), len(picks), figsize=(7.2, 4.1))
    for col, row_data in enumerate(picks):
        sid = row_data["sample_id"]
        images = [
            load_img(DATA_ROOT / row_data["pre_image"]),
            load_img(DATA_ROOT / row_data["post_image"]),
            load_img(dirs["Generated: unconditioned"] / f"{sid}.png"),
            load_img(dirs["Generated: GT-conditioned"] / f"{sid}.png"),
            load_img(dirs["Generated: predicted (deployable)"] / f"{sid}.png"),
        ]
        for row, img in enumerate(images):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, col].set_title(f"{row_data['severity']}", fontsize=8, color=SEV_COLOR[row_data["severity"]],
                               fontweight="bold", pad=4)
    row_labels = ["Pre-disaster\n(input)", "Observed post\n(truth)", "Generated:\nunconditioned",
                  "Generated:\nGT-conditioned", "Generated:\npredicted"]
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=6.8, color=INK2, rotation=0, labelpad=30,
                                va="center", ha="center")
    fig.subplots_adjust(wspace=0.02, hspace=0.05, left=0.09)
    save(fig, "fig3_qualitative")


# ---------------------------------------------------------------- Fig 4: error ladder
def fig4_error_ladder():
    stages = [
        ("Unconditioned\ngeneration", 0.3133),
        ("Predicted\n(street view)", 0.3658),
        ("Predicted\n(AlphaEarth 10 m)", 0.3961),
        ("GT-severity\n(conditioning ceiling)", 0.4830),
        ("Real post image\n(probe ceiling)", 0.6457),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    xs = np.arange(len(stages))
    vals = [v for _, v in stages]
    bars = ax.bar(xs, vals, width=0.58, color=LADDER5, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5,
                color=INK, fontweight="bold")
    ax.axhline(0.5156, color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.text(-0.42, 0.524, "retrieval baseline 0.516", ha="left", fontsize=7.3, color=INK2)

    def bracket(i, j, y, text):
        ax.annotate("", xy=(j, y), xytext=(i, y),
                    arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
        ax.text((i + j) / 2, y + 0.013, text, ha="center", fontsize=7.3, color=INK2)

    bracket(0, 3, 0.615, "conditioning channel  +0.17")
    bracket(1, 2, 0.545, "predictor transfer  +2.9 cls → +3.0 gen")
    bracket(3, 4, 0.725, "conditioning headroom")

    ax.set_ylim(0, 0.80)
    ax.set_xticks(xs, [s for s, _ in stages], fontsize=7.6)
    ax.set_ylabel("Severity consistency (probe macro-F1)")
    ax.set_title("The generation error ladder decomposes by cause")
    ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    despine(ax, keep=("bottom",))
    ax.tick_params(left=False)
    save(fig, "fig4_error_ladder")


# ---------------------------------------------------------------- Fig 8: cross-event recovery
def fig8_crossevent():
    events = [
        ("Hurricane Milton\n(2024, in-domain CV)", 0.5972, 0.6457, "92.5%"),
        ("Hurricane Ian\n(2022, external)", 0.5687, 0.6500, "87.5%"),
        ("Eaton Fire\n(2025, exploratory)", 0.4825, 0.6856, "70.4%"),
    ]
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    xs = np.arange(len(events))
    width = 0.36
    pre = ax.bar(xs - width / 2, [e[1] for e in events], width, color="#3987e5", zorder=3,
                 label="Pre-event AlphaEarth (10 m)")
    post = ax.bar(xs + width / 2, [e[2] for e in events], width, color="#0d366b", zorder=3,
                  label="Post-disaster image baseline")
    for bar, event in zip(pre, events):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.014, f"{event[1]:.3f}",
                ha="center", fontsize=8, color=INK, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2, event[3],
                ha="center", fontsize=8.5, color="white", fontweight="bold")
    for bar, event in zip(post, events):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.014, f"{event[2]:.3f}",
                ha="center", fontsize=8, color=INK, fontweight="bold")
    ax.set_ylim(0, 0.80)
    ax.set_xticks(xs, [e[0] for e in events], fontsize=8)
    ax.set_ylabel("Severity macro-F1")
    ax.set_title("Pre-event AlphaEarth recovery of the post-disaster baseline")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    despine(ax, keep=("bottom",))
    ax.tick_params(left=False)
    save(fig, "fig8_crossevent")


# ---------------------------------------------------------------- Fig 5: segment maps
def fig5_segment_maps():
    seg = pd.read_csv(ROOT / "outputs/experiments/v2_full/segment_risk_table.csv", dtype={"nearest_street_segment_id": str})
    roads = json.load(open(ROOT / "data/reference/spatial_context/osm_horseshoe_beach_roads.geojson"))
    geom = {str(f["properties"]["osm_id"]): f["geometry"]["coordinates"]
            for f in roads["features"] if f["geometry"]["type"] == "LineString"}
    seg = seg[seg["nearest_street_segment_id"].isin(geom)].reset_index(drop=True)

    panels = [
        ("Observed damage", "observed_score", CMAP_BLUE, "Mean severity (0–2)", None),
        ("Model prediction  (ρ = 0.77)", "predicted_score", CMAP_BLUE, "Mean severity (0–2)", None),
        ("Naive: low elevation = high risk  (ρ = −0.16)", "mean_elevation_m", CMAP_AQUA, "Elevation (m), inverted", True),
    ]
    vmin = min(seg["observed_score"].min(), seg["predicted_score"].min())
    vmax = max(seg["observed_score"].max(), seg["predicted_score"].max())

    data = manifest_with_splits()
    lon = data["lon"].astype(float)
    lat = data["lat"].astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for ax, (title, col, cmap, cbar_label, invert) in zip(axes, panels):
        values = seg[col].to_numpy()
        lo, hi = (values.min(), values.max()) if col == "mean_elevation_m" else (vmin, vmax)
        for osm_id, coords in geom.items():
            xs, ys = zip(*coords)
            ax.plot(xs, ys, color=GRID, lw=1.0, zorder=1, solid_capstyle="round")
        for _, row in seg.iterrows():
            xs, ys = zip(*geom[row["nearest_street_segment_id"]])
            t = (row[col] - lo) / (hi - lo + 1e-9)
            if invert:
                t = 1 - t
            ax.plot(xs, ys, color=cmap(t), lw=2.4, zorder=2, solid_capstyle="round")
        ax.set_title(title, fontsize=8)
        ax.set_xlim(lon.min() - 0.0015, lon.max() + 0.0015)
        ax.set_ylim(lat.min() - 0.001, lat.max() + 0.001)
        ax.set_aspect(1 / np.cos(np.deg2rad(29.44)))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        sm = plt.cm.ScalarMappable(cmap=cmap)
        sm.set_clim(lo, hi)
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04, aspect=28)
        cb.set_label(cbar_label, fontsize=7, color=INK2)
        cb.ax.tick_params(labelsize=6.5)
        cb.outline.set_visible(False)
    save(fig, "fig5_segment_maps")


# ---------------------------------------------------------------- Fig 6: controllability
def fig6_controllability():
    results = json.load(open(ROOT / "outputs/generation/controllability/controllability_results.json"))
    conditions = [
        ("severity_mild", "“mild damage”"),
        ("cat1", "“Category 1” (unseen)"),
        ("cat5", "“Category 5” (unseen)"),
        ("severity_severe", "“severe damage”"),
    ]
    # pick one street present in all condition dirs
    base = ROOT / "outputs/generation/controllability"
    sids = sorted(p.stem for p in (base / "severity_severe").glob("*.png"))
    sid = sids[len(sids) // 2]
    data = manifest_with_splits().set_index("sample_id")
    pre_path = DATA_ROOT / data.loc[sid, "pre_image"]

    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 1.0], hspace=0.3, wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(load_img(pre_path))
    ax.set_title("Pre-disaster input", fontsize=7.6)
    ax.axis("off")
    for i, (key, label) in enumerate(conditions):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(load_img(base / key / f"{sid}.png"))
        ax.set_title(label, fontsize=7.6)
        ax.axis("off")

    axb = fig.add_subplot(gs[1, :])
    ys = np.arange(len(conditions))[::-1]
    left = np.zeros(len(conditions))
    for sev in SEV_ORDER:
        widths = np.array([results["conditions"][k]["probe_distribution"][sev] for k, _ in conditions])
        axb.barh(ys, widths, left=left, height=0.55, color=SEV_COLOR[sev], label=sev, zorder=3,
                 edgecolor=SURFACE, linewidth=1.2)
        for y, w, l in zip(ys, widths, left):
            if w >= 8:
                axb.text(l + w / 2, y, str(int(w)), ha="center", va="center", fontsize=7.2,
                         color="white" if sev != "mild" else INK)
        left += widths
    for y, (key, label) in zip(ys, conditions):
        axb.text(-2, y, label, ha="right", va="center", fontsize=7.8, color=INK)
        axb.text(101, y, f"mean {results['conditions'][key]['mean_severity_score']:.2f}",
                 ha="left", va="center", fontsize=7.4, color=INK2)
    axb.set_xlim(0, 99)
    axb.set_ylim(-0.6, len(conditions) - 0.4)
    axb.axis("off")
    axb.set_title("Probe-read severity of the same 99 streets under each prompt", fontsize=8.5, loc="left", pad=8)
    axb.legend(loc="lower right", frameon=False, fontsize=7.4, ncols=3, bbox_to_anchor=(1.0, -0.22))
    save(fig, "fig6_controllability")


# ---------------------------------------------------------------- Fig 7: importance + semantics
def fig7_importance_semantics():
    imp = pd.read_csv(ROOT / "outputs/experiments/v2_full/feature_family_importance.csv")
    ml = pd.read_csv(ROOT / "outputs/experiments/v2_full/multilabel_semantic_metrics.csv")
    ml = ml[(ml["feature_set"] == "image_deep_pre") & (ml["label_source"] == "human")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.42})

    imp = imp.sort_values("macro_f1_drop_mean")
    ys = np.arange(len(imp))
    ax1.barh(ys, imp["macro_f1_drop_mean"], xerr=imp["macro_f1_drop_std"], height=0.55,
             color=["#2a78d6" if v > 0.02 else "#9ec5f4" for v in imp["macro_f1_drop_mean"]],
             error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2), zorder=3)
    ax1.set_yticks(ys, [f.replace("_", " ") for f in imp["family"]], fontsize=8)
    ax1.axvline(0, color=BASE, lw=0.8)
    ax1.set_xlabel("Macro-F1 drop when family permuted")
    ax1.set_title("(a) Pre-disaster imagery carries the signal")
    ax1.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    despine(ax1, keep=("left",))
    ax1.tick_params(bottom=False)

    order = ["fallen_trees", "structural_damage", "debris", "power_infrastructure"]
    ml = ml.set_index("category").loc[order].reset_index()
    ys2 = np.arange(len(ml))[::-1]
    ax2.barh(ys2, ml["oof_roc_auc"], height=0.55, color="#2a78d6", zorder=3)
    for y, v in zip(ys2, ml["oof_roc_auc"]):
        ax2.text(v + 0.006, y, f"{v:.2f}", va="center", fontsize=7.6, color=INK)
    ax2.axvline(0.5, color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax2.text(0.503, -0.42, "chance", fontsize=7, color=INK2)
    ax2.set_yticks(ys2, [c.replace("_", " ") for c in ml["category"]], fontsize=8)
    ax2.set_xlim(0.45, 0.68)
    ax2.set_xlabel("OOF ROC-AUC (human-text reference)")
    ax2.set_title("(b) Which damage types are anticipatable")
    ax2.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    despine(ax2, keep=("left",))
    ax2.tick_params(bottom=False)
    save(fig, "fig7_importance_semantics")


if __name__ == "__main__":
    fig1_framework()
    fig2_study_area()
    fig3_qualitative()
    fig4_error_ladder()
    fig8_crossevent()
    fig5_segment_maps()
    fig6_controllability()
    fig7_importance_semantics()
    print("all figures done ->", FIG)
