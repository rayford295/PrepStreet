"""Clean figure set for the 2027 extended abstract.

Style rules: all text pure black; no footnotes, sample-size labels, or colored text;
three color roles only -- damage severity = one warm ramp, our model = deep blue,
reference products (FEMA flood zones, heuristics) = neutral gray. Figures are drawn at
their printed width (6.5 in) so font sizes are true on paper.

Run from the repository root:
    python scripts/make_figures_abstract2027.py            # all figures
    python scripts/make_figures_abstract2027.py fig5 fig7  # selected figures
Outputs go to paper/figures/abstract2027/.
"""
import os, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from shapely.geometry import MultiPoint
from scipy.stats import spearmanr
from PIL import Image

R = "data/reference"; FB = f"{R}/fema_benchmark"; OUT = "paper/figures/abstract2027"; os.makedirs(OUT, exist_ok=True)
GRID_SRC = f"{R}/figure_inputs/generation_grid.png"   # original qualitative generation grid (Word draft)

K = "#000000"                      # every piece of text
AX = "#4d4d4d"                     # spines and ticks (non-text)
GRID = "#e9e9e9"
SEV = ["#f1d3b0", "#d9813f", "#8c2d0e"]; SEV_LAB = ["Mild", "Moderate", "Severe"]
BLUE = "#1f5f99"; GRAY = "#8f8f8f"; LGRAY = "#cfcfcf"
W = 6.5
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 6, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": K, "axes.labelcolor": K, "axes.titlecolor": K, "xtick.labelcolor": K, "ytick.labelcolor": K,
    "xtick.color": AX, "ytick.color": AX, "axes.edgecolor": AX, "axes.linewidth": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 0, "xtick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
})
def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(f"{OUT}/{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print("saved", name)
def vgrid(ax): ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
def clean_y(ax): ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)

# ------------------------------------------------------------------ shared map data
loc = pd.read_csv(f"{R}/bi_temporal_hurricane/Location.csv", encoding="utf-8-sig")
loc["sample_id"] = loc["root"].str.split("/").str[-1]
loc["y"] = loc.human_damage_perception.map({"mild": 0, "Moderate": 1, "Severe": 2})
pts = loc[["sample_id", "lon", "lat", "y"]]
roads = gpd.read_file(f"{R}/spatial_context/osm_horseshoe_beach_roads.geojson")
water = gpd.read_file(f"{R}/spatial_context/osm_horseshoe_beach_water.geojson")
states = gpd.read_file(f"{R}/spatial_context/states.geojson")
track = pd.read_csv(f"{R}/nhc/AL142024/processed/csv/best-track_al142024_best_track_AL142024_pts.csv")
LAT0 = 29.441; ASPECT = 1 / np.cos(np.deg2rad(LAT0)); XL, YL = (-83.2975, -83.2795), (29.4362, 29.4468)
LAND, WATER = "#f4f4f2", "#e3e9ee"

def basemap(ax, road_color="#dedede", road_lw=1.2):
    ax.set_facecolor(LAND)
    wp = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]
    if len(wp): wp.plot(ax=ax, color=WATER, edgecolor="none", zorder=1)
    roads.plot(ax=ax, color=road_color, lw=road_lw, zorder=2)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(ASPECT); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def scalebar(ax, y=None):
    d = 0.5 / (111.32 * np.cos(np.deg2rad(LAT0))); x1 = XL[1] - 0.0009; y = y or YL[0] + 0.0008
    ax.plot([x1 - d, x1], [y, y], color=K, lw=1.6, solid_capstyle="butt", zorder=9)
    ax.text(x1 - d / 2, y + 0.0002, "500 m", ha="center", va="bottom", fontsize=7.5, zorder=9)

def north(ax):
    x, y = XL[0] + 0.0010, YL[0] + 0.0030
    ax.annotate("N", xy=(x, y + 0.0016), xytext=(x, y), ha="center", va="top", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=K, lw=0.9, shrinkA=0, shrinkB=0))

sev_handles = lambda ms=5: [Line2D([], [], marker="o", ls="", ms=ms, color=SEV[s], label=SEV_LAB[s]) for s in (0, 1, 2)]

# ================================================================== Fig 1 study area
def fig1():
    fig = plt.figure(figsize=(W, 3.0)); gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.10)
    ax = fig.add_subplot(gs[0, 0]); basemap(ax)
    for s in (0, 1, 2):
        d = pts[pts.y == s]; ax.scatter(d.lon, d.lat, s=2.6, c=SEV[s], linewidths=0, zorder=3 + s)
    ax.set_title("(a) Horseshoe Beach, Florida")
    ax.legend(handles=sev_handles(), loc="upper left", handletextpad=0.2, borderaxespad=0.5, labelspacing=0.3)
    scalebar(ax); north(ax)
    axb = fig.add_subplot(gs[0, 1]); axb.set_facecolor(WATER)
    states.plot(ax=axb, color=LAND, edgecolor="#c9c9c9", lw=0.4, zorder=1)
    t = track.sort_values("DTG"); t = t[(t.lon > -100) & (t.lon < -75)]
    axb.plot(t.lon, t.lat, color=BLUE, lw=1.8, zorder=3, solid_capstyle="round")
    axb.scatter([-83.2885], [29.4413], marker="*", s=130, c=SEV[2], edgecolors="white", linewidths=0.6, zorder=5)
    axb.annotate("Horseshoe Beach", (-83.2885, 29.4413), textcoords="offset points", xytext=(-7, 6), ha="right", fontsize=8)
    axb.text(-88.5, 21.2, "Milton track", fontsize=8, ha="center", va="top")
    axb.set_xlim(-98, -78.5); axb.set_ylim(19.5, 32.5); axb.set_aspect(1 / np.cos(np.deg2rad(26)))
    axb.set_xticks([-95, -90, -85, -80]); axb.set_xticklabels(["95°W", "90°W", "85°W", "80°W"], fontsize=7.5)
    axb.set_yticks([20, 25, 30]); axb.set_yticklabels(["20°N", "25°N", "30°N"], fontsize=7.5)
    axb.tick_params(length=2, axis="both")
    for sp in axb.spines.values(): sp.set_visible(True); sp.set_color("#bdbdbd"); sp.set_linewidth(0.5)
    axb.set_title("(b) Hurricane Milton, 2024"); ax.set_anchor("N"); axb.set_anchor("N")
    save(fig, "fig1_study_area")

# ================================================================== Fig 2 framework
def fig2():
    fig, ax = plt.subplots(figsize=(W, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 44.5); ax.axis("off")
    def box(x, y, w, h, txt, fill="white", bold=False, lw=0.9, ls="-", fs=8.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=K, lw=lw, ls=ls))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)
    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=K, lw=0.9, shrinkA=0, shrinkB=0))
    ins = ["Pre-disaster\nstreet view", "AlphaEarth\nembedding (10 m)", "NHC hazard\nforecasts", "Geospatial\ncontext"]
    ys = [33, 23.5, 14, 4.5]
    for y, t in zip(ys, ins): box(1, y, 19, 7.5, t)
    ax.text(10.5, 42.8, "Pre-event inputs", ha="center", va="center", fontsize=8.5, fontweight="bold")
    # bracket into Predict
    ax.plot([21.5, 23.5, 23.5, 21.5], [36.75, 36.75, 8.25, 8.25], color=K, lw=0.9)
    for y in (27.25, 17.75): ax.plot([21.5, 23.5], [y, y], color=K, lw=0.9)
    arrow((23.5, 22.5), (29, 22.5))
    box(29, 16, 19, 13, "A  Predict\ndamage severity", fill="#ececec", bold=False)
    # split
    arrow((48, 25), (56, 31.5)); arrow((48, 20), (56, 13.5))
    box(56, 26, 19, 11, "B  Generate\nscenario image", fill="#ececec")
    box(56, 8, 19, 11, "C  Aggregate\nto street\nsegments", fill="#ececec")
    arrow((75, 31.5), (80, 31.5)); arrow((75, 13.5), (80, 13.5))
    box(80, 26, 19, 11, "Post-storm image\nof the same street")
    box(80, 8, 19, 11, "Risk map and\ninspection ranking")
    # training-only boundary
    box(27.5, 0.5, 22, 9, "Training only:\npost-disaster\nimages and labels", ls=(0, (3, 2)), lw=0.8, fs=7.6)
    ax.add_patch(FancyArrowPatch((38.5, 9.5), (38.5, 16), arrowstyle="-|>", mutation_scale=8, color=K, lw=0.8, ls=(0, (3, 2))))
    save(fig, "fig2_framework")

# ================================================================== Fig 3 importance + damage types
def fig3():
    fam = [("Street view (DINOv2)", 0.154, 0.048, K), ("AlphaEarth", 0.046, 0.025, BLUE), ("Elevation", 0.001, 0, GRAY),
           ("Hazard forecast", -0.004, 0, GRAY), ("Land cover", -0.005, 0, GRAY), ("Structures", -0.009, 0, GRAY)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.62))
    ys = np.arange(len(fam))[::-1]
    for y, (lab, v, sd, c) in zip(ys, fam):
        ax.barh(y, v, height=0.56, color=c)
        if sd: ax.errorbar(v, y, xerr=sd, fmt="none", ecolor=K, elinewidth=0.7, capsize=2)
        ax.text(max(v + sd, 0) + 0.008, y, f"{v:.3f}", va="center", fontsize=7.8)
    ax.set_yticks(ys); ax.set_yticklabels([f[0] for f in fam]); clean_y(ax); ax.axvline(0, color=AX, lw=0.6)
    ax.set_xlim(-0.02, 0.24); ax.set_xticks([0, 0.1, 0.2]); ax.set_xlabel("Drop in macro-F1 when permuted"); vgrid(ax)
    ax.set_title("(a) Feature importance")
    cats = [("Fallen trees", 0.604, 0.623), ("Structural damage", 0.556, 0.613), ("Debris", 0.541, None), ("Power lines", 0.507, 0.489)]
    ys2 = np.arange(len(cats))[::-1]
    for y, (lab, sv, ae) in zip(ys2, cats):
        if ae is not None: ax2.plot([sv, ae], [y, y], color=LGRAY, lw=2, zorder=1)
        ax2.scatter(sv, y, s=34, color=K, zorder=3, linewidths=0)
        if ae is not None: ax2.scatter(ae, y, s=34, color=BLUE, zorder=3, linewidths=0)
    ax2.axvline(0.5, color=AX, lw=0.7, ls=(0, (3, 2)))
    ax2.set_yticks(ys2); ax2.set_yticklabels([c[0] for c in cats]); clean_y(ax2)
    ax2.set_xlim(0.47, 0.65); ax2.set_xticks([0.5, 0.55, 0.6, 0.65]); ax2.set_ylim(-0.6, len(cats) - 0.2)
    ax2.set_xlabel("ROC-AUC"); vgrid(ax2); ax2.set_title("(b) Damage types by viewpoint")
    ax2.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=K, label="Street view"),
                        Line2D([], [], marker="o", ls="", ms=5, color=BLUE, label="AlphaEarth")],
               loc="lower right", handletextpad=0.1, borderaxespad=0.1)
    save(fig, "fig3_importance")

# ================================================================== Fig 4 segment maps
def fig4():
    seg = pd.read_csv(f"{FB}/segment_table_v6.csv").set_index("nearest_street_segment_id"); sg = seg.copy(); sg.index = sg.index.astype(str)
    rd = roads.copy(); idcol = next(c for c in rd.columns if rd[c].astype(str).isin(sg.index).sum() > 10); rd["sid"] = rd[idcol].astype(str)
    cm_sev = LinearSegmentedColormap.from_list("sev", SEV); cm_g = LinearSegmentedColormap.from_list("g", ["#bdbdbd", "#262626"])
    rho = lambda v: spearmanr(v, seg.obs)[0]
    panels = [("obs", "(a) Observed damage", cm_sev, Normalize(0, 2), None),
              ("pred", "(b) Pre-event model", cm_sev, Normalize(0, 2), rho(seg.pred)),
              ("elev", "(c) Low elevation", cm_g, Normalize(-seg.elev.max(), -seg.elev.min()), rho(-seg.elev)),
              ("tier", "(d) FEMA flood zone", cm_g, Normalize(2, 3), rho(seg.tier))]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.55)); axs = axs.ravel()
    for ax, (col, title, cmap, norm, r) in zip(axs, panels):
        basemap(ax, road_color="#e4e4e4", road_lw=1.0)
        v = -sg[col] if col == "elev" else sg[col]
        m = rd[rd.sid.isin(sg.index)].copy(); m["v"] = m.sid.map(v)
        m.plot(ax=ax, color=[cmap(norm(x)) for x in m.v], lw=3.6, zorder=4)
        ax.set_title(title)
        if r is not None: ax.text(0.98, 0.95, f"ρ = {r:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=9, fontweight="bold")
    # one shared key per row
    for row, (cmap, lo, hi) in enumerate([(cm_sev, "Mild", "Severe"), (cm_g, "Lower risk", "Higher risk")]):
        cax = fig.add_axes([0.40, 0.505 - row * 0.468, 0.22, 0.012])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1)), cax=cax, orientation="horizontal")
        cb.set_ticks([0, 1]); cb.set_ticklabels([lo, hi]); cb.ax.tick_params(labelsize=7.8, length=0, pad=2); cb.outline.set_visible(False)
    plt.subplots_adjust(wspace=0.03, hspace=0.32, bottom=0.07)
    save(fig, "fig4_segment_maps")

# ================================================================== Fig 5 FEMA comparison
def fig5():
    mz = pd.read_csv(f"{FB}/milton_fema_zones.csv"); iz = pd.read_csv(f"{FB}/ian_fema_zones.csv")
    fema = gpd.read_file(f"{FB}/nfhl_hsb.geojson")
    mseg = pd.read_csv(f"{FB}/fema_milton_segment_ranking.csv"); iblk = pd.read_csv(f"{FB}/fema_ian_block_ranking.csv")
    ZC = {"AE": "#d4d4d4", "VE": "#8f8f8f"}
    fig = plt.figure(figsize=(W, 5.1)); gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], width_ratios=[1.1, 1], hspace=0.45, wspace=0.7)
    ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(LAND)
    fema["zc"] = fema.FLD_ZONE.where(fema.FLD_ZONE.isin(["AE", "VE"]), "other")
    mask = gpd.GeoSeries([MultiPoint(list(zip(mz.lon, mz.lat)))], crs=4326).to_crs(32617).iloc[0].convex_hull.buffer(90)
    mask = gpd.GeoSeries([mask], crs=32617).to_crs(4326).iloc[0]
    fc = fema.copy(); fc["geometry"] = fc.geometry.intersection(mask); fc = fc[~fc.geometry.is_empty]
    wp = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]; wp.plot(ax=ax, color=WATER, edgecolor="none", zorder=0.5)
    for z, g in fc[fc.zc != "other"].groupby("zc"): g.plot(ax=ax, color=ZC[z], edgecolor="none", zorder=1)
    roads.plot(ax=ax, color="white", lw=0.8, zorder=2)
    for s in (0, 1, 2): d = mz[mz.y == s]; ax.scatter(d.lon, d.lat, s=2.2, c=SEV[s], linewidths=0, zorder=3 + s)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(ASPECT); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title("(a) Flood zones and damage"); scalebar(ax); ax.set_anchor("N")
    ax.legend(handles=[Patch(fc=ZC["AE"], label="Zone AE"), Patch(fc=ZC["VE"], label="Zone VE")] + sev_handles(4.5),
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, handlelength=1.0, handletextpad=0.3, columnspacing=0.8, fontsize=7.5)
    # (b) severe share by zone
    axb = fig.add_subplot(gs[0, 1]); rows = []
    for ev, d in [("Milton", mz), ("Ian", iz)]:
        for z in ["AE", "VE"]:
            g = d[d.fema_zone == z]; rows.append((f"{ev}  {z}", (g.y == 0).mean(), (g.y == 1).mean(), (g.y == 2).mean()))
    yy = [3.2, 2.2, 1.0, 0.0]
    for y, (lab, p0, p1, p2) in zip(yy, rows):
        left = 0
        for p, c in zip((p0, p1, p2), SEV): axb.barh(y, p, left=left, color=c, height=0.62, edgecolor="white", lw=0.8); left += p
        axb.text(1.03, y, f"{p2*100:.0f}%", va="center", fontsize=8, fontweight="bold")
    axb.set_yticks(yy); axb.set_yticklabels([r[0] for r in rows]); clean_y(axb)
    axb.set_xlim(0, 1); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "50%", "100%"]); axb.spines["bottom"].set_visible(True)
    axb.text(1.03, 3.85, "Severe", fontsize=8, fontweight="bold")
    axb.set_title("(b) Damage by flood zone", pad=14)
    ax.set_title("(a) Flood zones and damage", pad=14)
    # (c)(d)
    def rank(ax, df, title, keys):
        vals = [(lab, float(df.loc[df.method == m, "spearman"].iloc[0]), c) for m, lab, c in keys]
        ys = np.arange(len(vals))[::-1]
        for y, (lab, v, c) in zip(ys, vals):
            ax.barh(y, v, color=c, height=0.58)
            ax.text(max(v, 0) + 0.03, y, f"{v:.2f}", va="center", ha="left", fontsize=8)
        ax.set_yticks(ys); ax.set_yticklabels([v[0] for v in vals]); clean_y(ax); ax.axvline(0, color=AX, lw=0.6)
        ax.set_xlim(-0.55, 1.05); ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_xlabel("Spearman ρ with observed damage"); vgrid(ax); ax.set_title(title)
    rank(fig.add_subplot(gs[1, 0]), mseg, "(c) Milton: 40 street segments",
         [("fema_sfha_share", "FEMA SFHA share", GRAY), ("fema_ord", "FEMA zone tier", GRAY), ("model_AlphaEarth only", "AlphaEarth", BLUE),
          ("model_AlphaEarth + environment + hazard", "AlphaEarth + hazard + context", BLUE)])
    rank(fig.add_subplot(gs[1, 1]), iblk, "(d) Ian: 166 spatial blocks",
         [("fema_sfha_share", "FEMA SFHA share", GRAY), ("fema_ord", "FEMA zone tier", GRAY), ("model_AlphaEarth only", "AlphaEarth", BLUE),
          ("model_Hazard + AlphaEarth", "AlphaEarth + hazard", BLUE)])
    save(fig, "fig5_fema")

# ================================================================== Fig 6 generation grid (re-labelled crops)
def fig6():
    im = Image.open(GRID_SRC).convert("RGB")
    cols = [(241, 586), (592, 937), (943, 1288), (1294, 1639), (1646, 1991)]
    rows_end = [231, 422, 614, 805, 996]; H = 172; keep = 0.80        # drop the black strip under each panorama
    heads = ["Severe", "Severe", "Moderate", "Moderate", "Mild"]
    rlabs = ["Pre-disaster\ninput", "Observed\npost-storm", "Generated:\nno severity", "Generated:\ntrue severity", "Generated:\npredicted"]
    fig, axs = plt.subplots(5, 5, figsize=(W, 2.75), gridspec_kw=dict(wspace=0.03, hspace=0.06))
    for r, ye in enumerate(rows_end):
        y0 = ye - H
        for c, (x0, x1) in enumerate(cols):
            ax = axs[r, c]; ax.imshow(im.crop((x0, y0, x1, y0 + int(H * keep)))); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            if r == 0: ax.set_title(heads[c], loc="center", fontsize=8.5, fontweight="bold", pad=3)
            if c == 0: ax.set_ylabel(rlabs[r], rotation=0, ha="right", va="center", fontsize=7.8, labelpad=4)
    save(fig, "fig6_generation")

# ================================================================== Fig 7 cross-event
def fig7():
    ev = [("Milton 2024", 0.597, (0.524, 0.670), 0.646, 92.5), ("Ian 2022", 0.569, (0.443, 0.673), 0.650, 87.5), ("Eaton Fire 2025", 0.483, (0.429, 0.524), 0.686, 70.4)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.95))
    ys = np.arange(len(ev))[::-1]
    for y, (lab, pre, ci, post, rec) in zip(ys, ev):
        ax.plot([pre, post], [y, y], color=LGRAY, lw=2, zorder=1)
        ax.errorbar(pre, y, xerr=[[pre - ci[0]], [ci[1] - pre]], fmt="none", ecolor=BLUE, elinewidth=0.8, capsize=2, zorder=2)
        ax.scatter(pre, y, s=36, color=BLUE, zorder=3, linewidths=0); ax.scatter(post, y, s=36, color=K, zorder=3, linewidths=0)
        ax.text(0.715, y, f"{rec:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.text(0.715, len(ev) - 0.45, "Recovery", fontsize=8, fontweight="bold", ha="left")
    ax.set_yticks(ys); ax.set_yticklabels([e[0] for e in ev]); clean_y(ax)
    ax.set_xlim(0.40, 0.70); ax.set_xticks([0.4, 0.5, 0.6, 0.7]); ax.set_ylim(-0.6, len(ev) - 0.2); ax.set_xlabel("Macro-F1"); vgrid(ax)
    ax.set_title("(a) Pre-event vs post-disaster", pad=12)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=BLUE, label="Pre-event"), Line2D([], [], marker="o", ls="", ms=5, color=K, label="Post-disaster")],
              loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, handletextpad=0.1)
    sub = [("Oracle", 100, K), ("Hazard + AlphaEarth", 93.2, BLUE), ("All pre-event", 90.1, BLUE), ("AlphaEarth", 89.4, BLUE), ("Mapillary image", 86.3, GRAY)]
    ys2 = np.arange(len(sub))[::-1]
    for y, (lab, a, c) in zip(ys2, sub):
        ax2.barh(y, a, color=c, height=0.58); ax2.text(a + 0.4, y, f"{a:.0f}%" if a == 100 else f"{a:.1f}%", va="center", fontsize=8)
    ax2.set_yticks(ys2); ax2.set_yticklabels([s[0] for s in sub]); clean_y(ax2)
    ax2.set_xlim(80, 104); ax2.set_xticks([80, 90, 100]); ax2.set_xticklabels(["80%", "90%", "100%"]); ax2.set_xlabel("Share of oracle macro-F1"); vgrid(ax2)
    ax2.set_title("(b) Ian, Mapillary subset", pad=12)
    save(fig, "fig7_crossevent")

if __name__ == "__main__":
    import sys; [globals()[f]() for f in (sys.argv[1:] or ["fig1","fig2","fig3","fig4","fig5","fig6","fig7"])]
