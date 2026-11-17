"""Figure 6 (v3): segment/block risk maps for BOTH hurricanes.
Row 1 Milton (40 street segments): observed, pre-event model, FEMA zone tier.
Row 2 Ian (166 spatial blocks):   observed, pre-event model, FEMA SFHA share.
Usage: python make_fig6_v3.py <repo> <ian_blocks.csv> <out_stem>
"""
import sys, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

REPO, IAN_BLK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
R = f"{REPO}/data/reference"; FB = f"{R}/fema_benchmark"
K = "#000000"; AX = "#4d4d4d"
SEV = ["#f1d3b0", "#d9813f", "#8c2d0e"]; LAND, WATER = "#f4f4f2", "#e3e9ee"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 5, "text.color": K, "axes.titlecolor": K,
                     "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42})
cm_sev = LinearSegmentedColormap.from_list("sev", SEV); cm_g = LinearSegmentedColormap.from_list("g", ["#bdbdbd", "#262626"])

# ---------------- Milton ----------------
roads = gpd.read_file(f"{R}/spatial_context/osm_horseshoe_beach_roads.geojson")
water = gpd.read_file(f"{R}/spatial_context/osm_horseshoe_beach_water.geojson")
LAT0 = 29.441; ASPECT = 1 / np.cos(np.deg2rad(LAT0)); XL, YL = (-83.2975, -83.2795), (29.4362, 29.4468)
seg = pd.read_csv(f"{FB}/segment_table_v6.csv").set_index("nearest_street_segment_id"); sg = seg.copy(); sg.index = sg.index.astype(str)
rd = roads.copy(); idcol = next(c for c in rd.columns if rd[c].astype(str).isin(sg.index).sum() > 10); rd["sid"] = rd[idcol].astype(str)
rho_m = lambda v: spearmanr(v, seg.obs)[0]

def basemap_m(ax):
    ax.set_facecolor(LAND)
    wp = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]
    if len(wp): wp.plot(ax=ax, color=WATER, edgecolor="none", zorder=1)
    roads.plot(ax=ax, color="#e4e4e4", lw=1.0, zorder=2)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(ASPECT); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

# ---------------- Ian ----------------
fl = gpd.read_file(f"{R}/spatial_context/fl_counties_cb500k.geojson")
blk = pd.read_csv(IAN_BLK)
ids = blk.spatial_block_id.str.extract(r"grid_0\.005_(\d+)_(\d+)").astype(int)
blk["y0"] = ids[0] * 0.005 - 90; blk["x0"] = ids[1] * 0.005 - 180
assert (abs(blk.x0 + 0.0025 - blk.lon) < 0.006).all() and (abs(blk.y0 + 0.0025 - blk.lat) < 0.006).all()
rho_i = lambda v: spearmanr(v, blk.obs)[0]
IX = (-82.24, -81.79); IY = (26.39, 26.76); ASP_I = 1 / np.cos(np.deg2rad(26.55))

def basemap_i(ax):
    ax.set_facecolor(WATER); fl.plot(ax=ax, color=LAND, edgecolor="#d0d0d0", lw=0.3, zorder=1)
    ax.set_xlim(*IX); ax.set_ylim(*IY); ax.set_aspect(ASP_I); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def blocks(ax, col, cmap, norm):
    for _, b in blk.iterrows():
        ax.add_patch(Rectangle((b.x0, b.y0), 0.005, 0.005, fc=cmap(norm(b[col])), ec="white", lw=0.25, zorder=4))

W = 6.5
fig, axs = plt.subplots(2, 3, figsize=(W, 4.45), gridspec_kw=dict(height_ratios=[0.676, 0.919]))
milton = [("obs", "(a) Milton: observed damage", cm_sev, Normalize(0, 2), None),
          ("pred", "(b) Milton: pre-event model", cm_sev, Normalize(0, 2), rho_m(seg.pred)),
          ("tier", "(c) Milton: FEMA zone tier", cm_g, Normalize(2, 3), rho_m(seg.tier))]
for ax, (col, title, cmap, norm, r) in zip(axs[0], milton):
    basemap_m(ax); m = rd[rd.sid.isin(sg.index)].copy(); m["v"] = m.sid.map(sg[col])
    m.plot(ax=ax, color=[cmap(norm(x)) for x in m.v], lw=3.0, zorder=4); ax.set_title(title, fontsize=8.5)
    if r is not None: ax.text(0.98, 0.96, f"ρ = {r:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, fontweight="bold")
ian = [("obs", "(d) Ian: observed damage", cm_sev, Normalize(0, 2), None),
       ("model_hz_ae", "(e) Ian: pre-event model", cm_sev, Normalize(0, 2), rho_i(blk.model_hz_ae)),
       ("sfha", "(f) Ian: FEMA SFHA share", cm_g, Normalize(0, 1), rho_i(blk.sfha))]
for ax, (col, title, cmap, norm, r) in zip(axs[1], ian):
    basemap_i(ax); blocks(ax, col, cmap, norm); ax.set_title(title, fontsize=8.5)
    if r is not None: ax.text(0.98, 0.96, f"ρ = {r:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, fontweight="bold")
# scale bars
d = 0.5 / (111.32 * np.cos(np.deg2rad(LAT0))); x1 = XL[1] - 0.0009; y = YL[0] + 0.0008
axs[0, 0].plot([x1 - d, x1], [y, y], color=K, lw=1.4, solid_capstyle="butt", zorder=9); axs[0, 0].text(x1 - d / 2, y + 0.0002, "500 m", ha="center", va="bottom", fontsize=7)
d = 10 / (111.32 * np.cos(np.deg2rad(26.55))); xb = IX[1] - 0.02
axs[1, 0].plot([xb - d, xb], [IY[0] + 0.02] * 2, color=K, lw=1.4, solid_capstyle="butt", zorder=9); axs[1, 0].text(xb - d / 2, IY[0] + 0.026, "10 km", ha="center", va="bottom", fontsize=7)
plt.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.10, wspace=0.04, hspace=0.22)
# shared keys: severity (left) and reference (right)
for x0, cmap, lo, hi in [(0.15, cm_sev, "Mild", "Severe"), (0.62, cm_g, "Rated lower hazard", "Rated higher hazard")]:
    cax = fig.add_axes([x0, 0.03, 0.22, 0.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1)), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels([lo, hi]); cb.ax.tick_params(labelsize=7.5, length=0, pad=2); cb.outline.set_visible(False)
for ext in ("png", "pdf"): fig.savefig(f"{OUT}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
print("saved", OUT, "rho milton pred/tier", round(rho_m(seg.pred), 3), round(rho_m(seg.tier), 3), "ian model/sfha", round(rho_i(blk.model_hz_ae), 3), round(rho_i(blk.sfha), 3))
