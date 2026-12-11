"""Figure 9: FEMA flood-zone reference compared with observed damage and model rankings."""
import numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#777", "axes.linewidth": 0.6, "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222"})
ZONE_COL = {"Xmin": "#e9ecef", "X500": "#b8cfe4", "AE": "#5b93c7", "VE": "#143f73", "WATER": "#f7f7f7"}
ZONE_LAB = {"Xmin": "X (minimal)", "X500": "X (0.2%)", "AE": "AE (1% riverine/coastal)", "VE": "VE (1% + wave action)"}
SEV_COL = ["#fde0c5", "#f1853f", "#8a2a0a"]  # one-hue sequential: mild -> severe
MODEL, FEMA = "#1f6fb2", "#c8553d"

mz = pd.read_csv("data/reference/fema_benchmark/milton_fema_zones.csv"); iz = pd.read_csv("data/reference/fema_benchmark/ian_fema_zones.csv")
fema_m = gpd.read_file("data/reference/fema_benchmark/nfhl_hsb.geojson")
mseg = pd.read_csv("data/reference/fema_benchmark/fema_milton_segment_ranking.csv"); iblk = pd.read_csv("data/reference/fema_benchmark/fema_ian_block_ranking.csv")

fig = plt.figure(figsize=(7.5, 7.4), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.15, 1], hspace=0.38, wspace=0.55)

# (a) Horseshoe Beach map
ax = fig.add_subplot(gs[0, 0])
fema_m["zc"] = fema_m.apply(lambda r: "VE" if r.FLD_ZONE == "VE" else "AE" if r.FLD_ZONE == "AE" else "X500" if (r.FLD_ZONE == "X" and isinstance(r.ZONE_SUBTY, str) and "0.2" in r.ZONE_SUBTY) else "Xmin" if r.FLD_ZONE == "X" else "WATER", axis=1)
for zc, g in fema_m.groupby("zc"):
    g.plot(ax=ax, color=ZONE_COL[zc], edgecolor="white", linewidth=0.3, alpha=0.75)
roads = gpd.read_file("data/reference/spatial_context/osm_horseshoe_beach_roads.geojson")
roads.plot(ax=ax, color="white", linewidth=1.2, zorder=2)
for s, c in enumerate(SEV_COL):
    d = mz[mz.y == s]; ax.scatter(d.lon, d.lat, s=2.2, c=c, edgecolors="none", zorder=3)
ax.set_xlim(-83.2965, -83.2795); ax.set_ylim(29.4365, 29.4465); ax.set_aspect(1 / np.cos(np.radians(29.44)))
ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_anchor("N")
ax.set_title("(a) Horseshoe Beach: FEMA zones, observed severity", loc="left", fontsize=8.5, fontweight="bold")
h1 = [Patch(facecolor=ZONE_COL[k], label=ZONE_LAB[k]) for k in ["AE", "VE"]] + [Patch(facecolor=ZONE_COL["Xmin"], label="X (minimal)")]
h2 = [Line2D([], [], marker="o", ls="", ms=4, color=c, label=l) for c, l in zip(SEV_COL, ["Mild", "Moderate", "Severe"])]
ax.legend(handles=h1 + h2, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=6.3, frameon=False, ncol=2)
ax.text(0.01, 0.02, "99.8% of sampling points lie inside the SFHA", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.3, color="#222", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))

# (b) severity composition by zone, both events
ax = fig.add_subplot(gs[0, 1])
rows = []
for ev, d in [("Milton", mz), ("Ian", iz)]:
    for z in ["Xmin", "X500", "AE", "VE"]:
        g = d[d.fema_zone == z]
        if len(g) >= 20: rows.append((ev, z, len(g), (g.y == 0).mean(), (g.y == 1).mean(), (g.y == 2).mean()))
rows = pd.DataFrame(rows, columns=["ev", "z", "n", "p0", "p1", "p2"])
ylabels, ypos, y = [], [], 0
for ev in ["Milton", "Ian"]:
    sub = rows[rows.ev == ev]
    for _, r in sub.iterrows():
        left = 0
        for k, c in zip(["p0", "p1", "p2"], SEV_COL):
            ax.barh(y, r[k], left=left, color=c, height=0.72, edgecolor="white", linewidth=0.8); left += r[k]
        ax.text(1.01, y, f"n={int(r.n):,}", va="center", fontsize=6.3, color="#555")
        ylabels.append(f"{ev}: {r.z.replace('Xmin','X-min').replace('X500','X-0.2%')}"); ypos.append(y); y += 1
    y += 0.6
ax.set_yticks(ypos); ax.set_yticklabels(ylabels, fontsize=6.8); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xlabel("Share of samples (Mild | Moderate | Severe)", fontsize=7.5)
ax.set_title("(b) Observed severity by FEMA zone", loc="left", fontsize=8.5, fontweight="bold")
ax.grid(axis="x", color="#eee", lw=0.5); ax.set_axisbelow(True)

# (c)/(d) ranking comparison
def rank_panel(ax, df, title, unit):
    meths = [("fema_sfha_share", "FEMA SFHA share"), ("fema_ord", "FEMA zone tier"), ("model_AlphaEarth only", "AlphaEarth"),
             ("model_AlphaEarth + environment + hazard" if "model_AlphaEarth + environment + hazard" in set(df.method) else "model_Hazard + AlphaEarth", "AlphaEarth + hazard/context"),
             ("model_AlphaEarth + environment + hazard + FEMA" if "model_AlphaEarth + environment + hazard + FEMA" in set(df.method) else "model_Hazard + AlphaEarth + FEMA", "… + FEMA zone as feature")]
    vals = [(lab, float(df.loc[df.method == m, "spearman"].iloc[0]), m.startswith("model")) for m, lab in meths]
    ys = np.arange(len(vals))
    for yy, (lab, v, is_m) in zip(ys, vals):
        ax.barh(yy, v, color=MODEL if is_m else FEMA, height=0.62, edgecolor="none")
        if v >= 0.3: ax.text(v - 0.02, yy, f"{v:+.2f}", va="center", ha="right", fontsize=6.8, color="white")
        else: ax.text(v + (0.02 if v >= 0 else -0.02), yy, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.8, color="#222")
    ax.set_yticks(ys); ax.set_yticklabels([v[0] for v in vals], fontsize=6.8); ax.invert_yaxis()
    ax.axvline(0, color="#777", lw=0.6); ax.set_xlim(-0.45, 1.0)
    ax.set_xlabel(f"Spearman ρ with observed mean severity ({unit})", fontsize=7.2)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold"); ax.grid(axis="x", color="#eee", lw=0.5); ax.set_axisbelow(True)
rank_panel(fig.add_subplot(gs[1, 0]), mseg, "(c) Milton: 40 street segments", "segments")
rank_panel(fig.add_subplot(gs[1, 1]), iblk, "(d) Ian: 166 spatial blocks", "blocks")
import os; os.makedirs("paper/figures", exist_ok=True)
fig.savefig("paper/figures/fig9_fema_comparison.png", bbox_inches="tight", facecolor="white"); fig.savefig("paper/figures/fig9_fema_comparison.pdf", bbox_inches="tight", facecolor="white")
print("saved")
