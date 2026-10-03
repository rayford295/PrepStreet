"""Journal-style statistical figures for the PrepStreet manuscript (v6). Run from repo root after
copying data/reference/fema_benchmark/*.csv and nfhl_hsb.geojson next to this script, or adjust paths.

Run from the scratchpad directory (expects ./PrepStreet, ./coast.geojson, ./states.geojson,
./milton_fema_zones.csv, ./ian_fema_zones.csv, ./fema_*_ranking.csv).
"""
import json, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from shapely.geometry import Point, LineString
from scipy.stats import spearmanr

R = "PrepStreet/data/reference"; OUT = "figs_v6"; import os; os.makedirs(OUT, exist_ok=True)
# ------------------------------------------------------------------ style
FONT = "Avenir Next" if any("Avenir Next" == f.name for f in fm.fontManager.ttflist) else "Helvetica"
INK, INK2, INK3, GRID, SURF = "#1a1a1a", "#4a4a4a", "#8a8a8a", "#e6e6e6", "#ffffff"
SEV = ["#f4d7b5", "#e3863f", "#8b2b0b"]          # one-hue warm sequential: Mild -> Severe
SEV_LAB = ["Mild", "Moderate", "Severe"]
BLUE, RED, GRAY, TEAL = "#1f6fb2", "#c8553d", "#6f6f6f", "#2a8f84"
plt.rcParams.update({
    "font.family": FONT, "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelsize": 7.8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK3, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK, "figure.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.grid": False, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})
def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(f"{OUT}/{name}.{ext}", dpi=350, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig); print("saved", name)
def panel_title(ax, s, dy=1.02): ax.set_title(s, pad=4)
def hgrid(ax, axis="x"): ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)
def deg_per_km_lon(lat): return 1 / (111.32 * np.cos(np.deg2rad(lat)))
def scalebar(ax, km, lat, x_right, y, label=None):
    d = km * deg_per_km_lon(lat); ax.plot([x_right - d, x_right], [y, y], color=INK, lw=1.4, solid_capstyle="butt", zorder=9)
    for x in (x_right - d, x_right): ax.plot([x, x], [y - 0.00012, y + 0.00012], color=INK, lw=0.8, zorder=9)
    ax.text(x_right - d / 2, y + 0.00022, label or f"{km:g} km" if km >= 1 else f"{int(km*1000)} m", ha="center", va="bottom", fontsize=6.5, color=INK2)

# ------------------------------------------------------------------ data
loc = pd.read_csv(f"{R}/bi_temporal_hurricane/Location.csv", encoding="utf-8-sig")
loc["sample_id"] = loc["root"].str.split("/").str[-1]; loc["y"] = loc.human_damage_perception.map({"mild": 0, "Moderate": 1, "Severe": 2})
spl = pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
pts = loc[["sample_id", "lon", "lat", "y"]].merge(spl[["sample_id", "nearest_street_segment_id"]], on="sample_id")
roads = gpd.read_file(f"{R}/spatial_context/osm_horseshoe_beach_roads.geojson")
water = gpd.read_file(f"{R}/spatial_context/osm_horseshoe_beach_water.geojson")
coast = gpd.read_file("coast.geojson"); states = gpd.read_file("states.geojson")
track = pd.read_csv(f"{R}/nhc/AL142024/processed/csv/best-track_al142024_best_track_AL142024_pts.csv")
LAT0 = 29.441; ASPECT = 1 / np.cos(np.deg2rad(LAT0))
XL, YL = (-83.2975, -83.2795), (29.4362, 29.4468)

def draw_basemap(ax, road_lw=1.6, road_color="#d9d9d9"):
    ax.set_facecolor("#f7f6f3")
    land = gpd.GeoSeries([Point(0, 0)])  # placeholder
    for geom in water.geometry:
        if geom.geom_type in ("Polygon", "MultiPolygon"): gpd.GeoSeries([geom]).plot(ax=ax, color="#dfe9f0", edgecolor="#c5d6e2", lw=0.4, zorder=1)
        elif geom.geom_type in ("LineString", "MultiLineString"): gpd.GeoSeries([geom]).plot(ax=ax, color="#c5d6e2", lw=0.6, zorder=1)
    roads.plot(ax=ax, color=road_color, lw=road_lw, zorder=2, capstyle="round")
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(ASPECT); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

# ================================================================== Fig 1 study area
def fig_study_area():
    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0]); draw_basemap(ax)
    for s in (0, 1, 2):
        d = pts[pts.y == s]; ax.scatter(d.lon, d.lat, s=3.2, c=SEV[s], linewidths=0, zorder=3 + s)
    panel_title(ax, "(a) Horseshoe Beach, FL: 2,556 pre/post street-view pairs"); ax.set_anchor("N")
    h = [Line2D([], [], marker="o", ls="", ms=4.5, color=SEV[s], label=f"{SEV_LAB[s]}  (n = {int((pts.y==s).sum()):,})") for s in (0, 1, 2)]
    lg = ax.legend(handles=h, loc="upper left", title="Observed severity", title_fontsize=7, handletextpad=0.3, borderaxespad=0.4, labelspacing=0.35)
    lg.get_title().set_color(INK2); lg._legend_box.align = "left"
    scalebar(ax, 0.5, LAT0, XL[1] - 0.0008, YL[0] + 0.0007)
    # north arrow
    ax.annotate("N", xy=(XL[1] - 0.0012, YL[1] - 0.0009), xytext=(XL[1] - 0.0012, YL[1] - 0.0024), ha="center", va="bottom", fontsize=7, color=INK2,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
    # (b) track
    axb = fig.add_subplot(gs[0, 1]); axb.set_facecolor("#eef3f7")
    states.plot(ax=axb, color="#f7f6f3", edgecolor="#d0cfca", lw=0.5, zorder=1)
    t = track.sort_values("DTG"); t = t[(t.lon > -100) & (t.lon < -75)]
    cat_col = {0: "#b8c4cf", 1: "#6f97c6", 2: "#6f97c6", 3: "#3f75b2", 4: "#1f539a", 5: "#0d3271"}
    segs = [[(t.lon.iloc[i], t.lat.iloc[i]), (t.lon.iloc[i + 1], t.lat.iloc[i + 1])] for i in range(len(t) - 1)]
    cols = [cat_col[int(max(t.SS.iloc[i], t.SS.iloc[i + 1]))] for i in range(len(t) - 1)]
    axb.add_collection(LineCollection(segs, colors=cols, linewidths=2.2, capstyle="round", zorder=3))
    axb.scatter(t.lon, t.lat, s=5, c=[cat_col[int(c)] for c in t.SS], linewidths=0, zorder=4)
    axb.scatter([-83.2885], [29.4413], marker="*", s=170, c=RED, edgecolors="white", linewidths=0.7, zorder=6)
    axb.annotate("Horseshoe Beach", (-83.2885, 29.4413), textcoords="offset points", xytext=(-6, 9), ha="right", fontsize=7, color=INK, fontweight="semibold")
    axb.annotate("Landfall\nSiesta Key, 9 Oct", (-82.55, 27.27), textcoords="offset points", xytext=(10, -22), fontsize=6.3, color=INK2,
                 arrowprops=dict(arrowstyle="-", color=INK3, lw=0.6))
    axb.set_xlim(-98, -78.5); axb.set_ylim(19.5, 32.5); axb.set_aspect(1 / np.cos(np.deg2rad(26)))
    axb.set_xticks([-95, -90, -85, -80]); axb.set_yticks([20, 25, 30]); axb.tick_params(labelsize=6.3, length=2)
    axb.set_xticklabels(["95°W", "90°W", "85°W", "80°W"]); axb.set_yticklabels(["20°N", "25°N", "30°N"])
    for sp in axb.spines.values(): sp.set_visible(True); sp.set_color("#cfcfcf"); sp.set_linewidth(0.5)
    panel_title(axb, "(b) Hurricane Milton best track"); axb.set_anchor("N")
    h = [Line2D([], [], color=cat_col[c], lw=2.4, label=l) for c, l in [(0, "TS / TD"), (1, "Cat 1–2"), (3, "Cat 3"), (4, "Cat 4"), (5, "Cat 5")]]
    h[1] = Line2D([], [], color=cat_col[2], lw=2.4, label="Cat 1–2")
    axb.legend(handles=h, loc="lower left", ncol=1, handlelength=1.4, labelspacing=0.25, fontsize=6.3)
    save(fig, "fig1_study_area")

# ================================================================== Fig 3 importance + semantics
def fig_importance_semantics():
    fam = [("Pre-disaster image (DINOv2, 1,536 d)", 0.154, 0.048, INK), ("AlphaEarth 10 m (128 d)", 0.046, 0.025, BLUE),
           ("Elevation", 0.001, 0, INK3), ("Hazard / forecast", -0.004, 0, INK3), ("Land cover (NLCD)", -0.005, 0, INK3), ("Structures (NSI)", -0.009, 0, INK3)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.55))
    ys = np.arange(len(fam))[::-1]
    for y, (lab, v, sd, c) in zip(ys, fam):
        ax.plot([0, v], [y, y], color=c, lw=5, solid_capstyle="butt", alpha=0.9 if c != INK3 else 0.7)
        if sd: ax.errorbar(v, y, xerr=sd, fmt="none", ecolor=c, elinewidth=0.8, capsize=2.2, capthick=0.8)
        ax.text(max(v + (sd or 0), 0) + 0.006, y, f"{v:+.3f}" + (f" ± {sd:.3f}" if sd else ""), va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([f[0] for f in fam]); ax.axvline(0, color=INK3, lw=0.6)
    ax.set_xlim(-0.03, 0.27); ax.set_xlabel("Drop in macro-F1 when the family is permuted"); hgrid(ax)
    panel_title(ax, "(a) Feature-family permutation importance")
    ax.text(0.0, -0.24, "Logistic probe on all pre-event features; grouped 5-fold CV", transform=ax.transAxes, fontsize=6.3, color=INK3, ha="left")
    # (b) semantics: street-view vs AlphaEarth AUC
    cats = [("Fallen trees", 0.604, 0.623), ("Structural damage", 0.556, 0.613), ("Debris", 0.541, None), ("Power infrastructure", 0.507, 0.489)]
    ys2 = np.arange(len(cats))[::-1]
    for y, (lab, sv, ae) in zip(ys2, cats):
        if ae is not None: ax2.plot([sv, ae], [y, y], color=GRID, lw=2.2, zorder=1)
        ax2.scatter(sv, y, s=42, color=INK, zorder=3, edgecolors="white", linewidths=0.6)
        ax2.text(sv, y + 0.3, f"{sv:.2f}", ha="center", fontsize=6.3, color=INK)
        if ae is not None:
            ax2.scatter(ae, y, s=42, color=BLUE, zorder=3, edgecolors="white", linewidths=0.6)
            ax2.text(ae, y - 0.42, f"{ae:.2f}", ha="center", fontsize=6.3, color=BLUE)
    ax2.axvline(0.5, color=INK3, lw=0.7, ls=(0, (3, 2))); ax2.text(0.503, -0.7, "chance", fontsize=6.2, color=INK3, ha="left")
    ax2.set_yticks(ys2); ax2.set_yticklabels([c[0] for c in cats]); ax2.set_xlim(0.44, 0.68); ax2.set_ylim(-0.8, len(cats) - 0.3)
    ax2.set_xlabel("Out-of-fold ROC-AUC"); hgrid(ax2)
    panel_title(ax2, "(b) Anticipatability of damage types by viewpoint")
    ax2.legend(handles=[Line2D([], [], marker="o", ls="", ms=5.5, color=INK, label="Pre-disaster street view"),
                        Line2D([], [], marker="o", ls="", ms=5.5, color=BLUE, label="AlphaEarth 10 m")], loc="upper left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.2)
    save(fig, "fig3_importance_semantics")

# ================================================================== Fig 4 segment maps (needs model OOF)
def segment_table():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold
    ae = pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv"); aec = [c for c in ae.columns if c.startswith("ae")]
    env = pd.read_csv(f"{R}/spatial_context/sample_environmental_features.csv"); haz = pd.read_csv(f"{R}/modeling_features/sample_hazard_features.csv")
    spa = pd.read_csv(f"{R}/spatial_context/sample_spatial_features.csv")
    bad = ("sample_id", "nearest_street_segment_id", "spatial_group_id", "score", "trees", "trash", "building", "water", "year", "lon", "lat")
    nc = lambda d: [c for c in d.columns if c not in bad and "damage" not in c and "human" not in c and pd.api.types.is_numeric_dtype(d[c]) and not c.startswith("best")]
    X = pts.merge(ae[["sample_id"] + aec], on="sample_id").merge(env[["sample_id"] + nc(env)], on="sample_id").merge(haz[["sample_id"] + nc(haz)], on="sample_id").merge(spa[["sample_id"] + nc(spa)], on="sample_id")
    fz = pd.read_csv("milton_fema_zones.csv")[["sample_id", "fema_zone"]]; X = X.merge(fz, on="sample_id")
    cols = aec + nc(env) + nc(haz) + nc(spa); A = X[cols].values.astype(float); y = X.y.values; P = np.zeros((len(y), 3))
    for tr, te in GroupKFold(5).split(A, y, X.nearest_street_segment_id):
        med = np.nanmedian(A[tr], axis=0); Atr = np.where(np.isnan(A[tr]), med, A[tr]); Ate = np.where(np.isnan(A[te]), med, A[te])
        P[te] = RandomForestClassifier(500, class_weight="balanced", random_state=0, n_jobs=-1, min_samples_leaf=2).fit(Atr, y[tr]).predict_proba(Ate)
    X["es"] = P @ np.array([0, 1, 2]); X["elev"] = X["usgs_3dep_elevation_m"]; X["tier"] = X.fema_zone.map({"Xmin": 0, "X500": 1, "AE": 2, "VE": 3})
    seg = X.groupby("nearest_street_segment_id").agg(n=("y", "size"), obs=("y", "mean"), pred=("es", "mean"), elev=("elev", "mean"), tier=("tier", "mean"))
    seg = seg[seg.n >= 5]; seg.to_csv(f"{OUT}/segment_table_v6.csv"); return seg

def fig_segment_maps(seg):
    rd = roads.copy(); rd["osm_id"] = rd.get("id", rd.get("osm_id", rd.index)).astype(str)
    # match segment ids to roads: segment id == OSM way id
    idcol = next((c for c in rd.columns if rd[c].astype(str).isin(seg.index.astype(str)).sum() > 10), None)
    rd["sid"] = rd[idcol].astype(str) if idcol else None
    sg = seg.copy(); sg.index = sg.index.astype(str)
    panels = [("obs", "(a) Observed mean severity", SEV, (0, 2), "Mean severity (0–2)", None),
              ("pred", "(b) Pre-event model (out-of-fold)", SEV, (0, 2), "Predicted expected severity (0–2)", f"ρ = {spearmanr(seg.pred, seg.obs)[0]:.2f}"),
              ("elev", "(c) Heuristic: low elevation = high risk", None, None, "Mean elevation (m)", f"ρ = {spearmanr(-seg.elev, seg.obs)[0]:.2f}"),
              ("tier", "(d) FEMA flood-zone tier", None, None, "Mean zone tier (AE = 2, VE = 3)", f"ρ = {spearmanr(seg.tier, seg.obs)[0]:.2f}")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6)); axs = axs.ravel()
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    cm_sev = LinearSegmentedColormap.from_list("sev", SEV); cm_blue = LinearSegmentedColormap.from_list("b", ["#dbe8f3", "#1f539a"]); cm_blue_r = LinearSegmentedColormap.from_list("br", ["#1f539a", "#dbe8f3"])
    for ax, (col, title, _, rng, lab, rho) in zip(axs, panels):
        draw_basemap(ax, road_lw=1.3, road_color="#e2e2e2")
        if col in ("obs", "pred"): cmap, norm = cm_sev, Normalize(0, 2)
        elif col == "elev": cmap, norm = cm_blue_r, Normalize(seg.elev.min(), seg.elev.max())
        else: cmap, norm = cm_blue, Normalize(2, 3)
        m = rd[rd.sid.isin(sg.index)].copy(); m["v"] = m.sid.map(sg[col])
        m.plot(ax=ax, color=[cmap(norm(v)) for v in m.v], lw=4.2, zorder=4, capstyle="round")
        panel_title(ax, title)
        if rho: ax.text(0.99, 0.97, rho, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK, fontweight="semibold")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, aspect=28, shrink=0.55, anchor=(0.0, 1.0))
        cb.set_label(lab, fontsize=6.6, color=INK2); cb.ax.tick_params(labelsize=6.2, length=2, color=INK3); cb.outline.set_visible(False)
    fig.text(0.5, 0.0, "40 street segments with ≥ 5 sampling points; ρ = Spearman rank correlation with observed mean severity (negative = ranking inverted).", ha="center", fontsize=6.6, color=INK3)
    plt.subplots_adjust(wspace=0.04, hspace=0.3)
    save(fig, "fig4_segment_maps")

# ================================================================== Fig 5 FEMA comparison
def fig_fema():
    mz = pd.read_csv("milton_fema_zones.csv"); iz = pd.read_csv("ian_fema_zones.csv")
    fema_m = gpd.read_file("nfhl_hsb.geojson"); mseg = pd.read_csv("fema_milton_segment_ranking.csv"); iblk = pd.read_csv("fema_ian_block_ranking.csv")
    ZC = {"Xmin": "#eceae4", "X500": "#cfdde9", "AE": "#8fb3d3", "VE": "#2f5f8f", "WATER": "#f1f3f5"}
    fig = plt.figure(figsize=(7.2, 6.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1], width_ratios=[1.2, 1], hspace=0.42, wspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    fema_m["zc"] = fema_m.apply(lambda r: "VE" if r.FLD_ZONE == "VE" else "AE" if r.FLD_ZONE == "AE" else ("X500" if (r.FLD_ZONE == "X" and isinstance(r.ZONE_SUBTY, str) and "0.2" in r.ZONE_SUBTY) else "Xmin" if r.FLD_ZONE == "X" else "WATER"), axis=1)
    ax.set_facecolor("#f7f6f3")
    from shapely.geometry import MultiPoint
    mask = gpd.GeoSeries([MultiPoint(list(zip(mz.lon, mz.lat)))], crs=4326).to_crs(32617).iloc[0].convex_hull.buffer(90)
    mask = gpd.GeoSeries([mask], crs=32617).to_crs(4326).iloc[0]
    fema_c = fema_m.copy(); fema_c["geometry"] = fema_c.geometry.intersection(mask); fema_c = fema_c[~fema_c.geometry.is_empty]
    wp = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]; wp.plot(ax=ax, color="#dfe9f0", edgecolor="none", zorder=0.5)
    for zc, g in fema_c.groupby("zc"): g.plot(ax=ax, color=ZC[zc], edgecolor="none", zorder=1)
    roads.plot(ax=ax, color="white", lw=1.0, zorder=2, capstyle="round")
    for s in (0, 1, 2): d = mz[mz.y == s]; ax.scatter(d.lon, d.lat, s=2.6, c=SEV[s], linewidths=0, zorder=3 + s)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(ASPECT); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
    panel_title(ax, "(a) FEMA flood zones and observed severity"); ax.set_anchor("N")
    h1 = [Patch(facecolor=ZC[k], label=l) for k, l in [("AE", "Zone AE (surveyed area)"), ("VE", "Zone VE"), ("Xmin", "Zone X")]]
    h2 = [Line2D([], [], marker="o", ls="", ms=4, color=SEV[s], label=SEV_LAB[s]) for s in (0, 1, 2)]
    ax.legend(handles=h1 + h2, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=6.3, handletextpad=0.3, columnspacing=0.9, handlelength=1.2)
    ax.text(0.01, 0.02, "99.8% of points inside the SFHA", transform=ax.transAxes, fontsize=6.4, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.6))
    scalebar(ax, 0.5, LAT0, XL[1] - 0.0008, YL[0] + 0.0007)
    # (b)
    axb = fig.add_subplot(gs[0, 1]); rows = []
    for ev, d in [("Milton", mz), ("Ian", iz)]:
        for z in ["Xmin", "X500", "AE", "VE"]:
            g = d[d.fema_zone == z]
            if len(g) >= 20: rows.append((ev, z, len(g), (g.y == 0).mean(), (g.y == 1).mean(), (g.y == 2).mean()))
    rows = pd.DataFrame(rows, columns=["ev", "z", "n", "p0", "p1", "p2"]); y = 0; ypos, ylab = [], []
    zl = {"Xmin": "X (min.)", "X500": "X (0.2%)", "AE": "AE", "VE": "VE"}
    for ev in ["Milton", "Ian"]:
        for _, r in rows[rows.ev == ev].iterrows():
            left = 0
            for k, c in zip(["p0", "p1", "p2"], SEV): axb.barh(y, r[k], left=left, color=c, height=0.7, edgecolor="white", lw=0.8); left += r[k]
            if r.p2 > 0.08: axb.text(r.p0 + r.p1 + r.p2 / 2, y, f"{r.p2*100:.0f}%", va="center", ha="center", fontsize=6.3, color="white")
            else: axb.text(1.015, y, f"{r.p2*100:.0f}%", va="center", ha="left", fontsize=6.3, color=SEV[2])
            axb.text(1.11, y, f"n = {int(r.n):,}", va="center", fontsize=6.2, color=INK3); ypos.append(y); ylab.append(f"{ev} · {zl[r.z]}"); y += 1
        y += 0.5
    axb.set_yticks(ypos); axb.set_yticklabels(ylab, fontsize=6.8); axb.invert_yaxis(); axb.set_xlim(0, 1); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "50%", "100%"])
    axb.set_xlabel("Share of samples; label = Severe share"); panel_title(axb, "(b) Observed severity by FEMA zone"); hgrid(axb)
    axb.legend(handles=[Patch(facecolor=SEV[s], label=SEV_LAB[s]) for s in (0, 1, 2)], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6.3, handlelength=1.1, columnspacing=1)
    # (c)(d)
    def rank_panel(ax, df, title, unit, keys):
        vals = [(lab, float(df.loc[df.method == m, "spearman"].iloc[0]), is_m) for m, lab, is_m in keys]
        ys = np.arange(len(vals))
        for yy, (lab, v, is_m) in zip(ys, vals):
            ax.barh(yy, v, color=BLUE if is_m else RED, height=0.6, edgecolor="none")
            if v >= 0.3: ax.text(v - 0.02, yy, f"{v:+.2f}", va="center", ha="right", fontsize=6.8, color="white", fontweight="semibold")
            else: ax.text(v + (0.025 if v >= 0 else -0.025), yy, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.8, color=INK)
        ax.set_yticks(ys); ax.set_yticklabels([v[0] for v in vals], fontsize=6.8); ax.invert_yaxis(); ax.axvline(0, color=INK3, lw=0.6)
        ax.set_xlim(-0.5, 1.0); ax.set_xticks([-0.5, 0, 0.5, 1.0]); ax.set_xlabel(f"Spearman ρ with observed mean severity ({unit})"); panel_title(ax, title); hgrid(ax)
    km = [("fema_sfha_share", "FEMA: SFHA share", False), ("fema_ord", "FEMA: zone tier", False), ("model_AlphaEarth only", "AlphaEarth", True),
          ("model_AlphaEarth + environment + hazard", "AlphaEarth + hazard + context", True), ("model_AlphaEarth + environment + hazard + FEMA", "… + FEMA zone as feature", True)]
    ki = [("fema_sfha_share", "FEMA: SFHA share", False), ("fema_ord", "FEMA: zone tier", False), ("model_AlphaEarth only", "AlphaEarth", True),
          ("model_Hazard + AlphaEarth", "AlphaEarth + hazard", True), ("model_Hazard + AlphaEarth + FEMA", "… + FEMA zone as feature", True)]
    rank_panel(fig.add_subplot(gs[1, 0]), mseg, "(c) Milton: ranking 40 street segments", "segments", km)
    rank_panel(fig.add_subplot(gs[1, 1]), iblk, "(d) Ian: ranking 166 spatial blocks", "blocks", ki)
    save(fig, "fig5_fema_comparison")

# ================================================================== Fig 7 error ladder
def fig_error_ladder():
    rungs = [("Copied pre-disaster image (no-change floor)", 0.097, INK3), ("Generated, unconditioned", 0.313, "#9aa5b1"), ("Conditioned on street-view prediction", 0.366, "#5b8fc4"),
             ("Conditioned on AlphaEarth prediction", 0.396, BLUE), ("Conditioned on ground-truth severity", 0.483, "#0f3f73"), ("Real post-disaster image (probe ceiling)", 0.646, INK)]
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); ys = np.arange(len(rungs))
    for y, (lab, v, c) in zip(ys, rungs):
        ax.barh(y, v, height=0.58, color=c, edgecolor="none"); ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=7, color=INK, fontweight="semibold")
    ax.axvline(0.516, color=RED, lw=0.9, ls=(0, (4, 2)), zorder=0); ax.text(0.516, -0.75, "retrieval baseline 0.516\n(right severity, wrong place)", ha="center", va="top", fontsize=6.2, color=RED)
    def brace(y0, y1, x, txt):
        ax.plot([x, x + 0.01, x + 0.01, x], [y0, y0, y1, y1], color=INK2, lw=0.7); ax.text(x + 0.018, (y0 + y1) / 2, txt, va="center", fontsize=6.4, color=INK2, style="italic")
    brace(1, 2, 0.73, "+ severity conditioning"); brace(3, 4, 0.73, "predictor error (≈ 1:1 transfer)"); brace(4, 5, 0.80, "expressiveness of 3 coarse instructions")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rungs], fontsize=7); ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.2, 0.4, 0.6]); ax.set_ylim(-1.3, len(rungs) - 0.4)
    ax.set_xlabel("Severity consistency (DINOv2 probe macro-F1, test split n = 384)"); hgrid(ax)
    panel_title(ax, "Generation error ladder: each gap is attributable to one component")
    save(fig, "fig7_error_ladder")

# ================================================================== Fig 8 controllability
def fig_controllability():
    rows = [("Mild\n(trained)", 99, 0, 0, 0.000), ("Category 1 hurricane\n(unseen wording)", 60, 35, 4, 0.434), ("Category 5 hurricane\n(unseen wording)", 46, 42, 11, 0.646), ("Severe\n(trained)", 1, 13, 85, 1.848)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.35))
    for y, (lab, a, b, c, m) in enumerate(rows):
        left = 0
        for v, col in zip((a, b, c), SEV):
            ax.barh(y, v, left=left, color=col, height=0.66, edgecolor="white", lw=0.8)
            if v >= 6: ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=6.6, color="white" if col != SEV[0] else INK)
            left += v
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.8); ax.invert_yaxis(); ax.set_xlim(0, 99); ax.set_xticks([0, 25, 50, 75, 99])
    ax.set_xlabel("Number of streets (of 99) read as Mild / Moderate / Severe"); panel_title(ax, "(a) Probe-read severity under four instructions"); hgrid(ax)
    ax.legend(handles=[Patch(facecolor=SEV[s], label=SEV_LAB[s]) for s in (0, 1, 2)], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.3, handlelength=1.1)
    ms = [r[4] for r in rows]; ax2.plot(range(4), ms, color=BLUE, lw=1.4, zorder=2); ax2.scatter(range(4), ms, s=40, color=BLUE, zorder=3, edgecolors="white", linewidths=0.7)
    for i, v in enumerate(ms): ax2.text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=6.6, color=INK)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(["Mild", "Cat 1", "Cat 5", "Severe"], fontsize=6.8); ax2.set_ylim(-0.1, 2.15); ax2.set_yticks([0, 1, 2]); ax2.set_yticklabels(["0\nMild", "1\nModerate", "2\nSevere"], fontsize=6.4)
    ax2.set_ylabel("Mean probe-read severity"); panel_title(ax2, "(b) Monotonic response"); hgrid(ax2, "y")
    ax2.axvspan(0.5, 2.5, color="#f2f2f2", zorder=0); ax2.text(1.5, 2.02, "unseen wordings", ha="center", fontsize=6.2, color=INK3)
    save(fig, "fig8_controllability")

# ================================================================== Fig 9 cross-event
def fig_crossevent():
    ev = [("Hurricane Milton 2024\n(grouped CV)", 0.597, (0.597 - 0.073, 0.597 + 0.073), 0.646, 0.925), ("Hurricane Ian 2022\n(fixed test split)", 0.569, (0.443, 0.673), 0.650, 0.875),
          ("Eaton Fire 2025\n(exploratory)", 0.483, (0.429, 0.524), 0.686, 0.704)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.78))
    ys = np.arange(len(ev))[::-1]
    for y, (lab, pre, ci, post, rec) in zip(ys, ev):
        ax.plot([pre, post], [y, y], color=GRID, lw=2.4, zorder=1)
        ax.errorbar(pre, y, xerr=[[pre - ci[0]], [ci[1] - pre]], fmt="none", ecolor=BLUE, elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=2)
        ax.scatter(pre, y, s=50, color=BLUE, zorder=3, edgecolors="white", linewidths=0.7); ax.scatter(post, y, s=50, color=INK, zorder=3, edgecolors="white", linewidths=0.7)
        ax.text((pre + post) / 2, y + 0.22, f"recovery {rec*100:.1f}%", ha="center", fontsize=6.8, color=INK, fontweight="semibold")
        ax.text(pre, y - 0.33, f"{pre:.3f}", ha="center", fontsize=6.3, color=BLUE); ax.text(post, y - 0.33, f"{post:.3f}", ha="center", fontsize=6.3, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([e[0] for e in ev], fontsize=6.9); ax.set_xlim(0.40, 0.72); ax.set_ylim(-0.7, len(ev) - 0.3); ax.set_xlabel("Macro-F1"); hgrid(ax)
    panel_title(ax, "(a) Pre-event probe vs post-disaster baseline")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5.5, color=BLUE, label="Pre-event (AlphaEarth, pre-event year)"), Line2D([], [], marker="o", ls="", ms=5.5, color=INK, label="Post-disaster image baseline")],
              loc="lower left", fontsize=6.3, handletextpad=0.2, bbox_to_anchor=(0, -0.3), ncol=1)
    ax.text(0.0, -0.36, "Error bars: fold SD (Milton) or block-bootstrap 95% CI (Ian, Eaton)", transform=ax.transAxes, fontsize=6, color=INK3, ha="left", va="top")
    # (b) Ian matched subset shares
    sub = [("Oracle: post-disaster image", 100, 100, INK), ("Hazard + AlphaEarth", 93.2, 95.7, BLUE), ("Pre-image + env/haz + AlphaEarth", 90.1, 91.7, BLUE), ("AlphaEarth only", 89.4, 95.8, BLUE),
           ("Pre-image + AlphaEarth", 88.5, 89.1, BLUE), ("Pre-disaster Mapillary image", 86.3, 84.0, "#9aa5b1")]
    ys2 = np.arange(len(sub))[::-1]
    for y, (lab, a, b, c) in zip(ys2, sub):
        ax2.barh(y, a, color=c, height=0.55, edgecolor="none", alpha=0.95 if c != INK else 0.85)
        if a < 100: ax2.scatter(b, y, marker="|", s=90, color=RED, zorder=4, linewidths=1.3)
        ax2.text(80.4, y, f"{a:.1f}%", va="center", ha="left", fontsize=6.4, color="white", fontweight="semibold")
    ax2.set_yticks(ys2); ax2.set_yticklabels([s[0] for s in sub], fontsize=6.6); ax2.set_xlim(80, 103); ax2.set_xticks([80, 85, 90, 95, 100]); ax2.set_xlabel("Share of same-fold oracle macro-F1 (%)"); hgrid(ax2)
    panel_title(ax2, "(b) Ian Mapillary-matched subset (n = 886)")
    ax2.legend(handles=[Line2D([], [], marker="|", ls="", ms=8, color=RED, mew=1.3, label="after reweighting to full-set label distribution")], loc="lower left", bbox_to_anchor=(0, -0.3), fontsize=6.3, handletextpad=0.2)
    save(fig, "fig9_crossevent")

if __name__ == "__main__":
    fig_study_area(); fig_importance_semantics(); seg = segment_table(); fig_segment_maps(seg); fig_fema(); fig_error_ladder(); fig_controllability(); fig_crossevent()
