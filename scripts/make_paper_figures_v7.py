"""Manuscript figures v7 (2026-10-06): same style as the 2027 abstract figures.

All text pure black; no footnotes, sample-size labels, or colored text; three color roles:
severity = warm ramp, our model = deep blue, reference products and baselines = neutral gray,
oracle / ceiling references = black. Run from the repository root:
    python scripts/make_paper_figures_v7.py
Outputs: paper/figures/v7/fig1..fig9 (.png, .pdf).
"""
import importlib.util, os, subprocess, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

spec = importlib.util.spec_from_file_location("abs1", "scripts/make_figures_abstract2027.py"); abs1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(abs1)
OUT = "paper/figures/v7"; os.makedirs(OUT, exist_ok=True); abs1.OUT = OUT
K, AX, GRID, SEV, SEV_LAB, BLUE, GRAY, LGRAY, W = abs1.K, abs1.AX, abs1.GRID, abs1.SEV, abs1.SEV_LAB, abs1.BLUE, abs1.GRAY, abs1.LGRAY, abs1.W
save, vgrid, clean_y = abs1.save, abs1.vgrid, abs1.clean_y

def fig2():
    subprocess.run([sys.executable, "scripts/make_method_figure.py", f"{OUT}/fig2_method"], check=True)

def fig5():
    """Full FEMA benchmark: all zones with >= 20 samples, and the '+ FEMA as feature' rows."""
    from matplotlib.patches import Patch as P
    mz = pd.read_csv(f"{abs1.FB}/milton_fema_zones.csv"); iz = pd.read_csv(f"{abs1.FB}/ian_fema_zones.csv")
    mseg = pd.read_csv(f"{abs1.FB}/fema_milton_segment_ranking.csv"); iblk = pd.read_csv(f"{abs1.FB}/fema_ian_block_ranking.csv")
    fig = plt.figure(figsize=(W, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], width_ratios=[1.1, 1], hspace=0.45, wspace=0.75)
    ax = fig.add_subplot(gs[0, 0]); sam_map_panel(ax, mz)
    axb = fig.add_subplot(gs[0, 1]); rows = []
    zl = {"Xmin": "X (minimal)", "X500": "X (0.2%)", "AE": "AE", "VE": "VE"}
    for ev, d in [("Milton", mz), ("Ian", iz)]:
        for z in ["Xmin", "X500", "AE", "VE"]:
            g = d[d.fema_zone == z]
            if len(g) >= 20: rows.append((ev, f"{ev}  {zl[z]}", (g.y == 0).mean(), (g.y == 1).mean(), (g.y == 2).mean()))
    yy, y = [], 0.0
    for k, r in enumerate(rows):
        if k and r[0] != rows[k - 1][0]: y -= 0.5
        yy.append(y); y -= 1
    for y, (ev, lab, p0, p1, p2) in zip(yy, rows):
        left = 0
        for p, c in zip((p0, p1, p2), SEV): axb.barh(y, p, left=left, color=c, height=0.62, edgecolor="white", lw=0.8); left += p
        axb.text(1.03, y, f"{p2*100:.0f}%", va="center", fontsize=8, fontweight="bold")
    axb.set_yticks(yy); axb.set_yticklabels([r[1] for r in rows]); clean_y(axb)
    axb.set_xlim(0, 1); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "50%", "100%"])
    axb.text(1.03, yy[0] + 0.75, "Severe", fontsize=8, fontweight="bold"); axb.set_title("(b) Damage by flood zone", pad=14)
    def rank(ax, df, title, keys):
        vals = [(lab, float(df.loc[df.method == m, "spearman"].iloc[0]), c) for m, lab, c in keys]
        ys = np.arange(len(vals))[::-1]
        for y, (lab, v, c) in zip(ys, vals):
            ax.barh(y, v, color=c, height=0.58); ax.text(max(v, 0) + 0.03, y, f"{v:.2f}", va="center", fontsize=8)
        ax.set_yticks(ys); ax.set_yticklabels([v[0] for v in vals]); clean_y(ax); ax.axvline(0, color=AX, lw=0.6)
        ax.set_xlim(-0.55, 1.05); ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_xlabel("Spearman ρ with observed damage"); vgrid(ax); ax.set_title(title)
    rank(fig.add_subplot(gs[1, 0]), mseg, "(c) Milton: 40 street segments",
         [("fema_sfha_share", "FEMA SFHA share", GRAY), ("fema_ord", "FEMA zone tier", GRAY), ("model_AlphaEarth only", "AlphaEarth", BLUE),
          ("model_AlphaEarth + environment + hazard", "+ hazard + context", BLUE), ("model_AlphaEarth + environment + hazard + FEMA", "+ FEMA as feature", BLUE)])
    rank(fig.add_subplot(gs[1, 1]), iblk, "(d) Ian: 166 spatial blocks",
         [("fema_sfha_share", "FEMA SFHA share", GRAY), ("fema_ord", "FEMA zone tier", GRAY), ("model_AlphaEarth only", "AlphaEarth", BLUE),
          ("model_Hazard + AlphaEarth", "+ hazard", BLUE), ("model_Hazard + AlphaEarth + FEMA", "+ FEMA as feature", BLUE)])
    save(fig, "fig5_fema")

def sam_map_panel(ax, mz):
    import geopandas as gpd
    from shapely.geometry import MultiPoint
    fema = gpd.read_file(f"{abs1.FB}/nfhl_hsb.geojson"); ZC = {"AE": "#d4d4d4", "VE": "#8f8f8f"}
    fema["zc"] = fema.FLD_ZONE.where(fema.FLD_ZONE.isin(["AE", "VE"]), "other")
    mask = gpd.GeoSeries([MultiPoint(list(zip(mz.lon, mz.lat)))], crs=4326).to_crs(32617).iloc[0].convex_hull.buffer(90)
    mask = gpd.GeoSeries([mask], crs=32617).to_crs(4326).iloc[0]
    fc = fema.copy(); fc["geometry"] = fc.geometry.intersection(mask); fc = fc[~fc.geometry.is_empty]
    ax.set_facecolor(abs1.LAND); wp = abs1.water[abs1.water.geom_type.isin(["Polygon", "MultiPolygon"])]; wp.plot(ax=ax, color=abs1.WATER, edgecolor="none", zorder=0.5)
    for z, g in fc[fc.zc != "other"].groupby("zc"): g.plot(ax=ax, color=ZC[z], edgecolor="none", zorder=1)
    abs1.roads.plot(ax=ax, color="white", lw=0.8, zorder=2)
    for s in (0, 1, 2): d = mz[mz.y == s]; ax.scatter(d.lon, d.lat, s=2.2, c=SEV[s], linewidths=0, zorder=3 + s)
    ax.set_xlim(*abs1.XL); ax.set_ylim(*abs1.YL); ax.set_aspect(abs1.ASPECT); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title("(a) Flood zones and damage", pad=14); abs1.scalebar(ax); ax.set_anchor("N")
    ax.legend(handles=[Patch(fc=ZC["AE"], label="Zone AE"), Patch(fc=ZC["VE"], label="Zone VE")] + abs1.sev_handles(4.5),
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, handlelength=1.0, handletextpad=0.3, columnspacing=0.8, fontsize=7.5)

def fig7():
    rungs = [("Copied pre-disaster image", 0.097, LGRAY), ("Generated, no severity", 0.313, GRAY), ("Predicted severity (street view)", 0.366, BLUE),
             ("Predicted severity (AlphaEarth)", 0.396, BLUE), ("True severity", 0.483, K), ("Real post-disaster image", 0.646, K)]
    fig, ax = plt.subplots(figsize=(W, 2.5)); ys = np.arange(len(rungs))[::-1]
    for y, (lab, v, c) in zip(ys, rungs):
        ax.barh(y, v, height=0.58, color=c); ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=8, zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axvline(0.516, color=K, lw=0.8, ls=(0, (4, 2))); ax.text(0.522, ys[0] + 0.55, "Retrieval baseline", fontsize=7.8, va="bottom")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rungs]); clean_y(ax)
    ax.set_xlim(0, 0.72); ax.set_xticks([0, 0.2, 0.4, 0.6]); ax.set_ylim(-0.6, len(rungs) - 0.1); ax.set_xlabel("Severity consistency (probe macro-F1)"); vgrid(ax)
    save(fig, "fig7_error_ladder")

def fig8():
    rows = [("Mild\n(trained)", 99, 0, 0, 0.000), ("Category 1\n(unseen)", 60, 35, 4, 0.434), ("Category 5\n(unseen)", 46, 42, 11, 0.646), ("Severe\n(trained)", 1, 13, 85, 1.848)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.45))
    for y, (lab, a, b, c, m) in enumerate(rows):
        left = 0
        for v, col in zip((a, b, c), SEV): ax.barh(y, v, left=left, color=col, height=0.62, edgecolor="white", lw=0.8); left += v
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); clean_y(ax); ax.invert_yaxis()
    ax.set_xlim(0, 99); ax.set_xticks([0, 33, 66, 99]); ax.set_xlabel("Streets (of 99)"); vgrid(ax); ax.set_title("(a) Probe-read severity")
    ax.legend(handles=[Patch(fc=SEV[s], label=SEV_LAB[s]) for s in (0, 1, 2)], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, handlelength=1.0)
    ms = [r[4] for r in rows]; ax2.plot(range(4), ms, color=BLUE, lw=1.4, zorder=2); ax2.scatter(range(4), ms, s=34, color=BLUE, zorder=3, linewidths=0)
    for i, v in enumerate(ms): ax2.text(i, v + 0.13, f"{v:.2f}", ha="center", fontsize=8)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(["Mild", "Cat 1", "Cat 5", "Severe"]); ax2.set_xlim(-0.4, 3.4)
    ax2.set_ylim(-0.15, 2.2); ax2.set_yticks([0, 1, 2]); ax2.set_yticklabels(["Mild", "Moderate", "Severe"]); ax2.tick_params(axis="y", length=3)
    ax2.grid(axis="y", color=GRID, lw=0.6); ax2.set_axisbelow(True); ax2.set_title("(b) Mean probe-read severity")
    save(fig, "fig8_controllability")

def fig9():
    ev = [("Milton 2024", 0.597, (0.524, 0.670), 0.646, 92.5), ("Ian 2022", 0.569, (0.443, 0.673), 0.650, 87.5), ("Eaton Fire 2025", 0.483, (0.429, 0.524), 0.686, 70.4)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.95))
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
              loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2, handletextpad=0.1)
    sub = [("Oracle", 100, 100, K), ("Hazard + AlphaEarth", 93.2, 95.7, BLUE), ("All pre-event", 90.1, 91.7, BLUE), ("AlphaEarth", 89.4, 95.8, BLUE),
           ("Pre-image + AlphaEarth", 88.5, 89.1, BLUE), ("Mapillary image", 86.3, 84.0, GRAY)]
    ys2 = np.arange(len(sub))[::-1]
    for y, (lab, a, b, c) in zip(ys2, sub):
        ax2.barh(y, a, color=c, height=0.58)
        if a < 100: ax2.plot([b, b], [y - 0.36, y + 0.36], color=K, lw=1.6, solid_capstyle="butt", zorder=4)
        ax2.text(max(a, b) + 0.5, y, f"{a:.0f}%" if a == 100 else f"{a:.1f}%", va="center", fontsize=8)
    ax2.set_yticks(ys2); ax2.set_yticklabels([s[0] for s in sub]); clean_y(ax2)
    ax2.set_xlim(80, 104); ax2.set_xticks([80, 90, 100]); ax2.set_xticklabels(["80%", "90%", "100%"]); ax2.set_xlabel("Share of oracle macro-F1"); vgrid(ax2)
    ax2.set_title("(b) Ian, Mapillary subset", pad=12)
    ax2.legend(handles=[Line2D([], [], color=K, lw=1.6, label="After reweighting")], loc="upper center", bbox_to_anchor=(0.4, -0.3), handlelength=0.8)
    save(fig, "fig9_crossevent")

def reuse():
    """Figures 1, 3, 4 and 6 are identical to the abstract versions."""
    abs1.fig1(); abs1.fig3(); abs1.fig4(); abs1.fig6()

if __name__ == "__main__":
    which = sys.argv[1:] or ["reuse", "fig2", "fig5", "fig7", "fig8", "fig9"]
    for f in which: globals()[f]()
