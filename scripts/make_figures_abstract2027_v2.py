"""Figure set v2 for the 2027 extended abstract (2026-10-08 revision).

Narrative: two hurricanes (Milton 2024, Ian 2022); Stage A predict -> Stage B generate ->
Stage C integrate and deliver. The Eaton Fire case is dropped. Reuses the style and the
unchanged figures of make_figures_abstract2027.py; only the figures that changed are redrawn here.

Run from the repository root:
    python scripts/make_figures_abstract2027_v2.py            # all figures
    python scripts/make_figures_abstract2027_v2.py fig1 fig2  # selected figures
Outputs go to paper/figures/abstract2027_v2/ (numbered in the order of the revised abstract).
"""
import os, sys, shutil
sys.path.insert(0, os.path.dirname(__file__))
import make_figures_abstract2027 as v1
from make_figures_abstract2027 import *  # noqa: F401,F403  (style, data, helpers)

OUT2 = "paper/figures/abstract2027_v2"; os.makedirs(OUT2, exist_ok=True)
v1.OUT = OUT2  # v1 drawing functions save into the v2 folder

def save2(fig, name):
    for ext in ("png", "pdf"): fig.savefig(f"{OUT2}/{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print("saved", name)

def rename(old, new):
    for ext in ("png", "pdf"): shutil.move(f"{OUT2}/{old}.{ext}", f"{OUT2}/{new}.{ext}")

fl = gpd.read_file(f"{R}/spatial_context/fl_counties_cb500k.geojson")
ian = pd.read_csv(f"{FB}/ian_fema_zones.csv", dtype={"sample_id": str})
ian_track = gpd.read_file(f"{R}/nhc/AL092022/AL092022_pts.shp").sort_values("DTG")
HSB = (-83.2885, 29.4413)

# ================================================================== Fig 1 two study areas
def fig1():
    fig = plt.figure(figsize=(W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.48, 1.08], wspace=0.06)
    # (a) Florida overview with both tracks
    ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(WATER)
    states.plot(ax=ax, color=LAND, edgecolor="#c9c9c9", lw=0.4, zorder=1)
    mt = track.sort_values("DTG")
    ax.plot(mt.lon, mt.lat, color=BLUE, lw=1.6, zorder=3, solid_capstyle="round")
    ax.plot(ian_track.LON, ian_track.LAT, color=K, lw=1.6, zorder=3, ls=(0, (4, 1.5)))
    ax.scatter(*HSB, marker="s", s=22, c=K, zorder=5, linewidths=0)
    ax.scatter(-81.95, 26.58, marker="s", s=22, c=K, zorder=5, linewidths=0)
    ax.text(HSB[0] + 0.25, HSB[1] + 0.35, "b", fontsize=8, fontweight="bold")
    ax.text(-81.95 + 0.3, 26.58 + 0.1, "c", fontsize=8, fontweight="bold")
    ax.set_xlim(-87.8, -79.6); ax.set_ylim(24.3, 31.2); ax.set_aspect(1 / np.cos(np.deg2rad(27.5)))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#bdbdbd"); sp.set_linewidth(0.5)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="Milton 2024"),
                       Line2D([], [], color=K, lw=1.6, ls=(0, (4, 1.5)), label="Ian 2022")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1, handlelength=1.8, fontsize=7.5)
    ax.set_title("(a) Two hurricanes"); ax.set_anchor("N")
    # (b) Milton: Horseshoe Beach
    axb = fig.add_subplot(gs[0, 1]); basemap(axb)
    for s in (0, 1, 2):
        d = pts[pts.y == s]; axb.scatter(d.lon, d.lat, s=1.6, c=SEV[s], linewidths=0, zorder=3 + s)
    scalebar(axb); axb.set_title("(b) Milton: Horseshoe Beach"); axb.set_anchor("N")
    axb.legend(handles=sev_handles(4.5), loc="upper left", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25, fontsize=7.5)
    # (c) Ian: Lee County
    axc = fig.add_subplot(gs[0, 2]); axc.set_facecolor(WATER)
    fl.plot(ax=axc, color=LAND, edgecolor="#d0d0d0", lw=0.3, zorder=1)
    for s in (0, 1, 2):
        d = ian[ian.y == s]; axc.scatter(d.lon, d.lat, s=0.9, c=SEV[s], linewidths=0, zorder=3 + s)
    axc.plot(ian_track.LON, ian_track.LAT, color=K, lw=1.3, zorder=6, ls=(0, (4, 1.5)))
    x0, x1, y0, y1 = -82.24, -81.79, 26.39, 26.76
    axc.set_xlim(x0, x1); axc.set_ylim(y0, y1); axc.set_aspect(1 / np.cos(np.deg2rad(26.55)))
    axc.set_xticks([]); axc.set_yticks([])
    for sp in axc.spines.values(): sp.set_visible(False)
    d = 10 / (111.32 * np.cos(np.deg2rad(26.55))); xb = x1 - 0.02
    axc.plot([xb - d, xb], [y0 + 0.02] * 2, color=K, lw=1.6, solid_capstyle="butt", zorder=9)
    axc.text(xb - d / 2, y0 + 0.026, "10 km", ha="center", va="bottom", fontsize=7.5, zorder=9)
    axc.set_title("(c) Ian: Lee County"); axc.set_anchor("N")
    save2(fig, "fig1_study_areas")

# ================================================================== Fig 2 framework + event workflow
def fig2():
    fig, ax = plt.subplots(figsize=(W, 3.75)); ax.set_xlim(0, 100); ax.set_ylim(-17, 44.5); ax.axis("off")
    def box(x, y, w, h, txt, fill="white", bold=False, lw=0.9, ls="-", fs=8.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=K, lw=lw, ls=ls))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)
    def arrow(p, q, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=K, lw=0.9, shrinkA=0, shrinkB=0, ls=ls))
    ins = ["Pre-disaster\nstreet view", "AlphaEarth\nembedding (10 m)", "NHC hazard\nforecasts", "Geospatial\ncontext"]
    ys = [33, 23.5, 14, 4.5]
    for y, t in zip(ys, ins): box(1, y, 18, 7.5, t, fs=7.6)
    ax.text(10, 42.8, "Pre-event inputs", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.plot([20.5, 22.5, 22.5, 20.5], [36.75, 36.75, 8.25, 8.25], color=K, lw=0.9)
    for y in (27.25, 17.75): ax.plot([20.5, 22.5], [y, y], color=K, lw=0.9)
    arrow((22.5, 22.5), (26, 22.5))
    box(26, 15.5, 18, 14, "A  Predict\nstreet-level\ndamage severity", fill="#ececec")
    arrow((44, 26), (49, 31.5))
    box(49, 26, 21, 11, "B  Generate\nseverity-conditioned\nscenario image", fill="#ececec", fs=7.6)
    arrow((44, 19), (73, 19))
    arrow((70, 31.5), (73, 27))
    box(73, 8, 26, 22, "C  Integrate and deliver\n\nstreet-segment risk map\nranked inspection list\nscenario of each street", fill="#ececec")
    ax.text(86, 33, "Delivered before landfall", ha="center", va="center", fontsize=8.5, fontweight="bold")
    box(26, 0.5, 18, 8.5, "Training only:\npost-disaster\nimages and labels", ls=(0, (3, 2)), lw=0.8, fs=7.4)
    arrow((35, 9), (35, 15.5), ls=(0, (3, 2)))
    # event workflow table
    ax.plot([1, 99], [-2.3, -2.3], color=AX, lw=0.6)
    cols = [(44, "A  Predict"), (65, "B  Generate"), (87, "C  Integrate and deliver")]
    for x, t in cols: ax.text(x, -4.6, t, ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(1, -4.6, "Validation event", ha="left", va="center", fontsize=8, fontweight="bold")
    rows = [(-9.3, "Milton 2024\nHorseshoe Beach",
             ["5-fold CV grouped\nby street segment", "InstructPix2Pix\non pre/post pairs", "40 street segments\nvs FEMA flood zones"]),
            (-15.0, "Ian 2022\nLee County",
             ["Cross-event\nreplication", "not evaluated", "166 spatial blocks\nvs FEMA flood zones"])]
    for y, lab, cells in rows:
        ax.text(1, y, lab, ha="left", va="center", fontsize=7.6, linespacing=1.2)
        for (x, _), c in zip(cols, cells):
            ax.text(x, y, c, ha="center", va="center", fontsize=7.6, linespacing=1.2, color=K if c != "not evaluated" else GRAY)
    ax.plot([1, 99], [-12.2, -12.2], color=GRID, lw=0.6)
    save2(fig, "fig2_framework")

# ================================================================== Fig 4 cross-event (Milton + Ian only)
def fig_crossevent():
    ev = [("Milton 2024", 0.597, (0.524, 0.670), 0.646, 92.5), ("Ian 2022", 0.569, (0.443, 0.673), 0.650, 87.5)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.95))
    ys = np.arange(len(ev))[::-1]
    for y, (lab, pre, ci, post, rec) in zip(ys, ev):
        ax.plot([pre, post], [y, y], color=LGRAY, lw=2, zorder=1)
        ax.errorbar(pre, y, xerr=[[pre - ci[0]], [ci[1] - pre]], fmt="none", ecolor=BLUE, elinewidth=0.8, capsize=2, zorder=2)
        ax.scatter(pre, y, s=36, color=BLUE, zorder=3, linewidths=0); ax.scatter(post, y, s=36, color=K, zorder=3, linewidths=0)
        ax.text(0.715, y, f"{rec:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.text(0.715, len(ev) - 0.45, "Recovery", fontsize=8, fontweight="bold", ha="left")
    ax.set_yticks(ys); ax.set_yticklabels([e[0] for e in ev]); clean_y(ax)
    ax.set_xlim(0.40, 0.70); ax.set_xticks([0.4, 0.5, 0.6, 0.7]); ax.set_ylim(-0.6, len(ev) - 0.2); ax.set_xlabel("Macro-F1"); vgrid(ax)
    ax.set_title("(a) AlphaEarth vs post-disaster image", pad=12)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=BLUE, label="Pre-event (AlphaEarth)"),
                       Line2D([], [], marker="o", ls="", ms=5, color=K, label="Post-disaster")],
              loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=2, handletextpad=0.1)
    sub = [("Oracle", 100, K), ("Hazard + AlphaEarth", 93.2, BLUE), ("All pre-event", 90.1, BLUE), ("AlphaEarth", 89.4, BLUE), ("Mapillary image", 86.3, GRAY)]
    ys2 = np.arange(len(sub))[::-1]
    for y, (lab, a, c) in zip(ys2, sub):
        ax2.barh(y, a, color=c, height=0.58); ax2.text(a + 0.4, y, f"{a:.0f}%" if a == 100 else f"{a:.1f}%", va="center", fontsize=8)
    ax2.set_yticks(ys2); ax2.set_yticklabels([s[0] for s in sub]); clean_y(ax2)
    ax2.set_xlim(80, 104); ax2.set_xticks([80, 90, 100]); ax2.set_xticklabels(["80%", "90%", "100%"]); ax2.set_xlabel("Share of oracle macro-F1"); vgrid(ax2)
    ax2.set_title("(b) Ian: 886 samples with pre-event images", pad=12)
    save2(fig, "fig4_ian_replication")

# ================================================================== Fig 6 segment maps with explicit FEMA key
def fig_segments():
    seg = pd.read_csv(f"{FB}/segment_table_v6.csv").set_index("nearest_street_segment_id"); sg = seg.copy(); sg.index = sg.index.astype(str)
    rd = roads.copy(); idcol = next(c for c in rd.columns if rd[c].astype(str).isin(sg.index).sum() > 10); rd["sid"] = rd[idcol].astype(str)
    cm_sev = LinearSegmentedColormap.from_list("sev", SEV); cm_g = LinearSegmentedColormap.from_list("g", ["#bdbdbd", "#262626"])
    rho = lambda v: spearmanr(v, seg.obs)[0]
    panels = [("obs", "(a) Observed damage", cm_sev, Normalize(0, 2), None),
              ("pred", "(b) Pre-event model (Stage C)", cm_sev, Normalize(0, 2), rho(seg.pred)),
              ("elev", "(c) Low-elevation heuristic", cm_g, Normalize(-seg.elev.max(), -seg.elev.min()), rho(-seg.elev)),
              ("tier", "(d) FEMA flood zone (AE → VE)", cm_g, Normalize(2, 3), rho(seg.tier))]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.55)); axs = axs.ravel()
    for ax, (col, title, cmap, norm, r) in zip(axs, panels):
        basemap(ax, road_color="#e4e4e4", road_lw=1.0)
        v = -sg[col] if col == "elev" else sg[col]
        m = rd[rd.sid.isin(sg.index)].copy(); m["v"] = m.sid.map(v)
        m.plot(ax=ax, color=[cmap(norm(x)) for x in m.v], lw=3.6, zorder=4)
        ax.set_title(title)
        if r is not None: ax.text(0.98, 0.95, f"ρ = {r:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=9, fontweight="bold")
    for row, (cmap, lo, hi) in enumerate([(cm_sev, "Mild", "Severe"), (cm_g, "Rated lower hazard", "Rated higher hazard")]):
        cax = fig.add_axes([0.37, 0.505 - row * 0.468, 0.28, 0.012])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1)), cax=cax, orientation="horizontal")
        cb.set_ticks([0, 1]); cb.set_ticklabels([lo, hi]); cb.ax.tick_params(labelsize=7.8, length=0, pad=2); cb.outline.set_visible(False)
    plt.subplots_adjust(wspace=0.03, hspace=0.32, bottom=0.07)
    save2(fig, "fig6_segment_maps")

def fig_unchanged():
    v1.fig3(); v1.fig5(); v1.fig6()
    rename("fig6_generation", "fig5_generation")
    rename("fig5_fema", "fig7_fema")

if __name__ == "__main__":
    jobs = {"fig1": fig1, "fig2": fig2, "fig4": fig_crossevent, "fig6": fig_segments, "rest": fig_unchanged}
    for k in (sys.argv[1:] or list(jobs)): jobs[k]()
