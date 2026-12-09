"""Manuscript figures revised on 2026-12-09 after co-author review.

Fig. 1: north arrows on all panels, a wider overview so that both tracks cross the
        whole frame, and landfall markers for the two hurricanes.
Fig. 4: single panel; the former panel (b) repeated Table 4.

Run from the repository root:
    python scripts/make_paper_figures_v9.py
Outputs go to paper/figures/manuscript_v9/.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import make_figures_abstract2027_v2 as v2
from make_figures_abstract2027_v2 import *  # noqa: F401,F403  (style, data, helpers)

OUT9 = "paper/figures/manuscript_v9"; os.makedirs(OUT9, exist_ok=True)

def save9(fig, name):
    for ext in ("png", "pdf"): fig.savefig(f"{OUT9}/{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print("saved", name)

def north_frac(ax, x=0.93, y=0.80, dy=0.13):
    """North arrow placed in axes fractions, so it works on any panel extent."""
    ax.annotate("N", xy=(x, y + dy), xytext=(x, y), xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="top", fontsize=7.5, fontweight="bold", zorder=10,
                arrowprops=dict(arrowstyle="-|>", color=K, lw=0.9, shrinkA=0, shrinkB=0))

MILTON_LANDFALL = (-82.55, 27.27)   # near Siesta Key, FL (Beven et al., 2025)
IAN_LANDFALL = (-82.21, 26.66)      # Cayo Costa, FL (Bucci et al., 2023)

def fig1():
    fig = plt.figure(figsize=(W, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.48, 1.08], wspace=0.06)
    ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(WATER)
    states.plot(ax=ax, color=LAND, edgecolor="#c9c9c9", lw=0.4, zorder=1)
    mt = track.sort_values("DTG")
    ax.plot(mt.lon, mt.lat, color=BLUE, lw=1.6, zorder=3, solid_capstyle="round")
    ax.plot(ian_track.LON, ian_track.LAT, color=K, lw=1.6, zorder=3, ls=(0, (4, 1.5)))
    ax.scatter(*MILTON_LANDFALL, marker="o", s=20, facecolor="white", edgecolor=BLUE, linewidths=1.1, zorder=6)
    ax.scatter(*IAN_LANDFALL, marker="o", s=20, facecolor="white", edgecolor=K, linewidths=1.1, zorder=6)
    ax.scatter(*HSB, marker="s", s=22, c=K, zorder=5, linewidths=0)
    ax.scatter(-81.95, 26.58, marker="s", s=22, c=K, zorder=5, linewidths=0)
    ax.text(HSB[0] + 0.3, HSB[1] + 0.4, "b", fontsize=8, fontweight="bold")
    ax.text(-81.95 + 0.4, 26.58 - 0.75, "c", fontsize=8, fontweight="bold")
    ax.set_xlim(-91.5, -78.0); ax.set_ylim(21.6, 31.6); ax.set_aspect(1 / np.cos(np.deg2rad(27.0)))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#bdbdbd"); sp.set_linewidth(0.5)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="Milton 2024 best track"),
                       Line2D([], [], color=K, lw=1.6, ls=(0, (4, 1.5)), label="Ian 2022 best track"),
                       Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=K, mew=1.0, label="Florida landfall"),
                       Line2D([], [], marker="s", ls="", ms=4.5, color=K, label="Study area")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1, handlelength=1.8, fontsize=7, labelspacing=0.2)
    north_frac(ax, x=0.09, y=0.08, dy=0.14)
    ax.set_title("(a) Two hurricanes"); ax.set_anchor("N")
    axb = fig.add_subplot(gs[0, 1]); basemap(axb)
    for s in (0, 1, 2):
        d = pts[pts.y == s]; axb.scatter(d.lon, d.lat, s=1.6, c=SEV[s], linewidths=0, zorder=3 + s)
    scalebar(axb); north_frac(axb, x=0.95, y=0.80)
    axb.set_title("(b) Milton: Horseshoe Beach"); axb.set_anchor("N")
    axb.legend(handles=sev_handles(4.5), loc="upper left", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25, fontsize=7.5)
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
    north_frac(axc, x=0.93, y=0.80)
    axc.set_title("(c) Ian: Lee County"); axc.set_anchor("N")
    save9(fig, "fig1_study_areas")

def fig4():
    ev = [("Milton 2024", 0.597, (0.524, 0.670), 0.646, 92.5), ("Ian 2022", 0.569, (0.443, 0.673), 0.650, 87.5)]
    fig, ax = plt.subplots(figsize=(4.3, 1.9))
    ys = np.arange(len(ev))[::-1]
    for y, (lab, pre, ci, post, rec) in zip(ys, ev):
        ax.plot([pre, post], [y, y], color=LGRAY, lw=2, zorder=1)
        ax.errorbar(pre, y, xerr=[[pre - ci[0]], [ci[1] - pre]], fmt="none", ecolor=BLUE, elinewidth=0.8, capsize=2, zorder=2)
        ax.scatter(pre, y, s=36, color=BLUE, zorder=3, linewidths=0); ax.scatter(post, y, s=36, color=K, zorder=3, linewidths=0)
        ax.text(0.715, y, f"{rec:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.text(0.715, len(ev) - 0.45, "Recovery", fontsize=8, fontweight="bold", ha="left")
    ax.set_yticks(ys); ax.set_yticklabels([e[0] for e in ev]); clean_y(ax)
    ax.set_xlim(0.40, 0.70); ax.set_xticks([0.4, 0.5, 0.6, 0.7]); ax.set_ylim(-0.6, len(ev) - 0.2); ax.set_xlabel("Macro-F1"); vgrid(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=BLUE, label="Pre-event (AlphaEarth)"),
                       Line2D([], [], marker="o", ls="", ms=5, color=K, label="Post-disaster image")],
              loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handletextpad=0.1)
    save9(fig, "fig4_ian_replication")

if __name__ == "__main__":
    fig1(); fig4()
