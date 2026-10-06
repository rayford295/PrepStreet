"""Methodology figure (manuscript Fig. 2).

Usage: python scripts/make_method_figure.py <output-stem>
Layout: pre-event inputs -> A predict -> {B generate, C aggregate}, a training-only supervision box,
and an external-validation band. All text black; line icons are drawn as vectors.
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Arc
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig2_method"
K = "#000000"; IC = "#333333"; PANEL = "#efefef"; BLUE = "#1f5f99"
plt.rcParams.update({"font.family": "Arial", "text.color": K, "pdf.fonttype": 42})

fig = plt.figure(figsize=(6.5, 4.6)); ax = fig.add_axes([0, 0, 1, 1])
W, H = 100, 70.8; ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

def rbox(x, y, w, h, fc="white", ec=K, lw=0.8, ls="-", r=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def txt(x, y, s, size=7.6, bold=False, ha="left", va="center", z=5, **kw):
    ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va=va, zorder=z, linespacing=1.15, **kw)
def arrow(pts, ls="-", lw=0.9):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=K, lw=lw, ls=ls, zorder=3))
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=K, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=3))

# ---------------- line icons (cx, cy = centre, s = size) ----------------
LW = 0.9
def icon_camera(cx, cy, s=4.2):
    ax.add_patch(FancyBboxPatch((cx - s/2, cy - s*0.32), s, s*0.62, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=IC, lw=LW, zorder=6))
    ax.add_patch(Rectangle((cx - s*0.18, cy + s*0.30), s*0.36, s*0.14, fc="white", ec=IC, lw=LW, zorder=6))
    ax.add_patch(Circle((cx, cy - 0.01*s), s*0.2, fc="white", ec=IC, lw=LW, zorder=7)); ax.add_patch(Circle((cx, cy), s*0.07, fc=IC, ec=IC, zorder=7))
def icon_satellite(cx, cy, s=5.0):
    ax.add_patch(Rectangle((cx - s*0.14, cy - s*0.14), s*0.28, s*0.28, fc=IC, ec=IC, lw=LW, zorder=6))
    for sgn in (-1, 1):
        x0 = cx + sgn*s*0.2 - (s*0.32 if sgn < 0 else 0)
        ax.add_patch(Rectangle((x0, cy - s*0.16), s*0.32, s*0.32, fc="white", ec=IC, lw=LW, zorder=6))
        ax.add_line(Line2D([x0 + s*0.16]*2, [cy - s*0.16, cy + s*0.16], color=IC, lw=0.6, zorder=7))
        ax.add_line(Line2D([cx + sgn*s*0.14, cx + sgn*s*0.2], [cy, cy], color=IC, lw=LW, zorder=6))
    for r in (0.30, 0.42): ax.add_patch(Arc((cx, cy - s*0.12), s*r, s*r, theta1=230, theta2=310, color=IC, lw=0.7, zorder=6))
def icon_cyclone(cx, cy, s=4.2):
    x0, y0 = cx - s*0.42, cy - s*0.30; x1, y1 = cx + s*0.42, cy + s*0.22
    ax.add_patch(Polygon([(x0, y0), (x1, y1 + s*0.2), (x1, y1 - s*0.2)], closed=True, fc="#e6e6e6", ec=IC, lw=0.7, zorder=6))
    t = np.linspace(0, 1, 5); ax.add_line(Line2D(x0 + (x1 - x0)*t, y0 + (y1 - y0)*t, color=IC, lw=LW, zorder=7))
    ax.scatter(x0 + (x1 - x0)*t, y0 + (y1 - y0)*t, s=6, color=IC, zorder=8)
def icon_layers(cx, cy, s=4.2):
    for k, dy in enumerate((-0.24, 0.0, 0.24)):
        yc = cy + dy*s; w, h = s*0.46, s*0.16
        ax.add_patch(Polygon([(cx - w, yc), (cx, yc + h), (cx + w, yc), (cx, yc - h)], closed=True, fc="white", ec=IC, lw=LW, zorder=6 + k))
def icon_house(cx, cy, s=4.2):
    b = cy - s*0.36; w = s*0.32
    ax.add_patch(Polygon([(cx - w, b), (cx - w, cy + s*0.05), (cx, cy + s*0.36), (cx + w, cy + s*0.05), (cx + w, b)], closed=True, fc="white", ec=IC, lw=LW, zorder=6))
    ax.add_line(Line2D([cx + s*0.06, cx - s*0.04, cx + s*0.08, cx - s*0.02], [cy + s*0.2, cy + s*0.02, cy - s*0.12, cy - s*0.32], color=IC, lw=0.9, zorder=7))
    ax.add_line(Line2D([cx - s*0.46, cx + s*0.46], [b, b], color=IC, lw=LW, zorder=7))
def icon_map(cx, cy, s=4.2):
    w, h = s*0.44, s*0.30; xs = [cx - w, cx - w/3, cx + w/3, cx + w]
    ax.add_patch(Polygon([(xs[0], cy - h), (xs[1], cy - h + 0.4), (xs[2], cy - h), (xs[3], cy - h + 0.4), (xs[3], cy + h + 0.4), (xs[2], cy + h), (xs[1], cy + h + 0.4), (xs[0], cy + h)], closed=True, fc="white", ec=IC, lw=LW, zorder=6))
    for x in xs[1:3]: ax.add_line(Line2D([x, x], [cy - h + 0.2, cy + h + 0.2], color=IC, lw=0.6, zorder=7))
    px, py = cx + s*0.06, cy + s*0.04
    ax.add_patch(Polygon([(px - s*0.11, py + s*0.06), (px, py - s*0.2), (px + s*0.11, py + s*0.06)], closed=True, fc=IC, ec=IC, zorder=8))
    ax.add_patch(Circle((px, py + s*0.1), s*0.12, fc=IC, ec=IC, zorder=8)); ax.add_patch(Circle((px, py + s*0.1), s*0.045, fc="white", ec="white", zorder=9))

# ---------------- column 1: inputs ----------------
txt(0.5, 69.2, "Pre-event inputs", 8.6, bold=True)
inputs = [(icon_camera, "Pre-disaster street view", "DINOv2 features, 1,536-d"),
          (icon_satellite, "AlphaEarth embedding", "10-m point + 30-m radius, 128-d"),
          (icon_cyclone, "NHC hazard forecasts", "track, wind radii, surge"),
          (icon_layers, "Geospatial context", "NSI, elevation, NLCD, OSM")]
ys = [58.5, 48.0, 37.5, 27.0]; BH = 9.0
for (ic, t1, t2), y in zip(inputs, ys):
    rbox(0.5, y, 30, BH); ic(4.6, y + BH/2, 5.0)
    txt(9.0, y + BH/2 + 1.6, t1, 7.6, bold=True); txt(9.0, y + BH/2 - 1.8, t2, 6.9)
rbox(0.5, 13.5, 30, 10.5, ls=(0, (3, 2)), lw=0.8)
txt(15.5, 21.3, "Training-only supervision", 7.6, bold=True, ha="center")
txt(15.5, 16.9, "post-disaster images,\nseverity labels, scene text", 6.9, ha="center")

# bracket inputs -> A
xb = 32.0
ax.add_line(Line2D([xb, xb], [ys[-1] + BH/2, ys[0] + BH/2], color=K, lw=0.9, zorder=3))
for y in ys: ax.add_line(Line2D([30.5, xb], [y + BH/2, y + BH/2], color=K, lw=0.9, zorder=3))
arrow([(xb, 46.0), (34.5, 46.0)])
arrow([(30.5, 18.75), (34.5, 18.75)], ls=(0, (3, 2)), lw=0.8)

# ---------------- column 2: Stage A ----------------
AX0, AX1 = 34.5, 58.0
rbox(AX0, 13.5, AX1 - AX0, 57.0, fc=PANEL, ec="none", r=1.4, z=1)
txt(AX0 + 1.2, 68.0, "A  Predict", 8.6, bold=True); txt(AX1 - 1.2, 68.0, "RQ1, RQ2", 7.2, ha="right")
ix0, iw = AX0 + 1.5, AX1 - AX0 - 3.0
rbox(ix0, 54.5, iw, 10); txt(ix0 + iw/2, 61.6, "Classifier", 7.6, bold=True, ha="center"); txt(ix0 + iw/2, 57.3, "random forest,\nlogistic regression", 6.9, ha="center")
rbox(ix0, 38.0, iw, 12); txt(ix0 + iw/2, 46.8, "Spatial validation", 7.6, bold=True, ha="center")
txt(ix0 + iw/2, 41.6, "5-fold CV grouped by\n45 street segments;\nleakage filter", 6.9, ha="center")
rbox(ix0, 20.5, iw, 13); txt(ix0 + iw/2, 30.3, "Severity probabilities", 7.6, bold=True, ha="center")
txt(ix0 + iw/2, 25.0, "Mild / Moderate / Severe;\n7 damage types;\n4 semantic scores", 6.9, ha="center")
arrow([(ix0 + iw/2, 54.5), (ix0 + iw/2, 50.0)]); arrow([(ix0 + iw/2, 38.0), (ix0 + iw/2, 33.5)])

# ---------------- column 3: Stage B and Stage C ----------------
CX0, CX1 = 62.5, 99.5
def stage(y0, h, title, rq, mid_t, mid_d, out_t, out_icon, note):
    rbox(CX0, y0, CX1 - CX0, h, fc=PANEL, ec="none", r=1.4, z=1)
    txt(CX0 + 1.2, y0 + h - 2.5, title, 8.6, bold=True); txt(CX1 - 1.2, y0 + h - 2.5, rq, 7.2, ha="right")
    by, bh = y0 + 7.3, 13.0
    rbox(CX0 + 1.5, by, 16.0, bh); txt(CX0 + 9.5, by + bh/2 + 2.6, mid_t, 7.6, bold=True, ha="center"); txt(CX0 + 9.5, by + bh/2 - 2.1, mid_d, 6.9, ha="center")
    arrow([(CX0 + 17.5, by + bh/2), (CX0 + 19.8, by + bh/2)])
    rbox(CX0 + 19.8, by, 16.7, bh); out_icon(CX0 + 28.15, by + bh - 3.6, 4.4); txt(CX0 + 28.15, by + 3.6, out_t, 7.2, bold=True, ha="center")
    txt(CX0 + 1.5, y0 + 3.6, note, 6.9)
    return by + bh/2
yB = stage(43.0, 27.5, "B  Generate", "RQ3", "InstructPix2Pix", "fine-tuned on\npre/post pairs;\ninstruction from A",
           "Post-storm image\nof the same street", icon_house, "Evaluated by place fidelity (SSIM, LPIPS)\nand independent severity probes")
yC = stage(13.5, 27.5, "C  Aggregate", "RQ3", "Segment risk", "mean expected\nseverity per street\nsegment (Eq. 3)",
           "Risk map and\ninspection ranking", icon_map, "Benchmarked against FEMA flood zones\nand terrain heuristics (Spearman ρ)")
# A output -> B and C
xs = 60.25
ax.add_line(Line2D([AX1 - 1.5, xs], [27.0, 27.0], color=K, lw=0.9, zorder=3))
ax.add_line(Line2D([xs, xs], [yC, yB], color=K, lw=0.9, zorder=3))
arrow([(xs, yB), (CX0 + 1.5, yB)]); arrow([(xs, yC), (CX0 + 1.5, yC)])

# ---------------- bottom band: external validation ----------------
rbox(0.5, 0.5, 99.0, 10.5, fc="white", ec=K, lw=0.8)
txt(2.0, 7.8, "External validation of Stage A", 7.6, bold=True)
txt(2.0, 3.5, "Recovery ratio  R = F1(pre-event) / F1(post-disaster)", 6.9)
txt(48.0, 7.8, "Hurricane Ian 2022", 7.6, bold=True); txt(48.0, 3.5, "cross-event, 4,078 samples", 6.9)
txt(74.0, 7.8, "Eaton Fire 2025", 7.6, bold=True); txt(74.0, 3.5, "cross-hazard, exploratory", 6.9)
arrow([((AX0 + AX1)/2, 13.5), ((AX0 + AX1)/2, 11.0)])

for ext in ("png", "pdf"): fig.savefig(f"{OUT}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.03)
print("saved", OUT)
