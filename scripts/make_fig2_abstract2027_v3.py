"""Figure 2 (v3): predict-generate-integrate framework with GeoAI model names, no hurricane icons.
Adapted from PrepStreet scripts/make_method_figure.py (vector line icons, black text).
Usage: python make_fig2_v3.py <out_stem>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Arc
from matplotlib.lines import Line2D

OUT = sys.argv[1]
K = "#000000"; IC = "#333333"; PANEL = "#efefef"
plt.rcParams.update({"font.family": "Arial", "text.color": K, "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.5, 4.3)); ax = fig.add_axes([0, 0, 1, 1])
W, H = 100, 66.0; ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

def rbox(x, y, w, h, fc="white", ec=K, lw=0.8, ls="-", r=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def txt(x, y, s, size=7.6, bold=False, ha="left", va="center", z=5, **kw):
    ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va=va, zorder=z, linespacing=1.15, **kw)
def arrow(pts, ls="-", lw=0.9):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=K, lw=lw, ls=ls, zorder=3))
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=K, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=3))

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

TOP = H - 1.0
# ---------------- column 1: multimodal pre-event inputs ----------------
txt(0.5, TOP - 1.2, "Multimodal pre-event inputs", 8.6, bold=True)
inputs = [(icon_camera, "Pre-disaster street view", "DINOv2 ViT-g features"),
          (icon_satellite, "AlphaEarth embedding", "10-m geospatial foundation model"),
          (icon_cyclone, "NHC hurricane forecasts", "track, wind radii, surge rasters"),
          (icon_layers, "Geospatial context", "NSI, elevation, NLCD, OSM")]
BH = 9.0; ys = [TOP - 4.0 - BH - k * (BH + 1.5) for k in range(4)]
for (ic, t1, t2), y in zip(inputs, ys):
    rbox(0.5, y, 30, BH); ic(4.6, y + BH/2, 5.0)
    txt(9.0, y + BH/2 + 1.6, t1, 7.6, bold=True); txt(9.0, y + BH/2 - 1.8, t2, 6.9)
y_sup = ys[-1] - 1.5 - 9.5
rbox(0.5, y_sup, 30, 9.5, ls=(0, (3, 2)), lw=0.8)
txt(15.5, y_sup + 6.8, "Training-only supervision", 7.6, bold=True, ha="center")
txt(15.5, y_sup + 3.0, "post-disaster street view,\nhuman severity labels", 6.9, ha="center")

# bracket inputs -> A
xb = 32.0; ymid = (ys[0] + ys[-1] + BH) / 2
ax.add_line(Line2D([xb, xb], [ys[-1] + BH/2, ys[0] + BH/2], color=K, lw=0.9, zorder=3))
for y in ys: ax.add_line(Line2D([30.5, xb], [y + BH/2, y + BH/2], color=K, lw=0.9, zorder=3))
arrow([(xb, ymid), (34.5, ymid)])
arrow([(30.5, y_sup + 4.75), (34.5, y_sup + 4.75)], ls=(0, (3, 2)), lw=0.8)

# ---------------- column 2: Stage A ----------------
AX0, AX1 = 34.5, 58.0; PB = y_sup
rbox(AX0, PB, AX1 - AX0, TOP - PB, fc=PANEL, ec="none", r=1.4, z=1)
txt(AX0 + 1.2, TOP - 2.5, "A  Predict", 8.6, bold=True)
ix0, iw = AX0 + 1.5, AX1 - AX0 - 3.0
b1y, b1h = TOP - 5.5 - 10.5, 10.5
rbox(ix0, b1y, iw, b1h); txt(ix0 + iw/2, b1y + b1h - 2.6, "Random-forest classifier", 7.6, bold=True, ha="center")
txt(ix0 + iw/2, b1y + 3.6, "four pre-event feature families;\npermutation importance", 6.6, ha="center")
b2y, b2h = b1y - 4.5 - 12.0, 12.0
rbox(ix0, b2y, iw, b2h); txt(ix0 + iw/2, b2y + b2h - 2.6, "Leakage-audited CV", 7.6, bold=True, ha="center")
txt(ix0 + iw/2, b2y + 4.4, "forecast-only features;\nfolds grouped by street\nsegment or spatial block", 6.6, ha="center")
b3y, b3h = b2y - 4.5 - 11.0, 11.0
rbox(ix0, b3y, iw, b3h); txt(ix0 + iw/2, b3y + b3h - 2.6, "Severity probabilities", 7.6, bold=True, ha="center")
txt(ix0 + iw/2, b3y + 4.0, "Mild / Moderate / Severe\nper street-view location", 6.9, ha="center")
arrow([(ix0 + iw/2, b1y), (ix0 + iw/2, b2y + b2h)]); arrow([(ix0 + iw/2, b2y), (ix0 + iw/2, b3y + b3h)])
txt(ix0 + iw/2, PB + 2.4, "Benchmark: model that sees the\npost-disaster image (oracle)", 6.6, ha="center")

# ---------------- column 3: Stage B and Stage C ----------------
CX0, CX1 = 62.5, 99.5; gap = 2.5; ph = (TOP - PB - gap) / 2
def stage(y0, h, title, mid_t, mid_d, out_t, out_icon, note):
    rbox(CX0, y0, CX1 - CX0, h, fc=PANEL, ec="none", r=1.4, z=1)
    txt(CX0 + 1.2, y0 + h - 2.5, title, 8.6, bold=True)
    by, bh = y0 + 7.0, h - 12.5
    rbox(CX0 + 1.5, by, 17.0, bh); txt(CX0 + 10.0, by + bh - 2.8, mid_t, 7.6, bold=True, ha="center"); txt(CX0 + 10.0, by + bh/2 - 2.2, mid_d, 6.6, ha="center")
    arrow([(CX0 + 18.5, by + bh/2), (CX0 + 20.5, by + bh/2)])
    rbox(CX0 + 20.5, by, 16.0, bh); out_icon(CX0 + 28.5, by + bh - 3.8, 4.4); txt(CX0 + 28.5, by + 3.8, out_t, 7.0, bold=True, ha="center")
    txt(CX0 + 1.5, y0 + 3.4, note, 6.6)
    return by + bh/2
yB = stage(TOP - ph, ph, "B  Generate", "InstructPix2Pix", "diffusion model tuned\non Milton pre/post pairs;\nseverity from Stage A",
           "Post-storm scenario\nof the same street", icon_house, "Place fidelity (SSIM, LPIPS) and severity\nconsistency by an independent probe")
yC = stage(PB, ph, "C  Integrate", "Expected severity", "mean over samples of\neach segment or block\n(Equation 1)",
           "Risk map, inspection\nranking, scenarios", icon_map, "Benchmarked against FEMA flood zones\n(Spearman ρ with observed damage)")
xs = 60.25
ax.add_line(Line2D([AX1 - 1.5, xs], [b3y + b3h/2, b3y + b3h/2], color=K, lw=0.9, zorder=3))
ax.add_line(Line2D([xs, xs], [yC, yB], color=K, lw=0.9, zorder=3))
arrow([(xs, yB), (CX0 + 1.5, yB)]); arrow([(xs, yC), (CX0 + 1.5, yC)])
# B scenarios -> C deliverable (dashed)
arrow([(CX0 + 28.5, TOP - ph + 7.0), (CX0 + 28.5, PB + ph - 5.5)], ls=(0, (3, 2)), lw=0.8)

# ---------------- bottom band: case studies ----------------
rbox(0.5, 0.5, 99.0, PB - 2.0, fc="white", ec=K, lw=0.8)
yb = (PB - 2.0) / 2 + 0.5
txt(2.0, yb, "Case studies", 7.6, bold=True)
txt(20.0, yb, "Hurricane Milton 2024, Horseshoe Beach: Stages A, B, C", 6.9)
txt(60.0, yb, "Hurricane Ian 2022, Lee County: Stages A, C", 6.9)
for ext in ("png", "pdf"): fig.savefig(f"{OUT}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.03)
print("saved", OUT)
