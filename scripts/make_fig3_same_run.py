"""Fig. 3 redrawn from one run (full stack with 10 m AlphaEarth), with debris added to panel b.

Values are from docs/experiments_v2_results.md, section "10 m AlphaEarth: remaining tracks".
The log gives no fold SD for the street-view family and reports the context and hazard
families only as approximately zero, so those bars carry no error bars.
Run from the repository root: python scripts/make_fig3_same_run.py
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT="paper/figures/manuscript_v8"; os.makedirs(OUT,exist_ok=True)
K="#000000"; AX="#4d4d4d"; GRID="#e9e9e9"; BLUE="#1f5f99"; GRAY="#8f8f8f"; LGRAY="#cfcfcf"; W=6.5
plt.rcParams.update({"font.family":"Arial","font.size":8.5,"axes.titlesize":9,"axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":6,"axes.labelsize":8.5,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"text.color":K,"axes.labelcolor":K,"axes.titlecolor":K,"xtick.labelcolor":K,"ytick.labelcolor":K,"xtick.color":AX,"ytick.color":AX,"axes.edgecolor":AX,"axes.linewidth":0.6,"xtick.major.size":3,"ytick.major.size":0,"xtick.major.width":0.6,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42})
def vgrid(ax): ax.grid(axis="x",color=GRID,lw=0.6); ax.set_axisbelow(True)
def clean_y(ax): ax.spines["left"].set_visible(False); ax.tick_params(axis="y",length=0)
fam=[("Street view (DINOv2)",0.130,0,K,"0.130"),("AlphaEarth (10 m)",0.046,0.025,BLUE,"0.046"),("AlphaEarth (320 m)",0.012,0,GRAY,"0.012"),("Context and hazard",0.0,0,GRAY,"≈ 0")]
fig,(ax,ax2)=plt.subplots(1,2,figsize=(W,2.4),gridspec_kw=dict(width_ratios=[1,1],wspace=0.62))
ys=np.arange(len(fam))[::-1]
for y,(lab,v,sd,c,t) in zip(ys,fam):
    ax.barh(y,v,height=0.56,color=c)
    if sd: ax.errorbar(v,y,xerr=sd,fmt="none",ecolor=K,elinewidth=0.7,capsize=2)
    ax.text(v+sd+0.008,y,t,va="center",fontsize=7.8)
ax.set_yticks(ys); ax.set_yticklabels([f[0] for f in fam]); clean_y(ax); ax.axvline(0,color=AX,lw=0.6)
ax.set_xlim(-0.02,0.24); ax.set_xticks([0,0.1,0.2]); ax.set_xlabel("Drop in macro-F1 when permuted"); vgrid(ax); ax.set_title("(a) Feature importance, one model")
cats=[("Fallen trees",0.604,0.623),("Structural damage",0.556,0.613),("Debris",0.541,0.571),("Power lines",0.506,0.489)]
ys2=np.arange(len(cats))[::-1]
for y,(lab,sv,ae) in zip(ys2,cats):
    ax2.plot([sv,ae],[y,y],color=LGRAY,lw=2,zorder=1); ax2.scatter(sv,y,s=34,color=K,zorder=3,linewidths=0); ax2.scatter(ae,y,s=34,color=BLUE,zorder=3,linewidths=0)
ax2.axvline(0.5,color=AX,lw=0.7,ls=(0,(3,2))); ax2.set_yticks(ys2); ax2.set_yticklabels([c[0] for c in cats]); clean_y(ax2)
ax2.set_xlim(0.47,0.65); ax2.set_xticks([0.5,0.55,0.6,0.65]); ax2.set_ylim(-0.6,len(cats)-0.2); ax2.set_xlabel("ROC-AUC"); vgrid(ax2); ax2.set_title("(b) Damage types by viewpoint")
ax2.legend(handles=[Line2D([],[],marker="o",ls="",ms=5,color=K,label="Street view"),Line2D([],[],marker="o",ls="",ms=5,color=BLUE,label="AlphaEarth")],loc="lower right",handletextpad=0.1,borderaxespad=0.1)
for ext in ("png","pdf"): fig.savefig(f"{OUT}/fig3_importance.{ext}",dpi=400,bbox_inches="tight",pad_inches=0.04)
