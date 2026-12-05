"""Diagram: why the blade can't face the cut everywhere (reads results_scalpel_tip.npy from reach.py).

Run from the repo root:
  uv run --no-project --with numpy --with matplotlib python rl/analysis/blade_reach/diagram.py
Writes report_figures/blade_reach_diagram.png
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc
GOOD,BAD,INK,INK2,GRID="#0aac23","#dc3c3d","#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.size":11,"text.color":INK,"axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"axes.edgecolor":"#bbbbbb"})
a=np.load(HERE/'results_scalpel_tip.npy'); d=np.load(ROOT/'rl'/'stage_a_path.npz')
S,N=d['surface'],d['normal']
t=np.roll(S,-3,0)-np.roll(S,3,0); t-=(t*N).sum(1,keepdims=True)*N; T=t/np.linalg.norm(t,axis=1,keepdims=True)
ok={int(r[0]) for r in a if not np.isnan(r[2]) and r[1]>0}
idx=np.arange(0,500,5); reach=np.array([i in ok for i in idx])
er=S[idx,:2]/np.linalg.norm(S[idx,:2],axis=1,keepdims=True); tr=(T[idx,:2]*er).sum(1); tz=T[idx,2]
fr,fz=tz*np.sign(tr+1e-9),-np.abs(tr); nr=np.hypot(fr,fz); tilt=np.degrees(np.arctan2(fr/nr,-fz/nr))
fig=plt.figure(figsize=(17,6)); gs=fig.add_gridspec(1,3,width_ratios=[1,1.05,1.25],wspace=0.42)
# 1 top view
ax=fig.add_subplot(gs[0]); P=S*1000
ax.plot(np.r_[P[:,0],P[0,0]],np.r_[P[:,1],P[0,1]],color="#cccccc",lw=2,zorder=1)
ax.scatter(P[idx[reach],0],P[idx[reach],1],s=42,color=GOOD,marker="o",edgecolor="white",lw=1,zorder=3,label="blade can face the cut")
ax.scatter(P[idx[~reach],0],P[idx[~reach],1],s=46,color=BAD,marker="X",edgecolor="white",lw=0.8,zorder=3,label="arm can't reach that pose")
for i in idx[::10]:
    ax.annotate("",xy=(P[i,0]+3.2*T[i,0],P[i,1]+3.2*T[i,1]),xytext=(P[i,0],P[i,1]),arrowprops=dict(arrowstyle="-|>",color=INK2,lw=1.2),zorder=4)
c=P[:,:2].mean(0); ax.annotate("robot base\nis this way",xy=(P[:,0].min()+1,c[1]+21),xytext=(P[:,0].min()+1,c[1]+12),ha="left",va="top",color=INK2,fontsize=9.5,arrowprops=dict(arrowstyle="-|>",color=INK2))
ax.set_aspect("equal"); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.grid(color=GRID,lw=0.8); ax.set_axisbelow(True)
ax.set_ylim(P[:,1].min()-4,c[1]+22)
ax.set_title("1. The incision loop, seen from above\narrows = cut direction",loc="left",fontsize=11.5)
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.13),ncol=1,fontsize=9.5,frameon=False)
# 2 schematic side view
ax=fig.add_subplot(gs[1]); ax.set_xlim(-0.5,10.5); ax.set_ylim(-0.6,8.2); ax.axis("off")
ax.set_title("2. Why: the wrist only tilts forward/back\n(side view of the arm; it can't tilt sideways)",loc="left",fontsize=11.5)
ax.add_patch(plt.Rectangle((-0.2,0),1.4,0.7,color="#bbbbbb")); ax.text(0.5,-0.45,"base",ha="center",color=INK2,fontsize=9.5)
ax.plot([-0.5,10.5],[0,0],color="#bbbbbb",lw=1)
skin=np.linspace(5.2,10.2,30); ax.plot(skin,0.9+0.12*np.sin(skin*1.3),color="#d9a38c",lw=6,solid_capstyle="round"); ax.text(10.2,1.35,"hand",ha="right",color=INK2,fontsize=9.5)
def arm(wrist,tip,color,label,ls="-"):
    ax.plot([0.5,2.6,wrist[0]],[0.7,5.6,wrist[1]],color="#888888",lw=5,solid_capstyle="round",zorder=2)
    ax.plot([wrist[0],tip[0]],[wrist[1],tip[1]],color=color,lw=4,ls=ls,solid_capstyle="round",zorder=3)
    ax.scatter(*wrist,s=60,color="white",edgecolor="#888888",lw=2,zorder=4)
arm((6.0,5.0),(7.6,1.05),GOOD,"")
ax.text(3.2,2.6,"tool leans AWAY\nfrom the robot:\nreachable",color=GOOD,fontsize=10,fontweight="bold",ha="left")
arm((8.6,5.2),(7.2,1.05),BAD,"",ls=(0,(2,1.5)))
ax.text(3.6,7.3,"tool leans BACK toward the robot:\nwrist would bend past its 95° limit",color=BAD,fontsize=10,fontweight="bold")
ax.text(0,-0.05,"",fontsize=1)
ax.text(5.0,-0.55,"Facing the blade along the cut fixes this tilt.\nA human wrist could tilt the scalpel sideways instead.",ha="center",fontsize=9.5,color=INK2,va="top")
# 3 tilt around the loop
ax=fig.add_subplot(gs[2]); s=np.cumsum(np.linalg.norm(np.diff(S,axis=0,prepend=S[-1:]),axis=1))*1000; s-=s[0]
ax.axhspan(-4,42,color="#e8f5ea",zorder=0); ax.text(s[idx][-1],40,"tilts the arm can do (−4° to +42°)",ha="right",va="top",color="#2b6d35",fontsize=9.5)
ax.axhline(0,color="#bbbbbb",lw=1)
ax.scatter(s[idx][reach],tilt[reach],s=36,color=GOOD,marker="o",edgecolor="white",lw=0.8,zorder=3,label="reachable")
ax.scatter(s[idx][~reach],tilt[~reach],s=40,color=BAD,marker="X",edgecolor="white",lw=0.8,zorder=3,label="unreachable")
ax.set_xlabel("distance along the loop (mm)"); ax.set_ylabel("forced tool tilt (°)")
ax.text(-2,-78,"+ leans away from robot   − leans back toward it",fontsize=9.5,color=INK2)
ax.set_ylim(-80,90); ax.grid(axis="y",color=GRID,lw=0.8); ax.set_axisbelow(True)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
ax.legend(loc="upper left",fontsize=9.5,frameon=False,bbox_to_anchor=(0,1.0))
ax.set_title("3. The tilt each point forces, around the loop\n54 of 100 points fall outside what the arm can do",loc="left",fontsize=11.5)
fig.suptitle("Why the blade can't face the cut everywhere (existing scalpel tip, hand where it is now)",x=0.01,ha="left",fontsize=13.5,fontweight="bold",y=1.03)
fig.savefig(ROOT/"report_figures"/"blade_reach_diagram.png",dpi=160,bbox_inches="tight",facecolor="white")
