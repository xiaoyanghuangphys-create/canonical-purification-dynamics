"""Plot measured global root errors for the native, short-time tensor tier."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot():
    root=Path(__file__).parent
    with (root/"results"/"tensor_summary.csv").open() as f:rows=list(csv.DictReader(f))
    with (root/"results"/"tensor_observations.csv").open() as f:obs=list(csv.DictReader(f))
    styles={"S-PCG":("#145a8d","o"),"S-II-P":("#b55222","s")}
    fig,axes=plt.subplots(1,3,figsize=(10.9,3.55),layout="constrained")
    ax,rate,spin=axes
    for arm,(color,m) in styles.items():
        matches=[r for r in rows if r["model"]=="swssb" and r["arm"]==arm and r["chi"]=="2"
                 and r["adaptive"]=="True" and r["completed"]=="True" and r["target"]=="0.01"
                 and r["guard"]=="with_suffix_interval" and int(r["n"]) in (16,24,32)]
        for r in matches:
            n=int(r["n"])
            offset=-.35 if arm=="S-PCG" else .35
            lo,hi=float(r["end_lower"]),float(r["end_upper"])
            ax.vlines(n+offset,lo,hi,color=color,linewidth=2)
            ax.plot([n+offset]*2,[lo,hi],"_",color=color)
            if r["end_population"]:
                ax.scatter(n+offset,float(r["end_population"]),s=22,marker=m,color=color,zorder=3)
        rates=sorted([r for r in rows if r["model"]=="swssb" and r["arm"]==arm and r["adaptive"]=="False"
                      and r["target"]=="0.01" and r["n"]=="16"],key=lambda r:float(r["alpha"]))
        rate.plot([float(r["alpha"]) for r in rates],[float(r["end_population"]) for r in rates],
                  color=color,marker=m,markerfacecolor="none",markersize=8 if arm=="S-PCG" else 5,label=arm)
        sample=next(r for r in rows if r["model"]=="s120" and r["n"]=="4" and r["arm"]==arm and "_refresh" not in r["case"])
        points=[o for o in obs if o["case"]==sample["case"] and float(o["cp_upper"])>0]
        spin.plot([1e3*float(r["time"]) for r in points],[float(r["cp_upper"]) for r in points],
                  color=color,marker=m,markerfacecolor="none",markersize=7 if arm=="S-PCG" else 4)
        if sample["completed"]=="False":spin.scatter(1e3*float(sample["attained"]),float(sample["end_upper"]),
                                                     color=color,marker="x",s=60,zorder=4)
    ax.set(yscale="log",xticks=[16,24,32],xlabel="Ring size $N$",ylabel="Global CP error",
           title="SWSSB, $t=0.01$, $\\alpha=0.44$")
    rate.set(yscale="log",xlabel="Scramble rate $\\alpha$",title="SWSSB, $N=16$, $t=0.01$")
    rate.legend(frameon=False,fontsize=9)
    spin.set(yscale="log",xlabel="Physical time $t$ ($10^{-3}$)",title="S120, $N=4$, fixed seed guard")
    spin.axvline(1.4,color=".5",ls=":",lw=1)
    spin.annotate("requested",(1.4,.05),xycoords=("data","axes fraction"),xytext=(-3,0),
                  textcoords="offset points",ha="right",fontsize=8,color=".4")
    for a in axes:a.grid(True,which="major",alpha=.2,linewidth=.5)
    (root/"figures").mkdir(exist_ok=True)
    fig.savefig(root/"figures"/"tensor_paths.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":plot()
