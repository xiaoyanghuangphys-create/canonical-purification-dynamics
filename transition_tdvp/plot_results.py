"""Reproduce the transition comparison figure from the committed measurements."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).with_name("results")
BLUE, ORANGE, TEAL = "#345e9e", "#ab4e22", "#24766c"


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    ax = axs[0, 0]
    with (HERE/"swssb_stationary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["n"])==16]
    for chi, color in ((4, BLUE), (8, ORANGE)):
        ax.plot([float(r["alpha"]) for r in rows],
                [float(r[f"root_error_lower_bound_chi{chi}"]) for r in rows],
                "o-", color=color, label=rf"$\chi={chi}$", ms=4)
    ax.axvline(.44, lw=1, ls=":", color="0.3", label=r"reported $\alpha_c$")
    ax.set(title="SWSSB stationary roots, 16 spins", xlabel=r"scrambling rate $\alpha$",
           ylabel="Central-cut lower bound on root error")
    ax.legend(frameon=False)
    ax = axs[0, 1]
    rows = [json.loads(s) for s in (HERE/"swssb_size.jsonl").read_text().splitlines()]
    for method, color, marker in (("A",BLUE,"o"),("I",ORANGE,"s"),("II",TEAL,"x")):
        for chi, style in ((4,"--"),(8,"-")):
            a=sorted((r for r in rows if r["method"]==method and r["chi"]==chi),key=lambda r:r["alpha"])
            ax.semilogy([r["alpha"] for r in a],[r["cp_error"] for r in a], ls=style, marker=marker,
                        markerfacecolor="none",ms=7,color=color,label=method if chi==8 else None)
    ax.set(title="SWSSB relaxation, 8 spins at $t=0.5$", xlabel=r"scrambling rate $\alpha$",
           ylabel="Canonical-root error")
    ax.legend(frameon=False,ncol=3,title=r"Dashed $\chi=4$, solid $\chi=8$")
    ax = axs[1, 0]
    rows=[json.loads(s) for s in (HERE/"continuous.jsonl").read_text().splitlines()]
    for name, style in (("fermion","-"),("s120","--")):
        for method,color in (("A",BLUE),("I",ORANGE),("II",TEAL)):
            row=next(r for r in rows if (r["model"],r["method"],r["chi"],r["steps"])==(name,method,16,48))
            ax.loglog([s["time"] for s in row["checkpoints"]],[s["cp_error"] for s in row["checkpoints"]],
                      ls=style,color=color,label=method if name=="fermion" else None)
    ax.set(title="One seed, 4 sites and 48 time steps",xlabel="physical time",ylabel="Canonical-root error")
    ax.legend(frameon=False,ncol=3,title="Solid fermion, dashed S120")
    ax = axs[1, 1]
    with (HERE/"coherent_reference.csv").open() as f:
        data=list(csv.DictReader(f))
    for name,label,color,m in (("fermion","Fermion",BLUE,"o"),("s120","S120",ORANGE,"s")):
        a=sorted((r for r in data if r["model"]==name and float(r["time"])==.1),
                 key=lambda r:int(r["buffer_sites"]))
        ax.loglog([int(r["buffer_sites"]) for r in a],[float(r["value"]) for r in a],
                  marker=m,color=color,ms=4,label=label)
    ax.set(title="Infinite-chain reference at $t=0.1$",xlabel="buffer width (sites)",
           ylabel="Conditional mutual information (nats)")
    ax.legend(frameon=False)
    for ax in axs.flat:
        ax.grid(axis="y", alpha=.18)
    fig.savefig(HERE/"transition_comparison.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
