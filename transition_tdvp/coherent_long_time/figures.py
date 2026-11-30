"""Figures of measured spatial export errors and sufficient long-time windows."""

import csv
import json
from fractions import Fraction
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT = ROOT / "results"


def csvrows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def records(name):
    return [
        json.loads(z)
        for z in (OUT / "pump" / (name + ".jsonl")).read_text().splitlines()
    ]


def main():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.0), constrained_layout=True)
    exports = records("schmidt") + records("extended")
    for cap, color in (
        (32, "#48779b"),
        (64, "#9062a6"),
        (128, "#397952"),
        (256, "#c4773a"),
    ):
        data = sorted(
            [
                x
                for x in exports
                if x["t"] == 8.0 and x["cap"] == cap and "signed_export_upper" in x
            ],
            key=lambda x: x["n"],
        )
        if data:
            ax[0].semilogy(
                [r["n"] for r in data],
                [max(1e-14, r["signed_export_upper"]) for r in data],
                marker="o",
                color=color,
                label=f"bond {cap}",
            )
    ax[0].axhline(0.0001, c="#777", ls=":", label="target 0.0001")
    ax[0].set(
        title="Pump spatial exports, t = 8",
        xlabel="physical sites",
        ylabel="signed-root error upper bound",
    )
    windows = csvrows("late_windows.csv")
    for j, color, label in (
        (0, "#858585", "stationary root"),
        (1, "#b16733", "linear, bond 4"),
        (3, "#30618a", "cubic, bond 26"),
    ):
        z = [
            v for v in windows if int(v["degree"]) == j and float(v["target"]) == 0.0001
        ]
        ax[1].semilogx(
            [int(v["n"]) for v in z],
            [float(v["first_passing_grid_time"]) for v in z],
            "-o",
            ms=3,
            color=color,
            label=label,
        )
    ax[1].set(
        title="S120 all-future guarantee",
        xlabel="physical sites",
        ylabel="sufficient time for error ≤ 0.0001",
    )
    samples = csvrows("moment_paths.csv")
    for t, color in ((2.0, "#30618a"), (1.5, "#b16733")):
        z = sorted(
            (
                r
                for r in samples
                if float(Fraction(r["time"])) == t and "adaptive" in r["file"]
            ),
            key=lambda z: int(z["n"]),
        )
        if not z:
            continue
        ns = [int(r["n"]) for r in z]
        ax[2].loglog(
            ns,
            [float(r["signed_upper"]) for r in z],
            "o-",
            c=color,
            label=f"stored root, t={t:g}",
        )
        ax[2].loglog(
            ns,
            [float(r["stationary_lower"]) for r in z],
            "^--",
            c=color,
            label=f"stationary lower, t={t:g}",
        )
    ax[2].set(
        title="S120 away from equilibrium",
        xlabel="physical sites",
        ylabel="certified signed-root distance",
    )
    for a in ax:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.savefig(OUT / "coherent_scaling.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
