"""Summarize paired-wall and fixed-x height/speed design comparisons."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/bidirectional_release"
OLD = ROOT / "results/optimal_release"
NAMES = [
    "parabolic",
    "beta5",
    "skew_b3",
    "flat30",
    "twin_b3_r30",
    "shoulder",
    "mixed",
    "waves3_r30",
    "lobes4_r30",
    "nine30",
]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    rows = []
    for name in NAMES:
        for noise in ("clean", "noisy"):
            prior = json.loads((OLD / name / "greedy" / noise / "N6.json").read_text())
            rows.append(
                dict(
                    profile=name,
                    noise=noise,
                    strategy="bottom",
                    N=6,
                    error_percent=100 * prior["inlet_relative_l2"],
                )
            )
            for strategy, n in [(f"paired_N{n}", n) for n in (2, 4, 6, 8, 10, 12)] + [
                ("alternating_N6", 6)
            ]:
                r = json.loads(
                    (OUT / "walls" / name / noise / strategy / "fit.json").read_text()
                )
                rows.append(
                    dict(
                        profile=name,
                        noise=noise,
                        strategy=strategy,
                        N=n,
                        error_percent=100 * r["error"],
                    )
                )
    write_csv(OUT / "wall-errors.csv", rows)
    summary = []
    for noise in ("clean", "noisy"):
        for strategy in (
            "bottom",
            "alternating_N6",
            "paired_N2",
            "paired_N4",
            "paired_N6",
            "paired_N8",
            "paired_N10",
            "paired_N12",
        ):
            values = [
                r["error_percent"]
                for r in rows
                if r["noise"] == noise and r["strategy"] == strategy
            ]
            summary.append(
                dict(
                    noise=noise,
                    strategy=strategy,
                    mean_error=float(np.mean(values)),
                    below5=sum(v < 5 for v in values),
                )
            )
    write_csv(OUT / "wall-summary.csv", summary)
    design = json.loads((OUT / "interior/design.json").read_text())
    interior = []
    for n, pose in enumerate(design["selected"], 1):
        row = dict(N=n, y_over_H=pose["y"], vy_over_Uref=pose["vy"], x_over_L=0.001)
        for noise in ("clean", "noisy"):
            d = json.loads(
                (OUT / "interior/verification" / noise / f"N{n}/fit.json").read_text()
            )
            row[noise + "_error_percent"] = 100 * d["error"]
        interior.append(row)
    write_csv(OUT / "interior-selected.csv", interior)
    controls = []
    for mode in ("clean", "noisy"):
        for n in (1, 3, 5, 6):
            d = json.loads(
                (OUT / "interior/fixed_bottom" / mode / f"N{n}/fit.json").read_text()
            )
            controls.append(dict(noise=mode, N=n, error_percent=100 * d["error"]))
    write_csv(OUT / "interior-fixed-bottom.csv", controls)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    figs = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, noise in zip(axes, ("clean", "noisy")):
        vals = [
            next(
                r["mean_error"]
                for r in summary
                if r["noise"] == noise and r["strategy"] == s
            )
            for s in ("bottom", "alternating_N6", "paired_N12")
        ]
        ax.bar(
            [
                "Bottom\n6 particles",
                "Alternating walls\n6 particles",
                "Paired walls\n12 particles",
            ],
            vals,
            color=["#866099", "#287F92", "#CE8943"],
        )
        ax.set(
            ylabel="Mean inlet error (%)",
            title="Exact" if noise == "clean" else "Noisy",
        )
        for i, v in enumerate(vals):
            ax.text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=10)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Arithmetic means across the same 10 inlet profiles")
    fig.tight_layout()
    figs.append(("wall-comparison", fig))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, noise in zip(axes, ("clean", "noisy")):
        values = [
            next(
                r["mean_error"]
                for r in summary
                if r["noise"] == noise and r["strategy"] == f"paired_N{n}"
            )
            for n in (2, 4, 6, 8, 10, 12)
        ]
        ax.plot((2, 4, 6, 8, 10, 12), values, "o-", color="#217D90")
        ax.set(
            xlabel="Total particles (bottom + top)",
            ylabel="Mean inlet error (%)",
            title=noise,
            xticks=(2, 4, 6, 8, 10, 12),
        )
        ax.grid(alpha=0.2)
    fig.suptitle("Incremental addition of opposite-wall pairs")
    fig.tight_layout()
    figs.append(("paired-counts", fig))

    from fractions import Fraction
    from matplotlib.lines import Line2D

    plan = json.loads((OLD / "design.json").read_text())["selected"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, 6))
    for ax, name in zip(axes, ("beta5", "nine30")):
        for i, (pose, color) in enumerate(zip(plan, colors), 1):
            a = np.genfromtxt(
                OLD / name / "greedy" / f"clean_{i}.csv", delimiter=",", names=True
            )
            b = np.genfromtxt(
                OUT / "walls" / name / f"top_clean_{i}.csv", delimiter=",", names=True
            )
            ax.plot(a["x"] / 5, a["y"], color=color, lw=1.2)
            ax.plot(b["x"] / 5, b["y"], color=color, lw=1.2, ls="--")
            ax.scatter([a["x"][0] / 5], [0], color=color, marker="^", s=24)
            ax.scatter([b["x"][0] / 5], [1], color=color, marker="v", s=24)
        ax.set(
            xlim=(0, 0.09),
            ylim=(-0.03, 1.03),
            xlabel="x/L",
            ylabel="y/H",
            title="Narrow beta" if name == "beta5" else "Nine cycles",
        )
        ax.axhline(0, color="#222", lw=0.7)
        ax.axhline(1, color="#222", lw=0.7)
        ax.grid(alpha=0.2)
    handles = [
        Line2D(
            [],
            [],
            color=c,
            label="x/L=" + str(Fraction(p["x_over_L"]).limit_denominator(1000)),
        )
        for p, c in zip(plan, colors)
    ]
    handles += [
        Line2D([], [], color="#222", label="From bottom"),
        Line2D([], [], color="#222", ls="--", label="From top"),
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=8)
    fig.suptitle("Opposite-wall additions at the same six x locations")
    fig.subplots_adjust(bottom=0.22, top=0.87, wspace=0.25)
    figs.append(("opposite-wall-trajectories", fig))

    scores = json.loads((OUT / "interior/stage1/scores.json").read_text())
    heights = sorted({r["plan"][0]["y"] for r in scores})
    speeds = sorted({r["plan"][0]["vy"] for r in scores})
    matrix = np.full((len(heights), len(speeds)), np.nan)
    for r in scores:
        p = r["plan"][0]
        matrix[heights.index(p["y"]), speeds.index(p["vy"])] = 100 * r["error"]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        cmap="viridis_r",
        vmin=0,
        vmax=max(60, float(np.nanmax(matrix))),
    )
    ax.set_xticks(range(len(speeds)), [str(v) for v in speeds])
    ax.set_yticks(range(len(heights)), [str(y) for y in heights])
    ax.set(
        xlabel="Signed initial transverse speed / Uref",
        ylabel="Release height y/H",
        title="Nine-cycle inlet | x=L/1000 | Single-particle screening error (%)",
    )
    for i in range(len(heights)):
        for j in range(len(speeds)):
            if np.isfinite(matrix[i, j]):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[i, j] > 0.6 * np.nanmax(matrix) else "#222",
                )
    fig.colorbar(image, ax=ax, label="Inlet error (%)")
    fig.tight_layout()
    figs.append(("height-speed-search", fig))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, noise in zip(axes, ("clean", "noisy")):
        for n, color in [(1, "#9B678D"), (5, "#DA8D35"), (6, "#237F90")]:
            d = np.genfromtxt(
                OUT / "interior/verification" / noise / f"N{n}/inlet.csv",
                delimiter=",",
                names=True,
            )
            if n == 1:
                ax.plot(d["truth"], d["y"], color="#222", label="Reference", lw=1.8)
            ax.plot(d["estimated"], d["y"], label=f"N={n}", color=color)
        baseline = np.genfromtxt(
            OUT / "interior/fixed_bottom" / noise / "N6/inlet.csv",
            delimiter=",",
            names=True,
        )
        ax.plot(
            baseline["estimated"],
            baseline["y"],
            color="#777",
            ls="--",
            lw=1.3,
            label="Fixed bottom, N=6",
        )
        ax.set(xlabel="Inlet velocity / Uref", ylabel="y/H", title=noise)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Nine-cycle inlet reconstruction after height/speed design")
    fig.tight_layout()
    figs.append(("nine-cycle-profiles", fig))

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axis("off")
    cells = [
        [
            r["N"],
            r["y_over_H"],
            r["vy_over_Uref"],
            f"{r['clean_error_percent']:.2f}",
            f"{r['noisy_error_percent']:.2f}",
        ]
        for r in interior
    ]
    table = ax.table(
        cellText=cells,
        colLabels=[
            "Added particle",
            "y0/H",
            "vy0/Uref",
            "Exact error (%)",
            "Fresh-noise error (%)",
        ],
        cellLoc="center",
        loc="center",
        colWidths=[0.18, 0.15, 0.17, 0.23, 0.27],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    ax.set_title(
        "Sequential height/speed choices | Fixed x=L/1000, vx0=0, St=0.42", fontsize=13
    )
    figs.append(("interior-plan", fig))
    with PdfPages(OUT / "bidirectional-report.pdf") as pdf:
        for label, fig in figs:
            pdf.savefig(fig)
            fig.savefig(OUT / (label + ".png"), dpi=160)
            plt.close(fig)
    print(json.dumps(dict(walls=summary, interior=interior), indent=2))


if __name__ == "__main__":
    main()
