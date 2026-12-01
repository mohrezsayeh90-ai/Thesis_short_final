"""Summarize the vertical crossing experiment and render its observed paths and fits."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results/transverse_crossing"
NAMES = {
    "parabolic": "Parabolic", "beta5": "Narrow beta", "skew_b3": "Asymmetric",
    "flat30": "Near-flat", "twin_b3_r30": "Twin peaks", "shoulder": "Shouldered",
    "mixed": "Multiscale", "waves3_r30": "Three cycles", "lobes4_r30": "Four cycles",
    "nine30": "Nine cycles",
}
COLORS = ("#16768A", "#DB7C22", "#8D5DA6")


def profile_comparison(kind):
    fig, axes = plt.subplots(2, 5, figsize=(12.5, 6.2), sharey=True)
    for ax, (name, label) in zip(axes.flat, NAMES.items(), strict=True):
        for count in (1, 2, 3):
            data = np.genfromtxt(ROOT / name / kind / f"N{count}_inlet.csv", delimiter=",", names=True)
            if count == 1:
                ax.plot(data["truth"], data["y"], color="#25323B", lw=1.7, label="Reference")
            ax.plot(data["estimated"], data["y"], color=COLORS[count - 1], lw=1.3,
                    ls=("-", "--", ":")[count - 1], label=f"{count} particle" + ("s" if count > 1 else ""))
        ax.set_title(label, fontsize=10)
        ax.set(ylim=(0, 1), xlabel=r"$u_{in}/U_{ref}$")
        ax.grid(color="#E4E9ED", linewidth=.5)
        ax.tick_params(labelsize=8)
    for i in (0, 5):
        axes.flat[i].set_ylabel(r"$y/H$")
    fig.suptitle("Timestamped transverse crossings | " + ("Exact positions" if kind == "clean" else r"Position noise $sigma/H=2\times10^{-4}$"), fontsize=14)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=.055, right=.99, top=.88, bottom=.13, hspace=.42, wspace=.26)
    return fig


def release_map():
    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.1], hspace=.65, wspace=.35)
    full = fig.add_subplot(grid[0, :])
    zoom = fig.add_subplot(grid[1, 0])
    drift = fig.add_subplot(grid[1, 1])
    for count in (1, 2, 3):
        data = np.genfromtxt(ROOT / "nine30" / f"clean_{count}.csv", delimiter=",", names=True)
        label = (r"$L/30$", r"$L/20$", r"$L/10$")[count - 1]
        for ax in (full, zoom):
            ax.plot(data["x"], data["y"], color=COLORS[count - 1], lw=1.8, label=label)
            ax.scatter(data["x"][[0, -1]], data["y"][[0, -1]], color=COLORS[count - 1], s=20)
        drift.plot(data["t"], data["x"] - data["x"][0], color=COLORS[count - 1], label=label)
    full.set(xlim=(0, 5), ylim=(-.03, 1.03), xlabel=r"$x/H$", ylabel=r"$y/H$", aspect="equal")
    zoom.set(xlim=(.13, .58), ylim=(-.02, 1.02), xlabel=r"$x/H$", ylabel=r"$y/H$", title="Near-inlet view")
    drift.set(xlabel=r"$tU_{ref}/H$", ylabel=r"$(x-x_0)/H$", title="Downstream displacement")
    for ax in (full, zoom):
        ax.axhline(0, color="#263944", lw=.9)
        ax.axhline(1, color="#263944", lw=.9)
    for ax in (full, zoom, drift):
        ax.grid(color="#E4E9ED", linewidth=.5)
    full.legend(loc="upper right", ncol=3, frameon=False)
    fig.suptitle(r"$St=0.42$ | $v_{x,0}=0$, $v_{y,0}=6U_{ref}$ | Nine-cycle inlet", fontsize=14)
    return fig


def error_table(rows):
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    ax.axis("off")
    cells = []
    for name, label in NAMES.items():
        chosen = [r for r in rows if r["profile"] == name]
        cells.append([label] + [
            f"{next(r['inlet_error_percent'] for r in chosen if r['noise_kind'] == noise and r['N'] == count):.2f}"
            for noise in ("clean", "noisy") for count in (1, 2, 3)
        ])
    table = ax.table(cellText=cells, colLabels=[
        "Inlet", "Exact | N=1", "Exact | N=2", "Exact | N=3",
        "Noisy | N=1", "Noisy | N=2", "Noisy | N=3",
    ], cellLoc="center", colWidths=[.2] + [.128] * 6, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.1)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D8E2E7")
        if row == 0:
            cell.set_facecolor("#E1EEF1")
            cell.set_text_props(weight="semibold")
        elif row % 2:
            cell.set_facecolor("#F5F8FA")
    ax.set_title("Relative inlet-profile error (%)", fontsize=16, pad=16)
    fig.text(.5, .05, "The same nested trajectories are used for N=1, 2 and 3. Profile truth is used only after fitting.", ha="center", fontsize=10)
    return fig


def main():
    rows = []
    for name in NAMES:
        summary = json.loads((ROOT / name / "summary.json").read_text())
        for r in summary["results"]:
            chosen = r["selected"]
            rows.append(dict(
                profile=name, label=NAMES[name], noise_kind="clean" if r["noise_std"] == 0 else "noisy",
                noise_std=r["noise_std"], N=r["N"], inlet_error_percent=100 * r["inlet_relative_l2"],
                velocity_error_percent=100 * r["velocity_relative_l2"],
                pressure_error_percent=100 * r["pressure_relative_l2"], mean_speed=r["mean_speed"],
                path_rmse=max(p["coordinate_rmse"] for p in r["replay"]),
                selected_optimizer_converged=chosen["converged"], selected_iterations=chosen["iterations"],
                replay_samples_min=min(p["samples"] for p in r["replay"]),
                exit_time=[p["boundary_exit_time"] for p in r["replay"]],
            ))
    with (ROOT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    with PdfPages(ROOT / "transverse-crossing-report.pdf") as report:
        for fig, name in (
            (release_map(), "release-map"), (error_table(rows), "inlet-error-table"),
            (profile_comparison("clean"), "exact-reconstruction"),
            (profile_comparison("noisy"), "noisy-reconstruction"),
        ):
            report.savefig(fig)
            fig.savefig(ROOT / (name + ".png"), dpi=170)
            plt.close(fig)
    print("Saved 60 fit summaries and a four-page report")


if __name__ == "__main__":
    main()
