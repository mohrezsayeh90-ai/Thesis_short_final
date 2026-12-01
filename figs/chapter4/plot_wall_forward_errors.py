"""Plot the updated presentation cohort at Re=30, including a random spline."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

THESIS = Path(__file__).resolve().parents[2]
DATA = THESIS / "validation/wall_geometry_442400"
CHECKPOINT_SHA = "722df80b9524c2fc517a2a8d01360f2f5da62a6d895b7e090dcd0b02e13fad62"
METRICS = (
    ("velocity_l2", r"Velocity vector $\mathbf{U}^*$", "بردار سرعت", 3.5, 1),
    ("u_l2", r"Axial velocity $u^*$", "سرعت محوری", 3.5, 1),
    ("v_rmse", r"Transverse velocity $v^*$", "سرعت عرضی", 1.5, .5),
    ("pressure_l2", r"Pressure $p^*$", "فشار", 3.5, 1),
)
OTHER = "#176478"
CURVED = "#B74813"
MEDIAN = "#5E6D77"


def load_report(directory):
    report = json.loads((directory / "presentation-fem.json").read_text())
    cohort = json.loads((directory / "presentation-cohort.json").read_text())
    if (report["step"], report["checkpoint_sha256"], cohort["reynolds"]) != (442400, CHECKPOINT_SHA, 30):
        raise ValueError("Mismatched checkpoint or FEM cohort")
    cases = sorted(report["cases"], key=lambda row: int(row["case"]))
    case_ids = [int(row["case"]) for row in cases]
    descriptions = {row["case"]: row for row in cohort["cases"]}
    curved_ids = set(cohort["hard_cases"])
    by_curvature = sorted(
        descriptions.values(), key=lambda row: row["descriptors"]["max_curvature"], reverse=True,
    )
    if (case_ids != list(range(1, 21)) or set(descriptions) != {row["case"] for row in cases}
            or curved_ids != {row["case"] for row in by_curvature[:12]}
            or curved_ids != {row["case"] for row in cases if row["hard"]}):
        raise ValueError("FEM cases or geometry subgroup do not match")
    if descriptions["1"]["title"] != "Straight channel" or descriptions["16"]["title"] != "Random spline replacement":
        raise ValueError("Unexpected geometry at case 1 or case 16")

    transverse = json.loads((directory / "presentation-transverse-rmse.json").read_text())
    if (transverse["checkpoint_sha256"] != CHECKPOINT_SHA
            or set(transverse["cases"]) != {row["case"] for row in cases}):
        raise ValueError("Normalized transverse errors do not match the cohort")
    for row in cases:
        row["v_rmse"] = transverse["cases"][row["case"]]["rmse"]

    summary = {}
    for key, *_ in METRICS:
        archive_key = "v_l2" if key == "v_rmse" else key
        missing = [row["case"] for row in cases if row[archive_key] is None]
        if missing != (["1"] if archive_key == "v_l2" else []):
            raise ValueError(f"Unexpected undefined values for {key}: {missing}")
        valid = [row for row in cases if row[archive_key] is not None]
        groups = {
            "all20": [row[archive_key] for row in valid],
            "hard12": [row[archive_key] for row in valid if row["hard"]],
        }
        for group, data in groups.items():
            archived = report[group]
            if (len(data) != archived[f"{archive_key}_valid_count"]
                    or not all(isfinite(value) and value >= 0 for value in data)
                    or not isclose(median(data), archived[f"{archive_key}_median"], rel_tol=1e-12)
                    or not isclose(max(data), archived[f"{archive_key}_max"], rel_tol=1e-12)):
                raise ValueError(f"Archived {group} summary disagrees with {key} case data")
        if key == "v_rmse":
            groups = {
                "all20": [row[key] for row in cases],
                "hard12": [row[key] for row in cases if row["hard"]],
            }
            if not all(isfinite(value) and value >= 0 for value in groups["all20"]):
                raise ValueError("Invalid transverse velocity RMSE")
        summary[key] = tuple(100 * value for data in groups.values() for value in (median(data), max(data)))
    return cases, summary


def render(cases, summary, output):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 4.9), sharex=True)
    fig.subplots_adjust(left=.085, right=.98, top=.84, bottom=.115, wspace=.24, hspace=.46)
    for ax, (key, label, _, ymax, spacing) in zip(axes.flat, METRICS, strict=True):
        med = summary[key][0]
        ax.set_title(label, loc="left", weight="semibold", pad=6, fontsize=11)
        ax.set_title(f"Median {med:.3f}%", loc="right", color=MEDIAN, pad=6, fontsize=9)
        ax.grid(axis="y", linewidth=.55, color="#DDE4E8")
        ax.set_axisbelow(True)
        ax.axhline(med, color=MEDIAN, lw=1, linestyle=(0, (3, 2)), zorder=1)
        for is_curved, color, marker in ((False, OTHER, "o"), (True, CURVED, "D")):
            points = [(int(row["case"]), 100 * row[key]) for row in cases if row[key] is not None and row["hard"] == is_curved]
            ids, values = zip(*points, strict=True)
            ax.scatter(ids, values, c=color, marker=marker, s=22, edgecolor="white", linewidth=.35, zorder=3)
        ylabel = "RMSE / inlet mean speed (%)" if key == "v_rmse" else "Relative error (%)"
        ax.set(xlim=(.35, 20.65), ylim=(0, ymax), xticks=range(1, 21), ylabel=ylabel)
        ax.yaxis.set_major_locator(MultipleLocator(spacing))
        ax.tick_params(axis="x", labelbottom=True, labelsize=7.5, length=2)
        ax.tick_params(axis="y", labelsize=8.5, length=2.5)
    fig.supxlabel("Geometry ID", y=.039, fontsize=10)
    legend = (
        Line2D([], [], marker="o", linestyle="none", color=OTHER, label="Other geometries"),
        Line2D([], [], marker="D", linestyle="none", color=CURVED, label="12 highest-curvature geometries"),
        Line2D([], [], linestyle=(0, (3, 2)), color=MEDIAN, label="Median of valid values"),
    )
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .976), frameon=False, ncol=3, fontsize=9)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("wall-forward-errors-442400.pdf"))
    args = parser.parse_args()
    cases, summary = load_report(args.data)
    render(cases, summary, args.output)
    for key, _, persian, _, _ in METRICS:
        print(" & ".join([persian, *(f"${value:.3f}$" for value in summary[key])]) + r" \\")


if __name__ == "__main__":
    main()
