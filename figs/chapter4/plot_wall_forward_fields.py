"""Render five irregular wall geometries and their verified step-442400 comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import LinearTriInterpolator, Triangulation
import numpy as np
from scipy.interpolate import PPoly

FIGS = Path(__file__).resolve().parent
DATA = FIGS.parents[1] / "validation/wall_geometry_442400"
CASES = {
    "14": "Asymmetric waves",
    "15": "Multiscale walls",
    "17": "Variable wavelength",
    "19": "Irregular splines",
    "20": "Irregular Fourier walls",
}
WALL_COLOR = "#263944"


def load(data):
    report = json.loads((data / "fem_442400.json").read_text())
    records = {int(row["case"]): row for row in report["cases"]}
    shown = {}
    with np.load(data / "selected-fields.npz", allow_pickle=False) as saved:
        for case in CASES:
            coeff, xy, w, fem, prediction = (
                saved[f"{case}_{key}"] for key in ("coeff", "xy", "weights", "fem", "pred")
            )
            error = prediction - fem
            metrics = {
                "velocity_l2": slice(2),
                "u_l2": slice(0, 1),
                "v_l2": slice(1, 2),
                "pressure_l2": slice(2, 3),
            }
            for key, columns in metrics.items():
                numerator = np.sum(w[:, None] * error[:, columns] ** 2)
                denominator = np.sum(w[:, None] * fem[:, columns] ** 2)
                np.testing.assert_allclose(np.sqrt(numerator / denominator), records[int(case)][key],
                                           rtol=1e-10, atol=1e-12)
            shown[case] = coeff, xy, fem, prediction, error
    return shown


def walls(coeff, x):
    knots = np.linspace(0, 5, 81)
    c, g = [PPoly(part, knots)(x) for part in coeff]
    return .5 + c - (1 + g) / 2, .5 + c + (1 + g) / 2


def channel_axes(ax, wall_lines):
    x, b, h = wall_lines
    ax.plot(x, b, color=WALL_COLOR, lw=.75)
    ax.plot(x, h, color=WALL_COLOR, lw=.75)
    ax.set(xlim=(0, 5), ylim=(-.35, 1.35), aspect="equal")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9CAEB7")
    ax.tick_params(length=2, pad=2)
    ax.set_xticks((0, 2.5, 5), labels=("0", "2.5", "5"))
    ax.set_yticks((0, 1))


def save(fig, path):
    fig.savefig(path, dpi=360, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_shapes(data, output):
    fig = plt.figure(figsize=(8.8, 3.55))
    grid = fig.add_gridspec(2, 6, left=.067, right=.982, top=.87, bottom=.18, wspace=.56, hspace=.71)
    slots = (grid[0, :2], grid[0, 2:4], grid[0, 4:], grid[1, 1:3], grid[1, 3:5])
    x = np.linspace(0, 5, 401)
    for (case, (coeff, *_)), slot in zip(data.items(), slots, strict=True):
        ax = fig.add_subplot(slot)
        b, h = walls(coeff, x)
        ax.fill_between(x, b, h, color="#D9EDF0", linewidth=0)
        ax.axhline(.5, color="#9DB7BE", lw=.55, ls=(0, (2, 3)), zorder=0)
        channel_axes(ax, (x, b, h))
        ax.set_title(CASES[case], fontsize=9.5, loc="left", pad=5)
    fig.supxlabel(r"Axial coordinate $x^*$", fontsize=10, y=.045)
    fig.supylabel(r"Transverse coordinate $y^*$", fontsize=10, x=.003)
    save(fig, output / "wall-forward-selected-geometries.pdf")


def interpolated_field(coeff, xy, fields):
    x, y = xy.T
    bottom, top = walls(coeff, x)
    triangulation = Triangulation(x, (y - bottom) / (top - bottom))
    xx, eta = np.meshgrid(np.linspace(0, 5, 321), np.linspace(0, 1, 101))
    b, h = walls(coeff, xx[0])
    interpolated = [LinearTriInterpolator(triangulation, field)(xx, eta) for field in fields]
    return xx, b + eta * (h - b), interpolated


def plot_field(data, component, symbol, field_name, palette, output):
    all_values = np.concatenate([
        field[:, component] for case in data.values() for field in (case[2], case[3])
    ])
    extent = np.max(np.abs(all_values))
    shared = Normalize(-extent, extent) if component == 1 else Normalize(all_values.min(), all_values.max())
    extent = max(np.max(np.abs(case[4][:, component])) for case in data.values())
    signed = Normalize(-extent, extent)

    fig, axes = plt.subplots(len(data), 3, figsize=(9.6, 6.0))
    fig.subplots_adjust(left=.155, right=.989, top=.885, bottom=.195, wspace=.14, hspace=.43)
    fig.suptitle(field_name, x=.53, y=.985, fontsize=14, weight="semibold")
    outline_x = np.linspace(0, 5, 401)
    for i, (case, (coeff, xy, fem, prediction, difference)) in enumerate(data.items()):
        xx, yy, gridded = interpolated_field(
            coeff, xy, (fem[:, component], prediction[:, component], difference[:, component]),
        )
        outline = (outline_x, *walls(coeff, outline_x))
        for j, ax in enumerate(axes[i]):
            norm, cmap = (shared, palette) if j < 2 else (signed, "RdBu_r")
            ax.pcolormesh(xx, yy, gridded[j], cmap=cmap, norm=norm, shading="auto", rasterized=True)
            channel_axes(ax, outline)
            if i == 0:
                ax.set_title(("FEM reference", "DeepONet", "DeepONet − FEM")[j], fontsize=11, pad=7)
            if j == 0:
                ax.text(-.37, .5, CASES[case].replace(" ", "\n"), transform=ax.transAxes, ha="center", va="center",
                        fontsize=8.5, color=WALL_COLOR)
            else:
                ax.tick_params(left=False, labelleft=False)
            ax.tick_params(bottom=i == len(data) - 1, labelbottom=i == len(data) - 1)
    fig.text(.019, .56, r"$y^*$", fontsize=11, ha="center", rotation=90)
    fig.text(.547, .135, r"$x^*$", fontsize=11, ha="center")
    for left, name, norm, cmap in [
        (.153, "$" + symbol + "$", shared, palette),
        (.698, r"$\Delta " + symbol + "$", signed, "RdBu_r"),
    ]:
        cax = fig.add_axes([left, .060, .235, .024])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                           orientation="horizontal", format="%.3g")
        if norm.vmin == -norm.vmax:
            bar.set_ticks([-norm.vmax, 0, norm.vmax])
        else:
            bar.locator = MaxNLocator(nbins=5)
            bar.update_ticks()
        bar.ax.set_title(name, fontsize=10, pad=3)
        bar.ax.tick_params(length=2, labelsize=8)
        bar.outline.set_linewidth(.5)
    save(fig, output / f"wall-forward-selected-{('u', 'v', 'p')[component]}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=FIGS)
    args = parser.parse_args()
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    data = load(args.data)
    plot_shapes(data, args.output)
    for i, symbol, field, palette in (
        (0, "u^*", "Axial velocity", "viridis"),
        (1, "v^*", "Transverse velocity", "PuOr_r"),
        (2, "p^*", "Pressure", "cividis"),
    ):
        plot_field(data, i, symbol, field, palette, args.output)


if __name__ == "__main__":
    main()
