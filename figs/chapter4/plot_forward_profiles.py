"""Render the ten thesis cases from frozen step-314000 predictions and FEM data."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from refresh_flow_inputs import (
    ARCHIVE_REVISION, CHECKPOINT_PATH, CHECKPOINT_SHA, SOAP_REVISION, revision,
)

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/flow_refresh_314000"
CASES = (
    ("smooth_inlets", "parabolic_re20", "Parabolic"),
    ("thesis_validation", "beta", "Beta (5,5)"),
    ("ten_field_comparisons", "03_flat_core_octic", "Flat core"),
    ("ten_field_comparisons", "02_left_skewed_quadratic", "Left-biased"),
    ("ten_field_comparisons", "05_right_broad_bump", "Off-center bump"),
    ("ten_field_comparisons", "06_shallow_twin_shoulders", "Shallow shoulders"),
    ("fixed_re30_completed", "twin_b3_r30", "Twin peaks"),
    ("fixed_re30_completed", "mixed", "Multiscale"),
    ("fixed_re30_completed", "waves3_r30", "Three cycles"),
    ("fixed_re30_completed", "lobes4_r30", "Four cycles"),
)


def arrays(path, profile_key):
    with np.load(path, allow_pickle=False) as saved:
        return {
            "xy": saved["xy"], "reference": saved["reference"],
            "inlet_y": saved["inlet_y"], "inlet": saved[profile_key],
        }


def load_fields(soap, reference_archive):
    sys.path.insert(0, str(soap))
    import jax
    from flow_operator.checkpoint import load
    from flow_operator.model import make_functions
    from flow_operator.profiles import Inlet, stack

    jax.config.update("jax_enable_x64", True)
    checkpoint = soap / CHECKPOINT_PATH
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Expected the archived SOAP checkpoint at step 314000")
    params, config, metadata, _ = load(checkpoint)
    if metadata["step"] != 314000:
        raise ValueError("Checkpoint metadata does not match step 314000")
    params = jax.tree.map(lambda value: value.astype(np.float64), params)
    predict = make_functions(config)["fields"]
    with (STUDY / "forward_profiles/all-profile-errors.csv").open(newline="") as stream:
        metrics = {(r["group"], r["profile"]): r for r in csv.DictReader(stream)}

    experiment = checkpoint.parent
    results = []
    with ZipFile(experiment / "ten_field_comparisons/soap-10-fields.zip") as bundle:
        for group, profile, label in CASES:
            row = metrics[group, profile]
            reynolds = float(row["reynolds"])
            if group == "thesis_validation":
                path = STUDY / "forward" / f"{profile}.npz"
                data = arrays(path, "inlet_requested")
                with np.load(path, allow_pickle=False) as saved:
                    prediction = saved["prediction"]
            elif group == "ten_field_comparisons":
                prefix = f"soap-10-fields/fields/{profile}.npz"
                path = io.BytesIO(bundle.read(prefix))
                data = arrays(path, "inlet_requested")
                with np.load(path, allow_pickle=False) as saved:
                    prediction = saved["prediction"]
            else:
                if group == "smooth_inlets":
                    path = experiment / f"smooth_inlets/initial/references/{profile}.npz"
                else:
                    path = reference_archive / f"results/particle_count/reference/{profile}/reference.npz"
                data = arrays(path, "inlet_values")
                inlet = Inlet.from_samples(data["inlet_y"], data["inlet"])
                encoded = stack([inlet], np.float64)
                grid = data["xy"].astype(np.float64)
                prediction = np.concatenate([
                    np.asarray(predict(params, encoded, np.array([reynolds]), points[None]))[0]
                    for points in np.array_split(grid, (len(grid) + 511) // 512)
                ])

            truth = data["reference"]
            if truth.shape != (7081, 3) or prediction.shape != truth.shape:
                raise ValueError(f"Unexpected field size for {profile}")
            error = prediction - truth
            recomputed = {
                "velocity_relative_l2_percent": 100 * np.linalg.norm(error[:, :2]) / np.linalg.norm(truth[:, :2]),
                "pressure_relative_l2_percent": 100 * np.linalg.norm(error[:, 2]) / np.linalg.norm(truth[:, 2]),
                "transverse_rmse": np.sqrt(np.mean(error[:, 1] ** 2)),
            }
            if row["transverse_relative_l2_percent"]:
                recomputed["transverse_relative_l2_percent"] = (
                    100 * np.linalg.norm(error[:, 1]) / np.linalg.norm(truth[:, 1])
                )
            for key, value in recomputed.items():
                np.testing.assert_allclose(value, float(row[key]), rtol=1e-7, atol=1e-11, err_msg=f"{profile}: {key}")
            results.append(dict(
                data, prediction=prediction, error=error, label=label, reynolds=reynolds,
            ))
    return results


def save(fig, path):
    fig.savefig(path, dpi=450, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_inlets(cases, output):
    fig, axes = plt.subplots(2, 5, sharex=True, sharey=True, figsize=(7.7, 4.0))
    for number, (ax, case) in enumerate(zip(axes.flat, cases, strict=True), 1):
        ax.plot(case["inlet"], case["inlet_y"], color="#0C566D", lw=1.7)
        ax.set_title(f"{number:02d}  {case['label']}\n$Re={case['reynolds']:g}$", fontsize=9, linespacing=1.4)
        ax.set(xlim=(0, 2.6), ylim=(0, 1), xticks=(0, 1, 2), yticks=(0, .5, 1))
        ax.set_axisbelow(True)
        ax.grid(alpha=.78, color="#E3E8EB", linewidth=.55)
        ax.tick_params(labelsize=8, length=2.5)
        if number in (1, 6):
            ax.set_ylabel(r"$y^*$", fontsize=10)
        if number > 5:
            ax.set_xlabel(r"$f^*(y^*)$", fontsize=10)
    fig.subplots_adjust(left=.077, right=.993, top=.89, bottom=.12, wspace=.18, hspace=.48)
    save(fig, output / "forward-flow-314k-inlets.pdf")


def shared_scales(cases, component):
    values = np.concatenate([
        case[key][:, component] for case in cases for key in ("reference", "prediction")
    ])
    limit = max(np.max(np.abs(case["error"][:, component])) for case in cases)
    difference = Normalize(-limit, limit)
    if component == 1:
        extent = np.max(np.abs(values))
        return Normalize(-extent, extent), "PuOr_r", difference
    return Normalize(values.min(), values.max()), "viridis", difference


def plot_fields(cases, first, scales, output):
    fig = plt.figure(figsize=(9.6, 5.35))
    grid = fig.add_gridspec(
        5, 11, left=.085, right=.99, bottom=.265, top=.825,
        width_ratios=[1, 1, 1, .33, 1, 1, 1, .33, 1, 1, 1],
        wspace=.25, hspace=.56,
    )
    for component, symbol in enumerate((r"Axial velocity $u^*$", r"Transverse velocity $v^*$", r"Pressure $p^*$")):
        start = component * 4
        norm, palette, error_norm = scales[component]
        group_axes = []
        for i, case in enumerate(cases):
            x, y = (np.unique(case["xy"][:, axis]) for axis in (0, 1))
            tensor_grid = np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x))))
            np.testing.assert_array_equal(case["xy"], tensor_grid)
            for j, (name, title) in enumerate((
                ("reference", "FEM"), ("prediction", "DeepONet"), ("error", r"$\Delta$"),
            )):
                ax = fig.add_subplot(grid[i, start + j])
                if not i:
                    ax.set_title(title, fontsize=8.5, pad=4)
                    group_axes.append(ax)
                field = case[name][:, component].reshape(len(x), len(y)).T
                ax.pcolormesh(
                    x, y, field, cmap="RdBu_r" if j == 2 else palette,
                    norm=error_norm if j == 2 else norm, shading="nearest", rasterized=True,
                )
                ax.set(xlim=(0, 5), ylim=(0, 1), yticks=(0, 1))
                ax.set_xticks((0, 2.5, 5), labels=("0", "2.5", "5"))
                ax.tick_params(
                    labelsize=7.2, length=2, pad=1.8,
                    left=start + j == 0, labelleft=start + j == 0,
                    bottom=i == 4, labelbottom=i == 4,
                )
                if start + j == 0:
                    ax.text(
                        -.37, .5, f"{first+i:02d}\n$Re={case['reynolds']:g}$",
                        ha="center", va="center", transform=ax.transAxes, fontsize=8.5,
                    )
                for spine in ax.spines.values():
                    spine.set_linewidth(.55)

        x0, x1 = group_axes[0].get_position().x0, group_axes[-1].get_position().x1
        width = x1 - x0
        fig.text((x0 + x1) / 2, .94, symbol, fontsize=10.8, weight="semibold", ha="center")
        for offset, colormap, scale, label in (
            (.015, palette, norm, "FEM & DeepONet"),
            (.56, "RdBu_r", error_norm, r"$\Delta$ (DeepONet − FEM)"),
        ):
            cax = fig.add_axes([x0 + offset * width, .126, .425 * width, .021])
            ticks = (scale.vmin, (scale.vmin + scale.vmax) / 2, scale.vmax)
            bar = fig.colorbar(ScalarMappable(norm=scale, cmap=colormap),
                               cax=cax, orientation="horizontal", ticks=ticks, format="%.2g")
            bar.ax.tick_params(labelsize=7.1, length=2, pad=2)
            bar.ax.set_title(label, fontsize=7.6, pad=4)
            bar.outline.set_linewidth(.5)

    fig.text(.54, .208, r"$x^*$", fontsize=10, ha="center")
    fig.text(.018, .55, r"$y^*$", fontsize=10, ha="center", va="center", rotation=90)
    save(fig, output / f"forward-flow-314k-fields-{first:02d}-{first+4:02d}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soap", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if revision(args.soap) != SOAP_REVISION or revision(args.archive) != ARCHIVE_REVISION:
        parser.error("Use the two pinned research revisions from the study README")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.unicode_minus": True})
    cases = load_fields(args.soap.resolve(), args.archive)
    plot_inlets(cases, args.output)
    scales = [shared_scales(cases, component) for component in range(3)]
    plot_fields(cases[:5], 1, scales, args.output)
    plot_fields(cases[5:], 6, scales, args.output)


if __name__ == "__main__":
    main()
