"""Recompute clean-reference replay scores and compare reruns with the supplied CSV."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "baseline"))
import study
from flow_reconstruction_no_time.geometry import curve_metrics

DATA = HERE.parents[1] / "validation/untimed_extension"


def main():
    with (DATA / "two_errors_all_cases.csv").open(newline="") as stream:
        original = list(csv.DictReader(stream))
    rows = []
    for row in original:
        name, count, noise = row["profile"], int(row["particles"]), float(row["noise_sigma_H"])
        stem = f"{name}_N{count}_projected_noise{noise:g}_seed6418"
        path = DATA / "baseline" / f"{stem}.json"
        report = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz")) as run:
            replay = run["replays"]
        clean_stem = f"{name}_N{count}_projected_noise0_seed6418"
        with np.load(DATA / "baseline" / f"{clean_stem}.npz") as clean:
            curves = clean["curves"]
        errors = [100 * curve_metrics(target, predicted)["symmetric_distance_rmse_H"]
                  for target, predicted in zip(curves, replay, strict=True)]
        rows.append(dict(
            profile=name, count=count, noise_sigma_H=noise,
            supplied_inlet_error_percent=float(row["inlet_error_percent"]),
            rerun_inlet_error_percent=report["inlet_error"],
            supplied_median_path_percent_H=float(row["median_replay_vs_FEM_percent_H"]),
            rerun_median_path_percent_H=float(np.median(errors)),
            supplied_max_path_percent_H=float(row["max_replay_vs_FEM_percent_H"]),
            rerun_max_path_percent_H=max(errors),
            selected_objective=report["selection"]["objective"],
            selected_iterations=report["selection"]["iterations"],
            converged=report["selection"]["converged"],
        ))
    with (DATA / "baseline_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    maximum = max(abs(r["supplied_inlet_error_percent"] - r["rerun_inlet_error_percent"])
                  for r in rows)
    print("Completed baseline reruns:", len(rows))
    print("Largest inlet-error difference in percentage points:", maximum)


if __name__ == "__main__":
    main()
