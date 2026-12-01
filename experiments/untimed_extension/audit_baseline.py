"""Audit the supplied two/four-particle baseline before reproducing its fits."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "validation/untimed_extension"
PROFILES = ("beta5", "skew_b3", "flat30", "twin_b3_r30", "shoulder", "mixed")


def main():
    source = DATA / "two_errors_all_cases.csv"
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r["profile"], int(r["particles"]), float(r["noise_sigma_H"])) for r in rows]
    expected = {(name, count, noise) for name in PROFILES
                for count in (2, 4) for noise in (0., .0002)}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Unexpected or duplicate baseline cases")
    for row in rows:
        particles = int(row["particles"])
        paths = np.array([float(row[f"particle_{i}_path_percent_H"])
                          for i in range(1, particles + 1)])
        errors = [float(row["inlet_error_percent"]), *paths]
        if not np.isfinite(errors).all() or min(errors) < 0:
            raise ValueError("Invalid reported errors")
        if int(row["checkpoint_step"]) != 314000:
            raise ValueError("Baseline uses another checkpoint")
        np.testing.assert_allclose(np.median(paths),
                                   float(row["median_replay_vs_FEM_percent_H"]),
                                   rtol=1e-12)
        np.testing.assert_allclose(paths.max(),
                                   float(row["max_replay_vs_FEM_percent_H"]),
                                   rtol=1e-12)
    summary = []
    for count in (2, 4):
        for noise in (0., .0002):
            subset = [r for r in rows if int(r["particles"]) == count
                      and float(r["noise_sigma_H"]) == noise]
            inlet = np.array([float(r["inlet_error_percent"]) for r in subset])
            summary.append(dict(
                particles=count, noise_sigma_H=noise, cases=len(subset),
                inlet_error_median_percent=float(np.median(inlet)),
                inlet_error_max_percent=float(inlet.max()),
                inlet_error_below_5_percent=int(np.count_nonzero(inlet < 5)),
                reported_converged=sum(r["converged"] == "True" for r in subset),
            ))
    report = dict(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source="User-supplied CSV; inverse runs have not yet been reproduced",
        checked="Unique case coverage, finite errors, per-particle path median and maximum",
        missing_from_csv=[
            "release coordinates and velocities", "observation stopping rule",
            "noise seeds", "optimization settings and starts", "raw observed paths",
            "precise geometric-distance implementation",
        ],
        summary=summary,
    )
    (DATA / "baseline_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    for record in summary:
        print(record)


if __name__ == "__main__":
    main()
