"""Compare bottom-only, alternating-wall and paired-wall releases."""

import argparse
import json
import os
from pathlib import Path
from common import ROOT, setup, save, simulate, noisy, fit

parser = argparse.ArgumentParser()
parser.add_argument("--flow", type=Path, required=True)
parser.add_argument("--references", type=Path, required=True)
parser.add_argument("--worker", type=int, default=0)
parser.add_argument("--workers", type=int, default=1)
args = parser.parse_args()
allowed = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, {allowed[args.worker]})
model = setup(args.flow)
import numpy as np
from design import make_velocity
from flow_reconstruction.particles import Track

old = ROOT / "results/optimal_release"
design = json.loads((old / "design.json").read_text())
output = ROOT / "results/bidirectional_release/walls"
for name in design["profiles"][args.worker :: args.workers]:
    velocity, xmax, truth = make_velocity(
        args.references / name / "reference.npz", name
    )
    folder = output / name
    bottom = {"clean": [], "noisy": []}
    top = {"clean": [], "noisy": []}
    for i, pose in enumerate(design["selected"], 1):
        for mode in ("clean", "noisy"):
            source = old / name / "greedy" / f"{mode}_{i}.csv"
            data = np.genfromtxt(source, delimiter=",", names=True)
            bottom[mode].append(
                Track(
                    "bottom",
                    data["t"],
                    np.column_stack([data["x"], data["y"]]),
                    [0, 6],
                    0.42,
                )
            )
        track, state = simulate(velocity, xmax, 5 * pose["x_over_L"], 1, -6)
        top["clean"].append(track)
        top["noisy"].append(noisy(track, 53811 + i))
        folder.mkdir(parents=True, exist_ok=True)
        for mode in ("clean", "noisy"):
            t = top[mode][-1]
            np.savetxt(
                folder / f"top_{mode}_{i}.csv",
                np.column_stack([t.time, t.position]),
                delimiter=",",
                header="t,x,y",
                comments="",
            )
    for mode in ("clean", "noisy"):
        paired = [track for pair in zip(bottom[mode], top[mode]) for track in pair]
        for n in (2, 4, 6, 8, 10, 12):
            result = fit(model, paired[:n], truth, folder / mode / f"paired_N{n}")
            print(name, mode, "paired", n, 100 * result["error"], flush=True)
        alternating = [
            bottom[mode][i] if i % 2 == 0 else top[mode][i] for i in range(6)
        ]
        result = fit(model, alternating, truth, folder / mode / "alternating_N6")
        print(name, mode, "alternating", 6, 100 * result["error"], flush=True)
