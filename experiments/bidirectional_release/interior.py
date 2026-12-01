"""Greedy fixed-x search of release height and signed transverse velocity."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from common import ROOT, setup, save, simulate, noisy, fit

OUT = ROOT / "results/bidirectional_release/interior"
CANDIDATES = [
    dict(y=y, vy=sign * speed)
    for y in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
    for sign in (-1, 1)
    if not (y == 0 and sign < 0 or y == 1 and sign > 0)
    for speed in (0.5, 1, 2, 3, 4, 6, 8)
]


def worker(args):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {allowed[(args.worker + 4) % len(allowed)]})
    estimator = setup(args.flow)
    from design import make_velocity

    velocity, xmax, truth = make_velocity(
        args.references / "nine30/reference.npz", "nine30"
    )
    tasks = json.loads((OUT / f"stage{args.stage}/tasks.json").read_text())
    cache = {}
    for task in tasks[args.worker :: 4]:
        folder = OUT / f"stage{args.stage}" / task["label"]
        if (folder / "fit.json").exists():
            continue
        tracks = []
        for pose in task["plan"]:
            key = (pose["y"], pose["vy"])
            if key not in cache:
                clean, state = simulate(velocity, xmax, 0.005, *key)
                seed = 73183 + round(key[0] * 100) * 1000 + round((key[1] + 8) * 10)
                cache[key] = noisy(clean, seed)
            tracks.append(cache[key])
        r = fit(estimator, tracks, truth, folder, iterations=400)
        print(args.stage, task["label"], 100 * r["error"], flush=True)


def main(args):
    selected = []
    history = []
    for stage in range(1, 7):
        tasks = [
            dict(label=f"candidate{k:03d}", plan=selected + [pose])
            for k, pose in enumerate(CANDIDATES)
            if pose not in selected
        ]
        save(OUT / f"stage{stage}/tasks.json", tasks)
        processes = []
        streams = []
        for worker_index in range(4):
            stream = (OUT / f"stage{stage}" / f"worker{worker_index}.log").open("w")
            streams.append(stream)
            command = [
                sys.executable,
                __file__,
                "--flow",
                str(args.flow),
                "--references",
                str(args.references),
                "--stage",
                str(stage),
                "--worker",
                str(worker_index),
            ]
            processes.append(
                subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            )
        for process in processes:
            if process.wait() != 0:
                raise RuntimeError(f"Stage {stage} worker failed")
        for stream in streams:
            stream.close()
        rows = []
        for task in tasks:
            r = json.loads(
                (OUT / f"stage{stage}" / task["label"] / "fit.json").read_text()
            )
            rows.append(dict(**task, error=r["error"]))
        best = min(rows, key=lambda r: r["error"])
        save(OUT / f"stage{stage}/scores.json", rows)
        selected = best["plan"]
        history.append(dict(N=stage, added=selected[-1], screen_error=best["error"]))
        print("SELECT", history[-1], flush=True)
    save(
        OUT / "design.json",
        dict(
            profile="nine30",
            x_over_L=0.001,
            x_over_H=0.005,
            candidates=CANDIDATES,
            selected=selected,
            history=history,
            criterion="Minimum screened relative inlet error after trajectory-only fitting, for this known benchmark",
            stokes=0.42,
            samples=81,
            noise_std=0.0002,
        ),
    )

    estimator = setup(args.flow)
    import numpy as np
    from design import make_velocity

    velocity, xmax, truth = make_velocity(
        args.references / "nine30/reference.npz", "nine30"
    )
    clean = []
    measured = []
    for i, pose in enumerate(selected, 1):
        track, state = simulate(velocity, xmax, 0.005, pose["y"], pose["vy"])
        clean.append(track)
        measured.append(noisy(track, 283731 + i))
        np.savetxt(
            OUT / f"clean_{i}.csv",
            np.column_stack([track.time, state]),
            delimiter=",",
            header="t,x,y,vx,vy",
            comments="",
        )
        t = measured[-1]
        np.savetxt(
            OUT / f"noisy_{i}.csv",
            np.column_stack([t.time, t.position]),
            delimiter=",",
            header="t,x,y",
            comments="",
        )
    for mode, pool in (("clean", clean), ("noisy", measured)):
        for n in range(1, 7):
            r = fit(estimator, pool[:n], truth, OUT / "verification" / mode / f"N{n}")
            print("VERIFY", mode, n, 100 * r["error"], flush=True)

    fixed, state = simulate(velocity, xmax, 0.005, 0, 6)
    repeated = [noisy(fixed, 283731 + i) for i in range(1, 7)]
    for mode, pool in (("clean", [fixed] * 6), ("noisy", repeated)):
        for n in (1, 3, 5, 6):
            r = fit(estimator, pool[:n], truth, OUT / "fixed_bottom" / mode / f"N{n}")
            print("FIXED", mode, n, 100 * r["error"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--flow", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--stage", type=int)
    p.add_argument("--worker", type=int)
    options = p.parse_args()
    if options.worker is not None:
        worker(options)
    else:
        main(options)
