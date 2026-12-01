"""Check actual reconstructions for the greedy and vertical designs, from one to six tracks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from design import ROOT, NAMES, SHA, save, imports, make_velocity, generate_track

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--flow", type=Path, required=True)
parser.add_argument("--references", type=Path, required=True)
parser.add_argument("--worker", type=int, default=0)
parser.add_argument("--workers", type=int, default=1)
args = parser.parse_args()
allowed = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, {allowed[args.worker]})
imports(args.flow)

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from estimator import Estimator
from flow_reconstruction.particles import Track

output = ROOT / "results/optimal_release"
design = json.loads((output / "design.json").read_text())
checkpoint = args.flow / "reports/experiments/soap_cosine_200k/final_checkpoint.npz"
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == SHA
estimator = Estimator(checkpoint)

for name in NAMES[args.worker::args.workers]:
    velocity, xmax, inlet = make_velocity(args.references / name / "reference.npz", name)
    yy = np.linspace(0, 1, 4097)
    truth = inlet.spline(yy)
    for kind in ("greedy", "vertical"):
        plan = ([(r["x_over_L"], r["angle"]) for r in design["selected"]]
                if kind == "greedy" else [(x, 90) for x in design["vertical_baseline"]])
        folder = output / name / kind
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(91027)
        clean, noisy, launches = [], [], []
        for i, (fraction, angle) in enumerate(plan, 1):
            track, state, event = generate_track(velocity, xmax, 5 * fraction, angle)
            observed = track.position + rng.normal(0, .0002, track.position.shape)
            observed[[0, -1]] = track.position[[0, -1]]
            # Noise can perturb the tiny near-inlet launch region out of domain.
            # Retain a finite deterministic draw by resampling such observations.
            for attempt in range(100):
                invalid = (observed[:, 0] < 0) | (observed[:, 1] < 0) | (observed[:, 1] > 1)
                if not invalid.any():
                    break
                observed[invalid] = track.position[invalid] + rng.normal(0, .0002, (invalid.sum(), 2))
            else:
                raise RuntimeError("Cannot generate interior observations")
            clean.append(track)
            noisy.append(Track(f"noisy{i}", track.time, observed, track.initial_velocity, .42))
            np.savetxt(folder / f"clean_{i}.csv", np.column_stack([track.time, state]),
                       delimiter=",", header="t,x,y,vx,vy", comments="")
            np.savetxt(folder / f"noisy_{i}.csv", np.column_stack([track.time, observed]),
                       delimiter=",", header="t,x,y", comments="")
            launches.append(dict(N=i, x_over_L=fraction, angle=angle, event=event,
                                 duration=float(track.time[-1]), final_position=track.position[-1].tolist()))
        save(folder / "launches.json", launches)

        for noise_label, tracks in (("clean", clean), ("noisy", noisy)):
            destination = folder / noise_label
            destination.mkdir(exist_ok=True)
            data_all = estimator.data(tracks)
            for count in range(1, 7):
                report_path = destination / f"N{count}.json"
                if report_path.exists():
                    continue
                if kind == "vertical" and noise_label == "clean" and count <= 3:
                    old = ROOT / "results/transverse_crossing" / name / noise_label
                    # Match the archived launch states and observations before reuse.
                    for i in range(1, count + 1):
                        observed_old = np.genfromtxt(old.parent / f"{'clean' if noise_label == 'clean' else 'noisy'}_{i}.csv",
                                                    names=True, delimiter=",")
                        np.testing.assert_allclose(
                            tracks[i - 1].position,
                            np.column_stack([observed_old["x"], observed_old["y"]]), atol=1e-12, rtol=0,
                        )
                    for source in old.glob(f"N{count}*"):
                        shutil.copyfile(source, destination / source.name)
                    continue

                data = {key: value[:count] for key, value in data_all.items()}
                candidates = []
                for label, modes in (("coarse", 8), ("fine", 30), ("fine_second_start", 30)):
                    initial = np.zeros(31)
                    if label == "fine":
                        initial = np.asarray(candidates[0]["theta"])
                    if label == "fine_second_start":
                        initial = np.random.default_rng(71103).normal(0, .015, 31)
                        initial[-1] = 0
                    mask = jnp.asarray(np.arange(30) < modes)
                    def objective(theta):
                        value, gradient = estimator.loss(theta, data, mask, 1e-8, 0.)
                        return float(value), np.asarray(gradient, dtype=float)
                    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                                      bounds=[(-1.5, 1.5) if i < modes else (0, 0) for i in range(30)]
                                             + [(np.log(.5), np.log(1.5))],
                                      options=dict(maxiter=1000, ftol=1e-13, gtol=1e-7, maxls=40))
                    z, speed, re = estimator.values(result.x)
                    candidates.append(dict(label=label, theta=result.x.tolist(), objective=float(result.fun),
                                           iterations=int(result.nit), converged=bool(result.success),
                                           message=str(result.message),
                                           positive=estimator.model.builder.minimum(z) >= -1e-8))
                selected = min((r for r in candidates if r["positive"]), key=lambda r:r["objective"])
                estimate = estimator.inlet(selected["theta"], yy)
                error = float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))
                residual = np.asarray(estimator.residual(jnp.asarray(selected["theta"]), data))
                z, speed, re = estimator.values(selected["theta"])
                row = dict(profile=name, N=count, kind=kind, noise_std=0 if noise_label == "clean" else .0002,
                           inlet_relative_l2=error, mean_speed=float(speed),
                           integral_coordinate_rmse=float(np.sqrt(np.mean(residual**2))),
                           selected=selected, candidates=candidates)
                if count == 6:
                    replay_metrics = []
                    for index, (track, replay) in enumerate(zip(tracks, estimator.replays(selected["theta"], tracks)), 1):
                        difference = replay["position"] - track.position[:len(replay["time"])]
                        replay_metrics.append(dict(
                            particle=index, samples=len(replay["time"]),
                            coordinate_rmse=float(np.sqrt(np.mean(difference**2))),
                            boundary_exit_time=replay["boundary_exit_time"],
                        ))
                        np.savetxt(destination / f"N6_replay_{index}.csv",
                                   np.column_stack([replay["time"], replay["position"]]),
                                   delimiter=",", header="t,x,y", comments="")
                    row["independent_replay"] = replay_metrics
                save(report_path, row)
                np.savetxt(destination / f"N{count}_inlet.csv",
                           np.column_stack([yy, truth, estimate]), delimiter=",", header="y,truth,estimated", comments="")
                print(name, kind, noise_label, count, round(100*error, 3), flush=True)
