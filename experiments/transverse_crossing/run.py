"""Reconstruct inlet flow from one to three fast transverse, timestamped tracks."""

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["parabolic", "beta5", "skew_b3", "flat30", "twin_b3_r30",
         "shoulder", "mixed", "waves3_r30", "lobes4_r30", "nine30"]
SHA = "e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--output", type=Path, default=ROOT / "results/transverse_crossing")
    args = parser.parse_args()
    sys.path[:0] = [str(args.flow), str(ROOT / "experiments/inverse_rewrite"),
                   str(ROOT / "experiments/soap_particle_count")]

    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.interpolate import RegularGridInterpolator
    from scipy.optimize import minimize

    from estimator import Estimator
    from flow_operator.profiles import Inlet
    from flow_reconstruction.particles import Track

    checkpoint = args.flow / "reports/experiments/soap_cosine_200k/final_checkpoint.npz"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == SHA
    estimator = Estimator(checkpoint)
    save(args.output / "design.json", dict(
        checkpoint_sha256=SHA, step=314000, reynolds=30, length_over_H=5,
        release_x_over_H=[5 / 30, 5 / 20, 5 / 10], release_y_over_H=0,
        initial_velocity_over_Uref=[0, 6], stokes_time=.42,
        samples_per_track=81, noise_std_over_H=[0, .0002],
        profile_representation="30 cosine log-shape modes on the existing 65-node positive spline",
        selection="Smallest fitting objective among positive candidates; no extra trajectories or true-profile selection",
        optimizer="L-BFGS-B; coarse 8 modes then 30 modes; two fine starts; 1000 iterations",
        unknowns="Inlet shape and mean speed, with Re=30*mean_speed",
    ))
    for name in args.profiles:
        directory = args.output / name
        if (directory / "summary.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        reference_path = args.references / name / "reference.npz"
        with np.load(reference_path, allow_pickle=False) as reference:
            xy = reference["xy"]
            truth = reference["reference"]
            inlet = Inlet.from_samples(reference["inlet_y"], reference["inlet_values"])
        x, y = [np.unique(xy[:, axis]) for axis in (0, 1)]
        field = truth[:, :2].reshape(len(x), len(y), 2)
        # No slip gives exact values at the two stationary walls.
        padded = np.zeros((len(x), len(y) + 2, 2))
        padded[:, 1:-1] = field
        interpolator = RegularGridInterpolator((x, np.r_[0, y, 1]), padded, bounds_error=True)
        def velocity(point):
            if name == "parabolic":
                return np.array([6 * point[1] * (1 - point[1]), 0])
            return interpolator(np.asarray(point)[None])[0]

        tracks_by_noise = {0: [], .0002: []}
        launches = []
        generator = np.random.default_rng(28431)
        for index, release in enumerate((5 / 30, 5 / 20, 5 / 10), 1):
            initial = np.array([release, 0, 0, 6.])
            def rhs(time, state):
                q = np.clip(state[:2], [x[0], 0], [x[-1], 1])
                return np.r_[state[2:], (velocity(q) - state[2:]) / .42]
            def hit(time, state):
                return 1 - state[1]
            hit.terminal = True
            hit.direction = -1
            solution = solve_ivp(rhs, (0, 1), initial, events=hit,
                                 dense_output=True, rtol=2e-10, atol=2e-12, max_step=.002)
            assert solution.success and len(solution.t_events[0]) == 1
            duration = float(solution.t_events[0][0])
            time = np.linspace(0, duration, 81)
            state = solution.sol(time).T
            state[0] = initial
            state[-1, 1] = 1.
            np.savetxt(directory / f"clean_{index}.csv", np.column_stack([time, state]),
                       delimiter=",", header="t,x,y,vx,vy", comments="")
            noisy = state[:, :2] + generator.normal(0, .0002, (81, 2))
            noisy[[0, -1]] = state[[0, -1], :2]
            assert np.all(noisy[:, 1] >= 0) and np.all(noisy[:, 1] <= 1)
            np.savetxt(directory / f"noisy_{index}.csv", np.column_stack([time, noisy]),
                       delimiter=",", header="t,x,y", comments="")
            for noise, observed in ((0, state[:, :2]), (.0002, noisy)):
                tracks_by_noise[noise].append(Track(f"particle_{index}", time, observed, [0, 6], .42))
            launches.append(dict(x_initial=release, x_contact=float(state[-1, 0]),
                                 contact_time=duration, final_velocity=state[-1, 2:].tolist()))

        yy = np.linspace(0, 1, 4097)
        target = inlet.spline(yy)
        results = []
        for noise, tracks in tracks_by_noise.items():
            folder = directory / ("clean" if noise == 0 else "noisy")
            folder.mkdir(exist_ok=True)
            all_data = estimator.data(tracks)
            for count in (1, 2, 3):
                report_path = folder / f"N{count}.json"
                if report_path.exists():
                    results.append(json.loads(report_path.read_text()))
                    continue
                data = {key: value[:count] for key, value in all_data.items()}
                start = np.zeros(31)
                candidates = []
                for label, modes, initial in (("coarse", 8, start), ("fine", 30, None),
                                               ("fine_second_start", 30, start)):
                    if initial is None:
                        initial = np.array(candidates[0]["theta"])
                    if label == "fine_second_start":
                        initial = np.random.default_rng(71103).normal(0, .015, 31)
                        initial[-1] = 0
                    mask = np.arange(30) < modes
                    def objective(theta):
                        loss, gradient = estimator.loss(theta, data, jnp.asarray(mask), 1e-8, 0.)
                        return float(loss), np.asarray(gradient, dtype=float)
                    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                                   bounds=[(-1.5, 1.5) if active else (0, 0) for active in mask]
                                          + [(np.log(.5), np.log(1.5))],
                                   options=dict(maxiter=1000, ftol=1e-13, gtol=1e-7, maxls=40))
                    z, speed, re = estimator.values(fit.x)
                    candidates.append(dict(label=label, theta=fit.x.tolist(),
                                           objective=float(fit.fun), iterations=int(fit.nit),
                                           converged=bool(fit.success), message=str(fit.message),
                                           positive=estimator.model.builder.minimum(z) >= -1e-8))
                selected = min((c for c in candidates if c["positive"]), key=lambda c: c["objective"])
                estimate = estimator.inlet(selected["theta"], yy)
                error = np.linalg.norm(estimate - target) / np.linalg.norm(target)
                z, speed, re = estimator.values(selected["theta"])
                replays = estimator.replays(selected["theta"], tracks[:count])
                replay_scores = []
                for index, (track, replay) in enumerate(zip(tracks, replays), 1):
                    residual = replay["position"] - track.position[:len(replay["time"])]
                    replay_scores.append(dict(particle=index, completed=bool(replay["completed"]),
                                              samples=len(residual),
                                              coordinate_rmse=float(np.sqrt(np.mean(residual ** 2))),
                                              max_distance=float(np.max(np.linalg.norm(residual, axis=1))),
                                              boundary_exit_time=replay["boundary_exit_time"]))
                    np.savetxt(folder / f"N{count}_replay_{index}.csv",
                               np.column_stack([replay["time"], replay["position"]]),
                               delimiter=",", header="t,x,y", comments="")
                # Calculate field error only after the inverse fit has been selected.
                profile = estimator.model.builder.arrays(z)
                batch = {key: value[None] for key, value in profile.items()}
                prediction = np.concatenate([
                    np.asarray(estimator.model.functions["fields"](
                        estimator.model.params, batch, re[None], part[None]))[0]
                    for part in np.array_split(xy, 15)
                ])
                prediction[:, :2] *= float(speed)
                prediction[:, 2] *= float(speed) ** 2
                delta = prediction - truth
                scores = dict(
                    velocity_relative_l2=float(np.linalg.norm(delta[:, :2]) / np.linalg.norm(truth[:, :2])),
                    pressure_relative_l2=float(np.linalg.norm(delta[:, 2]) / np.linalg.norm(truth[:, 2])),
                )
                row = dict(profile=name, N=count, noise_std=noise, inlet_relative_l2=float(error),
                           mean_speed=float(speed), selected=selected, candidates=candidates,
                           replay=replay_scores, **scores)
                save(report_path, row)
                np.savetxt(folder / f"N{count}_inlet.csv",
                           np.column_stack([yy, target, estimate]), delimiter=",",
                           header="y,truth,estimated", comments="")
                results.append(row)
                print(name, "noise", noise, "N", count, "inlet%", round(100 * error, 3),
                      "field%", round(100 * scores["velocity_relative_l2"], 3), flush=True)
        save(directory / "summary.json", dict(profile=name, launches=launches, results=results,
             reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
