"""Reproducible frozen-operator geometry-only particle-count campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "baseline"))
import study
import jax
import jax.numpy as jnp
from flow_operator.model import context
from flow_operator.profiles import Inlet
from flow_reconstruction_no_time.geometry import curve_metrics, resample_curve

ROOT = HERE.parents[1]
COUNTS = (2, 4, 6, 8, 10, 12)
SEEDS = (6418, 39421, 81206)
LAYOUTS = ("broad", "clustered")
BUDGET = 350
POINTS = 97
MODES = 12


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def releases(layout):
    if layout == "broad":
        heights = [.035, .070, .16, .28, .40, .46]
        lower = [3.8, 3.2, 2.4, 1.8, 1.3, 1.]
        upper = [3.8, 4.4, 2.4, 1.8, 1.3, 1.]
        x = [.003, .006, .009, .012, .015, .018]
    else:
        heights = [.46, .47, .48, .485, .49, .495]
        # Match each upper/lower particle's speed to the broad layout.
        lower = [3.8, 3.2, 2.4, 1.8, 1.3, 1.]
        upper = [3.8, 4.4, 2.4, 1.8, 1.3, 1.]
        x = [.003, .006, .009, .012, .015, .018]
    q, v = [], []
    for i, y in enumerate(heights):
        q.extend([[x[i], y], [x[i] + (.001 if i == 0 else .002), 1 - y]])
        v.extend([[0., lower[i]], [0., -upper[i]]])
    return np.array(q), np.array(v)


def trajectory(field, q0, v0):
    def rhs(t, state):
        q = np.clip(state[:2], [0., 0.], [5., 1.])
        return np.r_[state[2:], (np.asarray(field(q)).reshape(2) - state[2:]) / study.ST]
    events = []
    # The same safe spatial stopping rule applies to every profile and layout.
    for axis, boundary, sign in [(0, .6, -1), (1, .025, 1), (1, .975, -1)]:
        def event(t, state, axis=axis, boundary=boundary, sign=sign):
            return sign * (state[axis] - boundary)
        event.terminal = True
        event.direction = -1
        events.append(event)
    solution = solve_ivp(rhs, (0., 15.), np.r_[q0, v0], method="DOP853",
                         events=events, dense_output=True, rtol=2e-8, atol=2e-10,
                         max_step=.05)
    if not solution.success:
        raise RuntimeError(solution.message)
    hit = next((i for i, t in enumerate(solution.t_events) if len(t)), None)
    duration = float(solution.t[-1])
    positions = solution.sol(np.linspace(0, duration, 401))[:2].T
    return positions, dict(
        completed=hit is not None, duration=duration,
        stopping_event=("axial_plane", "lower_observation_margin",
                        "upper_observation_margin")[hit] if hit is not None else "time_limit",
        wall_contact=bool(np.any(positions[:, 1] <= 0) or np.any(positions[:, 1] >= 1)),
        solver_evaluations=int(solution.nfev),
    )


def observations(reference, layout, seed, noise):
    x, y = (np.unique(reference["xy"][:, i]) for i in range(2))
    velocity = RegularGridInterpolator(
        (x, y), reference["reference"][:, :2].reshape(len(x), len(y), 2),
        bounds_error=False, fill_value=None)
    q0, v0 = releases(layout)
    clean, raw, smoothed, events = [], [], [], []
    from scipy.signal import savgol_filter
    for i, (q, v) in enumerate(zip(q0, v0, strict=True)):
        curve, event = trajectory(velocity, q, v)
        if not event["completed"] or event["wall_contact"]:
            raise RuntimeError(f"Invalid reference observation {layout} particle {i}")
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        measured = curve + rng.normal(0, noise, curve.shape)
        measured[0] = curve[0]
        if np.any(measured < 0) or np.any(measured[:, 1] > 1):
            raise RuntimeError("Noise moved an observation outside the channel")
        processed = measured
        if noise:
            processed, _ = resample_curve(measured, 257)
            processed = savgol_filter(processed, 7, 2, axis=0)
            processed[0] = curve[0]
        clean.append(curve)
        raw.append(measured)
        smoothed.append(resample_curve(processed, POINTS)[0])
        events.append(event)
    return (np.array(clean), np.array(raw), np.array(smoothed), events)


class CampaignInverse(study.Inverse):
    def fit_campaign(self, curves, velocity, method, warm):
        delta = np.diff(curves, axis=1)
        ds = np.linalg.norm(delta, axis=-1)
        if np.any(ds <= 0):
            raise ValueError("Degenerate observed segment")
        xy = (curves[:, 1:] + curves[:, :-1]) / 2
        basis = np.asarray(self.cached.basis_velocity(
            jnp.asarray(xy.reshape(-1, 2)))).reshape(*xy.shape, -1)
        values = tuple(jnp.asarray(v) for v in
                       (curves, velocity, xy, basis, ds, delta / ds[..., None]))
        b0 = np.zeros(self.modes + 1)
        # Match the entire frozen operator at candidate-dependent query points.
        for test in (b0, np.r_[np.full(self.modes, .01), np.log(1.05)]):
            _, speed, profile = self.profile_values(test)
            branch = context(self.f.params, profile, 30 * speed, self.f.operator.config)
            expected = speed * self.original_velocity(
                branch, profile, 30 * speed, jnp.asarray(xy[0, :8]))
            actual = self.velocity(test, values[2], values[3])[0, :8]
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
        bounds = [(-1.5, 1.5)] * self.modes + [(np.log(.5), np.log(1.5))]
        if method == "joint":
            dt = np.asarray(self.dynamic_clock(
                self.velocity(b0, values[2], values[3]), values[4], values[5], values[1]))
            rates = np.log(np.linalg.norm(velocity, axis=1)[:, None] * dt / ds)
            controls = np.stack([np.interp(np.linspace(0, 1, 7)[1:],
                                          np.linspace(0, 1, len(row)), row)
                                 for row in rates])
            b0 = np.r_[b0, controls.ravel()]
            bounds += [(-2., 4.)] * (6 * len(curves))
        neutral = b0.copy()
        perturbed = b0.copy()
        perturbed[:self.modes] += np.random.default_rng(551).normal(0, .035, self.modes)
        if warm is None:
            third = b0.copy()
            third[:self.modes] += np.random.default_rng(552).normal(0, .035, self.modes)
            starts = [("neutral", neutral), ("neutral_551", perturbed),
                      ("neutral_552", third)]
        else:
            third = b0.copy()
            third[:len(warm)] = warm
            starts = [("warm_previous_count", third), ("neutral", neutral),
                      ("neutral_551", perturbed)]

        def objective(theta):
            loss, gradient = self.value_and_grad(theta, *values, method)
            if not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite inverse objective")
            return float(loss), np.asarray(gradient)
        candidates, fits = [], []
        for label, initial in starts:
            history = []
            def callback(theta):
                history.append(objective(theta)[0])
            fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                           bounds=bounds, callback=callback,
                           options=dict(maxiter=BUDGET, ftol=1e-11, gtol=1e-6,
                                        maxcor=25))
            shape, _, _ = self.profile_values(fit.x[:self.modes + 1])
            minimum = self.f.builder.minimum(shape)
            valid = bool(minimum >= -1e-8 and np.isfinite(fit.fun))
            candidates.append(dict(
                start=label, objective=float(fit.fun), iterations=int(fit.nit),
                evaluations=int(fit.nfev), converged=bool(fit.success),
                status=str(fit.message), status_code=int(fit.status),
                spline_minimum=float(minimum), valid=valid, budget=BUDGET,
                theta=fit.x.tolist(), history=history))
            fits.append(fit)
        valid = [i for i, c in enumerate(candidates) if c["valid"]]
        if not valid:
            raise RuntimeError("No physically valid optimization candidate")
        index = min(valid, key=lambda i: candidates[i]["objective"])
        theta = fits[index].x
        b = theta[:self.modes + 1]
        if method == "projected":
            dt = self.dynamic_clock(self.velocity(b, values[2], values[3]),
                                    values[4], values[5], values[1])
        else:
            dt = self.joint_dt(jnp.asarray(theta[self.modes + 1:].reshape(-1, 6)),
                               values[4], values[1])
        return theta, np.asarray(dt).sum(axis=1), candidates, index


def evaluate(solver, theta, reference, clean, q0, v0):
    shape, speed, profile = solver.profile_values(theta[:solver.modes + 1])
    branch = context(solver.f.params, profile, 30 * speed, solver.f.operator.config)
    def velocity(point):
        return np.asarray(solver.full_field(
            branch, profile, 30 * speed, jnp.asarray(point)))[:2] * float(speed)
    ys = np.linspace(0, 1, 4097)
    truth = Inlet.from_samples(reference["inlet_y"], reference["inlet_values"]).spline(ys)
    recovered = solver.f.builder.inlet(shape).spline(ys) * float(speed)
    predicted = np.concatenate([
        np.asarray(solver.full_batch(branch, profile, 30 * speed, jnp.asarray(block)))
        for block in np.array_split(reference["xy"], 12)])
    predicted *= np.array([speed, speed, speed**2], dtype=float)
    replay, metrics = [], []
    for target, position, launch in zip(clean, q0, v0, strict=True):
        path, event = trajectory(velocity, position, launch)
        # The baseline CSV uses the clean run's arc-resampled reference curves.
        target, _ = resample_curve(target, POINTS)
        metrics.append(dict(**event, **curve_metrics(target, path)))
        replay.append(path)
    errors = [100 * m["symmetric_distance_rmse_H"] for m in metrics]
    difference = predicted - reference["reference"]
    numbers = dict(
        inlet_error_percent=float(100*np.linalg.norm(recovered-truth)/np.linalg.norm(truth)),
        median_path_error_percent_H=float(np.median(errors)),
        max_path_error_percent_H=float(max(errors)),
        velocity_error_percent=float(100*np.linalg.norm(difference[:, :2]) /
                                     np.linalg.norm(reference["reference"][:, :2])),
        pressure_error_percent=float(100*np.linalg.norm(difference[:, 2]) /
                                     np.linalg.norm(reference["reference"][:, 2])),
        mean_speed=float(speed), reynolds=float(30*speed),
        complete_replay=all(m["completed"] and not m["wall_contact"] for m in metrics),
        replay_metrics=metrics)
    arrays = dict(y=ys, inlet_reference=truth, inlet_recovered=recovered,
                  replay=np.array(replay), field_xy=reference["xy"],
                  field_prediction=predicted)
    return numbers, arrays


def run(options):
    checkpoint = Path(options.checkpoint)
    hashes = json.loads((HERE / "baseline/input_hashes.json").read_text())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == study.SHA
    for name in study.PROFILES:
        source = Path(options.references) / f"{name}.npz"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes["input_sha256"][source.name]
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(counts=list(COUNTS), noise_seeds=list(SEEDS),
                  noise_sigma_H=.0002, layouts={k:dict(position=releases(k)[0].tolist(),
                                                      velocity=releases(k)[1].tolist())
                                               for k in LAYOUTS},
                  budget_per_start=BUDGET, starts=3, modes=MODES, points=POINTS,
                  checkpoint_sha256=study.SHA, method=options.method,
                  selection="Lowest inverse objective among nonnegative-inlet candidates",
                  stopping="First of x=0.6H, y=0.025H, y=0.975H; 15 time-unit limit",
                  representative_profiles=list(study.PROFILES),
                  main_text_rule="At N=12 broad coverage, all three noisy seeds must have complete replay, nonnegative inlet, and inlet error <5%",
                  clock="Tangential Stokes dynamics" if options.method=="projected" else "Seven-knot latent clock",
                  source_input_hashes=hashes)
    config_path = out / "protocol.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config
    else:
        write_json(config_path, config)
    solver = CampaignInverse(checkpoint, MODES, POINTS)
    for name in options.profiles:
        with np.load(Path(options.references) / f"{name}.npz") as saved:
            reference = {k:saved[k] for k in saved.files}
        for layout in options.layouts:
            q0, v0 = releases(layout)
            for noise, seed in [(0., SEEDS[0]), *[(.0002, seed) for seed in SEEDS]]:
                clean, observed, curves, events = observations(reference, layout, seed, noise)
                warm = None
                for count in options.counts:
                    tag = f"{name}_{layout}_N{count}_noise{noise:g}_seed{seed}"
                    path = out / f"{tag}.json"
                    archive = out / f"{tag}.npz"
                    if path.exists() and archive.exists():
                        old = json.loads(path.read_text())
                        warm = np.array(old["theta"])
                        continue
                    started = time.perf_counter()
                    try:
                        theta, duration, candidates, selected = solver.fit_campaign(
                            curves[:count], v0[:count], options.method, warm)
                        numbers, arrays = evaluate(solver, theta, reference, clean[:count],
                                                  q0[:count], v0[:count])
                        warm = theta
                        np.savez_compressed(
                            archive, **arrays, clean=clean[:count],
                            observed_raw=observed[:count], observed_processed=curves[:count],
                            release_position=q0[:count], release_velocity=v0[:count],
                            estimated_duration=duration, theta=theta)
                        result = dict(
                            profile=name, layout=layout, count=count, noise_sigma_H=noise,
                            seed=seed, theta=theta.tolist(), candidates=candidates,
                            selected_start=selected, reference_events=events[:count],
                            estimated_duration=duration.tolist(), **numbers,
                            seconds=time.perf_counter()-started)
                        write_json(path, result)
                        print(tag, f"inlet={numbers['inlet_error_percent']:.3f}%",
                              f"path={numbers['median_path_error_percent_H']:.5g}%H",
                              f"seconds={result['seconds']:.1f}", flush=True)
                    except Exception as error:
                        write_json(out / f"{tag}.failure.json",
                                   dict(run=tag, error=repr(error),
                                        seconds=time.perf_counter()-started))
                        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--out", default=str(ROOT / "validation/untimed_extension/runs"))
    parser.add_argument("--profiles", nargs="+", choices=study.PROFILES, default=study.PROFILES)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=LAYOUTS)
    parser.add_argument("--counts", nargs="+", type=int, choices=COUNTS, default=COUNTS)
    parser.add_argument("--method", choices=("projected", "joint"), default="projected")
    run(parser.parse_args())
