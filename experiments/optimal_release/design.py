"""Average local D-optimal design for up to six timestamped particle releases."""
import argparse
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
FRACTIONS = [1/1000, 1/300, 1/100, 1/60, 1/30, 1/20, 1/10, 1/5, 1/3, 1/2, .8]
SHA = "e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def imports(flow):
    sys.path[:0] = [str(flow), str(ROOT / "experiments/inverse_rewrite"),
                   str(ROOT / "experiments/soap_particle_count")]
    import jax
    jax.config.update("jax_enable_x64", True)


def make_velocity(reference_path, name):
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator
    from flow_operator.profiles import Inlet
    with np.load(reference_path) as saved:
        xy, truth = saved["xy"], saved["reference"]
        inlet = Inlet.from_samples(saved["inlet_y"], saved["inlet_values"])
    x, y = [np.unique(xy[:, i]) for i in (0, 1)]
    # The physical inlet and stationary wall velocities are prescribed exactly.
    field = np.zeros((len(x) + 1, len(y) + 2, 2))
    field[1:, 1:-1] = truth[:, :2].reshape(len(x), len(y), 2)
    field[0, 1:-1, 0] = inlet.spline(y)
    interpolation = RegularGridInterpolator((np.r_[0, x], np.r_[0, y, 1]), field, bounds_error=True)
    def velocity(point):
        if name == "parabolic":
            return np.array([6 * point[1] * (1 - point[1]), 0.])
        return interpolation(np.asarray(point)[None])[0]
    return velocity, float(x[-1]), inlet


def generate_track(velocity, xmax, x0, angle):
    import numpy as np
    from scipy.integrate import solve_ivp
    from flow_reconstruction.particles import Track
    radians = np.deg2rad(angle)
    v0 = 6 * np.array([np.cos(radians), np.sin(radians)])
    if angle == 90:
        v0[0] = 0
    def rhs(time, state):
        point = np.clip(state[:2], [0, 0], [xmax, 1])
        return np.r_[state[2:], (velocity(point) - state[2:]) / .42]
    events = []
    for axis, boundary, sign in ((0, 0., 1), (0, xmax, -1), (1, 1., -1), (1, 0., 1)):
        def event(time, state, axis=axis, boundary=boundary, sign=sign):
            return sign * (state[axis] - boundary)
        event.terminal = True
        event.direction = -1
        events.append(event)
    solution = solve_ivp(rhs, (0, 1.2), np.r_[x0, 0, v0], events=events,
                         dense_output=True, rtol=2e-10, atol=2e-12, max_step=.002)
    if not solution.success:
        raise RuntimeError(solution.message)
    time = np.linspace(0, solution.t[-1], 81)
    state = solution.sol(time).T
    state[0, :2] = [x0, 0]
    state[:, :2] = np.clip(state[:, :2], [0, 0], [xmax, 1])
    track = Track("release", time, state[:, :2], v0, .42)
    event = next((name for name, hit in zip(("inlet", "reference_domain_end", "opposite_wall", "release_wall"),
                 solution.t_events) if len(hit)), "horizon")
    return track, state, event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/optimal_release")
    args = parser.parse_args()
    imports(args.flow)
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize
    from estimator import Estimator
    checkpoint = args.flow / "reports/experiments/soap_cosine_200k/final_checkpoint.npz"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == SHA
    estimator = Estimator(checkpoint)
    builder = estimator.model.builder
    heights = builder.y[1:-1]
    cosine = jnp.asarray(np.cos(np.pi * heights[:, None] * np.arange(1, 31)))
    def projection_loss(theta, target):
        z = 4 * jnp.tanh((cosine @ theta) / 4)
        raw = jnp.asarray(builder.base) * jnp.exp(jnp.pad(z, (1, 1)))
        values = raw / (builder.mass @ raw)
        return jnp.mean((builder.dense @ values - target) ** 2)
    projection = jax.jit(jax.value_and_grad(projection_loss))
    sensitivity = jax.jit(jax.jacfwd(estimator.residual, argnums=0))
    nominal, functions = {}, {}
    for name in NAMES:
        path = args.references / name / "reference.npz"
        velocity, xmax, inlet = make_velocity(path, name)
        target = jnp.asarray(inlet.spline(np.asarray(builder.dense_y)))
        def objective(theta):
            value, gradient = projection(theta, target)
            return float(value), np.asarray(gradient, dtype=float)
        result = minimize(objective, np.zeros(30), jac=True, method="L-BFGS-B",
                          bounds=[(-1.5, 1.5)] * 30,
                          options=dict(maxiter=1000, ftol=1e-13, gtol=1e-8))
        nominal[name] = np.r_[result.x, 0]
        functions[name] = velocity, xmax
    matrices = {}
    output = args.output
    def information(fraction, angle):
        key = f"x{fraction:.9f}_a{angle}"
        if key in matrices:
            return matrices[key]
        storage = output / "design_cache" / (key + ".npz")
        if storage.exists():
            with np.load(storage) as saved:
                matrices[key] = saved["matrices"]
            return matrices[key]
        information_matrices = []
        geometry = {}
        for name in NAMES:
            track, state, event = generate_track(*functions[name], 5 * fraction, angle)
            data = estimator.data([track])
            jacobian = np.asarray(sensitivity(jnp.asarray(nominal[name]), data)).reshape(-1, 31)
            # Fixed coordinate noise and prior standard deviation of 0.1 per mode.
            scaled = jacobian * (.1 / .0002)
            information_matrices.append(scaled.T @ scaled)
            geometry[name] = dict(duration=float(track.time[-1]), event=event,
                                  final_position=track.position[-1].tolist())
        value = np.stack(information_matrices)
        storage.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(storage, matrices=value)
        save(storage.with_suffix(".json"), geometry)
        matrices[key] = value
        print("DESIGN", key, flush=True)
        return value

    identity = np.eye(31)[None]
    def score(value):
        signs, determinants = np.linalg.slogdet(identity + value)
        assert np.all(signs > 0)
        return float(np.mean(determinants))

    angle_rows = []
    for angle in range(0, 181, 15):
        if angle in (0, 180):
            angle_rows.append(dict(angle=angle, admissible=False, score=None))
            continue
        value = information(1 / 30, angle)
        angle_rows.append(dict(angle=angle, admissible=True, score=score(value)))
    best_angle = max((r for r in angle_rows if r["admissible"]), key=lambda r:r["score"])["angle"]
    save(output / "local_information_angle_scan.json", dict(rows=angle_rows, best_angle=best_angle))
    position_rows = []
    for fraction in FRACTIONS:
        value = information(fraction, best_angle)
        position_rows.append(dict(x_over_L=fraction, score=score(value)))
    save(output / "local_information_position_scan.json", dict(angle=best_angle, rows=position_rows))
    current = np.zeros((10, 31, 31))
    selected = []
    for count in range(1, 7):
        scans = []
        for fraction in FRACTIONS:
            if fraction in [r["x_over_L"] for r in selected]:
                continue
            value = information(fraction, best_angle)
            scans.append(dict(x_over_L=fraction, score=score(current + value)))
        choice = max(scans, key=lambda r:r["score"])
        gain = choice["score"] - score(current)
        current += information(choice["x_over_L"], best_angle)
        selected.append(dict(N=count, angle=best_angle, x_over_L=choice["x_over_L"],
                             score=choice["score"], gain=gain, candidate_scores=scans))
        print("SELECTED", selected[-1], flush=True)
    save(output / "design.json", dict(
        checkpoint_sha256=SHA, speed=6, stokes=.42, initial_y=0, time_samples=81,
        noise_std=.0002, prior_std=.1, profiles=NAMES, fractions=FRACTIONS,
        angle_scan_x_over_L=1/30, angle_reference="positive downstream x axis",
        criterion="Mean logdet(I + sum J.T J * prior_std^2/noise_std^2), local integral-residual sensitivity",
        selection="Angle scan at L/30, then greedy distinct x positions at the fixed winning angle",
        nominal_projection="The ten benchmark inlet profiles, projected on the 30-mode inverse representation",
        reference_reynolds=30, selected=selected,
        limitation="Local information and a finite candidate grid; not a global optimum or held-out profile test",
        vertical_baseline=[1/30, 1/20, 1/10, 1/7.5, 1/5, 1/3],
    ))


if __name__ == "__main__":
    main()
