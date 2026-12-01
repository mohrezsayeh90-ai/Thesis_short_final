"""Shared simulation and inverse fit for wall and interior release experiments."""

import json
import hashlib
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]


def setup(flow):
    sys.path[:0] = [
        str(flow),
        str(ROOT / "experiments/optimal_release"),
        str(ROOT / "experiments/inverse_rewrite"),
        str(ROOT / "experiments/soap_particle_count"),
    ]
    from design import imports, SHA

    imports(flow)
    from estimator import Estimator

    checkpoint = flow / "reports/experiments/soap_cosine_200k/final_checkpoint.npz"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == SHA
    return Estimator(checkpoint)


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def simulate(velocity, xmax, x0, height, speed):
    import numpy as np
    from scipy.integrate import solve_ivp
    from flow_reconstruction.particles import Track

    def rhs(t, state):
        q = np.clip(state[:2], [0, 0], [xmax, 1])
        return np.r_[state[2:], (velocity(q) - state[2:]) / 0.42]

    events = []
    for axis, bound, sign in ((0, 0, 1), (0, xmax, -1), (1, 0, 1), (1, 1, -1)):

        def event(t, state, axis=axis, bound=bound, sign=sign):
            return sign * (state[axis] - bound)

        event.terminal = True
        event.direction = -1
        events.append(event)
    sol = solve_ivp(
        rhs,
        (0, 1.2),
        [x0, height, 0, speed],
        events=events,
        dense_output=True,
        rtol=2e-10,
        atol=2e-12,
        max_step=0.002,
    )
    assert sol.success
    t = np.linspace(0, sol.t[-1], 81)
    state = sol.sol(t).T
    state[:, :2] = np.clip(state[:, :2], [0, 0], [xmax, 1])
    return Track("release", t, state[:, :2], [0, speed], 0.42), state


def noisy(track, seed):
    import numpy as np
    from flow_reconstruction.particles import Track

    rng = np.random.default_rng(seed)
    q = track.position + rng.normal(0, 0.0002, track.position.shape)
    q[[0, -1]] = track.position[[0, -1]]
    for attempt in range(100):
        bad = (q[:, 0] < 0) | (q[:, 1] < 0) | (q[:, 1] > 1)
        if not bad.any():
            break
        q[bad] = track.position[bad] + rng.normal(0, 0.0002, (bad.sum(), 2))
    else:
        raise RuntimeError("Noise left physical domain")
    return Track("measured", track.time, q, track.initial_velocity, 0.42)


def fit(estimator, tracks, truth, folder, iterations=1000):
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize

    path = folder / "fit.json"
    if path.exists():
        return json.loads(path.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    data = estimator.data(tracks)
    candidates = []
    labels = (
        (("coarse", 8), ("fine", 30))
        if iterations == 400
        else (("coarse", 8), ("fine", 30), ("fine_second", 30))
    )
    for label, modes in labels:
        initial = np.zeros(31)
        if label == "fine":
            initial = np.asarray(candidates[0]["theta"])
        if label == "fine_second":
            initial = np.random.default_rng(71103).normal(0, 0.015, 31)
            initial[-1] = 0
        mask = jnp.asarray(np.arange(30) < modes)

        def objective(theta):
            value, grad = estimator.loss(theta, data, mask, 1e-8, 0.0)
            return float(value), np.asarray(grad, dtype=float)

        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5) if k < modes else (0, 0) for k in range(30)]
            + [(np.log(0.5), np.log(1.5))],
            options=dict(maxiter=iterations, ftol=1e-13, gtol=1e-7, maxls=40),
        )
        z, mean, re = estimator.values(result.x)
        candidates.append(
            dict(
                label=label,
                theta=result.x.tolist(),
                objective=float(result.fun),
                iterations=int(result.nit),
                converged=bool(result.success),
                positive=estimator.model.builder.minimum(z) >= -1e-8,
            )
        )
    selected = min(
        (c for c in candidates if c["positive"]), key=lambda c: c["objective"]
    )
    yy = np.linspace(0, 1, 4097)
    estimate = estimator.inlet(selected["theta"], yy)
    reference = truth.spline(yy)
    error = float(np.linalg.norm(estimate - reference) / np.linalg.norm(reference))
    residual = np.asarray(estimator.residual(jnp.asarray(selected["theta"]), data))
    row = dict(
        N=len(tracks),
        error=error,
        selected=selected,
        candidates=candidates,
        integral_rmse=float(np.sqrt(np.mean(residual**2))),
    )
    save(path, row)
    if iterations != 400:
        np.savetxt(
            folder / "inlet.csv",
            np.column_stack([yy, reference, estimate]),
            delimiter=",",
            header="y,truth,estimated",
            comments="",
        )
    return row
