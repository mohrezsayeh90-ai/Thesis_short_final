"""Greedy benchmark-average reconstruction-error search on a finite release grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from design import ROOT, NAMES, FRACTIONS, save, imports, make_velocity, generate_track, SHA

OUTPUT = ROOT / "results/optimal_release"


def worker(args):
    import numpy as np
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {allowed[args.worker]})
    imports(args.flow)
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from estimator import Estimator
    from flow_reconstruction.particles import Track
    checkpoint = args.flow / "reports/experiments/soap_cosine_200k/final_checkpoint.npz"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == SHA
    estimator = Estimator(checkpoint)
    tasks = json.loads((OUTPUT / args.stage / "tasks.json").read_text())
    for name in NAMES[args.worker::4]:
        velocity, xmax, inlet = make_velocity(args.references / name / "reference.npz", name)
        yy = np.linspace(0, 1, 4097)
        truth = inlet.spline(yy)
        cache = {}
        for task in tasks:
            path = OUTPUT / args.stage / task["label"] / (name + ".json")
            if path.exists():
                continue
            parts = []
            for index, (fraction, angle) in enumerate(task["plan"]):
                key = (fraction, angle, index)
                if key not in cache:
                    track, state, event = generate_track(velocity, xmax, fraction * 5, angle)
                    rng = np.random.default_rng(28431 + index)
                    observed = track.position + rng.normal(0, .0002, track.position.shape)
                    observed[[0, -1]] = track.position[[0, -1]]
                    # Keep the draw in the physical domain using independent redraws.
                    for attempt in range(100):
                        invalid = (observed[:, 0] < 0) | (observed[:, 1] < 0) | (observed[:, 1] > 1)
                        if not invalid.any():
                            break
                        observed[invalid] = track.position[invalid] + rng.normal(0, .0002, (invalid.sum(), 2))
                    else:
                        raise RuntimeError("Observation noise left the domain")
                    measured = Track("screen", track.time, observed, track.initial_velocity, .42)
                    cache[key] = estimator.data([measured])
                parts.append(cache[key])
            data = {key: jnp.concatenate([part[key] for part in parts]) for key in parts[0]}
            candidates = []
            for label, modes in (("coarse", 8), ("fine", 30)):
                initial = np.zeros(31) if not candidates else np.asarray(candidates[0]["theta"])
                mask = jnp.asarray(np.arange(30) < modes)
                def objective(theta):
                    value, gradient = estimator.loss(theta, data, mask, 1e-8, 0.)
                    return float(value), np.asarray(gradient, dtype=float)
                fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                               bounds=[(-1.5, 1.5) if i < modes else (0, 0) for i in range(30)]
                                      + [(np.log(.5), np.log(1.5))],
                               options=dict(maxiter=400, ftol=1e-12, gtol=1e-7, maxls=40))
                z, speed, re = estimator.values(fit.x)
                candidates.append(dict(label=label, theta=fit.x.tolist(), objective=float(fit.fun),
                                       converged=bool(fit.success), iterations=int(fit.nit),
                                       positive=estimator.model.builder.minimum(z) >= -1e-8))
            selected = min((c for c in candidates if c["positive"]), key=lambda c:c["objective"])
            estimate = estimator.inlet(selected["theta"], yy)
            error = float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))
            save(path, dict(profile=name, error=error, selected=selected, candidates=candidates))
            print(args.stage, name, task["label"], round(error * 100, 3), flush=True)


def stage(args, name, tasks):
    import numpy as np
    save(OUTPUT / name / "tasks.json", tasks)
    workers = []
    streams = []
    for index in range(4):
        stream = (OUTPUT / name / f"worker{index}.log").open("w")
        streams.append(stream)
        command = [sys.executable, __file__, "--flow", str(args.flow),
                   "--references", str(args.references), "--stage", name, "--worker", str(index)]
        workers.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
    for process in workers:
        if process.wait() != 0:
            raise RuntimeError(f"{name} worker failed")
    for stream in streams:
        stream.close()
    scores = []
    for task in tasks:
        errors = [json.loads((OUTPUT / name / task["label"] / (profile + ".json")).read_text())["error"]
                  for profile in NAMES]
        scores.append(dict(**task, mean_error=float(np.mean(errors)), max_error=max(errors),
                           per_profile=dict(zip(NAMES, errors))))
    save(OUTPUT / name / "scores.json", scores)
    best = min(scores, key=lambda row:row["mean_error"])
    print("BEST", name, best["label"], 100 * best["mean_error"], flush=True)
    return best, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--stage")
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args)
        return
    angle_tasks = [dict(label=f"a{angle:03d}", plan=[[1/30, angle]])
                   for angle in range(15, 180, 15)]
    best, scores = stage(args, "empirical_angles", angle_tasks)
    angle = best["plan"][0][1]
    position_tasks = [dict(label=f"x{index:02d}", plan=[[fraction, angle]])
                      for index, fraction in enumerate(FRACTIONS)]
    best, scores = stage(args, "empirical_positions", position_tasks)
    selected = [best["plan"][0]]
    records = [dict(N=1, angle=angle, x_over_L=selected[0][0], mean_screen_error=best["mean_error"])]
    for count in range(2, 7):
        tasks = [dict(label=f"x{index:02d}", plan=selected + [[fraction, angle]])
                 for index, fraction in enumerate(FRACTIONS) if fraction not in [p[0] for p in selected]]
        best, scores = stage(args, f"empirical_N{count}", tasks)
        selected = best["plan"]
        records.append(dict(N=count, angle=angle, x_over_L=selected[-1][0], mean_screen_error=best["mean_error"]))
    # Recheck launch direction after moving the first particle near the inlet.
    tasks = [dict(label=f"a{a:03d}", plan=[[records[0]["x_over_L"], a]])
             for a in range(15, 180, 15)]
    refined, scores = stage(args, "refined_angles", tasks)
    if refined["plan"][0][1] != angle:
        angle = refined["plan"][0][1]
        tasks = [dict(label=f"x{index:02d}", plan=[[fraction, angle]])
                 for index, fraction in enumerate(FRACTIONS)]
        best, scores = stage(args, "refined_positions", tasks)
        selected = [best["plan"][0]]
        records = [dict(N=1, angle=angle, x_over_L=selected[0][0], mean_screen_error=best["mean_error"])]
        for count in range(2, 7):
            tasks = [dict(label=f"x{index:02d}", plan=selected + [[fraction, angle]])
                     for index, fraction in enumerate(FRACTIONS) if fraction not in [p[0] for p in selected]]
            best, scores = stage(args, f"refined_N{count}", tasks)
            selected = best["plan"]
            records.append(dict(N=count, angle=angle, x_over_L=selected[-1][0], mean_screen_error=best["mean_error"]))
    path = OUTPUT / "design.json"
    design = json.loads(path.read_text())
    design.setdefault("information_only_selected", design["selected"])
    design["selected"] = records
    design["selection"] = "Greedy minimum arithmetic mean inlet error over the ten benchmark profiles, noisy screening with 400 iterations; angle and location scans, direction recheck near the inlet, then conditional additions."
    design.setdefault("information_criterion", design["criterion"])
    design["criterion"] = "Arithmetic mean relative inlet L2 error over ten benchmark profiles, evaluated after each track-only inverse fit."
    design["offline_benchmark_design"] = True
    design["verification_noise_initialization"] = 91027
    design["screening_noise_std"] = .0002
    design["screening_limitations"] = "Same benchmark ensemble is used for offline design and assessment; local optimization and a finite release grid."
    save(path, design)


if __name__ == "__main__":
    main()
