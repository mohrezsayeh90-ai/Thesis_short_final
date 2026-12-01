"""Refine ages/streamwise speeds while exactly inverting the learned endpoint.

This improves a frozen discrete-search schedule. The acceptance decision still
comes exclusively from the original independent full-clock replay protocol.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import brentq, least_squares

from run import COMMIT, OUTPUT, WEIGHT


def refine(engine, case, release, ages, sides, targets, sweeps=12, flip_sides=False):
    """Coordinate refinement on an exact learned-endpoint parametrization."""
    reserve = .0273
    n = len(ages)
    rng = np.random.default_rng(47)
    history = []

    def state(i, age, vx):
        b = engine.basis(age)
        y0 = release[i, 1]
        vy = (targets[i, 1]-y0)/(age+b[4]/engine.domain['interior_vy0'][1])
        r = np.array([0., y0, vx, vy])
        r[0] = targets[i, 0]-engine.position(r, age)[0]
        return r

    def distances(i, age, r, samples=161):
        other = np.delete(np.arange(n), i)
        back = np.minimum(age, ages[other])[:, None]*np.linspace(0, 1, samples)
        own = engine.position(r, age-back)
        rivals = engine.position(release[other, None, :], ages[other, None]-back)
        return other, np.linalg.norm(own-rivals, axis=-1)

    def minima():
        return np.array([distances(i, ages[i], release[i])[1].min() for i in range(n)])

    for sweep in range(sweeps):
        current = minima()
        troubled = np.flatnonzero(current < reserve-1e-7)
        history.append(dict(sweep=sweep, sampled_minimum=float(current.min()), active=len(troubled)))
        print('continuous', sweep, history[-1], flush=True)
        if not len(troubled):
            break
        changed = False
        for i in rng.permutation(troubled):
            def objective(z):
                age, vx = z
                r = state(i, age, vx)
                d = distances(i, age, r)[1]
                collision = np.maximum(0., reserve-d).ravel()/reserve
                # The learned endpoint stays fixed; only launch admissibility
                # requires a penalty in these two continuous coordinates.
                bounds = np.array([max(0., -r[0]), max(0., r[0]-2.2)])*100
                return np.r_[collision, bounds]
            original, original_age = release[i].copy(), ages[i]
            best_release, best_age = original.copy(), original_age
            old = objective([original_age, original[2]])
            best_cost = old@old
            heights = [original[1], .30-original[1]] if flip_sides else [original[1]]
            for y0 in heights:
                release[i, 1] = y0
                dy = abs(targets[i, 1]-y0)
                response = lambda a: a+engine.basis(a)[4]/engine.domain['interior_vy0'][1]
                lo, hi = case['min_age'], case['max_age']
                if dy/response(lo)>1.2:
                    lo = brentq(lambda a: response(a)-dy/1.2, lo, hi)+1e-9
                if dy/response(hi)<.15:
                    hi = brentq(lambda a: response(a)-dy/.15, lo, hi)-1e-9
                initial = np.clip([original_age, original[2]], [lo+1e-10, -.4+1e-10], [hi-1e-10, 1.5-1e-10])
                result = least_squares(objective, initial, bounds=([lo, -.4], [hi, 1.5]),
                                       max_nfev=60, ftol=1e-9, xtol=1e-9, gtol=1e-8,
                                       diff_step=1e-5, x_scale=[.5, 1.])
                trial = state(i, *result.x)
                cost = result.fun@result.fun
                if cost < best_cost-1e-14 and 0<=trial[0]<=2.2:
                    best_release, best_age, best_cost = trial, result.x[0], cost
                    changed = True
            release[i], ages[i] = best_release, best_age
        if not changed:
            break
    return release, ages, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path, required=True)
    parser.add_argument('--trial', required=True)
    parser.add_argument('--sweeps', type=int, default=12)
    parser.add_argument('--flip-sides', action='store_true')
    args = parser.parse_args()
    root = args.research_root.resolve()
    sys.path.insert(0, str(root))
    import hashlib
    import subprocess
    import torch
    from parametric_particle_pinn.model import load_checkpoint
    from parametric_particle_pinn.thesis_results.backend import DirectPINN
    from parametric_particle_pinn.thesis_results.formation import replay
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == COMMIT
    checkpoint = root/'parametric_particle_pinn/results/cpu/best.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == WEIGHT
    torch.set_num_threads(1)
    model = load_checkpoint(checkpoint)
    engine = DirectPINN(model)
    source = OUTPUT/'trials'/args.trial
    metadata = json.loads((source/'case.json').read_text())
    metadata['initial_trial'] = args.trial
    metadata['continuous_search'] = dict(sweeps=args.sweeps, samples=161, reserve=.0273, max_nfev_per_particle=60,
                                       allow_side_flip=args.flip_sides)
    case = metadata['case']
    case['id'] += f'_continuous{args.sweeps}' + ('_flip' if args.flip_sides else '')
    folder = OUTPUT/'trials'/case['id']
    if (folder/'metrics.json').exists():
        print('existing replay retained', flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'case.json').write_text(json.dumps(metadata, indent=2)+'\n')
    with np.load(source/'trajectories.npz') as data:
        releases = data['release'].copy()
        ages = data['age_at_target'].copy()
    targets = np.asarray(case['targets'])
    sides = (releases[:, 1]>.15).astype(int)
    start = perf_counter()
    releases, ages, history = refine(engine, case, releases, ages, sides, targets, args.sweeps, args.flip_sides)
    (folder/'optimization.json').write_text(json.dumps(history, indent=2)+'\n')
    sides = (releases[:, 1]>.15).astype(int)
    result = replay(engine, model, case, folder, releases, ages, sides, targets)
    result.update(case_id=case['id'], engine='direct_particle_pinn', replay='analytical_stokes_dop853',
                  elapsed_seconds=perf_counter()-start)
    (folder/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    print(case['id'], result['status'], result['reasons'], result['methods']['dop853']['minimum']['distance'], flush=True)


if __name__ == '__main__':
    main()
