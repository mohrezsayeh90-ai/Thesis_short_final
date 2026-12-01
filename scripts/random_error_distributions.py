"""Reproducible pointwise error counts from matched field and trajectory data."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fitz
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'validation/random_error_distributions'
FIGURES = ROOT / 'figs/error_distributions'
SEED = 20261201
N = 1000
EDGES = np.array([0, 1, 3, 5, 10, 20, 50, 100, np.inf])
LABELS = ['0–1', '1–3', '3–5', '5–10', '10–20', '20–50', '50–100', '≥100', 'Near zero']
FIELDS = [('beta', 'Beta · Re 30'), ('flat', 'Near-flat · Re 70'),
          ('asymmetric', 'Asymmetric · Re 100')]
WALLS = [('14', 'Asymmetric waves'), ('15', 'Multiscale walls'),
         ('17', 'Variable wavelength'), ('19', 'Irregular splines'),
         ('20', 'Irregular Fourier walls')]
MAGNETIC = ['03_gaussian_pulse', '05_source_switch', '06_two_source_chirp',
            '07_offset_alternating']


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def error_values(predicted, reference, scale):
    denominator = np.abs(reference)
    eligible = denominator > 1e-12 * scale
    error = np.full(len(reference), np.nan)
    error[eligible] = 100 * np.abs(predicted[eligible] - reference[eligible]) / denominator[eligible]
    return error


def record_case(group, name, title, reference, predicted, components, locations, source, rng):
    assert reference.shape == predicted.shape
    assert np.isfinite(reference).all() and np.isfinite(predicted).all()
    available = len(reference)
    indices = rng.choice(available, size=N, replace=available < N)
    ref, pred = reference[indices], predicted[indices]
    scales = np.max(np.abs(reference), axis=0)
    errors = [error_values(pred[:, i], ref[:, i], scales[i]) for i in range(len(components))]
    if group.endswith('paths'):
        norm = np.linalg.norm(ref, axis=1)
        full_scale = float(np.linalg.norm(reference, axis=1).max())
        eligible = norm > 1e-12 * full_scale
        vector = np.full(N, np.nan)
        vector[eligible] = 100 * np.linalg.norm(pred[eligible] - ref[eligible], axis=1) / norm[eligible]
        errors.append(vector)
        components = [*components, 'position']
    summaries = []
    for component, values in zip(components, errors, strict=True):
        valid = values[np.isfinite(values)]
        counts = [*np.histogram(valid, bins=EDGES)[0].tolist(), int(np.isnan(values).sum())]
        assert sum(counts) == N
        summaries.append(dict(component=component, counts=counts,
                              valid=int(len(valid)), above_five=int((valid > 5).sum()),
                              median_percent=float(np.median(valid)) if len(valid) else None,
                              p95_percent=float(np.percentile(valid, 95)) if len(valid) else None,
                              maximum_percent=float(valid.max()) if len(valid) else None))
    rows = []
    for draw, index in enumerate(indices):
        row = dict(draw=draw, source_index=int(index))
        row.update({key: float(value[index]) for key, value in locations.items()})
        for i, component in enumerate(components):
            if i < ref.shape[1]:
                row[f'{component}_reference'] = float(ref[draw, i])
                row[f'{component}_prediction'] = float(pred[draw, i])
            row[f'{component}_error_percent'] = float(errors[i][draw]) if np.isfinite(errors[i][draw]) else ''
        rows.append(row)
    filename = f'{group}_{name}.csv'
    write_csv(OUT / filename, rows)
    return dict(group=group, case=name, title=title, draws=N, available=available,
                unique_draws=int(len(np.unique(indices))), replacement=available < N,
                source=source, sample_file=filename, components=summaries)


def velocity_field(xy, values):
    x, y = [np.unique(xy[:, axis]) for axis in range(2)]
    assert len(x) * len(y) == len(xy)
    ix, iy = np.searchsorted(x, xy[:, 0]), np.searchsorted(y, xy[:, 1])
    assert len(np.unique(ix * len(y) + iy)) == len(xy)
    grid = np.empty((len(x), len(y), 2))
    grid[ix, iy] = values[:, :2]
    return RegularGridInterpolator((x, y), grid, bounds_error=True)


def trajectory(velocity, initial, initial_velocity, times, tolerance, maximum_step):
    def rhs(time, state):
        point = np.clip(state[:2], [0, 0], [5, 1])
        fluid = velocity(point[None])[0]
        return np.r_[state[2:], (fluid - state[2:]) / .42]

    events = []
    for axis, bound, sign in [(0, 0, 1), (0, 5, -1), (1, 0, 1), (1, 1, -1)]:
        def boundary(time, state, axis=axis, bound=bound, sign=sign):
            return sign * (state[axis] - bound)
        boundary.terminal = True
        boundary.direction = -1
        events.append(boundary)
    solution = solve_ivp(rhs, (times[0], times[-1]), np.r_[initial, initial_velocity],
                         method='DOP853', t_eval=times, events=events,
                         rtol=tolerance, atol=tolerance / 100, max_step=maximum_step)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:2].T


def flow_paths(fields, name):
    specification = json.loads((ROOT / 'validation/final_flow_selection/design.json').read_text())
    times = np.linspace(0, 1.2, 2001)
    reference_field = velocity_field(fields['xy'], fields['reference'])
    predicted_field = velocity_field(fields['xy'], fields['prediction'])
    all_reference, all_predicted, all_times, paths = [], [], [], []
    maximum_refinement_difference = 0.
    for index, (initial, initial_velocity) in enumerate(specification['launches']):
        paired = []
        for field in [reference_field, predicted_field]:
            result = trajectory(field, initial, initial_velocity, times, 2e-9, .03)
            refined = trajectory(field, initial, initial_velocity, times, 1e-10, .015)
            common = min(len(result), len(refined))
            maximum_refinement_difference = max(maximum_refinement_difference,
                float(np.linalg.norm(result[:common] - refined[:common], axis=1).max()))
            paired.append(refined)
        common = min(map(len, paired))
        all_reference.append(paired[0][:common])
        all_predicted.append(paired[1][:common])
        all_times.append(times[:common])
        paths.append(np.full(common, index))
    if maximum_refinement_difference > 1e-5:
        raise ValueError(f'Integration refinement difference too large: {maximum_refinement_difference}')
    reference, prediction = np.concatenate(all_reference), np.concatenate(all_predicted)
    locations = dict(time=np.concatenate(all_times), path=np.concatenate(paths))
    np.savez_compressed(OUT / f'flow_paths_{name}_paired.npz', reference=reference,
                        prediction=prediction, **locations)
    return reference, prediction, locations, maximum_refinement_difference


def plot(cases, group, path):
    individual = len(cases) == 1
    shape = (3, 1) if individual else (len(cases), 3)
    size = (7.1, 7.8) if individual else (10.8, 2.45 * len(cases) + .5)
    fig, axes = plt.subplots(*shape, figsize=size, squeeze=False, layout='constrained')
    subtitle = '1000 unique random samples per case'
    if group == 'magnetic_paths':
        subtitle = '1000 resampled draws from 801 stored times per case'
        if individual:
            subtitle += f" · {cases[0]['unique_draws']} unique times"
    fig.suptitle(group.replace('_', ' ').title() + '\n' + subtitle, fontsize=10)
    for row, case in enumerate(cases):
        panels = axes[:, 0] if individual else axes[row]
        for ax, item in zip(panels, case['components'], strict=True):
            bars = ax.bar(range(len(LABELS)), item['counts'], color='#326b8c', width=.78)
            bars[-1].set_color('#a16b20')
            ax.bar_label(bars, fontsize=8 if individual else 6.5, padding=2)
            ax.set(xticks=range(len(LABELS)), xticklabels=LABELS, ylim=(0, 1160),
                   ylabel='Sample count', xlabel='Pointwise relative error (%)',
                   title=f"{case['title']} · {item['component']}")
            ax.tick_params(axis='x', labelrotation=55, labelsize=8.5 if individual else 7)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
    fig.savefig(path, bbox_inches='tight', pad_inches=.18,
                metadata={'CreationDate': None, 'ModDate': None})
    if not individual:
        fig.savefig(path.with_suffix('.png'), dpi=160, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    cases, integration_checks = [], {}
    for name, title in FIELDS:
        path = ROOT / f'validation/flow_refresh_314000/forward/{name}.npz'
        fields = dict(np.load(path, allow_pickle=False))
        locations = dict(x=fields['xy'][:, 0], y=fields['xy'][:, 1])
        source = dict(path=str(path.relative_to(ROOT)), sha256=sha(path))
        cases.append(record_case('inlet_fields', name, title, fields['reference'],
                                 fields['prediction'], ['u', 'v', 'p'], locations, source, rng))
        reference, prediction, locations, refinement = flow_paths(fields, name)
        integration_checks[name] = refinement
        cases.append(record_case('flow_paths', name, title, reference, prediction,
                                 ['x', 'y'], locations, source, rng))
        print('Completed inlet and paths:', name, flush=True)
    path = ROOT / 'validation/wall_geometry_442400/selected-fields.npz'
    fields = np.load(path, allow_pickle=False)
    for name, title in WALLS:
        xy = fields[f'{name}_xy']
        cases.append(record_case('wall_fields', name, title, fields[f'{name}_fem'],
                                 fields[f'{name}_pred'], ['u', 'v', 'p'],
                                 dict(x=xy[:, 0], y=xy[:, 1]),
                                 dict(path=str(path.relative_to(ROOT)), sha256=sha(path)), rng))
    for name in MAGNETIC:
        path = OUT / f'inputs/magnetic/{name}.csv'
        fields = np.genfromtxt(path, delimiter=',', names=True)
        reference = np.column_stack([fields['x_numerical_m'] / 75e-6,
                                     fields['z_numerical_m'] / .04])
        prediction = np.column_stack([fields['x_network_m'] / 75e-6,
                                      fields['z_network_m'] / .04])
        cases.append(record_case('magnetic_paths', name, name[3:].replace('_', ' ').title(),
                                 reference, prediction, ['X', 'Z'], dict(time_s=fields['time_s']),
                                 dict(path=str(path.relative_to(ROOT)), sha256=sha(path)), rng))
    count_rows, summary_rows = [], []
    for case in cases:
        for item in case['components']:
            summary_rows.append(dict(
                group=case['group'], case=case['case'], component=item['component'],
                draws=case['draws'], unique_draws=case['unique_draws'],
                near_zero=item['counts'][-1], median_percent=item['median_percent'],
                p95_percent=item['p95_percent'], maximum_percent=item['maximum_percent'],
                above_five=item['above_five']))
            for label, count in zip(LABELS, item['counts'], strict=True):
                count_rows.append(dict(group=case['group'], case=case['case'],
                                       component=item['component'], error_bin=label, count=count))
        plot([case], case['group'], FIGURES / f"{case['group']}_{case['case']}.pdf")
    for group in ['inlet_fields', 'wall_fields', 'flow_paths', 'magnetic_paths']:
        plot([case for case in cases if case['group'] == group], group, FIGURES / f'{group}.pdf')
    manifest = dict(seed=SEED, samples_per_case=N, bins_percent=EDGES[:-1].tolist(),
                    near_zero_relative_cutoff=1e-12, cases=cases,
                    trajectory_refinement_max_distance_H=integration_checks,
                    magnetic_coordinate_scales_m=dict(X=75e-6, Z=.04),
                    flow_trajectory_method='DOP853 on bilinearly interpolated archived fields; St=0.42')
    magnetic_source = json.loads((ROOT / 'figs/chapter4/forward-results-manifest.json').read_text())
    wall_source = json.loads((ROOT / 'validation/wall_geometry_442400/fem_442400.json').read_text())
    inlet_source = json.loads((ROOT / 'validation/flow_refresh_314000/forward/forward.json').read_text())
    manifest['model_provenance'] = dict(
        inlet=dict(step=314000, checkpoint_sha256=inlet_source['checkpoint_sha256']),
        wall=dict(step=wall_source['step'], checkpoint_sha256=wall_source['checkpoint_sha256']),
        magnetic=dict(revision=magnetic_source['source_revisions']['magnetic'],
                      checkpoint_sha256=magnetic_source['checkpoint_sha256']['magnetic']))
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    write_csv(OUT / 'bin_counts.csv', count_rows)
    write_csv(OUT / 'summary.csv', summary_rows)
    with fitz.open() as bundle:
        for case in cases:
            with fitz.open(FIGURES / f"{case['group']}_{case['case']}.pdf") as source:
                bundle.insert_pdf(source)
        bundle.save(FIGURES / 'all_cases.pdf')
    print(f'Completed {len(cases)} cases, {len(count_rows)} bin counts.', flush=True)


if __name__ == '__main__':
    main()
