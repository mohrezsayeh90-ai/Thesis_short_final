"""Render the selected thesis cases from archived FEM and reconstruction arrays."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import plot_forward_results as forward
import plot_particle_count as count

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'validation/final_flow_selection'
OUT = Path(__file__).parent


def rows(filename):
    with (DATA / filename).open() as stream:
        return list(csv.DictReader(stream))


def relative(actual, reference):
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def save(fig, filename):
    fig.savefig(OUT / filename, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    metrics = {}
    base = ROOT / 'validation/flow_refresh_314000'
    fields = dict(np.load(base / 'forward/flat.npz'))
    fields['x'], fields['y'] = [np.unique(fields['xy'][:, i]) for i in range(2)]
    fields['ix'], fields['iy'] = [np.searchsorted(fields[key], fields['xy'][:, i])
                                  for i, key in enumerate(('x', 'y'))]
    metrics['flat70'] = {
        'velocity_error_percent': 100 * relative(fields['prediction'][:, :2], fields['reference'][:, :2]),
        'pressure_error_percent': 100 * relative(fields['prediction'][:, 2], fields['reference'][:, 2]),
    }
    np.testing.assert_allclose(list(metrics['flat70'].values()), [1.955818135, 4.512173684], rtol=1e-8)
    forward.maps(fields, OUT, 'flat70')

    summary = json.loads((base / 'count/count.json').read_text())
    keep = [i for i, name in enumerate(summary['profile_order']) if name != 'nine30']
    summary['profile_order'] = [summary['profile_order'][i] for i in keep]
    matrix = np.asarray(summary['inlet_errors_percent'])[keep]
    summary['inlet_errors_percent'] = matrix.tolist()
    archive = np.load(base / 'count/inlets.npz')
    inlets = {(name, n): archive[f'{name}_N{n}']
              for name in summary['profile_order'] for n in summary['N']}
    for (name, n), data in inlets.items():
        expected = matrix[summary['profile_order'].index(name), summary['N'].index(n)]
        np.testing.assert_allclose(100 * relative(data['estimated'], data['truth']), expected)
    count.errors_plot(summary, OUT)
    count.profiles_plot(inlets, OUT)

    class Paths:
        def json(self, filename):
            return json.loads((DATA / filename).read_text())

        def csv(self, filename):
            index = filename.rsplit('_', 1)[1]
            return np.genfromtxt(DATA / f'path_{index}', delimiter=',', names=True)

    count.design_plot(Paths(), OUT)
    metrics['fixed_count'] = {
        'profiles': summary['profile_order'], 'errors_percent': matrix.tolist(),
        'improving_steps': int((np.diff(matrix, axis=1) < 0).sum()),
        'median_errors_percent': np.median(matrix, axis=0).tolist(),
    }

    records = rows('inlet_metrics.csv')
    profiles = list(dict.fromkeys(row['profile'] for row in records))
    fig, axes = plt.subplots(4, 2, figsize=(7.1, 8), sharex=True, sharey=True,
                             layout='constrained')
    for ax, name in zip(axes.flat, profiles, strict=True):
        errors = []
        for seed, color, style in [(39421, '#006EAB', '-'), (53129, '#B34800', '--')]:
            data = np.load(DATA / f'{name}_{seed}.npz')
            if not errors:
                ax.plot(data['height'], data['reference'], 'k-', lw=2, label='FEM reference')
            error = 100 * relative(data['estimate_96'], data['reference'])
            recorded = next(float(row['error_percent']) for row in records
                            if row['profile'] == name and row['seed'] == str(seed)
                            and row['design'] == 'strong' and row['count'] == '96')
            np.testing.assert_allclose(error, recorded)
            ax.plot(data['height'], data['estimate_96'], color=color, ls=style,
                    label=f'Run {seed}')
            errors.append(error)
        ax.set(title=f'{count.LABELS[name]} | {errors[0]:.2f}% / {errors[1]:.2f}%',
               xlabel='$y/H$', ylabel='$u/U_{ref}$', xlim=(0, 1))
        ax.grid(alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside lower center',
               ncol=3, frameon=False)
    save(fig, 'inverse-geometry-selected-inlets.pdf')

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), layout='constrained')
    for ax, design, speed in zip(axes, ['weak', 'strong'], [.12, .45], strict=True):
        data = np.load(DATA / f'launch_{design}.npz')
        for path in data['observed_xy'][:96:3]:
            selected = np.maximum.accumulate(path[:, 0] - path[0, 0]) <= .03
            ax.plot(*path[selected].T, lw=.8)
        ax.set(title=f'Three-cycle | initial transverse speed {speed}', xlabel='$x/H$',
               ylabel='$y/H$', xlim=(0, .036), ylim=(0, 1))
    save(fig, 'inverse-geometry-launches.pdf')
    metrics['geometry'] = []
    for n in [24, 48, 96]:
        record = {'count': n}
        for design in ['weak', 'strong']:
            errors = np.array([float(row['error_percent']) for row in records
                               if row['count'] == str(n) and row['design'] == design])
            record[design] = {'median': float(np.median(errors)),
                              'under_five': int((errors < 5).sum()), 'fits': len(errors)}
        metrics['geometry'].append(record)
    replays = rows('test_replay_metrics.csv')
    assert len(replays) == 384 and all(row['completed'] == 'True' for row in replays)
    metrics['replay_medians_percent_H'] = {
        design: 100 * float(np.median([float(row['symmetric_distance_rmse_H'])
                                      for row in replays if row['design'] == design]))
        for design in ['weak', 'strong']}
    metrics['source_geometry_commit'] = '57a89baa7ce3f95f421f2d53c283dc75f0415cd9'
    (DATA / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics['geometry'], indent=2))


if __name__ == '__main__':
    main()
