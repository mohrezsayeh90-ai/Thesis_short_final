"""Five selected-cohort histograms, 1000 unique pooled samples per phase."""
import csv
import hashlib
import json
from pathlib import Path

import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'validation/five_error_charts'
FIG = ROOT / 'figs/five_error_charts'
N = 1000
SEED = 20261202
COLORS = ['#286889', '#ba7136', '#5a8b61', '#8d6599']


def csv_file(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def full_scale_errors(reference, prediction, paths):
    scale = np.max(np.abs(reference), axis=0)
    if not paths:
        scale[0] = np.linalg.norm(reference[:, :2], axis=1).max()
        # The archived fields use the mean inlet velocity as their velocity unit.
        scale[1] = 1.0
    if np.any(scale <= 0):
        raise ValueError('A component has zero full-scale reference.')
    components = 100 * np.abs(prediction - reference) / scale
    joint = np.sqrt(np.mean(components ** 2, axis=1))
    if paths:
        joint = 100 * np.linalg.norm(prediction - reference, axis=1) / np.linalg.norm(reference, axis=1).max()
    return components, joint, scale


def phase(name, cases, components, rng):
    pools, joint_pools, ids, local_ids, metadata = [], [], [], [], []
    for case, reference, prediction, path in cases:
        assert reference.shape == prediction.shape and np.isfinite(reference).all() and np.isfinite(prediction).all()
        error, joint, scale = full_scale_errors(reference, prediction, name.endswith('paths'))
        pools.append(error)
        joint_pools.append(joint)
        ids.extend([case] * len(reference))
        local_ids.extend(range(len(reference)))
        metadata.append(dict(case=case, points=len(reference), scales=scale.tolist(),
                             source=str(path.relative_to(ROOT)),
                             source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pool, joint = np.concatenate(pools), np.concatenate(joint_pools)
    indices = rng.choice(len(pool), N, replace=False)
    assert len(set(indices)) == N
    selected, selected_joint = pool[indices], joint[indices]
    rows = []
    for draw, index in enumerate(indices):
        row = dict(draw=draw, pooled_index=int(index), case=ids[index], source_index=local_ids[index])
        row.update({f'{component}_error_percent': float(selected[draw, i]) for i, component in enumerate(components)})
        row['joint_error_percent'] = float(selected_joint[draw])
        rows.append(row)
    csv_file(DATA / f'{name}_samples.csv', rows)
    allocations = {case: sum(ids[i] == case for i in indices) for case, *_ in cases}
    return dict(name=name, cases=metadata, allocations=allocations, pool_size=len(pool),
                errors=selected, joint=selected_joint, components=components)


def chart(name, title, series, selection):
    values = np.concatenate([values for _, values in series])
    cutoff = float(np.percentile(values, 98))
    if cutoff <= 0:
        raise ValueError('Cannot bin a zero-width distribution.')
    edges = np.r_[np.linspace(0, cutoff, 10), np.inf]
    exponent = int(np.floor(np.log10(cutoff))) if cutoff < .01 else 0
    factor = 10. ** exponent
    labels = [f'{edges[i]/factor:.2g}–{edges[i+1]/factor:.2g}' for i in range(9)]
    labels.append(f'≥{cutoff/factor:.2g}')
    fig, ax = plt.subplots(figsize=(9.4, 4.7), layout='constrained')
    width = .8 / len(series)
    records = []
    for i, (label, values) in enumerate(series):
        counts = np.histogram(values, bins=edges)[0]
        assert counts.sum() == N
        positions = np.arange(10) - .4 + width * (i + .5)
        bars = ax.bar(positions, counts, width=width, label=label, color=COLORS[i])
        ax.bar_label(bars, fontsize=7, padding=2, rotation=90 if len(series) > 2 else 0)
        for j, count in enumerate(counts):
            records.append(dict(chart=name, quantity=label, bin=j + 1,
                                lower_percent=float(edges[j]),
                                upper_percent=float(edges[j+1]) if np.isfinite(edges[j+1]) else '',
                                count=int(count)))
    suffix = f' × 10^{exponent}' if exponent else ''
    x_label = 'Full-scale normalized error' if len(series) == 1 else 'Normalized error'
    ax.set(title=title + '\n' + selection, ylabel='Sample count',
           xlabel=f'{x_label} (%{suffix})',
           xticks=np.arange(10), xticklabels=labels, ylim=(0, 1150))
    ax.tick_params(axis='x', labelrotation=35)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper right')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=.18,
                metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(FIG / f'{name}.png', dpi=180, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)
    return records


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    rng = np.random.default_rng(SEED)
    inlet_cases = []
    forward = ROOT / 'validation/flow_refresh_314000/forward'
    report = json.loads((forward / 'forward.json').read_text())
    for case in report['cases']:
        if case['name'] not in ['beta', 'flat', 'asymmetric']:
            continue
        if max(case['velocity_relative_l2'], case['pressure_relative_l2']) > .05:
            continue
        path = forward / f"{case['name']}.npz"
        values = np.load(path)
        inlet_cases.append((case['name'], values['reference'], values['prediction'], path))
    inlet = phase('inlet', inlet_cases, ['u', 'v', 'p'], rng)
    wall_path = ROOT / 'validation/wall_geometry_442400/selected-fields.npz'
    wall_arrays = np.load(wall_path)
    wall_report = json.loads((wall_path.parent / 'fem_442400.json').read_text())
    wall_cases = []
    for case in wall_report['cases']:
        number = str(case['case'])
        if f'{number}_fem' not in wall_arrays or max(case['velocity_l2'], case['pressure_l2']) > .05:
            continue
        wall_cases.append((number, wall_arrays[f'{number}_fem'], wall_arrays[f'{number}_pred'], wall_path))
    wall = phase('wall', wall_cases, ['u', 'v', 'p'], rng)
    flow_cases = []
    for name in ['beta', 'flat', 'asymmetric']:
        path = ROOT / f'validation/random_error_distributions/flow_paths_{name}_paired.npz'
        values = np.load(path)
        reference, prediction = values['reference'], values['prediction']
        if np.linalg.norm(prediction-reference) / np.linalg.norm(reference) <= .05:
            flow_cases.append((name, reference, prediction, path))
    flow = phase('flow_paths', flow_cases, ['x', 'y'], rng)
    magnetic_cases = []
    for path in sorted((ROOT / 'validation/random_error_distributions/inputs/magnetic').glob('*.csv')):
        values = np.genfromtxt(path, delimiter=',', names=True)
        reference = np.column_stack([values['x_numerical_m']/75e-6, values['z_numerical_m']/.04])
        prediction = np.column_stack([values['x_network_m']/75e-6, values['z_network_m']/.04])
        if np.linalg.norm(prediction-reference) / np.linalg.norm(reference) <= .05:
            magnetic_cases.append((path.stem, reference, prediction, path))
    magnetic = phase('magnetic_paths', magnetic_cases, ['X', 'Z'], rng)
    records = []
    records += chart('01_inlet', 'Variable inlet field',
                     [(q if q != 'v' else r'$v$ (scaled by $U_{\mathrm{in}}$)', inlet['errors'][:, i]) for i, q in enumerate(inlet['components'])],
                     '1000 unique points · selected near-flat inlet, Re 70')
    records += chart('02_wall', 'Variable-wall fields',
                     [(q if q != 'v' else r'$v$ (scaled by $U_{\mathrm{in}}$)', wall['errors'][:, i]) for i, q in enumerate(wall['components'])],
                     '1000 unique pooled points · five selected geometries')
    records += chart('03_flow_paths', 'Particle paths in variable-inlet flow',
                     [('Position', flow['joint'])], '1000 unique pooled path–time pairs · three inlet profiles')
    records += chart('04_magnetic_paths', 'Magnetic particle paths',
                     [('Position', magnetic['joint'])], '1000 unique pooled times · four excitation scenarios')
    records += chart('05_comparison', 'Selected-phase comparison',
                     [('Inlet combined', inlet['joint']), ('Wall combined', wall['joint']),
                      ('Flow position', flow['joint']), ('Magnetic position', magnetic['joint'])],
                     r'The same 1000 sampled points per phase · field $v$ scaled by $U_{\mathrm{in}}$')
    phases = [inlet, wall, flow, magnetic]
    manifest = dict(seed=SEED, samples_per_phase=N, sampling='Uniform pooled rows without replacement',
                    condition_selection='Existing aggregate relative L2 velocity and pressure <=5%; path position L2 <=5%',
                    field_error='100*abs(pred-ref)/S; S=max(norm(reference velocity)) for u; S=U_in for v (1 in these dimensionless fields); S=max(abs(reference pressure)) for p, per condition',
                    field_joint='RMS of the three normalized component errors per sampled point',
                    path_joint='100*norm(pred-ref)/max(norm(reference)) per condition in dimensionless coordinates',
                    bins='Nine equal-width central bins up to pooled percentile 98, then one unbounded tail bin',
                    phases=[{k: v for k, v in phase.items() if k not in ['errors', 'joint']} for phase in phases])
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    csv_file(DATA / 'counts.csv', records)
    with fitz.open() as bundle:
        for file in sorted(FIG.glob('0*.pdf')):
            with fitz.open(file) as source:
                bundle.insert_pdf(source)
        assert len(bundle) == 5
        bundle.save(FIG / 'five_charts.pdf')
    print('Five charts complete. Phase allocations:', [p['allocations'] for p in phases])


if __name__ == '__main__':
    main()
