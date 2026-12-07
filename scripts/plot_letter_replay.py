"""Add stored DOP853 paths above the original final-formation figure.

Pass the formation directory from Particle_Shape_Reconstruction at
323458e38b9fb8d08f3c97219820a29c1ee6ede2. This only reads stored paths.
"""

import argparse
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path

import fitz
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / 'validation/parametric_particle_pinn'
SOURCE = 'parametric_particle_pinn/results/thesis_figures/stokes_cpu_v1/formation'
FIGURES = ROOT / 'figs/parametric_particle_pinn'
CASES = {
    'S': 'A_S_6_61d0d57437_s11',
    'C': 'A_C_6_019ad014b8_s11',
    'T': 'A_T_6_11333ea077_s11',
}
COLORS = ['#1975a6', '#bd5d15', '#26846b', '#a65494', '#8e6e10', '#5556a2']


def load_paths(formation_dir, case, source_hashes, record):
    path = formation_dir / case / 'trajectories.npz'
    expected_hash = source_hashes[f'{SOURCE}/{case}/trajectories.npz']
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'{case}: archive hash differs from the thesis manifest')

    with np.load(path, allow_pickle=False) as data:
        times = data['shared_time']
        target_time = times[-1]
        releases = data['release_time']
        endpoints = data['dop853_endpoint']
        errors = np.linalg.norm(endpoints - data['target'], axis=1)
        np.testing.assert_allclose(target_time, float(record['target_time']), rtol=0, atol=1e-12)
        np.testing.assert_allclose(releases + data['age_at_target'], target_time, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.max(errors), float(record['endpoint_max']), rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), float(record['endpoint_rms']), rtol=0, atol=1e-13)
        np.testing.assert_allclose(endpoints, data['dop853'][:, -1, :2], rtol=0, atol=1e-12)
        if not data['dop853_valid'][:, -1].all():
            raise ValueError(f'{case}: a trajectory ended before the target time')

        paths = []
        for i, released in enumerate(releases):
            valid = data['dop853_valid'][i].astype(bool) & (times >= released) & (times <= target_time)
            n = np.flatnonzero(valid)
            if not len(n) or np.any(np.diff(n) != 1):
                raise ValueError(f'{case}: particle {i + 1} has a missing interval')
            # Include the exact initial position when release falls between samples.
            paths.append(np.vstack([data['release'][i, :2], data['dop853'][i, valid, :2]]))
    return target_time, paths


def draw(formation_dir):
    manifest = json.loads((VALIDATION / 'manifest.json').read_text())
    with (VALIDATION / 'data/letters.csv').open(newline='') as source:
        records = {row['case']: row for row in csv.DictReader(source)}

    with fitz.open(FIGURES / 'F05_letters.pdf') as formation:
        original = formation[0].rect
        fig = plt.figure(figsize=(original.width / 72, 1.80))
        for column, (letter, case) in enumerate(CASES.items()):
            target_time, paths = load_paths(formation_dir, case, manifest['source_file_sha256'], records[case])
            axes = fig.add_axes([.083 + column / 3, .31, .232, .47])
            axes.set(xlim=(0, 2.2), ylim=(0, .30), xticks=[0, .55, 1.1, 1.65, 2.2], yticks=[0, .15, .30],
                     xlabel='$x^*$', ylabel='$y^*$')
            axes.set_title(f'{letter}  |  $T^*={target_time:.6f}$', fontsize=8, pad=4)
            axes.set_facecolor('#f3f6f9')
            axes.tick_params(labelsize=7, length=2, pad=2)
            axes.xaxis.label.set_size(8)
            axes.yaxis.label.set_size(8)
            axes.yaxis.labelpad = 1
            for side, spine in axes.spines.items():
                spine.set_color('#243c51')
                if side in ('left', 'right'):
                    spine.set_linestyle(':')
            for path, color in zip(paths, COLORS, strict=True):
                axes.plot(*path.T, color=color, lw=1.1)
                arrow_pos = int(.58 * (len(path) - 1))
                tail = max(0, arrow_pos - max(2, len(path) // 24))
                axes.annotate('', xy=path[arrow_pos], xytext=path[tail],
                              arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 1,
                                          'mutation_scale': 7, 'shrinkA': 0, 'shrinkB': 0})
                axes.scatter(*path[0], s=15, color=color, edgecolor='white', linewidth=.5, zorder=4)

        fig.text(.5, .99, 'Full-channel replay (vertical scale enlarged)', ha='center', va='top', fontsize=9)
        fig.text(.5, .035, 'Dot: release position   |   Arrow: direction of motion', ha='center', fontsize=7.6)
        buffer = BytesIO()
        fig.savefig(buffer, format='pdf', metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)

        with fitz.open(stream=buffer.getvalue(), filetype='pdf') as replay, fitz.open() as combined:
            top = replay[0].rect
            page = combined.new_page(width=original.width, height=top.height + original.height)
            page.show_pdf_page(top, replay, 0)
            page.show_pdf_page(original + (0, top.height, 0, top.height), formation, 0)
            combined.save(FIGURES / 'F05_letters_replay.pdf', deflate=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formation_dir', type=Path)
    draw(parser.parse_args().formation_dir)
