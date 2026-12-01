"""Reproduce the frozen trial dependency graph, then audit and render it."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[2]
FROZEN = HERE/'results/shape_refresh'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=FROZEN)
    parser.add_argument('--figures', type=Path, default=HERE/'figs/formation_refresh')
    parser.add_argument('--all', action='store_true', help='Include rejected exploration trials too.')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    env = dict(os.environ, SHAPE_REFRESH_OUTPUT=str(args.output.resolve()),
               SHAPE_REFRESH_FIGURES=str(args.figures.resolve()))
    seen = set()

    def trial(identity):
        if identity in seen:
            return
        metadata = json.loads((FROZEN/'trials'/identity/'case.json').read_text())
        common = ['--research-root', str(args.research_root.resolve())]
        if 'initial_trial' in metadata:
            trial(metadata['initial_trial'])
            config = metadata['continuous_search']
            command = [sys.executable, str(folder/'refine.py'), *common,
                       '--trial', metadata['initial_trial'], '--sweeps', str(config['sweeps'])]
            if config.get('allow_side_flip', False):
                command.append('--flip-sides')
        else:
            case = metadata['case']
            command = [sys.executable, str(folder/'run.py'), *common,
                       '--shape', case['shape'], '--pitch', str(case['target_pitch']),
                       '--seed', str(case['seed']), '--sweeps', str(case['budgets']['allocation_sweeps']),
                       '--candidates', str(case['budgets']['candidates_per_slot'])]
        subprocess.run(command, env=env, check=True)
        seen.add(identity)

    selected = json.loads((FROZEN/'selected.json').read_text())
    identities = sorted(p.parent.name for p in (FROZEN/'trials').glob('*/metrics.json')) if args.all else selected.values()
    for identity in identities:
        trial(identity)
    subprocess.run([sys.executable, str(folder/'figures.py'), '--select', str(FROZEN/'selected.json')], env=env, check=True)


if __name__ == '__main__':
    main()
