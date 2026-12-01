"""Render only accepted independent replays; audit saved schedules and metrics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/shape-refresh-mpl')
os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon as MplPolygon
import numpy as np
from scipy.spatial.distance import pdist
from shapely.geometry import Polygon

from run import OUTPUT, HERE, WEIGHT, COMMIT

FIGURES = Path(os.environ.get('SHAPE_REFRESH_FIGURES', HERE/'figs/formation_refresh'))
SCALE = 1.15
BOUNDARY = '#D88928'
INTERIOR = '#147F91'
INK = '#203B4C'
NAMES = dict(duck='Duck', fish='Fish', butterfly='Butterfly', turtle='Turtle')
COLORS = dict(duck='#147F91', fish='#D88928', butterfly='#765798', turtle='#459362')


def records():
    result = []
    for path in sorted((OUTPUT/'trials').glob('*/metrics.json')):
        metadata = json.loads((path.parent/'case.json').read_text())
        metric = json.loads(path.read_text())
        case = metadata['case']
        with np.load(path.parent/'trajectories.npz') as data:
            arrays = {key: data[key].copy() for key in data}
        result.append(dict(folder=path.parent, metadata=metadata, case=case, metric=metric, arrays=arrays))
    return result


def audit(row):
    c, m, a = row['case'], row['metric'], row['arrays']
    assert row['metadata']['checkpoint_sha256'] == WEIGHT
    assert row['metadata']['research_commit'] == COMMIT
    target = np.asarray(c['targets'])
    assert hashlib.sha256(target.astype('<f8').tobytes()).hexdigest() == row['metadata']['target_sha256']
    assert np.array_equal(target, a['target'])
    assert c['N'] == len(target) and 0<c['boundary_count']<c['N']
    release, age = a['release'], a['age_at_target']
    side = (release[:, 1]>.15).astype(int)
    assert np.allclose(release[:, 1], np.where(side==0, .01251, .28749), rtol=0, atol=1e-12)
    assert np.all((release[:, 0]>=0) & (release[:, 0]<=2.2))
    assert np.all((release[:, 2]>=-.4-1e-12) & (release[:, 2]<=1.5+1e-12))
    assert np.all((abs(release[:, 3])>=.15-1e-10) & (abs(release[:, 3])<=1.2+1e-10))
    assert np.all(np.sign(release[:, 3])==np.where(side==0, 1, -1))
    assert np.all((age>=.03-1e-12) & (age<=5+1e-12))
    assert np.max(abs(a['release_time']+age-m['target_time']))<1e-12
    assert pdist(target).min()>=.026
    for label in ('pinn', 'dop853'):
        endpoint = a[label+'_endpoint']
        error = np.linalg.norm(endpoint-target, axis=-1)
        ref = m['methods'][label]
        assert np.isclose(error.max(), ref['endpoint_max'], rtol=1e-12, atol=1e-15)
        assert np.isclose(np.sqrt(np.mean(error**2)), ref['endpoint_rms'], rtol=1e-12, atol=1e-15)
        with (row['folder']/f'pair_minima_{label}.csv').open() as handle:
            pairs = list(csv.DictReader(handle))
        assert len(pairs)==c['N']*(c['N']-1)//2
        minimum = min(float(pair['distance']) for pair in pairs)
        assert np.isclose(minimum, ref['minimum']['distance'], rtol=1e-13, atol=1e-15)
    if m['status']=='accepted':
        assert m['reasons']==[]
        for label, tol in (('pinn', .003), ('dop853', .004)):
            ref = m['methods'][label]
            assert ref['completed']==c['N']
            assert ref['minimum']['distance']>=.026
            assert ref['endpoint_max']<=tol
        assert m['transfer_max']<=.004


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10,
                         'axes.labelsize':9, 'xtick.labelsize':8, 'ytick.labelsize':8,
                         'axes.edgecolor':'#AFBDC4', 'axes.linewidth':.6,
                         'text.color':INK, 'axes.labelcolor':INK, 'xtick.color':INK,
                         'ytick.color':INK, 'savefig.facecolor':'white', 'pdf.fonttype':42})


def disks(ax, xy, boundary, diameter=.025, scale=SCALE):
    colors = [BOUNDARY if i<boundary else INTERIOR for i in range(len(xy))]
    collection = PatchCollection([Circle(p, diameter*scale/2) for p in xy],
                                 facecolor=colors, edgecolor='white', linewidth=.45, zorder=4)
    ax.add_collection(collection)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURES/f'{name}.{ext}', dpi=260, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)


def gallery(selected):
    fig, axes = plt.subplots(4, 2, figsize=(8.3, 8.1))
    fig.subplots_adjust(left=.07, right=.99, bottom=.115, top=.965, wspace=.14, hspace=.55)
    for row, record in enumerate(selected):
        c, m, a = record['case'], record['metric'], record['arrays']
        b = c['boundary_count']
        for col, xy in enumerate((a['target'], a['dop853_endpoint'])):
            ax = axes[row, col]
            if col==0:
                guide = np.asarray(c['outline'])
                ax.plot(*guide.T, color='#AEBBC0', lw=.8, ls=(0,(3,2)), zorder=1)
            else:
                ax.add_patch(MplPolygon(xy[:b], closed=True, facecolor='#EAF3F3',
                                       edgecolor='#B8C7CB', lw=.7, zorder=1))
            disks(ax, xy, b)
            ax.set_aspect('equal')
            ax.set_xlim(1.075, 1.885)
            ax.set_ylim(.005, .295)
            ax.set_xticks([1.1, 1.3, 1.5, 1.7, 1.9])
            ax.set_yticks([0, .15, .30])
            ax.set_ylabel('$y^*$' if col==0 else '')
            ax.spines[['top','right']].set_visible(False)
            if row==3:
                ax.set_xlabel('$x^*$')
            if col==0:
                ax.set_title(f"{NAMES[c['shape']]} | {c['N']} particles ({b} boundary + {c['N']-b} interior)", loc='left', pad=8, fontsize=9)
            else:
                error = m['methods']['dop853']['endpoint_max']
                ax.set_title(f"Independent replay | max. error = {error:.2e}", loc='left', pad=8, fontsize=9)
    fig.legend(handles=[Patch(facecolor=BOUNDARY, label='Boundary particles'),
                        Patch(facecolor=INTERIOR, label='Interior particles'),
                        Line2D([], [], color='#AEBBC0', ls='--', lw=1, label='Target guide (left)')],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .01), fontsize=9)
    save(fig, 'boundary_interior_formations')


def evolution(row):
    c, m, a = row['case'], row['metric'], row['arrays']
    fig, axes = plt.subplots(4, 1, figsize=(8.3, 6.0))
    fig.subplots_adjust(left=.06, right=.99, top=.96, bottom=.16, hspace=.55)
    for ax, fraction in zip(axes, (.20, .50, .80, 1.)):
        index = int(round((len(a['shared_time'])-1)*fraction))
        t = a['shared_time'][index]
        xy = a['dop853'][:, index, :2]
        valid = a['dop853_valid'][:, index]
        b = c['boundary_count']
        # Draw the saved, physical independent replay on its common clock.
        for i in np.flatnonzero(valid)[::max(1, int(valid.sum()/12))]:
            track = a['dop853'][i, :index+1, :2]
            ax.plot(*track.T, color=BOUNDARY if i<b else INTERIOR, alpha=.28, lw=.6)
        collection = PatchCollection([Circle(p, .025*SCALE/2) for p in xy[valid]],
                                     facecolor=[BOUNDARY if i<b else INTERIOR for i in np.flatnonzero(valid)],
                                     edgecolor='white', linewidth=.35, zorder=4)
        ax.add_collection(collection)
        ax.axhspan(-.015, 0, color='#DAE1E5')
        ax.axhspan(.30, .315, color='#DAE1E5')
        ax.axhline(0, color=INK, lw=.8)
        ax.axhline(.30, color=INK, lw=.8)
        ax.set_xlim(0, 2.2)
        ax.set_ylim(-.015, .315)
        ax.set_aspect('equal')
        ax.set_yticks([0, .15, .30])
        ax.set_ylabel('$y^*$')
        ax.set_xticks([0, .5, 1., 1.5, 2.])
        ax.set_title(f"$s^*={t:.3f}$ | {valid.sum()} of {c['N']} particles released", loc='left', pad=5, fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    axes[-1].set_xlabel('$x^*$')
    fig.legend(handles=[Patch(facecolor=BOUNDARY,label='Boundary particles'),
                        Patch(facecolor=INTERIOR,label='Interior particles')],loc='lower center',
               ncol=2, frameon=False, bbox_to_anchor=(.5, .01))
    save(fig, 'duck_formation_evolution')


def validation(selected):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.0))
    fig.subplots_adjust(bottom=.24, top=.88, left=.09, right=.99, wspace=.36)
    for row in selected:
        c, a = row['case'], row['arrays']
        color = COLORS[c['shape']]
        error = np.sort(np.linalg.norm(a['dop853_endpoint']-a['target'], axis=-1))
        axes[0].step(error*1e8, np.arange(1, len(error)+1)/len(error), where='post', label=NAMES[c['shape']], color=color, lw=1.6)
        minimum = row['metric']['methods']['dop853']['minimum']
        axes[1].scatter(c['shape'], minimum['distance'], marker='o', s=56,
                        facecolor=color, edgecolor='white', lw=.7, zorder=4)
    axes[0].set_xlabel('Endpoint position error ($10^{-8}$)')
    axes[0].set_ylabel('Cumulative fraction of particles')
    axes[0].set_ylim(0, 1.04)
    axes[0].set_title('Independent replay accuracy', loc='left', fontweight='bold')
    axes[1].axhline(.026, color=INK, ls='--', lw=1, label='Acceptance: 0.026')
    axes[1].axhline(.025, color='#C8785D', ls=':', lw=1, label='Physical diameter: 0.025')
    axes[1].set_ylabel('Minimum pairwise separation')
    axes[1].set_ylim(.0245, max(.029, max(r['metric']['methods']['dop853']['minimum']['distance'] for r in selected)+.001))
    axes[1].set_xticks(range(4), [NAMES[r['case']['shape']] for r in selected])
    axes[1].set_title('All pairs checked through $T^*$', loc='left', fontweight='bold')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', lw=.5, color='#DFE7EA', zorder=0)
        ax.legend(frameon=False, fontsize=8, loc='best')
    save(fig, 'formation_accuracy_clearance')


def export(rows, selected):
    (OUTPUT/'selected.json').write_text(json.dumps({r['case']['shape']: r['folder'].name for r in selected}, indent=2)+'\n')
    with (OUTPUT/'all_trials.csv').open('w', newline='') as handle:
        fields = ['trial','shape','particles','boundary','interior','status','reasons','endpoint_rms','endpoint_max','minimum_distance','clearance_margin','target_time','elapsed_seconds']
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for r in rows:
            c, m = r['case'], r['metric']
            d = m['methods']['dop853']
            writer.writerow(dict(trial=r['folder'].name, shape=c['shape'], particles=c['N'],
                                 boundary=c['boundary_count'],interior=c['N']-c['boundary_count'],
                                 status=m['status'], reasons=';'.join(m['reasons']), endpoint_rms=d['endpoint_rms'],
                                 endpoint_max=d['endpoint_max'],minimum_distance=d['minimum']['distance'],
                                 clearance_margin=d['clearance_margin'],target_time=m['target_time'],
                                 elapsed_seconds=m.get('elapsed_seconds')))
    with (OUTPUT/'selected_metrics.csv').open('w', newline='') as handle:
        fields = ['shape','particles','boundary','interior','T','endpoint_rms','endpoint_max','minimum_distance','boundary_polygon_iou','pair_count','resolution_delta']
        writer=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        for r in selected:
            c,m,a=r['case'],r['metric'],r['arrays']
            d=m['methods']['dop853']
            b=c['boundary_count']
            target=Polygon(a['target'][:b]); actual=Polygon(a['dop853_endpoint'][:b])
            assert target.is_valid and actual.is_valid
            iou=target.intersection(actual).area/target.union(actual).area
            writer.writerow(dict(shape=c['shape'],particles=c['N'],boundary=b,interior=c['N']-b,T=m['target_time'],
                                 endpoint_rms=d['endpoint_rms'],endpoint_max=d['endpoint_max'],minimum_distance=d['minimum']['distance'],
                                 boundary_polygon_iou=iou,pair_count=d['compared_pairs'],
                                 resolution_delta=d['maximum_refined_resolution_delta']))
    names = dict(duck='اردک', fish='ماهی', butterfly='پروانه', turtle='لاک‌پشت')
    def scientific(value):
        mantissa, exponent = f'{value:.3e}'.split('e')
        return rf'${mantissa}\times10^{{{int(exponent)}}}$'
    table = [r'\begin{table}[htbp]',r'\centering',r'\small',
             r'\setlength{\tabcolsep}{4pt}',
             r'\caption{خطاهای مطلق مکان و کمینهٔ فاصلهٔ بی‌بعد در چهار آرایش مرزی و داخلی؛ همهٔ برنامه‌ها در بازپخش مستقل پذیرفته شدند.}',
             r'\label{tab:results-formation-images}',r'\begin{tabular}{lcccccc}',r'\hline',
             r'هدف & $N$ & $N_b+N_i$ & $T^*$ & $E_{\mathrm{RMS}}^*$ & $E_{\max}^*$ & $d_{\min}^*$\\',r'\hline']
    for r in selected:
        c,m=r['case'],r['metric'];d=m['methods']['dop853']
        table.append(' & '.join([names[c['shape']],f"${c['N']}$",f"${c['boundary_count']}+{c['N']-c['boundary_count']}$",
                                 f"${m['target_time']:.4f}$",scientific(d['endpoint_rms']),scientific(d['endpoint_max']),
                                 f"${d['minimum']['distance']:.6f}$"])+r'\\')
    table.extend([r'\hline',r'\end{tabular}',r'\end{table}'])
    (OUTPUT/'selected_table.tex').write_text('\n'.join(table)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--select', type=Path, help='Fixed selection JSON; otherwise largest accepted N, then largest clearance.')
    args=parser.parse_args()
    rows=records()
    for row in rows:
        audit(row)
    selected=[]
    fixed=json.loads(args.select.read_text()) if args.select else None
    for shape in NAMES:
        candidates=[r for r in rows if r['case']['shape']==shape and r['metric']['status']=='accepted']
        if fixed:
            chosen=next(r for r in candidates if r['folder'].name==fixed[shape])
        else:
            chosen=max(candidates,key=lambda r:(r['case']['N'],r['metric']['methods']['dop853']['minimum']['distance']))
        selected.append(chosen)
    export(rows, selected)
    style()
    gallery(selected)
    evolution(selected[0])
    validation(selected)
    print('Audited',len(rows),'trials; selected',[(r['case']['shape'],r['case']['N']) for r in selected])


if __name__=='__main__':
    main()
