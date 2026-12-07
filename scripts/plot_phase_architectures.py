"""Draw vector schematics for the trained models described in chapter three.

Layer sizes come from the research implementations: Particle_Shape_Reconstruction
323458e (parametric_particle_pinn), inverse_fromtrajectory_to_FlowReconstruction
f6b8690 (flow_operator, step 314000), Master_Magnetic a4fc9d7 (magnetic_operator
and master9), and Wall_deeponet_changeable 8b0e1f8 (geometry_operator, step 442400).
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

DEST = Path(__file__).resolve().parents[1] / 'figs' / 'phase_architectures'
INK, GRAY = '#172d40', '#4b6477'
BLUE, TEAL, AMBER = '#166994', '#237964', '#a65316'
ICE, MINT, SAND, PAPER = '#eff7fc', '#edf7f3', '#fff4ea', '#f4f7fa'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(9, height * .75))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 12), ylim=(height, 0))
    ax.axis('off')
    text(ax, .16, .29, title, size=17.5, bold=True, align='left')
    text(ax, .16, .69, subtitle, size=11.4, color=GRAY, align='left')
    return fig, ax


def text(ax, x, y, value, *, size=11.4, color=INK, bold=False, align='center'):
    ax.text(x, y, value, fontsize=size, color=color, ha=align, va='center',
            linespacing=1.28, weight='bold' if bold else 'normal', zorder=6)


def box(ax, x, y, width, height, *, fill=PAPER, edge='#ccdae5'):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0,rounding_size=.10',
                               facecolor=fill, edgecolor=edge, lw=.95, zorder=0))


def card(ax, x, y, w, h, title, body, *, color=BLUE, fill=ICE, size=10.6):
    box(ax, x, y, w, h, fill=fill, edge=color)
    text(ax, x+w/2, y+h*.24, title, size=11.5, bold=True, color=color)
    text(ax, x+w/2, y+h*.64, body, size=size)


def arrow(ax, x0, y0, x1, y1, color=GRAY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', shrinkA=0, shrinkB=0,
                                mutation_scale=10, linewidth=1.1, color=color, zorder=3))


def dots(ax, x, ys, color, radius):
    for y in ys:
        ax.add_patch(Circle((x, y), radius, facecolor='white', edgecolor=color, lw=1.0, zorder=4))


def links(ax, x0, y0, x1, y1, color):
    for a in y0:
        for b in y1:
            ax.plot((x0, x1), (a, b), color=color, lw=.65, alpha=.34, zorder=2)


def stack(ax, xvals, cy, widths, color, *, gates=False):
    """Columns show representative units. The numbers give the actual widths."""
    units = [cy + np.array([-.29, -.09, .29] if w > 3 else np.linspace(-.15, .15, w) if w == 2 else [0.])
             for w in widths]
    for i, (x, w, ys) in enumerate(zip(xvals, widths, units, strict=True)):
        dots(ax, x, ys, color, .073)
        if w > 3:
            text(ax, x, cy+.10, '⋮', color=color, size=10)
        text(ax, x, cy-.52, str(w), size=11.8, bold=True, color=color)
        if i < len(xvals)-1:
            text(ax, x, cy+.51, (f'Gate {i+1}' if gates else r'$\tanh$'), size=9.6, color=GRAY)
            links(ax, x, ys, xvals[i+1], units[i+1], color)
        else:
            text(ax, x, cy+.51, 'Linear', size=9.6, color=GRAY)


def pipeline(ax, y, heading, cards):
    text(ax, .18, y, heading, size=12.8, color=TEAL, bold=True, align='left')
    for i, (title, body) in enumerate(cards):
        x = .18 + 2.98*i
        card(ax, x, y+.28, 2.69, 1.14, title, body, color=TEAL, fill=MINT)
        if i < len(cards)-1:
            arrow(ax, x+2.72, y+.85, x+2.95, y+.85, color=TEAL)


def operator(ax, branch, trunk, widths, product, output, *, gates=False):
    box(ax, .16, 1.04, 11.68, 3.17)
    xvals = np.linspace(3.12, 7.50, len(widths))
    for cy, title, content, col, fill in [(1.87, 'Branch input', branch, BLUE, ICE),
                                        (3.40, 'Trunk input', trunk, TEAL, MINT)]:
        card(ax, .33, cy-.59, 2.20, 1.18, title, content, color=col, fill=fill, size=10)
        arrow(ax, 2.57, cy, 2.97, cy, color=col)
        stack(ax, xvals, cy, widths, col, gates=gates)
        arrow(ax, 7.65, cy, 8.06, 2.64 + .40*np.sign(cy-2.64), color=col)
    card(ax, 8.10, 1.81, 1.66, 1.65, 'Dot products', product, color=AMBER, fill=SAND, size=10)
    arrow(ax, 9.80, 2.64, 10.00, 2.64, color=AMBER)
    card(ax, 10.03, 1.81, 1.65, 1.65, 'Physical map', output, color=AMBER, fill=SAND, size=9.4)


def gated_detail(ax, width):
    box(ax, .16, 4.45, 11.68, 1.22)
    text(ax, .33, 4.68, 'Inside each gated branch or trunk', color=BLUE, size=11.5, bold=True, align='left')
    text(ax, 2.45, 5.19, r'$U=\tanh(W_U x+b_U)$'+'\n'+r'$V=\tanh(W_V x+b_V)$', size=11.6)
    text(ax, 6.00, 5.19, r'$Z_i=\tanh(W_i H_{i-1}+b_i)$'+'\n'+r'$H_i=Z_i\odot U+(1-Z_i)\odot V$', size=11.2)
    text(ax, 9.92, 5.19, f'{width} units in each of '+r'$U,V,Z_i,H_i$'+'\n'+r'$H_0=x,\quad i=1,2,3,4$', size=10.6)
    ax.vlines([4.32, 7.92], 4.96, 5.45, color='#c2d2df', lw=1)


def formation():
    fig, ax = canvas('Parametric PINN for particle release',
                     'Fixed time features, two linear readouts and exact initial conditions', 6.85)
    box(ax, .16, 1.07, 11.68, 3.72)
    card(ax, .34, 1.53, 2.60, 1.26, 'Time feature map',
         r'$t^*\;\rightarrow\;$ logarithmic scaling'+'\nChebyshev degree 24, QR')
    card(ax, .34, 3.02, 2.60, 1.10, 'Initial state', r'$\mathbf{q}_0^*,\ \mathbf{v}_0^*$', color=AMBER, fill=SAND)
    features = np.linspace(1.63, 4.25, 25)
    outputs = np.linspace(1.83, 4.04, 5)
    links(ax, 4.35, features, 6.29, outputs, BLUE)
    dots(ax, 4.35, features, BLUE, .044)
    dots(ax, 6.29, outputs[:4], BLUE, .131)
    dots(ax, 6.29, outputs[4:], TEAL, .131)
    for name, y in zip('ABCDE', outputs, strict=True):
        text(ax, 6.29, y, name, size=9.3)
        arrow(ax, 6.44, y, 7.49, 2.93+(y-2.93)*.4, color=TEAL if name=='E' else BLUE)
    text(ax, 4.35, 1.36, '25 fixed features', bold=True, color=BLUE)
    text(ax, 6.29, 1.36, '5 linear units', bold=True, color=BLUE)
    text(ax, 5.32, 4.49, '125 weights, no biases', size=10.9, color=BLUE)
    arrow(ax, 2.99, 2.16, 4.18, 2.61, color=BLUE)
    ax.plot([2.94, 3.42, 3.42, 8.66], [3.58, 3.58, 4.69, 4.69], color=AMBER, lw=1.1, zorder=3)
    arrow(ax, 8.66, 4.69, 8.66, 3.82, color=AMBER)
    card(ax, 7.55, 2.03, 2.22, 1.76, 'Fixed output map',
         r'$A,B,C,D\rightarrow b_x$'+'\n'+r'$E\rightarrow b_y$'+'\nHard initial state', color=AMBER, fill=SAND)
    arrow(ax, 9.81, 2.91, 10.10, 2.91, color=AMBER)
    card(ax, 10.15, 2.18, 1.48, 1.46, 'Position', r'$\widehat{\mathbf{q}}^*(t^*)$'+'\n'+r'$\widehat{\mathbf{v}}^*=\partial_{t^*}\widehat{\mathbf{q}}^*$', color=AMBER, fill=SAND, size=9.6)
    pipeline(ax, 5.07, 'Training on the Stokes equation', [
        ('Collocation', 'Time and\nrelease states'),
        ('Differentiate', 'Velocity and acceleration\nfrom predicted position'),
        ('Physics loss', 'Mean squared scaled\nStokes residual'),
        ('Update readouts', 'Adam: 1600 transverse,\n3000 axial; axial L-BFGS'),
    ])
    text(ax, 6, 6.69, 'Selected checkpoint: 4808   |   Fixed weights for release design', size=10.6, color=GRAY)
    return fig


def flow(wall=False):
    if wall:
        title = 'PI-DeepONet for variable wall geometry'
        branch = '515 features\n'+r'$257$ per wall + Re'
        trunk = '6 features\n'+r'Mapped $(\xi,\eta)$'+'\n+ 4 shape features'
        width, rank = 192, 128
        samples = 'Wall pairs and Re\nInterior and outlet points'
        loss = r'$\langle R_u^2+R_v^2\rangle$'+'\n'+r'$+\;10\langle T_x^2+T_y^2\rangle$'
        optimizer = 'Adam stages, then SOAP\nFinal: warmup + cosine'
        foot = 'Selected checkpoint: 442400   |   Fixed weights for wall design'
        lift = 'Geometry map\n'+r'$\psi^*,p^*$'+'\n'+r'$\rightarrow u^*,v^*,p^*$'
    else:
        title = 'PI-DeepONet for variable inlet profiles'
        branch = '259 features\n257 profile differences\n+ Re and profile mode'
        trunk = '106 features\n'+r'$(x^*,y^*)$, Fourier and'+'\naxial features'
        width, rank = 128, 64
        samples = 'Inlet profiles and Re\nInterior and outlet points'
        loss = 'Curvature-scaled NS\n'+r'$+\;10\times$ outlet loss'
        optimizer = 'Adam stages, then SOAP\nFinal stage: cosine decay'
        foot = 'Selected checkpoint: 314000   |   Fixed weights for path-based inversion'
        lift = 'Full spline lift\n'+r'$\psi^*,p^*$'+'\n'+r'$\rightarrow u^*,v^*,p^*$'
    fig, ax = canvas(title, r'Two independent branch–trunk pairs: one for $N_\psi$, one for $N_p$', 7.72)
    operator(ax, branch, trunk, [width]*4+[rank],
             f'Rank {rank} per pair\n'+r'$\langle B,T\rangle/\sqrt{r}$'+'\n'+r'$\longrightarrow N_\psi, N_p$', lift, gates=True)
    gated_detail(ax, width)
    pipeline(ax, 6.01, 'Training on steady Navier–Stokes and natural outlet conditions', [
        ('Collocation', samples),
        ('Residuals', 'Momentum in the domain\nNatural traction at outlet'),
        ('Physics loss', loss),
        ('Update all four nets', optimizer),
    ])
    text(ax, 6, 7.60, foot, size=10.6, color=GRAY)
    return fig


def magnetic():
    fig, ax = canvas('Neural models for magnetic motion',
                     '(a) Two-source PI-DeepONet: overdamped, local window map', 10.55)
    operator(ax, '40 features\n'+r'$17\times 2$ drive samples'+'\n'+r'$\mathbf{q}_j$, fluid inputs and $h$',
             '1 feature\n'+r'Local time $2s-1$', [96, 96, 96, 96],
             'Split each output\n'+r'into $2\times48$'+'\n'+r'One dot per $X,Z$',
             'Physics lift +\n'+r'$h^2s^2 E_a\,C_\theta$'+'\n'+r'$\mathbf{q}_\theta(s)$')
    pipeline(ax, 4.50, 'Training the window map', [
        ('Collocation', 'Drives, start, fluid, window\n1024 samples/update'),
        ('Differentiate', r'$\partial_s\mathbf{q}_\theta/h$'+'\nEvaluate overdamped RHS'),
        ('Physics loss', r'$\langle\|\mathbf{R}_m\|^2/2\rangle$'+'\nResidual scaled by '+r'$h$'),
        ('Update both nets', 'Adam with cosine decay\n24,000 updates'),
    ])
    text(ax, .18, 6.27, '(b) Inertial tracking: separate carrier-flow and particle PINNs',
         size=12.8, color=INK, bold=True, align='left')
    box(ax, .16, 6.59, 11.68, 3.68)
    for cy, title, body, widths, col, fill, loss_title, loss in [
        (7.55, 'Carrier-flow PINN', '1 radial feature', (32,32,1), BLUE, ICE,
         'Train carrier first', 'Momentum residual + flux penalty\nAdam, 6000 updates'),
        (9.27, 'Particle PINN', '9 features\nTime, state, drive, fluid', (96,96,96,2), TEAL, MINT,
         'Train particle with fixed carrier', 'Inertial residual, exact position/velocity ICs\nAdam + cosine, 15,000 updates')]:
        card(ax, .34, cy-.60, 2.32, 1.20, title, body, color=col, fill=fill, size=10.1)
        arrow(ax, 2.70, cy, 2.99, cy, color=col)
        stack(ax, np.linspace(3.15, 6.48, len(widths)), cy, widths, col)
        arrow(ax, 6.63, cy, 7.09, cy, color=col)
        card(ax, 7.15, cy-.60, 4.43, 1.20, loss_title, loss, color=col, fill=fill, size=10.3)
    arrow(ax, 9.40, 8.18, 9.40, 8.62, color=GRAY)
    text(ax, 6, 10.42, 'Fixed weights for tracking and two-source command design', size=10.6, color=GRAY)
    return fig


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, draw in [('01-release-pinn', formation), ('02-inlet-pi-deeponet', flow),
                       ('03-magnetic-networks', magnetic), ('04-wall-pi-deeponet', lambda: flow(wall=True))]:
        fig = draw()
        fig.savefig(DEST / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)


if __name__ == '__main__':
    main()
