"""Draw original vector schematics from the problem definitions in chapters/theory.tex."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np

DEST = Path(__file__).resolve().parent / 'figures'
DEST.mkdir(exist_ok=True)
INK, MUTED = '#172d40', '#4b6477'
BLUE, AMBER, GREEN = '#176997', '#ad510b', '#267d65'
PALE_BLUE, PALE_AMBER, PALE_GREEN = '#ecf6fb', '#fff2e4', '#eaf6ef'
PALE = '#f2f6f9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})


def canvas(height, ymax):
    fig = plt.figure(figsize=(12, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 12), ylim=(0, ymax))
    ax.axis('off')
    return fig, ax


def label(ax, x, y, value, *, size=11.2, color=INK, bold=False, align='center'):
    ax.text(x, y, value, fontsize=size, color=color, ha=align, va='center',
            linespacing=1.28, weight='bold' if bold else 'normal', zorder=8)


def arrow(ax, start, end, *, color=MUTED, width=1.45, head=11, bend=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=head,
                                color=color, linewidth=width, shrinkA=0, shrinkB=0,
                                connectionstyle=f'arc3,rad={bend}', zorder=6))


def box(ax, x, y, width, height, *, fill, edge, radius=.10):
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                               boxstyle=f'round,pad=0,rounding_size={radius}',
                               facecolor=fill, edgecolor=edge, lw=1.15, zorder=3))


def badge(ax, x, y, word, detail, color, fill):
    box(ax, x, y-.19, 3.64, .38, fill=fill, edge=fill)
    label(ax, x+.12, y, word, size=9.4, bold=True, color=color, align='left')
    label(ax, x+1.00, y, detail, size=9.4, align='left')


def badges(ax, known, unknown, target):
    badge(ax, .25, .31, 'GIVEN', known, BLUE, PALE_BLUE)
    badge(ax, 4.18, .31, 'FIND', unknown, AMBER, PALE_AMBER)
    badge(ax, 8.11, .31, 'CHECK', target, GREEN, PALE_GREEN)


LEFT, RIGHT, BOT, TOP = 2.64, 9.40, 1.02, 2.29
MID = (TOP + BOT) / 2


def channel(ax, *, curved=False, design=False, contact=False):
    frac = np.linspace(0, 1, 401)
    x = LEFT + (RIGHT-LEFT)*frac
    band = np.clip((frac-.1)/.8, 0, 1)
    shape = np.sin(np.pi*band)**2
    if curved:
        lower = BOT + .29*shape*(.25 + .75*np.sin(1.7*np.pi*band-.45))
        upper = TOP + .32*shape*np.sin(1.55*np.pi*band+.35)
    else:
        lower, upper = np.full_like(x, BOT), np.full_like(x, TOP)
    ax.fill_between(x, lower, upper, color=PALE, zorder=1)
    ax.plot(x, lower, color=AMBER if design else INK, lw=2.25, zorder=4)
    ax.plot(x, upper, color=AMBER if design else INK, lw=2.25, zorder=4)
    edge = AMBER if design else INK
    if not contact:
        label(ax, 5.98, 2.87,
              r'Design walls $b(x^*), h(x^*)$  |  $\mathbf{U}^*=\mathbf{0}$' if design else
              r'Given walls $b(x^*), h(x^*)$  |  $\mathbf{U}^*=\mathbf{0}$' if curved else
              r'No-slip walls $y^*=0,1$  |  $\mathbf{U}^*=\mathbf{0}$',
              color=edge, size=11.7, bold=True)
        top_i=int(.57*len(x)); ax.plot([x[top_i], x[top_i]], [upper[top_i]+.02, 2.71], color=edge, lw=.9, zorder=2)
        # Short leader on the bottom wall, clear of the domain dimensions.
        j=int(.72*len(x));ax.plot([x[j], x[j]], [lower[j]-.04, .91], color=edge, lw=.9)
        label(ax, x[j]+.06, .83, r'$\mathbf{U}^*=\mathbf{0}$', color=edge, size=9.8)
    else:
        ax.plot(x, lower+.08, color=MUTED, lw=.8, ls=(0,(3,3)))
        ax.plot(x, upper-.08, color=MUTED, lw=.8, ls=(0,(3,3)))
        label(ax, 6.05, 2.76, r'Stationary no-slip walls  |  $y^*=0,0.30$', size=11.8, bold=True)
        ax.plot([6.7,6.7],[TOP+.03,2.60],lw=.9,color=INK)
        label(ax, 6.04, .77, 'Dashed lines denote the particle-centre contact limits', size=10, color=MUTED)
    ax.vlines([LEFT,RIGHT], BOT, TOP, lw=1.1, color=MUTED, linestyles=(0,(3,3)), zorder=2)
    return x, lower, upper


def boundaries(ax, *, mode='profile', show_inlet=True):
    inlet = {'profile': r'$u^*=f^*(y^*)$', 'inverse': r'$u^*=f^*(y^*)$ (unknown)',
             'parabolic': r'$u^*=6y^*(1-y^*)$'}[mode]
    color = AMBER if mode=='inverse' else BLUE
    if show_inlet:
        label(ax, 1.10, 2.21, r'Inlet  $x^*=0$', color=color, bold=True)
        label(ax, 1.10, 1.79, inlet+'\n'+r'$v^*=0$', color=color, size=11)
    # Reserve the velocity profile glyph for problems with a prescribed inlet.
    if not show_inlet:
        pass
    elif mode=='inverse':
        arrow(ax, (LEFT-.43, MID), (LEFT+.15, MID), color=color, head=8)
    else:
        stations = np.linspace(.13,.87,7)
        skew = 1+.47*(2*stations-1) if mode=='profile' else np.ones_like(stations)
        for t, scale in zip(stations,skew,strict=True):
            y = BOT+(TOP-BOT)*t
            arrow(ax,(LEFT-.1-.44*4*t*(1-t)*scale,y),(LEFT+.12,y),color=color,head=7,width=1)
    label(ax, 10.77, 2.21, r'Outlet  $x^*=5$', bold=True)
    label(ax, 10.77, 1.67, r'$\mathrm{Re}^{-1}\partial_{x^*}u^*-p^*=0$'+'\n'+
          r'$\mathrm{Re}^{-1}\partial_{x^*}v^*=0$'+'\nNatural traction', size=10.4)
    arrow(ax,(RIGHT-.05,MID),(RIGHT+.41,MID),color=MUTED,width=1.25,head=8)


def trace(ax, x, y, *, color=BLUE, style='-', samples=0, linewidth=2.1, head=True):
    ax.plot(x,y,ls=style,lw=linewidth,color=color,zorder=5)
    if head:
        k=max(2,len(x)*4//5)
        arrow(ax,(x[k-2],y[k-2]),(x[k],y[k]),color=color,width=linewidth,head=9)
    if samples:
        ids=np.linspace(0,len(x)-1,samples,dtype=int)
        ax.scatter(x[ids],y[ids],s=15,facecolor='white',edgecolor=color,lw=1,zorder=7)


def start(ax, x, y, *, dx=None, dy=None):
    ax.scatter([x],[y],s=42,facecolor=BLUE,edgecolor='white',lw=1,zorder=8)
    if dx is not None:
        arrow(ax,(x,y),(x+dx,y+dy),color=BLUE,head=10)


def goal(ax,x,y):
    ax.scatter([x],[y],marker='*',s=135,facecolor=GREEN,edgecolor='white',lw=.8,zorder=9)


def formation(ax):
    channel(ax,contact=True)
    label(ax,1.08,2.16,'Prescribed carrier',bold=True,color=BLUE)
    label(ax,1.08,1.67,r'$U_x^*=4\eta(1-\eta),\ U_y^*=0$'+'\n'+r'$\eta=y^*/H^*,\ \mathrm{Re}=10$',size=9.8)
    label(ax,10.6,2.17,'Open ends',bold=True)
    label(ax,10.6,1.70,r'$x^*=0,2.2$'+'\nExit stops tracking',size=10.3)
    arrow(ax,(RIGHT-.08,1.59),(RIGHT+.41,1.59),width=1.2,head=9)
    zz=np.linspace(0,1,100)
    for x0,y0,xe,ye in [(3.14,1.12,7.28,1.44),(4.34,2.19,7.85,1.77),(5.15,1.12,8.33,1.44)]:
        trace(ax,x0+(xe-x0)*zz,y0+(ye-y0)*(1-(1-zz)**2),color=AMBER)
        start(ax,x0,y0,dx=.35,dy=.20 if y0<MID else -.20)
        goal(ax,xe,ye)
    label(ax,3.98,1.39,r'Release $(\mathbf{q}_{0,i}^*,\mathbf{v}_{0,i}^*,s_i^*)$',size=9.7,color=BLUE)
    label(ax,7.82,1.98,r'Assigned goals $\mathbf{g}_i^*$ at $T^*$',size=10.3,color=GREEN)
    badges(ax,'Carrier flow and goal pattern','Release positions, velocities, times','Endpoint error and minimum gap')


def direct_flow(ax):
    channel(ax)
    boundaries(ax, show_inlet=False)
    label(ax, 1.13, 2.88, 'Variable inlet', bold=True, color=BLUE)
    label(ax, 1.14, 2.55, r'$u^*(0,y^*)=f_i^*(y^*),\ v^*=0$', size=10, color=BLUE)
    profiles = ax.inset_axes([.43, BOT, 1.28, 1.20], transform=ax.transData)
    eta = np.linspace(0, 1, 257)
    # All three illustrative profiles have zero wall values and unit mean.
    values = [6*eta*(1-eta), 630*eta**4*(1-eta)**4,
              6*eta*(1-eta)*(1+.65*np.cos(np.pi*eta))]
    for i, (value, color) in enumerate(zip(values, [BLUE, AMBER, GREEN], strict=True), 1):
        profiles.plot(value, eta, color=color, lw=1.5)
        label(ax, .47+(i-1)*.52, .59, rf'$f_{i}^*$', color=color, size=10)
    profiles.set(xlim=(0, 2.7), ylim=(0, 1), xticks=[0, 1.5], yticks=[0, 1])
    profiles.set_xlabel(r'$u^*$', labelpad=0, fontsize=9)
    profiles.set_ylabel(r'$y^*$', labelpad=1, fontsize=9)
    profiles.tick_params(labelsize=8, length=2, pad=2)
    for side in ['top', 'right']:
        profiles.spines[side].set_visible(False)
    profiles.spines['left'].set_color(MUTED)
    profiles.spines['bottom'].set_color(MUTED)
    arrow(ax, (1.86, MID), (LEFT+.13, MID), color=BLUE, width=1.2, head=9)
    label(ax, 2.17, 1.95, r'Select $f_i^*$', size=9.4, color=BLUE)
    xx=np.linspace(3.28,8.74,120); t=np.linspace(0,1,len(xx));yy=1.27+.54*(1-np.exp(-2.9*t))-.10*t
    trace(ax,xx,yy,color=AMBER);start(ax,xx[0],yy[0],dx=.31,dy=.13)
    label(ax,3.63,1.10,r'$(\mathbf{r}_0^*,\mathbf{v}_{p,0}^*)$',size=9.5,color=BLUE)
    label(ax,6.06,1.96,r'Steady flow solution $(u^*,v^*,p^*)$',size=12,color=AMBER,bold=True)
    label(ax,7.35,1.26,r'Stokes particle path $\mathbf{r}_p^*(t^*)$',color=AMBER,size=10)
    badges(ax,r'$f_i^*(y^*),\ \mathrm{Re}$ and release state','Field and path for each inlet','FEM fields and independent path')


def magnetic(ax, inverse=False):
    # Normalized axial/transverse sketch, with sources off scale.
    ax.fill_between([LEFT,RIGHT],[BOT,BOT],[TOP,TOP],color=PALE,zorder=1)
    ax.hlines([BOT,TOP],LEFT,RIGHT,color=INK,lw=2.15,zorder=4)
    ax.hlines(MID,LEFT,RIGHT,color='#bac9d3',lw=.8,ls='--',zorder=2)
    ax.vlines([LEFT,RIGHT],BOT,TOP,lw=.9,color=MUTED,linestyles='dashed',zorder=2)
    color,fill = (AMBER,PALE_AMBER) if inverse else (BLUE,PALE_BLUE)
    for cy, side in [(2.77, 'R'), (.88, 'L')]:
        for radius, alpha in [(.29,.25), (.22,.48), (.15,.78)]:
            ax.add_patch(Circle((.52,cy), radius, facecolor='none',
                                edgecolor=color, linewidth=1.2, alpha=alpha, zorder=5))
        ax.add_patch(Circle((.52,cy), .065, facecolor=color, edgecolor=color, zorder=6))
        box(ax,.91,cy-.19,1.52,.38,fill=fill,edge=color)
        label(ax,1.67,cy,rf'{side} source  $a_{side}(\tau)$',size=10.1,color=color,bold=True)
    arrow(ax,(2.46,2.77),(4.39,2.41),color=color,head=8,bend=-.07)
    arrow(ax,(2.46,.88),(4.39,.94),color=color,head=8,bend=.07)
    label(ax,5.89,2.73,r'Stationary tube walls $X=\pm1$  |  $U_Z^*=0$',size=11.6,bold=True)
    ax.plot([6.65,6.65],[TOP+.05,2.54],lw=.9,color=INK)
    label(ax,10.66,2.14,'Prescribed flow',color=BLUE,bold=True)
    label(ax,10.66,1.64,r'$U_Z^*=\bar U^*(1-X^2)$'+'\nAxial throughflow',size=10.6,color=BLUE)
    arrow(ax,(RIGHT-.05,MID),(RIGHT+.40,MID),head=9)
    label(ax,10.62,1.03,'Source spacing not to scale',size=8.6,color=MUTED)
    ax.plot([6.65,6.65],[BOT-.02,.91],lw=.9,color=INK)
    label(ax,6.65,.83,r'Wall $X=-1$',size=9.2)
    xx=np.linspace(3.23,8.94,120);t=np.linspace(0,1,len(xx));base=1.48+.49*t+.17*np.sin(2.3*np.pi*t)*(1-.45*t)
    if inverse:
        trace(ax,xx,base,color=GREEN,style=(0,(4,2)),samples=8,head=False)
        trace(ax,xx,base-.11*np.sin(np.pi*t),color=AMBER,head=False)
        goal(ax,xx[-1],base[-1]);label(ax,7.38,1.37,r'Dashed target $X_{\mathrm{tar}}(Z)$',size=9.7,color=GREEN)
        label(ax,5.65,2.07,'Solid candidate path',size=10,color=AMBER)
        badges(ax,'Tube, flow, release and target','Admissible magnetic commands','Transverse error and reach')
    else:
        trace(ax,xx,base,color=AMBER);label(ax,7.09,1.29,r'Predicted path $\mathbf{q}(\tau)$',size=10,color=AMBER)
        label(ax,6.02,2.08,r'$|a_L|+|a_R|\leq\sqrt{0.5}$',size=11)
        badges(ax,'Two drives, carrier and start','Path over consecutive windows','Independent ODE integration')
    start(ax,xx[0],base[0]);label(ax,3.20,1.25,r'$\mathbf{q}_0$',size=9.5,color=BLUE)
    arrow(ax,(.48,1.41),(.83,1.41),width=1,head=8);arrow(ax,(.48,1.41),(.48,1.86),width=1,head=8)
    label(ax,.96,1.41,r'$Z$',size=9);label(ax,.48,1.98,r'$X$',size=9)


def wall(ax, inverse=False):
    channel(ax,curved=True,design=inverse);boundaries(ax,mode='parabolic')
    if inverse:
        xx=np.linspace(LEFT,RIGHT,160);t=np.linspace(0,1,len(xx));yy=MID+.29*t**1.5-.02*np.sin(2*np.pi*t)
        trace(ax,xx,yy,color=AMBER);start(ax,LEFT,MID);goal(ax,RIGHT,BOT+(TOP-BOT)*.833)
        label(ax,3.78,1.37,r'Centre release  $\mathbf{v}_{p,0}^*=0$',color=BLUE,size=9.6)
        label(ax,8.80,2.64,r'$y_j^*=j/6$',color=GREEN,size=11,bold=True)
        arrow(ax,(9.02,2.54),(RIGHT-.08,BOT+(TOP-BOT)*.833+.02),color=GREEN,head=8)
        ax.scatter([RIGHT],[yy[-1]],s=27,color=AMBER,zorder=7)
        label(ax,8.89,1.48,r'$y_{\rm out}^*$',color=AMBER,size=9.7)
        arrow(ax,(9.04,1.58),(RIGHT-.035,yy[-1]-.035),color=AMBER,width=.95,head=7)
        badges(ax,r'$\mathrm{Re}=30$, centre release, target','Wall-shape coefficients','Outlet error and no wall contact')
    else:
        for f in [.29,.50,.71]:
            xx=np.linspace(3.05,8.99,130);frac=(xx-LEFT)/(RIGHT-LEFT);z=np.clip((frac-.10)/.8,0,1)
            yy=BOT+(TOP-BOT)*f+.18*np.sin(np.pi*z)**2*np.sin(1.45*np.pi*z)
            trace(ax,xx,yy,color='#6ca8c6',linewidth=1.25)
        label(ax,6.0,2.07,r'Steady flow field $(u^*,v^*,p^*)$',color=AMBER,bold=True,size=11.6)
        badges(ax,r'$b,h$ and $\mathrm{Re}$, fixed per case','Flow field on given geometry','Independent FEM field')


def inverse_flow(ax, mode):
    channel(ax);boundaries(ax,mode='inverse')
    a=np.linspace(0,1,130)
    if mode=='timed':
        for x0,y0,end,off in [(3.10,1.20,8.33,.66),(3.45,2.10,8.70,-.47)]:
            xx=x0+(end-x0)*a; yy=y0+off*np.sin(1.06*a)
            trace(ax,xx,yy,samples=6);start(ax,x0,y0,dx=.27,dy=.15 if off>0 else -.10)
        label(ax,6.51,2.12,r'Two timed tracks $\{\mathbf{r}_i^*(t_k^*)\}$',size=10.8,color=BLUE,bold=True)
        label(ax,6.17,1.18,r'Known $\mathbf{r}_{i,0}^*,\ \mathbf{v}_{p,i,0}^*,\ \mathrm{St}_i$',size=10.2,color=BLUE)
        badges(ax,'Timed tracks and initial states','Inlet shape and mean speed','Track fit and independent replay')
    elif mode=='soap':
        ax.axvspan(LEFT+.02,LEFT+.92,ymin=BOT/3.15,ymax=TOP/3.15,facecolor='#e4f2e9',zorder=2)
        for x0,y0,end,off in [(4.42,1.31,8.77,.41),(5.28,2.11,8.73,-.37)]:
            trace(ax,x0+(end-x0)*a,y0+off*np.sin(1.02*a),samples=5);start(ax,x0,y0)
        for x0,y0,off in [(2.87,1.19,.50),(3.12,2.08,-.42)]:
            xx=x0+2.10*a;yy=y0+off*np.sin(1.12*a)
            trace(ax,xx,yy,color=GREEN,samples=4);start(ax,x0,y0)
        label(ax,3.19,2.55,'Near-inlet zone',size=10,color=GREEN,bold=True)
        label(ax,6.57,2.11,'Random launches shared across designs',size=10,color=BLUE)
        label(ax,4.76,1.14,'Added tracks in mixed design',size=9.3,color=GREEN)
        badges(ax,'Timed tracks from two designs','Inlet shape and mean speed','Inlet error and held-out tracks')
    else:
        for x0,y0,end,off in [(2.99,1.16,7.41,.63),(3.28,2.15,7.91,-.44)]:
            xx=x0+(end-x0)*a**1.55;yy=y0+off*np.sin(1.52*a)
            trace(ax,xx,yy,samples=8);start(ax,x0,y0,dx=.04,dy=.22 if off>0 else -.20)
        label(ax,6.28,2.11,r'Untimed points $\{\mathbf{q}_{i,j}^*\}$',size=11.1,color=BLUE,bold=True)
        label(ax,6.40,1.22,'Observation: geometry and point order',size=10.2,color=MUTED)
        badges(ax,'Ordered points and initial states','Inlet shape and mean speed','Inlet error and geometric replay')


def card(ax,x,y,w,h,title,body,color,fill):
    box(ax,x,y,w,h,fill=fill,edge=color)
    label(ax,x+w/2,y+h*.70,title,bold=True,color=color,size=10.5)
    label(ax,x+w/2,y+h*.35,body,size=9.7)


WORKFLOWS = {
    '01-formation': [
        ('Inputs',r'$t^*,\ \mathbf{q}_0^*,\ \mathbf{v}_0^*$'),
        ('Time features',r'$\log$ time, 25 Chebyshev modes'+'\nQR conditioning'),
        ('Parametric PINN',r'Five linear outputs $A$–$E$'+'\n125 trainable weights'),
        ('Hard initial state',r'$\widehat{\mathbf{q}}^*(t^*)$ and derivatives'),
        ('Schedule and replay','Assign goals and check gaps'),
    ],
    '02-inlet-forward': [
        ('Branch / trunk',r'$257$ profile differences + $2$ features'+'\n'+r'Spatial query $(x^*,y^*)$'),
        ('PI-DeepONet',r'Separate rank-64 pairs'+'\n'+r'for $N_\psi$ and $N_p$'),
        ('Physical field',r'Base + correction $\to\ (\psi^*,p^*)$'+'\n'+r'Differentiate $\psi^*$ for $u^*,v^*$'),
        ('Particle motion','Integrate Stokes dynamics\nfrom known initial state'),
    ],
    '03-magnetic-forward': [
        ('Branch / trunk',r'$17$ samples per drive, $\mathbf{q}_j,h,\pi$'+'\n'+r'Local time $s$'),
        ('PI-DeepONet',r'Rank-48 corrections'+'\n'+r'for $X$ and $Z$'),
        ('Local trajectory',r'$\mathbf{q}_j$ + physics base + correction'+'\n'+r'$\mathbf{q}_\theta(0)=\mathbf{q}_j$'),
        ('Window chain','Pass final position\nto the next window'),
    ],
    '04-wall-forward': [
        ('Branch / trunk',r'$257$ samples per wall + Re'+'\n'+r'$(\xi,\eta)$ and four local features'),
        ('PI-DeepONet',r'Separate rank-128 pairs'+'\n'+r'for $N_\psi$ and $N_p$'),
        ('Physical field',r'Map square to channel'+'\n'+r'$\psi^*,p^*\ \to\ (u^*,v^*,p^*)$'),
        ('Evaluation','Compare fields with FEM\non the same geometry'),
    ],
    '05-timed-inverse': [
        ('Candidate inlet',r'Nonnegative spline shape and $A$'),
        ('Fixed flow DeepONet',r'Field for $(f^*,\mathrm{Re})$'),
        ('Integral path fit','Observed times and positions'),
        ('Cost and selection','Mismatch + regularization\nConstrained optimization'),
        ('Independent replay','Integrate at predicted positions'),
    ],
    '06-soap-inverse': [
        ('Candidate inlet',r'Cosine coefficients and $A$'),
        ('Fixed DeepONet','SOAP-trained checkpoint'),
        ('Timed path fit','Integral prediction + weighted loss'),
        ('Rank candidates','Compare release designs\nusing validation tracks'),
        ('Test-track replay','Inlet and trajectory errors'),
    ],
    '07-untimed-inverse': [
        ('Candidate inlet',r'Nonnegative spline and $A$'),
        ('Fixed flow DeepONet','Velocity along observed segments'),
        ('Infer local time','Tangential dynamics\nand positive time steps'),
        ('Geometry fit','Segment displacement + penalties'),
        ('Independent replay','Compare shape by arc length'),
    ],
    '09-wall-inverse': [
        ('Candidate geometry',r'Spline coefficients $\mathbf{c}$'),
        ('Fixed wall DeepONet','Steady field for each candidate'),
        ('Particle replay',r'Stokes ODE $\to y_{\mathrm{out}}^*$'),
        ('Design cost',r'$|y_{\mathrm{out}}^*-y_j^*|$'+'\n'+r'Check wall contact'),
        ('FEM verification','Replay on both meshes'),
    ],
}


def workflow(ax, case):
    if case=='08-magnetic-inverse':
        for y,tag,middle,last in [
            (.96,'INERTIAL',('Inertial step model',r'$\mathcal{T}_9\to(\mathbf{q}_{k+1},\mathbf{V}_{k+1})$'),('Stepwise selection','Match target transverse position')),
            (.21,'GEOMETRY',('Fixed magnetic PI-DeepONet','Chain windows for both drives'),('Constrained fit','Match target shape and complete reach')),
        ]:
            label(ax,.85,y+.29,tag,bold=True,size=9.4,color=MUTED)
            for i,(title,body) in enumerate([('Target geometry',r'$X_{\mathrm{tar}}(Z)$ and known start'),middle,last]):
                x=1.66+i*3.48
                color,fill=[(BLUE,PALE_BLUE),(AMBER,PALE_AMBER),(GREEN,PALE_GREEN)][i]
                box(ax,x,y,3.1,.60,fill=fill,edge=color)
                label(ax,x+1.55,y+.40,title,bold=True,color=color,size=10.4)
                label(ax,x+1.55,y+.18,body,size=9.6)
                if i<2:arrow(ax,(x+3.12,y+.30),(x+3.45,y+.30),head=8,width=1.15)
        label(ax,7.05,.095,'Both routes are evaluated by independent replay.',size=8.9,color=MUTED)
        return
    steps=WORKFLOWS[case]
    n=len(steps);gap=.21;left=.24;w=(12-2*left-(n-1)*gap)/n
    loop='inverse' in case
    y=.48 if loop else .30
    for i,(title,body) in enumerate(steps):
        x=left+i*(w+gap)
        color,fill=(BLUE,PALE_BLUE) if i==0 else (GREEN,PALE_GREEN) if i==n-1 else (AMBER,PALE_AMBER)
        if i==0 and title=='Branch / trunk':
            for cy,name,features in zip([.98,.40],['Branch','Trunk'],body.split('\n'),strict=True):
                box(ax,x,cy-.245,w,.49,fill=fill,edge=color)
                label(ax,x+w/2,cy+.082,name,bold=True,color=color,size=10)
                label(ax,x+w/2,cy-.105,features,size=9.3)
                arrow(ax,(x+w+.01,cy),(x+w+gap-.015,y+.405),head=7,width=1.05)
            continue
        card(ax,x,y,w,.81,title,body,color,fill)
        if i<n-1:arrow(ax,(x+w+.01,y+.40),(x+w+gap-.015,y+.40),head=8,width=1.15)
    if loop:
        x0=left+w*.50; x1=left+3*(w+gap)+w*.50
        if case=='06-soap-inverse':x1=left+2*(w+gap)+w*.50
        ax.plot([x1,x1,x0],[y-.015,.22,.22],color=MUTED,lw=1.05,zorder=2)
        arrow(ax,(x0,.22),(x0,y-.015),head=8,width=1.05)
        label(ax,(x0+x1)/2,.105,'Update the candidate with fixed network weights',size=8.8,color=MUTED)
    elif case=='01-formation':
        label(ax,5.98,.14,'Stokes residual for training. Initial position and velocity enter the output construction.',size=9.2,color=MUTED)
    else:
        label(ax,5.98,.14,'Training uses physics residuals. Comparison uses independent numerical solutions.',size=9.2,color=MUTED)


CASES = {
    '01-formation': formation,
    '02-inlet-forward': direct_flow,
    '03-magnetic-forward': magnetic,
    '04-wall-forward': wall,
    '05-timed-inverse': lambda ax: inverse_flow(ax,'timed'),
    '06-soap-inverse': lambda ax: inverse_flow(ax,'soap'),
    '07-untimed-inverse': lambda ax: inverse_flow(ax,'untimed'),
    '08-magnetic-inverse': lambda ax: magnetic(ax,inverse=True),
    '09-wall-inverse': lambda ax: wall(ax,inverse=True),
}


if __name__ == '__main__':
    for name,draw in CASES.items():
        fig,ax=canvas(3.15,3.15)
        draw(ax);fig.savefig(DEST/f'{name}-problem.pdf');plt.close(fig)
        fig,ax=canvas(1.65,1.65)
        workflow(ax,name);fig.savefig(DEST/f'{name}-method.pdf');plt.close(fig)
