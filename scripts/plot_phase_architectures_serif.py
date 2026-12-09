"""Render chapter-three network schematics and an old/new vector proof.

Model widths and training settings follow plot_phase_architectures.py and
chapters/theory.tex. Run from any directory with Matplotlib; the comparison
PDF also requires PyMuPDF.
"""
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "figs/phase_architectures/serif"
INK, BLUE, GRAY = "#202d3d", "#3c668d", "#506279"
PALE, NODE = "#f4f7fa", "#e6eef5"
DASH = (0, (4, 3))
plt.rcParams.update({
    "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
    "pdf.fonttype": 42,
})


def canvas(height, title):
    fig = plt.figure(figsize=(12, height * 12 / 16))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 16), ylim=(height, 0), aspect="equal")
    ax.axis("off")
    label(ax, .25, .35, title, size=17, align="left")
    return fig, ax


def label(ax, x, y, value, *, size=11, color=INK, align="center", **kwargs):
    ax.text(x, y, value, color=color, size=size, ha=align, va="center",
            linespacing=1.28, zorder=6, **kwargs)


def frame(ax, x, y, w, h, *, title=None, fill="white", dashed=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=.09",
        linewidth=.95, edgecolor=BLUE, facecolor=fill,
        linestyle=DASH if dashed else "-", zorder=0,
    ))
    if title:
        label(ax, x + w / 2, y, title, size=13.5, color=BLUE,
              bbox=dict(facecolor="white", edgecolor="none", pad=3))


def arrow(ax, *points, dashed=False):
    if len(points) > 2:
        x, y = zip(*points[:-1])
        ax.plot(x, y, color=INK, lw=.85, ls=DASH if dashed else "-", zorder=2)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], color=INK, linewidth=.85,
        arrowstyle="->", mutation_scale=10, shrinkA=0, shrinkB=0,
        linestyle=DASH if dashed else "-", zorder=3,
    ))


def circle(ax, x, y, value, radius=.24, *, fill=PALE, size=15):
    ax.add_patch(Circle((x, y), radius, fc=fill, ec=BLUE, lw=.9, zorder=4))
    if value:
        label(ax, x, y, value, size=size)


def layer_diagram(ax, x0, x1, cy, widths, descriptors, *, span=.86):
    """Show representative neurons with the trained width above each column."""
    xs = np.linspace(x0, x1, len(widths))
    positions = [cy + np.linspace(-span / 2, span / 2, w if w <= 5 else 4)
                 if w > 1 else np.array([cy]) for w in widths]
    for i, (x, width, ys, description) in enumerate(zip(xs, widths, positions, descriptors, strict=True)):
        if i:
            for a in positions[i - 1]:
                for b in ys:
                    ax.plot([xs[i - 1], x], [a, b], color=GRAY, lw=.53,
                            alpha=.62, zorder=1)
        for y in ys:
            circle(ax, x, y, None, radius=.079,
                   fill=NODE if i == len(xs) - 1 else "white")
        label(ax, x, cy - span / 2 - .23, str(width), color=BLUE, size=10.4)
        label(ax, x, cy + span / 2 + .23, description, color=GRAY, size=9.6)


def card(ax, x, y, w, h, title, body, *, dashed=False, fill=PALE, size=10.5):
    frame(ax, x, y, w, h, fill=fill, dashed=dashed)
    label(ax, x + w / 2, y + .24, title, size=11.6)
    label(ax, x + w / 2, y + (h + .24) / 2, body, size=size, color=GRAY)


def operator(ax, y, widths, branch, trunk, output, detail, *, gated):
    frame(ax, 2.45, y, 7.87, 4.12, title="PI-DeepONet", dashed=True)
    for name, pos, inputs, output_name in [
        ("Branch net", y + 1.18, branch, r"$\mathbf{B}$"),
        ("Trunk net", y + 3.00, trunk, r"$\mathbf{T}$"),
    ]:
        label(ax, 4.65, pos - .88, name, size=12)
        label(ax, 1.11, pos, inputs, size=10)
        arrow(ax, (2.12, pos), (2.76, pos))
        descriptors = ([f"Gate {i}" for i in range(1, 5)] if gated
                       else [r"$\tanh$"] * (len(widths) - 1)) + ["Linear"]
        layer_diagram(ax, 2.90, 6.37, pos, widths, descriptors)
        arrow(ax, (6.48, pos), (6.90, pos))
        label(ax, 7.06, pos, output_name, size=12, color=BLUE)
        end_y = y + 2.09
        arrow(ax, (7.30, pos), (7.73, end_y + .19 * np.sign(pos - end_y)))
    cy = y + 2.09
    circle(ax, 7.84, cy, r"$\cdot$", radius=.22, fill=NODE)
    label(ax, 9.28, cy + 1.07, "Dot products\n" + detail, size=9.2, color=GRAY)
    arrow(ax, (8.07, cy), (8.37, cy))
    card(ax, 8.41, cy - .77, 1.74, 1.54, "Output map", output, size=9.9)
    return 10.15, cy


def training(ax, start, heading_y, blocks, optimizer, *, loss=r"$\mathcal{L}$"):
    label(ax, 13.24, heading_y, "Physics-informed training", color=BLUE, size=13.4)
    x, cy = start
    join_x = 10.74
    ax.plot([x, join_x], [cy, cy], color=INK, lw=.85, zorder=2)
    for center, title, body, weighted in blocks:
        card(ax, 11.02, center - .56, 2.61, 1.12, title, body,
             dashed=weighted, fill="white", size=10.1)
        arrow(ax, (join_x, cy), (join_x, center), (10.98, center), dashed=weighted)
        if center == cy:
            arrow(ax, (13.63, cy), (14.06, cy))
        else:
            arrow(ax, (13.63, center), (14.33, center),
                  (14.33, cy + .25 * np.sign(center - cy)), dashed=weighted)
    circle(ax, 14.33, cy, loss)
    arrow(ax, (14.57, cy), (15.36, cy))
    label(ax, 15.58, cy, r"$\theta^*$", size=14)
    label(ax, 13.27, max(b[0] for b in blocks) + .91, optimizer, size=10.5, color=GRAY)


def flow(wall=False):
    case = "variable wall geometry" if wall else "variable inlet profiles"
    fig, ax = canvas(7.25, f"PI-DeepONet for {case}")
    width, rank = (192, 128) if wall else (128, 64)
    branch = ("515 branch features\n257 samples per wall\n+ Re" if wall else
              "259 branch features\n257 profile\ndifferences\nRe and profile mode")
    trunk = ("6 trunk features\nMapped $(\\xi,\\eta)$\n4 local shape features" if wall else
             "106 trunk features\n$(x^*,y^*)$, Fourier\nand axial features")
    lift = "Geometry map" if wall else "Full spline lift"
    y = 1.02
    start = operator(ax, y, [width] * 4 + [rank], branch, trunk,
                     r"$N_\psi,\ N_p$" + "\n" + lift + "\n" + r"$\psi^*,p^*\to u^*,v^*,p^*$",
                     detail=r"$\langle B,T\rangle/\sqrt{r}$", gated=True)
    training(ax, start, y, [
        (y + 1.16, "Momentum residual", r"$\langle R_u^2+R_v^2\rangle$" if wall else
         "Navier–Stokes residual\nscaled by inlet curvature", False),
        (y + 3.01, "Natural outlet traction", r"$10\langle T_x^2+T_y^2\rangle$" if wall else
         "10 × outlet residual loss", True),
    ], "Adam stages, then SOAP\n" + ("Final warmup and cosine decay" if wall else "Final cosine decay"))
    label(ax, 6.38, 4.89,
          r"Two independent branch–trunk pairs for $N_\psi$ and $N_p$", color=BLUE)
    frame(ax, 2.45, 5.57, 7.87, 1.18, title="Gated branch and trunk")
    label(ax, 4.09, 6.15, r"$U=\tanh(W_U x+b_U)$" + "\n" + r"$V=\tanh(W_V x+b_V)$", size=10.4)
    label(ax, 7.37, 6.15, r"$Z_i=\tanh(W_iH_{i-1}+b_i)$" + "\n" +
          r"$H_i=Z_i\odot U+(1-Z_i)\odot V$", size=10.4)
    label(ax, 9.39, 6.15, r"$H_0=x$" + "\n" + r"$i=1,2,3,4$", size=10.1)
    label(ax, 13.24, 6.15, ("Wall pairs and Re" if wall else "Inlet profiles and Re") +
          "\nInterior and outlet collocation points", size=10.4, color=GRAY)
    checkpoint, purpose = ("442400", "wall design") if wall else ("314000", "path-based inversion")
    label(ax, 8, 7.02, f"Selected checkpoint {checkpoint}   |   Fixed weights for {purpose}", color=GRAY)
    return fig


def formation():
    fig, ax = canvas(5.58, "Parametric PINN for particle release")
    frame(ax, 2.45, 1.01, 7.87, 3.64, title="Particle trajectory PINN", dashed=True)
    label(ax, 1.10, 2.24, r"Time $t^*$" + "\nLog scaling\nDegree-24 Chebyshev\nQR feature basis", size=10)
    arrow(ax, (2.13, 2.24), (3.17, 2.24))
    label(ax, 4.79, 1.43, "Fixed features and linear readouts", size=12)
    layer_diagram(ax, 3.29, 6.27, 2.24, [25, 5], ["Fixed", "Linear"])
    label(ax, 4.79, 3.13, "125 trainable weights, no biases", color=GRAY)
    arrow(ax, (6.40, 2.24), (7.53, 2.24))
    card(ax, 7.58, 1.50, 2.55, 1.49, "Exact initial-state map",
         r"$A,B,C,D\to b_x,\quad E\to b_y$" + "\n" + r"$\widehat{\mathbf{q}}^*(t^*)$ and $\partial_{t^*}\widehat{\mathbf{q}}^*$")
    label(ax, 1.10, 3.83, "Initial position\nand velocity\n" + r"$\mathbf{q}_0^*,\mathbf{v}_0^*$", size=10.5)
    arrow(ax, (2.13, 3.83), (8.85, 3.83), (8.85, 3.03))
    training(ax, (10.13, 2.24), 1.01, [
        (2.24, "Stokes residual", "Velocity and acceleration\nfrom predicted position", False),
    ], "Adam: 1600 transverse, 3000 axial\n208 more axial steps with L-BFGS")
    label(ax, 13.23, 4.36, "Mean squared scaled residual\nTime and release-state collocation", size=10.4, color=GRAY)
    label(ax, 8, 5.16, "Selected checkpoint 4808   |   Fixed weights for release design", color=GRAY)
    return fig


def magnetic():
    fig, ax = canvas(10.03, "Neural networks for magnetic particle motion")
    label(ax, .33, .85, "آ", align="left", size=13, fontfamily="DejaVu Sans")
    label(ax, .67, .85, "Overdamped window operator", size=13.2, align="left", color=BLUE)
    y = 1.37
    start = operator(ax, y, [96] * 4,
                     "40 branch features\n17 × 2 drive samples\n" + r"$\mathbf{q}_j$, fluid data and $h$",
                     "1 trunk feature\n" + r"Local time $2s-1$",
                     r"$\mathbf{q}_\theta(s)$" + "\nPhysics lift +\n" + r"$h^2s^2E_a\,\mathbf{C}_\theta$",
                     detail="One dot per X, Z", gated=False)
    label(ax, 6.36, 5.23, "Each 96-component output is split into two 48-component vectors", color=BLUE, size=10.6)
    training(ax, start, y, [
        (y + 2.09, "Overdamped residual", r"$\partial_s\mathbf{q}_\theta/h$ vs. RHS" + "\nScale residual by $h$\n" +
         r"$\langle\|\mathbf{R}_m\|^2/2\rangle$", False),
    ], "Adam with cosine decay\n24,000 updates · 1024 samples/update\nFixed operator for two-source command design")
    label(ax, .33, 6.03, "ب", align="left", size=13, fontfamily="DejaVu Sans")
    label(ax, .67, 6.03, "Inertial target tracking", size=13.2, align="left", color=BLUE)
    frame(ax, 2.45, 6.55, 7.87, 3.01, title="Separate carrier-flow and particle PINNs", dashed=True)
    label(ax, 13.23, 6.55, "Physics-informed training", color=BLUE, size=13.4)
    for cy, title, inputs, widths, output, residual, optimizer in [
        (7.41, "Carrier-flow PINN", "1 radial feature", [32, 32, 1],
         "Carrier velocity", "Momentum residual\nand flux penalty", "Adam\n6000 updates"),
        (8.82, "Particle PINN", "9 features\nTime, state,\ndrive and fluid", [96, 96, 96, 2],
         "Particle position\nExact initial state", "Inertial residual\nFixed carrier network", "Adam + cosine\n15,000 updates"),
    ]:
        label(ax, 1.10, cy - .35, title, size=11.4, color=BLUE)
        label(ax, 1.10, cy + .11, inputs, size=10.2)
        arrow(ax, (2.14, cy), (2.78, cy))
        layer_diagram(ax, 2.91, 6.74, cy, widths, [r"$\tanh$"] * (len(widths) - 1) + ["Linear"], span=.58)
        arrow(ax, (6.86, cy), (7.53, cy))
        card(ax, 7.57, cy - .49, 2.57, .98, "Physical output", output, size=9.3)
        arrow(ax, (10.14, cy), (10.98, cy))
        card(ax, 11.02, cy - .48, 2.61, .96, "Train carrier first" if cy < 8 else "Train particle second",
             residual, size=9.8, fill="white")
        arrow(ax, (13.63, cy), (14.07, cy))
        circle(ax, 14.33, cy, r"$\mathcal{L}$")
        label(ax, 15.20, cy, optimizer, size=9.0, color=GRAY)
    arrow(ax, (12.32, 7.92), (12.32, 8.31), dashed=True)
    label(ax, 8, 9.81, "Inertial PINN weights are fixed during tracking", color=GRAY, size=10.5)
    return fig


FIGURES = [
    ("01-release-pinn", formation, "Parametric particle-release PINN"),
    ("02-inlet-pi-deeponet", flow, "Variable inlet profile"),
    ("03-magnetic-networks", magnetic, "Magnetic particle motion"),
    ("04-wall-pi-deeponet", lambda: flow(wall=True), "Variable wall geometry"),
]


def comparison():
    output = fitz.open()
    original = DEST.parent
    for name, _, title in FIGURES:
        page = output.new_page(width=1320, height=595)
        page.insert_text((32, 40), title, fontsize=23, fontname="tiro", color=(.13, .18, .24))
        for x, heading, path in [
            (32, "Previous version", (ROOT / "figs/persian_panels/20-03-magnetic-networks.pdf"
                                      if name.startswith("03") else original / f"{name}.pdf")),
            (672, "Redesigned version", DEST / f"{name}.pdf"),
        ]:
            page.insert_text((x, 75), heading, fontsize=15, fontname="tiro", color=(.23, .36, .51))
            page.draw_line((x, 85), (x + 616, 85), color=(.78, .82, .87), width=.55)
            with fitz.open(path) as figure:
                # Match width when possible, and top-align both drawings.
                scale = min(616 / figure[0].rect.width, 495 / figure[0].rect.height)
                w, h = figure[0].rect.width * scale, figure[0].rect.height * scale
                page.show_pdf_page(fitz.Rect(x, 94, x + w, 94 + h), figure, 0)
    output.save(DEST / "architecture-comparison.pdf", garbage=4, deflate=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, draw, _ in FIGURES:
        fig = draw()
        fig.savefig(DEST / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    comparison()


if __name__ == "__main__":
    main()
