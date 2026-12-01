"""Render release searches, greedy placements and independent-noise reconstruction checks."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results/optimal_release"
NAMES = {
    "parabolic": "Parabolic", "beta5": "Narrow beta", "skew_b3": "Asymmetric",
    "flat30": "Near-flat", "twin_b3_r30": "Twin peaks", "shoulder": "Shouldered",
    "mixed": "Multiscale", "waves3_r30": "Three cycles", "lobes4_r30": "Four cycles",
    "nine30": "Nine cycles",
}


def search_figure():
    angles = json.loads((ROOT / "empirical_angles/scores.json").read_text())
    position_stage = "refined_positions" if (ROOT / "refined_positions/scores.json").exists() else "empirical_positions"
    positions = json.loads((ROOT / position_stage / "scores.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    axes[0].plot([r["plan"][0][1] for r in angles], [r["mean_error"]*100 for r in angles],
                 "o-", color="#176D84", label="x=L/30")
    if (ROOT / "refined_angles/scores.json").exists():
        refined = json.loads((ROOT / "refined_angles/scores.json").read_text())
        axes[0].plot([r["plan"][0][1] for r in refined], [100*r["mean_error"] for r in refined],
                     "s--", color="#AD6A3C", label="Near-inlet recheck")
        axes[0].legend(frameon=False, fontsize=8)
    axes[0].set(xlabel="Angle from downstream axis (degrees)", ylabel="Mean inlet error (%)",
                xticks=range(0, 181, 15), title="Angle sweeps")
    axes[0].text(.02, .94, "0° and 180° have no inward wall-launch velocity",
                 transform=axes[0].transAxes, fontsize=8.5)
    axes[1].semilogx([r["plan"][0][0] for r in positions], [r["mean_error"]*100 for r in positions],
                     "o-", color="#A46132")
    angle = positions[0]["plan"][0][1]
    axes[1].set(xlabel=r"Release position $x/L$", ylabel="Mean inlet error (%)",
                title=f"Position sweep at {angle:g}°")
    for ax in axes:
        ax.grid(color="#DFE7EC", linewidth=.6)
    fig.suptitle("Noisy screening | Arithmetic mean over 10 inlet profiles | Fixed speed 6 Uref")
    fig.tight_layout()
    return fig


def placement_figure(design):
    from fractions import Fraction
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axis("off")
    cells = []
    for row in design["selected"]:
        angle = row["angle"]
        cells.append([
            str(row["N"]), str(Fraction(row["x_over_L"]).limit_denominator(1000)),
            f'{5*row["x_over_L"]:.6f}', f"{angle:g}",
            f"{6*np.cos(np.deg2rad(angle)):.4f}", f"{6*np.sin(np.deg2rad(angle)):.4f}",
        ])
    table = ax.table(cellText=cells,
                     colLabels=["Added particle", "x/L", "x/H", "Angle (deg)", "vx0/Uref", "vy0/Uref"],
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.3)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D7E2E8")
        if row == 0:
            cell.set_facecolor("#E2EEF1")
            cell.set_text_props(weight="semibold")
    ax.set_title("Greedy release order | Earlier releases remain fixed", fontsize=15)
    fig.text(.5, .13, "Fixed speed 6 Uref, St=0.42, y0=0, Re_ref=30, 81 timestamped positions per trajectory.",
             ha="center", fontsize=10)
    fig.text(.5, .075, "Finite-grid benchmark design. The same 10 profiles define the design ensemble and assessment mean.",
             ha="center", fontsize=9)
    return fig


def trajectory_figure(design):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    colors = plt.cm.viridis(np.linspace(.08, .9, 6))
    for ax, (profile, kind) in zip(axes.flat, [
        ("beta5", "vertical"), ("beta5", "greedy"), ("nine30", "vertical"), ("nine30", "greedy"),
    ]):
        for count, color in enumerate(colors, 1):
            data = np.genfromtxt(ROOT / profile / kind / f"clean_{count}.csv", delimiter=",", names=True)
            ax.plot(data["x"]/5, data["y"], color=color, label=f"Particle {count}", lw=1.4)
            ax.scatter(data["x"][0]/5, data["y"][0], color=color, s=22)
        ax.axhline(0, color="#26333D", lw=.8)
        ax.axhline(1, color="#26333D", lw=.8)
        ax.set(xlabel=r"$x/L$", ylabel=r"$y/H$", xlim=(0, .38 if kind == "vertical" else .09), ylim=(-.025, 1.025),
               title=NAMES[profile] + (" | vertical" if kind=="vertical" else " | selected design"))
        ax.grid(color="#DFE7EC", linewidth=.6)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=6, loc="lower center", frameon=False)
    fig.suptitle("Nested release sets from one to six particles")
    fig.subplots_adjust(top=.90, bottom=.14, hspace=.30)
    return fig


def error_figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for ax, noise in zip(axes, ("clean", "noisy")):
        for kind, label, color in (("vertical", "Vertical baseline", "#8B5F9E"),
                                   ("greedy", "Selected design", "#14778A")):
            values = [np.mean([r["error_percent"] for r in rows if
                               r["kind"]==kind and r["noise"]==noise and r["N"]==n]) for n in range(1,7)]
            ax.plot(range(1,7), values, "o-", label=label, color=color)
        ax.set(xlabel="Particle count", ylabel="Mean inlet error (%)", xticks=range(1,7),
               title="Exact positions" if noise=="clean" else "Fresh position noise, sigma/H=0.0002")
        ax.grid(color="#DFE7EC", linewidth=.6)
        ax.legend(frameon=False)
    fig.suptitle("Verification with up to 1000 optimizer iterations per start")
    fig.tight_layout()
    return fig


def profile_figure():
    fig, axes = plt.subplots(2, 5, figsize=(12.5, 6.2), sharey=True)
    for ax, (name, label) in zip(axes.flat, NAMES.items(), strict=True):
        for kind, color, line, title in (
            ("vertical", "#8B5F9E", "--", "Vertical, 6 particles"),
            ("greedy", "#14778A", "-", "Selected, 6 particles"),
        ):
            d=np.genfromtxt(ROOT/name/kind/"noisy/N6_inlet.csv",delimiter=",",names=True)
            if kind=="vertical":
                ax.plot(d["truth"],d["y"],color="#26333D",lw=1.8,label="Reference")
            ax.plot(d["estimated"],d["y"],color=color,lw=1.4,ls=line,label=title)
        ax.set(xlabel=r"$u/U_{ref}$",ylim=(0,1),title=label)
        ax.grid(color="#DFE7EC",linewidth=.5)
        ax.tick_params(labelsize=8)
    axes.flat[0].set_ylabel(r"$y/H$")
    axes.flat[5].set_ylabel(r"$y/H$")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=3,loc="lower center",frameon=False)
    fig.suptitle("Six-particle reconstructions with a new noise realization")
    fig.subplots_adjust(top=.88,bottom=.15,hspace=.4,wspace=.25)
    return fig


def main():
    design=json.loads((ROOT/"design.json").read_text())
    rows=[]
    for name in NAMES:
        for kind in ("vertical","greedy"):
            for noise in ("clean","noisy"):
                for n in range(1,7):
                    row=json.loads((ROOT/name/kind/noise/f"N{n}.json").read_text())
                    rows.append(dict(profile=name,kind=kind,noise=noise,N=n,
                                     error_percent=100*row["inlet_relative_l2"],
                                     converged=row["selected"]["converged"],
                                     iterations=row["selected"]["iterations"]))
    with (ROOT/"verification.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary=[]
    for n in range(1,7):
        row=dict(N=n)
        for kind in ("vertical","greedy"):
            for noise in ("clean","noisy"):
                values=[r["error_percent"] for r in rows if r["N"]==n and r["kind"]==kind and r["noise"]==noise]
                row[kind+"_"+noise+"_mean"]=float(np.mean(values))
                row[kind+"_"+noise+"_below5"]=sum(v<5 for v in values)
        summary.append(row)
    (ROOT/"verification-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10})
    with PdfPages(ROOT/"optimal-release-report.pdf") as pdf:
        for label,figure in [
            ("angle-position-search",search_figure()),("release-positions",placement_figure(design)),
            ("selected-trajectories",trajectory_figure(design)),
            ("mean-errors",error_figure(rows)),("six-particle-profiles",profile_figure()),
        ]:
            pdf.savefig(figure)
            figure.savefig(ROOT/(label+".png"),dpi=150)
            plt.close(figure)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
