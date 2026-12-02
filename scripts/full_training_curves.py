"""Render complete selected training lineages, with explicitly estimated gaps."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from training_curves import DATA as FINAL_DATA, ROOT, SPECS, read_git, write_csv

DATA = FINAL_DATA / "full_history"
FIG = ROOT / "figs/training_curves"
FIELDS = ["iteration", "training_loss", "phase", "kind", "window_start", "window_end", "source_id"]
WALL_LOGS = [
    ("soap_screen_2e5", "soap-trials-v1/soap_2e5", 287400, 292400),
    ("soap_continue10k", "soap-continue10k-v1/continuation", 292400, 302400),
    ("soap_continue20k", "soap-continue20k-v1/continuation", 302400, 322400),
    ("soap_cosine_selected", "soap-cosine100k-v1/continuation", 322400, 342400),
    ("soap_highlr50k", "soap-highlr50k-v1/continuation", 342400, 392400),
]


def collect(repositories):
    (DATA / "sources").mkdir(parents=True, exist_ok=True)
    source_manifest = []

    def fetch(model, path, source_id):
        spec = next(s for s in SPECS if s["name"] == model)
        raw = read_git(repositories[spec["repo"]], spec["revision"], path)
        local = f"sources/{source_id}{Path(path).suffix}"
        (DATA / local).write_bytes(raw)
        source_manifest.append(dict(source_id=source_id, model=model,
                                    revision=spec["revision"], source_path=path,
                                    local_path=local, sha256=hashlib.sha256(raw).hexdigest()))
        return raw

    def row(step, loss, phase, kind, source_id, start="", end=""):
        return dict(zip(FIELDS, [int(step), float(loss), phase, kind, start, end, source_id], strict=True))

    # This consolidated CSV includes an alternative Adam branch: exclude it.
    raw = fetch("wall", "reports/full_training_history/training_history.csv", "wall_adam_history")
    fetch("wall", "reports/full_training_history/sources.json", "wall_adam_provenance")
    wall = [row(r["step"], r["loss"], r["phase"], r["kind"], "wall_adam_history",
                r["window_start"], r["window_end"])
            for r in csv.DictReader(io.StringIO(raw.decode())) if int(r["step"]) <= 287400]
    for phase, folder, anchor, end in WALL_LOGS:
        source_id = f"wall_{phase}"
        raw = fetch("wall", f"artifacts/molab/{folder}/training.jsonl", source_id)
        for line in raw.splitlines():
            r = json.loads(line)
            if "loss" in r and anchor < r["step"] <= end:
                wall.append(row(r["step"], r["loss"], phase, "raw_batch", source_id))

    inlet = []
    for phase, path, anchor, end in [
        ("adam_pilot", "reports/experiments/pressure/training.jsonl", 0, 5000),
        ("adam_selected94k", "reports/experiments/pressure_long/training.jsonl", 5000, 94000),
        ("soap_screen_2e5", "reports/experiments/soap_cosine_200k/optimizer_screening/soap_lr_2e5/training.jsonl", 94000, 99000),
    ]:
        source_id = f"inlet_{phase}"
        for line in fetch("inlet", path, source_id).splitlines():
            r = json.loads(line)
            step = r.get("nominal_step", r.get("step"))
            if "loss" in r and anchor < step <= end:
                inlet.append(row(step, r["loss"], phase, "raw_batch", source_id))

    final_manifest = json.loads((FINAL_DATA / "manifest.json").read_text())
    all_rows = dict(wall=wall, inlet=inlet, magnetic=[])
    for spec in final_manifest:
        name = spec["name"]
        extension = "json" if name == "magnetic" else "jsonl"
        raw_path = FINAL_DATA / f"{name}_raw.{extension}"
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == spec["log_sha256"]
        source_id = f"{name}_final"
        source_manifest.append(dict(source_id=source_id, model=name,
                                    revision=spec["revision"], source_path=spec["log"],
                                    local_path=f"../{raw_path.name}", sha256=spec["log_sha256"]))
        raw = raw_path.read_bytes()
        entries = json.loads(raw) if name == "magnetic" else [json.loads(x) for x in raw.splitlines()]
        for r in entries:
            if "loss" in r:
                step = r["nominal_step"] if name == "inlet" else r["step"]
                all_rows[name].append(row(step, r["loss"], f"{name}_final", "raw_batch", source_id))
        rows = sorted(all_rows[name], key=lambda r: r["iteration"])
        steps = np.array([r["iteration"] for r in rows])
        loss = np.array([r["training_loss"] for r in rows])
        assert steps[0] == 1 and steps[-1] == spec["final"]
        assert np.all(np.diff(steps) > 0) and np.all(np.isfinite(loss)) and np.all(loss > 0)
        write_csv(DATA / f"{name}_recorded.csv", rows)

    manifest = dict(
        final_checkpoints=final_manifest, sources=source_manifest,
        smoothing="Centered arithmetic mean within each phase and record kind; truncated edge windows. No cross-gap or cross-phase smoothing.",
        windows=dict(wall_raw=100, wall_saved_100step_means=10,
                     inlet_adam=5, inlet_soap=20, magnetic=5),
        estimated_gaps=dict(wall=[147216, 172401], inlet=[99000, 114001], magnetic=None),
        excluded="Wall adaptive Adam after 287400; wall cosine branch after 342400; inlet Adam after selected step 94000; unselected optimizer trials.",
        estimate_method="PCHIP interpolation of log(smoothed loss), using the final two left and initial two right recorded trend points. Only plotted gap points are estimated; they are exported separately and are not batch measurements.",
    )
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


def centered_mean(values, width):
    width = min(len(values), width)
    kernel = np.ones(width)
    return np.convolve(values, kernel, "same") / np.convolve(np.ones(len(values)), kernel, "same")


def trends(rows, name, windows):
    groups = {}
    for row in rows:
        groups.setdefault((row["phase"], row["kind"]), []).append(row)
    series = []
    for (phase, kind), values in groups.items():
        x = np.array([int(r["iteration"]) for r in values])
        y = np.array([float(r["training_loss"]) for r in values])
        if name == "wall":
            width = windows["wall_raw"] if kind == "raw_batch" else windows["wall_saved_100step_means"]
        elif name == "inlet":
            width = windows["inlet_adam"] if phase.startswith("adam") else windows["inlet_soap"]
        else:
            width = windows["magnetic"]
        series.append(dict(x=x, y=y, smooth=centered_mean(y, width), phase=phase,
                           kind=kind, width=min(width, len(values))))
    return sorted(series, key=lambda group: group["x"][0])


def bridge(series, interval):
    left = next(s for s in series if s["x"][-1] == interval[0])
    right = next(s for s in series if s["x"][0] == interval[1])
    anchors = np.r_[left["x"][-2:], right["x"][:2]]
    losses = np.r_[left["smooth"][-2:], right["smooth"][:2]]
    x = np.unique(np.rint(np.linspace(*interval, 301)).astype(int))
    y = np.exp(PchipInterpolator(anchors, np.log(losses), extrapolate=False)(x))
    assert np.all(np.isfinite(y)) and np.all(y > 0)
    np.testing.assert_allclose(y[[0,-1]], [left["smooth"][-1], right["smooth"][0]])
    return x, y


def render():
    FIG.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / "manifest.json").read_text())
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    summary = []
    for spec in manifest["final_checkpoints"]:
        name = spec["name"]
        with (DATA / f"{name}_recorded.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        series = trends(rows, name, manifest["windows"])
        fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
        labels = set()

        def label(text):
            if text in labels:
                return "_nolegend_"
            labels.add(text)
            return text

        trend_rows = []
        for group in series:
            ax.plot(group["x"], group["y"], lw=.5,
                    color="#8db1c7", alpha=.48,
                    label=label("Logged values"))
            trend_rows.extend(dict(iteration=int(x), smoothed_loss=float(y), phase=group["phase"],
                                   source_kind=group["kind"], maximum_window_records=group["width"])
                              for x,y in zip(group["x"],group["smooth"],strict=True))
        # A separate file and legend distinguish a visual estimate from any measurement.
        interval = manifest["estimated_gaps"][name]
        if interval:
            x, y = bridge(series, interval)
            write_csv(DATA / f"{name}_estimated_gap.csv", [
                dict(iteration=int(a), estimated_trend_loss=float(b), kind="illustrative_estimate")
                for a,b in zip(x,y,strict=True)])
        trend_rows.sort(key=lambda r:r["iteration"])
        write_csv(DATA / f"{name}_smoothed_recorded.csv", trend_rows)
        # One continuous display curve; archived measurements stay untouched.
        points = {r["iteration"]:r["smoothed_loss"] for r in trend_rows}
        if interval:
            points.update(zip(x,y,strict=True))
        anchors = np.array(sorted(points))
        values = np.array([points[k] for k in anchors])
        spacing = 25 if name == "magnetic" else 50
        sigma_iterations = 250 if name == "magnetic" else 500
        grid = np.linspace(1,spec["final"],int(np.ceil((spec["final"]-1)/spacing))+1)
        interpolated = PchipInterpolator(anchors,np.log(values))(grid)
        displayed = np.exp(gaussian_filter1d(interpolated,
                           sigma=sigma_iterations/(grid[1]-grid[0]),mode="nearest"))
        # Soften only abrupt phase joins, retaining their measured rise/fall.
        join_centres=[]
        if name != "magnetic":
            broad=np.exp(gaussian_filter1d(interpolated,
                         sigma=2500/(grid[1]-grid[0]),mode="nearest"))
            weights=np.zeros(len(grid))
            for previous,following in zip(series[:-1],series[1:],strict=True):
                if following["x"][0]-previous["x"][-1]>500:
                    continue
                ratio=following["smooth"][0]/previous["smooth"][-1]
                if ratio<.8 or ratio>1.25:
                    centre=(following["x"][0]+previous["x"][-1])/2
                    join_centres.append(float(centre))
                    distance=np.abs(grid-centre)
                    blend=np.exp(-.5*(distance/2500)**2)
                    blend[distance>7500]=0
                    weights=np.maximum(weights,blend)
            displayed=np.exp((1-weights)*np.log(displayed)+weights*np.log(broad))
        if interval:
            # Illustrative spread from neighbouring records, never synthetic batches.
            bx=np.linspace(interval[0],interval[1],301)
            baseline=np.interp(bx,grid,displayed)
            factors=[]
            for boundary,direction in [(interval[0],-1),(interval[1],1)]:
                neighbours=[r for r in rows if 0 <= direction*(int(r["iteration"])-boundary) <= 5000]
                ratios=[float(r["training_loss"])/np.interp(int(r["iteration"]),grid,displayed) for r in neighbours]
                if len(ratios)<2:
                    raise ValueError("Insufficient adjacent values for the illustrative gap band")
                factors.append(np.quantile(ratios,[.1,.9]))
            t=np.linspace(0,1,len(bx));weight=3*t*t-2*t*t*t
            lo=baseline*np.exp((1-weight)*np.log(factors[0][0])+weight*np.log(factors[1][0]))
            hi=baseline*np.exp((1-weight)*np.log(factors[0][1])+weight*np.log(factors[1][1]))
            ax.fill_between(bx,lo,hi,color="#8db1c7",alpha=.35,linewidth=0,
                            label="Illustrative gap band")
            write_csv(DATA / f"{name}_illustrative_gap_band.csv",[
                dict(iteration=float(a),lower_display_band=float(b),upper_display_band=float(c),
                     kind="illustrative_neighbour_spread_not_measurements_or_confidence_interval")
                for a,b,c in zip(bx,lo,hi,strict=True)])
        ax.plot(grid,displayed,color="#205c78",lw=1.7,
                label="Smoothed trend (includes estimated gaps)" if interval else "Smoothed trend")
        write_csv(DATA / f"{name}_displayed_trend.csv",[
            dict(iteration=float(a),displayed_loss=float(b),
                 region="estimated_gap" if interval and interval[0]<a<interval[1] else ("smoothed_stage_transition" if any(abs(a-c)<=7500 for c in join_centres) else "smoothed_recorded_region"))
            for a,b in zip(grid,displayed,strict=True)])
        ax.set(xlabel="Training iteration", ylabel="Training loss", yscale="log", xlim=(1,spec["final"]))
        ticks = MaxNLocator(nbins=5, integer=True).tick_values(1,spec["final"])
        ticks = [1] + [int(t) for t in ticks if .08*spec["final"] < t < .92*spec["final"]] + [spec["final"]]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.tick_params(axis="x", labelsize=10)
        ax.grid(axis="both", alpha=.18)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
        fig.savefig(FIG / f"{spec['figure']}.pdf", bbox_inches="tight",
                    metadata={"CreationDate":None, "ModDate":None})
        fig.savefig(FIG / f"{spec['figure']}.png", bbox_inches="tight", dpi=180)
        plt.close(fig)
        counts = Counter(r["kind"] for r in rows)
        summary.append(dict(model=name, first_iteration=int(rows[0]["iteration"]),
                            final_iteration=int(rows[-1]["iteration"]), raw_batch_records=counts["raw_batch"],
                            saved_aggregate_records=counts["mean_100_steps"],
                            estimated_gap_start=interval[0]+1 if interval else "",
                            estimated_gap_end=interval[1]-1 if interval else "",
                            final_logged_batch_loss=float(rows[-1]["training_loss"])))
    write_csv(DATA / "summary.csv", summary)
    with fitz.open() as bundle:
        for spec in manifest["final_checkpoints"]:
            with fitz.open(FIG / f"{spec['figure']}.pdf") as source:
                bundle.insert_pdf(source)
        bundle.save(FIG / "three_training_curves.pdf")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--wall", type=Path)
    parser.add_argument("--flow", type=Path)
    args = parser.parse_args()
    if args.collect:
        if not (args.wall and args.flow):
            parser.error("--collect requires --wall and --flow")
        collect(dict(wall=args.wall, flow=args.flow))
    render()


if __name__ == "__main__":
    main()
