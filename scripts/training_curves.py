"""Plot final-stage logs only; full-history figures use full_training_curves.py."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "validation/training_curves"
FIG = ROOT / "figs/training_curves/final_stage"
SPECS = [
    dict(name="wall", figure="01_variable_wall", repo="wall",
         revision="8b0e1f8ffdf54e2915ec107cc5593955ab6ebaa4",
         log="artifacts/molab/soap-warmcos50k-v1/continuation/training.jsonl",
         checkpoint="artifacts/molab/soap-warmcos50k-v1/continuation/snapshots/checkpoint_442400.npz",
         info="artifacts/molab/soap-warmcos50k-v1/run_config.json",
         sha256="722df80b9524c2fc517a2a8d01360f2f5da62a6d895b7e090dcd0b02e13fad62",
         anchor=392400, final=442400, window=100),
    dict(name="inlet", figure="02_variable_inlet", repo="flow",
         revision="f6b8690059716e809c2dac27c8715e65fcb1d267",
         log="reports/experiments/soap_cosine_200k/training.jsonl",
         checkpoint="reports/experiments/soap_cosine_200k/final_checkpoint.npz",
         info="reports/experiments/soap_cosine_200k/config.json",
         sha256="e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9",
         anchor=114000, final=314000, window=20),
    dict(name="magnetic", figure="03_magnetic", repo="magnetic",
         revision="a4fc9d722487a5af09b9a05c745f5184d1c87b22",
         log="results/operator/progress.json",
         checkpoint="results/operator/checkpoint.pt",
         info="results/operator/training.json",
         sha256="080b7e5dd76c98a75fca7f92cc4ec314907a7f7340c809b739b1e2eabc0e3133",
         anchor=0, final=24000, window=5),
]


def read_git(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(repositories):
    DATA.mkdir(parents=True, exist_ok=True)
    records = []
    for spec in SPECS:
        repo = repositories[spec["repo"]]
        raw = read_git(repo, spec["revision"], spec["log"])
        info_raw = read_git(repo, spec["revision"], spec["info"])
        checkpoint = read_git(repo, spec["revision"], spec["checkpoint"])
        if hashlib.sha256(checkpoint).hexdigest() != spec["sha256"]:
            raise ValueError(f"{spec['name']}: unexpected checkpoint")
        info = json.loads(info_raw)
        if spec["name"] == "magnetic":
            if info["checkpoint_sha256"] != spec["sha256"] or info["steps"] != spec["final"]:
                raise ValueError("Magnetic log metadata does not match the checkpoint")
            entries = json.loads(raw)
        else:
            entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
        rows = []
        for entry in entries:
            if "loss" not in entry:
                continue
            step = int(entry["nominal_step"] if spec["name"] == "inlet" else entry["step"])
            loss = float(entry["loss"])
            if not spec["anchor"] < step <= spec["final"]:
                raise ValueError("Training log extends beyond the selected run")
            if not np.isfinite(loss) or loss <= 0:
                raise ValueError("Nonpositive or nonfinite loss on a logarithmic axis")
            rows.append(dict(iteration=step, run_iteration=step-spec["anchor"],
                             training_loss=loss, learning_rate=entry.get("learning_rate","")))
        if rows[-1]["iteration"] != spec["final"]:
            raise ValueError("Final checkpoint step is absent from the log")
        steps = np.array([r["iteration"] for r in rows])
        if not np.all(np.diff(steps) > 0):
            raise ValueError("Nonmonotonic or duplicate training iterations")
        extension = ".json" if spec["name"] == "magnetic" else ".jsonl"
        (DATA / f"{spec['name']}_raw{extension}").write_bytes(raw)
        (DATA / f"{spec['name']}_config.json").write_bytes(info_raw)
        write_csv(DATA / f"{spec['name']}.csv", rows)
        records.append(dict(**spec, log_sha256=hashlib.sha256(raw).hexdigest(),
                            config_sha256=hashlib.sha256(info_raw).hexdigest(),
                            samples=len(rows), first_logged_step=int(steps[0]),
                            last_logged_step=int(steps[-1]),
                            minimum_logged_loss=min(r["training_loss"] for r in rows),
                            final_logged_loss=rows[-1]["training_loss"]))
    (DATA / "manifest.json").write_text(json.dumps(records, indent=2)+"\n")
    return records


def render():
    FIG.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / "manifest.json").read_text())
    plt.rcParams.update({"font.size":11, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False})
    summary = []
    for spec in manifest:
        with (DATA / f"{spec['name']}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        steps = np.array([int(r["iteration"]) for r in rows])
        loss = np.array([float(r["training_loss"]) for r in rows])
        window = spec["window"]
        smooth = np.convolve(loss, np.ones(window)/window, mode="valid")
        smooth_steps = steps[window-1:]
        means = [dict(iteration=int(x), trailing_mean_loss=float(y),
                      logged_values_in_window=window)
                 for x,y in zip(smooth_steps,smooth,strict=True)]
        write_csv(DATA / f"{spec['name']}_trailing_mean.csv", means)
        fig, ax = plt.subplots(figsize=(8,4.4), layout="constrained")
        ax.plot(steps, loss, color="#8db1c7", alpha=.55, lw=.65,
                marker="o" if spec["name"]=="magnetic" else None,
                markersize=2.5, label="Logged batch loss")
        ax.plot(smooth_steps, smooth, color="#205c78", lw=1.7,
                label=f"Trailing mean ({window} logged values)")
        if spec["name"] == "wall":
            ax.axvline(397400, color="#94724e", ls=":", lw=1,
                       label="End of learning-rate warmup")
        ax.set(xlabel="Global training iteration", ylabel="Training loss",
               yscale="log", xlim=(spec["anchor"],spec["final"]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.grid(axis="both",alpha=.18)
        ax.legend(loc="upper right",frameon=False,fontsize=9)
        fig.savefig(FIG / f"{spec['figure']}.pdf",bbox_inches="tight",
                    metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(FIG / f"{spec['figure']}.png",bbox_inches="tight",dpi=180)
        plt.close(fig)
        summary.append(dict(model=spec["name"],checkpoint_step=spec["final"],
                            first_logged_step=int(steps[0]),logged_values=len(rows),
                            first_1000_updates_mean=float(np.mean(loss[steps<=spec["anchor"]+1000])),
                            last_1000_updates_mean=float(np.mean(loss[steps>spec["final"]-1000])),
                            final_logged_loss=float(loss[-1]),
                            rolling_window_logged_values=window))
    write_csv(DATA / "summary.csv", summary)
    with fitz.open() as bundle:
        for spec in manifest:
            with fitz.open(FIG / f"{spec['figure']}.pdf") as source:
                bundle.insert_pdf(source)
        bundle.save(FIG / "three_training_curves.pdf")
    print(json.dumps(summary,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    parser.add_argument("--wall",type=Path)
    parser.add_argument("--flow",type=Path)
    parser.add_argument("--magnetic",type=Path)
    args = parser.parse_args()
    if args.collect:
        if not all([args.wall,args.flow,args.magnetic]):
            parser.error("--collect requires the three source checkouts")
        collect(dict(wall=args.wall,flow=args.flow,magnetic=args.magnetic))
    render()


if __name__=="__main__":
    main()
