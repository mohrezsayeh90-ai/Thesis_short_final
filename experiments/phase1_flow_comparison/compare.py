"""Matched training comparison for the two phase-one carrier fields."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

import phase1 as flow


FIELDS = {"poiseuille": 0.0, "coupled_2d": 0.10}
SEEDS = (11, 29, 47)
CHECKPOINT_INTERVAL = 250
POSITION_RMS_TARGETS = (1e-4, 2.5e-5)
CPU_THREADS = 2


def train_checkpoints(seed):
    """Use the same initialization, collocation stream and optimizer stages per seed."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    validation = flow.collocation(np.random.default_rng(2026), 4096)
    snapshots, history = [], []
    start = perf_counter()
    model = flow.LocalPINN().double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-5)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, flow.STEPS, eta_min=.00008)
    elapsed = 0.0
    for step in range(flow.STEPS + 1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss = flow.residual_loss(model, *flow.collocation(rng, 640))
            loss.backward()
            optimizer.step()
            decay.step()
        if step % CHECKPOINT_INTERVAL == 0 or step == flow.STEPS:
            elapsed += perf_counter() - start
            with torch.no_grad():
                validation_loss = float(flow.residual_loss(model, *validation))
                snapshots.append({key: value.detach().clone()
                                  for key, value in model.state_dict().items()})
            history.append(dict(iteration=step, train_s=elapsed,
                                batch_mse=float(loss.detach()) if step else None,
                                residual_validation_mse=validation_loss))
            if step in (0, 1000, 2000, flow.STEPS):
                print(f"A={flow.AMPLITUDE:g} seed={seed} step={step} "
                      f"validation={validation_loss:.5g} train_s={elapsed:.2f}", flush=True)
            start = perf_counter()
    return snapshots, history


def train_cases(out):
    for seed in SEEDS:
        for name, amplitude in FIELDS.items():
            flow.AMPLITUDE = amplitude
            key = f"{name}_{seed}"
            if (out/f"{key}_training.json").is_file() and (out/f"{key}_checkpoints.pt").is_file():
                print(f"Using recorded training run: {key}", flush=True)
                continue
            snapshots, history = train_checkpoints(seed)
            torch.save(snapshots, out/f"{key}_checkpoints.pt")
            (out/f"{key}_training.json").write_text(json.dumps(history, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "untrained"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CPU_THREADS)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.stage in ("all", "train"):
            train_cases(args.out)
        if args.stage in ("all", "evaluate"):
            evaluate(args.out)
        if args.stage in ("all", "untrained"):
            evaluate_untrained(args.out)



def analytic_poiseuille(initial, elapsed):
    """Closed-form state for Stokes drag in planar Poiseuille flow."""
    x0, y0, vx0, vy0 = np.asarray(initial).T
    r = np.asarray(elapsed) / flow.TAU
    e, one_minus_e = np.exp(-r), -np.expm1(-r)
    displacement = flow.TAU * vy0
    eta_inf = (y0 + displacement) / flow.H
    delta = -displacement / flow.H
    a = 4 * eta_inf * (1 - eta_inf)
    b = 4 * delta * (1 - 2*eta_inf)
    c = -4 * delta**2
    x = x0 + flow.TAU * (vx0*one_minus_e + a*(r-one_minus_e)
                         + b*(one_minus_e-r*e) + .5*c*one_minus_e**2)
    y = y0 + displacement*one_minus_e
    vx = vx0*e + a*one_minus_e + b*r*e + c*e*one_minus_e
    return np.column_stack((x, y, vx, vy0*e))


def test_conditions():
    samples = qmc.LatinHypercube(5, seed=1867).random(128)
    broad = qmc.scale(samples, [0,flow.RADIUS,-.4,-1.2,.03],
                      [flow.L,flow.H-flow.RADIUS,1.5,1.2,5])
    slow = qmc.scale(qmc.LatinHypercube(4, seed=871).random(32),
                     [.035,.026,.08,-.013], [.40,.044,.42,.013])
    slow[16:,1] = flow.H-slow[16:,1]
    return np.vstack((broad[:,:4], slow)), np.r_[broad[:,4], np.full(len(slow),flow.T_MAX)]


def median_runtime(fn, repeats=9):
    fn()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        elapsed.append(perf_counter()-start)
    return 1000*float(np.median(elapsed))


def shared_references(initial, duration):
    """Use the shorter valid duration of the two flows for every paired release."""
    refs = {}
    counts = {}
    for name, amplitude in FIELDS.items():
        flow.AMPLITUDE = amplitude
        refs[name] = [flow.reference(z,t,tight=True) for z,t in zip(initial,duration)]
        ends = np.array([s.t[-1] for s in refs[name]])
        counts[name] = dict(events=int(np.count_nonzero(ends < duration-1e-10)),
                            valid_at_five=int(np.count_nonzero(ends >= 5-1e-10)))
    validity = np.minimum.reduce([np.array([s.t[-1] for s in refs[name]]) for name in FIELDS])
    fractions = np.linspace(0,1,65)
    times = (validity[:,None]*fractions).ravel()
    repeated = np.repeat(initial,len(fractions),axis=0)
    analytic = analytic_poiseuille(repeated,times).reshape(len(initial),len(fractions),4)
    baseline_numeric = np.array([r.sol(t*fractions).T for r,t in zip(refs["poiseuille"],validity)])
    exact_delta = float(np.max(np.abs(baseline_numeric-analytic)))
    if exact_delta > 5e-10:
        raise AssertionError(f"Closed-form / DOP853 disagreement: {exact_delta:.6g}")
    coupled = np.array([r.sol(t*fractions).T for r,t in zip(refs["coupled_2d"],validity)])
    flow.AMPLITUDE = FIELDS["coupled_2d"]
    start = perf_counter()
    coarse = [flow.reference(z,t) for z,t in zip(initial,validity)]
    coupled_reference_ms = (perf_counter()-start)*1000
    coarse_states = np.array([s.sol(np.minimum(t*fractions,s.t[-1])).T for s,t in zip(coarse,validity)])
    independent = {
        "states": len(initial)*len(fractions), "releases": len(initial), "samples_per_trajectory": len(fractions),
        "valid_at_five_in_both_flows": int(np.count_nonzero(validity >= 5-1e-10)),
        "reference_events": counts, "analytic_dop853_max_abs_state_difference": exact_delta,
        "coupled_dop853_refinement_max_abs_state_difference": float(np.max(np.abs(coarse_states-coupled))),
        "poiseuille_closed_form_endpoints_ms": median_runtime(lambda:analytic_poiseuille(initial,validity),31),
        "coupled_dop853_endpoints_ms_single_batched_campaign": coupled_reference_ms,
    }
    return validity, fractions, {"poiseuille":analytic,"coupled_2d":coupled}, independent


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def trajectory_metrics(predicted, exact):
    delta = predicted-exact
    position = np.linalg.norm(delta[...,:2],axis=-1)
    velocity = np.linalg.norm(delta[...,2:],axis=-1)
    return dict(position_rms=rms(position), broad_position_rms=rms(position[:128]),
                slow_position_rms=rms(position[128:]), x_rms=rms(delta[...,0]), y_rms=rms(delta[...,1]),
                position_max=float(position.max()), velocity_rms=rms(velocity),
                vx_rms=rms(delta[...,2]), vy_rms=rms(delta[...,3]),
                terminal_rms=rms(position[:,-1]), terminal_max=float(position[:,-1].max()),
                terminal_p95=float(np.quantile(position[:,-1],.95)))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys):
    return {key:dict(median=float(np.median([r[key] for r in rows])),
                     minimum=float(min(r[key] for r in rows)),maximum=float(max(r[key] for r in rows)))
            for key in keys}


def plot_history(out, rows):
    fig, axes = plt.subplots(1,3,figsize=(11.4,3.55),layout="constrained")
    colors = {"poiseuille":"#247299","coupled_2d":"#a65026"}
    labels = {"poiseuille":"Poiseuille · closed-form reference","coupled_2d":"Coupled 2-D · DOP853 reference"}
    plot_metrics = [("residual_validation_mse","Scaled physics residual MSE"),
                    ("position_rms","Trajectory position RMS"),
                    ("terminal_rms","Terminal position RMS")]
    for ax,(key,label) in zip(axes,plot_metrics):
        for name in FIELDS:
            series = [[r for r in rows if r["field"]==name and r["seed"]==seed] for seed in SEEDS]
            steps = [r["iteration"] for r in series[0]]
            values = np.array([[r[key] for r in seed] for seed in series])
            ax.fill_between(steps,values.min(0),values.max(0),color=colors[name],alpha=.16)
            ax.semilogy(steps,np.median(values,axis=0),color=colors[name],label=labels[name],lw=2)
        ax.set(xlabel="Optimizer iteration",ylabel=label)
        ax.grid(axis="y",alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(out/"training_comparison.png",dpi=180)
    plt.close(fig)


def evaluate(out):
    initial, duration = test_conditions()
    valid, fractions, refs, independent = shared_references(initial,duration)
    rows, formations, final_rows = [], [], []
    for name, amplitude in FIELDS.items():
        flow.AMPLITUDE = amplitude
        for seed in SEEDS:
            key = f"{name}_{seed}"
            history = json.loads((out/f"{key}_training.json").read_text())
            snapshots = torch.load(out/f"{key}_checkpoints.pt",map_location="cpu",weights_only=True)
            model = flow.LocalPINN().double().eval()
            current = []
            for state, log in zip(snapshots, history, strict=True):
                model.load_state_dict(state)
                predictor = flow.Predictor(model)
                predicted = predictor.trace_grid(initial,valid,fractions)
                current.append(dict(field=name,seed=seed,**log,**trajectory_metrics(predicted,refs[name])))
            rows.extend(current)
            first = next((r["iteration"] for r in current if r["position_rms"]<=POSITION_RMS_TARGETS[0]),None)
            strict = next((r["iteration"] for r in current if r["position_rms"]<=POSITION_RMS_TARGETS[1]),None)
            final_rows.append(dict(**current[-1],steps_to_rms_1e4=first,steps_to_rms_2p5e5=strict,
                                   endpoint_inference_ms=median_runtime(lambda:predictor.predict(initial,valid))))
            torch.save(snapshots[-1],out/f"{key}_weights.pt")
            flow.OUT = out/f"formation_{key}"
            flow.OUT.mkdir(exist_ok=True)
            formation = [flow.evaluate(predictor,case,data) for case,data in flow.read_cases().items()]
            formations.extend(dict(field=name,seed=seed,**r[0]) for r in formation)
            if seed==SEEDS[0]:
                flow.plot_results(formation)
            print(f"Evaluated {key}",flush=True)
    write_csv(out/"training_curves.csv",rows)
    write_csv(out/"trajectory_metrics.csv",final_rows)
    write_csv(out/"formation_metrics.csv",formations)
    plot_history(out,rows)
    keys = ["train_s","residual_validation_mse","position_rms","terminal_rms",
            "position_max","terminal_max","velocity_rms","endpoint_inference_ms",
            "broad_position_rms","slow_position_rms"]
    report = dict(seeds=SEEDS,iterations=flow.STEPS,checkpoint_interval=CHECKPOINT_INTERVAL,
                  batch_size=640,parameters=sum(p.numel() for p in flow.LocalPINN().parameters()),
                  inference_step=flow.INFERENCE_STEP,threads=CPU_THREADS,position_rms_targets=POSITION_RMS_TARGETS,
                  python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                  scipy=flow.scipy.__version__,common_reference=independent,
                  fields={name:summarize([r for r in final_rows if r["field"]==name],keys)
                          for name in FIELDS})
    (out/"comparison.json").write_text(json.dumps(report,indent=2))


def evaluate_untrained(out):
    """Replay the same shape design with the Taylor coefficients before training."""
    rows = []
    torch.manual_seed(SEEDS[0])
    model = flow.LocalPINN().double().eval()
    predictor = flow.Predictor(model)
    for name, amplitude in FIELDS.items():
        flow.AMPLITUDE = amplitude
        flow.OUT = out/f"formation_{name}_untrained"
        flow.OUT.mkdir(exist_ok=True)
        for case, data in flow.read_cases().items():
            metric = flow.evaluate(predictor,case,data)[0]
            rows.append(dict(field=name,**metric))
    write_csv(out/"untrained_formation_metrics.csv",rows)


if __name__ == "__main__":
    main()
