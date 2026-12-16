"""Defect-conditioned physics-only training for the coupled Phase 1 field."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import compare
import phase1 as flow


STEPS = 1200
INTERVAL = 200
OUTPUT_SCALE = (15., 7.)
MAX_CORRECTION = (.12, .12, .25, .25)
MIN_STAGE_TIME = .008


def forcing(terms, t, coefficients):
    f0, f1, f2 = terms
    t = t[:, None]
    return f0 + t*(f1 + t*(.5*f2 + t*(coefficients[:, :2] + t*coefficients[:, 2:])))


def stage_coefficients(z, h, terms, lib):
    """Estimate cubic and quartic forcing from two field evaluations."""
    h = torch.clamp(h, min=MIN_STAGE_TIME) if lib is torch else np.maximum(h, MIN_STAGE_TIME)
    half = .5*h
    zero = lib.zeros_like(z)
    first = flow.local_state(z, half, zero, lib, terms)
    last = flow.local_state(z, h, zero, lib, terms)
    d_half = (flow.carrier(first[:, :2], lib) - forcing(terms, half, zero)) / half[:, None]**3
    d_full = (flow.carrier(last[:, :2], lib) - forcing(terms, h, zero)) / h[:, None]**3
    components = (2*d_half-d_full, (d_full-d_half)/half[:, None])
    return lib.cat(components, dim=1) if lib is torch else np.concatenate(components, axis=1)


def model_features(z, h, lib):
    extra = (h / flow.INFERENCE_STEP)[:, None]
    features = flow.features(z, lib)
    return lib.cat((features, extra), dim=1) if lib is torch else np.concatenate((features, extra),axis=1)


class DefectModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(9,24), torch.nn.Tanh(),
                                          torch.nn.Linear(24,24), torch.nn.Tanh(),
                                          torch.nn.Linear(24,4))
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("correction",torch.tensor(MAX_CORRECTION,dtype=torch.float64))

    def forward(self, z, h, physics):
        multiplier = 1 + self.correction * torch.tanh(self.layers(model_features(z,h,torch)))
        return physics * multiplier


class DefectPredictor(flow.Predictor):
    def __init__(self, model=None):
        self.layers = [(m.weight.detach().numpy().T.copy(),m.bias.detach().numpy().copy())
                       for m in model.layers if isinstance(m,torch.nn.Linear)] if model else []

    def step(self, z, h):
        terms = flow.force_derivatives(z,np)
        physics = stage_coefficients(z,h,terms,np)
        if self.layers:
            a = model_features(z,h,np)
            for w,b in self.layers:
                a = np.tanh(a @ w+b)
            physics = physics * (1 + np.asarray(MAX_CORRECTION)*a)
        return flow.local_state(z,h,physics,np,terms)

    def predict(self, initial, times):
        z = np.asarray(initial,dtype=float).reshape(-1,4).copy()
        t = np.broadcast_to(np.asarray(times,dtype=float),(len(z),))
        if not (np.isfinite(t).all() and (0 <= t).all() and (t <= flow.T_MAX+1e-10).all()):
            raise ValueError(f"Elapsed time must be in [0, {flow.T_MAX:g}].")
        steps = np.ceil(t/flow.INFERENCE_STEP).astype(int)
        for step in range(int(steps.max())):
            active = steps > step
            h = np.clip(t[active]-step*flow.INFERENCE_STEP,0.,flow.INFERENCE_STEP)
            z[active] = self.step(z[active],h)
        return z


def training_batch(rng,n):
    z,h = flow.collocation(rng,n)
    # Include slower states and short queries so local losses cover long rollouts.
    z[:n//4,2] = .8*z[:n//4,2]
    z[:n//4,3] = .16*z[:n//4,3]
    h = .018+(h-.040)*((flow.INFERENCE_STEP-.018)/(flow.LOCAL_TIME-.040))
    s = h*torch.from_numpy(rng.uniform(.36,1.,size=n))
    terms = flow.force_derivatives(z,torch)
    physics = stage_coefficients(z,h,terms,torch)
    return z,h,s,terms,physics


def loss(model,batch):
    z,h,s,terms,physics = batch
    coefficients = model(z,h,physics)
    state = flow.local_state(z,s,coefficients,torch,terms)
    error = forcing(terms,s,coefficients) - flow.carrier(state[:,:2],torch)
    normalizer = torch.as_tensor(OUTPUT_SCALE,dtype=z.dtype)*s[:,None]**3
    return ((error/normalizer)**2).mean()


def train(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    validation = training_batch(np.random.default_rng(20261216),4096)
    model = DefectModel().double()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00008)
    history, snapshots = [], []
    start = perf_counter()
    elapsed = 0.
    for step in range(STEPS+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model,training_batch(rng,512))
            objective.backward()
            optimizer.step()
            schedule.step()
        if step % INTERVAL == 0:
            elapsed += perf_counter()-start
            with torch.no_grad():
                error=float(loss(model,validation))
                snapshots.append({name:value.detach().clone() for name,value in model.state_dict().items()})
            history.append(dict(iteration=step,train_s=elapsed,validation_residual_mse=error))
            print(f"Seed {seed} step {step}: MSE {error:.6g}, train {elapsed:.2f} s",flush=True)
            start = perf_counter()
    return snapshots,history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("accuracy_results"))
    parser.add_argument("--old-results",type=Path,default=Path("results"))
    parser.add_argument("--stage",choices=("train","evaluate","all"),default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    flow.AMPLITUDE = compare.FIELDS["coupled_2d"]
    with threadpool_limits(limits=1,user_api="blas"):
        if args.stage in ("train","all"):
            for seed in compare.SEEDS:
                snapshots,history=train(seed)
                torch.save(snapshots,args.out/f"checkpoints_{seed}.pt")
                torch.save(snapshots[-1],args.out/f"weights_{seed}.pt")
                (args.out/f"training_{seed}.json").write_text(json.dumps(history,indent=2))
        if args.stage in ("evaluate","all"):
            evaluate(args.out,args.old_results)


def fresh_conditions():
    samples = compare.qmc.LatinHypercube(5,seed=31517).random(128)
    broad = compare.qmc.scale(samples,[0,flow.RADIUS,-.4,-1.2,.03],
                              [flow.L,flow.H-flow.RADIUS,1.5,1.2,5])
    slow = compare.qmc.scale(compare.qmc.LatinHypercube(4,seed=63921).random(32),
                             [.035,.026,.08,-.013],[.40,.044,.42,.013])
    slow[16:,1] = flow.H-slow[16:,1]
    return np.vstack((broad[:,:4],slow)),np.r_[broad[:,4],np.full(len(slow),flow.T_MAX)]


def plot_accuracy(out,new_rows,original_rows,stage):
    fig,axes = plt.subplots(1,2,figsize=(8.6,3.8),layout="constrained")
    for ax,key,label in zip(axes,("position_rms","terminal_rms"),
                            ("Trajectory position RMS","Terminal position RMS"),strict=True):
        for rows,color,name in ((original_rows,"#a65026","Original PINN"),(new_rows,"#14769d","Revised PINN")):
            by_seed = [[r for r in rows if int(r["seed"])==seed] for seed in compare.SEEDS]
            steps = [int(r["iteration"]) for r in by_seed[0]]
            values = np.array([[float(r[key]) for r in group] for group in by_seed])
            ax.fill_between(steps,values.min(0),values.max(0),color=color,alpha=.16)
            ax.semilogy(steps,np.median(values,axis=0),color=color,label=name,lw=2)
        ax.axhline(stage[key],color="#566568",ls="--",lw=1,label="Field-evaluation control")
        ax.set(xlabel="Optimizer iteration",ylabel=label)
        ax.grid(axis="y",alpha=.22)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False)
    fig.savefig(out/"coupled_accuracy.png",dpi=180)
    plt.close(fig)


def evaluate(out,old_results):
    datasets = {}
    for key,conditions in (("original_test",compare.test_conditions),("fresh_test",fresh_conditions)):
        z,requested=conditions()
        valid,fractions,refs,info=compare.shared_references(z,requested)
        datasets[key]=(z,valid,fractions,refs["coupled_2d"],info)

    def evaluate_model(predictor,dataset):
        z,valid,fractions,exact,_=dataset
        return compare.trajectory_metrics(predictor.trace_grid(z,valid,fractions),exact)

    flow.AMPLITUDE = compare.FIELDS["coupled_2d"]
    old_model=flow.LocalPINN().double().eval()
    stage=DefectPredictor()
    rows,final,formations=[],[],[]
    for name,dataset in datasets.items():
        final.append(dict(dataset=name,method="Taylor control",seed=None,**evaluate_model(flow.Predictor(old_model),dataset)))
        final.append(dict(dataset=name,method="Field-evaluation control",seed=None,**evaluate_model(stage,dataset)))
    for seed in compare.SEEDS:
        old_model.load_state_dict(torch.load(old_results/f"coupled_2d_{seed}_weights.pt",
                                             map_location="cpu",weights_only=True))
        old_predictor=flow.Predictor(old_model)
        for name,dataset in datasets.items():
            final.append(dict(dataset=name,method="Original PINN",seed=seed,**evaluate_model(old_predictor,dataset)))
        history=json.loads((out/f"training_{seed}.json").read_text())
        states=torch.load(out/f"checkpoints_{seed}.pt",map_location="cpu",weights_only=True)
        model=DefectModel().double().eval()
        for state,item in zip(states,history,strict=True):
            model.load_state_dict(state)
            predictor=DefectPredictor(model)
            rows.append(dict(seed=seed,**item,**evaluate_model(predictor,datasets["original_test"])))
        for name,dataset in datasets.items():
            final.append(dict(dataset=name,method="Revised PINN",seed=seed,**evaluate_model(predictor,dataset)))
        flow.OUT=out/f"formation_{seed}"
        flow.OUT.mkdir(exist_ok=True)
        items=[flow.evaluate(predictor,case,data) for case,data in flow.read_cases().items()]
        formations.extend(dict(seed=seed,**item[0]) for item in items)
        if seed==compare.SEEDS[0]:
            flow.plot_results(items)
        print(f"Evaluated seed {seed}",flush=True)

    compare.write_csv(out/"accuracy_history.csv",rows)
    compare.write_csv(out/"accuracy_metrics.csv",final)
    compare.write_csv(out/"formation_metrics.csv",formations)
    history_path=old_results/"training_curves.csv"
    with history_path.open(newline="") as file:
        original_rows=[r for r in csv.DictReader(file) if r["field"]=="coupled_2d"]
    plot_accuracy(out,rows,original_rows,next(r for r in final if
                  r["dataset"]=="original_test" and r["method"]=="Field-evaluation control"))
    report=dict(iterations=STEPS,checkpoint_interval=INTERVAL,
                parameters=sum(p.numel() for p in DefectModel().parameters()),
                training_seconds={seed:next(r["train_s"] for r in rows if r["seed"]==seed and r["iteration"]==STEPS)
                                  for seed in compare.SEEDS},datasets={k:x[-1] for k,x in datasets.items()},
                methods={name:{method:compare.summarize(
                    [r for r in final if r["dataset"]==name and r["method"]==method],
                    ("position_rms","terminal_rms","position_max","velocity_rms",
                     "broad_position_rms","slow_position_rms"))
                    for method in dict.fromkeys(r["method"] for r in final)} for name in datasets},
                accepted_formations=sum(r["accepted"] for r in formations),formations=len(formations))
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
