"""Matched, one-pass PINNs for the two prescribed Phase 1 velocity fields."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import compare
import phase1 as flow
from direct_basis import DirectPINN,DirectPredictor,orthogonalization,time_basis


SEEDS=(11,)
STEPS=6000
CHECKPOINT_EVERY=250
BATCH=256
TIME_SAMPLES=4


def collocation(rng,n,max_t,transform):
    # The homogeneous-drag estimate is used only to sample relevant time
    # coordinates. Neither a reference state nor a solver enters the loss.
    z=rng.uniform([0,flow.RADIUS,-.4,-1.2],[flow.L,flow.H-flow.RADIUS,1.5,1.2],(n,4))
    quarter=n//4
    z[:quarter,1]=rng.choice((flow.RADIUS+flow.LAUNCH_OFFSET,
                              flow.H-flow.RADIUS-flow.LAUNCH_OFFSET),quarter)
    z[:quarter,3]=np.where(z[:quarter,1]<flow.H/2,1,-1)*rng.uniform(.15,1.2,quarter)
    z[quarter:2*quarter,1]=rng.uniform(.022,.075,quarter)
    z[quarter:2*quarter,1]=np.where(rng.random(quarter)<.5,z[quarter:2*quarter,1],
                                  flow.H-z[quarter:2*quarter,1])
    z[quarter:2*quarter,3]=rng.uniform(-.27,.27,quarter)
    limit=np.where(z[:,3]<0,z[:,1]+.025,flow.H+.025-z[:,1])
    fraction=(limit/(flow.TAU*np.maximum(abs(z[:,3]),1e-9))).clip(0,1-1e-12)
    end=np.minimum(max_t,-flow.TAU*np.log1p(-fraction))
    t=end[:,None]*rng.random((n,TIME_SAMPLES))**1.4
    a=time_basis(t.ravel(),transform).reshape(n,TIME_SAMPLES,3,-1)
    return tuple(torch.as_tensor(x,dtype=torch.float32) for x in (z,t,a))


def residual(model,z,t,basis):
    coefficients=model.coefficients(z)
    correction=(basis.flatten(1,2)@coefficients).reshape(len(z),TIME_SAMPLES,3,2)
    q=z[:,None,:2]+t[:,:,None]*z[:,None,2:]+correction[:,:,0]
    v=z[:,None,2:]+correction[:,:,1]
    a=correction[:,:,2]
    defect=(flow.TAU*a+v-flow.carrier(q,torch))/model.scale
    return defect.square().mean()


def train(seed,transform):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    validation=collocation(np.random.default_rng(41372),1024,flow.T_MAX,transform)
    model=DirectPINN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-6)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00008)
    history,weights=[],[]
    elapsed=0.
    started=perf_counter()
    for i in range(STEPS+1):
        if i:
            optimizer.zero_grad(set_to_none=True)
            max_t=min(flow.T_MAX,.85+i*(flow.T_MAX-.85)/1500)
            objective=residual(model,*collocation(rng,BATCH,max_t,transform))
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            schedule.step()
        if i%CHECKPOINT_EVERY==0 or i==STEPS:
            elapsed+=perf_counter()-started
            with torch.no_grad():
                error=float(residual(model,*validation))
                weights.append({k:v.detach().clone() for k,v in model.state_dict().items()})
            history.append(dict(iteration=i,train_s=elapsed,validation_residual_mse=error))
            if i%1000==0 or i==STEPS:
                print(f"A={flow.AMPLITUDE:g} seed={seed} step={i} MSE={error:.6g} time={elapsed:.2f}",flush=True)
            started=perf_counter()
    return weights,history


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("direct_results"))
    parser.add_argument("--stage",choices=("all","train","evaluate"),default="all")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        transform_path=args.out/"basis_transform.npy"
        if transform_path.is_file():
            transform=np.load(transform_path,allow_pickle=False)
        else:
            transform=orthogonalization()
            np.save(transform_path,transform,allow_pickle=False)
        if args.stage in ("train","all"):
            for seed in SEEDS:
                for field,amplitude in compare.FIELDS.items():
                    flow.AMPLITUDE=amplitude
                    name=f"{field}_{seed}"
                    if (args.out/f"{name}_checkpoints.pt").is_file() and (args.out/f"{name}_training.json").is_file():
                        continue
                    weights,history=train(seed,transform)
                    torch.save(weights,args.out/f"{name}_checkpoints.pt")
                    torch.save(weights[-1],args.out/f"{name}_weights.pt")
                    (args.out/f"{name}_training.json").write_text(json.dumps(history,indent=2))
        if args.stage in ("evaluate","all"):
            evaluate(args.out,transform)


def plot_history(out,rows):
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.55),layout="constrained")
    labels={"poiseuille":"Poiseuille · closed-form reference","coupled_2d":"Coupled 2-D · DOP853 reference"}
    colors={"poiseuille":"#247299","coupled_2d":"#a65026"}
    for ax,(key,label) in zip(axes,[
        ("validation_residual_mse","Scaled physics residual MSE"),
        ("position_rms","Trajectory position RMS"),
        ("terminal_rms","Terminal position RMS"),
    ],strict=True):
        for field in compare.FIELDS:
            series=[[r for r in rows if r["field"]==field and r["seed"]==seed] for seed in SEEDS]
            steps=[r["iteration"] for r in series[0]]
            data=np.array([[r[key] for r in values] for values in series])
            ax.semilogy(steps,data[0],color=colors[field],label=labels[field],lw=2)
        ax.set(xlabel="Optimizer iteration",ylabel=label)
        ax.grid(axis="y",alpha=.22)
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(out/"direct_training.png",dpi=180)
    plt.close(fig)


def evaluate(out,transform):
    initial,requested=compare.test_conditions()
    valid,fractions,refs,info=compare.shared_references(initial,requested)
    rows,final,formations=[],[],[]
    for field,amplitude in compare.FIELDS.items():
        flow.AMPLITUDE=amplitude
        for seed in SEEDS:
            name=f"{field}_{seed}"
            model=DirectPINN()
            weights=torch.load(out/f"{name}_checkpoints.pt",map_location="cpu",weights_only=True)
            history=json.loads((out/f"{name}_training.json").read_text())
            series=[]
            for state,item in zip(weights,history,strict=True):
                model.load_state_dict(state)
                predictor=DirectPredictor(model,transform)
                predicted=predictor.trace_grid(initial,valid,fractions)
                series.append(dict(field=field,seed=seed,**item,
                                   **compare.trajectory_metrics(predicted,refs[field])))
            rows.extend(series)
            thresholds=(.01,.003,.001,.0001)
            final.append(dict(**series[-1],inference_160_ms=compare.median_runtime(lambda:predictor.predict(initial,valid)),
                              **{f"first_iteration_at_{threshold:g}":next((r["iteration"] for r in series
                                if r["position_rms"]<=threshold),None) for threshold in thresholds}))
            flow.OUT=out/f"formation_{name}"
            flow.OUT.mkdir(exist_ok=True)
            results=[flow.evaluate(predictor,shape,data) for shape,data in flow.read_cases().items()]
            formations.extend(dict(field=field,seed=seed,**result[0]) for result in results)
            if seed==SEEDS[0]:
                flow.plot_results(results)
            print(f"Evaluated {field} seed {seed}",flush=True)
    compare.write_csv(out/"direct_training.csv",rows)
    compare.write_csv(out/"direct_trajectory_metrics.csv",final)
    compare.write_csv(out/"direct_formation_metrics.csv",formations)
    plot_history(out,rows)
    keys=("train_s","validation_residual_mse","position_rms","terminal_rms","position_max",
          "terminal_max","velocity_rms","broad_position_rms","slow_position_rms","inference_160_ms")
    summary=dict(seeds=SEEDS,iterations=STEPS,checkpoint_interval=CHECKPOINT_EVERY,
                 parameters=sum(p.numel() for p in DirectPINN().parameters()),batch=BATCH*TIME_SAMPLES,
                 reference=info,fields={field:compare.summarize(
                     [r for r in final if r["field"]==field],keys) for field in compare.FIELDS})
    (out/"report.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
