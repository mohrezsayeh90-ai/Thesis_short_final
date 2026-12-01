"""Publish tables and vector figures from completed, immutable inverse runs."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "validation/untimed_extension"
FIG = ROOT / "figs/untimed_extension"
sys.path.insert(0, str(HERE / "baseline"))
import study
from campaign import COUNTS, SEEDS, releases
from flow_reconstruction_no_time.geometry import resample_curve, point_polyline_distance

NAMES = dict(beta5="Narrow beta", skew_b3="Skewed beta", flat30="Flat core",
             twin_b3_r30="Double peak", shoulder="Shouldered", mixed="Mixed")
COLORS = dict(broad="#246782", clustered="#bd703e")
COUNT_COLORS = plt.colormaps["viridis"](np.linspace(.08, .9, 6))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_csv(name, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text()) for p in (DATA / "runs").glob("*.json")
               if p.name != "protocol.json" and not p.name.endswith(".failure.json")]
    lookup = {(r["profile"], r["layout"], r["count"], r["noise_sigma_H"], r["seed"]): r
              for r in records}
    expected = {(name, layout, n, noise, seed) for name in study.PROFILES
                for layout in ("broad", "clustered") for n in COUNTS
                for noise, seed in [(0., SEEDS[0]), *[(.0002, s) for s in SEEDS]]}
    if set(lookup) != expected or len(records) != len(expected):
        raise ValueError(f"Expected {len(expected)} runs, found {len(records)}; missing {len(expected-set(lookup))}")
    def row(name, layout, count, noise=.0002, seed=SEEDS[0]):
        return lookup[name, layout, count, noise, seed]
    def archive(r):
        stem = f"{r['profile']}_{r['layout']}_N{r['count']}_noise{r['noise_sigma_H']:g}_seed{r['seed']}"
        return np.load(DATA / "runs" / f"{stem}.npz")
    summary, starts, events, particles = [], [], [], []
    for r in sorted(records, key=lambda x:(x["profile"], x["layout"], x["noise_sigma_H"], x["seed"], x["count"])):
        key = {k:r[k] for k in ("profile", "layout", "count", "noise_sigma_H", "seed")}
        selected = r["candidates"][r["selected_start"]]
        summary.append(dict(**key, **{k:r[k] for k in
            ("inlet_error_percent", "median_path_error_percent_H", "max_path_error_percent_H",
             "velocity_error_percent", "pressure_error_percent", "mean_speed", "reynolds",
             "complete_replay", "seconds")}, selected_start=selected["start"],
             objective=selected["objective"], valid=selected["valid"],
             converged=selected["converged"], iterations=selected["iterations"],
             status=selected["status"]))
        for c in r["candidates"]:
            starts.append(dict(**key, **{k:c[k] for k in
                ("start", "objective", "iterations", "evaluations", "budget",
                 "converged", "status", "spline_minimum", "valid")}))
        for i, (reference, replay) in enumerate(zip(r["reference_events"], r["replay_metrics"], strict=True)):
            particles.append(dict(**key, particle=i+1,
                clean_reference_duration=reference["duration"],
                estimated_duration=r["estimated_duration"][i],
                replay_duration=replay["duration"],
                symmetric_path_rms_percent_H=100*replay["symmetric_distance_rmse_H"],
                symmetric_hausdorff_percent_H=100*replay["symmetric_hausdorff_H"],
                endpoint_error_percent_H=100*replay["endpoint_error_H"]))
            events.append(dict(**key, particle=i+1,
                reference_event=reference["stopping_event"],
                replay_event=replay["stopping_event"], complete=replay["completed"],
                wall_contact=replay["wall_contact"]))
    write_csv("all_runs.csv", summary)
    write_csv("all_starts.csv", starts)
    failed_starts=[r for r in starts if not r["converged"] or not r["valid"]]
    if failed_starts:
        write_csv("failed_starts.csv", failed_starts)
    write_csv("all_particle_errors.csv", particles)
    write_csv("events.csv", events)
    failures=[]
    for r in summary:
        reasons=[]
        if not r["complete_replay"]:
            reasons.append("incomplete_replay")
        if not r["valid"]:
            reasons.append("invalid_inlet")
        if not r["converged"]:
            reasons.append("optimizer_not_converged")
        if r["inlet_error_percent"] >= 5:
            reasons.append("inlet_error_at_least_5_percent")
        if reasons:
            failures.append({**r, "reason": "; ".join(reasons)})
    if failures:
        write_csv("failure_and_threshold_log.csv", failures)
    successes, selected_cases = [], {}
    for name in study.PROFILES:
        qualified=[]
        for layout in ("broad","clustered"):
            for count in COUNTS:
                rs=[row(name,layout,count,seed=seed) for seed in SEEDS]
                if all(r["complete_replay"] and r["inlet_error_percent"] < 5
                       and r["candidates"][r["selected_start"]]["valid"] for r in rs):
                    loss=float(np.median([r["candidates"][r["selected_start"]]["objective"] for r in rs]))
                    qualified.append((count,loss,layout))
        if qualified:
            count,loss,layout=min(qualified)
            successes.append(name)
            selected_cases[name]=dict(count=count,layout=layout,median_objective=loss)
    common_eligible=[]
    for layout in ("broad","clustered"):
        for count in COUNTS:
            rs=[row(name,layout,count,seed=seed) for name in study.PROFILES for seed in SEEDS]
            if all(r["complete_replay"] and r["inlet_error_percent"]<5
                   and r["candidates"][r["selected_start"]]["valid"] for r in rs):
                common_eligible.append((float(np.median([r["inlet_error_percent"] for r in rs])),
                                        count,layout))
    common_median, common_count, common_layout=min(common_eligible)
    common_cases={name:dict(count=common_count,layout=common_layout) for name in study.PROFILES}
    (DATA / "selection.json").write_text(json.dumps(
        dict(rule="For each prespecified profile, choose the smallest count with complete replay, "
                  "nonnegative inlet and inlet error <5% across all three noisy seeds. "
                  "Break layout ties using median inverse objective, not inlet error.",
             representative_set=list(study.PROFILES), selected_profiles=successes,
             selected_cases=selected_cases,
             main_common_setting=dict(count=common_count,layout=common_layout,
                 median_inlet_error_percent=common_median,
                 rule="Lowest median inlet error across all 18 noisy fits among common settings "
                      "that complete replay, have nonnegative inlet and stay below 5% in every fit. "
                      "This is a post-fit benchmark comparison, not fitting-solution selection."),
             rejected_profiles=[p for p in study.PROFILES if p not in successes]), indent=2)+"\n")

    plt.rcParams.update({"font.size":11, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.grid":True,
                         "grid.alpha":.18, "legend.frameon":False})
    # Two versus every larger count for every family; median over noise seeds.
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharex=True, constrained_layout=True)
    for name, ax in zip(study.PROFILES, axes.flat, strict=True):
        with archive(row(name,"broad",12)) as a:
            y, truth = a["y"], a["inlet_reference"]
        ax.plot(y, truth, color="black", lw=1.6, label="FEM reference")
        for count, color in zip(COUNTS, COUNT_COLORS, strict=True):
            values=[]
            for seed in SEEDS:
                with archive(row(name,"broad",count,seed=seed)) as a:
                    values.append(a["inlet_recovered"])
            ax.plot(y, np.median(values,axis=0), color=color, lw=1., label=f"{count} particles")
        ax.set(title=NAMES[name], xlabel=r"$y/H$", ylabel=r"$u_{\rm in}/U_{\rm ref}$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=7,fontsize=8)
    save(fig,"all_inlets_by_count")

    # Diverse successes, selected by the predeclared rule only.
    for figure_name,display_cases in [
            ("successful_inlets",selected_cases),("robust_eight_inlets",common_cases)]:
        chosen = successes
        if chosen:
            columns = min(3,len(chosen))
            fig, axes = plt.subplots((len(chosen)+columns-1)//columns,columns,
                                      figsize=(10,2.7*((len(chosen)+columns-1)//columns)),
                                      squeeze=False, constrained_layout=True)
            for ax in axes.flat:
                ax.set_visible(False)
            for name, ax in zip(chosen,axes.flat):
                ax.set_visible(True)
                values=[]
                selected=display_cases[name]
                for seed in SEEDS:
                    with archive(row(name,selected["layout"],selected["count"],seed=seed)) as a:
                        values.append(a["inlet_recovered"])
                        y, truth = a["y"],a["inlet_reference"]
                values=np.array(values)
                ax.fill_between(y,values.min(axis=0),values.max(axis=0),color=COLORS["broad"],alpha=.18,
                                label="Three-seed range")
                ax.plot(y,truth,"k-",lw=1.7,label="FEM reference")
                ax.plot(y,np.median(values,axis=0),color=COLORS["broad"],lw=1.3,
                        label="Recovered median")
                ax.set(title=f'{NAMES[name]} · N={selected["count"]} · {selected["layout"]}',xlabel=r"$y/H$",ylabel=r"$u_{\rm in}/U_{\rm ref}$")
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=8)
            save(fig,figure_name)

    # All families and both layouts, including every seed and above-threshold cases.
    fig, axes = plt.subplots(2,6,figsize=(12,5.5),sharex=True,constrained_layout=True)
    for j,name in enumerate(study.PROFILES):
        for layout,color in COLORS.items():
            for i,quantity in enumerate(("inlet_error_percent","median_path_error_percent_H")):
                values=np.array([[row(name,layout,n,seed=s)[quantity] for n in COUNTS] for s in SEEDS])
                clean=np.array([row(name,layout,n,noise=0.)[quantity] for n in COUNTS])
                ax=axes[i,j]
                ax.fill_between(COUNTS,values.min(axis=0),values.max(axis=0),color=color,alpha=.16)
                ax.plot(COUNTS,np.median(values,axis=0),"o-",color=color,ms=3,label=layout.capitalize())
                ax.plot(COUNTS,clean,"--",color=color,lw=.8)
                ax.set(yscale="linear" if i==0 else "log",xticks=[2,6,10,12])
                if i==0:
                    ax.set(ylim=(0,12),yticks=[0,5,10])
                    ax.set_title(NAMES[name],fontsize=9)
                    ax.axhline(5,color="#888888",ls=":",lw=.8)
                else:
                    ax.set_xlabel("Particle count")
        axes[0,j].set_ylabel("Inlet error (%)" if j==0 else "")
        axes[1,j].set_ylabel("Median path RMS (% H)" if j==0 else "")
    fig.legend(handles=[Line2D([],[],color=c,marker="o",label=k.capitalize()) for k,c in COLORS.items()]
               +[Line2D([],[],color="#555555",ls="--",label="Clean"),
                 Line2D([],[],color="#555555",label="Noisy median; band = seed range")],
               loc="outside lower center",ncol=4,fontsize=8)
    save(fig,"errors_by_count")

    # First predeclared seed, all families; geometry and magnified residuals.
    for names, filename in [(list(study.PROFILES),"all_path_replays"),
                            ([name for name in ("skew_b3","twin_b3_r30","mixed") if name in chosen],"representative_paths")]:
        if not names:
            continue
        fig, axes=plt.subplots(len(names),2,figsize=(9,2.2*len(names)),squeeze=False,
                               constrained_layout=True)
        for i,name in enumerate(names):
            selected=common_cases[name] if filename=="representative_paths" else dict(layout="broad",count=12)
            r=row(name,selected["layout"],selected["count"])
            with archive(r) as a:
                clean,replay,q0=a["clean"],a["replay"],a["release_position"]
            for target,predicted in zip(clean,replay,strict=True):
                axes[i,0].plot(target[:,0],target[:,1],"k-",lw=.7,alpha=.5)
                axes[i,0].plot(predicted[:,0],predicted[:,1],color=COLORS["broad"],ls="--",lw=.8)
                aa,_=resample_curve(target,1001)
                bb,s= resample_curve(predicted,1001)
                # Exact distance to the clean reference polyline, matching the score.
                nearest=point_polyline_distance(bb,aa)
                axes[i,1].plot(s/s[-1],1e4*nearest,lw=.7)
            axes[i,0].scatter(q0[:,0],q0[:,1],s=9,color="#bd703e",zorder=4)
            axes[i,0].set(title=f'{NAMES[name]} · N={selected["count"]} · {selected["layout"]}',xlabel=r"$x/H$",ylabel=r"$y/H$")
            axes[i,1].set(xlabel="Normalized replay arc length",
                          ylabel=r"Residual ($10^{-4}H$)")
        fig.legend(handles=[Line2D([],[],color="black",label="Clean FEM"),
                            Line2D([],[],color=COLORS["broad"],ls="--",label="DOP853 replay"),
                            Line2D([],[],color="#bd703e",marker="o",ls="",label="Release")],
                   loc="outside lower center",ncol=3)
        save(fig,filename)

    # A compact geometric record of both nested release layouts.
    fig, axes=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
    for ax,layout in zip(axes,("broad","clustered"),strict=True):
        q0,v0=releases(layout)
        r=row("mixed",layout,12,noise=0.)
        with archive(r) as a:
            for path in a["clean"]:
                ax.plot(path[:,0],path[:,1],color=COLORS[layout],lw=.8,alpha=.5)
        for pair in range(6):
            q=q0[2*pair:2*pair+2]
            ax.scatter(q[:,0],q[:,1],color=COUNT_COLORS[pair],s=18,
                       label=f"Pair {pair+1}")
        ax.quiver(q0[:,0],q0[:,1],v0[:,0],v0[:,1],color="#555555",scale=30,width=.004)
        ax.axhline(.025,color="#999999",ls=":",lw=.8)
        ax.axhline(.975,color="#999999",ls=":",lw=.8)
        ax.set(title=layout.capitalize(),xlabel=r"$x/H$",ylabel=r"$y/H$",ylim=(0,1))
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=6,fontsize=8)
    save(fig,"release_layouts")

    # Full run table as a standalone supplementary PDF.
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(FIG / "complete_run_table.pdf",
                  metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for first in range(0,len(summary),24):
            page=summary[first:first+24]
            fig,ax=plt.subplots(figsize=(11.7,8.3))
            ax.axis("off")
            cells=[]
            for r in page:
                cells.append([r["profile"],r["layout"][0].upper(),str(r["count"]),
                              "0" if r["noise_sigma_H"]==0 else "0.0002",str(r["seed"]),
                              f'{r["inlet_error_percent"]:.3f}',
                              f'{r["median_path_error_percent_H"]:.5f}',
                              f'{r["max_path_error_percent_H"]:.5f}',
                              f'{r["velocity_error_percent"]:.3f}',
                              "yes" if r["converged"] else "no"])
            table=ax.table(cellText=cells,colLabels=[
                "Profile","Layout","N","Noise/H","Seed","Inlet (%)",
                "Path med (% H)","Path max (% H)","Velocity (%)","Converged"],
                loc="center",cellLoc="center",colWidths=[.15,.06,.04,.08,.07,.08,.12,.12,.1,.09])
            table.auto_set_font_size(False)
            table.set_fontsize(7.5)
            table.scale(1,1.65)
            ax.set_title(f"Complete geometry-only campaign, runs {first+1}–{first+len(page)} of {len(summary)}",
                         fontsize=12,pad=16)
            fig.text(.5,.07,"B = broad release heights; C = clustered release heights. "
                     "Path errors use clean FEM targets.",ha="center",fontsize=9)
            pdf.savefig(fig,bbox_inches="tight")
            plt.close(fig)
    # Keep every completed exploratory fit visible in a separate table.
    for folder,filename in [
            ("exploratory_different_speeds","exploratory_runs.csv"),
            ("joint_clock_comparison","joint_clock_runs.csv")]:
        extra=[]
        for path in sorted((DATA/folder).glob("*.json")):
            if path.name=="protocol.json" or path.name.endswith(".failure.json"):
                continue
            r=json.loads(path.read_text())
            c=r["candidates"][r["selected_start"]]
            extra.append({k:r[k] for k in ("profile","layout","count","noise_sigma_H",
                "seed","inlet_error_percent","median_path_error_percent_H",
                "max_path_error_percent_H","complete_replay")} |
                {"objective":c["objective"],"converged":c["converged"]})
        if extra:
            write_csv(filename,extra)

    stats=[]
    for layout in ("broad","clustered"):
        for n in COUNTS:
            rs=[r for r in records if r["layout"]==layout and r["count"]==n and r["noise_sigma_H"]>0]
            vals=[r["inlet_error_percent"] for r in rs]
            paths=[r["median_path_error_percent_H"] for r in rs]
            stats.append(dict(layout=layout,count=n,inlet_median=float(np.median(vals)),
                              inlet_max=max(vals),inlet_below_5=sum(v<5 for v in vals),
                              runs=len(rs),path_median=float(np.median(paths)),
                              path_max=max(r["max_path_error_percent_H"] for r in rs)))
    (DATA/"aggregate.json").write_text(json.dumps(dict(runs=len(records),
        candidates=len(starts),complete_replays=sum(r["complete_replay"] for r in records),
        successful_profiles=successes,summary=stats),indent=2)+"\n")
    print("Published",len(records),"runs,",len(starts),"starts; successes",successes)


if __name__=="__main__":
    main()
