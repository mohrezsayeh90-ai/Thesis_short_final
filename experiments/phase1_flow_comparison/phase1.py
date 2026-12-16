import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import platform
from itertools import combinations
from math import factorial
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import scipy
import torch
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse import lil_matrix
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

L, H = 2.2, .30
RE, DIAMETER, DENSITY_RATIO = 10., .025, 1000.
RADIUS = DIAMETER / 2
TAU = DENSITY_RATIO * RE * DIAMETER**2 / 18
AMPLITUDE, LOCAL_TIME, INFERENCE_STEP = .10, .12, .075
SEARCH_GAP, ACCEPT_GAP, TARGET_TOL = .0263, .026, .003
LEAD, LAUNCH_OFFSET, T_MIN, T_MAX = .25, 1e-5, .03, 5.
K, B = 4 * np.pi / L, 2 * np.pi / H
SEED = 11
STEPS = 3000
OUT = Path(os.environ.get("PHASE1_OUTPUT", "phase1_results"))

def carrier(q, lib=np):
    x, y = q[..., 0], q[..., 1]
    eta = y / H
    ux = 4 * eta * (1 - eta) + AMPLITUDE * .5 * (1 - lib.cos(K*x)) * lib.sin(B*y)
    uy = -2 * AMPLITUDE * H/L * lib.sin(K*x) * .5 * (1 - lib.cos(B*y))
    return lib.stack((ux, uy), -1)

def force_derivatives(z, lib):
    x, y, vx, vy = (z[..., i] for i in range(4))
    c, s = lib.cos(K*x), lib.sin(K*x)
    d, e = lib.cos(B*y), lib.sin(B*y)
    a, b = .5 * AMPLITUDE, -AMPLITUDE * H/L
    f0 = carrier(z[..., :2], lib)
    ax, ay = ((f0 - z[..., 2:]) / TAU).T
    ux_x, ux_y = a*K*s*e, 4/H*(1 - 2*y/H) + a*B*(1-c)*d
    uy_x, uy_y = b*K*c*(1-d), b*B*s*e
    f1 = lib.stack((ux_x*vx + ux_y*vy, uy_x*vx + uy_y*vy), -1)
    f2x = (ux_x*ax + ux_y*ay + a*K*K*c*e*vx*vx
           + 2*a*K*B*s*d*vx*vy + (-8/H**2 - a*B*B*(1-c)*e)*vy*vy)
    f2y = (uy_x*ax + uy_y*ay - b*K*K*s*(1-d)*vx*vx
           + 2*b*K*B*c*e*vx*vy + b*B*B*s*d*vy*vy)
    return f0, f1, lib.stack((f2x, f2y), -1)

def features(z, lib):
    x, y, vx, vy = (z[..., i] for i in range(4))
    return lib.stack((2*x/L - 1, 2*y/H - 1, vx, vy,
                      lib.sin(K*x), lib.cos(K*x), lib.sin(B*y), lib.cos(B*y)), -1)

def drag_moments(t, lib):
    # Integrals of s^j against the exponential drag kernel and its primitive.
    # Horner evaluation avoids subtractive cancellation close to t = 0.
    r = t / TAU
    v, q = [], []
    for j in range(5):
        h_v, h_q = 0., 0.
        for k in range(7, -1, -1):
            h_v = h_v * (-r) + factorial(j) / factorial(j+k+1)
            h_q = h_q * (-r) + factorial(j) / factorial(j+k+2)
        v.append(r * t**j * h_v)
        q.append(t * r * t**j * h_q)
    return lib.stack(v, -1), lib.stack(q, -1)

def local_state(z, t, learned, lib, terms=None):
    f0, f1, f2 = force_derivatives(z, lib) if terms is None else terms
    coefficients = lib.stack((f0, f1, .5*f2, learned[:, :2], learned[:, 2:]), 1)
    mv, mq = drag_moments(t, lib)
    decay = lib.exp(-t/TAU)[:, None]
    v = decay * z[:, 2:] + (mv[..., None] * coefficients).sum(1)
    q = z[:, :2] - TAU * lib.expm1(-t/TAU)[:, None] * z[:, 2:] + (mq[..., None] * coefficients).sum(1)
    return lib.cat((q, v), 1) if lib is torch else lib.concatenate((q, v), 1)

class LocalPINN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(8, 64), torch.nn.Tanh(),
            torch.nn.Linear(64, 64), torch.nn.Tanh(),
            torch.nn.Linear(64, 64), torch.nn.Tanh(),
            torch.nn.Linear(64, 4))
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("output_scale", torch.tensor([15., 7., 35., 15.], dtype=torch.float64))

    def forward(self, z):
        return self.layers(features(z, torch)) * self.output_scale

def collocation(rng, n):
    z = rng.uniform([0, .002, -.45, -1.25], [L, H-.002, 1.55, 1.25], (n, 4))
    t = rng.uniform(.040, LOCAL_TIME, n)
    return torch.from_numpy(z), torch.from_numpy(t)

def residual_loss(model, z, t):
    terms = force_derivatives(z, torch)
    learned = model(z)
    state = local_state(z, t, learned, torch, terms)
    f0, f1, f2 = terms
    forcing = f0 + t[:, None]*(f1 + t[:, None]*(.5*f2 + t[:, None]*(learned[:, :2] + t[:, None]*learned[:, 2:])))
    residual = (forcing - carrier(state[:, :2], torch)) / (t[:, None]**3)
    return ((residual / model.output_scale[:2])**2).mean()

def train():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    started = perf_counter()
    model = LocalPINN().double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-5)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00008)
    validation = collocation(np.random.default_rng(2026), 4096)
    history = []
    with torch.no_grad():
        history.append([0, None, float(residual_loss(model, *validation))])
    for step in range(1, STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        loss = residual_loss(model, *collocation(rng, 640))
        loss.backward()
        optimizer.step()
        decay.step()
        if step % 250 == 0 or step == STEPS:
            with torch.no_grad():
                value = float(residual_loss(model, *validation))
            history.append([step, float(loss.detach()), value])
            print(f"Step {step:4d}/{STEPS}: held-out scaled residual MSE {value:.5g}", flush=True)
    return model.eval(), perf_counter() - started, history

class Predictor:
    def __init__(self, model):
        layers = [layer for layer in model.layers if isinstance(layer, torch.nn.Linear)]
        self.layers = [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
                       for layer in layers]
        self.scale = model.output_scale.numpy().copy()

    def coefficients(self, z):
        a = features(z, np)
        for w, b in self.layers[:-1]:
            a = np.tanh(a @ w + b)
        w, b = self.layers[-1]
        return (a @ w + b) * self.scale

    def predict(self, initial, times):
        z = np.asarray(initial, dtype=float).reshape(-1, 4).copy()
        t = np.broadcast_to(np.asarray(times, dtype=float), (len(z),))
        if not (np.isfinite(t).all() and (0 <= t).all() and (t <= T_MAX + 1e-10).all()):
            raise ValueError(f"Elapsed time must be in [0, {T_MAX:g}].")
        steps = np.maximum(1, np.ceil(t / INFERENCE_STEP).astype(int))
        for step in range(int(steps.max())):
            active = steps > step
            current = z[active]
            dt = np.minimum(INFERENCE_STEP, np.maximum(0., t[active] - step*INFERENCE_STEP))
            z[active] = local_state(current, dt, self.coefficients(current), np)
        return z

    def trace_grid(self, initial, ages, fractions):
        # Independent queries ensure the same forward used for planning and endpoints.
        return self.predict(np.repeat(initial, len(fractions), axis=0),
                            (ages[:, None] * fractions).ravel()).reshape(len(ages), len(fractions), 4)

def reference(z0, age, tight=False):
    # Direct ODE integration. This code does not use trained weights or PINN time steps.
    def rhs(t, z):
        x, y, vx, vy = z
        sx, sy = np.sin(2*np.pi*x/L), np.sin(np.pi*y/H)
        u = 4*(y/H)*(1-y/H) + AMPLITUDE*sx*sx*np.sin(2*np.pi*y/H)
        v = -2*AMPLITUDE*H/L*np.sin(4*np.pi*x/L)*sy*sy
        return vx, vy, (u-vx)/TAU, (v-vy)/TAU

    events = [lambda t,z: z[1]-RADIUS, lambda t,z: H-RADIUS-z[1],
              lambda t,z: z[0], lambda t,z: L-z[0]]
    for event in events:
        event.terminal, event.direction = True, -1
    sol = solve_ivp(rhs, (0, age), z0, method="DOP853", dense_output=True, events=events,
                    rtol=2e-13 if tight else 1e-10, atol=2e-15 if tight else 1e-12,
                    max_step=.009 if tight else .035)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

def check_model(predictor):
    # Held-out initial conditions across the original ranges. Compare on each
    # reference-valid interval and retain the tests that terminate at a boundary.
    u = qmc.LatinHypercube(5, seed=1867).random(128)
    cases = qmc.scale(u, [0,RADIUS,-.4,-1.2,.03], [L,H-RADIUS,1.5,1.2,5])
    slow = qmc.scale(qmc.LatinHypercube(4, seed=871).random(32),
                     [.035,.026,.08,-.013], [.40,.044,.42,.013])
    slow[16:,1] = H-slow[16:,1]
    z = np.vstack((cases[:,:4], slow))
    requested = np.r_[cases[:,4], np.full(len(slow),T_MAX)]
    refs = [reference(q, t) for q,t in zip(z, requested)]
    valid = np.array([sol.t[-1] for sol in refs])
    fractions = np.linspace(0, 1, 65)
    exact = np.array([sol.sol(end*fractions).T for sol,end in zip(refs,valid)])
    prediction = predictor.trace_grid(z, valid, fractions)
    e = np.linalg.norm(prediction[..., :2]-exact[..., :2], axis=-1)
    ev = np.linalg.norm(prediction[..., 2:]-exact[..., 2:], axis=-1)
    return dict(cases=len(z), boundary_events=int(np.count_nonzero(valid < requested - 1e-9)),
                full_five_time_units=int(np.count_nonzero(valid >= T_MAX-1e-10)),
                max_reference_valid_age=float(valid.max()), position_rms=float(np.sqrt((e**2).mean())),
                position_max=float(e.max()), velocity_rms=float(np.sqrt((ev**2).mean())),
                velocity_max=float(ev.max()))

def read_cases():
    # These inputs are copied from the Phase 1 archives into the notebook.
    return json.loads(CASE_DATA)

def decode(p, seed_x, y, side, free):
    x = p[:, 0] if free else seed_x
    vx, speed, age = p[:, -3:].T
    return np.column_stack((x, y, vx, side*speed)), age

def pair_samples(predictor, z, age, resolution=81):
    pairs = np.array(list(combinations(range(len(z)), 2)))
    clock = np.linspace(0, max(age), resolution)
    t = clock[None, :] - (max(age)-age)[:, None]
    paths = predictor.predict(np.repeat(z, resolution, axis=0), np.clip(t, 0, None).ravel())
    paths = paths[:, :2].reshape(len(z), resolution, 2)
    a, b = pairs.T
    gap = np.linalg.norm(paths[a]-paths[b], axis=-1)
    gap[(t[a] < 0) | (t[b] < 0)] = np.inf
    idx = np.argmin(gap, axis=1)
    # Include the instant of the later release, which can fall between samples.
    overlap = np.minimum(age[a], age[b])
    q0 = predictor.predict(z[a], age[a]-overlap)[:, :2]
    q1 = predictor.predict(z[b], age[b]-overlap)[:, :2]
    birth_gap = np.linalg.norm(q0-q1, axis=1)
    fraction = np.where(birth_gap < gap[np.arange(len(pairs)), idx], 1.,
                        (max(age)-clock[idx])/overlap)
    return pairs, np.clip(fraction, 0, 1), np.minimum(birth_gap, gap[np.arange(len(pairs)), idx])

def plan(predictor, data):
    free = data["free"]
    rows = np.array(data["rows"], dtype=float)
    x, y, vx, vy, age, gx, gy = rows.T
    targets = np.column_stack((gx,gy))
    side = np.sign(vy)
    seed = np.column_stack((x, vx, abs(vy), age)) if free else np.column_stack((vx, abs(vy), age))
    lo = np.array(([0.] if free else []) + [-.4, .15, T_MIN])
    hi = np.array(([L] if free else []) + [1.5, 1.2, T_MAX])
    seed = np.clip(seed, lo+1e-8, hi-1e-8)
    n, width = seed.shape
    scale = np.array(([.15] if free else []) + [.7, .45, .35])
    anchor = 0.00015
    p = seed

    active = {}
    for attempt in range(5):
        collision_samples = [(i,j,f) for (i,j), fractions in active.items() for f in fractions]
        if collision_samples:
            i, j, f = np.array(collision_samples).T
            i, j = i.astype(int), j.astype(int)
        else:
            i, j, f = np.array([],int), np.array([],int), np.array([],float)

        def residual(flat):
            p = flat.reshape(seed.shape)
            z, a = decode(p, x, y, side, free)
            endpoints = predictor.predict(z, a)[:, :2]
            deviation = (p-seed)/scale
            values = [(endpoints-targets).ravel(), anchor*deviation.ravel()]
            if len(f):
                lookback = f*np.minimum(a[i],a[j])
                both = predictor.predict(np.concatenate((z[i], z[j])), np.r_[a[i]-lookback, a[j]-lookback])
                delta = both[:len(i),:2]-both[len(i):,:2]
                gap = np.linalg.norm(delta,axis=1)
                values.append(3*np.maximum(0., SEARCH_GAP+.00015-gap))
            return np.concatenate(values)

        sparsity = lil_matrix((n*(2+width)+len(f), n*width), dtype=int)
        for k in range(n):
            col = slice(k*width,(k+1)*width)
            sparsity[2*k:2*k+2,col] = 1
            sparsity[2*n+k*width:2*n+(k+1)*width,col] = 1
        for row, (a,b) in enumerate(zip(i,j), n*(2+width)):
            sparsity[row,a*width:(a+1)*width] = 1
            sparsity[row,b*width:(b+1)*width] = 1
        result = least_squares(residual, p.ravel(), jac_sparsity=sparsity.tocsr(),
                               bounds=(np.tile(lo,n),np.tile(hi,n)), x_scale=np.tile(scale,n),
                               max_nfev=55, ftol=1e-7, xtol=2e-7, gtol=1e-8)
        p = result.x.reshape(seed.shape)
        z, age = decode(p, x, y, side, free)
        pairs, fractions, gaps = pair_samples(predictor, z, age, 181 if attempt else 101)
        critical = gaps < SEARCH_GAP
        if not critical.any():
            break
        for (i,j), f in zip(pairs[critical], fractions[critical]):
            stored = active.setdefault((i,j), set())
            stored.update(np.clip(f+np.array([-.018,0,.018]),0,1).round(5).tolist())
    return z, age, targets

def refined_clearance(solutions, ages, reference_max_step):
    # Evaluate all pairs on the common clock over their actual overlap.
    # Refine every sampled interior local minimum, and include both endpoints.
    earliest_end = np.array([s.t[-1] for s in solutions])
    T = max(ages)+LEAD
    release = T-ages
    best = (np.inf, np.nan, -1, -1)
    for i, j in combinations(range(len(ages)), 2):
        a = max(release[i], release[j])
        b = min(release[i]+earliest_end[i], release[j]+earliest_end[j])
        if b < a:
            continue
        def dist2(t):
            d = solutions[i].sol(t-release[i])[:2]-solutions[j].sol(t-release[j])[:2]
            return np.sum(d*d, axis=0)
        times = np.linspace(a,b,max(3,int(np.ceil((b-a)/reference_max_step))+1))
        d2 = dist2(times)
        k = int(np.argmin(d2))
        value, t = d2[k], times[k]
        local = np.flatnonzero((d2[1:-1] < d2[:-2]) & (d2[1:-1] <= d2[2:])) + 1
        for k in local:
            r = minimize_scalar(dist2, bounds=(times[k-1], times[k+1]), method="bounded",
                                options={"xatol": 2e-12})
            if r.fun < value:
                value, t = r.fun, r.x
        best = min(best, (float(np.sqrt(value)), float(t), i+1, j+1))
    return best

def evaluate(predictor, name, data):
    start = perf_counter()
    z, age, target = plan(predictor, data)
    plan_s = perf_counter()-start
    predictor.predict(z, age)
    latencies = []
    for _ in range(15):
        start = perf_counter()
        predicted = predictor.predict(z, age)
        latencies.append(perf_counter()-start)
    start = perf_counter()
    primary = [reference(q,t) for q,t in zip(z,age)]
    reference_s = perf_counter()-start
    tight = [reference(q,t,tight=True) for q,t in zip(z,age)]
    primary_end = [s.y[:,-1][:2] for s in primary]
    reached = np.array([s.t[-1] >= a-1e-10 for s,a in zip(tight,age)])
    end = np.array([s.y[:,-1][:2] for s in tight])
    endpoint_error = np.linalg.norm(end-target,axis=-1)
    endpoint_model_error = np.linalg.norm(predicted[:,:2]-end,axis=-1)
    valid = np.array([s.t[-1] for s in tight])
    fractions = np.linspace(0,1,121)
    ref_paths = np.array([s.sol(t*fractions).T for s,t in zip(tight,valid)])
    net_paths = predictor.trace_grid(z,valid,fractions)
    position_error = np.linalg.norm(ref_paths[:,:,:2]-net_paths[:,:,:2],axis=-1)
    clearance0 = refined_clearance(primary,age,.012)
    clearance = refined_clearance(tight,age,.006)
    _, _, p_gap = pair_samples(predictor,z,age,401)
    metric = dict(
        case=name, particles=len(z), completed=int(reached.sum()), formation_time=float(max(age)+LEAD),
        test_fit_s=0.0, design_s=plan_s, inference_ms=float(1000*np.median(latencies)),
        reference_integrate_s=reference_s, verification_total_s=perf_counter()-start,
        target_rms=float(np.sqrt((endpoint_error**2).mean())) if reached.all() else None,
        target_max=float(endpoint_error.max()) if reached.all() else None,
        model_terminal_rms=float(np.sqrt((endpoint_model_error**2).mean())) if reached.all() else None,
        model_terminal_max=float(endpoint_model_error.max()) if reached.all() else None,
        trajectory_rms=float(np.sqrt((position_error**2).mean())), trajectory_max=float(position_error.max()),
        reference_min_gap=clearance[0], min_gap_time=clearance[1], min_gap_i=clearance[2],
        min_gap_j=clearance[3], sampled_pinn_min_gap=float(p_gap.min()),
        reference_endpoint_refinement_delta=float(np.linalg.norm(end-np.asarray(primary_end),axis=1).max()),
        reference_gap_refinement_delta=abs(clearance[0]-clearance0[0]),
        accepted=bool(reached.all() and endpoint_error.max() <= TARGET_TOL and clearance[0]>=ACCEPT_GAP
                      and p_gap.min()>=ACCEPT_GAP))
    np.savez_compressed(OUT / f"{name}_trajectories.npz", initial=z, age=age, targets=target,
                        reached=reached, valid_age=valid, fractions=fractions,
                        reference=ref_paths, prediction=net_paths, predicted_endpoint=predicted,
                        release=max(age)+LEAD-age)
    with (OUT / f"{name}_schedule.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["particle","x0","y0","vx0","vy0","age","release_time",
                         "target_x","target_y","reference_x","reference_y","reached"])
        for idx,(q,a,g,e,ok) in enumerate(zip(z,age,target,end,reached),1):
            writer.writerow([idx,*q,a,max(age)+LEAD-a,*g,*e,int(ok)])
    print(json.dumps(metric, indent=2), flush=True)
    return metric, z, age, target, ref_paths, net_paths, reached

def plot_results(results):
    fig, axes = plt.subplots(2, len(results), figsize=(12,5.7), layout="constrained",
                             gridspec_kw={"height_ratios":[.8,1.35]}, squeeze=False)
    for col,(metric,z,age,target,ref,net,reached) in enumerate(results):
        ax, zoom = axes[:,col]
        ax.set_title(f"{metric['case']}  |  $N={len(z)}$")
        for trajectory, init in zip(ref,z):
            color = "#246e9c" if init[-1] > 0 else "#bd6636"
            ax.plot(*trajectory[:,:2].T, color=color, lw=.9, alpha=.68)
            ax.scatter(*init[:2],s=7,color=color)
        ax.set(xlim=(0,L),ylim=(0,H),xlabel="$x^*$",xticks=[0,.55,1.1,1.65,2.2])
        if col == 0:
            ax.set_ylabel("$y^*$")
            zoom.set_ylabel("$y^*$")
        bounds=np.array([target.min(0)-.025,target.max(0)+.025])
        zoom.set(xlim=bounds[:,0],ylim=bounds[:,1],xlabel="$x^*$",aspect="equal")
        disks = PatchCollection([Circle(p,RADIUS) for p in ref[reached,-1,:2]],
                                facecolor="#b4dcef",edgecolor="#246e9c",linewidth=.75)
        zoom.add_collection(disks)
        zoom.scatter(*target.T, s=22, marker="+", color="#161c22", label="Target", zorder=3)
        zoom.scatter(*net[reached,-1,:2].T, s=14, facecolors="none", edgecolors="#cc5039",
                     linewidth=.75, label="PINN", zorder=4)
        zoom.set_title(f"$T^*={metric['formation_time']:.3f}$", fontsize=10)
    handles, labels = axes[1,0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=2, fontsize=9)
    fig.savefig(OUT/"formations.png",dpi=180)
    plt.close(fig)

    xx, yy = np.meshgrid(np.linspace(0,L,39),np.linspace(0,H,19))
    u,v = carrier(np.stack((xx,yy),axis=-1)).transpose(2,0,1)
    fig, (a,b) = plt.subplots(2,1,figsize=(9,4.4),layout="constrained")
    for ax, values, label, cmap in [(a,u,"$U_x^*$","viridis"),(b,v,"$U_y^*$","RdBu_r")]:
        mesh = ax.pcolormesh(xx,yy,values,cmap=cmap,shading="gouraud")
        ax.streamplot(xx,yy,u,v,color="#20262e",density=[1.6,.65],linewidth=.48,arrowsize=.55)
        fig.colorbar(mesh,ax=ax,label=label)
        ax.set(xlabel="$x^*$",ylabel="$y^*$")
    fig.savefig(OUT/"velocity.png",dpi=180)
    plt.close(fig)

def run(reuse_training=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        torch.set_num_threads(2)
        if reuse_training:
            model = LocalPINN().double()
            model.load_state_dict(torch.load(OUT/"weights.pt", map_location="cpu", weights_only=True))
            data = json.loads((OUT/"training.json").read_text())
            training_s, history = data["training_s"], data["history"]
        else:
            model, training_s, history = train()
            torch.save(model.state_dict(), OUT/"weights.pt")
            (OUT/"training.json").write_text(json.dumps(dict(training_s=training_s,history=history),indent=2))
        predictor = Predictor(model)
        generic = check_model(predictor)
        print(json.dumps(generic,indent=2),flush=True)
        results = [evaluate(predictor,name,case) for name,case in read_cases().items()]
        plot_results(results)
    summary = dict(training_s=training_s, trainable_parameters=sum(p.numel() for p in model.parameters()),
                   optimizer_steps=STEPS, seed=SEED, local_inference_step=INFERENCE_STEP, torch=str(torch.__version__), scipy=scipy.__version__,
                   numpy=np.__version__, python=platform.python_version(), device="CPU, 2 PyTorch threads",
                   held_out_trajectory_tests=generic, cases=[r[0] for r in results])
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    with (OUT/"metrics.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=summary["cases"][0].keys())
        writer.writeheader()
        writer.writerows(summary["cases"])
    return summary

# Archived original targets and warm starts, with no reference trajectories.
CASE_DATA = '{"Duck":{"free":true,"rows":[[1.9670528875310034,0.28748999999999997,0.7000000000000001,-0.9,0.022997997271951676,1.9827895000000002,0.26749999999999996],[1.7306511954745276,0.01251,0.7000000000000001,1.2,0.03999881423360252,1.7577895000000001,0.0576786],[1.9854808378119582,0.01251,0.25,1.0499999999999998,0.020827764113606803,1.9906842,0.03369899999999999],[1.7164033402845669,0.28748999999999997,1.2000000000000002,-1.2,0.057429996489371984,1.7814737,0.2243367],[1.8550498352663691,0.01251,0.25,1.2,0.12605327916946668,1.8939737,0.1380102],[1.9356148618469065,0.28748999999999997,0.7000000000000001,-1.2,0.13797032930966938,2.0301579000000003,0.152398],[1.8590827269974044,0.01251,0.25,0.975,0.0211697272957187,1.8643684,0.0325],[1.7628830344054125,0.01251,0.25,1.2,0.12458750214393641,1.8012105,0.1368112],[1.8528572586805185,0.28748999999999997,1.2000000000000002,-1.2,0.09396649627618908,1.9571316,0.1895663],[1.9396767638418273,0.01251,0.25,1.2,0.08992443532242478,1.9650263000000001,0.10683669999999999],[1.9973696297729049,0.28748999999999997,0.7000000000000001,-1.0499999999999998,0.0664472490468441,2.0420000000000003,0.2243367],[1.9185237035351914,0.01251,0.25,1.2,0.035507894529343983,1.9275263,0.05288269999999999],[1.8279198159191525,0.01251,0.25,1.2,0.07576300603788091,1.8485789000000001,0.093648],[1.6218324645365676,0.28748999999999997,1.2000000000000002,-1.2,0.10896036375962173,1.7420000000000002,0.1763776],[1.8869448328316003,0.28748999999999997,1.2000000000000002,-1.2,0.04228621762100801,1.9354211000000001,0.2399235],[1.8043434696824052,0.01251,0.25,1.2,0.03439580032077591,1.8130526000000002,0.0516837],[1.9955921327512725,0.01251,0.25,1.2,0.08212417751812863,2.0183158000000003,0.09964289999999999],[1.7363872638418274,0.01251,0.25,1.2,0.08992443532242478,1.7617368000000002,0.10683669999999999],[2.0273737521554693,0.01251,0.25,1.125,0.03444060099870186,2.0360789,0.04928569999999999],[1.905850126979584,0.28748999999999997,1.2000000000000002,-1.2,0.08867901961946545,2.0045,0.19436219999999998],[1.876864625590633,0.01251,0.25,1.2,0.07076158222331588,1.8959474,0.08885199999999999],[1.9375314200365508,0.01251,0.25,1.2,0.14108236797960427,1.9827895000000002,0.15],[1.6790031486583603,0.28748999999999997,1.2000000000000002,-1.2,0.1034288203544552,1.7933158000000002,0.1811735],[1.8928013415025136,0.01251,0.25,1.2,0.13954811120476546,1.9373947,0.148801],[1.7825251159191526,0.01251,0.25,1.2,0.07576300603788091,1.8031842,0.093648],[1.9345251861249073,0.01251,0.7000000000000001,1.2,0.048002108160053805,1.967,0.06607139999999999],[1.8978819664098516,0.01251,0.25,1.2,0.09656981217214368,1.9255526,0.1128316],[1.882701756662098,0.01251,0.25,1.2,0.03662369337313724,1.8920000000000001,0.054081599999999994]]},"S":{"free":false,"rows":[[0.55,0.01251,0.2334047719359017,0.3515237383529817,1.8700564802210078,1.967,0.131],[1.1,0.01251,0.2449825936811303,0.7200721718101303,1.1098227040933144,1.8170000000000002,0.245],[1.6500000000000001,0.01251,1.4738553691446854,0.39341283315328057,0.1310563509244495,1.8170000000000002,0.05499999999999999],[0.55,0.28748999999999997,0.25722086310728887,-0.6926471251558617,2.1375418401469495,1.967,0.05499999999999999],[1.1,0.28748999999999997,0.25011281772675176,-0.36362558533236833,1.1197545418795762,1.8170000000000002,0.16899999999999998],[1.6500000000000001,0.28748999999999997,0.6571824155863267,-0.1500263214738793,0.6063806523156366,1.967,0.245]]},"T":{"free":false,"rows":[[0.55,0.01251,0.24761490452908141,0.6933677094899442,2.023854889277394,1.8920000000000001,0.245],[1.1,0.01251,0.8619111684045856,0.536146975013913,0.9237453653425787,1.8920000000000001,0.18166666666666664],[1.6500000000000001,0.01251,0.8762762725609036,1.0340296176021588,0.3764199723948872,1.967,0.245],[0.55,0.28748999999999997,0.8676687703860656,-0.5055534703784527,1.4991799293898909,1.8920000000000001,0.11833333333333333],[1.1,0.28748999999999997,0.8609013306064813,-0.734792285204644,0.9525477481853968,1.8920000000000001,0.05499999999999999],[1.6500000000000001,0.28748999999999997,1.4739187790123105,-0.39339532059221816,0.13104936305152512,1.8170000000000002,0.245]]}}'
