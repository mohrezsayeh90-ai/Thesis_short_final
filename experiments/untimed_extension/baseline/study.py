"""Geometry-only inverse with a frozen PI-DeepONet. No true times in fit."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from cached_operator import CachedObjective
from flow_operator.model import context, point_fields, spline
from flow_reconstruction.inverse import FlowReconstructor, InverseConfig
from flow_reconstruction_no_time.geometry import curve_metrics, resample_curve

SHA = 'e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9'
ST = .42
SEED = 6418
XY0 = np.array([[.004,.045],[.006,.955],[.019,.19],[.018,.81],
                [.012,.33],[.016,.67],[.025,.43],[.028,.57]])
V0 = np.array([[.015,3.8],[.015,-3.8],[.25,1.03],[.25,-1.03],
               [.36,.63],[.36,-.63],[.46,.30],[.46,-.30]])
X_END = 2.8
PROFILES = ('beta5','skew_b3','flat30','twin_b3_r30','shoulder','mixed')


def trajectory(field, q0, v0):
    def rhs(t, state):
        q = np.clip(state[:2], [0.,0.], [5.,1.])
        return np.r_[state[2:], (np.asarray(field(q)).reshape(2) - state[2:])/ST]
    def finish(t, state):
        if abs(v0[1]) > 3:
            return np.sign(v0[1]) * (state[1] - (.955 if v0[1] > 0 else .045))
        return state[0] - X_END
    finish.terminal = True
    finish.direction = 1
    def wall(t, state):
        return min(state[1],1-state[1])
    wall.terminal = True
    wall.direction = -1
    sol = solve_ivp(rhs, (0,15), np.r_[q0,v0], method='DOP853', events=(finish,wall),
                    rtol=2e-8,atol=2e-10,max_step=.05,dense_output=True)
    t = np.linspace(0,sol.t[-1],401)
    return t, sol.sol(t)[:2].T, bool(len(sol.t_events[0]))


def data(reference,n,noise,seed):
    x,y = (np.unique(reference['xy'][:,i]) for i in range(2))
    velocity = RegularGridInterpolator((x,y),reference['reference'][:,:2].reshape(len(x),len(y),2),
                                       bounds_error=False,fill_value=None)
    rng = np.random.default_rng(seed)
    q,t = [],[]
    for q0,v0 in zip(XY0[:n],V0[:n]):
        ti, qi, done = trajectory(velocity,q0,v0)
        if not done:
            raise RuntimeError(f'Reference did not reach observation plane: {q0}')
        # Exposure samples are converted to spatial samples before either fit.
        measured = qi + rng.normal(0,noise,qi.shape)
        measured[0] = qi[0]
        if noise:
            # Smoothing depends on sample order and positions only.
            from scipy.signal import savgol_filter
            # First remove the acquisition-time density by arc-length regridding.
            measured,_ = resample_curve(measured,257)
            measured = savgol_filter(measured,7,2,axis=0)
            measured[0] = qi[0]
        q.append(measured)
        t.append(ti[-1])
    # True durations are returned only for the reporting block.
    return np.asarray(q), np.asarray(t)


class Inverse:
    def __init__(self, checkpoint, modes, points):
        self.modes,self.points = modes,points
        self.f = f = FlowReconstructor(checkpoint,InverseConfig(reference_reynolds=30.,
            physics_weight=0.),allow_unvalidated=True)
        self.cached = CachedObjective(SimpleNamespace(m=f),f.config)
        builder, config = f.builder, f.operator.config
        cosine = jnp.cos(jnp.pi*jnp.asarray(builder.y[1:-1,None])*jnp.arange(1,modes+1))
        nodes = jnp.linspace(0,1,7)
        fraction = jnp.linspace(0,1,points)
        eye = jnp.eye(7)
        self.clock_basis = jax.vmap(lambda row:jnp.interp(fraction,nodes,row))(eye).T

        def profile_values(b):
            shape = 4*jnp.tanh((cosine@b[:-1])/4)
            speed = jnp.exp(b[-1])
            return shape, speed, builder.arrays(shape)
        self.profile_values = jax.jit(profile_values)

        def velocity(b,xy,basis):
            _,speed,profile = profile_values(b)
            re = 30*speed
            branch = context(f.params,profile,re,config)
            x,y = xy[...,0],xy[...,1]
            inlet,integral = jax.vmap(lambda yy:spline(profile,yy))(y.ravel())
            inlet,integral = inlet.reshape(y.shape),integral.reshape(y.shape)
            k = jnp.pi*profile['effective_mode']
            alpha = 2*k*k/(jnp.sqrt(re*re+4*k*k)+re)
            delta = re*alpha/(k+alpha)
            decay = jnp.exp(-alpha*x)*(1-alpha*jnp.expm1(-delta*x)/delta)
            decay_x = -alpha*decay+alpha*jnp.exp(-(alpha+delta)*x)
            poiseuille = 6*y*(1-y)
            lift = jnp.stack([poiseuille+(inlet-poiseuille)*decay,
                              -(integral-(3*y*y-2*y*y*y))*decay_x],axis=-1)
            return speed*(lift+jnp.einsum('...cl,l->...c',basis,branch[0]))
        self.velocity = jax.jit(velocity)
        self.original_velocity = jax.jit(jax.vmap(
            lambda b,p,re,xy:point_fields(f.params,b,p,re,xy,config)[:2],
            in_axes=(None,None,None,0)))
        self.full_field = jax.jit(lambda b,p,re,xy:point_fields(f.params,b,p,re,xy,config))
        self.full_batch = jax.jit(jax.vmap(self.full_field,in_axes=(None,None,None,0)))

        def dynamic_clock(fluid,ds,tangent,v0):
            projected = jnp.sum(fluid*tangent,axis=-1)
            def step(w,args):
                dist,ut=args
                half=dist/(2*ST)
                rad=(w-half)**2+4*half*ut
                next_w=jnp.maximum(jnp.sqrt(jnp.maximum(rad,1e-10))-half,.0125)
                return next_w,2*dist/(w+next_w)
            dt=jax.vmap(lambda v,d,u:jax.lax.scan(step,v,(d,u))[1])(
                jnp.linalg.norm(v0,axis=1),ds,projected)
            return dt
        self.dynamic_clock = jax.jit(dynamic_clock)

        def prediction(fluid,dt,q,v0):
            t=jnp.cumsum(dt,axis=1)
            starts=jnp.pad(t[:,:-1],((0,0),(1,0)))
            lag=jnp.maximum(t[:,:,None]-t[:,None,:],0.)
            lag_start=jnp.maximum(t[:,:,None]-starts[:,None,:],0.)
            # Exact time convolution of the midpoint-constant velocity on each segment.
            weights=jnp.where(lag_start>0,
                dt[:,None,:]-ST*jnp.exp(-lag/ST)*(-jnp.expm1(-dt[:,None,:]/ST)),0.)
            return q[:,:1]+ST*(-jnp.expm1(-t/ST))[...,None]*v0[:,None]+weights@fluid

        def joint_dt(controls,ds,v0):
            log_ratio = jnp.pad(controls,((0,0),(1,0)))@self.clock_basis.T
            w_inv = jnp.exp(log_ratio)/jnp.linalg.norm(v0,axis=1)[:,None]
            return ds*(w_inv[:,1:]+w_inv[:,:-1])/2
        self.joint_dt = jax.jit(joint_dt)

        def loss(theta,q,v0,xy,basis,ds,tan,method):
            b = theta[:modes+1]
            fluid = velocity(b,xy,basis)
            if method == 'projected':
                dt = dynamic_clock(fluid,ds,tan,v0)
                clock_prior=0.
            else:
                controls=jnp.reshape(theta[modes+1:],(-1,6))
                dt=joint_dt(controls,ds,v0)
                clock_prior=.001*jnp.mean(jnp.diff(jnp.pad(controls,((0,0),(1,0))),n=2,axis=1)**2)
            predicted=prediction(fluid,dt,q,v0)
            error=predicted-q[:,1:]
            # Give near-entry segments more weight without discarding the full curve.
            weights=1+3*jnp.exp(-xy[...,0]/.20)
            _,_,profile=profile_values(b)
            a,c=profile['coeff'][:2]
            curvature=jnp.sum((12*a*a+12*a*c+4*c*c)/builder.h**3)
            return 1e6*jnp.mean(weights[...,None]*error**2)+clock_prior+1e-8*curvature+2e-5*jnp.sum(b[:-1]**2)
        self.value_and_grad = jax.jit(jax.value_and_grad(loss),static_argnums=(7,))

    def fit(self,raw,v0,method,maxiter,start_count=2):
        q=np.stack([resample_curve(row,self.points)[0] for row in raw])
        delta=np.diff(q,axis=1)
        ds=np.linalg.norm(delta,axis=-1)
        tan=delta/ds[...,None]
        xy=(q[:,1:]+q[:,:-1])/2
        basis=np.asarray(self.cached.basis_velocity(jnp.asarray(xy.reshape(-1,2)))).reshape(*xy.shape,-1)
        values=tuple(jnp.asarray(v) for v in (q,v0,xy,basis,ds,tan))
        b0=np.zeros(self.modes+1)
        # Reproduce the original frozen operator exactly at query coordinates.
        shape,speed,p=self.profile_values(b0)
        branch=context(self.f.params,p,30*speed,self.f.operator.config)
        check=self.original_velocity(branch,p,30*speed,jnp.asarray(xy[0,:8]))
        np.testing.assert_allclose(np.asarray(self.velocity(b0,values[2],values[3]))[0,:8],check,rtol=1e-10,atol=1e-11)
        bounds=[(-1.5,1.5)]*self.modes+[(np.log(.5),np.log(1.5))]
        if method=='joint':
            dt=np.array(self.dynamic_clock(self.velocity(b0,values[2],values[3]),values[4],values[5],values[1]))
            rates=np.log(np.linalg.norm(v0,axis=1)[:,None]*dt/ds)
            start_clock=np.stack([np.interp(np.linspace(0,1,7)[1:],np.linspace(0,1,len(row)),row) for row in rates])
            b0=np.r_[b0,start_clock.ravel()]
            bounds += [(-2.,4.)]*(6*len(q))
        def objective(theta):
            loss,grad=self.value_and_grad(theta,*values,method)
            return float(loss),np.asarray(grad)
        candidates=[]
        for start in range(start_count):
            init=b0.copy()
            if start:
                init[:self.modes] += np.random.default_rng(550+start).normal(0,.035,self.modes)
            fit=minimize(objective,init,jac=True,method='L-BFGS-B',bounds=bounds,
                         options=dict(maxiter=maxiter,ftol=1e-11,gtol=1e-6,maxcor=25))
            shape,_,_=self.profile_values(fit.x[:self.modes+1])
            candidates.append((fit,dict(start=start,objective=float(fit.fun),iterations=int(fit.nit),
                 converged=bool(fit.success),status=str(fit.message),spline_minimum=self.f.builder.minimum(shape))))
        valid=[x for x in candidates if x[1]['spline_minimum'] >= -1e-8 and np.isfinite(x[0].fun)]
        if not valid:
            raise RuntimeError('No valid candidate')
        fit,best=min(valid,key=lambda x:x[0].fun)
        b=fit.x[:self.modes+1]
        if method=='projected':
            dt=self.dynamic_clock(self.velocity(b,values[2],values[3]),values[4],values[5],values[1])
        else:
            dt=self.joint_dt(jnp.asarray(fit.x[self.modes+1:].reshape(-1,6)),values[4],values[1])
        return fit.x,np.asarray(dt).sum(axis=1),best,[x[1] for x in candidates],q


def run(args):
    checkpoint=Path(args.checkpoint)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==SHA
    solver=Inverse(checkpoint,args.modes,args.points)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    for name in args.profiles:
        with np.load(Path(args.references)/f'{name}.npz') as raw:
            reference={k:raw[k] for k in raw.files}
        from flow_operator.profiles import Inlet
        truth=Inlet.from_samples(reference['inlet_y'],reference['inlet_values'])
        for noise in args.noise:
            shapes,duration=data(reference,max(args.counts),noise,args.seed)
            for n in args.counts:
                for method in args.methods:
                    tag=f'{name}_N{n}_{method}_noise{noise:g}_seed{args.seed}'
                    report=out/f'{tag}.json'
                    if report.exists():
                        continue
                    started=time.perf_counter()
                    theta,clock,best,candidates,curves=solver.fit(shapes[:n],V0[:n],method,args.maxiter,args.starts)
                    shape,speed,profile=solver.profile_values(theta[:args.modes+1])
                    inlet=solver.f.builder.inlet(shape)
                    ys=np.linspace(0,1,4097)
                    inlet_ref=truth.spline(ys)
                    est=inlet.spline(ys)*float(speed)
                    inlet_err=100*np.linalg.norm(est-inlet_ref)/np.linalg.norm(inlet_ref)
                    f=solver.f
                    branch=context(f.params,profile,30*speed,f.operator.config)
                    def field(xy):
                        return solver.full_field(branch,profile,30*speed,jnp.asarray(xy))*jnp.array([speed,speed,speed**2])
                    pred=np.concatenate([np.asarray(solver.full_batch(branch,profile,30*speed,jnp.asarray(block))) for block in np.array_split(reference['xy'],12)])
                    pred *= np.array([speed,speed,speed**2],dtype=float)
                    delta=pred-reference['reference']
                    velerr=100*np.linalg.norm(delta[:,:2])/np.linalg.norm(reference['reference'][:,:2])
                    perr=100*np.linalg.norm(delta[:,2])/np.linalg.norm(reference['reference'][:,2])
                    metrics=[]
                    replay_q=[]
                    for q,q0,v0 in zip(shapes[:n],XY0[:n],V0[:n]):
                        ti,replay,done=trajectory(lambda xx:np.asarray(field(xx))[:2],q0,v0)
                        metrics.append(dict(completed=done,duration=float(ti[-1]),**curve_metrics(q,replay)))
                        replay_q.append(replay)
                    np.savez_compressed(out/f'{tag}.npz',y=ys,inlet_truth=inlet_ref,inlet_prediction=est,
                        curves=curves,replays=np.asarray(replay_q),params=theta,
                        clocks_end=clock,field_xy=reference['xy'],field_reference=reference['reference'],field_prediction=pred)
                    row=dict(profile=name,tracks=n,method=method,noise=noise,seed=args.seed,modes=args.modes,
                        points=args.points,budget=args.maxiter,inlet_error=float(inlet_err),
                        velocity_error=float(velerr),pressure_error=float(perr),mean_speed=float(speed),
                        inferred_duration=clock.tolist(),reference_duration=duration[:n].tolist(),selection=best,
                        candidates=candidates,replay=metrics,seconds=time.perf_counter()-started,checkpoint_sha256=SHA)
                    report.write_text(json.dumps(row,indent=2)+'\n')
                    print(tag,round(inlet_err,3),round(velerr,3),round(row['seconds'],1),best['iterations'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--references',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--profiles',nargs='+',default=PROFILES,choices=PROFILES)
    parser.add_argument('--counts',nargs='+',type=int,default=[2,4,8],choices=[2,4,8])
    parser.add_argument('--methods',nargs='+',default=['joint','projected'],choices=['joint','projected'])
    parser.add_argument('--noise',nargs='+',type=float,default=[0.,.0002])
    parser.add_argument('--modes',type=int,default=12)
    parser.add_argument('--points',type=int,default=97)
    parser.add_argument('--maxiter',type=int,default=350)
    parser.add_argument('--starts',type=int,default=2)
    parser.add_argument('--seed',type=int,default=SEED)
    run(parser.parse_args())
