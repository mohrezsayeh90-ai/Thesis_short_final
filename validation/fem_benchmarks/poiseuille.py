"""Run the unmodified thesis FEM solvers against exact plane Poiseuille flow."""
import csv,importlib.util,json,sys,types,time
from pathlib import Path
import numpy as np
from scipy.interpolate import PPoly
ROOT=Path(__file__).resolve().parent

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def solvers():
 inlet=load('thesis_inlet_fem',ROOT/'sources/inlet_fem.py')
 package=types.ModuleType('thesis_wall');package.__path__=[];sys.modules[package.__name__]=package
 geo=types.ModuleType('thesis_wall.geometry');geo.sample_numpy=lambda coeff,x:np.stack([PPoly(c,np.linspace(0,5,81))(x) for c in coeff]);geo.geometry_id=lambda c:'flat_zero_coefficients';sys.modules[geo.__name__]=geo
 sampling=types.ModuleType('thesis_wall.sampling');sampling.load_pool=None;sampling.sha=None;sys.modules[sampling.__name__]=sampling
 wall=load('thesis_wall.reference',ROOT/'sources/wall_reference.py')
 return inlet,wall

def main():
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 inlet,wall=solvers(); rows=[];saved={}; re=30.
 x=np.linspace(.05,4.95,81); y=np.linspace(.001,.999,65);xx,yy=np.meshgrid(x,y);xy=np.c_[xx.ravel(),yy.ravel()]; exact=np.c_[6*xy[:,1]*(1-xy[:,1]),np.zeros(len(xy)),12/re*(5-xy[:,0])]
 eta,w=np.polynomial.legendre.leggauss(24);eta=(eta+1)/2;w=w/2
 for model in ['inlet','wall']:
  for nx,ny in [(20,8),(40,16),(80,32)]:
   t=time.monotonic()
   if model=='inlet':fn,meta=inlet.solve_reference(types.SimpleNamespace(spline=lambda y:6*y*(1-y)),re,nx,ny)
   else:fn,meta=wall.solve_reference(np.zeros((2,6,80)),re,nx,ny)
   f=fn(xy); dp=sum(w*fn(np.c_[np.full(len(eta),.25),eta])[:,2])-sum(w*fn(np.c_[np.full(len(eta),4.75),eta])[:,2]);true_dp=12/re*4.5
   flux=[sum(w*fn(np.c_[np.full(len(eta),a),eta])[:,0]) for a in [.25,2.5,4.75]]
   row=dict(solver=model,nx=nx,ny=ny,triangles=2*nx*ny,reynolds=re,relative_u_l2_percent=100*np.linalg.norm(f[:,0]-exact[:,0])/np.linalg.norm(exact[:,0]),v_rms_over_Uin_percent=100*np.sqrt(np.mean(f[:,1]**2)),v_max_over_Uin=float(abs(f[:,1]).max()),pressure_drop=float(dp),exact_pressure_drop=true_dp,pressure_drop_error_percent=100*abs(dp-true_dp)/true_dp,relative_pressure_l2_percent=100*np.linalg.norm(f[:,2]-exact[:,2])/np.linalg.norm(exact[:,2]),mass_flux_max_error_percent=100*max(abs(np.array(flux)-1)),seconds=time.monotonic()-t,iterations=meta['iterations'],residual=meta.get('nonlinear_residual',meta.get('algebraic_residual')))
   rows.append(row);saved[f'{model}_{nx}']=f;print(json.dumps(row),flush=True)
   (ROOT/'results/poiseuille.json').write_text(json.dumps(rows,indent=2))
 with (ROOT/'results/poiseuille.csv').open('w') as stream:writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
 np.savez_compressed(ROOT/'results/poiseuille_fields.npz',xy=xy,exact=exact,**saved)
 fig,ax=plt.subplots(1,3,figsize=(12,3.8));ys=np.linspace(0,1,101);ax[0].plot(6*ys*(1-ys),ys,'k-',label='Exact')
 for model in ['inlet','wall']:
  f=saved[f'{model}_80'];ax[0].plot(f.reshape(65,81,3)[:,40,0],y,'--',label=model+' FEM');rs=[r for r in rows if r['solver']==model]
  ax[1].loglog([r['ny'] for r in rs],[r['relative_u_l2_percent'] for r in rs],'o-',label=model+' u');ax[1].loglog([r['ny'] for r in rs],[r['pressure_drop_error_percent'] for r in rs],'s--',label=model+' dp')
  ax[2].plot(x,f.reshape(65,81,3)[32,:,2],label=model+' FEM')
 ax[2].plot(x,12/re*(5-x),'k--',label='Exact');ax[0].set(xlabel='u / Umean',ylabel='y / H');ax[1].set(xlabel='Cells across height',ylabel='Relative error (%)');ax[2].set(xlabel='x / H',ylabel='p / (rho Umean^2)')
 for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
 fig.tight_layout();fig.savefig(ROOT/'figures/poiseuille.pdf');fig.savefig(ROOT/'figures/poiseuille.png',dpi=180)
if __name__=='__main__':main()
