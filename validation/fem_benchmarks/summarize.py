"""Postprocess only completed benchmark runs; never edits the thesis."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from skfem import MeshTri,Basis,ElementTriP2,ElementVector,ElementTriP1
from poiseuille import ROOT

def main():
 rows=[json.loads((ROOT/f'results/dfg_{i}.json').read_text()) for i in range(3)]
 with (ROOT/'results/dfg_mesh_study.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
 d=np.load(ROOT/'results/dfg_2.npz');m=MeshTri(d['points'],d['triangles']);ub=Basis(m,ElementVector(ElementTriP2()),intorder=5);pb=Basis(m,ElementTriP1(),intorder=5);sol=d['solution'];uv=ub.interpolate(sol[:ub.N]);components=ub.split(sol[:ub.N]);u=components[0][0][:m.nvertices];v=components[1][0][:m.nvertices];p=sol[ub.N:];tri=mtri.Triangulation(*m.p,m.t.T)
 fig,axs=plt.subplots(2,1,figsize=(11,4.7),sharex=True)
 for ax,z,title in zip(axs,[np.hypot(u,v),p],['Velocity magnitude','Pressure (natural outlet gauge)']):
  c=ax.tricontourf(tri,z,levels=30,cmap='viridis');fig.colorbar(c,ax=ax,shrink=.8);ax.set(aspect='equal',title=title,ylabel='y');ax.add_patch(plt.Circle((.2,.2),.05,color='white',zorder=4))
 xs=np.linspace(.00001,2.19999,260);ys=np.linspace(.00001,.40999,65);xx,yy=np.meshgrid(xs,ys);mask=(xx-.2)**2+(yy-.2)**2>.0501**2;pts=np.c_[xx[mask],yy[mask]];values=[]
 interp=ub.interpolator(sol[:ub.N])
 for b in np.array_split(pts,40):values.append(interp(b.T).T)
 values=np.concatenate(values);ug=np.ma.masked_all(xx.shape);vg=np.ma.masked_all(xx.shape);ug[mask]=values[:,0];vg[mask]=values[:,1];axs[0].streamplot(xs,ys,ug,vg,density=1.2,color='white',linewidth=.45,arrowsize=.6)
 axs[-1].set_xlabel('x');fig.tight_layout();fig.savefig(ROOT/'figures/dfg_fields.pdf');fig.savefig(ROOT/'figures/dfg_fields.png',dpi=180)
 fig,axs=plt.subplots(1,3,figsize=(11,3.3))
 for ax,key,title in zip(axs,['drag','lift','pressure_difference'],['Drag coefficient','Lift coefficient','Pressure difference']):
  ax.loglog([r['triangles'] for r in rows],[r[key+'_error_percent'] for r in rows],'o-');ax.set(xlabel='Triangles',ylabel='Relative difference (%)',title=title);ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(ROOT/'figures/dfg_convergence.pdf');fig.savefig(ROOT/'figures/dfg_convergence.png',dpi=180)
 # Conservation is an additional diagnostic, not a replacement for published outputs.
 eta,w=np.polynomial.legendre.leggauss(40);y=(eta+1)*.41/2;w=w*.41/2
 flux=[]
 for x in [.01,2.19]:flux.append(float(np.dot(w,interp(np.array([np.full(len(y),x),y]))[0])))
 (ROOT/'results/dfg_conservation.json').write_text(json.dumps(dict(section_x=[.01,2.19],flux=flux,exact_inlet_flux=.2*.41,relative_flux_difference_percent=100*abs(flux[0]-flux[1])/(.2*.41)),indent=2))
 import fitz
 with fitz.open() as bundle:
  for f in ['poiseuille','dfg_fields','dfg_convergence']:
   with fitz.open(ROOT/f'figures/{f}.pdf') as p:bundle.insert_pdf(p)
  bundle.save(ROOT/'figures/completed_benchmarks.pdf')
 print(json.dumps(rows[-1],indent=2));print('Flux',flux)
if __name__=='__main__':main()
