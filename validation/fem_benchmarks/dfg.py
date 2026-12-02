"""Independent DFG 2D-1 geometry adapter using the thesis weak forms."""
import argparse,csv,json,time,sys
from pathlib import Path
import gmsh,numpy as np
from scipy.sparse import bmat,csr_matrix
from skfem import MeshTri,Basis,ElementVector,ElementTriP2,ElementTriP1,asm,solve,condense
from poiseuille import load,ROOT
fem=load('thesis_inlet_weakforms',ROOT/'sources/inlet_fem.py')
REFERENCE={'drag':5.57953523384,'lift':0.010618948146,'pressure_difference':0.11752016697}

def mesh_for(level):
 h=[.055,.035,.022][level];n=[48,96,192][level]
 gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);g=gmsh.model.geo
 pts=[g.addPoint(x,y,0,h) for x,y in [(0,0),(2.2,0),(2.2,.41),(0,.41)]]
 edges=[g.addLine(pts[i],pts[(i+1)%4]) for i in range(4)]
 center=g.addPoint(.2,.2,0,h);circle=[g.addPoint(.2+.05*np.cos(a),.2+.05*np.sin(a),0,h/3) for a in np.arange(4)*np.pi/2]
 arcs=[g.addCircleArc(circle[i],center,circle[(i+1)%4]) for i in range(4)]
 outer=g.addCurveLoop(edges);hole=g.addCurveLoop(arcs);g.addPlaneSurface([outer,hole]);g.synchronize()
 for a in arcs:gmsh.model.mesh.setTransfiniteCurve(a,n//4+1)
 gmsh.option.setNumber('Mesh.Algorithm',6);gmsh.model.mesh.generate(2)
 gmsh.write(str(ROOT/f'results/dfg_mesh_{level}.msh'))
 mesh_file=ROOT/f'results/dfg_mesh_{level}.msh';mesh_file.write_text('\n'.join(line.rstrip() for line in mesh_file.read_text().splitlines())+'\n')
 tags,coords,_=gmsh.model.mesh.getNodes();coords=np.array(coords).reshape(-1,3)[:,:2];lookup={int(tag):i for i,tag in enumerate(tags)}
 _,conn=gmsh.model.mesh.getElementsByType(2);t=np.array([lookup[int(k)] for k in conn]).reshape(-1,3).T
 gmsh.finalize();m=MeshTri(coords.T,t).remove_unused_nodes()
 boundaries=m.boundary_facets();mid=m.p[:,m.facets[:,boundaries]].mean(axis=1)
 masks=dict(inlet=np.isclose(mid[0],0),outlet=np.isclose(mid[0],2.2),walls=np.isclose(mid[1],0)|np.isclose(mid[1],.41))
 masks['cylinder']=~(masks['inlet']|masks['outlet']|masks['walls'])
 return m.with_boundaries({k:boundaries[v] for k,v in masks.items()})

def run(level):
 t0=time.monotonic();mesh=mesh_for(level);ub=Basis(mesh,ElementVector(ElementTriP2()),intorder=5);pb=Basis(mesh,ElementTriP1(),intorder=5)
 a=asm(fem.diffusion,ub)*.001;b=asm(fem.divergence,ub,pb);zero=csr_matrix((pb.N,pb.N));fixed=ub.get_dofs(['walls','cylinder','inlet']).all();bc=np.zeros(ub.N+pb.N)
 ids=ub.get_dofs('inlet').all(['u^1']);y=ub.doflocs[1,ids];bc[ids]=4*.3*y*(.41-y)/.41**2
 mat=lambda c:bmat([[a+c,b.T],[b,zero]],format='csr')
 solution=solve(*condense(mat(0*a),np.zeros_like(bc),x=bc,D=fixed));free=np.setdiff1d(np.arange(len(bc)),fixed)
 for i in range(140):
  c=asm(fem.convection,ub,wind=ub.interpolate(solution[:ub.N]));candidate=solve(*condense(mat(c),np.zeros_like(bc),x=bc,D=fixed));delta=np.linalg.norm(candidate-solution)/np.linalg.norm(candidate);solution=.8*candidate+.2*solution;solution[fixed]=bc[fixed]
  if delta<2e-10:break
 else:raise RuntimeError('DFG Picard failed')
 c=asm(fem.convection,ub,wind=ub.interpolate(solution[:ub.N]));r=mat(c)@solution;res=np.linalg.norm(r[free]);assert res<1e-8
 force=[]
 for component in ['u^1','u^2']:force.append(-float(r[ub.get_dofs('cylinder').all([component])].sum()))
 # C=2 F/(rho Umean^2 D), rho=1, Umean=.2, D=.1.
 cd,cl=np.array(force)*2/(.2**2*.1)
 points=np.array([[.15-1e-10,.2],[.25+1e-10,.2]]);p=pb.interpolator(solution[ub.N:])(points.T);dp=p[0]-p[1]
 row=dict(level=level,triangles=int(mesh.nelements),velocity_dofs=int(ub.N),pressure_dofs=int(pb.N),cylinder_segments=[48,96,192][level],iterations=i+1,residual=float(res),drag=float(cd),lift=float(cl),pressure_difference=float(dp),seconds=time.monotonic()-t0)
 for key,ref in REFERENCE.items():row[key+'_reference']=ref;row[key+'_error_percent']=100*abs(row[key]-ref)/abs(ref)
 np.savez_compressed(ROOT/f'results/dfg_{level}.npz',points=mesh.p,triangles=mesh.t,solution=solution)
 print(json.dumps(row),flush=True);return row

def main():
 p=argparse.ArgumentParser();p.add_argument('--level',type=int,required=True);args=p.parse_args();row=run(args.level);(ROOT/f'results/dfg_{args.level}.json').write_text(json.dumps(row,indent=2))
if __name__=='__main__':main()
