from pathlib import Path
import json
import numpy as np
import jax
import argparse
from geometry_operator.api import FlowOperator
from geometry_operator.geometry import generate,descriptors,geometry_id
from geometry_operator.reference import build_case

jax.config.update('jax_enable_x64',True)
parser=argparse.ArgumentParser(description="Evaluate the random spline replacement with the pinned wall model.")
parser.add_argument("--source",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
root=args.output
root.mkdir(parents=True,exist_ok=True)
model=FlowOperator(args.source/'artifacts/molab/soap-warmcos50k-v1/continuation/snapshots/checkpoint_442400.npz',allow_unvalidated=True)
assert model.sha256 == "722df80b9524c2fc517a2a8d01360f2f5da62a6d895b7e090dcd0b02e13fad62"
rng=np.random.default_rng(20261130)
coeff=generate(rng,7)*.45
meta=build_case(coeff,30,root/'random-replacement-reference.npz')
with np.load(root/'random-replacement-reference.npz') as d:
 xy,w,fem=d['xy'],d['weights'],d['fields']
pred=model.evaluate(coeff,30,xy)
row=dict(case="16",hard=False)
for k,sl in [('velocity_l2',slice(0,2)),('u_l2',slice(0,1)),('v_l2',slice(1,2)),('pressure_l2',slice(2,3))]:
 row[k]=float(np.sqrt(np.sum(w[:,None]*(pred[:,sl]-fem[:,sl])**2)/np.sum(w[:,None]*fem[:,sl]**2)))
print(row,flush=True)
np.savez_compressed(root/'random-replacement-fields.npz',coeff=coeff,xy=xy,weights=w,fem=fem,pred=pred)
archive=Path(__file__).resolve().parent
report=json.loads((archive/'fem_442400.json').read_text())
cohort=json.loads((archive/'fem_cohort.json').read_text())
report['cases']=[row if r['case']=='16' else r for r in report['cases']]
cohort['cases']=[dict(case='16',title='Random spline replacement',geometry_id=geometry_id(coeff),descriptors=descriptors(coeff)) if r['case']=='16' else r for r in cohort['cases']]
hard={r['case'] for r in sorted(cohort['cases'],key=lambda r:r['descriptors']['max_curvature'],reverse=True)[:12]}
cohort['hard_cases']=sorted(hard,key=int)
cohort['selection']='Updated presentation cohort with a new random spline in slot 16; original monitoring cohort archived separately.'
for r in report['cases']:r['hard']=r['case'] in hard
for group,rs in [('all20',report['cases']),('hard12',[r for r in report['cases'] if r['hard']])]:
 report[group]={}
 for k in ('velocity_l2','u_l2','v_l2','pressure_l2'):
  vals=[r[k] for r in rs if r[k]!=None]
  report[group].update({k+'_median':float(np.median(vals)),k+'_max':max(vals),k+'_valid_count':len(vals)})
report['replacement']=dict(original_case='16',new_geometry=geometry_id(coeff),random_initialization=20261130,amplitude_factor=.45,reference=meta)
(root/'presentation-fem.json').write_text(json.dumps(report,indent=2)+'\n')
(root/'presentation-cohort.json').write_text(json.dumps(cohort,indent=2)+'\n')
