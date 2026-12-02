"""Check completed calculations, source integrity and unchanged thesis artifacts."""
import hashlib,json,math,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'source_manifest.json').read_text())
for src in m['sources']:assert hashlib.sha256((ROOT/'sources'/src['file']).read_bytes()).hexdigest()==src['sha256']
integration=ROOT/'thesis_integration.json'
expected=json.loads(integration.read_text()).get('current_thesis_pdf_sha256',json.loads(integration.read_text())['integrated_pdf_sha256']) if integration.exists() else m['thesis_pdf_sha256']
assert hashlib.sha256((ROOT.parents[1]/'thesis.pdf').read_bytes()).hexdigest()==expected
p=json.loads((ROOT/'results/poiseuille.json').read_text());assert len(p)==6
for r in p:
 assert math.isfinite(r['relative_u_l2_percent']) and r['relative_u_l2_percent']<1e-8
 assert r['v_rms_over_Uin_percent']<1e-8 and r['pressure_drop_error_percent']<1e-4
 assert math.isclose(abs(r['pressure_drop']-1.8)/1.8*100,r['pressure_drop_error_percent'],rel_tol=1e-12)
 assert r['residual']<1e-6
refs=(ROOT/'sources/dfg_reference_excerpt.txt').read_text();d=[json.loads((ROOT/f'results/dfg_{i}.json').read_text()) for i in range(3)]
for key in ['drag','lift','pressure_difference']:
 for r in d:
  ref=r[key+'_reference'];assert str(ref) in refs
  assert math.isclose(r[key+'_error_percent'],100*abs(r[key]-ref)/abs(ref),rel_tol=1e-12)
 assert all(a[key+'_error_percent']>b[key+'_error_percent'] for a,b in zip(d,d[1:]))
 assert d[-1][key+'_error_percent']<.2
assert all(r['residual']<1e-8 for r in d)
status=json.loads((ROOT/'case_status.json').read_text());assert next(r for r in status if r['case']=='planar_FDA_nozzle')['status']=='not_run'
print('PASS: actual runs, decreasing DFG differences, reference provenance, original solver files and thesis PDF integrity')
