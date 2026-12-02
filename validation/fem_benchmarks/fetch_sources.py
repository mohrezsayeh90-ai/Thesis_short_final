"""Fetch requested public sources after the environment permits their domains."""
import datetime,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
URLS={'poiseuille':'https://pmc.ncbi.nlm.nih.gov/articles/PMC11544043/','nozzle':'https://www.mdpi.com/2311-5521/6/1/4','dfg':'https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html'}
rows=[]
for name,url in URLS.items():
 row=dict(source=name,url=url,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 try:
  request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
  with urllib.request.urlopen(request,timeout=25) as resp:
   data=resp.read();(ROOT/'sources'/f'{name}.html').write_bytes(data);row.update(status='retrieved',bytes=len(data),resolved_url=resp.url)
 except Exception as exc:row.update(status='not_retrieved',error=str(exc))
 rows.append(row);print(name,row['status'],row.get('error',''))
(ROOT/'external_source_access.json').write_text(json.dumps(rows,indent=2))
