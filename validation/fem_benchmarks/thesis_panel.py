"""Compact figure for the thesis, using only saved completed benchmark runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
z=np.load(ROOT/'results/poiseuille_fields.npz');x=np.unique(z['xy'][:,0]);y=np.unique(z['xy'][:,1]);d=[json.loads((ROOT/f'results/dfg_{i}.json').read_text()) for i in range(3)]
fig,ax=plt.subplots(1,3,figsize=(9,2.7));ys=np.linspace(0,1,100)
ax[0].plot(6*ys*(1-ys),ys,'k-',label='Exact')
for model,style in [('inlet','--'),('wall',':')]:
 f=z[f'{model}_80'].reshape(len(y),len(x),3);ax[0].plot(f[:,len(x)//2,0],y,style,label=model+' FEM');ax[1].plot(x,f[len(y)//2,:,2],style,label=model+' FEM')
ax[1].plot(x,12/30*(5-x),'k-',label='Exact')
for key,label,marker in [('drag','Drag','o'),('lift','Lift','s'),('pressure_difference','Pressure difference','^')]:ax[2].loglog([r['triangles'] for r in d],[r[key+'_error_percent'] for r in d],marker+'-',label=label)
ax[0].set(xlabel='u / Umean',ylabel='y / H',title='(a) Poiseuille velocity');ax[1].set(xlabel='x / H',ylabel='p / (rho Umean^2)',title='(b) Poiseuille pressure');ax[2].set(xlabel='Number of triangles',ylabel='Relative difference (%)',title='(c) DFG mesh study')
for a in ax:a.legend(fontsize=7);a.grid(alpha=.2)
fig.tight_layout();fig.savefig(ROOT/'figures/thesis_validation_panel.pdf');fig.savefig(ROOT/'figures/thesis_validation_panel.png',dpi=180)
