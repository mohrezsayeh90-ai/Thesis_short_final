"""Draw the actual 25-feature, five-readout trajectory model (125 weights)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figs/review_01_15'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.size':14,'pdf.fonttype':42})
 fig,ax=plt.subplots(figsize=(13,7.3))
 ax.set(xlim=(-.5,13.2),ylim=(-3.8,4.6));ax.axis('off')
 blue='#245c79';light='#e9f1f6';gray='#526578'
 def box(x,y,w,h,text,fs=14):
  ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.12',fc=light,ec=blue,lw=.9))
  ax.text(x,y,text,ha='center',va='center',fontsize=fs)
 def arrow(p,q,style='-'):
  ax.add_patch(FancyArrowPatch(p,q,arrowstyle='->',mutation_scale=12,lw=1,color=blue,connectionstyle=style if style!='-' else 'arc3'))
 box(.65,.2,1.3,.7,r'Time $t^*$')
 box(2.4,.2,1.5,1.15,'Time basis\nand QR')
 arrow((1.42,.2),(1.54,.2))
 features=np.linspace(-2.6,2.6,25)
 outputs=np.linspace(2.2,-2.2,5)
 for y in features:
  for z in outputs:ax.plot([4.3,7],[y,z],color=blue,alpha=.16,lw=.5,zorder=1)
 for j,y in enumerate(features):ax.add_patch(Circle((4.3,y),.072,fc=light,ec=blue,lw=.7,zorder=3))
 for name,y in zip('ABCDE',outputs,strict=True):
  ax.add_patch(Circle((7,y),.21,fc='white',ec=blue,lw=1.1,zorder=3))
  ax.text(7,y,name,ha='center',va='center',fontsize=16)
 ax.text(4.3,3.2,'25 fixed features\nChebyshev degree 24',ha='center',va='bottom')
 ax.text(7,3.2,'5 linear readouts\nNo bias',ha='center',va='bottom')
 arrow((3.27,.2),(4.13,.2))
 box(2.4,-3.3,3.9,.55,r'Initial state: $\mathbf{q}_0^*,\ \mathbf{v}_0^*$')
 box(9.8,.2,2.1,1.95,'Fixed output map\n'+r'$b_x, b_y$'+'\nRelease features\n'+r'$z,w,u_0^*$',fs=14)
 for y in outputs:arrow((7.25,y),(8.64,.2+.24*y))
 ax.annotate('',xy=(9.8,-.9),xytext=(4.5,-3.3),arrowprops=dict(arrowstyle='->',color=blue,lw=1,connectionstyle='angle,angleA=0,angleB=-90,rad=12'))
 box(12,.2,1.5,1.3,'Position\n'+r'$\widehat{x}^*,\widehat{y}^*$'+'\nExact ICs',fs=14)
 arrow((10.98,.2),(11.11,.2))
 ax.text(6,-2.75,r'$\widehat{\mathbf{q}}^*=\mathbf{q}_0^*+t^*\mathbf{v}_0^*+\frac{(t^*)^2}{t^*+\sigma}\,\mathbf{b}(t^*)$',ha='left',va='top',fontsize=16)
 ax.text(6,4.23,'Trainable parameters: 25 × 5 = 125',ha='center',va='center',fontsize=16,color=blue)
 fig.tight_layout(pad=.5)
 fig.savefig(OUT/'trajectory_architecture.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
 fig.savefig(OUT/'trajectory_architecture.png',bbox_inches='tight',dpi=180)
 plt.close(fig)
if __name__=='__main__':main()
