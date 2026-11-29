"""Render the key preregistered mechanics and planner results."""
import argparse,json,gzip
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('results/hypotheses'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=a.data
 def read(name):
  p=d/(name+'.json');return json.loads(p.read_text() if p.exists() else gzip.decompress((d/(name+'.json.gz')).read_bytes()))
 baseline=read('v5')['mechanics'];height=read('height_only')['mechanics'];planner=[read('planner'),read('planner_replication')]
 plt.style.use('seaborn-v0_8-whitegrid');fig,axes=plt.subplots(2,2,figsize=(11,7.5));colors=['#176e96','#d08634'];t=[.25,.45,.65]
 for k,name in [(0,'Forehand drive'),(2,'Slice')]:
  rows=[next(r for r in baseline if r['height']==.62 and r['prep']==ti and r['noise']==1 and r['pace']==.95 and r['kind']==k and r['hand']==0) for ti in t]
  axes[0,0].plot(t,[100*r['legal']/r['n'] for r in rows],marker='o',linewidth=2.5,label=name,color=colors[k//2]);axes[0,1].plot(t,[r['mean_legal_mph'] if r['mean_legal_mph'] is not None else np.nan for r in rows],marker='o',linewidth=2.5,label=name,color=colors[k//2])
 axes[0,0].set(title='H1a · preparation changes legal execution',ylabel='Legal shots / attempts (%)',xlabel='Available preparation (s)',ylim=(-3,105));axes[0,0].legend(loc='lower right');axes[0,1].set(title='H1 · speed when a shot is legal',ylabel='Mean launch speed (mph)',xlabel='Available preparation (s)',ylim=(0,95));axes[0,1].axhspan(70,85,color='#9cddca',alpha=.22,label='70–85 mph target');axes[0,1].legend(loc='lower right',fontsize=9)
 labels=['Seed 36119','Seed 73119'];x=np.arange(2);w=.32
 for j,field in enumerate(['drive_ready_return','return']):
  ax=axes[1,j];old=[100*r[field]['original'] for r in planner];new=[100*r[field]['flexibility'] for r in planner];ax.bar(x-w/2,old,w,label='v5-style margin',color='#9cafba');ax.bar(x+w/2,new,w,label='Action flexibility',color=colors[0]);ax.set_xticks(x,labels);ax.set_ylim(0,105);ax.set_ylabel('Fraction of identical launched shots (%)');ax.set_title('H1b · drive-ready return opportunity' if j==0 else 'H1b · all successful returns');ax.legend(loc='upper left',fontsize=9)
  for i,(o,n) in enumerate(zip(old,new)):ax.text(i+w/2,n+2,f'{n:.1f}%',ha='center',fontsize=9,fontweight='bold');ax.text(i-w/2,o+2,f'{o:.1f}%',ha='center',fontsize=9,color='#465867')
 fig.suptitle('TennisRL: controlled evidence for the preparation and positioning bottleneck',fontsize=15,fontweight='bold',y=.98);fig.text(.5,.014,'Synthetic matched states, full execution noise. E1: 96 per cell; E5: 487 matched launches per seed. No reward modification.',ha='center',fontsize=9,color='#4a5761');fig.tight_layout(rect=[0,.045,1,.945]);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
