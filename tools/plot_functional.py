"""V18 functional region cross-sections and controlled shot behavior."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from tennisrl.env.state import World
from tennisrl.players.profiles import default_profile
from tennisrl.players import functional,strike_zone

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--grid',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.load(open(a.grid));pr=default_profile();b=pr.body;fat=np.zeros(4);x=np.linspace(0,1.05,200);y=np.linspace(-1.6,1.6,250);X,Y=np.meshgrid(x,y)
    fig,axs=plt.subplots(2,3,figsize=(13.8,8.5));fig.subplots_adjust(left=.07,right=.98,bottom=.12,top=.86,hspace=.48,wspace=.37);fig.suptitle('TennisRL V18 | Continuous functional contact field',fontsize=16,weight='bold')
    for ax,z in zip(axs[0],[.45,1.1,1.9]):
        o,w,dep,ok,k=functional.regions(z,b,fat,1,0,1,np,pr.fatigue,.0335,True);old,ow,*_=strike_zone.options(z,b,fat,1,0,1,np,pr.fatigue,.0335);r=np.tile(old[:,0]**2+np.maximum(abs(old[:,1])+ow/2-b.shoulder_width/2,0.)**2,2)
        m=np.zeros(X.shape,int)
        for i in np.flatnonzero(ok):
            hit=(abs(X-o[i,0])<=dep[i]/2)&(abs(Y-o[i,1])<=w[i]/2)&(X*X+np.maximum(abs(Y)-b.shoulder_width/2,0.)**2<=r[i])
            bit=1 if k[i] in (0,1) else 2 if k[i]==2 else 4;m|=hit*bit
        ax.contourf(Y,X,(m&2)>0,levels=[.5,1.5],colors=['#e3aa55'],alpha=.6);ax.contourf(Y,X,(m&1)>0,levels=[.5,1.5],colors=['#298f75'],alpha=.6)
        ax.contourf(Y,X,(m&4)>0,levels=[.5,1.5],colors=['#8b67b5'],alpha=.5)
        ax.scatter([0],[0],s=80,color='#40566b');ax.set(xlim=(-1.6,1.6),ylim=(0,1.05),xlabel='Lateral offset (m)',ylabel='Ahead of player (m)',title=f'Ball height {z:g} m');ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.legend(handles=[Patch(color='#298f75',label='Drive'),Patch(color='#e3aa55',label='Slice/compact'),Patch(color='#8b67b5',label='Overhead'),Patch(color='#40566b',label='Player center')],loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,frameon=False)
    rows=d['rows'];labels=[r['label'].replace('comfortable ','').replace('center volley short window','Volley').replace('spin request','high spin') for r in rows];v=[r['results']['0.0']['speed_mean_mph'] or 0 for r in rows];spin=[r['results']['0.0']['spin_mean_rpm'] or 0 for r in rows]
    for ax,num,col,title in [(axs[1,0],v,'#258b75','Noiseless outgoing speed (mph)'),(axs[1,1],spin,'#365fb5','Noiseless spin magnitude (RPM)'),(axs[1,2],[r['results']['1.0']['landing_xy_std'][1] if r['results']['1.0']['landing_xy_std'] else 0 for r in rows],'#d18b2e','Stochastic lateral landing SD (m)')]:
        q=np.arange(len(rows));ax.barh(q,num,color=col);ax.set(yticks=q,yticklabels=labels if ax is axs[1,0] else ['']*len(q),title=title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.text(.025,.025,'Synthetic priors, not measured player data. Regions are continuous in 3D; quality, timing, fatigue and passive impact limit actual outputs. 256 noisy shots per controlled case.',fontsize=9,color='#475569')
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160,bbox_inches='tight')
if __name__=='__main__':main()
