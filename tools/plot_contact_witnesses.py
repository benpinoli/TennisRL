"""Static scientific plot of attempted/accepted patches and direct outcomes."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.load(open(a.library));audit=json.load(open(a.audit));assert audit['complete'];rows=d['rows'];imp=audit['rows']
    # Normalize to reference height to display aggregate candidate grid.
    fig,axes=plt.subplots(1,3,figsize=(13,5.15));fig.subplots_adjust(left=.07,right=.98,bottom=.19,top=.83,wspace=.36)
    fig.suptitle('V15 | Reachable contact is not the same as a playable return',fontsize=15,weight='bold')
    for ax,x in zip(axes[:2],(.65,.82)):
        # For each cell show number of profiles with surviving witnesses.
        ax.set_title(f'{x:.2f} m ahead (scaled by height)')
        for y in (0.,-.25,-.45):
            for z in (.65,1.,1.35):
                cand=[r for r in rows if np.allclose(np.asarray(r['requested_contact'])*1.83/d['signatures'][r['profile']][0],[x,y,z],atol=.001)]
                n=len({r['profile'] for r in cand if r['passed']});ax.scatter(y,z,s=400,c=[plt.cm.viridis(n/8)],edgecolor='black')
                ax.text(y,z,str(n),ha='center',va='center',color='white' if n<5 else 'black',weight='bold')
        ax.axvline(0,ls='--',color='gray',lw=1);ax.set(xlim=(-.60,.15),ylim=(.45,1.55),xlabel='Lateral offset (m) — dominant side',ylabel='Ball height (m)');ax.grid(alpha=.23);ax.set_aspect('equal')
    ax=axes[2];depths=sorted({r['depth_m'] for r in imp});width=.32;pos=np.arange(len(depths))
    totals=[sum(r['depth_m']==x for r in imp) for x in depths]
    launch=[sum(r['depth_m']==x and r['launched'] for r in imp) for x in depths];legal=[sum(r['depth_m']==x and r.get('legal_landing',False) for r in imp) for x in depths]
    ax.bar(pos-width/2,np.array(launch)/totals*100,width,label='Ball launched',color='#94a3b8')
    ax.bar(pos+width/2,np.array(legal)/totals*100,width,label='Legal landing',color='#14816d')
    for i,n in enumerate(legal):ax.text(i+width/2,100*n/totals[i]+1,f'{n}/{totals[i]}',ha='center',fontsize=9)
    ax.set(xticks=pos,xticklabels=[f'{x:g} m' for x in depths],xlabel='Player depth from net',ylabel='% of exact-center scenarios',title='Direct impact tests');ax.legend(loc='upper right',fontsize=9);ax.set_ylim(0,100);ax.grid(axis='y',alpha=.25)
    fig.text(.02,.025,'Left: numbers are synthetic body profiles with ≥1 surviving motion (out of 8). Right: direct stationary, noiseless tests; not match probabilities.',fontsize=9,color='#475569')
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160,bbox_inches='tight')
if __name__=='__main__':main()
