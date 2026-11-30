"""Scientific summary of V16 timed witnesses and controlled planner audits."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','lateral','forecasts','priority','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();d=json.load(open(a.library));lat=json.load(open(a.lateral));f=json.load(open(a.forecasts));pr=json.load(open(a.priority))
    fig,ax=plt.subplots(1,3,figsize=(15,5.4));fig.subplots_adjust(left=.065,right=.98,bottom=.20,top=.82,wspace=.35);fig.suptitle('TennisRL V16 | Mechanically feasible preparation, not a fixed stroke clock',fontsize=16,weight='bold')
    rng=np.random.default_rng(8)
    for i,k in enumerate(('cut','sweep')):
        s=[r for r in d['rows'] if r['kind']==k];times=[min([p['window'] for p in r['prep_alternatives']] or [.58]) for r in s];ax[0].scatter(i+rng.uniform(-.16,.16,len(times)),times,alpha=.55,s=20,label=k);ax[0].plot([i-.2,i+.2],[np.median(times)]*2,c='black',lw=3)
    ax[0].axhline(.58,ls='--',color='#b91c1c',label='Old 0.58 s');ax[0].set(xticks=[0,1],xticklabels=['Cut / block-like','Compact sweep'],ylabel='Fastest witnessed duration (s)',title='Same V15 contact endpoints',ylim=(.1,.9));ax[0].legend(loc='upper right',fontsize=8);ax[0].grid(axis='y',alpha=.2)
    for label,color,dx in [('block','#147d71',-.06),('sweep','#345dbb',.05),('fast_sweep','#d97706',.11)]:
        rr=[r for r in lat['rows'] if r['passed'] and r['label']==label]
        if rr:
            x=np.array([r['requested_contact'][2]*1.83/lat['signatures'][r['profile']][0] for r in rr]);y=[r['window'] for r in rr];ax[1].scatter(x+dx+rng.uniform(-.015,.015,len(x)),y,s=20,alpha=.65,label=label.replace('_',' '),color=color)
    ax[1].axhline(.58,ls='--',color='#b91c1c');ax[1].set(xticks=[.65,1,1.35],xlabel='Ball height scaled to 1.83 m player',ylabel='Witnessed duration (s)',title='Common ready pose, new contacts',ylim=(.1,.9));ax[1].legend(fontsize=8);ax[1].grid(axis='y',alpha=.2)
    fields=['mapped_timed_possible','mapped_plans','mapped_contacts','mapped_reply_launches','mapped_legal_reply_landings'];labels=['Forecast\nfeasible','Planned','Actual\ncontact','Reply\nlaunch','Legal\nlanding'];x=np.arange(len(fields));control=[sum(r['control'][k] for r in pr['rows']) for k in fields];priority=[sum(r['priority'][k] for r in pr['rows']) for k in fields];ax[2].bar(x-.18,control,.36,color='#94a3b8',label='Normal ranking');ax[2].bar(x+.18,priority,.36,color='#147d71',label='Diagnostic priority');ax[2].set(xticks=x,xticklabels=labels,ylabel='Count (525 first launches)',title='Central contact pipeline');ax[2].legend(fontsize=8);ax[2].grid(axis='y',alpha=.2)
    for i,n in enumerate(priority):ax[2].text(i+.18,n+2,str(n),ha='center',fontsize=9)
    fig.text(.02,.03,'Times are feasible upper bounds on a sampled synthetic model, not professional athlete measurements. Diagnostic priority is not proposed for training.',fontsize=9,color='#475569')
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160,bbox_inches='tight')
if __name__=='__main__':main()
