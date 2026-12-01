"""Scientific summary of independently certified conditional inverse shots."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('baseline','inverse','strict','corrected','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();b=json.load(open(a.baseline));d=json.load(open(a.inverse));s=json.load(open(a.strict));c=json.load(open(a.corrected));good={r['index'] for r in c['rows'] if r['passed']};rows=[r for r in d['rows'] if r['index'] in good];sol=[r['solutions'][0] for r in rows]
    fig,ax=plt.subplots(1,3,figsize=(14,5.2));fig.subplots_adjust(left=.065,right=.98,bottom=.19,top=.82,wspace=.35);fig.suptitle('TennisRL V17 | Incoming-conditioned inverse joint impact',fontsize=16,weight='bold')
    vals=[b['any_legal'],s['certified_success'],c['certified_success']];n=d['states'];bars=ax[0].bar(np.arange(3),np.array(vals)/n*100,color=['#94a3b8','#3472b8','#14816d']);ax[0].axhline(50,ls='--',color='#b45309',label='Proposed 50% gate')
    ax[0].set(xticks=range(3),xticklabels=['V16\nfixed templates','V17\nstrict','V17\nroundoff fixed'],ylabel='Contacts with legal reply (%)',ylim=(0,100),title=f'Independent {n}-contact audit');ax[0].legend(fontsize=8);ax[0].grid(axis='y',alpha=.2)
    for bar,v in zip(bars,vals):ax[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f'{v}/{n}',ha='center',weight='bold')
    speed=np.array([np.linalg.norm(x['launch'][3:6])*2.23694 for x in sol]);rpm=np.array([np.linalg.norm(x['launch'][6:9])*60/(2*np.pi) for x in sol]);prep=np.array([x['duration'] for x in sol]);adjust=np.array([x['adjusted_face'] for x in sol])
    for flag,label,color in ((False,'Existing pose','#3472b8'),(True,'Adjusted pose','#14816d')):
        ax[1].scatter(prep[adjust==flag],speed[adjust==flag],s=25,alpha=.7,label=label,color=color)
    ax[1].set(xlabel='Witnessed preparation (s)',ylabel='Outgoing speed (mph)',title='Certified legal defensive shots');ax[1].legend(fontsize=8);ax[1].grid(alpha=.2)
    ax[2].scatter(speed,rpm,s=25,color='#14816d',alpha=.7);ax[2].set(xlabel='Outgoing speed (mph)',ylabel='Spin magnitude (RPM)',title='Spin emerges from impulse');ax[2].grid(alpha=.2)
    fig.text(.02,.025,'Enriched actual central-contact snapshots under diagnostic movement, not a full-rally return rate. Each accepted trajectory passed denser physical validation.',fontsize=9,color='#475569')
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160,bbox_inches='tight')
if __name__=='__main__':main()
