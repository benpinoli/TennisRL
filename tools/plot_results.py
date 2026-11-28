"""Generate reproducible SVG research figures from synthetic results."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("results/figures"))
    args=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"svg.fonttype":"none","font.size":10,"axes.spines.top":False,
                                "axes.spines.right":False})
    args.out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.savefig(args.out/name,bbox_inches="tight",metadata={"Date":None})
        plt.close(fig)
    path=args.results/"tournament_robust_seed19.json"
    if path.exists():
        r=json.loads(path.read_text());a=np.asarray(r["win_rate_matrix"],float)
        labels=[x.replace("_","\n") for x in r["policies"]]
        fig,ax=plt.subplots(figsize=(8,6.5))
        im=ax.imshow(a,vmin=.2,vmax=.8,cmap="RdBu")
        ax.set_xticks(range(len(labels)),labels,rotation=35,ha="right")
        ax.set_yticks(range(len(labels)),labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v=a[i,j]
                ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                        color="white" if abs(v-.5)>.19 else "#172033",fontsize=9)
        ax.set_xlabel("Opponent");ax.set_ylabel("Row policy")
        ax.set_title("Held-out synthetic cross-play: margin receiver controller")
        fig.colorbar(im,ax=ax,label="Row point-win probability",shrink=.82)
        save(fig,"crossplay.svg")
    path=args.results/"fatigue_sweep_hitter.json"
    if path.exists():
        r=json.loads(path.read_text());scenarios=r["scenarios"]
        names=list(scenarios)
        actions=["safe_center","deep_away","short_angle","slice","drop"]
        fig,ax=plt.subplots(figsize=(9,4.8))
        for name in actions:
            y=[];lo=[];hi=[]
            for q in names:
                row=next(x for x in scenarios[q]["results"] if x["action"]==name)
                y.append(row["win_probability"]);lo.append(row["confidence_95"][0]);hi.append(row["confidence_95"][1])
            y=np.asarray(y);ax.errorbar(np.arange(len(names)),y,yerr=[y-np.asarray(lo),np.asarray(hi)-y],
                                        marker="o",capsize=3,label=name.replace("_"," "))
        ax.set_xticks(range(len(names)),[x.replace("_","\n") for x in names])
        ax.set_ylim(0,1.02);ax.set_ylabel("Simulated point-win probability")
        ax.set_title("Same snapshot, different hitter fatigue dimensions")
        ax.legend(ncol=3,loc="lower center",fontsize=9);ax.grid(axis="y",alpha=.25)
        fig.text(.5,.01,"Illustrative uncalibrated model; 128 paired stochastic replicas per action/condition.",
                 ha="center",fontsize=8)
        save(fig,"fatigue.svg")
    path=args.results/"training_summary.json"
    if path.exists():
        rows=json.loads(path.read_text());fig,ax=plt.subplots(figsize=(8,4.5))
        for r in rows:
            x=np.array([w["cumulative_shots"] for w in r["windows"]])/1000
            y=[w["training_win_rate"] for w in r["windows"]]
            ax.plot(x,y,marker=".",label=r["run"])
        ax.axhline(.5,color="#7b8794",linestyle="--",linewidth=1)
        ax.set_xlabel("Cumulative attempted shots (thousands)")
        ax.set_ylabel("Mean training win rate (25-update blocks)")
        ax.set_title("Synthetic reward-only learning pilots")
        ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.text(.5,.01,"Opponents, state coverage and controller vary by run; this is not a matched test comparison.",ha="center",fontsize=8)
        save(fig,"learning.svg")
    # Controlled physical trajectories; show continuous drag and bounce.
    from tennisrl.physics import Ball,Atmosphere,Court,HARD,make_state,Event
    from tennisrl.physics import core
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(10,4))
    for rpm,label in [(-2000,"backspin"),(0,"flat"),(2000,"topspin")]:
        s=make_state([-8,0,2],[22,0,5],[0,rpm,0])
        t=0.;ts=[0.];states=[s.copy()];bounces=0
        for i in range(2000):
            s,d,event=core.step(s,1/240,Ball(),Atmosphere(),Court(),np)
            t+=d;ts.append(t);states.append(s.copy())
            if event==Event.NET:break
            if event==Event.GROUND:
                bounces+=1
                if bounces>=2:break
                s=core.bounce(s,Ball(),HARD,np);states.append(s.copy());ts.append(t)
        ar=np.asarray(states);ax.plot(ar[:,0],ar[:,2],label=f"{label} {abs(rpm)} RPM")
        ax2.plot(ts,np.linalg.norm(ar[:,3:6],axis=-1),label=label)
    for x in (-11.885,11.885):ax.axvline(x,color="gray",linestyle=":",linewidth=1)
    ax.plot([0,0],[0,.914],color="#1f2937",linewidth=2);ax.axhline(.0335,color="gray",linewidth=.6)
    ax.set_xlabel("Longitudinal court coordinate (m)");ax.set_ylabel("Ball center height (m)")
    ax.set_title("Equal launch, different angular velocity");ax.legend(fontsize=8)
    ax2.set_xlabel("Time (s)");ax2.set_ylabel("Translational speed (m/s)")
    ax2.set_title("Drag and discrete bounce speed loss");ax2.legend(fontsize=8)
    fig.text(.5,.01,"Illustrative surface and aerodynamic priors, not calibrated player measurements.",ha="center",fontsize=8)
    save(fig,"physics.svg")


if __name__=="__main__":
    main()
