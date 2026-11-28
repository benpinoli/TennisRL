"""Point-level estimators; keep paired replicas together for uncertainty."""
import numpy as np


def wilson(wins,total,z=1.959963984540054):
    if total<=0:
        return (float("nan"),float("nan"))
    p=wins/total
    denom=1+z*z/total
    center=(p+z*z/(2*total))/denom
    margin=z*np.sqrt(p*(1-p)/total+z*z/(4*total**2))/denom
    return (max(0.,float(center-margin)),min(1.,float(center+margin)))


def paired_role_score(winner_ab,winner_ba,seed=0,n_bootstrap=2000):
    """A is side 0 in AB and side 1 in BA, common initial states/keys.

    Bootstrap over independent base snapshots, resampling both roles
    together. Unresolved points excluded from rate, but always reported.
    """
    ab=np.asarray(winner_ab)
    ba=np.asarray(winner_ba)
    if ab.shape!=ba.shape or ab.ndim!=1 or not len(ab):
        raise ValueError("paired role winner vectors must be nonempty and same shape")
    wins=(ab==0).astype(int)+(ba==1).astype(int)
    decided=(ab>=0).astype(int)+(ba>=0).astype(int)
    total=int(decided.sum())
    valid=total>0
    rate=float(wins.sum()/total) if valid else None
    if not valid:
        ci=[None,None]
    else:
        rng=np.random.default_rng(seed)
        draw=rng.integers(0,len(ab),(n_bootstrap,len(ab)))
        den=decided[draw].sum(axis=1)
        numer=wins[draw].sum(axis=1)
        samples=numer[den>0]/den[den>0]
        ci=np.quantile(samples,[.025,.975]).tolist()
    return dict(win_rate=rate,confidence_95=ci,wins=int(wins.sum()),decided=total,
                total=2*len(ab),unresolved=int(2*len(ab)-total),
                win_as_side0=float((ab==0).sum()/max(1,(ab>=0).sum())),
                win_as_side1=float((ba==1).sum()/max(1,(ba>=0).sum())))


def paired_action_difference(winners_a,winners_b,hitter,seed=0,n_bootstrap=2000):
    """Paired probability difference using only jointly decided replicas."""
    a,b=np.asarray(winners_a),np.asarray(winners_b)
    if a.shape!=b.shape or a.ndim!=1:
        raise ValueError("replica shape mismatch")
    valid=(a>=0)&(b>=0)
    diff=(a[valid]==hitter).astype(float)-(b[valid]==hitter).astype(float)
    if not len(diff):
        return dict(difference=None,ci95=[None,None],jointly_decided=0)
    rng=np.random.default_rng(seed)
    draws=diff[rng.integers(0,len(diff),(n_bootstrap,len(diff)))].mean(axis=1)
    return dict(difference=float(diff.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),
                jointly_decided=len(diff))


def calibration_metrics(probabilities,outcomes,bins=10):
    """Binary point-win probability diagnostics on held-out outcomes."""
    p=np.asarray(probabilities,float);y=np.asarray(outcomes,float)
    if p.shape!=y.shape or p.ndim!=1 or not len(p) or not np.all(np.isfinite(p)) or not np.all(np.isin(y,[0,1])):
        raise ValueError("aligned finite probabilities and binary outcomes required")
    p=np.clip(p,0,1)
    q=np.clip(p,1e-7,1-1e-7)
    brier=float(np.mean((p-y)**2))
    log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)))
    edges=np.linspace(0,1,bins+1);groups=[];ece=0.
    indices=np.minimum(bins-1,np.searchsorted(edges,p,side="right")-1)
    for i in range(bins):
        selected=indices==i;n=int(selected.sum())
        if n:
            pred=float(p[selected].mean());actual=float(y[selected].mean())
            ece+=n/len(p)*abs(pred-actual)
            groups.append(dict(lower=float(edges[i]),upper=float(edges[i+1]),count=n,
                               prediction=pred,observed=actual))
    base=float(y.mean())
    return dict(brier=brier,log_loss=log_loss,calibration_error=float(ece),count=len(p),
                observed_win_rate=base,mean_prediction=float(p.mean()),
                brier_constant_half=float(np.mean((.5-y)**2)),
                brier_oracle_marginal=float(np.mean((base-y)**2)),bins=groups)
