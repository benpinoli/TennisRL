"""Physics-constrained reconstruction from sparse trajectory landmarks.

Ordinary landmark-only tracking is not sufficient to identify arbitrary spin
reliably. This estimator reports observational Jacobian rank separately from
regularization and does not convert a best fit into ground-truth spin.
"""
from dataclasses import dataclass
import numpy as np
from tennisrl.physics import Ball,Atmosphere
from tennisrl.physics.core import derivative


@dataclass(frozen=True)
class SparseArc:
    hit: np.ndarray
    peak: np.ndarray | None
    net: np.ndarray | None
    bounce: np.ndarray
    flight_time: float | None=None
    spin: np.ndarray | None=None
    landmark_sigma: float=.08
    time_sigma: float=.025
    spin_sigma: float=20.


def landmarks(initial,ball=Ball(),air=Atmosphere(),max_time=6.):
    """High-accuracy free-flight event landmarks (net plane, not collision)."""
    from scipy.integrate import solve_ivp
    initial=np.asarray(initial,float)
    def apex(t,s):return s[5]
    apex.direction=-1;apex.terminal=False
    def net(t,s):return s[0]
    net.direction=0;net.terminal=False
    def ground(t,s):return s[2]-ball.radius
    ground.direction=-1;ground.terminal=True
    sol=solve_ivp(lambda t,s:derivative(s,ball,air,np),(0,max_time),initial,
                  events=[apex,net,ground],dense_output=True,max_step=.08,rtol=2e-8,atol=1e-9)
    if not sol.success:
        raise RuntimeError("failed free-flight integration")
    peak=sol.y_events[0][0] if len(sol.y_events[0]) else initial
    net_state=sol.y_events[1][0] if len(sol.y_events[1]) else sol.y[:,-1]
    bounce=sol.y_events[2][0] if len(sol.y_events[2]) else sol.y[:,-1]
    # Missing net event is flagged; fallback state keeps residual continuous
    # enough for optimizer while penalizing distance from actual net plane.
    return dict(hit=initial[:3],peak=peak[:3],net=net_state[:3],bounce=bounce[:3],
                flight_time=float(sol.t_events[2][0]) if len(sol.t_events[2]) else max_time,
                reached_ground=bool(len(sol.t_events[2])),crossed_net=bool(len(sol.t_events[1])),
                impact_state=bounce)


def reconstruct(arc,ball=Ball(),air=Atmosphere(),spin_prior_sigma=220.,max_nfev=120):
    """Estimate launch v and spin from sparse positions and optional time/spin.

    Fit with bounded velocity and angular velocity plus weak priors. Report
    data-only rank/singular values, local residual and sensitivity. Missing
    timing/spin observations remain missing, not zero-filled measurements.
    """
    from scipy.optimize import least_squares
    hit=np.asarray(arc.hit,float);bounce=np.asarray(arc.bounce,float)
    if hit.shape!=(3,) or bounce.shape!=(3,) or hit[2]<=ball.radius or arc.landmark_sigma<=0:
        raise ValueError("invalid arc landmarks")
    if not np.all(np.isfinite(hit)) or not np.all(np.isfinite(bounce)):
        raise ValueError("nonfinite landmarks")
    delta=bounce-hit
    distance=np.linalg.norm(delta[:2])
    if distance<1. or hit[0]*bounce[0]>=0:
        raise ValueError("expected a cross-net flight arc")
    direction=delta[:2]/distance
    sign=1. if direction[0]>0 else -1.
    def observed_residual(x):
        pred=landmarks(np.r_[hit,x],ball,air)
        errors=[]
        for name in ("peak","net","bounce"):
            observed=getattr(arc,name)
            if observed is not None:
                errors.extend((pred[name]-np.asarray(observed,float))/arc.landmark_sigma)
        if arc.flight_time is not None:
            errors.append((pred["flight_time"]-arc.flight_time)/arc.time_sigma)
        if arc.spin is not None:
            errors.extend((x[3:]-np.asarray(arc.spin,float))/arc.spin_sigma)
        # Missing ground/net is numerically unfavorable but not a claim of a
        # observed point. Penalties vanish for legal crossing trajectories.
        errors.append(0. if pred["crossed_net"] else 10.+abs(pred["net"][0]))
        errors.append(0. if pred["reached_ground"] else 10.+abs(pred["bounce"][2]))
        return np.asarray(errors)
    def residual(x):
        # Weak zero-centered spin prior reduces unsupported solutions, but is
        # intentionally excluded from the data-only identification score.
        return np.r_[observed_residual(x),x[3:]/spin_prior_sigma,
                     (np.linalg.norm(x[:3])-25.)/18.]
    low=np.array([1. if sign>0 else -62.,-35.,-20.,-650.,-650.,-650.])
    high=np.array([62. if sign>0 else -1.,35.,30.,650.,650.,650.])
    fits=[]
    for hs,top in [(17.,0.),(24.,180.),(31.,-100.)]:
        duration=arc.flight_time or max(.25,distance/hs*(1+.012*distance))
        vz=(bounce[2]-hit[2])/duration+.5*air.gravity*duration
        initial=np.r_[direction*hs,vz,[-direction[1]*top,direction[0]*top,0.]]
        initial=np.clip(initial,low+1e-6,high-1e-6)
        fits.append(least_squares(residual,initial,bounds=(low,high),max_nfev=max_nfev,
                                  loss="soft_l1",ftol=1e-7,xtol=1e-7))
    result=min(fits,key=lambda f:f.cost)
    data_n=len(observed_residual(result.x))
    jac=np.asarray(result.jac)[:data_n]
    # Robust loss scaling changes the numerical Jacobian; singular values
    # still flag weak directions but are not a posterior credible interval.
    singular=np.linalg.svd(jac,compute_uv=False)
    rank=int((singular>max(singular[0]*1e-5,1e-8)).sum()) if len(singular) else 0
    pred=landmarks(np.r_[hit,result.x],ball,air)
    return dict(initial_state=np.r_[hit,result.x],landmarks=pred,data_rank=rank,
                singular_values=singular,data_residual_rms=float(np.sqrt(np.mean(observed_residual(result.x)**2))),
                fitted_spin_rpm=result.x[3:]*60/(2*np.pi),
                spin_observed=arc.spin is not None,flight_time_observed=arc.flight_time is not None,
                identified=bool(rank==6 and arc.spin is not None),
                optimizer_success=bool(result.success),
                warning="Spin inferred from sparse landmarks is prior/model dependent unless independently measured.")
