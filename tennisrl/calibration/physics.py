"""Fit flight and bounce coefficients from independently measured data.

SciPy is optional. Fitting does not establish model validity; held-out
measurements and parameter identifiability diagnostics are essential.
"""
from dataclasses import dataclass
import numpy as np
from tennisrl.physics import Ball, Atmosphere, Surface
from tennisrl.physics.core import derivative,bounce


@dataclass(frozen=True)
class FlightObservation:
    initial: np.ndarray         # measured 9-vector (SI)
    times: np.ndarray           # seconds since initial
    positions: np.ndarray       # (T,3)
    velocities: np.ndarray | None = None
    angular_velocities: np.ndarray | None = None
    position_sigma: float = .03
    velocity_sigma: float = .20
    spin_sigma: float = 8.
    air: Atmosphere = Atmosphere()


@dataclass(frozen=True)
class BounceObservation:
    incoming: np.ndarray
    outgoing: np.ndarray
    velocity_sigma: float = .20
    spin_sigma: float = 8.


def _diagnostics(result):
    jac=np.asarray(result.jac)
    _,s,_=np.linalg.svd(jac,full_matrices=False)
    tol=max(jac.shape)*np.finfo(float).eps*(s[0] if len(s) else 1.)
    rank=int((s>tol).sum())
    p=jac.shape[1]
    condition=float(s[0]/s[-1]) if len(s) and s[-1]>tol else None
    # Local linearized estimate only, not a posterior. Do not return misleading
    # finite uncertainties for rank-deficient or exactly determined models.
    cov=None
    dof=jac.shape[0]-p
    if rank==p and dof>0:
        cov=(np.linalg.pinv(jac.T@jac)*np.sum(result.fun**2)/dof).tolist()
    return dict(success=bool(result.success),cost=float(result.cost),rank=rank,
                n_parameters=p,n_residuals=jac.shape[0],condition_number=condition,
                linearized_covariance=cov,at_bound=np.asarray(result.active_mask).tolist(),
                residual_rms=float(np.sqrt(np.mean(result.fun**2))),
                message=str(result.message))


def predict_flight(initial,times,ball=Ball(),air=Atmosphere()):
    """Independent high-accuracy adaptive free-flight numerical solution."""
    from scipy.integrate import solve_ivp
    initial=np.asarray(initial,float)
    times=np.asarray(times,float)
    if initial.shape!=(9,) or not np.all(np.isfinite(initial)):
        raise ValueError("initial state must be a finite 9-vector")
    if times.ndim!=1 or not len(times) or times[0]<0 or not np.all(np.diff(times)>0):
        raise ValueError("times must be strictly increasing and nonnegative")
    if times[-1]==0:
        return initial[None]
    sol=solve_ivp(lambda t,s:derivative(s,ball,air,np),(0.,times[-1]),initial,
                  t_eval=times,method="DOP853",rtol=1e-9,atol=1e-11)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def fit_flight(observations,initial_ball=Ball(),fit_spin_decay=True,loss="soft_l1"):
    """Estimate drag/lift slope and optionally spin decay.

    Initial states, ball radius/mass and lift saturation are held fixed.
    Spin decay is poorly identified from position-only data in many cases;
    report rank/condition and collect spin measurements before trusting it.
    """
    from scipy.optimize import least_squares
    observations=list(observations)
    if not observations:
        raise ValueError("at least one trajectory required")
    for obs in observations:
        n=len(obs.times)
        if np.shape(obs.positions)!=(n,3) or obs.position_sigma<=0:
            raise ValueError("invalid position observations")
        if obs.velocities is not None and (np.shape(obs.velocities)!=(n,3) or obs.velocity_sigma<=0):
            raise ValueError("invalid velocity observations")
        if obs.angular_velocities is not None and (np.shape(obs.angular_velocities)!=(n,3) or obs.spin_sigma<=0):
            raise ValueError("invalid spin observations")
    def params(x):
        return initial_ball._replace(drag=x[0],lift_slope=x[1],
                                     spin_decay=x[2] if fit_spin_decay else initial_ball.spin_decay)
    def residual(x):
        ball=params(x);errors=[]
        for obs in observations:
            p=predict_flight(obs.initial,obs.times,ball,obs.air)
            errors.append(((p[:,:3]-obs.positions)/obs.position_sigma).ravel())
            if obs.velocities is not None:
                errors.append(((p[:,3:6]-obs.velocities)/obs.velocity_sigma).ravel())
            if obs.angular_velocities is not None:
                errors.append(((p[:,6:9]-obs.angular_velocities)/obs.spin_sigma).ravel())
        return np.concatenate(errors)
    x0=[initial_ball.drag,initial_ball.lift_slope]
    lo=[.1,.01];hi=[1.5,2.5]
    if fit_spin_decay:
        x0.append(initial_ball.spin_decay);lo.append(0.);hi.append(1.5)
    result=least_squares(residual,x0,bounds=(lo,hi),loss=loss,max_nfev=300)
    diag=_diagnostics(result)
    diag["independent_trajectories"]=len(observations)
    return params(result.x),diag


def fit_surface(observations,ball=Ball(),initial_surface=Surface(),loss="soft_l1"):
    """Fit effective rigid-impulse parameters to paired velocity/spin states.

    In a sticking-only sample, friction can be unidentifiable. Measured
    ball/contact effects are more complex than this model; fitted friction
    and retention are effective coefficients, not necessarily tribological
    material constants.
    """
    from scipy.optimize import least_squares
    observations=list(observations)
    if not observations:
        raise ValueError("at least one bounce required")
    for o in observations:
        if np.shape(o.incoming)!=(9,) or np.shape(o.outgoing)!=(9,) or o.incoming[5]>=0 or o.outgoing[5]<0:
            raise ValueError("invalid incoming/outgoing bounce states")
        if o.velocity_sigma<=0 or o.spin_sigma<=0:
            raise ValueError("uncertainties must be positive")
    def residual(x):
        surface=Surface(*x);errors=[]
        for o in observations:
            predicted=bounce(np.asarray(o.incoming,float),ball,surface,np)
            errors.append((predicted[3:6]-o.outgoing[3:6])/o.velocity_sigma)
            errors.append((predicted[6:9]-o.outgoing[6:9])/o.spin_sigma)
        return np.concatenate(errors)
    # Coulomb clipping creates flat sticking regions. Start in several
    # friction regimes so a local plateau cannot hide a better sliding fit.
    starts=[initial_surface.friction,.12,.25,.45,.6,.8,1.1]
    results=[least_squares(residual,np.asarray(initial_surface._replace(friction=mu),float),
                           bounds=([0.,0.,0.],[1.,1.5,1.]),loss=loss,max_nfev=300)
             for mu in starts]
    result=min(results,key=lambda x:x.cost)
    diag=_diagnostics(result)
    diag["independent_impacts"]=len(observations)
    if len(observations)<4:
        diag["linearized_covariance"]=None
        diag["uncertainty_note"]="Too few independent impacts for meaningful parameter uncertainty."
    return Surface(*result.x),diag
