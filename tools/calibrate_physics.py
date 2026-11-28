"""Fit surface examples and demonstrate synthetic parameter recovery."""
import argparse
import json
from pathlib import Path
import numpy as np
from tennisrl.physics import Ball,Atmosphere,Surface,HARD,CLAY,GRASS
from tennisrl.physics.core import bounce
from tennisrl.calibration.physics import (BounceObservation,FlightObservation,
                                           predict_flight,fit_flight,fit_surface)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements",type=Path,default=Path("examples/measurements/cross_2010_bounces.json"))
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    ball=Ball()
    data=json.loads(args.measurements.read_text())
    groups={}
    for row in data["observations"]:
        incoming=np.array([0.,0.,ball.radius,*row["incoming_velocity"],*row["incoming_spin"]])
        outgoing=np.array([0.,0.,ball.radius,*row["outgoing_velocity"],*row["outgoing_spin"]])
        groups.setdefault(row["surface"],[]).append(BounceObservation(incoming,outgoing))
    report={}
    defaults={"hard":HARD,"clay":CLAY,"grass":GRASS}
    for name,observations in groups.items():
        prior=defaults.get(name,Surface())
        # Low-friction start prevents an optimizer from beginning on a flat
        # sticking plateau where the Coulomb coefficient has no gradient.
        fitted,diag=fit_surface(observations,ball,prior._replace(friction=.25))
        cases=[]
        for obs in observations:
            pred=bounce(obs.incoming,ball,prior,np)
            fit=bounce(obs.incoming,ball,fitted,np)
            cases.append(dict(measured_speed=float(np.linalg.norm(obs.outgoing[3:6])),
                prior_speed=float(np.linalg.norm(pred[3:6])),fitted_speed=float(np.linalg.norm(fit[3:6])),
                measured_spin_rpm=float(obs.outgoing[7]*60/(2*np.pi)),
                prior_spin_rpm=float(pred[7]*60/(2*np.pi)),fitted_spin_rpm=float(fit[7]*60/(2*np.pi))))
        report[name]=dict(prior=prior._asdict(),effective_fit=fitted._asdict(),diagnostics=diag,cases=cases)
    # Known synthetic free-flight coefficients and diverse spin directions.
    truth=ball._replace(drag=.64,lift_slope=.95,spin_decay=.13)
    observations=[]
    times=np.linspace(.05,.65,14)
    for spin in ([0,220,0],[0,-190,0],[70,180,110]):
        initial=np.array([-9.,0.,1.7,24.,.7,5.,*spin])
        path=predict_flight(initial,times,truth)
        observations.append(FlightObservation(initial,times,path[:,:3],path[:,3:6],path[:,6:9]))
    fit,diag=fit_flight(observations)
    payload=dict(measurement_source=data["source"],surface_examples=report,
                 synthetic_flight=dict(truth=truth._asdict(),fit=fit._asdict(),diagnostics=diag),
                 warning="Fitted examples are in-sample spot checks. No held-out empirical validation; do not replace priors universally based on two impacts.")
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    main()
