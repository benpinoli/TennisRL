"""Reconstruct launch from an authorized SI landmark JSON or synthetic demo."""
import argparse
import json
from pathlib import Path
import numpy as np
from tennisrl.calibration.sparse_arc import SparseArc,landmarks,reconstruct


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arc",type=Path,help="JSON hit/peak/net/bounce, optional flight_time and spin rad/s")
    p.add_argument("--out",type=Path)
    p.add_argument("--landmarks-only",action="store_true")
    args=p.parse_args()
    truth=None
    if args.arc:
        raw=json.loads(args.arc.read_text())
        arc=SparseArc(np.asarray(raw["hit"]),np.asarray(raw["peak"]) if raw.get("peak") is not None else None,
                      np.asarray(raw["net"]) if raw.get("net") is not None else None,np.asarray(raw["bounce"]),
                      raw.get("flight_time"),np.asarray(raw["spin"]) if raw.get("spin") is not None else None)
    else:
        truth=np.array([-9.,.3,1.4,23.,-1.2,5.2,15.,210.,65.])
        obs=landmarks(truth)
        arc=SparseArc(obs["hit"],obs["peak"],obs["net"],obs["bounce"],
                      None if args.landmarks_only else obs["flight_time"],
                      None if args.landmarks_only else truth[6:])
    fit=reconstruct(arc)
    payload=dict(observations=arc.__dict__,fit=fit,synthetic_truth=truth)
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,(np.integer,np.floating)):return x.item()
        raise TypeError(type(x))
    output=json.dumps(payload,default=convert,indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(output)
    print(output)


if __name__=="__main__":
    main()
