"""Compare legacy binary shells against provisional 12-DOF kinematic witnesses."""
import argparse,json
from pathlib import Path
import numpy as np
from tennisrl.players.profiles import default_profile
from tennisrl.players import articulated_chain as chain,racket,strike_zone

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    p=default_profile();b=p.body;fat=np.zeros(4);hand=-p.handedness;origin=racket.ready_pose(b,np)
    lateral=float(strike_zone.geometry(1.,b,fat,p.handedness,0,np,p.fatigue)[0][0,1])
    cases=[('center_low_compact',[.55,0.,.65],[5.,0.,4.]),('center_waist_compact',[.55,0.,1.],[5.,0.,2.]),
      ('comfortable_waist_compact',[.55,lateral,1.],[5.,0.,2.]),('center_waist_fast',[.55,0.,1.],[18.,0.,8.]),
      ('comfortable_waist_fast',[.55,lateral,1.],[18.,0.,8.])]
    rows=[]
    for name,xyz,v in cases:
        xyz=np.asarray(xyz);matched,_=strike_zone.matching_options(np.zeros(2),xyz,b,fat,p.handedness,0,1,np,p.fatigue)
        fit=chain.fit_contact(xyz,np.array([1.,0.,0.]),np.asarray(v),b,hand,origin,fat,.65,duration=.12,starts=8,segment_bounds=True)
        row=dict(case=name,contact_m=xyz.tolist(),requested_racket_velocity_mps=v,old_shell_accepts=bool(matched.any()),**{k:fit[k] for k in ('passed','position_error_m','face_error_deg','velocity_error_mps','time_ok','range_ok','transfer_s','achieved_speed_mps')})
        rows.append(row);print(row,flush=True)
    result=dict(scope='Illustrative single-arm kinematic witnesses, default profile, .65-second window, fixed racket face. No self-collision, torque, two-handed constraints, ball impact evaluation, or calibrated player validity. Solver success cannot establish stroke quality; solver failure cannot prove unreachable.',rows=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
