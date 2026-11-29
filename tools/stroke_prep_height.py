"""Exploratory height-only motor-preparation sensitivity of the v6 chain.

Fixed healthy 1.83 m RH player, ready racket, fixed stroke-specific contact
velocity/face and optimal stance; no perceptual delay or locomotion. Existing
v6 additive setup prior is explicitly separated from kinematic estimate.
A single-arm proxy is NOT a model of a two-handed backhand. No RL changes.
"""
import argparse,json
from scipy.optimize import least_squares
from scipy.stats import qmc
from pathlib import Path
import numpy as np
from tennisrl.players import articulated_chain as chain,racket,strike_zone
from tennisrl.players.profiles import default_profile,Stroke

# Fixed illustrative terminal speeds and path inclinations; only stroke and
# contact height vary in the table. FH/BH higher than compact strokes, not
# measured stroke-specific percentiles. Face pitch is a provisional prior.
# label, family, contact side, speed m/s, swing elevation, face pitch (deg)
SPECS=[('Forehand drive',0,0,28,20,5),('Backhand drive (one-arm proxy)',1,1,24,18,5),('Backhand slice',2,1,13,-18,12),('Drop shot',3,1,6,-12,25),('Lob',4,0,16,36,24),('Forehand volley',5,0,6,0,8),('Backhand volley',5,1,6,0,8),('Half volley',6,0,7,12,12),('Overhead smash',7,0,28,-22,-16),('Defensive flick',8,0,9,15,8)]
HEIGHTS=(.35,.65,1.,1.35,1.65,1.95,2.25,2.40)

def vector(deg):
    a=np.deg2rad(deg);return np.array([np.cos(a),0.,np.sin(a)])

def ready_joint_pose(b,origin,upright_shaft=False):
    lo,hi,rates,_=chain.bounds(b);q=(lo+hi)/2;q[:4]=0.;q[4]=.53*b.height;q[5]=-.8;q[8]=1.3;q[10]=-.65;center=q[5:].copy()
    def residual(a):
        qq=q.copy();qq[5:]=a;p=chain.pose(qq,b,-1);return np.r_[p['head']-origin,(.002 if upright_shaft else .35)*(p['face']-np.array([1.,0.,0.])), (p['wrist']-(origin-b.racket_reach*np.array([np.sin(np.deg2rad(15.)),0.,np.cos(np.deg2rad(15.))]))) if upright_shaft else np.zeros(3), .001*(a-center)]
    guesses=[np.clip(center,lo[5:]+1e-6,hi[5:]-1e-6)]
    if upright_shaft:guesses.extend(lo[5:]+(hi[5:]-lo[5:])*(.03+.94*qmc.Halton(7,scramble=False).random(20)[1:]))
    best=None
    for guess in guesses:
        fit=least_squares(residual,guess,bounds=(lo[5:],hi[5:]),max_nfev=300,ftol=1e-9,gtol=1e-9,xtol=1e-9)
        if best is None or fit.cost<best.cost:best=fit
        if fit.cost<1e-5:break
    q[5:]=best.x;p=chain.pose(q,b,-1)
    return q,float(np.linalg.norm(p['head']-origin)),float(np.rad2deg(np.arccos(np.clip(p['face'][0],-1,1))))

def run(out,starts=5,ready_height_fraction=None,upright_shaft=False):
    p=default_profile();b=p.body;f=np.zeros(4);origin=racket.ready_pose(b,np);origin=origin.copy();origin[2]=b.height*ready_height_fraction if ready_height_fraction is not None else origin[2];rows=[];q_ready,ready_error,ready_face_error=ready_joint_pose(b,origin,upright_shaft);_,_,rates,trunk_rate=chain.bounds(b)
    ready_wrist=chain.pose(q_ready,b,-1)["wrist"];shaft_error=float(np.linalg.norm(ready_wrist-(origin-b.racket_reach*np.array([np.sin(np.deg2rad(15.)),0.,np.cos(np.deg2rad(15.))])))) if upright_shaft else None
    if ready_error>.02 or (not upright_shaft and ready_face_error>5) or (upright_shaft and shaft_error>.02):raise ValueError(f"Could not fit the requested ready pose: head {ready_error:.3f} m, face {ready_face_error:.1f} deg, shaft {shaft_error}")
    for label,k,side,speed,swing,face in SPECS:
      for z in HEIGHTS:
        offset,_,_,valid=strike_zone.geometry(z,b,f,p.handedness,0,np,p.fatigue,stroke=k)
        allowed=bool(valid[side] and strike_zone.height_eligible(z,b,k,np) and (k!=7 or z>=.9*b.height) and (k!=6 or z<=.4*b.height))
        row={'stroke':label,'stroke_id':k,'height_m':z,'head_speed_mps':speed,'swing_deg':swing,'face_pitch_deg':face,'setup_prior_s':float(p.strokes.preparation[k]),'status':'outside_v6_geometry' if not allowed else 'no_feasible_fit','trials':[]}
        if allowed:
            contact=np.r_[offset[side],z];v=vector(swing)*speed;normal=vector(face);body=racket.stroke_body(b,k,np)
            # All strokes same right dominant arm (-1), even crossing body;
            # durations sampled rather than optimized as a continuous variable.
            durations=(.06,.10,.14,.18) if k in (2,3,5,6,8) else (.10,.14,.18,.24)
            for duration in durations:
                a=chain.fit_contact(contact,normal,v,body,-1,origin,f,1.2,duration=duration,starts=starts,segment_bounds=True)
                trial={n:a[n] for n in ['passed','position_error_m','face_error_deg','velocity_error_mps','transfer_s','duration_s','range_ok','time_ok','peak_segment_horizontal_speed_mps']};trial['kinematic_s']=a['transfer_s']+a['duration_s'];trial['total_with_setup_s']=trial['kinematic_s']+row['setup_prior_s'];q0=np.asarray(a['path']['q'][0]);delta=q0-q_ready
                # Optimistic transfer lower bound: a joint cannot change
                # by more than angular-rate * time (pelvis height m/s).
                t_joint=max(float(np.max(np.abs(delta)/rates)),float(abs(delta[0]+delta[1])/trunk_rate))
                trial.update(joint_transfer_rate_lower_bound_s=t_joint,with_joint_bound_s=max(t_joint,a['transfer_s'])+duration+row['setup_prior_s']);row['trials'].append(trial)
            found=[a for a in row['trials'] if a['passed']]
            if found:
                best=min(found,key=lambda a:a['kinematic_s']);row.update(status='fit',kinematic_s=best['kinematic_s'],total_with_setup_s=best['total_with_setup_s'],duration_s=best['duration_s'],transfer_s=best['transfer_s'],feasible_duration_count=len(found),max_feasible_total_s=max(a['total_with_setup_s'] for a in found),joint_bound_total_s=min(a['with_joint_bound_s'] for a in found))
        rows.append(row)
        print(label,z,row['status'],round(row.get('total_with_setup_s',-1),3),flush=True)
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'scope':'12-coordinate chain, fixed reference body and representative terminal racket velocities; lowest found discrete transfer+terminal time plus v6 setup prior. Not empirical prep minimum; no footwork/reaction; one-arm BH proxy; no torque or articulated takeback; forehand segment velocity budgets applied to all as a sensitivity, not stroke-specific measurements.','height_m':b.height,'wingspan_m':b.wingspan,'ready_head_m':origin.tolist(),'ready_wrist_m':ready_wrist.tolist(),'ready_face_normal':chain.pose(q_ready,b,-1)['face'].tolist(),'ready_shaft_tilt_deg':15. if upright_shaft else None,'upright_ready_shaft':upright_shaft,'ready_shaft_error_m':shaft_error,'ready_joint_pose':q_ready.tolist(),'ready_pose_position_error_m':ready_error,'ready_pose_face_error_deg':ready_face_error,'starts':starts,'heights_m':HEIGHTS,'rows':rows},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--starts',type=int,default=5);p.add_argument('--ready-height-fraction',type=float);p.add_argument('--upright-shaft',action='store_true');a=p.parse_args();run(a.out,a.starts,a.ready_height_fraction,a.upright_shaft)
