"""E31: enumerate all physically certified replies at realized mapped contacts."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tennisrl.env.state import World
from tennisrl.players.profiles import sample_population
from tennisrl.players.fatigue import effective_fatigue,effective_body
from tennisrl.players import contact_map as cm,racket,joint_impact as ji,contact_witness as cw,strike_zone
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds

def check(job):
    state,pr,m,surface=job;b=pr.body;h=pr.handedness;r=state['receiver'];f=1-2*r;forward=np.array([f,f,1.]);reflect=np.array([1.,h,1.]);axial=np.array([h,1.,h])
    ballstate=np.asarray(state['ball']);position=np.asarray(state['position']);vel=np.asarray(state['velocity']);fat=np.asarray(state['fatigue']);origin=np.asarray(state['origin']);imp=effective_fatigue(fat,pr.fatigue,np);cap=1-.25*imp[1]-.15*imp[2];body=effective_body(b,fat,pr.fatigue,np)
    centers,faces,_,_,_,_,valid,fam=cm.profile(m,b,h,np);local=racket.local_contact(position,ballstate[:3],r,np)
    matched,kinds=cm.match(m,local,b,h,state['bounces'],np);windows=cm.readiness(m,b,h,origin,imp,np);idx,_=cm.profile_index(m,b,np);qs,dqs,Ms,Minvs,Js,angularJs,gravities,lo,hi,rates,trunk,torque=cm.dynamics(m,b,np)
    mask=matched&valid&(windows<=state['window']+1e-5);assert mask.any()
    world=World();ball=world.ball;torso=np.r_[vel,0.];vin=(ballstate[3:6]-torso)*forward*reflect;win=ballstate[6:9]*forward*axial;mass=ball.mass;I=mass*ball.radius**2*ball.inertia_ratio
    results=[]
    for k in np.flatnonzero(mask):
        kind=int(kinds[k]);q=qs[k].astype(float);dq=dqs[k].astype(float)*cap;M=Ms[k].astype(float);Mi=Minvs[k].astype(float);n=faces[k]*reflect;delta=(local-centers[k])*reflect;tan=delta-(delta@n)*n
        J=Js[k]+np.cross(angularJs[k].T,tan).T;vr=J@dq;arm=-ball.radius*n;slip=vr-(vin+np.cross(win,arm));W=J@Mi@J.T+np.eye(3)/mass+(ball.radius**2/I)*(np.eye(3)-np.outer(n,n))
        j,good=ji.impulse_solve(slip,n,W,body.racket_restitution,body.racket_friction,np);vo=vin+j/mass;wo=win+np.cross(arm,j)/I;after=dq-Mi@J.T@j
        E0=.5*mass*vin@vin+.5*I*win@win+.5*dq@M@dq;E1=.5*mass*vo@vo+.5*I*wo@wo+.5*after@M@after
        # Reproduce runtime checks, then stronger sampled postimpact loads.
        duration=cw.FOLLOW_S/cap;ddq=-after/duration;u=np.linspace(0,1,241)[:,None];Q=q+(u-.5*u*u)*duration*after
        checks=bool(good and vo[0]+torso[0]*f>0 and E1<=E0+1e-4 and np.linalg.norm(vr)<=body.racket_max_speed*pr.strokes.racket_speed_fraction[kind]+1e-5 and strike_zone.height_eligible(ballstate[2],body,kind,np) and np.all(abs(after)<=rates*cap+1e-5) and abs(after[0]+after[1])<=trunk*cap+1e-5 and np.all(abs(ddq)<=rates*cw.ACCEL_RATIO*cap) and np.all(Q>=lo-1e-6) and np.all(Q<=hi+1e-6) and np.all(abs(M@ddq+gravities[k])<=torque*cap))
        row=dict(template=int(k),kind=kind,physical=False,legal=False)
        if checks:
            clear=min(cw.clearance(x,b,-1) for x in Q);ix=np.linspace(0,240,41).round().astype(int)
            load=max(np.max(abs(cw.generalized_load(Q[i],(1-u[i,0])*after,ddq,b,-1))/(cw.limits(b)*cap)) for i in ix)
            row.update(clearance_m=float(clear),load_ratio=float(load))
            if clear>=.004 and load<=1:
                launch=np.r_[ballstate[:3],vo*reflect*forward+torso,wo*axial*forward];ev=flight(launch,world.ball,world.air,world.court);legal=bool(ev.event==Event.GROUND and in_bounds(ev.state[:3],2*(1-r)-1,world.court,np))
                row.update(physical=True,legal=legal,speed_mph=float(np.linalg.norm(launch[3:6])*2.23694))
        results.append(row)
    return dict(state=state,physical_options=sum(x['physical'] for x in results),legal_options=sum(x['legal'] for x in results),templates=results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','capture','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();raw=json.load(open(a.library));d=json.load(open(a.capture));assert d['complete'];m=cm.load(a.library);_,pop=sample_population(1051,44)
    jobs=[(s,pop[raw['profile_ids'][s['profile']]],m,row['surface']) for row in d['rows'] for s in row['mapped_contact_states']]
    with ProcessPoolExecutor(max_workers=4) as ex:res=list(ex.map(check,jobs))
    out=dict(complete=True,scope='All discrete witnessed motions at actual captured mapped contacts; same readiness, body velocity, fatigue and ball state; dense postimpact checks, no random noise or preference selection. Upper bound only for existing finite library, not for human capability.',contacts=len(res),any_physical=sum(r['physical_options']>0 for r in res),any_legal=sum(r['legal_options']>0 for r in res),actual_legal=sum(r['state']['actual_legal'] for r in res),rows=res)
    a.out.write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
