"""Independent dense validation of V17 constructive certificates."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tennisrl.players import inverse_impact as ii,contact_witness as cw,articulated_chain as ac,joint_impact as ji,racket,contact_map as cm,strike_zone
from tennisrl.players.fatigue import effective_body,effective_fatigue
from tennisrl.players.profiles import sample_population
from tennisrl.env.state import World
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds

def check(job):
    state,sol,pr=job;b=pr.body;r=state['receiver'];f=1-2*r;h=pr.handedness;sign=np.array([f,f,1.]);reflect=np.array([1.,h,1.]);axial=np.array([h,1.,h]);bs=np.asarray(state['ball']);p=np.asarray(state['position']);v=np.asarray(state['velocity']);fat=np.asarray(state['fatigue']);origin=np.asarray(state['origin']);imp=effective_fatigue(fat,pr.fatigue,np);cap=1-.25*imp[1]-.15*imp[2];eb=effective_body(b,fat,pr.fatigue,np)
    q,dq,qr,after=map(np.asarray,(sol['q'],sol['dq'],sol['ready_q'],sol['dq_after']));T=sol['duration'];mode=sol['mode'];via=np.asarray(sol['via']) if 'via' in sol else None
    world=World();ball=world.ball;mass=ball.mass;I=mass*ball.radius**2*ball.inertia_ratio
    local=racket.local_contact(p,bs[:3],r,np)*reflect;pose=ac.pose(q,b,-1);n=pose['face'];center=pose['head']+ball.radius*n;delta=local-center;tan=delta-(delta@n)*n
    if abs(delta@n)>cm.NORMAL_TOL+1e-7 or np.linalg.norm(tan)>cm.TANGENT_TOL+1e-7:return dict(passed=False,reason='contact_patch')
    if np.linalg.norm(origin-racket.ready_pose(b,np))>cm.READY_TOL+1e-7 or np.linalg.norm(ac.pose(qr,b,-1)['head']-racket.ready_pose(b,np))>.02+1e-7 or T>state['window']+1e-7:return dict(passed=False,reason='ready')
    # Independent finite difference of fixed material contact point, not
    # just the angular-Jacobian offset used in the forward solver.
    def frame(qq):
        pp=ac.pose(qq,b,-1);shaft=pp['head']-pp['wrist'];shaft/=np.linalg.norm(shaft);return pp['head'],np.column_stack((shaft,np.cross(pp['face'],shaft),pp['face']))
    _,F=frame(q);material=F.T@tan
    def point(qq):
        head,F=frame(qq);return head+F@material
    eps=1e-5;J=np.column_stack([(point(q+eps*d)-point(q-eps*d))/(2*eps) for d in np.eye(12)])
    M,Mi,J0,A,g=cw.mobility(q,b)
    if np.linalg.eigvalsh(M).min()<=0 or np.max(abs(J-(J0+np.cross(A.T,tan).T)))>5e-6:return dict(passed=False,reason='mobility')
    torso=np.r_[v,0.];vin=(bs[3:6]-torso)*sign*reflect;win=bs[6:9]*sign*axial;arm=-ball.radius*n;vr=J@dq;slip=vr-(vin+np.cross(win,arm));W=J@Mi@J.T+np.eye(3)/mass+(ball.radius**2/I)*(np.eye(3)-np.outer(n,n))
    j,ok=ji.impulse_solve(slip,n,W,eb.racket_restitution,eb.racket_friction,np);jn=j@n;jt=j-jn*n
    restitution_error=abs((slip-W@j)@n+eb.racket_restitution*(slip@n));cone_error=max(0.,np.linalg.norm(jt)-eb.racket_friction*jn)
    vo=vin+j/mass;wo=win+np.cross(arm,j)/I;after_new=dq-Mi@J.T@j
    E0=.5*mass*vin@vin+.5*I*win@win+.5*dq@M@dq;E1=.5*mass*vo@vo+.5*I*wo@wo+.5*after_new@M@after_new
    launch=np.r_[bs[:3],vo*reflect*sign+torso,wo*axial*sign];launch_error=np.linalg.norm(launch-np.asarray(sol['launch']));kind=sol['kind']
    if not ok or jn<=0 or restitution_error>1e-5 or cone_error>1e-6 or E1>E0+1e-4 or launch_error>1e-4 or np.linalg.norm(after_new-after)>1e-4 or np.linalg.norm(vr)>eb.racket_max_speed*pr.strokes.racket_speed_fraction[kind]+1e-5 or not strike_zone.height_eligible(bs[2],eb,kind,np):return dict(passed=False,reason='impact',launch_error=float(launch_error),cone_error=float(cone_error),restitution_error=float(restitution_error))
    nframes=481;nload=81;Q,V,D,groups=ii.curve(qr,q,dq,T,mode,cap,nframes,via)
    if not(np.allclose(Q[0],qr) and np.allclose(V[0],0) and np.allclose(Q[-1],q) and np.allclose(V[-1],dq)):return dict(passed=False,reason='path_boundary')
    pre,why=ii.validate_samples(Q,V,D,groups,b,cap,nload)
    if pre is None:return dict(passed=False,reason='pre_'+why)
    duration=cw.FOLLOW_S/cap;u=np.linspace(0,1,nframes)[:,None];Q=q+(u-.5*u*u)*duration*after_new;V=(1-u)*after_new;D=np.broadcast_to(-after_new/duration,Q.shape)
    post,why=ii.validate_samples(Q,V,D,[(0,nframes,duration/(nframes-1))],b,cap,nload,False)
    if post is None:return dict(passed=False,reason='post_'+why)
    fl=flight(launch,ball,world.air,world.court,dt=1/480,max_steps=2880);legal=fl.event==Event.GROUND and in_bounds(fl.state[:3],f,world.court,np)
    return dict(passed=bool(legal),reason='ok' if legal else 'landing',pre=pre,post=post,energy_delta_j=float(E1-E0),restitution_error=float(restitution_error),cone_error=float(cone_error),launch_error=float(launch_error),landing_error_m=float(np.linalg.norm(fl.state[:3]-sol['landing'])),speed_mph=float(np.linalg.norm(launch[3:6])*2.23694),spin_rpm=float(np.linalg.norm(launch[6:9])*60/(2*np.pi)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=json.load(open(a.library));d=json.load(open(a.input));assert d['complete'];_,pop=sample_population(1051,44)
    ids=[];jobs=[]
    for row in d['rows']:
        for i,sol in enumerate(row['solutions']):
            ids.append((row['index'],i));jobs.append((row['state'],sol,pop[raw['profile_ids'][row['state']['profile']]]))
    with ProcessPoolExecutor(max_workers=4) as ex:res=list(ex.map(check,jobs))
    rows=[dict(index=ix[0],solution=ix[1],**row) for ix,row in zip(ids,res)]
    states=len({row['index'] for row in rows if row['passed']});out=dict(complete=True,states=d['states'],initial_success=d['success'],certified_success=states,solutions=len(rows),passed_solutions=sum(r['passed'] for r in rows),rows=rows)
    a.out.write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
