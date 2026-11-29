"""E7: bounded articulated forward-pose and terminal velocity feasibility."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,get_profile
from tennisrl.players import racket,articulated_chain as chain
from tennisrl.players.fatigue import effective_body,effective_fatigue
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds
from tennisrl.evaluation.rollout import sample_batch
from tools.benchmark_rally import profile_pairs
from tools.hypothesis_probe import control_batch
from tools.hypothesis_joints import executions

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--segment-bounds',action='store_true');p.add_argument('--n',type=int,default=12);p.add_argument('--seed',type=int,default=36123);a=p.parse_args();key=jax.random.key(a.seed);k1,k2=jax.random.split(key);ps=profile_pairs(a.seed+1000,a.n);world=World(noise_scale=1.);states=sample_batch(jax.random.split(k1,a.n),ps,world,0.,.15,1);keys=jax.random.split(k2,a.n);ss=control_batch(states,ps,.62,.65,0);ee=executions(keys,ss,ps,world,jnp.int32(0),jnp.float32(.4));rows=[];examples=[]
    for i in range(a.n):
        s=jax.tree.map(lambda v:np.asarray(v[i]),ss);e=jax.tree.map(lambda v:np.asarray(v[i]),ee);pp=jax.tree.map(lambda v:np.asarray(v[i]),ps);h=int(s.hitter);p=get_profile(pp,h);sign=1-2*h
        if bool(e.missed):continue
        b=effective_body(p.body,s.fatigue[h],p.fatigue,np);imp=effective_fatigue(s.fatigue[h],p.fatigue,np);contact=racket.local_contact(s.positions[h],s.ball[:3],h,np);hand=-p.handedness;v=(e.racket_velocity-np.r_[s.velocities[h],0.])*np.array([sign,sign,1.]);face=e.face_normal*np.array([sign,sign,1.]);window=float(s.preparation_window-p.strokes.preparation[0]*(1+.3*imp[1]+.3*imp[2]));r=chain.fit_contact(contact,face,v,b,hand,s.racket_origins[h],imp,window,segment_bounds=a.segment_bounds)
        if len(examples)<3 or r['passed']:examples.append(dict(index=i,fit=r))
        row={k:r[k] for k in ['passed','position_error_m','face_error_deg','velocity_error_mps','transfer_s','duration_s','window_s','time_ok','range_ok','desired_speed_mps','achieved_speed_mps']};row['index']=i;row['original_ball_mph']=float(np.linalg.norm(e.launch[3:6])*2.23694)
        rr=np.array([sign,sign,1.]);fit_v=np.asarray(r['terminal_velocity_vector_mps'])*rr+np.r_[s.velocities[h],0.];fit_face=np.asarray(r['path']['face'][-1])*rr
        bv,bw,J=racket.oblique_collision(s.ball[3:6],s.ball[6:9],fit_v,fit_face,world.ball,b,np);launch=np.r_[s.ball[:3],bv,bw];actual_flight=flight(launch,world.ball,world.air,world.court);original_flight=flight(np.asarray(e.launch),world.ball,world.air,world.court)
        mass=world.ball.mass;I=mass*world.ball.radius**2*world.ball.inertia_ratio;M=b.racket_effective_mass;energy=lambda ball,u:.5*mass*np.dot(ball[3:6],ball[3:6])+.5*I*np.dot(ball[6:9],ball[6:9])+.5*M*np.dot(u,u)
        row.update(reconstructed_ball_mph=float(np.linalg.norm(bv)*2.23694),launch_velocity_error_mps=float(np.linalg.norm(bv-e.launch[3:6])),original_legal=bool(original_flight.event==Event.GROUND and in_bounds(original_flight.state[:3],sign,world.court,np)),reconstructed_legal=bool(actual_flight.event==Event.GROUND and in_bounds(actual_flight.state[:3],sign,world.court,np)),impact_energy_change_j=float(energy(launch,fit_v-J/M)-energy(s.ball,fit_v)),peak_segment_linear_speed_mps=r['peak_segment_linear_speed_mps'],peak_face_rate_rad_s=r['peak_face_rate_rad_s'],peak_segment_horizontal_speed_mps=r['peak_segment_horizontal_speed_mps']);rows.append(row);print(row,flush=True)
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'seed':a.seed,'n':a.n,'segment_bounds':a.segment_bounds,'scope':'Dominant-arm forward chain terminal swing; literature-anchored comparable rate sensitivity, provisional other axes; no torque model or training effects.','rows':rows,'examples':examples},indent=2)+'\n')
if __name__=='__main__':main()
