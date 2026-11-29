"""E4: audit v6 terminal swing on matched low-fatigue forehand/slice contacts."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,get_profile
from tennisrl.env.action import Action
from tennisrl.env.rally import prepare_attempt
from tennisrl.players import joint_path,racket
from tennisrl.players.fatigue import effective_body,effective_fatigue
from tennisrl.evaluation.rollout import sample_batch
from tools.benchmark_rally import profile_pairs
from tools.hypothesis_probe import control_batch

@jax.jit
def executions(keys,states,ps,world,kind,spin):
    a=Action(jnp.array([10.4,1.7]),jnp.float32(.95),jnp.array([0.,spin,0.]),kind,jnp.array([-10.5,0.]))
    return jax.vmap(lambda k,s,p:prepare_attempt(k,s,a,p,world)[1])(keys,states,ps)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=32);p.add_argument('--variant',type=int,choices=[1,2],default=1);p.add_argument('--seed',type=int,default=36121);a=p.parse_args();key=jax.random.key(a.seed);k1,k2=jax.random.split(key);ps=profile_pairs(a.seed+1000,a.n);world=World(noise_scale=1.);states=sample_batch(jax.random.split(k1,a.n),ps,world,0.,.15,1);keys=jax.random.split(k2,a.n);results=[];examples=[]
    for height in (.62,.95,1.31):
     ss=control_batch(states,ps,height,.65,0)
     for kind,spin in ((0,.4),(2,-.75),(7,.0)):
      ee=executions(keys,ss,ps,world,jnp.int32(kind),jnp.float32(spin));audits=[];energy=[]
      for i in range(a.n):
       s=jax.tree.map(lambda v:np.asarray(v[i]),ss);e=jax.tree.map(lambda v:np.asarray(v[i]),ee);pp=jax.tree.map(lambda v:np.asarray(v[i]),ps);h=int(s.hitter);p=get_profile(pp,h);sign=1-2*h
       if bool(e.missed):continue
       b=effective_body(p.body,s.fatigue[h],p.fatigue,np);imp=effective_fatigue(s.fatigue[h],p.fatigue,np);body=racket.stroke_body(b,kind,np);contact=racket.local_contact(s.positions[h],s.ball[:3],h,np);hand_sign=-p.handedness
       v=e.racket_velocity;relative=(v-np.r_[s.velocities[h],0.])*np.array([sign,sign,1.]);face=e.face_normal*np.array([sign,sign,1.]);window=float(s.preparation_window-p.strokes.preparation[kind]*(1+.3*imp[1]+.3*imp[2]))
       audit=joint_path.trajectory(contact,relative,body,imp,float(e.swing_length),float(p.strokes.racket_speed_fraction[kind]),hand_sign,face,window,float(e.torso_yaw),spin_kind=kind,variant=a.variant)
       mass=world.ball.mass;I=mass*world.ball.radius**2*world.ball.inertia_ratio;M=body.racket_effective_mass;J=mass*(e.launch[3:6]-s.ball[3:6]);E=lambda ball,u:.5*mass*np.dot(ball[3:6],ball[3:6])+.5*I*np.dot(ball[6:9],ball[6:9])+.5*M*np.dot(u,u);energy.append(float(E(e.launch,v-J/M)-E(s.ball,v)))
       if audit['status']=='audited':
        if len(examples)<12:examples.append(dict(height=height,kind=kind,mph=float(np.linalg.norm(e.launch[3:6])*2.23694),audit=audit))
        audits.append({k:v for k,v in audit.items() if k!='path'})
      results.append(dict(height=height,kind=kind,n=a.n,launched=len(energy),audited=len(audits),geometric_feasible=sum(x['geometric_feasible'] for x in audits),rate_sensitivity={str(k):sum(x['rate_sensitivity'][str(k)] for x in audits) for k in (15,25,35)},max_energy_change_j=max(energy) if energy else None,energy_creation_count=sum(x>1e-4 for x in energy),median_peak_rate={j:float(np.median([x['peak_rate_rad_s'][j] for x in audits])) for j in audits[0]['peak_rate_rad_s']} if audits else {}));print(results[-1],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'seed':a.seed,'variant':a.variant,'scope':'Dominant-arm terminal segment only; finite candidate search; synthetic rate sensitivity, not validated physiological thresholds. No training changes.','results':results,'examples':examples},indent=2)+'\n')
if __name__=='__main__':main()
