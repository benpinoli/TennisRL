"""Counterfactual motion-conditioned execution only; not a physical transition."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,observe,stack_profiles
from tennisrl.env.rally import _stage_attempt,_stage_flight
from tennisrl.training import controller as c,checkpoint
from tennisrl.policies import network,grid
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tools.train import sample_pair_batch

@jax.jit
def assess(keys,states,pairs,tactics,controller,world):
    def one(key,s,p):
        k0,k1,k2,k3=jax.random.split(key,4);logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world));action=grid.decode(grid.sample_logits(k0,logits,False,tactics.action_w)[0],s,p)
        ok,st,kf,fb,info=_stage_attempt(k1,s,action,p,world);x=c.features(st,info.launch,p,world);logits,_=c.forward(controller,x);intent=jax.random.categorical(k2,logits).astype(jnp.int32)
        def flight(_):
            nxt,inf=_stage_flight(kf,st,action,p,world,info,intent);r=nxt.hitter;speed=jnp.linalg.norm(nxt.velocities[r]);valid=inf.contact&(speed>=2.)
            def reply(_):
                ka,ke=jax.random.split(k3);logits,_=network.forward(tactics,observe(nxt,p,r,world=world));a=grid.decode(grid.sample_logits(ka,logits,False,tactics.action_w)[0],nxt,p)
                def attempt(s):
                    ok,_,_,_,i=_stage_attempt(ke,s,a,p,world)
                    return jnp.stack((ok,jnp.linalg.norm(i.launch[3:6])*2.23694,i.failure_prob,i.difficulty,jnp.linalg.norm(i.sampled_target-a.target*(1-2*r)),i.racket_speed))
                stationary=nxt._replace(velocities=nxt.velocities.at[r].set(jnp.zeros(2,nxt.ball.dtype)))
                return speed,attempt(nxt),attempt(stationary)
            return jax.lax.cond(valid,reply,lambda _: (jnp.float32(0),jnp.zeros(6),jnp.zeros(6)),None)
        return jax.lax.cond(ok,flight,lambda _: (jnp.float32(0),jnp.zeros(6),jnp.zeros(6)),None)
    return jax.vmap(one)(keys,states,pairs)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ctrl,_=checkpoint.load_policy(a.model);tactics,_=checkpoint.load_policy(a.tactics);_,profiles=sample_population(1051,44);pop=stack_profiles(*profiles);world=World(max_shots=24,split_step_mode=4,run_through_mode=1)
    data=[]
    for seed in (81372,81373,81374,81375):
        kp,ks,kk=jax.random.split(jax.random.key(seed),3);pairs=sample_pair_batch(kp,pop,jnp.zeros(128,jnp.int32));states=sample_batch(jax.random.split(ks,128),pairs,world,coverage=1)
        data.append(tuple(np.asarray(z) for z in assess(jax.random.split(kk,128),states,pairs,tactics,ctrl,world)))
    speed,moving,still=map(np.concatenate,zip(*data));valid=speed>=2;moving=moving[valid];still=still[valid]
    both=(moving[:,0]>0)&(still[:,0]>0);fields=('launch_success','launch_speed_mph','failure_prob','difficulty','target_error','racket_speed')
    out=dict(n=int(valid.sum()),mean_moving_speed_mps=float(speed[valid].mean()),scope='Identical realized contact position, racket origin, action, ball, fatigue and random key; velocity counterfactually zeroed only in execution kernel, not a feasible trajectory or point-winning test.',moving=dict(zip(fields,moving.mean(0).tolist())),stationary=dict(zip(fields,still.mean(0).tolist())),both_launch_n=int(both.sum()),both_launch_mean_speed_mph=[float(moving[both,1].mean()),float(still[both,1].mean())],gained_launches=int(np.sum((moving[:,0]==0)&(still[:,0]>0))),lost_launches=int(np.sum((moving[:,0]>0)&(still[:,0]==0))))
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
