"""Compare unselected point lengths under independent versus neutral state priors."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,get_profile
from tennisrl.players.racket import ready_pose
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.rollout import sample_batch
from tools.benchmark_rally import profile_pairs
from tools.evaluate_realism import measure


def centered(s,profiles):
    receiver=1-s.hitter;side=2*receiver-1;p=get_profile(profiles,receiver)
    return s._replace(positions=s.positions.at[receiver].set(jnp.array([side*10.5,0.])),velocities=s.velocities.at[receiver].set(jnp.zeros(2)),readiness=s.readiness.at[receiver].set(0.),racket_origins=s.racket_origins.at[receiver].set(ready_pose(p.body,jnp)))


def neutral(key,s,profiles):
    """Illustrative jointly plausible neutral baseline, not fitted match data.

    Keep a feasible hitter-relative strike and ball spin/velocity. Place
    both players near baseline with a relatively neutral receiver and a
    groundstroke-ready window. This is a new point prior, not reward shaping.
    """
    k1,k2,k3=jax.random.split(key,3);h=s.hitter;receiver=1-h
    depth=jax.random.uniform(k1,(2,),minval=9.4,maxval=12.0)
    own_y=jax.random.uniform(k2,(),minval=-1.8,maxval=1.8)
    opp_y=jnp.clip(.18*own_y+jax.random.normal(k3,())*.32,-.9,.9)
    y=jnp.zeros(2).at[h].set(own_y).at[receiver].set(opp_y)
    pos=jnp.stack((depth*jnp.array([-1.,1.]),y),axis=1)
    ball=s.ball.at[:2].add(pos[h]-s.positions[h])
    vel=jnp.clip(s.velocities,-1.3,1.3).at[receiver].set(s.velocities[receiver]*.25)
    return s._replace(ball=ball,positions=pos,velocities=vel,readiness=jnp.zeros(2),incoming_bounces=jnp.int32(1),preparation_window=jnp.maximum(s.preparation_window,.35),racket_origins=ready_pose(profiles.body,jnp))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--points',type=int,default=512);p.add_argument('--seed',type=int,default=78231);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    params,meta=load_policy(args.model);world=World(max_shots=24,noise_scale=1.)
    profiles=profile_pairs(args.seed+1000,args.points);key=jax.random.key(args.seed);keys=jax.random.split(key,args.points)
    states=sample_batch(keys,profiles,world,.05,.65)
    priors={'independent':states,'centered_receiver':jax.vmap(centered)(states,profiles),'neutral_baseline':jax.vmap(neutral)(jax.random.split(jax.random.fold_in(key,77),args.points),states,profiles)}
    results={}
    for name,s in priors.items():
        results[name]=measure(key,params,s,profiles,world,'self');v=results[name]
        print(name,'rally',v['attempt_distribution'],'return fraction',v['return_fraction'],'shot speed',v['shot_speed_mph']['mean'],flush=True)
    payload={'checkpoint_points':meta['cumulative_points'],'scope':'Same frozen policy self-play, paired initial hitter/contact capabilities and RNG; synthetic neutral-state sensitivity, not empirical match distribution. No training changes.','results':results}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__':main()
