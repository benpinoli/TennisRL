"""Measure contextual shot-choice tendencies without changing training rewards.

All comparisons are paired across identical held-out incoming contact states.
Only the *opponent's* visible position or movement is changed. These are
intended target probabilities, not measured actual landing points or causal
real-player coaching recommendations.
"""
import argparse
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World, observe
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import grid, network
from tennisrl.training.checkpoint import load_policy
from tools.benchmark_rally import profile_pairs


def measure(params, observations):
    logits,_=network.forward(params,observations)
    # Marginal frequencies from common random action draws, preserving learned
    # autoregressive dependencies rather than treating base logits as marginals.
    n=observations.shape[0];draws=32
    keys=jax.random.split(jax.random.key(557),n*draws).reshape(n,draws)
    selected=jax.vmap(lambda ks,l:jax.vmap(lambda k:grid.sample_logits(k,l,False,params.action_w)[0])(ks))(keys,logits)
    probs=[np.asarray(jax.nn.one_hot(selected[...,i],size).mean(1)) for i,size in enumerate(grid.SIZES)]
    # Axes are hitter-centric; positive y is left when looking at opponent.
    lateral=np.asarray(grid.LATERAL)
    results={
        'mean_target_lateral_m':float((probs[1]@lateral).mean()),
        'mean_target_depth_m':float((probs[0]@np.asarray(grid.DEPTH)).mean()),
        'mean_pace':float((probs[2]@np.asarray(grid.PACE)).mean()),
        'right_target_probability':float(probs[1][:,:2].sum(1).mean()),
        'left_target_probability':float(probs[1][:,3:].sum(1).mean()),
        'center_target_probability':float(probs[1][:,2].mean()),
        'heavy_topspin_probability':float(probs[3][:,2].mean()),
        'slice_stroke_probability':float(probs[4][:,1].mean()),
        'ordinary_stroke_probability':float(probs[4][:,0].mean()),
    }
    return results


def probe(params,obs):
    # Positions and velocities in the stable observation schema are divided
    # by 5 m and 8 m/s. The own player and the ball are held fixed.
    def opponent(y,vy):
        return obs.at[:,12].set(y/5.).at[:,16].set(vy/8.)
    left=measure(params,opponent(2.5,0.))
    right=measure(params,opponent(-2.5,0.))
    moving_left=measure(params,opponent(0.,3.))
    moving_right=measure(params,opponent(0.,-3.))
    center=measure(params,opponent(0.,0.))
    return dict(nominal=measure(params,obs),opponent_left=left,opponent_right=right,
                opponent_moving_left=moving_left,opponent_moving_right=moving_right,
                opponent_center=center,
                open_court_probability=(left['right_target_probability']+right['left_target_probability'])/2,
                opposite_motion_probability=(moving_left['right_target_probability']+moving_right['left_target_probability'])/2,
                lateral_response_m=right['mean_target_lateral_m']-left['mean_target_lateral_m'],
                momentum_response_m=moving_right['mean_target_lateral_m']-moving_left['mean_target_lateral_m'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,action='append',help='LABEL=NPZ')
    p.add_argument('--points',type=int,default=1024)
    p.add_argument('--seed',type=int,default=13057)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.points<1:p.error('positive point count required')
    world=World()
    profiles=profile_pairs(args.seed+1000,args.points)
    keys=jax.random.split(jax.random.key(args.seed),args.points)
    states=sample_batch(keys,profiles,world)
    obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles)
    models={}
    for item in args.model:
        label,path=item.split('=',1)
        params,meta=load_policy(path)
        models[label]={'checkpoint_points':meta.get('cumulative_points'),**probe(params,obs)}
    output={'seed':args.seed,'held_out_contact_states':args.points,'scope':'Paired observation-conditioned intended target probabilities, 32 common-random draws per state; no rollout or reward shaping.', 'models':models}
    s=json.dumps(output,indent=2)+'\n'
    if args.out:args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(s)
    else:print(s,end='')

if __name__=='__main__':main()
