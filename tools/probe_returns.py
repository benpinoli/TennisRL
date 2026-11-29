"""Separate shot faults, exposed initial opponent locations and intercept failures."""
from pathlib import Path
import argparse
import json
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World, Reason, observe,get_profile
from tennisrl.env.rally import prepare_attempt,forecast_intercept,batch_step
from tennisrl.players.racket import ready_pose
from tennisrl.training.checkpoint import load_policy
from tennisrl.policies import grid,network
from tennisrl.evaluation.rollout import sample_batch
from tools.benchmark_rally import profile_pairs

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',type=Path,default=Path('artifacts/checkpoints/seed47_racket_v4_point_166400.npz'))
parser.add_argument('--out',type=Path,default=Path('runs/racket_v4_million/return_probe_166400.json'))
args=parser.parse_args()
params,meta=load_policy(args.model)
n=512;seed=3801;world=World(max_shots=24);keys=jax.random.split(jax.random.key(seed),3);profiles=profile_pairs(seed+1000,n)
states=sample_batch(jax.random.split(keys[0],n),profiles,world,.05,.65)
obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles);logits,_=network.forward(params,obs)
choices=jax.vmap(lambda k,l:grid.sample_logits(k,l,False,params.action_w)[0])(jax.random.split(keys[1],n),logits)
actions=jax.vmap(grid.decode)(choices,states,profiles);step_keys=jax.random.split(keys[2],n)

def center(s,ps):
    receiver=1-s.hitter;sign=2*receiver-1;profile=get_profile(ps,receiver)
    return s._replace(positions=s.positions.at[receiver].set(jnp.array([sign*10.5,0.])),velocities=s.velocities.at[receiver].set(jnp.zeros(2)),readiness=s.readiness.at[receiver].set(0.),racket_origins=s.racket_origins.at[receiver].set(ready_pose(profile.body,jnp)))
centered=jax.vmap(center)(states,profiles)

@jax.jit
def forecast_batch(keys,states,actions,profiles,world):
    def one(key,s,a,ps):
        prepared,execution,valid,_=prepare_attempt(key,s,a,ps,world)
        receiver=1-s.hitter;profile=get_profile(ps,receiver)
        forecast=forecast_intercept(execution.launch,prepared,receiver,profile,world)
        return forecast.found,forecast.planned_time,forecast.best_score
    return jax.vmap(one)(keys,states,actions,profiles)

out=[]
for label,batch in [('sampled_opponent',states),('centered_baseline_opponent',centered)]:
 for noise in (0.,1.):
    w=world._replace(noise_scale=noise);nxt,info=batch_step(step_keys,batch,actions,profiles,w);found,t,score=forecast_batch(step_keys,batch,actions,profiles,w)
    f,i,found,t,score=jax.device_get((nxt,info,found,t,score));reason=np.asarray(f.reason);hitter=np.asarray(batch.hitter);launched=np.asarray(i.launched);contact=np.asarray(i.contact);legal=launched&(contact|(f.winner==hitter));win=(f.winner==hitter)&legal
    result=dict(opponent=label,noise=noise,points=n,legal_launches=int(legal.sum()),returned=int(contact.sum()),unreturned=int(win.sum()),forecast_found_legal=int((found&legal).sum()),forecast_found_but_no_return=int((found&legal&~contact).sum()),forecast_not_found_unreturned=int((~found&win).sum()),net_faults=int(((reason==int(Reason.NET))&(f.winner!=hitter)).sum()),out_faults=int((reason==int(Reason.OUT)).sum()),missed_contacts=int((reason==int(Reason.MISSED_CONTACT)).sum()),mean_planned_time_s=float(t[found&legal].mean()) if (found&legal).any() else None,median_planned_margin=float(np.median(score[found&legal])) if (found&legal).any() else None)
    out.append(result);print(json.dumps(result),flush=True)
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps({'checkpoint_points':meta['cumulative_points'],'scope':'Identical sampled first-shot intentions and keys, receiver location intervention only. Forecast is approximate; misses despite found windows are not necessarily physically impossible.','results':out},indent=2)+'\n')
