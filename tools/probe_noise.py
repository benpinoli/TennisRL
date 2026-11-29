"""Matched first-shot execution errors across noise and pace settings."""
from pathlib import Path
import argparse
import json
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World, Reason, observe
from tennisrl.env.rally import batch_step
from tennisrl.training.checkpoint import load_policy
from tennisrl.policies import network,grid
from tennisrl.evaluation.rollout import sample_batch
from tools.benchmark_rally import profile_pairs

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',type=Path,default=Path('artifacts/checkpoints/seed43_point_409600.npz'))
parser.add_argument('--out',type=Path,default=Path('runs/pro_spin_multinomial/noise_probe_409600.json'))
args=parser.parse_args()
params,meta=load_policy(args.model)
n=512;seed=13731;world=World(max_shots=24)
keys=jax.random.split(jax.random.key(seed),4);profiles=profile_pairs(seed+1000,n)
states=sample_batch(jax.random.split(keys[0],n),profiles,world,.05,.6)
obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles)
logits,_=network.forward(params,obs);choices,_,_=jax.vmap(grid.sample_logits)(jax.random.split(keys[1],n),logits)
step_keys=jax.random.split(keys[2],n);hitter=np.asarray(states.hitter);out=[]
for idx,pace in enumerate(np.asarray(grid.PACE)):
 c=choices.at[:,2].set(idx);actions=jax.vmap(grid.decode)(c,states,profiles)
 for noise in (0.,.25,.5,1.):
  final,info=batch_step(step_keys,states,actions,profiles,world._replace(noise_scale=noise))
  f,i=jax.device_get((final,info));reason=np.asarray(f.reason);launched=np.asarray(i.launched);win=np.asarray(f.winner);net=(reason==int(Reason.NET))&(win==1-hitter);out_fault=(reason==int(Reason.OUT));miss=(reason==int(Reason.MISSED_CONTACT));speeds=np.linalg.norm(np.asarray(i.launch)[:,3:6],axis=-1)*2.23694
  net_depth=np.asarray(actions.target)[:,0][net]
  stats={'pace':round(float(pace),2),'noise':noise,'n':n,'net_faults':int(net.sum()),'out_faults':int(out_fault.sum()),'missed_contacts':int(miss.sum()),'returned':int(np.asarray(i.contact).sum()),'winning_first_shots':int((win==hitter).sum()),'mean_launch_speed_mph':float(speeds[launched].mean()),'speed_limited':int(np.asarray(i.speed_limited).sum()),'mean_inverse_residual_m':float(np.asarray(i.inverse_residual)[launched].mean()),'net_fault_mean_intended_depth_m':float(net_depth.mean()) if net.any() else None}
  out.append(stats);print(json.dumps(stats),flush=True)
payload={'checkpoint_points':meta['cumulative_points'],'matched_first_shot_states':n,'seed':seed,'scope':'Same initial state, intended action other than pace, and random keys. Noise scale applies to both shot execution and receiver perception; faults at net/out arise before return. Noise zero also removes random missed-contact events.', 'results':out,'choice_counts':{'target_depth':np.bincount(np.asarray(choices)[:,0],minlength=4).tolist(),'spin':np.bincount(np.asarray(choices)[:,3],minlength=6).tolist(),'stroke':np.bincount(np.asarray(choices)[:,4],minlength=5).tolist()}}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(payload,indent=2)+'\n')
