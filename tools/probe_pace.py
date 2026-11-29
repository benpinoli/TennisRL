"""Counterfactual pace intervention; does NOT alter the training run."""
from pathlib import Path
import argparse
import json
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,Reason,observe
from tennisrl.training.checkpoint import load_policy
from tennisrl.training import ppo
from tennisrl.policies import network,grid,scripted
from tennisrl.evaluation.rollout import sample_batch
from tools.benchmark_rally import profile_pairs
from tennisrl.evaluation.statistics import paired_action_difference

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',type=Path,default=Path('artifacts/checkpoints/seed43_point_409600.npz'))
parser.add_argument('--out',type=Path,default=Path('runs/pro_spin_multinomial/pace_probe_409600.json'))
args=parser.parse_args()
base,meta=load_policy(args.model)
n=256;seed=13731;world=World(max_shots=24,noise_scale=1.)
keys=jax.random.split(jax.random.key(seed),4);profiles=profile_pairs(seed+1000,n)
states=sample_batch(jax.random.split(keys[0],n),profiles,world,.05,.6)
obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles)
logits,_=network.forward(base,obs)
probs=[np.asarray(jax.nn.softmax(logits[:,a:b],axis=-1)) for a,b in zip(grid.OFFSETS,grid.OFFSETS[1:])]
print('Original pace probabilities',probs[2].mean(0),'recovery depth probabilities',probs[5].mean(0),flush=True)
bank=network.bank_from(base,1);opponents=jnp.full(n,scripted.N_BASELINES,jnp.int32)
lo,hi=grid.OFFSETS[2:4]
variants={'original':base}
for i,pace in enumerate(np.asarray(grid.PACE)):
 # Force just the pace head, leave all depth, direction, spin, family, and recovery choices untouched.
 variants[f'forced_{round(100*float(pace))}']=base._replace(actor_w=base.actor_w.at[:,lo:hi].set(0.),actor_b=base.actor_b.at[lo:hi].set(jnp.full(hi-lo,-30.)).at[lo+i].set(30.))
report={'checkpoint_points':meta['cumulative_points'],'base_snapshots':n,'noise_scale':1.,'opponent':'unchanged same checkpoint','pace_probabilities':probs[2].mean(0).tolist(),'recovery_depth_probabilities':probs[5].mean(0).tolist(),'variants':{}}
wins_reference=[]
for name,param in variants.items():
 wins=[];speeds=[];attempts=[];reasons={r.name:0 for r in Reason};loss_reasons={r.name:0 for r in Reason};resolved=0
 for side in (0,1):
  learner=jnp.full(n,side,jnp.int32)
  final,trace=ppo.collect(keys[1],param,bank,states,profiles,learner,opponents,world,24)
  f,t=jax.device_get((final,trace));winner=np.asarray(f.winner);wins.append(np.where(winner<0,-1,(winner==side).astype(int)));resolved+=int((winner>=0).sum());speeds.extend(np.asarray(t.launch_speed)[np.asarray(t.actor)&np.asarray(t.launched)].tolist());attempts.extend(np.asarray(t.active).sum(0).tolist())
  for r in Reason:
   reasons[r.name]+=int((np.asarray(f.reason)==int(r)).sum());loss_reasons[r.name]+=int(((np.asarray(f.reason)==int(r))&(winner==1-side)).sum())
 w=np.concatenate(wins)
 stats={'win_rate':float((w==1).sum()/max(1,resolved)),'resolved':resolved,'mean_learner_launch_mph':float(np.mean(speeds)*2.23694),'mean_rally_attempts':float(np.mean(attempts)),'terminal_reasons':reasons,'learner_loss_reasons':loss_reasons}
 if name=='original':wins_reference=w
 else:stats['paired_diff_vs_original']=paired_action_difference(w,wins_reference,1)
 report['variants'][name]=stats;print(name,stats,flush=True)
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(report,indent=2)+'\n')
