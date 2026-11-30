import json, numpy as np, jax,jax.numpy as jnp
from pathlib import Path
from tennisrl.training import ppo,checkpoint,domain
from tennisrl.players.profiles import sample_population
from tennisrl.env.state import World,stack_profiles,observe
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import network,grid,scripted
from tools.train import sample_pair_batch
from tools.hypothesis_probe import control_batch
run=Path('runs/racket_v7_scale');file=run/'checkpoint_00300.npz';params,opt,bank,key,meta=checkpoint.load(file);cfg=meta['config'];b=cfg['batch'];world=World(max_shots=cfg['horizon'],intercept_mode=2,noise_scale=cfg['noise'],lateral_noise_model=0);_,profiles=sample_population(cfg['seed']+1000,cfg['population'],fatigue_response_spread=cfg['fatigue_response_spread']);population=stack_profiles(*profiles)
_,kp,kr,ks,ko,kh,kb,kroll=jax.random.split(key,8);pairs=sample_pair_batch(kp,population,jnp.zeros(b,jnp.int32));ew,_=domain.sample_world(jax.random.fold_in(kp,1337),world);states=sample_batch(jax.random.split(kr,b),pairs,ew,coverage=1);sides=jax.random.randint(ks,(b,),0,2,dtype=jnp.int32);baseline=jax.random.randint(ko,(b,),0,scripted.N_BASELINES-1,dtype=jnp.int32);historic=jax.random.uniform(kh,(b,))<cfg['historical_fraction'];bid=jax.random.randint(kb,(b,),0,meta['bank_count'],dtype=jnp.int32);opponents=jnp.where(historic,bid+scripted.N_BASELINES,baseline)
final,trace=ppo.collect(kroll,params,bank,states,pairs,sides,opponents,ew,cfg['horizon']);data=ppo.dataset_from(final,trace,sides)
# Same initial actor, same immutable rollout, same Adam state; no live modifications.
obs_probe=[]
for prep in (.25,.65):
 ss=control_batch(states,pairs,.62,prep,0);obs_probe.append(jax.vmap(lambda s,p:observe(s,p,s.hitter,world=ew))(ss,pairs))
lo,hi=grid.OFFSETS[4],grid.OFFSETS[5]
def probs(p):
 return [np.asarray(jax.nn.softmax(network.forward(p,obs)[0][:,lo:hi],axis=-1)).mean(0).tolist() for obs in obs_probe]
report={'checkpoint_points':meta['cumulative_points'],'learner_decisions':int(data.mask.sum()),'baseline_probe_probs':probs(params),'stroke_grid_labels':['auto','slice','drop','lob','flick','volley','half_volley','overhead'],'probe_preparation_s':[.25,.65],'variants':[]}
for rate in (.0004,.0008,.0016,.0032):
 new,_,st=ppo.update(params,opt,data,ppo.PPOConfig(learning_rate=rate,entropy_weight=cfg['entropy']),cfg['epochs']);st=jax.device_get(st);row={'learning_rate':rate, **{k:float(v) for k,v in st.items()},'probe_probs':probs(new)};report['variants'].append(row);print(json.dumps(row),flush=True)
Path('runs/diagnostics/learning_rate_probe.json').write_text(json.dumps(report,indent=2)+'\n')
