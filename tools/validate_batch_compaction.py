"""Paired benchmark from separate validation seeds. No live modifications."""
import json,time,pathlib,numpy as np,jax,jax.numpy as jnp
from tennisrl.training import ppo,checkpoint,domain
from tennisrl.players.profiles import sample_population
from tennisrl.env.state import World,stack_profiles
from tennisrl.env import rally
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import scripted
from tools.train import sample_pair_batch
run=pathlib.Path('/workspace/TennisRL-v7/runs/racket_v7_scale');model=run/'checkpoint_01650.npz';params,opt,bank,_,meta=checkpoint.load(model);cfg=meta['config'];batch=cfg['batch'];world=World(max_shots=cfg['horizon'],intercept_mode=2,noise_scale=cfg['noise'],lateral_noise_model=0);_,profiles=sample_population(cfg['seed']+1000,cfg['population'],fatigue_response_spread=cfg['fatigue_response_spread']);population=stack_profiles(*profiles)
def args(seed):
 key=jax.random.key(seed);_,kp,kr,ks,ko,kh,kb,kroll=jax.random.split(key,8);pairs=sample_pair_batch(kp,population,jnp.zeros(batch,jnp.int32));ew,_=domain.sample_world(jax.random.fold_in(kp,1337),world);states=sample_batch(jax.random.split(kr,batch),pairs,ew,coverage=1);sides=jax.random.randint(ks,(batch,),0,2,dtype=jnp.int32);base=jax.random.randint(ko,(batch,),0,scripted.N_BASELINES-1,dtype=jnp.int32);history=jax.random.uniform(kh,(batch,))<cfg['historical_fraction'];ids=jax.random.randint(kb,(batch,),0,meta['bank_count'],dtype=jnp.int32);opponents=jnp.where(history,ids+scripted.N_BASELINES,base);return (kroll,params,bank,states,pairs,sides,opponents,ew,cfg['horizon'])

def grouped(chunk):
 def forward(keys,states,actions,profiles,world):
    n=states.done.shape[0];order=jnp.argsort(states.done.astype(jnp.int32),stable=True)
    def pack(x):return x[order].reshape((n//chunk,chunk)+x.shape[1:])
    packed=jax.tree.map(pack,(keys,states,actions,profiles))
    def take(g):
      k,s,a,p=g
      return jax.lax.cond(jnp.any(~s.done),lambda _:rally.batch_step(k,s,a,p,world),lambda _:(s,jax.vmap(rally._empty_info)(s)),None)
    result=jax.lax.map(take,packed);inv=jnp.argsort(order)
    return jax.tree.map(lambda x:x.reshape((n,)+x.shape[2:])[inv],result)
 return forward
# Predeclared equivalence gates: exact first intentions; no racket budget violations;
# final winner disagreements <=2%, mean rally delta <=0.06, legal launch share
# delta <=2 percentage points. Numeric equality is NOT presumed.
seeds=list(range(53120,53126));aa=[args(s) for s in seeds];results={};times={}
for name,func in [('baseline',rally.batch_step),('compact8',grouped(8))]:
 ppo.batch_step=func;ppo.collect.clear_cache();jax.block_until_ready(ppo.collect(*aa[0]));rows=[];ts=[]
 for i,a in enumerate(aa):
  t=time.perf_counter();f,tr=jax.block_until_ready(ppo.collect(*a));ts.append(time.perf_counter()-t);rows.append(jax.device_get((f,tr)));print(name,seeds[i],round(ts[-1],3),flush=True)
 results[name]=rows;times[name]=ts
records=[];win_mismatch=0;attempt_diffs=[];total_launched=[0,0];total_attempts=[0,0];over=[0,0];first_choices=0
for seed,(f,t),(g,u) in zip(seeds,results['baseline'],results['compact8']):
 win=int((f.winner!=g.winner).sum());win_mismatch+=win;first=int(np.any(t.choices[0]!=u.choices[0],axis=-1).sum());first_choices+=first;d=u.active.sum(axis=0)-t.active.sum(axis=0);attempt_diffs.extend(d.tolist())
 for i,v in enumerate((t,u)):
  total_launched[i]+=int((v.active&v.launched).sum());total_attempts[i]+=int(v.active.sum());over[i]+=int((v.launched&(v.racket_speed>v.racket_limit+1e-3)).sum())
 records.append({'seed':seed,'winner_mismatches':win,'first_choice_mismatches':first,'first_launch_mismatches':int((t.launched[0]!=u.launched[0]).sum()),'first_contact_mismatches':int((t.contact[0]!=u.contact[0]).sum()),'first_launch_max_speed_error_mps':float(np.max(np.abs(t.launch_speed[0]-u.launch_speed[0]))),'mean_attempt_delta':float(np.mean(d)),'changed_point_lengths':int((d!=0).sum())})
n=len(seeds)*batch;delta=float(np.mean(attempt_diffs));launch_delta=total_launched[1]/total_attempts[1]-total_launched[0]/total_attempts[0];passed=win_mismatch/n<=.02 and abs(delta)<=.06 and abs(launch_delta)<=.02 and first_choices==0 and max(over)==0
report={'checkpoint':meta['cumulative_points'],'points':n,'seeds':seeds,'times_s':times,'median_points_per_s':{k:batch/float(np.median(v)) for k,v in times.items()},'winner_disagreements':win_mismatch,'winner_disagreement_fraction':win_mismatch/n,'first_choice_disagreements':first_choices,'mean_attempt_delta':delta,'launch_fraction_delta':launch_delta,'racket_overlimit':over,'passes_predeclared_gates':bool(passed),'paired_batches':records};print(json.dumps(report,indent=2),flush=True);pathlib.Path('/workspace/TennisRL-v7/runs/diagnostics/batch_compaction_validation.json').write_text(json.dumps(report,indent=2)+'\n')
