import json,time,pathlib,numpy as np,jax,jax.numpy as jnp
from tennisrl.training import ppo,checkpoint,domain
from tennisrl.players.profiles import sample_population
from tennisrl.env.state import World,stack_profiles
from tennisrl.env import rally
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import scripted
from tools.train import sample_pair_batch
run=pathlib.Path('/workspace/TennisRL-v7/runs/racket_v7_scale');files=sorted(run.glob('checkpoint_*.npz'));model=files[-1];params,opt,bank,key,meta=checkpoint.load(model);cfg=meta['config'];batch=cfg['batch'];world=World(max_shots=cfg['horizon'],intercept_mode=2,noise_scale=cfg['noise'],lateral_noise_model=0);_,profiles=sample_population(cfg['seed']+1000,cfg['population'],fatigue_response_spread=cfg['fatigue_response_spread']);population=stack_profiles(*profiles)
_,kp,kr,ks,ko,kh,kb,kroll=jax.random.split(key,8);pairs=sample_pair_batch(kp,population,jnp.zeros(batch,jnp.int32));ew,_=domain.sample_world(jax.random.fold_in(kp,1337),world);states=sample_batch(jax.random.split(kr,batch),pairs,ew,coverage=1);sides=jax.random.randint(ks,(batch,),0,2,dtype=jnp.int32);base=jax.random.randint(ko,(batch,),0,scripted.N_BASELINES-1,dtype=jnp.int32);history=jax.random.uniform(kh,(batch,))<cfg['historical_fraction'];ids=jax.random.randint(kb,(batch,),0,meta['bank_count'],dtype=jnp.int32);opponents=jnp.where(history,ids+scripted.N_BASELINES,base)
args=(kroll,params,bank,states,pairs,sides,opponents,ew,cfg['horizon'])

def grouped(chunk):
 def forward(keys,states,actions,profiles,world):
    n=states.done.shape[0];order=jnp.argsort(states.done.astype(jnp.int32),stable=True)
    def pack(x):return x[order].reshape((n//chunk,chunk)+x.shape[1:])
    grouped=jax.tree.map(pack,(keys,states,actions,profiles))
    def take(g):
      k,s,a,p=g
      return jax.lax.cond(jnp.any(~s.done),lambda _:rally.batch_step(k,s,a,p,world),lambda _:(s,jax.vmap(rally._empty_info)(s)),None)
    result=jax.lax.map(take,grouped);inv=jnp.argsort(order)
    return jax.tree.map(lambda x:x.reshape((n,)+x.shape[2:])[inv],result)
 return forward

def verify(a,b):
 differences=[];exact=True
 for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)):
  u,v=np.asarray(x),np.asarray(y);same=np.array_equal(u,v,equal_nan=True);exact&=same
  if not same:
   if u.dtype.kind in 'biu':differences.append({'dtype':str(u.dtype),'shape':u.shape,'count':int(np.sum(u!=v))})
   elif not np.allclose(u,v,rtol=1e-5,atol=1e-5,equal_nan=True):differences.append({'dtype':str(u.dtype),'shape':u.shape,'max_abs':float(np.nanmax(np.abs(u-v)))})
 return {'bitwise_equal':bool(exact),'equivalent':not differences,'differences':differences}
report={'checkpoint':meta['cumulative_points'],'batch':batch,'variants':[]};ref=None
for name,fn in [('baseline',rally.batch_step),('active_sorted_chunk16',grouped(16)),('active_sorted_chunk32',grouped(32)),('active_sorted_chunk8',grouped(8))]:
 ppo.batch_step=fn;ppo.collect.clear_cache();t=time.perf_counter();first=jax.block_until_ready(ppo.collect(*args));warm=time.perf_counter()-t
 times=[]
 for _ in range(2):
  t=time.perf_counter();result=jax.block_until_ready(ppo.collect(*args));times.append(time.perf_counter()-t)
 if ref is None:ref=jax.device_get(result)
 check=verify(ref,result);row={'variant':name,'warmup_s':warm,'times_s':times,'median_s':float(np.median(times)),'points_per_s':batch/np.median(times),**check};report['variants'].append(row);print(json.dumps(row),flush=True);pathlib.Path('/workspace/TennisRL-v7/runs/diagnostics/batch_compaction.json').write_text(json.dumps(report,indent=2)+'\n')
