"""Frozen-policy paired split-step pilot; no learning and no checkpoint mutation."""
import argparse,json,statistics,time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World
from tennisrl.training import checkpoint,ppo
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import scripted,network
from tools.benchmark_rally import profile_pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seeds',type=int,nargs='+',default=[74129,74130,74131,74132,74133,74134])
    p.add_argument('--modes',type=int,nargs='+',default=[0,1,2,3]);args=p.parse_args()
    params,meta=checkpoint.load_policy(args.model);bank=network.bank_from(params,1)
    world=World(max_shots=24);b=args.batch
    supports=hasattr(world,'split_step_mode')
    if not supports and args.modes!=[0]:p.error('Legacy simulator supports only mode 0')
    def w(mode):return world._replace(split_step_mode=mode) if supports else world
    cases=[]
    for i,seed in enumerate(args.seeds):
        prior=i%3;key=jax.random.key(seed);k1,k2,k3=jax.random.split(key,3)
        profiles=profile_pairs(seed+1000,b)
        states=sample_batch(jax.random.split(k1,b),profiles,world,.05,.65,prior)
        sides=jax.random.randint(k2,(b,),0,2,dtype=jnp.int32)
        opp=jnp.full(b,scripted.N_BASELINES,jnp.int32)
        cases.append((seed,prior,k3,states,profiles,sides,opp))
    def call(c,mode):
        _,_,key,states,profiles,sides,opp=c
        return ppo.collect(key,params,bank,states,profiles,sides,opp,w(mode),24,8,True)
    jax.block_until_ready(call(cases[0],args.modes[0]))
    results={m:[] for m in args.modes};first={}
    # Interleave modes to limit timing-order confounding.
    for c in cases:
        for mode in args.modes:
            start=time.perf_counter();f,t=jax.block_until_ready(call(c,mode));elapsed=time.perf_counter()-start
            f,t=jax.device_get((f,t));launch=t.launched&t.active;contact=t.contact&launch
            row={'seed':c[0],'prior':c[1],'points':b,'seconds':elapsed,'launches':int(launch.sum()),
                 'contacts':int(contact.sum()),'first_launches':int(launch[0].sum()),'first_contacts':int(contact[0].sum()),
                 'attempts':int(t.active.sum()),'racket_violations':int((launch&(t.racket_speed>t.racket_limit+1e-3)).sum()),
                 '80mph_launches':int((launch&(t.launch_speed*2.23694>=80)).sum()),
                 'physics_steps':int(t.physics_steps.sum())}
            if mode==args.modes[0]:first[c[0]]=(t.choices[0],launch[0],t.launch_speed[0],contact[0])
            ref=first[c[0]];row['first_choice_differences']=int(np.any(t.choices[0]!=ref[0],axis=-1).sum())
            row['first_launch_differences']=int((launch[0]!=ref[1]).sum())
            row['first_contact_gains']=int((contact[0]&~ref[3]).sum())
            row['first_contact_losses']=int((~contact[0]&ref[3]).sum())
            results[mode].append(row)
            print(mode,c[0],row['first_contacts'],'/',row['first_launches'],'time',round(elapsed,3),flush=True)
    report={'checkpoint_points':meta['cumulative_points'],'device':str(jax.devices()[0]),
            'scope':'Same frozen V8 policy, state and PRNG, 3 synthetic priors. Mode 0=legacy; 1=joint pulse+earlier motor onset; 2=pulse with traction-limited boost only; 3=onset only; 4=active first stride. Timing excludes compile, includes rollout and synchronization; no PPO update.',
            'results':{}}
    for m,rs in results.items():
        sumk=lambda k:sum(r[k] for r in rs)
        report['results'][str(m)]={'points':sumk('points'),'points_per_s':sumk('points')/sumk('seconds'),
          'median_batch_s':statistics.median(r['seconds'] for r in rs),'first_return_fraction':sumk('first_contacts')/sumk('first_launches'),
          'return_fraction':sumk('contacts')/sumk('launches'),'mean_attempts':sumk('attempts')/sumk('points'),'physics_steps_per_s':sumk('physics_steps')/sumk('seconds'),
          'first_contact_gains':sumk('first_contact_gains'),'first_contact_losses':sumk('first_contact_losses'),
          'first_choice_differences':sumk('first_choice_differences'),'first_launch_differences':sumk('first_launch_differences'),
          'racket_violations':sumk('racket_violations'),'batches':rs}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
