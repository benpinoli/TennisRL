"""Independent V11 controller PPO with frozen V10 tactics and fixed point target."""
import argparse,hashlib,json,math,signal,time,os,shutil
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training import controller as c,ppo,checkpoint,domain
from tennisrl.policies import network
from tools.train import sample_pair_batch,source_revision,recover_metrics

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def mirror(source,dest):
    tmp=dest.with_suffix('.tmp');shutil.copyfile(source,tmp);tmp.replace(dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--backup',type=Path,required=True)
    p.add_argument('--tactics',type=Path,required=True);p.add_argument('--points',type=int,default=1000000)
    p.add_argument('--batch',type=int,default=128);p.add_argument('--chunk',type=int,default=8)
    p.add_argument('--seed',type=int,default=51);p.add_argument('--resume',action='store_true');p.add_argument('--timed-run',action='store_true')
    a=p.parse_args();out=a.out;backup=a.backup;out.mkdir(parents=True,exist_ok=True);backup.mkdir(parents=True,exist_ok=True)
    tactics,tmeta=checkpoint.load_policy(a.tactics)
    digest=hashlib.sha256(a.tactics.read_bytes()).hexdigest()
    _,profiles=sample_population(a.seed+1000,44);population=stack_profiles(*profiles)
    world=World(max_shots=24,split_step_mode=4,run_through_mode=int(a.timed_run));key=jax.random.key(a.seed)
    template=jnp.zeros(a.batch,jnp.int32);pairs=sample_pair_batch(key,population,template)
    states=sample_batch(jax.random.split(key,a.batch),pairs,world,coverage=1)
    sample=jax.tree.map(lambda x:x[0],states); pair=jax.tree.map(lambda x:x[0],pairs)
    params=c.initialize(c.features(sample,sample.ball,pair,world).shape[0])
    opt=ppo.adam_init(params);bank=network.bank_from(params,4);count=1;next_slot=1;start=0
    target=math.ceil(a.points/a.batch)
    config=dict(geometry_version=12 if a.timed_run else 11,run_through_mode=int(a.timed_run),split_step_mode=4,policy_model='controller_multinomial',batch=a.batch,chunk=a.chunk,seed=a.seed,tactics_sha256=digest,tactics_points=tmeta['cumulative_points'],intent_labels=c.LABELS,source_revision=source_revision(),target_points=target*a.batch)
    if a.resume:
        params,opt,bank,key,meta=checkpoint.load(out/'latest.npz')
        assert meta['config']['tactics_sha256']==digest and meta['config']['batch']==a.batch and meta['config']['seed']==a.seed and meta['config'].get('run_through_mode',0)==int(a.timed_run)
        start=meta['update'];count=meta['bank_count'];next_slot=meta['bank_next'];recover_metrics(out,start)
    elif (out/'latest.npz').exists():raise ValueError('Use --resume')
    write(out/'config.json',config)
    stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    def status(phase,i,**extra):
        if 'sha256' not in extra and (out/'latest.npz').exists():extra['sha256']=hashlib.sha256((out/'latest.npz').read_bytes()).hexdigest()
        data=dict(phase=phase,points_checkpointed=i*a.batch,target_points=target*a.batch,update=i,pid=os.getpid(),**extra)
        write(out/'status.json',data);write(backup/'status.json',data)
    def save(i):
        meta=dict(config=config,update=i,cumulative_points=i*a.batch,bank_count=count,bank_next=next_slot)
        named=f'checkpoint_{i:05d}.npz';checkpoint.save(out/named,params,opt,bank,key,meta)
        mirror(out/named,out/'latest.npz');mirror(out/named,backup/named);mirror(out/named,backup/'latest.npz')
        status('training',i,sha256=hashlib.sha256((out/named).read_bytes()).hexdigest())
    save(start)
    for i in range(start+1,target+1):
        t=time.perf_counter();key,kp,kr,ks,ko,kb,kroll=jax.random.split(key,7)
        pairs=sample_pair_batch(kp,population,template);episode,surface=domain.sample_world(jax.random.fold_in(kp,1337),world)
        states=sample_batch(jax.random.split(kr,a.batch),pairs,episode,coverage=1)
        sides=jax.random.randint(ks,(a.batch,),0,2)
        opp=jnp.where(jax.random.uniform(ko,(a.batch,))<(.45 if i>=20 else 0.),jax.random.randint(kb,(a.batch,),1,count+1),0)
        final,trace=c.collect(kroll,params,bank,tactics,states,pairs,sides,opp,episode,24,a.chunk)
        data=ppo.dataset_from(final,trace,sides)
        params,opt,stats=c.update(params,opt,data)
        final,trace,sides,opp,stats=jax.device_get((final,trace,sides,opp,stats))
        actor=np.asarray(trace.actor);returned=actor&trace.contact;resolved=final.winner>=0
        fixed=(opp==0)&resolved
        r=dict(update=i,cumulative_points=i*a.batch,seconds=time.perf_counter()-t,
            win_rate=float(np.sum((final.winner==sides)&resolved)/max(1,resolved.sum())),
            versus_fixed=float(np.sum((final.winner==sides)&fixed)/max(1,fixed.sum())),
            controller_decisions=int(actor.sum()),return_fraction=float(returned.sum()/max(1,actor.sum())),
            mean_contact_speed_mps=float(np.sum(trace.receiver_contact_speed*returned)/max(1,returned.sum())),
            forward_contact_fraction=float(np.sum(returned&(trace.receiver_depth_delta<-.20))/max(1,returned.sum())),
            intent_counts=np.bincount(trace.choices[...,0][actor],minlength=c.N_INTENTS).tolist(),
            racket_overlimit=int(trace.racket_overlimit.sum()),physics_steps=int(trace.physics_steps.sum()),**{k:float(v) for k,v in stats.items()})
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        if i==1 or i%25==0:print(json.dumps(r),flush=True)
        if i%20==0:bank=network.bank_set(bank,next_slot,params);count=min(count+1,4);next_slot=(next_slot+1)%4
        if i%25==0 or i==target or stop:save(i)
        if stop:status('paused',i);return
    status('audit',target)
    # Identical independent episodes/RNG and frozen tactical policy; comparison
    # with action-zero learner, same fixed opponent (no historical opponent).
    control=params._replace(actor_w=jnp.zeros_like(params.actor_w),actor_b=jnp.full_like(params.actor_b,-100.).at[0].set(100.))
    results=[]
    for prior in (0,1,2):
        for seed in range(12023,12027):
            k=jax.random.key(seed);kp,kr,ks,kroll=jax.random.split(k,4)
            pairs=sample_pair_batch(kp,population,template);states=sample_batch(jax.random.split(kr,a.batch),pairs,world,coverage=prior)
            sides=jax.random.randint(ks,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32)
            rows=[]; outcomes=[]
            for policy in (control,params):
                f,tr=jax.device_get(c.collect(kroll,policy,bank,tactics,states,pairs,sides,opp,world,24,a.chunk,True))
                outcomes.append(np.where(f.winner<0,-1,(f.winner==np.asarray(sides)).astype(int)));actor=tr.actor;ret=actor&tr.contact
                rows.append(dict(wins=int(np.sum(f.winner==np.asarray(sides))),resolved=int(np.sum(f.winner>=0)),decisions=int(actor.sum()),returns=int(ret.sum()),moving_contacts=int(np.sum(ret&(tr.receiver_contact_speed>2.))),forward_contacts=int(np.sum(ret&(tr.receiver_depth_delta<-.2))),racket_overlimit=int(tr.racket_overlimit.sum())))
            results.append(dict(prior=prior,seed=seed,control=rows[0],learned=rows[1],paired_gain=int(np.sum((outcomes[0]==0)&(outcomes[1]==1))),paired_loss=int(np.sum((outcomes[0]==1)&(outcomes[1]==0))),paired_resolved=int(np.sum((outcomes[0]>=0)&(outcomes[1]>=0)))))
    write(out/'audit.json',results);write(backup/'audit.json',results);status('completed_target',target)
if __name__=='__main__':main()
