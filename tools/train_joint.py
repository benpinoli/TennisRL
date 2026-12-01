"""Warm-start joint tactical and receiver PPO; immutable paired checkpoints."""
import argparse,hashlib,json,math,signal,time,os,shutil
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training import joint,controller,ppo,checkpoint,domain
from tennisrl.policies import network,grid
from tools.train import sample_pair_batch,source_revision,recover_metrics

def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def mirror(source,dest):
    tmp=dest.with_suffix('.tmp');shutil.copyfile(source,tmp);tmp.replace(dest)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(final,tr,sides,opp):
    tact,ctrl,flight=tr;actor=tact.actor;recv=ctrl.actor;launch=actor&flight.launched;ret=recv&flight.contact;resolved=final.winner>=0;win=final.winner==sides;fixed=(opp==0)&resolved
    mph=flight.speed[launch]*2.23694
    last=flight.active&(np.arange(flight.active.shape[0])[:,None]==flight.active.sum(0)[None,:]-1)
    winners=launch&last&(final.reason[None,:]==4)&win[None,:]
    wm=flight.speed[winners]*2.23694;lengths=flight.launched.sum(0)
    gr=launch&((flight.stroke==0)|(flight.stroke==1)|(flight.stroke==9));gmph=flight.speed[gr]*2.23694
    return dict(win_rate=float(np.sum(win&resolved)/max(1,resolved.sum())),versus_frozen=float(np.sum(win&fixed)/max(1,fixed.sum())),frozen_points=int(fixed.sum()),
      mean_attempts=float(flight.active.sum()/len(sides)),mean_launches=float(flight.launched.sum()/len(sides)),points_three_launches=int((lengths>=3).sum()),points_five_launches=int((lengths>=5).sum()),learner_launches=int(launch.sum()),
      mean_mph=float(mph.mean()) if len(mph) else None,mean_groundstroke_mph=float(gmph.mean()) if len(gmph) else None,learner_groundstrokes=int(gr.sum()),
      learner_shots_80mph=int((mph>=80).sum()),learner_shots_85mph=int((mph>=85).sum()),learner_unreturned_85mph=int((wm>=85).sum()),learner_max_mph=float(mph.max()) if len(mph) else None,stroke_counts=np.bincount(flight.stroke[launch],minlength=10).tolist(),
      receiver_decisions=int(recv.sum()),returns=int(ret.sum()),moving_contacts=int((ret&(flight.receiver_speed>2.)).sum()),settled_contacts=int((ret&(flight.receiver_speed<.75)).sum()),
      forward_contacts=int((ret&(flight.receiver_depth_delta<-.2)).sum()),mean_contact_speed_mps=float(flight.receiver_speed[ret].mean()) if ret.any() else None,
      controller_intent_counts=np.bincount(ctrl.choices[...,0][recv],minlength=controller.N_INTENTS).tolist(),tactical_choice_counts=[[int(((tact.choices[...,i]==j)&actor).sum()) for j in range(n)] for i,n in enumerate(grid.SIZES)],
      racket_overlimit=int(flight.racket_overlimit.sum()),new_contact_attempts=int((actor&flight.witness_attempt).sum()),new_contact_launches=int((launch&flight.witness_attempt).sum()),physics_steps=int(flight.physics_steps.sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--backup',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--controller',type=Path,required=True);p.add_argument('--points',type=int,default=1_000_000);p.add_argument('--batch',type=int,default=128);p.add_argument('--chunk',type=int,default=8);p.add_argument('--seed',type=int,default=51);p.add_argument('--footwork',type=int,default=6);p.add_argument('--functional-mode',type=int,choices=[1,2,3,4,5],default=None);p.add_argument('--resume',action='store_true');p.add_argument('--no-audit',action='store_true');a=p.parse_args()
    out=a.out;backup=a.backup;out.mkdir(parents=True,exist_ok=True);backup.mkdir(parents=True,exist_ok=True)
    ft,tm=checkpoint.load_policy(a.tactics);fc,cm=checkpoint.load_policy(a.controller)
    t,c=ft,fc;to,co=ppo.adam_init(t),ppo.adam_init(c);tb,cb=network.bank_from(t,4),network.bank_from(c,4);count=1;next_slot=1;start=0
    key=jax.random.key(a.seed);target=math.ceil(a.points/a.batch);world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=a.footwork,functional_mode=a.functional_mode)
    _,profiles=sample_population(a.seed+1000,44);population=stack_profiles(*profiles);template=jnp.zeros(a.batch,jnp.int32)
    config=dict(geometry_version=18 if a.functional_mode is not None else 14,footwork_experiment=a.footwork,split_step_mode=4,run_through_mode=1,policy_model='joint_multinomial',seed=a.seed,batch=a.batch,chunk=a.chunk,tactics_source_points=tm['cumulative_points'],controller_source_points=cm['cumulative_points'],tactics_sha256=sha(a.tactics),controller_sha256=sha(a.controller),target_points=target*a.batch,source_revision=source_revision(),learning_rate=.0008,entropy=.012,epochs=4)
    if a.functional_mode is not None:config["functional_mode"]=a.functional_mode
    manifest=out/'latest.json'
    if a.resume:
        m=json.loads(manifest.read_text());assert m['tactical_sha256']==sha(out/m['tactical']) and m['controller_sha256']==sha(out/m['controller'])
        t,to,tb,key,mt=checkpoint.load(out/m['tactical']);c,co,cb,kc,mc=checkpoint.load(out/m['controller'])
        assert mt==mc and np.array_equal(jax.random.key_data(key),jax.random.key_data(kc))
        old=mt['config'];assert all(old[k]==config[k] for k in ('tactics_sha256','controller_sha256','seed','batch','chunk','footwork_experiment','target_points'))
        assert old.get('functional_mode')==config.get('functional_mode')
        start=mt['update'];count=mt['bank_count'];next_slot=mt['bank_next'];recover_metrics(out,start)
    elif manifest.exists():raise ValueError('Existing checkpoints: use --resume')
    write(out/'config.json',config);stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    def status(phase,i,**extra):
        d=dict(phase=phase,points_checkpointed=i*a.batch,target_points=target*a.batch,update=i,pid=os.getpid(),**extra);write(out/'status.json',d);write(backup/'status.json',d)
    def save(i):
        meta=dict(config=config,update=i,cumulative_points=i*a.batch,bank_count=count,bank_next=next_slot)
        tn=f'tactical_{i:05d}.npz';cn=f'controller_{i:05d}.npz'
        checkpoint.save(out/tn,t,to,tb,key,meta);checkpoint.save(out/cn,c,co,cb,key,meta)
        for name in (tn,cn):mirror(out/name,backup/name)
        m=dict(update=i,points=i*a.batch,tactical=tn,controller=cn,tactical_sha256=sha(out/tn),controller_sha256=sha(out/cn))
        # Both complete before manifest is committed; immutable names are the resume source.
        write(manifest,m);write(backup/'latest.json',m)
        for name,f in [('tactical-latest.npz',tn),('controller-latest.npz',cn)]:
            mirror(out/f,out/name);mirror(out/f,backup/name)
        status('training',i,**{k:v for k,v in m.items() if k not in ('update','points')})
    save(start)
    for i in range(start+1,target+1):
        tic=time.perf_counter();key,kp,kr,ks,ko,kb,kl=jax.random.split(key,7)
        pairs=sample_pair_batch(kp,population,template);episode,surface=domain.sample_world(jax.random.fold_in(kp,1337),world)
        states=sample_batch(jax.random.split(kr,a.batch),pairs,episode,coverage=1);sides=jax.random.randint(ks,(a.batch,),0,2)
        q=jax.random.uniform(ko,(a.batch,));hist=(q<.45)&(i>=20)
        base=jnp.where(q<.70,0,jnp.where(q<.85,1,jax.random.randint(jax.random.fold_in(ko,1),(a.batch,),2,6)))
        opp=jnp.where(hist,jax.random.randint(kb,(a.batch,),0,count)+joint.HISTORY_START,base)
        final,tr=joint.collect(kl,t,c,tb,cb,ft,fc,states,pairs,sides,opp,episode,24,a.chunk)
        td=ppo.dataset_from(final,tr[0],sides);cd=ppo.dataset_from(final,tr[1],sides)
        t,to,ts=ppo.update(t,to,td);c,co,cs=controller.update(c,co,cd)
        f,h,side,op,ts,cs=jax.device_get((final,tr,sides,opp,ts,cs))
        row=metrics(f,h,side,op);row.update(update=i,cumulative_points=i*a.batch,seconds=time.perf_counter()-tic)
        row.update({'tactical_'+k:float(v) for k,v in ts.items()});row.update({'controller_'+k:float(v) for k,v in cs.items()})
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if i==start+1 or i%25==0:print(json.dumps(row),flush=True)
        if i%20==0:tb=network.bank_set(tb,next_slot,t);cb=network.bank_set(cb,next_slot,c);count=min(count+1,4);next_slot=(next_slot+1)%4
        if i%25==0 or i==target or stop:save(i)
        if stop:status('paused',i);return
    if not a.no_audit:
        status('audit',target);rows=[]
        for prior in (0,1,2):
            for seed in range(12023,12027):
                k=jax.random.key(seed);kp,kr,ks,kl=jax.random.split(k,4);pairs=sample_pair_batch(kp,population,template);states=sample_batch(jax.random.split(kr,a.batch),pairs,world,coverage=prior);sides=jax.random.randint(ks,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32);r=[];wins=[]
                for tp,cp in ((ft,fc),(t,c)):
                    f,tr=jax.device_get(joint.collect(kl,tp,cp,tb,cb,ft,fc,states,pairs,sides,opp,world,24,a.chunk))
                    r.append(metrics(f,tr,np.asarray(sides),np.asarray(opp)));wins.append(np.where(f.winner<0,-1,(f.winner==np.asarray(sides)).astype(int)))
                valid=(wins[0]>=0)&(wins[1]>=0);d=wins[1][valid]-wins[0][valid]
                rows.append(dict(prior=prior,seed=seed,control=r[0],learned=r[1],paired_gain=int(np.sum(d==1)),paired_loss=int(np.sum(d==-1)),paired_n=int(valid.sum())))
        write(out/'audit.json',rows);write(backup/'audit.json',rows)
    status('completed_target',target)
if __name__=='__main__':main()
