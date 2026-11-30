"""Held-out distribution and physical audit, not a tactical reward."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training import ppo,checkpoint
from tennisrl.policies import scripted,network
from tennisrl.players.profiles import Stroke
from tools.benchmark_rally import profile_pairs


def distribution(x):
    x=np.asarray(x,float)
    if not len(x):return {'count':0,'mean':None,'median':None,'p90':None,'p99':None,'max':None}
    return {'count':len(x),'mean':float(x.mean()),'median':float(np.median(x)),'p90':float(np.quantile(x,.9)),
            'p99':float(np.quantile(x,.99)),'max':float(x.max())}


def measure(key,params,states,profiles,world,opponent):
    n=states.ball.shape[0];sides=jax.random.randint(jax.random.fold_in(key,1),(n,),0,2,dtype=jnp.int32)
    opponents=jnp.full(n,scripted.N_BASELINES if opponent=='self' else int(scripted.Baseline[opponent.upper()]),jnp.int32)
    final,trace=ppo.collect(jax.random.fold_in(key,2),params,network.bank_from(params,1),states,profiles,sides,opponents,world,world.max_shots)
    final,t,sides=jax.device_get((final,trace,sides));actor=t.active if opponent=='self' else t.actor
    launched=actor&t.launched;mph=t.launch_speed*2.23694;spin=t.launch_topspin
    last=t.active&(np.arange(t.active.shape[0])[:,None]==t.active.sum(0)[None,:]-1)
    # Unreturned, in-court final strikes. Includes balls an opponent fails to
    # reach; an outright clean winner cannot be established without tracking.
    winner=last&launched&(final.reason[None,:]==int(Reason.DOUBLE_BOUNCE))
    result=dict(points=n,point_win_rate=float((final.winner==sides).sum()/max(1,(final.winner>=0).sum())),
       unresolved=float((final.winner<0).mean()),attempt_distribution=distribution(t.active.sum(0)),
       return_fraction=float((actor&t.contact).sum()/max(1,launched.sum())),
       shot_speed_mph=distribution(mph[launched]),signed_topspin_rpm=distribution(spin[launched]),
       positive_topspin_rpm=distribution(spin[launched&(spin>0)]),
       unreturned_shot_speed_mph=distribution(mph[winner]),shots_80mph=int((launched&(mph>=80)).sum()),
       shots_85mph=int((launched&(mph>=85)).sum()),unreturned_80mph=int((winner&(mph>=80)).sum()),
       unreturned_85mph=int((winner&(mph>=85)).sum()),
       racket_limited_fraction=float((actor&t.racket_limited).sum()/max(1,actor.sum())),
       racket_infeasible_fraction=float((actor&~t.racket_feasible).sum()/max(1,actor.sum())),
       racket_overlimit_count=int((launched&(t.racket_speed>t.racket_limit+1e-3)).sum()),
       terminal_reasons={r.name:int((final.reason==int(r)).sum()) for r in Reason})
    result['stroke_speed_mph']={s.name:distribution(mph[launched&(t.stroke==int(s))]) for s in Stroke}
    result['stroke_topspin_rpm']={s.name:distribution(spin[launched&(t.stroke==int(s))]) for s in Stroke}
    z=t.observations[...,2]*3.;h=t.observations[...,33]*2.;height=z/np.maximum(h,.1)
    prep=t.observations[...,30];vz=t.observations[...,5]*30.
    result['contact_height_speed_mph']={name:distribution(mph[launched&(height>=lo)&(height<hi)]) for name,lo,hi in [('low',0,.42),('waist',.42,.8),('high',.8,1.05),('overhead',1.05,10.)]}
    result['preparation_speed_mph']={name:distribution(mph[launched&(prep>=lo)&(prep<hi)]) for name,lo,hi in [('compact',0,.25),('partial',.25,.43),('full',.43,10.)]}
    result['apex_speed_mph']=distribution(mph[launched&(np.abs(vz)<1.)])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--points',type=int,default=512);p.add_argument('--seed',type=int,default=12023);p.add_argument('--opponent',choices=['self','safe','adaptive','deep','angle'],default='self');p.add_argument('--out',type=Path);p.add_argument('--noise',type=float,default=1.);p.add_argument('--execution-model',choices=['native','v7','v8'],default='native');p.add_argument('--split-step-mode',type=int,choices=[0,1,2,3,4]);args=p.parse_args()
    params,meta=checkpoint.load_policy(args.model)
    native=int(meta.get("config",{}).get("geometry_version",7)>=8)
    model=native if args.execution_model=="native" else int(args.execution_model=="v8")
    split=meta.get("config",{}).get("split_step_mode",0) if args.split_step_mode is None else args.split_step_mode
    world=World(max_shots=24,noise_scale=args.noise,lateral_noise_model=model,split_step_mode=split)
    profiles=profile_pairs(args.seed+1000,args.points);key=jax.random.key(args.seed);keys=jax.random.split(key,args.points)
    outputs={}
    for name,wide in [('standard',0),('mixed',1),('stress',2)]:
        states=sample_batch(keys,profiles,world,.05,.65,wide)
        outputs[name]=measure(key,params,states,profiles,world,args.opponent)
        print(name,'point attempts',outputs[name]['attempt_distribution'],'85+ mph unreturned',outputs[name]['unreturned_85mph'],flush=True)
    payload={'checkpoint_points':meta.get('cumulative_points'),'seed':args.seed,'noise':args.noise,'lateral_noise_model':model,'split_step_mode':split,'opponent':args.opponent,'scope':'Synthetic held-out points, no selection; unreturned final strike is a proxy for winner. Physical and statistical validation against tracking is not complete.','results':outputs}
    if args.out:args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(payload,indent=2)+'\n')
    else:print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
