"""Audit shot speeds by the fixed synthetic population; held-out point states."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason,stack_profiles
from tennisrl.players.profiles import sample_population,Stroke
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training import ppo,checkpoint
from tennisrl.policies import network,scripted
from tennisrl.physics import HARD,CLAY,GRASS


def jsonable(x):
    if hasattr(x,'_asdict'):return {k:jsonable(v) for k,v in x._asdict().items()}
    if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--chunks',type=int,default=8);p.add_argument('--batch',type=int,default=512);p.add_argument('--seed',type=int,default=88021);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    params,meta=checkpoint.load_policy(args.model);cfg=meta['config'];labels,players=sample_population(cfg['seed']+1000,cfg['population'],fatigue_response_spread=cfg.get('fatigue_response_spread',0.))
    population=stack_profiles(*players);n=len(players);keys=jax.random.split(jax.random.key(args.seed),args.chunks)
    result=[{'player_id':i,'archetype':labels[i],'launches':0,'mph_sum':0.,'max_mph':0.,'launches_80':0,'launches_85':0,'unreturned_85':0,'unreturned_80':0,'forehand_85':0,'backhand_85':0} for i in range(n)]
    roster=[{'player_id':i,'archetype':labels[i],**jsonable(prof)} for i,prof in enumerate(players)]
    bank=network.bank_from(params,1);opponents=jnp.full(args.batch,scripted.N_BASELINES,jnp.int32)
    for b,k in enumerate(keys):
        # Stratify the first side across the exact training roster; pair with
        # randomly chosen profiles. Both use the same current policy.
        k0,k1,k2,k3=jax.random.split(k,4);first=(jnp.arange(args.batch)+b*args.batch)%n
        second=jax.random.randint(k0,(args.batch,),0,n);ids=jnp.stack((first,second),axis=1)
        profiles=jax.tree.map(lambda a:a[ids],population)
        world=World(surface=(HARD,CLAY,GRASS)[b%3],max_shots=24,noise_scale=1.)
        states=sample_batch(jax.random.split(k1,args.batch),profiles,world,.05,.65,b%2)
        learner=jax.random.randint(k2,(args.batch,),0,2,dtype=jnp.int32)
        final,t=ppo.collect(k3,params,bank,states,profiles,learner,opponents,world,24)
        f,t,ids,learner=jax.device_get((final,t,ids,learner))
        hitter=np.where(t.actor,learner[None,:],1-learner[None,:]);pid=np.take_along_axis(ids[None,:,:],hitter[...,None],axis=-1)[...,0]
        launch=t.active&t.launched;mph=t.launch_speed*2.23694
        last=t.active&(np.arange(t.active.shape[0])[:,None]==t.active.sum(0)[None,:]-1)
        winner=last&launch&(f.reason[None,:]==int(Reason.DOUBLE_BOUNCE))
        for i,d in enumerate(result):
            m=launch&(pid==i);s=mph[m];d['launches']+=int(m.sum());d['mph_sum']+=float(s.sum());d['max_mph']=max(d['max_mph'],float(s.max()) if len(s) else 0.);d['launches_80']+=int((m&(mph>=80)).sum());d['launches_85']+=int((m&(mph>=85)).sum());d['unreturned_85']+=int((winner&m&(mph>=85)).sum());d['unreturned_80']+=int((winner&m&(mph>=80)).sum());d['forehand_85']+=int((m&(mph>=85)&(t.stroke==int(Stroke.FOREHAND))).sum());d['backhand_85']+=int((m&(mph>=85)&(t.stroke==int(Stroke.BACKHAND))).sum())
        print('Chunk',b+1,'launches85',sum(x['launches_85'] for x in result),flush=True)
    archetypes=[]
    for label in sorted(set(labels)):
        rows=[x for x in result if x['archetype']==label]
        total=sum(r['launches'] for r in rows)
        archetypes.append({'archetype':label,'launches':total,'mean_mph':sum(r['mph_sum'] for r in rows)/max(1,total),'max_mph':max(r['max_mph'] for r in rows),**{k:sum(r[k] for r in rows) for k in ('launches_80','launches_85','unreturned_85','unreturned_80','forehand_85','backhand_85')}})
    for row in result:row['mean_mph']=row.pop('mph_sum')/max(1,row['launches'])
    payload={'checkpoint_points':meta['cumulative_points'],'point_count':args.chunks*args.batch,'scope':'Exact fixed training profiles, independent held-out synthetic contact states, shared policy vs itself; not identities of historic training shots.', 'player_results':result,'archetype_results':archetypes,'roster':roster}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(payload,indent=2)+'\n')
    roster_csv=args.out.with_name('racket-v4-player-roster.csv')
    with roster_csv.open('w',newline='') as f:
        fields=['player_id','archetype','height_m','mass_kg','wingspan_m','sprint_mph','acceleration_m_s2','reaction_s','forehand_ceiling_mph','backhand_ceiling_mph','forehand_reference_rpm','backhand_reference_rpm','racket_head_max_m_s','forehand_preference']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,prof in enumerate(players):
            b=prof.body;s=prof.strokes;w.writerow(dict(player_id=i,archetype=labels[i],height_m=round(b.height,3),mass_kg=round(b.mass,2),wingspan_m=round(b.wingspan,3),sprint_mph=round(b.max_speed*2.23694,2),acceleration_m_s2=round(b.acceleration,2),reaction_s=round(b.reaction_time,3),forehand_ceiling_mph=round(float(s.max_speed[0])*2.23694,2),backhand_ceiling_mph=round(float(s.max_speed[1])*2.23694,2),forehand_reference_rpm=round(float(s.topspin_reference[0]),1),backhand_reference_rpm=round(float(s.topspin_reference[1]),1),racket_head_max_m_s=round(b.racket_max_speed,2),forehand_preference=round(prof.forehand_preference,3)))
    for r in sorted(archetypes,key=lambda x:-x['launches_85']):print(r,flush=True)

if __name__=='__main__':main()
