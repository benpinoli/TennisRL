"""Curate actual frozen-policy V18 points; no fabricated joint animation."""
import argparse,json
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,observe,stack_profiles
from tennisrl.env.rally import _stage_attempt,_stage_flight
from tennisrl.players.profiles import sample_population
from tennisrl.players import functional,strike_zone
from tennisrl.players.fatigue import effective_body
from tennisrl.training import checkpoint,controller
from tennisrl.policies import network,grid,scripted
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tools.train import sample_pair_batch

@jax.jit
def screen(keys,states,pairs,t,c,w):
    def one(g):
        key,s,p=g
        def cond(g):return ~g[1].done
        def body(g):
            key,s,n,ex,mx=g;key,k1,k2=jax.random.split(key,3);log,_=network.forward(t,observe(s,p,s.hitter,world=w));ch=grid.sample_logits(k1,log,False,t.action_w)[0];a=grid.decode(ch,s,p,w)
            old,_=strike_zone.matching_options(s.positions[s.hitter],s.ball[:3],jax.tree.map(lambda v:v[s.hitter],p).body,s.fatigue[s.hitter],p.handedness[s.hitter],s.hitter,s.incoming_bounces,jnp,jax.tree.map(lambda v:v[s.hitter],p).fatigue,w.ball.radius)
            ok,st,fkey,fb,info=_stage_attempt(k2,s,a,p,w);x=controller.features(st,info.launch,p,w);log,_=controller.forward(c,x);intent=jax.random.categorical(jax.random.fold_in(k2,421),log).astype(jnp.int32)
            next_state=jax.lax.cond(ok,lambda _:_stage_flight(fkey,st,a,p,w,info,intent)[0],lambda _:fb,None)
            return key,next_state,n+ok.astype(jnp.int32),ex+(ok&(~jnp.any(old))).astype(jnp.int32),jnp.maximum(mx,jnp.where(ok,jnp.linalg.norm(info.launch[3:6]),0.))
        _,f,n,ex,mx=jax.lax.while_loop(cond,body,(key,s,jnp.int32(0),jnp.int32(0),jnp.float32(0.)))
        return n,ex,mx,f.winner
    return jax.lax.map(one,(keys,states,pairs))

def polygons(frame,profiles,world):
    b=np.asarray(frame['ball']);out=[]
    for player,p in enumerate(profiles):
        fat=np.asarray(frame['fatigue'][player]);pos=np.asarray(frame['players'][player]);bounce=frame['bounces']
        off,ww,dd,valid,k=functional.regions(b[2],p.body,fat,p.handedness,player,bounce,np,p.fatigue,world.ball.radius,True)
        old,ow,*_=strike_zone.options(b[2],p.body,fat,p.handedness,player,bounce,np,p.fatigue,world.ball.radius);body=effective_body(p.body,fat,p.fatigue,np)
        rad2=np.tile(old[:,0]**2+np.maximum(np.abs(old[:,1])+ow/2-body.shoulder_width/2,0.)**2,2)
        for i in np.flatnonzero(valid):
            x=np.linspace(off[i,0]-dd[i]/2,off[i,0]+dd[i]/2,9);limit=body.shoulder_width/2+np.sqrt(np.maximum(rad2[i]-x*x,0.))
            low=np.maximum(off[i,1]-ww[i]/2,-limit);high=np.minimum(off[i,1]+ww[i]/2,limit);good=(low<=high)&(x*x<=rad2[i]+1e-6)
            if good.sum()<2:continue
            pts=np.r_[np.stack((x[good],low[good]),axis=1),np.stack((x[good][::-1],high[good][::-1]),axis=1)]+pos
            out.append([player,int(k[i]),np.round(pts,4).tolist()])
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tactics','controller','out','json'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--n',type=int,default=192);p.add_argument('--seed',type=int,default=108301);p.add_argument('--mode',type=int,default=4);a=p.parse_args()
    t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);_,pp=sample_population(1051,44);pop=stack_profiles(*pp)
    w=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,functional_mode=a.mode);kp,ks,kk=jax.random.split(jax.random.key(a.seed),3)
    pairs=sample_pair_batch(kp,pop,jnp.zeros(a.n,jnp.int32));states=sample_batch(jax.random.split(ks,a.n),pairs,w._replace(functional_mode=None),coverage=1);keys=jax.random.split(kk,a.n)
    n,ex,mx,winner=map(np.asarray,screen(keys,states,pairs,t,c,w));print('screened',a.n,'four-plus',int((n>=4).sum()),'max length',int(n.max()),flush=True)
    choices=[];used=set();bank=network.bank_from(t,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32)
    for label,rank in [('Extended rally',n+0.05*ex),('New contact geometry',ex+.05*n),('Fast attack exchange',mx+.15*n)]:
        for i in np.argsort(-rank):
            if i in used or n[i]<3:continue
            s=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],pairs)
            try:
                case=record_point(keys[i],s,pr,kinds,bank,w,controller_params=c,controller_side=-2)
                assert sum(sh['launched'] for sh in case['shots'])==n[i] and case['winner']==winner[i]
                assert sum(sh['launched'] and sh.get('functional_new_contact',False) for sh in case['shots'])==ex[i]
                assert all(not sh['launched'] or sh['racket_speed']<=sh['racket_limit']+.001 for sh in case['shots'])
                prof=[jax.tree.map(lambda x:x[j],jax.device_get(pr)) for j in range(2)]
                for frame in case['frames']:frame['functional_zones']=polygons(frame,prof,w)
                case.update(title=label+' · '+str(n[i])+' shots',case=int(i),seed=a.seed,mode=a.mode,new_contacts=int(ex[i]));used.add(i);choices.append(case);print('verified',label,i,'shots',n[i],'new',ex[i],flush=True);break
            except (AssertionError,ValueError,RuntimeError) as exc:print('rejected',int(i),str(exc)[:120],flush=True)
    assert len(choices)==3
    a.json.write_text(json.dumps(choices,allow_nan=False)+'\n')
    template=(Path(__file__).resolve().parents[1]/'tennisrl/evaluation/functional_viewer.html').read_text()
    a.out.write_text(template.replace('__DATA__',json.dumps(choices,separators=(',',':'),allow_nan=False)));print(a.out,flush=True)
if __name__=='__main__':main()
