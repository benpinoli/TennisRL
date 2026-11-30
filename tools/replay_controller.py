"""Paired controller replay screening and verified full scalar replays."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.training import controller as c,checkpoint
from tennisrl.env.state import World,observe,stack_profiles,Reason
from tennisrl.env.rally import _stage_attempt,_stage_flight
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.policies import network,grid,scripted
from tennisrl.players.profiles import sample_population
from tools.train import sample_pair_batch
from tools.replay import write_viewer

@jax.jit
def screen(keys,states,profiles,tactics,controller,world):
    def one(k,s,p):
        _,kt,kp=jax.random.split(k,3)
        logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world))
        choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0];a=grid.decode(choice,s,p)
        ok,st,k2,fb,inf=_stage_attempt(kp,s,a,p,world)
        x=c.features(st,inf.launch,p,world);logits,_=c.forward(controller,x)
        intent=jax.random.categorical(jax.random.fold_in(kp,421),logits).astype(jnp.int32)
        def fly(mode):
            nxt,info=_stage_flight(k2,st,a,p,world,inf,mode)
            r=1-s.hitter
            return jnp.stack((info.contact,info.duration,jnp.linalg.norm(nxt.velocities[r]),
                 (nxt.positions[r,0]-s.positions[r,0])*(2*r-1),nxt.reason))
        return ok,intent,jax.lax.cond(ok,lambda _:fly(jnp.int32(0)),lambda _:jnp.zeros(5),None),jax.lax.cond(ok,lambda _:fly(intent),lambda _:jnp.zeros(5),None),jnp.linalg.norm(inf.launch[3:6])*2.23694
    return jax.vmap(one)(keys,states,profiles)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--json',type=Path,required=True);p.add_argument('--seed',type=int,default=66103);p.add_argument('--n',type=int,default=256);a=p.parse_args()
    controller,meta=checkpoint.load_policy(a.model);tactics,tm=checkpoint.load_policy(a.tactics)
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles)
    world=World(max_shots=24,split_step_mode=4);kp,ks,kk=jax.random.split(jax.random.key(a.seed),3)
    pairs=sample_pair_batch(kp,pop,jnp.zeros(a.n,jnp.int32));states=sample_batch(jax.random.split(ks,a.n),pairs,world,coverage=1)
    keys=jax.random.split(kk,a.n);ok,intent,base,learned,mph=map(np.asarray,screen(keys,states,pairs,tactics,controller,world))
    gained=np.flatnonzero(ok&(base[:,0]==0)&(learned[:,0]>0));lost=np.flatnonzero(ok&(base[:,0]>0)&(learned[:,0]==0))
    both=np.flatnonzero(ok&(base[:,0]>0)&(learned[:,0]>0)&(intent!=0))
    missed=np.flatnonzero(ok&(base[:,0]==0)&(learned[:,0]==0)&(base[:,4]==int(Reason.DOUBLE_BOUNCE))&(learned[:,4]==int(Reason.DOUBLE_BOUNCE)))
    print('screen',ok.sum(),'launches',len(gained),'gained',len(lost),'lost',len(both),'both',flush=True)
    specs=[('Rescued reception',sorted(gained,key=lambda i:-mph[i])),('Lost prior reception',sorted(lost,key=lambda i:-mph[i])),('Both return · movement comparison',sorted(both,key=lambda i:-abs(learned[i,2]-base[i,2]))),('Both missed · defensive limit',sorted(missed,key=lambda i:abs(mph[i]-55.)))]
    bank=network.bank_from(tactics,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32);cases=[];used=set()
    for title,ids in specs:
        for i in ids[:12]:
            if i in used:continue
            state=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],pairs);receiver=1-int(state.hitter)
            try:
                pair=[record_point(keys[i],state,pr,kinds,bank,world,defense_diagnostics=True,controller_params=controller,controller_side=side) for side in (-1,receiver)]
                for j,(case,ref) in enumerate(zip(pair,(base[i],learned[i]))):
                    shot=case['shots'][0];expect_ret=ref[0]>0
                    assert (shot['receiver_contact_speed_mps'] is not None)==expect_ret
                    if expect_ret: np.testing.assert_allclose(shot['receiver_contact_speed_mps'],ref[2],atol=.03)
                    np.testing.assert_allclose(shot['duration'],ref[1],atol=.012)
                    assert abs(shot['launch_speed']*2.23694-mph[i])<.05
                    case.update(title=f"{title} · {'V11 learned' if j else 'V10 fixed'}",
                        seed=a.seed,selected_from=a.n,selection=f"Paired first launch, candidate {i+1}/{a.n}; curated not representative",
                        profile_labels=['Synthetic A','Synthetic B'],policy_labels=[f"Frozen tactics {tm['cumulative_points']:,}"]*2,
                        surface='hard',checkpoint_points=meta['cumulative_points'],noise_scale=1.,split_step_mode=4,
                        defense_note=f"Receiver chose {shot['receiver_intent']}; first launch {mph[i]:.1f} mph. {'Returned' if expect_ret else 'Not returned'} in {shot['duration']:.3f}s. Subsequent shots may diverge; learned controller controls receiver {receiver+1} only.")
                np.testing.assert_allclose(pair[0]['frames'][0]['ball'],pair[1]['frames'][0]['ball'],atol=1e-5)
                cases.extend(pair);used.add(i);print('verified',title,i,[len(x['shots']) for x in pair],flush=True);break
            except (ValueError,AssertionError,RuntimeError) as e:print('rejected',i,str(e)[:180],flush=True)
    if not cases:raise RuntimeError('No verified controller replay')
    a.json.parent.mkdir(parents=True,exist_ok=True);a.json.write_text(json.dumps(cases,allow_nan=False)+'\n');write_viewer(a.out,cases)
if __name__=='__main__':main()
