"""Full verified replays of forced running intent on identical V11/V12 launches."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.training import controller as c,checkpoint
from tennisrl.policies import network,scripted
from tools.train import sample_pair_batch
from tools.replay import write_viewer

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--json',type=Path,required=True);p.add_argument('--intent',type=int,default=8);a=p.parse_args()
    params,meta=checkpoint.load_policy(a.model);tactics,tm=checkpoint.load_policy(a.tactics)
    old=np.load(a.old.with_suffix('.npz'));new=np.load(a.new.with_suffix('.npz'));seeds=json.loads(a.old.read_text())['seeds']
    assert np.array_equal(old['ok'],new['ok'])
    intent=a.intent;oi=int(np.flatnonzero(old['intents']==intent)[0]);ni=int(np.flatnonzero(new['intents']==intent)[0]);x=old['cube'][oi];y=new['cube'][ni];ok=old['ok']
    candidates=[('Timed run rescues contact',np.flatnonzero(ok&(x[:,4]==0)&(y[:,4]>0))),
                ('Both receive · timed motion comparison',np.flatnonzero(ok&(x[:,4]>0)&(y[:,4]>0))),
                ('Timed run still misses',np.flatnonzero(ok&(x[:,4]>0)&(y[:,4]==0)))]
    forced=params._replace(actor_w=jnp.zeros_like(params.actor_w),actor_b=jnp.full_like(params.actor_b,-100.).at[intent].set(100.))
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles);bank=network.bank_from(tactics,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32)
    cases=[]
    for title,ids in candidates:
        if len(ids)==0:continue
        for i in sorted(ids,key=lambda i:-abs(y[i,7]-x[i,7]))[:15]:
            seed=seeds[i//128];j=i%128;kp,ks,kk=jax.random.split(jax.random.key(seed),3)
            world=World(max_shots=24,split_step_mode=4);pairs=sample_pair_batch(kp,pop,jnp.zeros(128,jnp.int32));states=sample_batch(jax.random.split(ks,128),pairs,world,coverage=1)
            key=jax.random.split(kk,128)[j];kt,ka,_=jax.random.split(key,3)
            s=jax.tree.map(lambda q:q[j],states);pr=jax.tree.map(lambda q:q[j],pairs);receiver=1-int(s.hitter)
            try:
                pair=[]
                for mode,ref in enumerate((x[i],y[i])):
                    w=world._replace(run_through_mode=mode)
                    case=record_point(key,s,pr,kinds,bank,w,defense_diagnostics=True,controller_params=forced,controller_side=receiver,first_attempt_keys=(kt,ka))
                    shot=case['shots'][0]
                    assert (shot['receiver_contact_speed_mps'] is not None)==bool(ref[4])
                    np.testing.assert_allclose(shot['duration'],ref[5],atol=.012)
                    if ref[4]:np.testing.assert_allclose(shot['receiver_contact_speed_mps'],ref[7],atol=.04)
                    case.update(title=title+(' · V12 timed' if mode else ' · V11 unpaced'),seed=seed,selected_from=len(ok),selection=f'Forced paired intent {intent}, candidate {i+1}/{len(ok)}; diagnostic not learned policy',
                        profile_labels=['Synthetic A','Synthetic B'],policy_labels=[f'Frozen tactics {tm["cumulative_points"]:,}']*2,surface='hard',checkpoint_points=meta['cumulative_points'],noise_scale=1.,split_step_mode=4,
                        defense_note=f"Forced {c.LABELS[intent]}; forecast {shot['defense']['planned_time_s']:.3f}s, actual flight {shot['duration']:.3f}s, {'contact' if ref[4] else 'miss'}. Same first launch and random noise. Subsequent play may diverge.")
                    pair.append(case)
                np.testing.assert_allclose(pair[0]['frames'][0]['ball'],pair[1]['frames'][0]['ball'],atol=1e-5)
                cases.extend(pair);print('verified',title,i,flush=True);break
            except (ValueError,AssertionError,RuntimeError) as e:print('Rejected',i,str(e)[:180],flush=True)
    if not cases:raise RuntimeError('No verified timed pair')
    a.json.parent.mkdir(parents=True,exist_ok=True);a.json.write_text(json.dumps(cases,allow_nan=False)+'\n');write_viewer(a.out,cases)
if __name__=='__main__':main()
