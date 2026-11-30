"""Exact action mixture and expected first-flight outcomes on frozen intent sweep."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.training import controller as c,checkpoint
from tennisrl.evaluation.rollout import sample_batch
from tools.train import sample_pair_batch
from tools.probe_controller import initial

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--sweep',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    params,meta=checkpoint.load_policy(a.model);tactics,_=checkpoint.load_policy(a.tactics)
    record=json.loads(a.sweep.read_text());data=np.load(a.sweep.with_suffix('.npz'));cube=data['cube'];old_ok=data['ok'];intents=data['intents']
    assert np.array_equal(intents,np.arange(19))
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles);world=World(max_shots=24,split_step_mode=4);template=jnp.zeros(128,jnp.int32)
    features=[];masks=[]
    for seed in record['seeds']:
        kp,ks,kk=jax.random.split(jax.random.key(seed),3);pairs=sample_pair_batch(kp,pop,template)
        states=sample_batch(jax.random.split(ks,128),pairs,world,coverage=1)
        init=initial(jax.random.split(kk,128),states,pairs,tactics,world)
        features.append(np.asarray(jax.vmap(lambda s,i,p:c.features(s,i.launch,p,world))(init[2],init[5],pairs)))
        masks.append(np.asarray(init[1]))
    x=np.concatenate(features);ok=np.concatenate(masks);assert np.array_equal(old_ok,ok)
    probs=np.asarray(jax.nn.softmax(c.forward(params,jnp.asarray(x))[0],axis=-1))
    # Validate exactly same initial observations as earlier intent matrix.
    np.testing.assert_allclose(x[:,:38],data['features'][:,:38],atol=1e-5,rtol=1e-5)
    rx=np.ones(38);rx[[1,4,6,8,10,12,14,16,22,32]]=-1
    mx=x*np.concatenate((rx,np.ones(38),rx,-rx))
    mirror=np.asarray(jax.nn.softmax(c.forward(params,jnp.asarray(mx,dtype=jnp.float32))[0],axis=-1))
    groups={}
    for name,mask in [('all',ok),('near_net',x[:,9]>-.4),('baseline',x[:,9]<-.67),('slow_launch',np.linalg.norm(x[:,3:6],axis=1)<.6),('fast_launch',np.linalg.norm(x[:,3:6],axis=1)>1),('left_handed',x[:,32]<0),('right_handed',x[:,32]>0),('negative_relative_lateral',x[:,22]<0),('positive_relative_lateral',x[:,22]>0),('low_leg_fatigue',x[:,17]<.3),('high_leg_fatigue',x[:,17]>.6)]:
        use=ok&mask
        if not use.any():continue
        w=probs[use].T;z=cube[:,use,:];ret=z[:,:,4];rr=np.sum(w*ret)
        groups[name]=dict(n=int(use.sum()),probabilities=probs[use].mean(0).tolist(),entropy=float(np.mean(-np.sum(probs[use]*np.log(np.maximum(probs[use],1e-30)),axis=1))),
            expected_return_rate=float(rr/use.sum()),default_return_rate=float(z[0,:,4].mean()),
            expected_reply_launch_rate=float(np.sum(w*z[:,:,12])/use.sum()),default_reply_launch_rate=float(z[0,:,12].mean()),
            expected_contact_time_s=float(np.sum(w*ret*z[:,:,5])/max(rr,1e-9)),
            expected_contact_speed_mps=float(np.sum(w*ret*z[:,:,7])/max(rr,1e-9)),
            expected_forward_displacement_share=float(np.sum(w*ret*(z[:,:,6]<-.2))/max(rr,1e-9)),
            expected_moving_contact_share=float(np.sum(w*ret*(z[:,:,7]>2))/max(rr,1e-9)),
            expected_volley_share=float(np.sum(w*ret*(z[:,:,10]==0))/max(rr,1e-9)),
            mirrored_probability_total_variation=float(.5*np.sum(np.abs(probs[use]-mirror[use]),axis=1).mean()))
    payload=dict(checkpoint_points=meta['cumulative_points'],sweep_checkpoints=record['checkpoint_points'],scope='Exact expectation over all 19 intent-conditioned simulated first flights; no future-point win inference. Mirror check is policy-only, not mirrored full physics.',labels=c.LABELS,groups=groups)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2),flush=True)
if __name__=='__main__':main()
