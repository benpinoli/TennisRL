"""Paired, verified replay of V9 and candidate first-stride mechanics, no training."""
import argparse,json
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,observe
from tennisrl.env.rally import batch_step_staged
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.policies import network,scripted,grid
from tennisrl.training.checkpoint import load_policy
from tools.benchmark_rally import profile_pairs
from tools.replay import write_viewer

@jax.jit
def first_steps(keys,states,profiles,params,world):
    _,ka,kb=jax.vmap(lambda k:jax.random.split(k,3))(keys).transpose(1,0)
    obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles)
    logits,_=network.forward(params,obs)
    choice=jax.vmap(lambda k,l:grid.sample_logits(k,l,False,params.action_w)[0])(ka,logits)
    actions=jax.vmap(grid.decode)(choice,states,profiles)
    _,info=batch_step_staged(kb,states,actions,profiles,world,8)
    return info.launched,info.contact,jnp.linalg.norm(info.launch[:,3:6],axis=1)*2.23694,actions.stroke

def write_comparison(path,pairs):
    """Keep only first-flight frames for the synchronized comparison artifact."""
    slim=[]
    for pair in pairs:
        q={k:v for k,v in pair.items() if k!="cases"}
        q["cases"]=[{"shots":c["shots"][:1],"frames":[f for f in c["frames"] if f["shot"]==1],
                      "split_step_mode":c["split_step_mode"]} for c in pair["cases"]]
        slim.append(q)
    template=(Path(__file__).resolve().parents[1]/"tennisrl/evaluation/stride_comparison.html").read_text()
    payload=json.dumps(slim,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(template.replace("__PAIR_DATA__",payload))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--json',required=True,type=Path)
    p.add_argument('--detail',required=True,type=Path);p.add_argument('--compare',type=Path);p.add_argument('--n',type=int,default=512);p.add_argument('--seed',type=int,default=85319);a=p.parse_args()
    params,meta=load_policy(a.model);base=World(max_shots=24,split_step_mode=1)
    profiles=profile_pairs(a.seed+1000,a.n);k1,k2=jax.random.split(jax.random.key(a.seed))
    states=sample_batch(jax.random.split(k1,a.n),profiles,base,.05,.65,1);keys=jax.random.split(k2,a.n)
    v9=tuple(map(np.asarray,first_steps(keys,states,profiles,params,base)))
    v10=tuple(map(np.asarray,first_steps(keys,states,profiles,params,base._replace(split_step_mode=4))))
    launched,old,mph,stroke=v9
    gain=launched&~old&v10[1];loss=launched&old&~v10[1];both=launched&old&v10[1]
    print('Pool',a.n,'first launches',launched.sum(),'gains',gain.sum(),'losses',loss.sum(),'both',both.sum(),flush=True)
    bank=network.bank_from(params,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32);cache={}
    def paired(i):
        if i not in cache:
            s=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],profiles);cc=[]
            try:
                for mode,name in [(1,'V9 · original split-step'),(4,'Candidate · extended first stride')]:
                    c=record_point(keys[i],s,pr,kinds,bank,base._replace(split_step_mode=mode),defense_diagnostics=True)
                    c.update(seed=a.seed,selected_from=a.n,selection=f'Paired candidate {i+1}/{a.n}; same initial state and policy',
                        title=name,profile_labels=['Synthetic player A','Synthetic player B'],
                        policy_labels=[f'Frozen V9 · {meta["cumulative_points"]:,} points']*2,
                        surface='hard',checkpoint_points=meta['cumulative_points'],split_step_mode=mode)
                    cc.append(c)
                for field in ('intended_target','sampled_target','launch_speed','launch_spin_rpm'):
                    np.testing.assert_allclose(cc[0]['shots'][0][field],cc[1]['shots'][0][field],atol=1e-5,rtol=1e-5)
                np.testing.assert_allclose(cc[0]['frames'][0]['ball'],cc[1]['frames'][0]['ball'],atol=1e-5,rtol=1e-5)
                cache[i]=cc
            except (AssertionError,RuntimeError,ValueError,TypeError) as e:
                print('Reject',i+1,str(e)[:130],flush=True);cache[i]=None
        return cache[i]
    pairs=[];used=set()
    def add(name,indices,wanted=None):
        for i in indices:
            if i in used:continue
            cc=paired(int(i))
            if cc is None or not all(c['shots'][0]['launched'] for c in cc):continue
            contacts=tuple(c['shots'][0]['reason']=='ACTIVE' for c in cc)
            if wanted is not None and contacts!=wanted:continue
            title=f'{name} · {cc[0]["shots"][0]["launch_speed"]*2.23694:.1f} mph'
            for c in cc:
                c['title']=title+' — '+c['title']
                c['defense_note']='Same incoming launch and perception random key; subsequent point decisions can diverge after first contact.'
            pair={'title':title,'candidate':int(i)+1,'first_contacts':list(contacts),'cases':cc}
            pairs.append(pair);used.add(i);print('Saved',title,'candidate',i+1,'contacts',contacts,flush=True)
            a.json.write_text(json.dumps(pairs,indent=2,allow_nan=False)+'\n')
            write_viewer(a.detail,[x for y in pairs for x in y['cases']])
            if a.compare:write_comparison(a.compare,pairs)
            return True
        return False
    # Prespecified familiar case if actually rescued.
    known=120 # earlier V9 example #5, candidate 121 one-based
    if known<a.n and gain[known]:add('Previously missed centered ball',[known],(False,True))
    mod=np.flatnonzero(gain&(mph>=40)&(mph<=65))
    add('Rescued moderate return',sorted(mod,key=lambda i:abs(mph[i]-55)),(False,True))
    add('Faster chase / both return',sorted(np.flatnonzero(both),key=lambda i:-mph[i]),(True,True))
    add('Trade-off: prior return lost',sorted(np.flatnonzero(loss),key=lambda i:abs(mph[i]-55)),(True,False))
    if not pairs:raise RuntimeError('No verified pair')
    if len(pairs)<3:
        add('Additional rescued return',np.flatnonzero(gain),(False,True))
if __name__=='__main__':main()
