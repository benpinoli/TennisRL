"""Export a self-contained animated replay from the real JAX simulator."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state,observe,validate_state
from tennisrl.env.snapshot import read
from tennisrl.players.profiles import default_profile,sample_profile,ARCHETYPES
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.policies import network,scripted
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.replay import record_point
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.policies import batch_points


def policy_pair(a,b,state,profiles,world):
    labels=[];models=[];ids=[]
    for spec in (a,b):
        try:
            policy=scripted.Baseline[spec.upper()]
        except KeyError:
            params,_=load_policy(spec)
            if params.w1.shape[0]!=observe(state,profiles,state.hitter,world=world).shape[0]:
                raise ValueError("Model observation dimension differs")
            ids.append(scripted.N_BASELINES+len(models));models.append(params)
            labels.append(Path(spec).stem.replace("_"," "))
        else:
            ids.append(int(policy));labels.append(policy.name.title()+" baseline")
    if not models:
        dim=observe(state,profiles,state.hitter,world=world).shape[0]
        models=[network.initialize(jax.random.key(42),dim,32)]
    bank=jax.tree.map(lambda *xs:jnp.stack(xs),*models)
    return jnp.asarray(ids,jnp.int32),bank,labels


def make_case(title,seed,a,b,profiles,world,coverage=0,snapshot=None,search=1,
              fatigue=None,greedy=False):
    keys=jax.random.split(jax.random.key(seed),3)
    state=read(snapshot,profiles,world) if snapshot else sample_state(keys[0],profiles,world,coverage=coverage)
    kinds,bank,labels=policy_pair(a,b,state,profiles,world)
    rollout_key=keys[1]
    if search>1:
        if snapshot:
            states=jax.tree.map(lambda x:jnp.repeat(x[None],search,axis=0),state)
        else:
            pairs=jax.tree.map(lambda x:jnp.repeat(x[None],search,axis=0),profiles)
            states=sample_batch(jax.random.split(keys[0],search),pairs,world,coverage=coverage)
        pairs=jax.tree.map(lambda x:jnp.repeat(x[None],search,axis=0),profiles)
        rollout_keys=jax.random.split(keys[1],search)
        if fatigue is not None:
            states=states._replace(fatigue=jnp.full_like(states.fatigue,fatigue))
        result=batch_points(rollout_keys,states,pairs,jnp.tile(kinds,(search,1)),bank,world,greedy)
        idx=int(np.argmax(np.asarray(result.shot_attempts)))
        state=jax.tree.map(lambda x:x[idx],states)
        rollout_key=rollout_keys[idx]
    elif fatigue is not None:
        state=state._replace(fatigue=jnp.full_like(state.fatigue,fatigue))
    validate_state(state,profiles,world)
    data=record_point(rollout_key,state,profiles,kinds,bank,world,greedy)
    data.update(title=title,seed=seed,policy_labels=labels,selected_from=search,
                selection="longest among seeded candidates" if search>1 else "single seeded point",
                surface="clay" if world.surface==CLAY else ("grass" if world.surface==GRASS else "hard"))
    return data,state,rollout_key,kinds,bank,labels


def write_viewer(path,cases):
    template=(Path(__file__).resolve().parents[1]/"tennisrl"/"evaluation"/"replay_viewer.html").read_text()
    # JSON is in an inert script element; neutralize HTML closing tags.
    payload=json.dumps(cases,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(template.replace("__REPLAY_DATA__",payload),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/replay.html"))
    p.add_argument("--json",type=Path)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--player-a",default="artifacts/seed23_coverage_final.npz")
    p.add_argument("--player-b",default="artifacts/seed19_robust_final.npz")
    p.add_argument("--profile-a",choices=["default",*ARCHETYPES],default="default")
    p.add_argument("--profile-b",choices=["default",*ARCHETYPES],default="default")
    p.add_argument("--surface",choices=["hard","clay","grass"],default="hard")
    p.add_argument("--fatigue",type=float)
    p.add_argument("--search",type=int,default=1,help="Select longest among N seeded candidates")
    p.add_argument("--coverage",action="store_true")
    p.add_argument("--greedy",action="store_true")
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--demo",action="store_true",help="Export curated long rally and matched fatigue cases")
    args=p.parse_args()
    if args.search<1 or (args.fatigue is not None and not 0<=args.fatigue<=1):
        p.error("invalid search size or fatigue")
    rng=np.random.default_rng(args.seed)
    profiles=stack_profiles(*[default_profile() if n=="default" else sample_profile(rng,n)
                              for n in (args.profile_a,args.profile_b)])
    world=World(surface={"hard":HARD,"clay":CLAY,"grass":GRASS}[args.surface])
    if args.demo:
        # Distinct sample profiles are visible in the viewer.
        profiles=stack_profiles(sample_profile(rng,"heavy_topspin"),sample_profile(rng,"defensive_counterpuncher"))
        a,b=args.player_a,args.player_b
        c,state,key,kinds,bank,labels=make_case("Learned vs learned · extended rally",args.seed,a,b,profiles,world,search=64)
        c["profile_labels"]=["Heavy topspin","Defensive counterpuncher"]
        fresh=state._replace(fatigue=jnp.full_like(state.fatigue,.1))
        tired=fresh._replace(fatigue=fresh.fatigue.at[int(fresh.hitter)].set(jnp.full((4,),.8)))
        cf=[]
        for title,s in [("Same start · low fatigue",fresh),("Same start · hitter fatigued",tired)]:
            validate_state(s,profiles,world)
            x=record_point(key,s,profiles,kinds,bank,world)
            x.update(title=title,seed=args.seed,policy_labels=labels,
                     profile_labels=c["profile_labels"],selected_from=64,
                     selection="same contact and random key as extended rally, fatigue changed",
                     surface=args.surface)
            cf.append(x)
        scripted_case,*_=make_case("Scripted safe vs safe · extended rally",args.seed+1,"safe","safe",profiles,world,search=64)
        scripted_case["profile_labels"]=c["profile_labels"]
        cases=[c,*cf,scripted_case]
    else:
        c,*_=make_case("Simulated point",args.seed,args.player_a,args.player_b,profiles,world,
                       int(args.coverage),args.snapshot,args.search,args.fatigue,args.greedy)
        c["profile_labels"]=[args.profile_a.replace("_"," ").title(),args.profile_b.replace("_"," ").title()]
        cases=[c]
    write_viewer(args.out,cases)
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(json.dumps(cases,indent=2)+"\n")
    print(json.dumps([dict(title=c["title"],shots=len(c["shots"]),seconds=c["duration"],
                           frames=len(c["frames"]),winner=c["winner"],reason=c["reason"]) for c in cases],indent=2))
    print(f"Open {args.out} in your browser.")


if __name__=="__main__":
    main()
