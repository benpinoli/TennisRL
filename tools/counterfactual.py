"""Compare or screen shot interventions from a fixed fatigue-aware state."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,observe,sample_state,get_profile,validate_state
from tennisrl.env.action import Action,preferred_stroke
from tennisrl.env import snapshot
from tennisrl.env.inflight import make_flight_snapshot,advance_from_flight
from tennisrl.players.profiles import default_profile,sample_profile,ARCHETYPES,Stroke
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.policies import grid,scripted,network
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.counterfactual import evaluate_action
from tennisrl.evaluation.statistics import wilson,paired_action_difference


def default_actions(state,profiles):
    hitter=int(state.hitter);sign=1-2*hitter
    opponent=np.asarray(state.positions[1-hitter])*sign
    kind=int(preferred_stroke(hitter,get_profile(profiles,hitter),state.ball,state.positions[hitter],state.incoming_bounces))
    away=-1 if opponent[1]>0 else 1
    def action(x,y,pace,spin,stroke=kind,rx=-10.5,ry=0.):
        return Action(jnp.array([x,y],jnp.float32),jnp.float32(pace),jnp.array(spin,jnp.float32),
                      jnp.int32(stroke),jnp.array([rx,ry],jnp.float32))
    return [
        ("deep_away",action(10.,away*2.8,.65,[0,.7,0])),
        ("deep_toward",action(10.,-away*2.8,.65,[0,.7,0])),
        ("safe_center",action(8.4,0,.45,[0,.4,0])),
        ("short_angle",action(5.7,away*3.3,.48,[0,.7,0])),
        ("drop",action(3.1,away*2.3,.15,[0,-.75,0],int(Stroke.DROP),-7.0)),
        ("slice",action(8.,away*1.8,.40,[0,-.6,0],int(Stroke.SLICE))),
        ("lob",action(10.,0,.25,[0,.4,0],int(Stroke.LOB))),
        ("deep_away_net_recovery",action(10.,away*2.8,.65,[0,.7,0],kind,-5.5,away*1.3))]


def summarize(result,hitter):
    r=jax.device_get(result)
    decided=r.winner>=0
    n=int(decided.sum());wins=int((r.winner==hitter).sum())
    return dict(win_probability=wins/max(1,n) if n else None,confidence_95=list(wilson(wins,n)) if n else [None,None],
                wins=wins,decided=n,replicates=len(decided),unresolved=int((~decided).sum()),
                first_return_fraction=float(r.first_contact.mean()),first_landed_fraction=float(r.first_landed.mean()),
                first_launch_fraction=float(r.first_launched.mean()),
                mean_first_launch_speed_mps=float(r.first_launch_speed.sum()/max(1,r.first_launched.sum())),
                first_reasons={str(i):int((r.first_reason==i).sum()) for i in range(8)},
                mean_rally_attempts=float(r.shot_attempts.mean()))


def action_dict(action):
    return {k:np.asarray(getattr(action,k)).tolist() for k in Action._fields}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=902)
    p.add_argument("--replicates",type=int,default=128)
    p.add_argument("--screen",type=int,default=0,help="Number of random grid actions to screen in addition to named actions")
    p.add_argument("--validation-replicates",type=int,default=256)
    p.add_argument("--top",type=int,default=5)
    initial=p.add_mutually_exclusive_group()
    initial.add_argument("--snapshot",type=Path)
    initial.add_argument("--inflight",type=Path)
    p.add_argument("--write-snapshot",type=Path)
    p.add_argument("--profile-a",choices=["default",*ARCHETYPES],default="default")
    p.add_argument("--profile-b",choices=["default",*ARCHETYPES],default="default")
    p.add_argument("--hitter-fatigue",type=float,nargs=4)
    p.add_argument("--opponent-fatigue",type=float,nargs=4)
    p.add_argument("--surface",choices=["hard","clay","grass"],default="hard")
    p.add_argument("--model",type=Path,help="Optional learned policy for continuation on both sides")
    p.add_argument("--hitter-model",type=Path)
    p.add_argument("--opponent-model",type=Path)
    p.add_argument("--hitter-baseline",choices=[i.name.lower() for i in scripted.Baseline])
    p.add_argument("--opponent-baseline",choices=[i.name.lower() for i in scripted.Baseline])
    p.add_argument("--baseline",choices=[i.name.lower() for i in scripted.Baseline],default="safe")
    p.add_argument("--max-shots",type=int,default=32)
    p.add_argument("--controller",choices=["earliest","margin"],default="margin")
    p.add_argument("--greedy",action="store_true")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if min(args.replicates,args.validation_replicates,args.top,args.max_shots)<1 or args.screen<0:
        p.error("invalid replica/search counts")
    rng=np.random.default_rng(args.seed)
    pa,pb=[default_profile() if name=="default" else sample_profile(rng,name) for name in (args.profile_a,args.profile_b)]
    profiles=stack_profiles(pa,pb)
    world=World(surface={"hard":HARD,"clay":CLAY,"grass":GRASS}[args.surface],max_shots=args.max_shots,intercept_mode=int(args.controller=="margin"))
    keys=jax.random.split(jax.random.key(args.seed),4)
    if args.inflight:
        flight=make_flight_snapshot(**json.loads(args.inflight.read_text()),world=world)
        state,flight_details=advance_from_flight(jax.random.fold_in(keys[0],819),flight,profiles,world)
        if state.done:
            output=dict(inflight_terminal=True,winner=int(state.winner),reason=int(state.reason),elapsed=float(state.elapsed))
            if args.out:
                args.out.parent.mkdir(parents=True,exist_ok=True)
                args.out.write_text(json.dumps(output,indent=2)+"\n")
            print(json.dumps(output,indent=2))
            return
    else:
        state=snapshot.read(args.snapshot,profiles,world) if args.snapshot else sample_state(keys[0],profiles,world)
    if state.done:
        p.error("counterfactuals require active contact state")
    hitter=int(state.hitter)
    if args.hitter_fatigue:
        state=state._replace(fatigue=state.fatigue.at[hitter].set(jnp.array(args.hitter_fatigue)))
    if args.opponent_fatigue:
        state=state._replace(fatigue=state.fatigue.at[1-hitter].set(jnp.array(args.opponent_fatigue)))
    validate_state(state,profiles,world)
    if args.write_snapshot:
        snapshot.write(args.write_snapshot,state)
    dim=observe(state,profiles,state.hitter,world=world).shape[0]
    if args.model and (args.hitter_model or args.opponent_model):
        p.error("Use either symmetric --model or side-specific model options")
    paths=[args.model or args.hitter_model,args.model or args.opponent_model]
    baseline_names=[args.hitter_baseline or args.baseline,args.opponent_baseline or args.baseline]
    models=[];ids=[]
    for path,name in zip(paths,baseline_names):
        if path is None:
            ids.append(int(scripted.Baseline[name.upper()]))
        else:
            params,meta=load_policy(path)
            if params.w1.shape[0]!=dim:
                p.error("checkpoint observation dimension mismatch")
            ids.append(scripted.N_BASELINES+len(models))
            models.append(params)
    if not models:
        models=[network.initialize(keys[1],dim,32)]
    try:
        bank=jax.tree.map(lambda *xs:jnp.stack(xs),*models)
    except ValueError:
        p.error("Continuation model architectures must match")
    kinds=jnp.array(ids if hitter==0 else ids[::-1],jnp.int32)
    candidates=default_actions(state,profiles)
    for i in range(args.screen):
        choice=jnp.array([rng.integers(n) for n in grid.SIZES],jnp.int32)
        candidates.append((f"grid_{i:03d}",grid.decode(choice,state,profiles)))
    screen_keys=jax.random.split(keys[2],args.replicates)
    screening=[]
    for name,act in candidates:
        result=evaluate_action(screen_keys,state,act,profiles,kinds,bank,world,args.greedy)
        stats=summarize(result,hitter)
        screening.append(dict(name=name,action=action_dict(act),**stats))
        print(json.dumps({"stage":"screening","name":name,**stats}),flush=True)
    ranking=sorted(screening,key=lambda x:-1 if x["win_probability"] is None else x["win_probability"],reverse=True)
    # Independent validation avoids reporting the screening winner's
    # selection-biased estimate as confirmed performance.
    chosen_names={x["name"] for x in ranking[:args.top]}
    validation_keys=jax.random.split(keys[3],args.validation_replicates)
    validation=[];valid_results={}
    for name,act in candidates:
        if name not in chosen_names:
            continue
        result=evaluate_action(validation_keys,state,act,profiles,kinds,bank,world,args.greedy)
        stats=summarize(result,hitter)
        validation.append(dict(name=name,action=action_dict(act),**stats))
        valid_results[name]=jax.device_get(result)
        print(json.dumps({"stage":"validation","name":name,**stats}),flush=True)
    validation.sort(key=lambda x:-1 if x["win_probability"] is None else x["win_probability"],reverse=True)
    winner=ranking[0]["name"]
    differences={row["name"]:paired_action_difference(valid_results[winner].winner,
                  valid_results[row["name"]].winner,hitter) for row in validation if row["name"]!=winner}
    payload=dict(controller=args.controller,snapshot=snapshot.to_dict(state),surface=args.surface,seed=args.seed,hitter=hitter,
                 profile_a=args.profile_a,profile_b=args.profile_b,continuation={"hitter":str(paths[0] or baseline_names[0]),"opponent":str(paths[1] or baseline_names[1])},
                 screening=ranking,validation=validation,screening_leader=winner,paired_difference_from_screening_leader=differences,
                 scope="Synthetic simulator counterfactuals; not real-world coaching estimates.")
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    main()
