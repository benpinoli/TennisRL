"""Train a reward-only PPO policy against a diverse competitive population."""
import argparse
import json
import time
import signal
import subprocess
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,observe
from tennisrl.players.profiles import sample_population
from tennisrl.policies import network,scripted,grid
from tennisrl.training import ppo,checkpoint,domain,opponents as opponent_setup
from tennisrl.evaluation.rollout import sample_batch


@jax.jit
def sample_pair_batch(key,population,batch_template):
    """Gather a pair of real parameter pytrees for each independent point."""
    batch=batch_template.shape[0]
    size=population.body.height.shape[0]
    indices=jax.random.randint(key,(batch,2),0,size)
    return jax.tree.map(lambda x:x[indices],population)


def source_revision():
    try:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(["git","status","--porcelain"],text=True).strip())
        return {"commit":commit,"dirty":dirty}
    except (OSError,subprocess.CalledProcessError):
        return {"commit":None,"dirty":None}


def recover_metrics(directory,starting):
    """Preserve metrics newer than the atomically stored checkpoint."""
    path=directory/"metrics.jsonl"
    if not path.exists():
        return
    keep=[];discard=[]
    for line in path.read_text().splitlines():
        try:
            update=json.loads(line)["update"]
            (keep if update<=starting else discard).append(line)
        except (ValueError,KeyError):
            discard.append(line)
    if discard:
        backup=directory/f"uncommitted_metrics_after_{starting:05d}_{int(time.time())}.jsonl"
        backup.write_text("\n".join(discard)+"\n")
        tmp=path.with_suffix(".tmp")
        tmp.write_text("\n".join(keep)+("\n" if keep else ""))
        tmp.replace(path)


def metrics(final,trace,sides,opponents,elapsed,opponent_names=None):
    final,trace,sides,opponents=jax.device_get((final,trace,sides,opponents))
    resolved=final.winner>=0
    won=(final.winner==sides)&resolved
    attempts=int(trace.active.sum())
    actor=trace.actor
    avg=lambda x:float((x*actor).sum()/max(1,actor.sum()))
    stats=dict(points=len(sides),attempts=attempts,attempts_per_sec=attempts/max(elapsed,1e-9),
               win_rate=float(won.sum()/max(1,resolved.sum())),unresolved=float((~resolved).mean()),
               mean_rally=float(trace.active.sum(axis=0).mean()),role0_fraction=float((sides==0).mean()),
               mean_pace_index=avg(trace.choices[...,2]),mean_depth_index=avg(trace.choices[...,0]),
               mean_spin_index=avg(trace.choices[...,3]),
               learner_choice_counts=[[int(((trace.choices[...,i]==j)&actor).sum()) for j in range(n)]
                                      for i,n in enumerate(grid.SIZES)],
               terminal_reasons={str(i):int((final.reason==i).sum()) for i in range(8)})
    # These are diagnostics only; reward and PPO objective are unchanged.
    learner_launch=trace.actor&trace.launched
    mph=np.asarray(trace.launch_speed)[learner_launch]*2.23694
    winner_launch=trace.active&(np.arange(trace.active.shape[0])[:,None]==trace.active.sum(0)[None,:]-1)&trace.actor&trace.launched&(final.winner[None,:]==sides[None,:])&(final.reason[None,:]==4)
    winner_mph=np.asarray(trace.launch_speed)[winner_launch]*2.23694
    spin=np.asarray(trace.launch_topspin)[learner_launch]
    ground=learner_launch&((trace.stroke==0)|(trace.stroke==1)|(trace.stroke==9))
    ground_mph=np.asarray(trace.launch_speed)[ground]*2.23694
    stats.update(mean_groundstroke_mph=float(ground_mph.mean()) if len(ground_mph) else None,
                 learner_groundstrokes=int(ground.sum()),
                 mean_learner_topspin_rpm=float(spin.mean()) if len(spin) else None,
                 p90_abs_learner_topspin_rpm=float(np.quantile(np.abs(spin),.90)) if len(spin) else None,
                 racket_overlimit_count=int(((trace.racket_speed>trace.racket_limit+1e-3)&trace.actor&trace.launched).sum()),
                 learner_launches=int(learner_launch.sum()),mean_learner_mph=float(mph.mean()) if len(mph) else None,
                 p90_learner_mph=float(np.quantile(mph,.90)) if len(mph) else None,
                 learner_shots_80mph=int((mph>=80).sum()),learner_shots_85mph=int((mph>=85).sum()),
                 learner_winners=int(len(winner_mph)),learner_winners_80mph=int((winner_mph>=80).sum()),
                 learner_winners_85mph=int((winner_mph>=85).sum()),
                 racket_limited_fraction=float((trace.racket_limited&trace.actor).sum()/max(1,trace.actor.sum())),
                 racket_infeasible_fraction=float(((~trace.racket_feasible)&trace.actor).sum()/max(1,trace.actor.sum())))
    names=opponent_names or [x.name.lower() for x in scripted.Baseline]
    for i,label in enumerate([*names,"historical"]):
        category=(opponents==i) if i<len(names) else (opponents>=len(names))
        valid=category&resolved
        stats["vs_"+label]=float((won&category).sum()/valid.sum()) if valid.sum() else None
        stats["n_"+label]=int(valid.sum())
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates",type=int,default=100)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--horizon",type=int,default=20)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--hidden",type=int,default=96)
    parser.add_argument("--policy-model",choices=["neural","multinomial"],default="neural")
    parser.add_argument("--strike-mode",choices=["narrow","circle"],default="narrow")
    parser.add_argument("--racket-mode",choices=["physical","legacy"],default="physical")
    parser.add_argument("--split-step-mode",type=int,choices=[0,1,2,3,4],default=4,help="0 V8 control, 1 V9 joint, 2 pulse only, 3 onset only, 4 V10 active first stride")
    parser.add_argument("--population",type=int,default=88)
    parser.add_argument("--history-size",type=int,default=8)
    parser.add_argument("--history-interval",type=int,default=10)
    parser.add_argument("--self-play-start",type=int,default=30)
    parser.add_argument("--historical-fraction",type=float,default=.45)
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--learning-rate",type=float,default=.0008)
    parser.add_argument("--entropy",type=float,default=.012)
    parser.add_argument("--dt",type=float,default=1/120)
    parser.add_argument("--noise",type=float,default=1.)
    parser.add_argument("--controller",choices=["earliest","margin","flexibility"],default="flexibility")
    parser.add_argument("--randomize-world",action="store_true")
    parser.add_argument("--coverage",action="store_true")
    parser.add_argument("--fatigue-response-spread",type=float,default=0.)
    parser.add_argument("--compact-factor",type=int,default=0,
                        help="Keep at most batch*factor learner samples; 0 keeps full padded batch")
    parser.add_argument("--simulation-chunk",type=int,default=0,help="Optional active-point grouping; 0 original vector width. Numerical backend change is permitted on resume and recorded in config.")
    parser.add_argument("--simulation-staged",action="store_true",help="Skip flight for failed contact groups; requires simulation chunk")
    parser.add_argument("--save-every",type=int,default=10)
    parser.add_argument("--log-every",type=int,default=1)
    parser.add_argument("--out",type=Path,default=Path("runs/pilot"))
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--frozen-model",action="append",default=[],help="LABEL=CHECKPOINT; immutable opponent")
    parser.add_argument("--opponent-mixture",type=Path,help="JSON label weights or meta-game solver report")
    parser.add_argument("--initialize-from",type=Path,help="Warm-start weights only (new optimizer)")
    args=parser.parse_args()
    if min(args.updates,args.batch,args.horizon,args.hidden,args.population,args.history_size,
           args.history_interval,args.epochs,args.save_every,args.log_every)<=0 or not 0<=args.historical_fraction<=1 or args.compact_factor<0 or args.fatigue_response_spread<0:
        parser.error("invalid training parameters")
    if not args.resume and (args.out/'latest.npz').exists():
        parser.error('output already has a checkpoint; resume or use a new directory')
    if args.simulation_chunk<0 or (args.simulation_chunk and args.batch%args.simulation_chunk):parser.error("simulation chunk must divide batch")
    if args.simulation_staged and not args.simulation_chunk:parser.error("staged simulation requires a positive chunk")
    args.out.mkdir(parents=True,exist_ok=True)
    # Fixed training population regenerated from seed on resume; each point
    # draws distinct random pairing, state, fatigue, side and opponent.
    _,profiles=sample_population(args.seed+1000,args.population,fatigue_response_spread=args.fatigue_response_spread)
    population=stack_profiles(*profiles)
    world=World(dt=args.dt,max_shots=args.horizon,noise_scale=args.noise,intercept_mode={"earliest":0,"margin":1,"flexibility":2}[args.controller],strike_mode=int(args.strike_mode=="narrow"),racket_mode=int(args.racket_mode=="physical"),split_step_mode=args.split_step_mode)
    cfg=ppo.PPOConfig(learning_rate=args.learning_rate,entropy_weight=args.entropy)
    template=jnp.zeros(args.batch,jnp.int32)
    key=jax.random.key(args.seed)
    key,ki,kpair,ks=jax.random.split(key,4)
    example_profiles=sample_pair_batch(kpair,population,template)
    example=jax.tree.map(lambda x:x[0],example_profiles)
    example_state=jax.tree.map(lambda x:x[0],sample_batch(jax.random.split(ks,args.batch),example_profiles,world))
    obs_dim=observe(example_state,example,example_state.hitter,world=world).shape[0]
    params=network.initialize_multinomial(ki,obs_dim) if args.policy_model=="multinomial" else network.initialize(ki,obs_dim,args.hidden)
    if args.initialize_from and not args.resume:
        loaded,_=checkpoint.load_policy(args.initialize_from)
        if any(a.shape!=b.shape for a,b in zip(jax.tree.leaves(params),jax.tree.leaves(loaded))):
            parser.error("warm-start policy architecture mismatch")
        params=loaded
    try:
        opponent_names,fixed_bank,base_prob,fingerprints=opponent_setup.prepare(
            args.frozen_model,args.opponent_mixture,params)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    fixed_count=len(opponent_names)-scripted.N_BASELINES
    optimizer=ppo.adam_init(params)
    bank=network.bank_from(params,args.history_size)
    bank_count=1
    bank_next=1%args.history_size
    starting=0
    cumulative_shots=0
    cumulative_points=0
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config["obs_dim"]=obs_dim
    config["geometry_version"]=10
    config["lateral_noise_model"]=1
    config["frozen_fingerprints"]=fingerprints
    config["base_mixture"]=dict(zip(opponent_names,np.asarray(base_prob).tolist()))
    revision=source_revision()
    if args.resume:
        params,optimizer,bank,key,meta=checkpoint.load(args.resume)
        old=meta["config"]
        if old.get("geometry_version")!=10 or old.get("lateral_noise_model")!=1 or old.get("split_step_mode")!=args.split_step_mode:
            parser.error("Old checkpoint used different physical dynamics; use old Git revision or --initialize-from for transfer, not exact resume")
        for name in ("seed","hidden","population","history_size","history_interval","self_play_start",
                     "historical_fraction","batch","horizon","dt","noise","epochs","learning_rate","entropy","obs_dim","controller","randomize_world","compact_factor","coverage","fatigue_response_spread","policy_model","strike_mode","racket_mode"):
            if old.get(name,{"controller":"earliest","randomize_world":False,"compact_factor":0,"coverage":False,"fatigue_response_spread":0.}.get(name))!=config[name]:
                parser.error(f"resume requires same {name} (checkpoint {old.get(name)}, requested {config[name]})")
        if old.get("frozen_fingerprints",{})!=fingerprints:
            parser.error("frozen opponent weights changed since checkpoint")
        if "base_mixture" in old and old["base_mixture"]!=config["base_mixture"]:
            parser.error("opponent mixture changed since checkpoint")
        config["initialize_from"]=old.get("initialize_from")
        starting=meta["update"]
        bank_count=meta["bank_count"];bank_next=meta["bank_next"]
        cumulative_shots=meta["cumulative_shots"];cumulative_points=meta["cumulative_points"]
        latest=args.out/"latest.npz"
        if latest.exists() and latest.resolve()!=args.resume.resolve():
            _,existing=checkpoint.load_policy(latest)
            if existing["update"]>starting:
                parser.error("Use a new output directory when branching from an older checkpoint")
        recover_metrics(args.out,starting)
    (args.out/"config.json").write_text(json.dumps(config,indent=2,sort_keys=True)+"\n")
    if not args.resume:
        meta=dict(config=config,update=0,bank_count=bank_count,bank_next=bank_next,
                  cumulative_shots=0,cumulative_points=0,jax_version=jax.__version__,
                  device=str(jax.devices()[0]),source_revision=revision,schema_version=1)
        checkpoint.save(args.out/"checkpoint_00000.npz",params,optimizer,bank,key,meta)
    stop_requested=False
    def request_stop(signum,frame):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,request_stop)
    if hasattr(signal,"SIGUSR1"):
        signal.signal(signal.SIGUSR1,request_stop)
    start_all=time.perf_counter()
    completed=starting
    for i in range(starting+1,starting+args.updates+1):
        start=time.perf_counter()
        key,kp,kr,ks,ko,kh,kb,kroll=jax.random.split(key,8)
        pairs=sample_pair_batch(kp,population,template)
        if args.randomize_world:
            episode_world,surface_id=domain.sample_world(jax.random.fold_in(kp,1337),world)
        else:
            episode_world,surface_id=world,jnp.int32(0)
        states=sample_batch(jax.random.split(kr,args.batch),pairs,episode_world,coverage=int(args.coverage))
        sides=jax.random.randint(ks,(args.batch,),0,2,dtype=jnp.int32)
        # Use safe, deep, angle and adaptive; hold random as evaluation control.
        if args.frozen_model or args.opponent_mixture:
            baseline=jax.random.categorical(ko,jnp.log(jnp.maximum(base_prob,1e-30)),shape=(args.batch,)).astype(jnp.int32)
        else:
            baseline=jax.random.randint(ko,(args.batch,),0,scripted.N_BASELINES-1,dtype=jnp.int32)
        fraction=args.historical_fraction if i>=args.self_play_start else 0.
        historic=jax.random.uniform(kh,(args.batch,))<fraction
        bank_id=jax.random.randint(kb,(args.batch,),0,bank_count,dtype=jnp.int32)
        opponents=jnp.where(historic,bank_id+scripted.N_BASELINES+fixed_count,baseline)
        combined_bank=bank if fixed_bank is None else jax.tree.map(lambda a,b:jnp.concatenate((a,b),axis=0),fixed_bank,bank)
        final,trace=ppo.collect(kroll,params,combined_bank,states,pairs,sides,opponents,episode_world,args.horizon,args.simulation_chunk,args.simulation_staged)
        data=ppo.dataset_from(final,trace,sides)
        available_decisions=data.mask.sum()
        if args.compact_factor:
            capacity=min(args.batch*args.compact_factor,args.batch*args.horizon)
            data=ppo.compact(data,jax.random.fold_in(kroll,991),capacity)
        params,optimizer,stats=ppo.update(params,optimizer,data,cfg,args.epochs)
        jax.block_until_ready((params,optimizer,stats,final,trace))
        elapsed=time.perf_counter()-start
        result=metrics(final,trace,sides,opponents,elapsed,opponent_names)
        cumulative_shots+=result["attempts"];cumulative_points+=result["points"]
        result.update({k:float(v) for k,v in jax.device_get(stats).items()})
        result.update(available_learner_decisions=float(available_decisions),surface_id=int(surface_id),
                      ball_drag=float(episode_world.ball.drag),surface_restitution=float(episode_world.surface.restitution))
        result.update(update=i,cumulative_shots=cumulative_shots,cumulative_points=cumulative_points,
                      seconds=elapsed,wall_seconds=time.perf_counter()-start_all,bank_count=bank_count)
        if i%args.history_interval==0:
            bank=network.bank_set(bank,bank_next,params)
            bank_count=min(args.history_size,bank_count+1)
            bank_next=(bank_next+1)%args.history_size
        # Log every update to disk; console cadence is configurable.
        line=json.dumps(result,sort_keys=True)
        with open(args.out/"metrics.jsonl","a",encoding="utf8") as f:
            f.write(line+"\n")
        if i%args.log_every==0 or i==starting+1:
            print(line,flush=True)
        completed=i
        if i%args.save_every==0 or i==starting+args.updates or stop_requested:
            meta=dict(config=config,update=i,bank_count=bank_count,bank_next=bank_next,
                      cumulative_shots=cumulative_shots,cumulative_points=cumulative_points,
                      jax_version=jax.__version__,device=str(jax.devices()[0]),source_revision=revision,schema_version=1)
            checkpoint.save(args.out/"latest.npz",params,optimizer,bank,key,meta)
            checkpoint.save(args.out/f"checkpoint_{i:05d}.npz",params,optimizer,bank,key,meta)
        if stop_requested:
            break
    print(json.dumps({"completed":completed,"stopped_for_signal":stop_requested,"shots":cumulative_shots,
                      "points":cumulative_points,"active_seconds":time.perf_counter()-start_all,
                      "checkpoint":str(args.out/"latest.npz")}),flush=True)


if __name__=="__main__":
    main()
