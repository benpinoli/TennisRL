"""Matched first-shot noise audit: no training or checkpoint changes."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tennisrl.env.action import Action, lateral_error_multiplier
from tennisrl.env.rally import prepare_attempt
from tennisrl.env.state import World, stack_profiles, get_profile
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.physics import core, Event
from tennisrl.physics.jax_backend import flight
from tennisrl.players.fatigue import execution_factors
from tennisrl.players.profiles import default_profile
from tools.benchmark_rally import profile_pairs
from tools.hypothesis_probe import control_batch


@jax.jit
def sample(keys, states, profiles, world, pace, kind, spin, aim):
    def one(key, state, pair):
        a = Action(aim, pace, jnp.array([0., spin, 0.]), kind, jnp.array([-10.5, 0.]))
        _, e, valid, _ = prepare_attempt(key, state, a, pair, world)
        f = flight(e.launch, world.ball, world.air, world.court, jnp.minimum(world.dt, 1/360), 2400)
        direction = 1 - 2*state.hitter
        hit = valid & ~e.missed
        ground = hit & (f.event == int(Event.GROUND))
        legal = ground & core.in_bounds(f.state[:3], direction, world.court, jnp)
        p = get_profile(pair, state.hitter)
        error_factor = execution_factors(state.fatigue[state.hitter], p.fatigue, jnp)[2]
        side = -p.handedness*direction*(state.ball[1]-state.positions[state.hitter,1])
        side_error = jnp.where((kind==2)&(side<0),jnp.clip(p.strokes.depth_sigma[1]/p.strokes.depth_sigma[0],.7,1.6),1.)
        m = error_factor*(1+e.difficulty)*(1+p.pressure_sensitivity*state.pressure[state.hitter])*side_error/jnp.maximum(p.timing_precision,.1)
        return (e.sampled_target*direction-aim, f.state[:2]*direction-aim,
                hit, ground, legal, hit&(f.event==int(Event.NET)),
                jnp.linalg.norm(e.launch[3:6])*2.23694, e.difficulty, m,
                p.strokes.depth_sigma[kind]*m*world.noise_scale,
                p.strokes.lateral_sigma[kind]*lateral_error_multiplier(e.difficulty,e.difficulty,pace,m,world.lateral_noise_model)*world.noise_scale,
                p.strokes.pace_sigma[kind]*m*world.noise_scale,
                p.strokes.spin_sigma[kind]*m*world.noise_scale, e.failure_prob)
    return jax.vmap(one)(keys, states, profiles)


def errors(x):
    if not len(x):
        return None
    return {"n":len(x), "mean_m":x.mean(0).tolist(), "std_m":x.std(0).tolist(),
            "p95_abs_m":np.quantile(np.abs(x),.95,axis=0).tolist(),
            "within_one_foot_lateral":float((np.abs(x[:,1])<=.3048).mean())}


def summary(out):
    aim, landing, hit, ground, legal, net, mph, difficulty, multiplier, depth, lateral, pace, spin, failure = map(np.asarray,out)
    return {"n":len(hit), "launched":int(hit.sum()), "ground":int(ground.sum()),
            "legal":int(legal.sum()), "net":int(net.sum()), "out":int((ground&~legal).sum()),
            "launch_mph":float(mph[hit].mean()) if hit.any() else None,
            "legal_70mph":int((legal&(mph>=70)).sum()), "legal_80mph":int((legal&(mph>=80)).sum()),
            "difficulty":float(difficulty.mean()), "multiplier":float(multiplier.mean()),
            "conditional_sd_median":{"depth_m":float(np.median(depth)), "lateral_m":float(np.median(lateral)),
                                    "pace_fraction":float(np.median(pace)), "spin_rpm":float(np.median(spin))},
            "mean_random_miss_probability":float(failure.mean()),
            "sampled_target_error":errors(aim),"actual_landing_error_all_ground":errors(landing[ground])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seed", type=int, default=41123)
    p.add_argument("--aim", type=float, nargs=2, default=[10.4, 1.7])
    p.add_argument("--paces", type=float, nargs="+", default=[.22,.48,.74,.95])
    p.add_argument("--noise-levels",type=float,nargs="+",default=[0.,.0001,.25,.5,1.])
    p.add_argument("--lateral-scale",type=float,default=1.)
    p.add_argument("--model",choices=["v7","v8"],default="v7")
    p.add_argument("--depth-scale",type=float,default=1.)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    world = World(lateral_noise_model=int(a.model=="v8"))
    aim = jnp.asarray(a.aim, jnp.float32)
    k1,k2 = jax.random.split(jax.random.key(a.seed))
    keys = jax.random.split(k2,a.n)
    default = default_profile()
    same = stack_profiles(default, default)
    same = jax.tree.map(lambda x:jnp.broadcast_to(x,(a.n,)+x.shape),same)
    report = {"seed":a.seed,"n_per_cell":a.n,"aim_m":a.aim,"model":a.model,"lateral_scale":a.lateral_scale,"depth_scale":a.depth_scale,"scope":"Forced default-player or low-fatigue synthetic population forehands and slices. Waist contact (.62 height), stationary, zero pressure, eye-level ready, .65 s preparation, 19 m/s incoming, 2200 rpm, aim given in report. Target errors include every attempted shot; actual landing errors are conditional on successful contact and reaching ground, including outs. Same state and PRNG across noise cells. Noise==0 also removes random contact misses; .0001 keeps them while nearly eliminating continuous noise.","results":[]}
    for name,pairs in [("default_fresh",same),("low_fatigue_population",profile_pairs(a.seed+1000,a.n))]:
        pairs=pairs._replace(strokes=pairs.strokes._replace(lateral_sigma=pairs.strokes.lateral_sigma*a.lateral_scale,depth_sigma=pairs.strokes.depth_sigma*a.depth_scale))
        states=sample_batch(jax.random.split(k1,a.n),pairs,world,0.,.15,1)
        if name=="default_fresh":
            states=states._replace(hitter=jnp.zeros(a.n,jnp.int32),fatigue=jnp.zeros_like(states.fatigue))
        states=control_batch(states,pairs,.62,.65,0)
        for kind,pspin in [(0,.4),(2,-.75)]:
            for pace in a.paces:
                for noise in a.noise_levels:
                    out=sample(keys,states,pairs,world._replace(noise_scale=noise),jnp.float32(pace),jnp.int32(kind),jnp.float32(pspin),aim)
                    row=summary(out);row.update(context=name,stroke="FOREHAND" if kind==0 else "SLICE",pace=pace,noise=noise)
                    report["results"].append(row)
                print(name,kind,pace,flush=True)
                a.out.parent.mkdir(parents=True,exist_ok=True)
                a.out.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main()
