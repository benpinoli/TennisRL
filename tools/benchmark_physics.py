"""Benchmark batched flight plus bounce; excludes player simulation and RL."""
import argparse
import json
import time
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dt", type=float, default=1/240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=1440)
    args = parser.parse_args()
    if min(args.batch,args.repeats,args.max_steps) < 1 or args.dt <= 0:
        parser.error("positive batch, repeats, dt and max steps required")
    import jax
    import jax.numpy as jnp
    from tennisrl.physics.jax_backend import batch_shot

    rng = np.random.default_rng(args.seed)
    states = np.zeros((args.batch,9), dtype=np.float32)
    states[:,0] = rng.uniform(-11,-7,args.batch)
    states[:,1] = rng.uniform(-3,3,args.batch)
    states[:,2] = rng.uniform(.7,2.5,args.batch)
    states[:,3] = rng.uniform(15,35,args.batch)
    states[:,4] = rng.uniform(-4,4,args.batch)
    states[:,5] = rng.uniform(2,7,args.batch)
    states[:,6:] = rng.uniform(-2,2,(args.batch,3))*100
    sides = jnp.ones(args.batch,dtype=jnp.int32)
    device_states = jax.device_put(states)
    start = time.perf_counter()
    result = batch_shot(device_states,sides,dt=args.dt,max_steps=args.max_steps)
    jax.block_until_ready(result)
    warmup = time.perf_counter()-start
    durations = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = batch_shot(device_states,sides,dt=args.dt,max_steps=args.max_steps)
        jax.block_until_ready(result)
        durations.append(time.perf_counter()-start)
    median = float(np.median(durations))
    print(json.dumps({
        "device": str(jax.devices()[0]), "jax_version":jax.__version__,
        "dtype": str(states.dtype), "batch": args.batch, "repeats":args.repeats,
        "dt_seconds":args.dt, "seed":args.seed, "warmup_compile_seconds":warmup,
        "median_seconds":median, "physics_shots_per_second":args.batch/median,
        "legal_first_landings":int(np.asarray(result.in_bounds).sum()),
        "first_net_events":int((np.asarray(result.first.event)==2).sum()),
        "first_timeouts":int((np.asarray(result.first.event)==0).sum()),
        "mean_integration_steps":float(np.asarray(result.first.steps+result.second.steps).mean()),
        "scope":"ball flight, line call and legal rebound/second flight; no player or learner"
    },indent=2))


if __name__ == "__main__":
    main()
