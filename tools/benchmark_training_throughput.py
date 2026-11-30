"""Frozen-checkpoint end-to-end throughput profile, on CPU or GPU.

No checkpoint is modified. Larger batches are hardware benchmarks, not
equivalent continuation of PPO training with the checkpoint's batch size.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import jax
import jax.numpy as jnp

from tennisrl.env.state import World, stack_profiles
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.players.profiles import sample_population
from tennisrl.policies import scripted
from tennisrl.training import checkpoint, domain, ppo
from tools.train import sample_pair_batch


def timed(fn):
    start = time.perf_counter()
    obj = jax.block_until_ready(fn())
    return obj, time.perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--batches", nargs="+", type=int, default=[128])
    p.add_argument("--chunks", nargs="+", type=int, default=[8],
                   help="Positive values are staged launch groups; 0 is full vectorization.")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=53120)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.repeats < 1 or any(b < 1 for b in a.batches) or any(c < 0 for c in a.chunks):
        p.error("positive batches/repeats, nonnegative chunks required")
    params, opt, bank, _, meta = checkpoint.load(a.checkpoint)
    cfg = meta["config"]
    if cfg.get("frozen_fingerprints"):
        p.error("benchmark currently supports only unfrozen historical banks")
    world = World(dt=cfg["dt"], max_shots=cfg["horizon"], noise_scale=cfg["noise"],
                  intercept_mode={"earliest": 0, "margin": 1, "flexibility": 2}[cfg["controller"]],
                  strike_mode=int(cfg["strike_mode"] == "narrow"),
                  racket_mode=int(cfg["racket_mode"] == "physical"),
                  lateral_noise_model=int(cfg.get("geometry_version",7)>=8),split_step_mode=cfg.get("split_step_mode",0))
    _, profiles = sample_population(cfg["seed"] + 1000, cfg["population"],
                                    fatigue_response_spread=cfg["fatigue_response_spread"])
    population = stack_profiles(*profiles)
    pcfg = ppo.PPOConfig(learning_rate=cfg["learning_rate"], entropy_weight=cfg["entropy"])

    def inputs(seed, batch):
        _, kp, kr, ks, ko, kh, kb, kroll = jax.random.split(jax.random.key(seed), 8)
        pairs = sample_pair_batch(kp, population, jnp.zeros(batch, jnp.int32))
        ew = domain.sample_world(jax.random.fold_in(kp, 1337), world)[0] if cfg["randomize_world"] else world
        states = sample_batch(jax.random.split(kr, batch), pairs, ew, coverage=int(cfg["coverage"]))
        sides = jax.random.randint(ks, (batch,), 0, 2, dtype=jnp.int32)
        base = jax.random.randint(ko, (batch,), 0, scripted.N_BASELINES - 1, dtype=jnp.int32)
        history = jax.random.uniform(kh, (batch,)) < cfg["historical_fraction"]
        ids = jax.random.randint(kb, (batch,), 0, meta["bank_count"], dtype=jnp.int32)
        opponents = jnp.where(history, ids + scripted.N_BASELINES, base)
        return kroll, states, pairs, sides, opponents, ew

    report = {"checkpoint_points": meta["cumulative_points"], "checkpoint_batch": cfg["batch"],
              "devices": [str(x) for x in jax.devices()], "jax_version": jax.__version__,
              "seeds": list(range(a.seed, a.seed+a.repeats)), "results": []}
    for batch in a.batches:
        for chunk in a.chunks:
            if chunk and batch % chunk:
                p.error("chunk must divide batch")
            def trial(seed):
                ins, setup = timed(lambda: inputs(seed, batch))
                k, states, pairs, sides, opp, ew = ins
                (final, trace), rollout = timed(lambda: ppo.collect(
                    k, params, bank, states, pairs, sides, opp, ew, cfg["horizon"], chunk, bool(chunk)))
                def dataset():
                    data = ppo.dataset_from(final, trace, sides)
                    factor = cfg.get("compact_factor", 0)
                    return ppo.compact(data, jax.random.fold_in(k, 991), min(batch*factor, batch*cfg["horizon"])) if factor else data
                data, packing = timed(dataset)
                _, update = timed(lambda: ppo.update(params, opt, data, pcfg, cfg["epochs"]))
                return {"setup_s": setup, "rollout_s": rollout, "dataset_s": packing,
                        "update_s": update, "total_s": setup+rollout+packing+update}
            warmup = trial(a.seed-1)
            samples = [trial(seed) for seed in report["seeds"]]
            med = {k: statistics.median(x[k] for x in samples) for k in samples[0]}
            total = sum(x["total_s"] for x in samples)
            rollout = sum(x["rollout_s"] for x in samples)
            row = {"batch": batch, "chunk": chunk, "matches_checkpoint_batch": batch == cfg["batch"],
                   "warmup": warmup, "samples": samples, "median": med,
                   "points_per_s": batch*a.repeats/total, "rollout_fraction": rollout/total,
                   "ideal_speedup_if_nonrollout_free": total/rollout}
            report["results"].append(row)
            print(json.dumps(row), flush=True)
            if a.out:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                a.out.write_text(json.dumps(report, indent=2)+"\n")
    if not a.out:
        print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
