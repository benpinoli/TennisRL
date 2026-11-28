"""Scenario calculator for TennisRL compute planning; standard library only."""
import argparse
import json
import math


def estimate(shots, shots_per_sec, gpus=1, efficiency=1.0, runs=1, overhead=1.0):
    """Return allocated GPU-hours and active elapsed hours for sequential runs."""
    values = (shots, shots_per_sec, gpus, efficiency, runs, overhead)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("All arguments must be positive and finite")
    if efficiency > 1 or overhead < 1:
        raise ValueError("Efficiency must be <= 1, overhead >= 1")
    if any(int(v) != v for v in (shots, gpus, runs)):
        raise ValueError("Shots, GPUs, and runs must be integers")
    run_hours = shots / (3600 * shots_per_sec * gpus * efficiency)
    campaign_hours = run_hours * runs * overhead
    return {
        "hours_per_run_without_overhead": run_hours,
        "campaign_active_wall_hours": campaign_hours,
        "campaign_gpu_hours": campaign_hours * gpus,
        "campaign_active_days": campaign_hours / 24,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, required=True, help="Shots per run")
    parser.add_argument("--shots-per-sec", type=float, required=True, help="End-to-end shots/s on one GPU")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs allocated per run (runs sequential)")
    parser.add_argument("--efficiency", type=float, default=1.0, help="Multi-GPU scaling efficiency")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--overhead", type=float, default=1.0, help="Extra budget multiplier")
    try:
        result = estimate(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
