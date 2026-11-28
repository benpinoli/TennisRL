#!/usr/bin/env bash
#SBATCH --job-name=tennisrl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --gpus=1
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=tennisrl-%j.out
set -euo pipefail

# Submit from repository root after preparing a GPU-capable JAX environment.
# Adjust partition/account/GPU type according to your own BYU allocation.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON="${TENNISRL_PYTHON:-python}"
OUT="${TENNISRL_OUT:-runs/byu_seed7}"
TOTAL="${TENNISRL_TOTAL_UPDATES:-2000}"
SEED="${TENNISRL_SEED:-7}"
BATCH="${TENNISRL_BATCH:-1024}"
HORIZON="${TENNISRL_HORIZON:-24}"

"$PYTHON" -c 'import jax; ds=jax.devices(); print(ds); assert any(d.platform=="gpu" for d in ds), "No JAX GPU device; check CUDA/JAX environment"'
mkdir -p "$OUT"

completed=0
resume=()
if [[ -f "$OUT/latest.npz" ]]; then
    completed=$("$PYTHON" -c 'import json,numpy as np,sys; z=np.load(sys.argv[1],allow_pickle=False); print(json.loads(str(z["metadata"]))["update"])' "$OUT/latest.npz")
    resume=(--resume "$OUT/latest.npz")
fi
remaining=$((TOTAL-completed))
if (( remaining <= 0 )); then
    echo "Target already complete: $completed updates"
    exit 0
fi

# The same configuration must be used for every resume. A prior SIGUSR1
# or TERM requests an atomic save after the current completed update.
exec "$PYTHON" -m tools.train \
    --updates "$remaining" --batch "$BATCH" --horizon "$HORIZON" --seed "$SEED" \
    --population 264 --history-size 12 --history-interval 25 --self-play-start 150 \
    --historical-fraction .5 --learning-rate .00045 --entropy .06 \
    --controller margin --randomize-world --coverage --fatigue-response-spread .18 \
    --compact-factor 4 --save-every 25 --log-every 10 --out "$OUT" "${resume[@]}"
