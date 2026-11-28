# Resumable training checkpoints

Unlike inference-only artifacts, these checkpoints include complete parameters, optimizer state, random key, historical opponent bank, and cumulative point count. The seed43_point_10240.npz file captures the start of the million-point continuation (80 updates, 10,240 sampled points, geometry version 3). Restore using the matching training configuration and `--resume`; do not use exact resume with different dynamics or batch size. These are synthetic research experiments only.
