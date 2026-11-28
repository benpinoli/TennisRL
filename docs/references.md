# Research references

## Core precedents

- Cusumano-Towner et al., [Robust Autonomy Emerges from Self-Play](https://proceedings.mlr.press/v267/cusumano-towner25a.html), ICML 2025. Taylor W. Killian is a coauthor. Demonstrates large-scale self-play in driving, motivating accelerator-native simulation.
- [SportsNGEN: Sustained Generation of Realistic Multi-player Sports Gameplay](https://arxiv.org/abs/2403.12977), 2024. Learned player and rally simulation from professional tracking; relevant to counterfactuals and behavioral calibration.
- Zhang et al., [Learning Physically Simulated Tennis Skills from Broadcast Videos](https://cs.stanford.edu/~haotianz/vid2player3d/), SIGGRAPH 2023. Hierarchical motion policy plus physics-based imitation. [Paper](https://cs.stanford.edu/~haotianz/vid2player3d/data/tennis_skills_main.pdf); [implementation](https://github.com/nv-tlabs/vid2player3d).
- [A Markov process approach to untangling intention versus execution in tennis](https://arxiv.org/abs/2110.01527), preprint 2021, journal publication 2022. Separates shot decisions and execution uncertainty.
- Anderson et al., [Disequilibrium Play in Tennis](https://www.journals.uchicago.edu/doi/10.1086/732529), Journal of Political Economy 133(1), 2025. Game-theoretic analysis of serving strategies.
- [Combining Tree-Search, Generative Models, and Nash Bargaining Concepts in Game-Theoretic Reinforcement Learning](https://arxiv.org/abs/2302.00797), 2023. Further reference for PSRO-based competitive learning.

## Compute

- [BYU Research Computing resources](https://rc.byu.edu/documentation/resources): GPU inventory and node walltime limits.
- [BYU GPU getting started guide](https://rc.byu.edu/wiki/?page=Getting+Started+with+GPUs).
- [BYU research proposal resources](https://rc.byu.edu/proposals).

The precedents establish pieces of feasibility; none is a substitute for validation of TennisRL. An exhaustive novelty and dataset-rights review remains future work.

## Calibration evidence

- Cross, [Measurement of the speed and bounce of tennis courts](https://www.physics.sydney.edu.au/~cross/PUBLICATIONS/52.%20SpeedAndBounce.pdf), published oblique-impact measurements.
- [ITF technical booklet (2025)](https://www.itftennis.com/media/14104/2025-technical-booklet.pdf), friction and restitution categories and court pace.
- [Technical alterations during an incremental field test in elite male tennis players](https://pubmed.ncbi.nlm.nih.gov/28422770/), 2017, motivates nonlinear fatigue effects.
- [Effect of moderate and high-intensity fatigue on groundstroke accuracy](https://pmc.ncbi.nlm.nih.gov/articles/PMC3761827/), 2013.
- [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject), CC BY-NC-SA 4.0; not a 3D trajectory corpus.
- [Hawk-Eye/CourtVision sparse landmarks](https://github.com/ryurko/hawkeye), potential research source subject to rights verification.
