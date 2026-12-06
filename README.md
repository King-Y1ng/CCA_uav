# Cooperative Routing of Surveillance and Relay UAVs for Forest Fire Monitoring

This repository provides MATLAB code for the proposed two-level adaptive cooperative optimization framework (CCA) for forest fire monitoring, together with associated experimental instances.

- `CCA_online.m`: Outer-level adaptive weight adjustment.
- `q_train_linear_baseline.m`: Offline Q-learning training.
- `q_training_episode_solver.m`: Inner-level cooperative routing optimization.
- `q_training_evaluate.m`: Evaluation of search efficiency, regional coverage, and communication quality.

## Data

The dataset contains experimental instances with different grid sizes, UAV fleet configurations, fire-risk distributions, and candidate base layouts.

## Environment

- MATLAB R2023b
- IBM ILOG CPLEX 12.10

