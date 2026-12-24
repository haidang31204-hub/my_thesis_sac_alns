# SAC-ALNS: learned operator selection for a two-stage ALNS

Code of a bachelor's thesis on urban delivery routing in Ho Chi Minh City. A two-stage Adaptive Large Neighbourhood
Search (ALNS) solves a vehicle routing problem with time windows and split deliveries, and a Soft Actor-Critic agent
for discrete actions (DSAC), optionally with a graph attention network (GAT) encoder of the current solution, learns
which destroy / repair operator and destroy degree to apply at each iteration.

All code is in [`SAC-ALNS/`](SAC-ALNS/); start with [`SAC-ALNS/README.md`](SAC-ALNS/README.md), which describes the
method, the repository layout, the configuration and the typical workflow. Each sub-package has its own README.

The delivery data are derived from company records and are not included, nor are trained models, experiment logs or
the thesis documents referred to in the code (`docs/...`).
