# CIRO-RL

Research prototype for contrastive representation learning for offline
reinforcement learning. CIRO applies a pairwise HSIC penalty to view
differences. Temporal pairs do not automatically satisfy the iid linear source assumptions needed for residual identification.

## Current status

No benchmark results are claimed. This repository implements representation
learning and diagnostic code (ACS on SCM-MDP and DTG on DCS); it does not train
or evaluate an offline RL policy. The off-diagonal HSIC correction excludes
self-pairs, and the shared experiment runner seeds each run, including after
dataset construction and before model initialization. Cross-variable HSIC
still compares all coordinates across distinct matrices.

## Known unresolved issues

- Chain dynamics can diverge / produce unstable trajectories; the chain
  generator and resulting ACS are not validated. Do not interpret chain scores
  as trustworthy causal or performance evidence.
- RFF tensors and centering matrices may have device/dtype incompatibilities;
  CUDA execution has not been validated in this revision.
- Resume checkpoints do not restore all random generator states, so seeded
  fresh runs do not establish exact resume reproducibility.
- Independence of temporal residuals is not guaranteed; the theoretical
  identifiability result cannot be transferred directly to sequential data.
- The diagnostics are not evidence of improved policy returns, robustness, or
  causal identification. DCS and multi-seed evaluations remain unverified.

## Installation and tests

Install `requirements.txt` in a suitable Python environment. Optional
MuJoCo/Distracting Control dependencies have separate licenses. Targeted
estimator unit tests: `python -m pytest -q tests/test_hsic.py`.
No training or benchmarks are required for these unit checks.
