# VIBRA-BONE — identifiability experiment

A new, reproducible companion to the November 2026 [technical case study](../VIBRA-BONE.md). It isolates the six-by-four sensitivity matrix from the documented virtual observation model. It is not the recovered full longitudinal algorithm or a reproduction of the 416-mission benchmark.

The experiment solves a weighted least-squares system for four assumed latent states, rejects insufficient matrix rank and invalid values, and constructs two different latent histories that generate identical measurements: a real change *within the simulation model* and an omitted nuisance with exactly the same signature. A full-rank model matrix is therefore necessary for a unique solution within the model, but cannot resolve all omitted variables.

## Run

Python 3.12, NumPy, deterministic seed.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s . -p 'test_*.py' -v
python experiment.py
```

Run from this directory. No external dataset or provider account is needed. All numbers are dimensionless synthetic model coordinates. The code estimates neither BMD nor real wearable response; it does not implement the original temporal solver, trial quality control or independent DXA forecast.
