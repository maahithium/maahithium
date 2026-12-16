# AeroPredict — remaining useful life research

A CPU-trainable predictive-maintenance experiment for the NASA C-MAPSS FD001 simulation format. Not a model validated for operational aircraft or maintenance decisions.

## Method
- Validate the 26-column original text format (engine, cycle, three settings, 21 sensor measurements).
- Split run-to-failure engines before fitting any normalisation; keep official test trajectories separate.
- Derive current values, trailing mean and trailing change using only observed history, plus current cycle.
- Compare constant RUL, ridge regression and a small PyTorch MLP.
- Select by validation MAE at one predeclared truncated observation per validation engine. Report one terminal prediction per official test engine for all frozen baselines, without using test performance for selection.
- Report MAE, RMSE and signed bias in cycles. Labels are uncapped. Validation truncation uses known full lengths solely to construct the validation task; those lengths are not model features.

## Reproduce
Python 3.12; CPU PyTorch. From this directory:
```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s . -p 'test_*.py' -v
python train.py
```
The default run uses invented sensor trajectories, not NASA data. To evaluate on the actual simulated C-MAPSS FD001 data, obtain the original dataset from the [NASA data catalogue](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data) and place train_FD001.txt, test_FD001.txt and RUL_FD001.txt in a local folder. Run:
```sh
python train.py --data-dir /path/to/FD001
```
No data or weights are redistributed. The CI smoke experiment exercises the complete training path on synthetic data only. The actual dataset benchmark, model persistence, serving, uncertainty estimates, and experiment tracking are future milestones. No NASA performance result is claimed.
