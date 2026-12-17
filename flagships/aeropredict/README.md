# AeroPredict: remaining-useful-life prediction on NASA C-MAPSS

This project predicts how many cycles a turbofan engine has left before failure, using NASA's C-MAPSS run-to-failure simulations. It compares five models on all four subsets (FD001–FD004), with 5 seeds each and engine-level validation splits. Every number below comes from the committed files in [`results/`](results/), and CI reruns part of the benchmark to check that they reproduce.

## Results

Test RMSE in cycles (lower is better), mean ± standard deviation over 5 seeds. Each prediction is scored at the last observed cycle of each official test engine, against the true RUL capped at 125.

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Constant (mean RUL) | 42.00 ± 0.12 | 44.99 ± 0.10 | 43.74 ± 0.43 | 45.58 ± 0.06 |
| Ridge regression | 15.74 ± 0.16 | 15.78 ± 0.05 | 16.34 ± 0.11 | 19.38 ± 0.11 |
| **Gradient-boosted trees** | **12.04 ± 0.25** | **12.95 ± 0.40** | **12.65 ± 0.40** | **13.87 ± 0.18** |
| 1D CNN | 15.43 ± 0.64 | 15.35 ± 0.39 | 14.88 ± 0.26 | 17.59 ± 0.45 |
| LSTM | 14.75 ± 0.84 | 14.82 ± 0.43 | 14.34 ± 0.78 | 15.15 ± 0.25 |
| Model picked by validation RMSE | 12.64 ± 1.38 | 12.95 ± 0.40 | 12.80 ± 0.47 | 13.87 ± 0.18 |

The full tables, with MAE, the PHM08 (NASA) score, validation RMSE and fit times, are in [`results/summary.md`](results/summary.md).

![Test RMSE by subset and model](results/figures/test_rmse.png)

### Findings

1. **Gradient-boosted trees on hand-built window features beat both neural networks on every subset.** The margin over the LSTM is 1.3 to 2.7 cycles. The trees also train 7 to 41 times faster on CPU: 2–3 s per fit, against 15–33 s for the CNN and 46–119 s for the LSTM.
2. **Normalising sensors per operating condition matters most on FD002 and FD004.** These subsets mix six altitude/Mach/throttle settings. With one pooled normalisation, the trees score 16.51 on FD002 and 18.71 on FD004. With per-condition normalisation they score 12.95 and 13.87. On FD001 and FD003 there is only one condition, so the two variants are identical. See [`results/ablation.md`](results/ablation.md).
3. **Engine age is a small but real signal.** Removing the current-cycle feature adds 0.7 to 1.1 RMSE.
4. **Errors are smallest near failure.** Below 25 remaining cycles the mean absolute error is 2.7 to 5.2 cycles. That is the range where maintenance decisions are made. The largest errors, 10.6 to 16.1 cycles, fall between 50 and 99 remaining cycles.
5. **The capped metric hides errors on long-lived engines.** Against uncapped truth, the trees score 25.5 on FD002 and 26.3 on FD004. That is because 57 and 67 of those test engines have more than 125 cycles left, and the model never predicts above the cap. On FD001 and FD003 the uncapped RMSE is 13.3 and 14.3.
6. **Choosing the model by validation RMSE costs 0.6 cycles on FD001.** The validation sets hold only 20 engines, so on some seeds the LSTM looks better on validation but worse on test.

![Predicted vs true RUL](results/figures/predictions.png)
![Error by remaining life](results/figures/error_by_rul.png)

### Leakage check

As a control, I retrained the trees on randomly permuted training labels. If test information leaked into training, this model would still score well. It scores 42.7–45.7 RMSE, the same as the constant baseline (`shuffled_labels` row in [`results/ablation.md`](results/ablation.md)).

### Comparison with published work

Zheng et al. (2017) report LSTM RMSE of 16.14 on FD001 and 16.18 on FD003, as cited in [Galchar et al. (2026)](https://arxiv.org/abs/2604.27234). The same 2026 paper reports its own LSTM at 14.93 and 14.20, and XGBoost at 13.36 on FD003. My results fall in the same range. Papers differ in the RUL cap (125 or 130), whether test labels are capped, window length and sensor selection, so treat these comparisons as approximate.

## Method

- **Data.** I use the official archive from [data.nasa.gov](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). `download()` checks its SHA-256 (`74bef434…a34f`). The data is not redistributed here. The NASA readme says FD004 has 248 training and 249 test engines, but the files contain 249 and 248. The code uses the files.
- **Splits.** For each seed, 20% of the training engines are held out for validation. Whole engines are held out, never individual rows, so the same engine is never in both sets. The official test engines are used only for final scoring.
- **Preprocessing.** I keep 14 of the 21 sensors. The other seven are constant, or switch between two quantised levels, within each operating condition. Operating conditions are found by k-means on the three settings. Sensors are z-scored within each condition. All statistics are fitted on the training engines of that seed only.
- **Targets.** Training labels are piecewise-linear RUL capped at 125 cycles.
- **Inputs.** All models see 30-cycle windows that end at the current cycle. Engines shorter than the window are padded with their first reading.
- **Models.**
  - Constant baseline.
  - Ridge regression and histogram gradient-boosted trees, both on per-sensor last value, mean, standard deviation and slope, plus engine age.
  - A 3-layer 1D CNN and a 2-layer LSTM in PyTorch. They train with Adam and halve the learning rate on plateau. Early stopping uses validation RMSE, and the weights from the best epoch are restored.
- **Metrics.** RMSE, MAE, mean bias and the PHM08 asymmetric score, which penalises late predictions more than early ones.
- **Determinism.** Seeds fix the split, k-means, tree and network initialisation, and batch order. PyTorch runs with deterministic algorithms and 4 CPU threads. Rerunning with the same versions reproduces the committed numbers exactly.

## Reproduce

These steps use Python 3.11+ on CPU. The full benchmark takes about 35 minutes when the subsets run one after another on an 8-core machine. Subsets can also run in parallel with `--subsets`.

```sh
cd flagships/aeropredict
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest                                                     # 32 unit and integration tests
python -m aeropredict.run --data-dir data --download --out results   # all subsets x 5 seeds x 5 models
python -m aeropredict.ablation --data-dir data --out results
python -m aeropredict.report --results results                       # rewrites summary.md and figures
python -m aeropredict.verify --data-dir data --subset FD001 --seed 0 --models ridge gbt cnn
```

Each subset writes `results/<subset>/runs.jsonl` (metrics, epochs, fit time), `predictions.csv` (one row per test engine, model and seed) and `environment.json` (library versions, code commit, dataset hash).

## Limitations

- C-MAPSS is a simulation. These results say nothing about real engines or maintenance decisions.
- Hyperparameters are fixed defaults, chosen before the final run. There was no search. One trial run on FD001 and FD004 printed test scores before I added the learning-rate schedule and raised early-stopping patience from 8 to 10. That change applies only to the CNN and LSTM.
- Each seed uses a single 80/20 split. Results on validation sets of 20 engines are noisy, as finding 6 shows.
- The models give point predictions only, with no uncertainty estimates.

## Layout

```
aeropredict/data.py      download, checksum, parse and validate the NASA files
aeropredict/features.py  operating-condition normalisation, windows, targets, summary features
aeropredict/models.py    constant, ridge, gradient-boosted trees, CNN, LSTM behind one interface
aeropredict/metrics.py   RMSE, MAE, bias, PHM08 score
aeropredict/run.py       benchmark runner
aeropredict/ablation.py  ablations and shuffled-label control
aeropredict/report.py    tables and figures from the run files
aeropredict/verify.py    rerun part of the benchmark and compare with committed results
tests/                   unit tests plus an end-to-end run on synthetic files in the NASA format
```
