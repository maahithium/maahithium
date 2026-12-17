"""Run the benchmark: every subset x seed x model, written to a results folder.

python -m aeropredict.run --data-dir data --download --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
import torch

from . import __version__
from .data import ARCHIVE_SHA256, N_CONDITIONS, SUBSETS, Subset, download, load_subset
from .features import (
    DEFAULT_CAP,
    DEFAULT_WINDOW,
    ConditionNormaliser,
    last_window,
    rul_targets,
    split_engines,
    windows,
)
from .metrics import all_metrics
from .models import MODEL_NAMES, build


@dataclass
class Prepared:
    x_train: np.ndarray
    c_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    c_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    c_test: np.ndarray
    y_test: np.ndarray  # true RUL, uncapped
    test_ids: list[int]
    n_train_engines: int
    n_val_engines: int


def _stack(engines, ids, normaliser, window, cap):
    xs, cs, ys = [], [], []
    for ident in ids:
        seq = normaliser.transform(engines[ident])
        xs.append(windows(seq, window))
        cs.append(np.arange(1, len(seq) + 1, dtype=float))
        ys.append(rul_targets(len(seq), cap))
    return np.concatenate(xs), np.concatenate(cs), np.concatenate(ys)


def prepare(
    subset: Subset,
    seed: int,
    window: int,
    cap: float,
    val_fraction: float = 0.2,
    n_conditions: int | None = None,
) -> Prepared:
    """Split training engines, fit normalisation on the training part, build windows.

    ``n_conditions`` overrides the subset's number of operating conditions; the
    ablation passes 1 to measure what per-condition normalisation contributes.
    """
    train_ids, val_ids = split_engines(subset.train, val_fraction, seed)
    normaliser = ConditionNormaliser(n_conditions or N_CONDITIONS[subset.name], seed=seed)
    normaliser.fit({i: subset.train[i] for i in train_ids})
    x_tr, c_tr, y_tr = _stack(subset.train, train_ids, normaliser, window, cap)
    x_va, c_va, y_va = _stack(subset.train, val_ids, normaliser, window, cap)
    test_ids = sorted(subset.test)
    x_te = np.stack([last_window(normaliser.transform(subset.test[i]), window) for i in test_ids])
    c_te = np.array([len(subset.test[i]) for i in test_ids], dtype=float)
    return Prepared(
        x_tr,
        c_tr,
        y_tr,
        x_va,
        c_va,
        y_va,
        x_te,
        c_te,
        subset.test_rul.copy(),
        test_ids,
        len(train_ids),
        len(val_ids),
    )


def evaluate(model_name: str, data: Prepared, seed: int, cap: float, max_epochs: int):
    model = build(model_name, seed, cap, max_epochs=max_epochs)
    start = time.perf_counter()
    info = model.fit(data.x_train, data.c_train, data.y_train, data.x_val, data.c_val, data.y_val)
    fit_seconds = time.perf_counter() - start
    val_pred = model.predict(data.x_val, data.c_val)
    test_pred = model.predict(data.x_test, data.c_test)
    record = {
        "model": model_name,
        "seed": seed,
        "fit_seconds": round(fit_seconds, 2),
        "epochs_run": info.epochs_run,
        "best_epoch": info.best_epoch,
        "val_rmse_by_epoch": [round(v, 3) for v in info.history],
        "val": all_metrics(data.y_val, val_pred),
        # Main metric: capped truth, the convention used by most C-MAPSS papers.
        "test": all_metrics(np.minimum(data.y_test, cap), test_pred),
        "test_uncapped": all_metrics(data.y_test, test_pred),
    }
    return record, test_pred


def environment(args, subset: str) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "aeropredict": __version__,
        "git_commit": commit,
        "command": " ".join([Path(sys.executable).name, "-m", "aeropredict.run", *sys.argv[1:]]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "dataset_sha256": ARCHIVE_SHA256,
        "window": args.window,
        "rul_cap": args.cap,
        "max_epochs": args.max_epochs,
        "subset": subset,
        "seeds": args.seeds,
        "models": args.models,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="fetch and checksum the NASA archive first")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS), choices=SUBSETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--cap", type=float, default=DEFAULT_CAP)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.max_epochs <= 500:
        parser.error("--max-epochs must be between 1 and 500")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.download:
        download(args.data_dir)

    # One folder per subset, so re-running one subset leaves the others intact.
    for name in args.subsets:
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        subset = load_subset(args.data_dir, name)
        with open(folder / "runs.jsonl", "w") as runs, open(folder / "predictions.csv", "w", newline="") as preds:
            writer = csv.writer(preds)
            writer.writerow(["subset", "seed", "model", "engine", "true_rul", "predicted_rul"])
            for seed in args.seeds:
                data = prepare(subset, seed, args.window, args.cap)
                for model_name in args.models:
                    record, test_pred = evaluate(model_name, data, seed, args.cap, args.max_epochs)
                    record.update(
                        subset=name,
                        train_engines=data.n_train_engines,
                        val_engines=data.n_val_engines,
                        test_engines=len(data.test_ids),
                        train_windows=len(data.y_train),
                    )
                    runs.write(json.dumps(record) + "\n")
                    runs.flush()
                    for ident, truth, pred in zip(data.test_ids, data.y_test, test_pred, strict=True):
                        writer.writerow([name, seed, model_name, ident, int(truth), round(float(pred), 2)])
                    print(
                        f"{name} seed={seed} {model_name:8s} val_rmse={record['val']['rmse']:6.2f} "
                        f"test_rmse={record['test']['rmse']:6.2f} fit={record['fit_seconds']}s",
                        flush=True,
                    )
        (folder / "environment.json").write_text(json.dumps(environment(args, name), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
