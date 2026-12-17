"""Re-run part of the benchmark and compare it with the committed results.

CI uses this to show the published numbers come from the published code:

    python -m aeropredict.verify --data-dir data --subset FD001 --seed 0 --models ridge gbt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .data import SUBSETS, load_subset
from .features import DEFAULT_CAP, DEFAULT_WINDOW
from .models import MODEL_NAMES
from .report import load_runs
from .run import evaluate, prepare


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--subset", default="FD001", choices=SUBSETS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["ridge", "gbt"], choices=MODEL_NAMES)
    parser.add_argument("--tolerance", type=float, default=0.05, help="allowed test RMSE difference, cycles")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)  # same as the benchmark runs
    torch.use_deterministic_algorithms(True)

    committed = {r["model"]: r for r in load_runs(args.results / args.subset / "runs.jsonl") if r["seed"] == args.seed}
    data = prepare(load_subset(args.data_dir, args.subset), args.seed, DEFAULT_WINDOW, DEFAULT_CAP)
    failures = 0
    for model in args.models:
        if model not in committed:
            print(f"{model}: no committed result for {args.subset} seed {args.seed}")
            failures += 1
            continue
        record, _ = evaluate(model, data, args.seed, DEFAULT_CAP, max_epochs=committed[model]["epochs_run"] or 1)
        expected, actual = committed[model]["test"]["rmse"], record["test"]["rmse"]
        ok = abs(expected - actual) <= args.tolerance
        failures += not ok
        print(f"{model}: committed test RMSE {expected:.3f}, reproduced {actual:.3f} -> {'OK' if ok else 'MISMATCH'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
